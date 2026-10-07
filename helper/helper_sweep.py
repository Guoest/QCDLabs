import numpy as np
import xarray as xr
import itertools
import shutil
import zarr
import dask.array as da
import copy
# from tqdm import tqdm
from tqdm.notebook import tqdm, trange

import os
os.environ["ZARR_CONCURRENCY"] = "0"

import sys

driver_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, driver_path)

import sweep_configure as scfg

def do_sweep(config_device, config_sweep, get_trace, file_path, flag_init=True):
    flag_init = _prepare_output(file_path, flag_init)
    # inst_name = get_trace.__self__.name

    sweep_axes = scfg.sweep_axis_list(config_sweep)
    static_coords = scfg.static_coords(
        scfg.instr_status_coords(config_device), sweep_axes
    )

    sweep_shape = [len(axis['vals'][0]) for axis in sweep_axes]
    total_steps = int(np.prod(sweep_shape))

    initialized = False

    with tqdm(total=total_steps) as pbar:
        for params_val in _value_iterator(sweep_axes):

            sweep_calls, sweep_dims = _resolve_sweep_point(sweep_axes, params_val)

            # apply this sweep point to the instruments
            for func, kwargs in sweep_calls.items():
                func(**kwargs)

            trace = _decorate_trace(get_trace(), sweep_dims, static_coords)

            if not initialized:
                _init_zarr_store(file_path, trace, sweep_axes, sweep_dims, flag_init)
                initialized = True

            to_write = trace.drop_vars(
                [n for n, c in trace.coords.items() if c.ndim == 0]
            )
            to_write.to_zarr(file_path, region="auto", zarr_format=3, consolidated=False)
            pbar.update(1)


def _prepare_output(file_path, flag_init):
    """Clear the output store if re-initializing; force init if it doesn't exist."""
    if os.path.exists(file_path):
        if flag_init:
            shutil.rmtree(file_path)
    else:
        flag_init = True

    print('initialization finished')
    return flag_init


def _value_iterator(sweep_axes):
    """Yield one tuple of per-axis value-tuples for each point in the sweep grid."""
    return itertools.product(
        *[list(zip(*axis['vals'])) for axis in sweep_axes]
    )


def _resolve_sweep_point(sweep_axes, params_val):
    """
    Map a sweep point to:
    - sweep_calls: {func: {arg_name: value}}  the instrument calls to make
    - sweep_dims:  {dim_name: value}          the shared-coord values this point sets
    """
    sweep_calls = {}
    sweep_dims = {}

    for axis, val_tuple in zip(sweep_axes, params_val):
        for i, func in enumerate(axis["func"]):
            sweep_calls.setdefault(func, {})[axis["arg_name"][i]] = val_tuple[i]
            sweep_dims[axis["dim_name"][i]] = val_tuple[i]

    return sweep_calls, sweep_dims


def _decorate_trace(trace, sweep_dims, static_coords):
    """
    Attach this sweep point to the trace Dataset:
    - cast every variable to complex
    - add each swept dim as a length-1 shared dimension (its current value)
    - attach static instrument params as scalar coordinates (no new dims)
    """
    trace = trace.astype(complex)

    # rename_map = {
    #     name: f"{inst_name}_{name}"
    #     for name in list(trace.data_vars) + list(trace.coords)
    # }
    # trace = trace.rename(rename_map)

    trace = trace.expand_dims({
        k: [np.atleast_1d(v).item() if np.atleast_1d(v).size == 1 else v]
        for k, v in sweep_dims.items()
    })

    trace = trace.assign_coords({
        k: (np.atleast_1d(v).item() if np.atleast_1d(v).size == 1 else v)
        for k, v in static_coords.items()
    })
    return trace


def _chunking(da_var, sweep_names):
    """Chunk swept dims by 64, keep every other dim as a single chunk."""
    return tuple(
        64 if dim in sweep_names else da_var.sizes[dim]
        for dim in da_var.dims
    )


def _init_zarr_store(file_path, trace, sweep_axes, sweep_dims, flag_init):
    """Build the full-size zarr template from the first trace."""
    ds_dummy = scfg.create_dummy(trace, sweep_axes)

    sweep_names = set(sweep_dims.keys())
    encoding = {
        name: {"chunks": _chunking(da_var, sweep_names)}
        for name, da_var in ds_dummy.data_vars.items()
    }

    if flag_init:
        ds_dummy.to_zarr(file_path, mode='w', zarr_format=3,
                         encoding=encoding, consolidated=False)