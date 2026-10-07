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

    if os.path.exists(file_path):
        if flag_init:
            shutil.rmtree(file_path)
    else:
        flag_init = True

    print('initialization finished')

    # flag_init = True
    inst_name = get_trace.__self__.name

    _instr_status_coords = scfg.instr_status_coords(config_device) # name: value
    _sweep_axis_list = scfg.sweep_axis_list(config_sweep)
    _static_coords = scfg.static_coords(_instr_status_coords, _sweep_axis_list)

    sweep_shape = [
        len(axis['vals'][0])
        for axis in _sweep_axis_list
    ]
    total_steps = np.prod(sweep_shape)

    idx_iters = itertools.product(
        *[
            range(n)
            for n in sweep_shape
        ]
    )

    value_iters = itertools.product(
        *[
        list(zip(*axis['vals']))
        for axis in _sweep_axis_list
        ]
    )

    params_coords = copy.deepcopy(_static_coords)

    with tqdm(total=total_steps) as pbar:
        for params_idx, params_val in zip(idx_iters, value_iters):

            fun_dict = {}
            sweep_dims = {}

            for ax, val_tuple in zip(_sweep_axis_list, params_val):
                for i, func in enumerate(ax["func"]):
                    if func not in fun_dict:
                        fun_dict[func] = {}

                    fun_dict[func][ax["arg_name"][i]] = val_tuple[i]
                    sweep_dims[ax["dim_name"][i]] = val_tuple[i]

            params_coords.update(sweep_dims)

            for func, kwargs in fun_dict.items():
                # print("sweep calling", func.__name__, "with", kwargs)

                func(**kwargs)

            _trace = get_trace().astype(complex)
            _trace = _trace.rename(
                    {
                        dim:
                            f"{inst_name}_{dim}"
                        for dim in _trace.dims
                    }
                )

            _trace = _trace.expand_dims({
                k: [np.atleast_1d(v).item() if np.atleast_1d(v).size == 1 else v]
                for k, v in params_coords.items()
            })

            # print(list(sweep_dims.keys()))

            if pbar.n == 0:
                chunks = []
                for dim in _trace.dims:
                    if dim in list(sweep_dims.keys()):
                        chunks.append(64)
                    else:
                        chunks.append(len(_trace.coords[dim]))

                ds_dummy = scfg.create_dummy(_trace, _sweep_axis_list)

                if flag_init:
                    ds_dummy.to_zarr(
                        file_path,
                        mode='w',
                        zarr_format=3,
                        encoding = {_trace.name: {"chunks": chunks}},
                        consolidated = False
                    )

                    flag_init = False

                ds = xr.open_zarr(file_path, consolidated=False).load()

                for dim in ds_dummy.dims:
                    coords = np.union1d(ds.coords[dim], ds_dummy.coords[dim].values)
                    ds = ds.reindex({dim: coords})

                ds.to_zarr(
                    file_path,
                    mode='w',
                    zarr_format=3,
                    encoding={_trace.name: {"chunks": chunks}},
                    consolidated = False
                )

                ds = xr.open_zarr(file_path, consolidated=False)

            # update region
            _trace = _trace.transpose(*ds[_trace.name].dims)
            ds_new = _trace.to_dataset(name=_trace.name)

            region = {}
            for dim in ds[_trace.name].dims:
                zarr_coord = np.asarray(ds.coords[dim].values)
                new_coord = np.asarray(_trace.coords[dim].values)

                idx = np.where(np.isin(zarr_coord, new_coord))[0]
                region[dim] = slice(idx.min(), idx.max() + 1)

            ds_new.reset_coords(drop=True).to_zarr(
                                                file_path,
                                                region=region,
                                                zarr_format=3,
                                                consolidated = False
                                                )

            pbar.update(1)
