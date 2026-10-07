import numpy as np
import xarray as xr
import itertools
import os
import shutil
import zarr
import dask.array as da
from tqdm import tqdm
import copy

def instr_status_coords(config_device):
    _instr_status_coords = {}
    for instance in config_device:
        inst_name = instance.name
        _keys = list(instance.status.keys())
        _vals = list(instance.status.values())      # ← 不再包成 [v]
        dim_names = [f"{inst_name}_{k}" for k in _keys]
        _instr_status_coords.update(zip(dim_names, _vals))
    return _instr_status_coords

def static_coords(_instr_status_coords, _sweep_axis_list):

    _sweep_keys = [
        _key
        for axis in _sweep_axis_list
        for _key in axis['dim_name']
    ]

    _static_coords = {
        k: v
        for k, v in _instr_status_coords.items()
        if k not in _sweep_keys
    }
    return _static_coords

def clean_name(name):
    parts = name.split('_')
    cleaned_parts = []
    for p in parts:
        if (p not in cleaned_parts) and (p != 'sweep'):
            cleaned_parts.append(p)
    return "_".join(cleaned_parts)

def sweep_axis_list(config_sweep):
    _sweep_axis_list = []

    for linked_sweep in config_sweep:

        _funcs, _keys, _vals, _names, _saves = [], [], [], [], []

        for individual_sweep in linked_sweep:

            if len(individual_sweep) == 3:
                _func, _key, _val = individual_sweep
                _save = True
            else:
                _func, _key, _val, _save = individual_sweep

            _name = clean_name(f"{_func.__self__.name}_{_func.__name__}_{_key}")

            _funcs.append(_func)
            _keys.append(_key)
            _vals.append(_val)
            _names.append(_name)
            _saves.append(_save)

        _sweep_axis = {'func': _funcs, 'arg_name': _keys, 'vals': _vals, 'dim_name': _names, 'save': _saves}

        _sweep_axis_list.append(_sweep_axis)
    return _sweep_axis_list


def create_dummy(_trace, _sweep_axis_list):
    """
    Build an all-NaN template Dataset spanning the full sweep grid, from the
    first trace. Multi-variable aware: each data variable keeps its own dims.

    Dim classification (by name):
    - swept dim (listed in _sweep_axis_list) -> use the full sweep grid
    - any other dim (instrument's own axis, e.g. freq; or a self-shared dim)
      -> use the coords from this first trace, unchanged
    """
    # full coordinate grid for every swept dim
    sweep_full = {}
    for _sweep_axis in _sweep_axis_list:
        for dim_name, vals in zip(_sweep_axis['dim_name'], _sweep_axis['vals']):
            sweep_full[dim_name] = np.unique(vals)
    sweep_names = set(sweep_full.keys())

    data_vars = {}
    coords = {}

    for var_name, da_var in _trace.data_vars.items():
        dims_full = {}
        for d in da_var.dims:
            if d in sweep_names:
                dims_full[d] = sweep_full[d]  # swept dim -> full grid
            else:
                dims_full[d] = da_var.coords[d].values  # own/shared dim -> as measured
            coords[d] = dims_full[d]

        shape = tuple(len(v) for v in dims_full.values())
        data_vars[var_name] = (
            tuple(dims_full.keys()),
            np.full(shape, np.nan, dtype=complex),
        )

    ds_dummy = xr.Dataset(data_vars, coords=coords)

    # carry over scalar / non-dimension coords (e.g. reps, static instrument params)
    for aux_key in (set(_trace.coords) - set(_trace.dims)):
        ds_dummy = ds_dummy.assign_coords({aux_key: _trace.coords[aux_key].values})

    return ds_dummy



