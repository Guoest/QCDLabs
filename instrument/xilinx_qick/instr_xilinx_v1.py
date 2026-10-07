import numpy as np
# from numpy.polynomial import Polynomial
# import matplotlib.ticker as mtick
# import matplotlib.pyplot as plt
# from matplotlib.ticker import MultipleLocator
#
# import xarray as xr

import os
import sys

driver_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, driver_path)

class XilinxProg:
    reps = 1
    soft_avgs = 1
    expts = 1
    ddr4 = False
    mr = False

    # from helper_plot import *

    def __init__(self, name='rfsoc4x2_1', ip_address="10.0.100.201", start_src = 'internal', port=8888, mode='AveragerProgram'):
        from qick.pyro import make_proxy
        soc, soccfg = make_proxy(ns_host=ip_address, ns_port=port, proxy_name=name)
        print(soccfg)

        self.name = name
        self.soc = soc
        self.soccfg = soccfg
        self.ip_address = ip_address
        self.port = port
        self.mode = mode

        self.start_src = start_src
        self.sync_delay = 0
        self.pins_trig = [0]

        self.single_shot = True

        self.sq_dr = {}
        self.sq_ro = {}

        self.params_dic = {}

    def register_sweep(self, fun, **defaults):
        if not hasattr(self, "_sweep_fun"):
            self._sweep_fun = {}

        for name, value in defaults.items():
            self._sweep_fun[name] = fun
            setattr(self, name, value)

            if np.isscalar(value):
                self.params_dic[name] = value

        fun(self, **defaults)

    def sweep(self, **kwargs):
        fun_dict = {}

        for name, value in kwargs.items():
            fun = self._sweep_fun[name]
            fun_dict.setdefault(fun, {})
            fun_dict[fun][name] = value

        for fun, args in fun_dict.items():
            fun(self, **args)

    @property
    def status(self):
        self.params_dic['sync_delay'] = self.sync_delay
        return self.params_dic

    # configuration
    @property
    def config(self):
        _cfg = {"name": self.name,
                "reps": self.reps,
                "soft_avgs": self.soft_avgs,
                "expts": self.expts,
                "ddr4": self.ddr4,
                "mr": self.mr,
                "start_src": self.start_src,
                "sync_delay": self.sync_delay,
                "pins_trig": self.pins_trig,
                "sq_dr": self.sq_dr,
                "sq_ro": self.sq_ro,
                "single_shot": self.single_shot}

        if (hasattr(self, '_config')):
            _cfg |= self._config

        return _cfg

    def add(self, **kwargs):
        if (not hasattr(self, '_config')):
            self._config = {}

        self._config.update(kwargs)

    # data
    def test(self, load_pulses=True, progress=True):
        from class_AveProg import Prog
        self._prog_cache = Prog(soccfg=self.soccfg, cfg=self.config)

        self.soc.reset_gens()  # clear any DC or periodic values on generators
        return self._prog_cache.test(self.soc, load_pulses=load_pulses, progress=progress)

    def acquire(self, load_pulses=True, progress=True, step_rounds=False):
        if self.mode == 'AveragerProgram':
            from class_AveProg import Prog
            self._prog_cache = Prog(soccfg=self.soccfg, cfg=self.config)
        elif self.mode == 'NDAveragerProgram':
            from class_NDAveProg import NDProg
            self._prog_cache = NDProg(soccfg=self.soccfg, cfg=self.config)

        self.soc.reset_gens()  # clear any DC or periodic values on generators
        return self._prog_cache.acquire(self.soc, start_src=self.start_src, load_pulses=load_pulses, progress=progress, step_rounds=step_rounds)

    def acquire_decimated(self, load_pulses=True, progress=True, step_rounds=False):
        from class_AveProg import Prog
        _cfg = self.config
        _cfg['reps'] = 1
        self._prog_cache = Prog(soccfg=self.soccfg, cfg=_cfg)

        self.soc.reset_gens()  # clear any DC or periodic values on generators
        return self._prog_cache.acquire_decimated(self.soc, start_src=self.start_src, load_pulses=load_pulses, progress=progress, step_rounds=step_rounds)
