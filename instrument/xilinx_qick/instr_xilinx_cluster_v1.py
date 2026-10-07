import numpy as np
# from numpy.polynomial import Polynomial
# import matplotlib.ticker as mtick
# import matplotlib.pyplot as plt
# from matplotlib.ticker import MultipleLocator
#
import xarray as xr

import os
import sys

from qick import AveragerProgram
from qick import NDAveragerProgram

from instr_xilinx_v1 import XilinxProg

import asyncio

driver_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, driver_path)

class XilinxCluster:
    def __init__(self):
        self.cards = []
        self.pins_trig = []
        self.reps = 1
        self.params_dic = {}
        self.loop = asyncio.get_event_loop()

    def add_card(self, card, pin_trig=None):
        if (pin_trig == None):
            card.start_src = 'internal'
            self.master_card = card
        else:
            card.start_src = 'external'
            self.pins_trig.append(pin_trig)

        card.reps = self.reps
        self.cards.append(card)

    @property
    def reps(self):
        return self._reps

    @reps.setter
    def reps(self, value):
        self._reps = value
        for card in self.cards:
            card.reps = value

    def acquire(self):
        self.master_card.pins_trig = self.pins_trig
        _data_list = self.loop.run_until_complete(self.sync_acquire())

        data_set = []
        for idx_prog, _prog in enumerate(self.progs):
            res_data = _prog._raw2dataset(_data_list[idx_prog])
            data_set.append(res_data)

        data_set = xr.merge(data_set)
        return data_set

    async def wrap_round(self, prog):
        result = await self.loop.run_in_executor(None, prog.finish_round)
        return result

    async def sync_acquire(self):
        self.progs = []
        for card in self.cards:
            card.acquire(step_rounds=True)
            self.progs.append(card._prog_cache)

        while True:
            async with asyncio.TaskGroup() as tg:
                tasks = []
                for prog in self.progs:
                    tasks.append(tg.create_task(self.wrap_round(prog)))

            results = [task.result() for task in tasks]
            if not any(results):
                break
            if not all(results):
                raise RuntimeError(f"Some done, some not: {results}")

            for prog in self.progs:
                prog.prepare_round()

        data_list = []
        for prog in self.progs:
            expt_pts, i_data, q_data = prog.finish_acquire()

            if prog.cfg['single_shot']:
                _raw = prog.get_raw()
                i_data = [ch_raw[..., 0] for ch_raw in _raw]
                q_data = [ch_raw[..., 1] for ch_raw in _raw]
            raw_data = (expt_pts, i_data, q_data)

            data_list.append(raw_data)

        return data_list






