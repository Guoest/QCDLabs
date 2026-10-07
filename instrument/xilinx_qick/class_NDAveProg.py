import numpy as np
import xarray as xr
from qick import *
from qick.averager_program import AveragerProgram, QickSweep, merge_sweeps

class NDProg(NDAveragerProgram):
    def initialize_phases(self):
        self.phase_ref_q1 = 0

    def play_seq(self):
        cfg = self.cfg
        dr_sequence = cfg['sq_dr']

        for dr_ch, pulse_list in dr_sequence.items():
            for _pulse in pulse_list:
                self.set_pulse_registers(ch=dr_ch,
                                         waveform=_pulse['name'],
                                         phrst=0,
                                         mode="oneshot")

                self.pulse(ch=dr_ch, t=_pulse['start_cyl'])

        self.synci(self.us2cycles(0.01))

    def initialize(self):
        cfg = self.cfg
        dr_sequence = cfg['sq_dr']
        ro_sequence = cfg['sq_ro']

        # self.dr_names = []
        # self.ro_names = []

        self.ro_chns = []
        self.ro_nqzs = []
        self.sw_names = []

        for val_key, val_x in cfg.items():
            if val_key[:3] == 'nt_':
                if (val_x.dr_ch in dr_sequence.keys()):
                    self.declare_gen(ch=val_x.dr_ch,
                                     nqz=val_x.dr_nqz)

                    self.default_pulse_registers(ch=val_x.dr_ch,
                                                 freq=val_x.dr_frequency_cyl,
                                                 gain=self.get_maxv(gen_ch=val_x.dr_ch),
                                                 phase=val_x.dr_phase_cyl,
                                                 style='arb')

                    dr_sq = dr_sequence[val_x.dr_ch]
                    _names = []
                    for _pulse in dr_sq:
                        if not(_pulse['name'] in _names):
                            _names.append(_pulse['name'])

                            self.add_pulse(ch=val_x.dr_ch,
                                            name=_pulse['name'],
                                            idata=_pulse['i_data'],
                                            qdata=_pulse['q_data'])

                if (val_x.ro_ch in ro_sequence.keys()):
                    self.ro_chns.append(val_x.ro_ch)
                    self.ro_nqzs.append(val_x.ro_nqz)

                    _ro_sq = ro_sequence[val_x.ro_ch]

                    self.declare_readout(ch=val_x.ro_ch,
                                         length=_ro_sq['length_adc_cyl'],
                                         freq=val_x.ro_frequency,
                                         gen_ch=val_x.dr_ch)


            elif val_key[:3] == 'sw_':
                sws = []
                for val_sw in val_x.items:
                    var_name = val_sw.label
                    self.sw_names.append([val_sw.dr_ch, val_sw.label])

                    setattr(self, var_name, self.get_gen_reg(val_sw.dr_ch, val_sw.var))
                    sws.append(QickSweep(self, getattr(self, var_name),
                                         val_sw.start, val_sw.stop, val_sw.expts))

                self.add_sweep(merge_sweeps(sws))

        self.synci(self.us2cycles(1))  # give processor some time to configure pulses

        if cfg["start_src"] == 'internal':
            self.trigger(pins=cfg['pins_trig'], t=0)
            self.synci(self.us2cycles(1))
        else:
            self.synci(self.us2cycles(cfg["sync_delay"]))

    def body(self):
        cfg = self.cfg
        ro_sequence = cfg['sq_ro']

        self.trigger(adcs=self.ro_chns,
                     t=ro_sequence['trig_cyl']  # wait # cycles after trigger
                     )

        self.initialize_phases()
        self.play_seq()
        self.wait_all()

        self.sync_all(ro_sequence['sleep_cyl'])

    # %% data
    def acquire(self, soc, start_src='internal', load_pulses=True, progress=True, step_rounds=False, single_shot=True):
        cfg = self.cfg

        if step_rounds:
            return super().acquire(soc, start_src=start_src, load_pulses=load_pulses, progress=progress, step_rounds=step_rounds)
        else:
            expt_pts, i_data, i_data = super().acquire(soc, start_src=start_src, load_pulses=load_pulses,
                                       progress=progress, step_rounds=step_rounds)

            if cfg['single_shot']:
                _raw = self.get_raw()
                i_data = [ch_raw[..., 0] for ch_raw in _raw]
                q_data = [ch_raw[..., 1] for ch_raw in _raw]

            raw_data = (expt_pts, i_data, q_data)
            return self._raw2dataset(raw_data)

    def _raw2dataset(self, raw_data):
        cfg = self.cfg
        expt_pts, i_data, q_data = raw_data

        _coords = []
        _dims = []
        for _num, val_key in enumerate(self.sw_names[::-1]):
            _ch = val_key[0]
            _var = val_key[1]

            _x = np.squeeze(expt_pts[::-1][_num])

            if 'gain' in _var:
                _x = _x/self.get_maxv(gen_ch=_ch)
            elif 'freq' in _var:
                _x = _x * 1e6

            _dims.append(cfg['name'] + '_' + _var)
            _coords.append(_x)

        _data_set = []
        for idx_data, idx_ro in enumerate(self.ro_chns):
            _i_data = np.array(i_data[idx_data]).squeeze()
            _q_data = np.array(q_data[idx_data]).squeeze()
            _iq_data = _i_data + 1j * _q_data

            if (idx_data==0) and cfg['single_shot']:
                _iq_data = _iq_data/cfg['sq_ro'][idx_ro]['length_adc_cyl']
                _dims.insert(0, cfg['name'] + '_reps')
                _coords.insert(0, np.arange(0, cfg['reps']-1e-6, 1).astype(int))

            dim_y = cfg['name'] + '_ch' + str(idx_ro) + "_iq"

            if len(_dims) == 0:
                _data_array = xr.DataArray(_iq_data.item(),
                                           name=dim_y)

            else:
                _data_array = xr.DataArray(_iq_data,
                                           coords=_coords,
                                           dims=_dims,
                                           name=dim_y)

            _data_set.append(_data_array)

        res_data = xr.merge(_data_set)
        if not cfg['single_shot']:
            res_data = res_data.assign_coords({cfg['name'] + '_reps': cfg['reps']})
        return res_data

