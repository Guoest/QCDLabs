import numpy as np
import xarray as xr
from qick import *
from qick.averager_program import AveragerProgram, QickSweep, merge_sweeps

import numpy as np
import xarray as xr
from qick import *
from qick.averager_program import AveragerProgram, QickSweep, merge_sweeps

class NDProg(NDAveragerProgram):
    def initialize_phases(self):
        self.phase_ref_q1 = 0

    def play_seq(self):
        cfg = self.cfg
        for dr_name in self.dr_names:
            dr = cfg[dr_name]

            reg = self.get_gen_reg(dr.dr_ch, "gain")
                # print(reg.__dict__)
            
            for waveform in dr.wave.items:
                self.set_pulse_registers(ch=dr.dr_ch,
                                         waveform=waveform.name,
                                         phrst=0,
                                         mode="oneshot")

                self.pulse(ch=dr.dr_ch, t=waveform.start_cyl)

        # modified sync_all with only DAC clocks, no ADC clocks
        self.synci(self.us2cycles(0.01))

    def initialize(self):
        cfg = self.cfg
        self.dr_names = []
        self.ro_names = []
        self.ro_chns = []
        self.ro_nqzs = []
        self.sw_names = []
        for val_key, val_x in cfg.items():
            if val_key[:3] == 'dr_':
                self.dr_names.append(val_key)
                self.declare_gen(ch=val_x.dr_ch, nqz=val_x.nqz)
                self.default_pulse_registers(ch=val_x.dr_ch,
                                             freq=val_x.frequency_cyl,
                                             gain=val_x.maxv,
                                             phase=val_x.phase_cyl,
                                             style='arb')

                for waveform in val_x.wave.items:
                    # print(waveform.name, val_x.dr_ch, len(waveform.i_data))
                    self.add_pulse(ch=val_x.dr_ch,
                                   name=waveform.name,
                                   idata=waveform.i_data,
                                   qdata=waveform.q_data)

                if val_x.rox.length != 0:
                    self.ro_names.append(val_key)
                    self.ro_chns.append(val_x.ro_ch)
                    self.ro_nqzs.append(val_x.nqz)

                    self.declare_readout(ch=val_x.ro_ch,
                                         length=val_x.rox.length_cyl,
                                         freq=val_x.rox.frequency,
                                         gen_ch=val_x.dr_ch)

            elif val_key[:3] == 'ro_':
                self.ro_names.append(val_key)
                self.ro_chns.append(val_x.ro_ch)
                self.declare_readout(ch=val_x.ro_ch,
                                     length=val_x.length_cyl,
                                     freq=val_x.frequency,
                                     gen_ch=val_x.dr_ch)


            elif val_key[:3] == 'sw_':
                self.sw_names.append(val_key)

                sws = []
                for val_sw in val_x.items:
                    var_name = 'sw_' + str(val_sw.dr_ch) + '_' + val_sw.var
                    setattr(self, var_name, self.get_gen_reg(val_sw.dr_ch, val_sw.var))
                    sws.append(QickSweep(self, getattr(self, var_name),
                                         val_sw.start, val_sw.stop, val_sw.expts))

                self.add_sweep(merge_sweeps(sws))

        self.synci(self.us2cycles(1))  # give processor some time to configure pulses

    def body(self):
        cfg = self.cfg

        self.trigger(adcs=self.ro_chns,
                     pins=self.ro_chns,
                     t=cfg[self.ro_names[0]].rox.delay_cyl) # wait # cycles after trigger

        self.initialize_phases()
        self.play_seq()
        self.wait_all()

        self.sync_all(cfg[self.ro_names[0]].rox.sleep_cyl)

    # %% data
    def acquire(self, soc, load_pulses=True, progress=True):
        cfg = self.cfg

        expt_pts, i_data, q_data = super().acquire(soc, load_pulses=load_pulses, progress=progress)
        _coords = [self.ro_chns, [cfg['reps']]]
        _dims = ["rox", "reps"]

        q_data = np.array(q_data)
        mask = (np.array(self.ro_nqzs) == 2)
        q_data[mask] = -q_data[mask]

        for _num, val_key in enumerate(self.sw_names[::-1]):
            _coords.append(np.squeeze(expt_pts[::-1][_num]))
            _dims.append(val_key[3:])

        res_data = xr.DataArray(np.array(i_data) + 1j*q_data,
                                coords=_coords,
                                dims=_dims,
                                name="IQ accumulated")

        # print(self.asm())

        return res_data
