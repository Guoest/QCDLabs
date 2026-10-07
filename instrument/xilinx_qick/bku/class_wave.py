import numpy as np
from scipy.interpolate import make_interp_spline
from dataclasses import dataclass, field
from collections import namedtuple
from itertools import compress

@dataclass
class wave:
    soc: 'QickSoc'
    dr_ch: int
    nqz: int

    length_cyl: int = 0
    items: list = field(default_factory=list)

    i_data: list = field(default_factory=list)
    q_data: list = field(default_factory=list)

    def add(self, name, t_data, s_data, interp_order=1):

        fun_i = make_interp_spline(t_data, np.real(s_data), k=interp_order)
        fun_q = make_interp_spline(t_data, np.imag(s_data), k=interp_order)

        start_cyl = np.round(self.soc.us2cycles(t_data[0])).astype(int)
        stop_cyl =  np.round(self.soc.us2cycles(t_data[-1])).astype(int)

        start_cyl_dac = np.round(self.soc.us2cycles(t_data[0], gen_ch=self.dr_ch) * self.soc['gens'][self.dr_ch]['samps_per_clk']).astype(int)
        stop_cyl_dac = np.round(self.soc.us2cycles(t_data[-1], gen_ch=self.dr_ch) * self.soc['gens'][self.dr_ch]['samps_per_clk']).astype(int)

        i_cyl = fun_i(np.linspace(t_data[0], t_data[-1], stop_cyl_dac-start_cyl_dac))
        q_cyl = fun_q(np.linspace(t_data[0], t_data[-1], stop_cyl_dac-start_cyl_dac))
        s_cyl = i_cyl + 1j * q_cyl

        if np.max(np.abs(s_cyl)) > 1:
            i_cyl = i_cyl / np.max(np.abs(s_cyl))
            q_cyl = q_cyl / np.max(np.abs(s_cyl))

        waveform = namedtuple('waveform',
                              ['name', 'start_cyl', 'stop_cyl', 'i_data', 'q_data']
                              )(name=name, start_cyl=start_cyl, stop_cyl=stop_cyl,
                                i_data=i_cyl * self.soc.get_maxv(gen_ch=self.dr_ch),
                                q_data=q_cyl * self.soc.get_maxv(gen_ch=self.dr_ch)
                                )

        self.items.append(waveform)

    def remove(self, names=None):
        mask = [(waveform.name in names) for waveform in self.items]
        self.items = list(compress(self.items, mask))
