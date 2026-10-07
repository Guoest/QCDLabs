import numpy as np
from scipy.interpolate import make_interp_spline
from dataclasses import dataclass, field
from collections import namedtuple
from itertools import compress
import yaml

@dataclass
class sequence:
    soc: 'QickSoc'
    pulse_kit: dict = field(default_factory=dict) # file path of the pulse definition
    pulse_kit_cyl: dict = field(default_factory=dict)  # file path of the pulse definition

    dr_sequence: dict = field(default_factory=dict)
    ro_sequence: dict = field(default_factory=dict)

    def __post_init__(self):
        self.ro_sequence['trig_cyl'] = np.inf
        self.ro_sequence['sleep_cyl'] = 0

    # dac
    def add_pulse(self, dr_ch, t, pulse_name):
        pulse_cyl = self.load_pulse(dr_ch, pulse_name)

        start_cyl = np.round(self.soc.us2cycles(t)).astype(int)
        pulse_cyl['start_cyl'] = start_cyl
        pulse_cyl['stop_cyl'] = start_cyl + pulse_cyl['length_cyl']

        # omit first point of pulse
        data_skip = self.soc['gens'][dr_ch]['samps_per_clk']

        pulse_cyl['i_data'] = pulse_cyl['i_data'][:-data_skip]
        pulse_cyl['q_data'] = pulse_cyl['q_data'][:-data_skip]
        del pulse_cyl['channel']

        self.dr_sequence.setdefault(dr_ch, [])
        if (len(self.dr_sequence[dr_ch]) > 0) and (start_cyl < self.dr_sequence[dr_ch][-1]['stop_cyl']):
            self.dr_sequence[dr_ch][-1] = pulse_cyl
        else:
            self.dr_sequence[dr_ch].append(pulse_cyl)

    def load_pulse(self, dr_ch, pulse_name):
        _pulse = self.pulse_kit[pulse_name]

        t_data = _pulse['t_data']
        t_data = t_data - t_data[0]
        s_data = _pulse['s_data']

        fun_i = make_interp_spline(t_data, np.real(s_data), k=1)
        fun_q = make_interp_spline(t_data, np.imag(s_data), k=1)

        length_cyl = np.round(self.soc.us2cycles(t_data[-1])).astype(int)
        length_cyl_dac = np.round(self.soc.us2cycles(t_data[-1], gen_ch=dr_ch) * self.soc['gens'][dr_ch]['samps_per_clk']).astype(int)

        t_new = np.linspace(0, t_data[-1], length_cyl_dac)
        i_cyl = fun_i(t_new)
        q_cyl = fun_q(t_new)
        s_cyl = i_cyl + 1j * q_cyl

        if 'df_mhz' in _pulse.keys():
            df_mhz = _pulse['df_mhz']
            s_cyl = s_cyl * np.exp(1j * (2 * np.pi) * df_mhz * t_new)

        if np.max(np.abs(s_cyl)) > 1:
            s_cyl = s_cyl / np.max(np.abs(s_cyl))

        pulse_cyl = {'name': pulse_name,
                     'channel': dr_ch,
                    'i_data': np.real(s_cyl) * self.soc.get_maxv(gen_ch=dr_ch),
                    'q_data': np.imag(s_cyl) * self.soc.get_maxv(gen_ch=dr_ch),
                    'length_us': t_data[-1],
                    'length_cyl': length_cyl
                    }

        self.pulse_kit_cyl[pulse_name] = pulse_cyl

        return pulse_cyl

    # adc
    def add_measure(self, ro_ch, t_us, length_us):
        start_cyl = np.round(self.soc.us2cycles(t_us-0.3)).astype(int)
        length_cyl = np.round(self.soc.us2cycles(length_us)).astype(int)
        stop_cyl = start_cyl + length_cyl

        length_adc_cyl = np.round(self.soc.us2cycles(length_us, ro_ch=ro_ch)).astype(int)

        self.ro_sequence.setdefault(ro_ch, [])
        self.ro_sequence[ro_ch] = {'start_cyl': start_cyl,
                                   'stop_cyl': stop_cyl,
                                   'length_us': length_us,
                                   'length_cyl': length_cyl,
                                   'length_adc_cyl': length_adc_cyl}

        if start_cyl < self.ro_sequence['trig_cyl']:
            self.ro_sequence['trig_cyl'] = start_cyl

    def add_sleep(self, length):
        length_cyl = np.round(self.soc.us2cycles(length)).astype(int)
        self.ro_sequence['sleep_cyl'] = length_cyl
