import numpy as np
from dataclasses import dataclass, field
import sys
import os

class_path = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, class_path)

@dataclass
class net:
    soc: 'QickSoc'
    dr_ch: int
    dr_frequency: float
    dr_phase: float = 0.0
    # dr_nqz: int= None

    ro_ch: int = None
    ro_frequency: float = None
    # ro_nqz: int = None

    # def __post_init__(self):
    #     if self.dr_nqz is None:
    #         self.dr_nqz = 1 if self.dr_frequency <= 9830.4 / 2 else 2
    #
    #     if self.ro_nqz is None:
    #         self.ro_nqz = 1 if self.ro_frequency <= 9830.4 / 2 else 2

    @property
    def maxv(self):
        return np.round(self.soc.get_maxv(gen_ch=self.dr_ch)).astype(int)

    # @property
    # def maxdbm(self):
    #     return 20 * np.log10(self.gain) - 10

    @property
    def dr_phase_cyl(self):
        return self.soc.deg2reg(self.dr_phase, gen_ch=self.dr_ch)

    @property
    def dr_nqz(self):
        if (self.dr_frequency <= 9830.4 / 2):
            return 1
        else:
            return 2

    @property
    def ro_nqz(self):
        if (self.ro_frequency <= 9830.4 / 2):
            return 1
        else:
            return 2

    @property
    def dr_frequency_cyl(self):
        return self.soc.freq2reg(self.dr_frequency, gen_ch=self.dr_ch, ro_ch=self.ro_ch)

    @property
    def ro_frequency_cyl(self):
        return self.soc.freq2reg(self.ro_frequency, gen_ch=self.dr_ch, ro_ch=self.ro_ch)
