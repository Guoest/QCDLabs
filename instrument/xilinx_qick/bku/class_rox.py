from dataclasses import dataclass, field

@dataclass
class rox:
    soc: 'QickSoc'
    ro_ch: int
    frequency: float
    nqz: int= None

    dr_ch: int = 0

    def __post_init__(self):
        if self.nqz is None:
            self.nqz = 1 if self.frequency <= 9830.4 / 2 else 2

    @property
    def frequency_cyl(self):
        return self.soc.freq2reg(self.frequency, gen_ch=self.dr_ch, ro_ch=self.ro_ch)

