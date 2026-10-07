from dataclasses import dataclass, field
from collections import namedtuple
import numpy as np

@dataclass
class sweep:
    soc: 'QickSoc'
    items: list = field(default_factory=list)

    def add(self, dr_ch, var, start, stop, expts, label):
        if var == 'gain':
            _start = np.round(start * self.soc.get_maxv(gen_ch=dr_ch)).astype(int)
            _stop = np.round(stop * self.soc.get_maxv(gen_ch=dr_ch)).astype(int)

        else:
            _start = start
            _stop = stop

        _sweep = namedtuple('sweep', ['dr_ch', 'var', 'start', 'stop', 'expts', 'label'])(dr_ch=dr_ch,
                                                                               var=var,
                                                                               start=_start,
                                                                               stop=_stop,
                                                                               expts=expts,
                                                                               label=label)

        self.items.append(_sweep)