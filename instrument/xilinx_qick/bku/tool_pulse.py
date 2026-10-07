from qick import *
import numpy as np

def add_pls(ins, ch, name, t_stamp, idata, qdata, maxv=None, even_length=False):
    gencfg = ins.soccfg['gens'][ch]
    if maxv is None: maxv = ins.soccfg.get_maxv(ch)
    samps_per_clk = gencfg['samps_per_clk']

    # convert to integer number of fabric clocks
    if ins.USER_DURATIONS:
        if even_length:
            t_clk = np.array([2*ins.us2cycles(gen_ch=ch, us=x_/2) for x_ in t_stamp])
        else:
            t_clk = np.array([ins.us2cycles(gen_ch=ch, us=x_) for x_ in t_stamp])
    else:
        t_clk = np.round(t_stamp)

    # convert to number of samples
    t_clk *= samps_per_clk
    t_reg = np.arange(0, t_clk[-1])
    i_reg_ = np.interp(t_reg, t_clk, idata)
    q_reg_ = np.interp(t_reg, t_clk, qdata)
    
    i_reg = maxv * i_reg_/np.max(np.abs([i_reg_, q_reg_]).flatten())
    q_reg = maxv * q_reg_/np.max(np.abs([i_reg_, q_reg_]).flatten())

    ins.add_envelope(ch, name, idata=i_reg, qdata=q_reg)
