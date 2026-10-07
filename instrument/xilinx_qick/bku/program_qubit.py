from qick import *

import numpy as np

import tool_pulse as tpls

# AveragerProgram is basic
# RAveragerProgram allows 1d sweep


class simple(AveragerProgram):
    def initialize(self):
        cfg=self.cfg   
        self.declare_gen(ch=cfg["gen_readout_ch"], nqz=1)

        for ch in [0,1]: 
            self.declare_readout(ch=ch, 
                                 length=cfg["ro_readout_length"],
                                 freq=cfg["gen_readout_freq"], 
                                 gen_ch=cfg["gen_readout_ch"])
        
        readout_freq = self.freq2reg(cfg["gen_readout_freq"], 
                             gen_ch=cfg["gen_readout_ch"], 
                             ro_ch=cfg["ro_readout_ch"])  # convert frequency to dac frequency (ensuring it is an available adc frequency)
        
        readout_phase = self.deg2reg(cfg["gen_readout_phase"], 
                             gen_ch=cfg["gen_readout_ch"])
        
        self.default_pulse_registers(ch=cfg["gen_readout_ch"], 
                                     freq=readout_freq, 
                                     phase=readout_phase, 
                                     gain=cfg["gen_readout_gain"])
        
        tpls.add_pls(self, 
                     ch=cfg["gen_readout_ch"], 
                     name="readout", 
                     t_stamp = cfg["gen_readout_t_stamp"],
                     idata=cfg["gen_readout_idata"],
                     qdata=cfg["gen_readout_qdata"]
                )        
        
        self.synci(500)  # give processor some time to configure pulses
    
    def body(self):
        cfg=self.cfg   
        
        self.trigger(adcs = [0,1],
                    adc_trig_offset=cfg["ro_readout_cutoff"])
        
        self.set_pulse_registers(ch=cfg["gen_readout_ch"], 
                                 style="arb", 
                                 waveform="readout")
        self.pulse(ch=cfg["gen_readout_ch"], t=0)
        
        self.wait_all()
        self.sync_all(self.us2cycles(cfg["gen_qubit_relax"]))  
        
        
class readout_spectroscopy(RAveragerProgram):
    def initialize(self):
        cfg=self.cfg   
        self.declare_gen(ch=cfg["gen_readout_ch"], nqz=1)

        for ch in [0,1]: 
            self.declare_readout(ch=ch, 
                                 length=cfg["ro_readout_length"],
                                 freq=cfg["gen_readout_freq"], 
                                 gen_ch=cfg["gen_readout_ch"])

        readout_freq = self.freq2reg(cfg["gen_readout_freq"], 
                             gen_ch=cfg["gen_readout_ch"], 
                             ro_ch=cfg["ro_readout_ch"])  # convert frequency to dac frequency (ensuring it is an available adc frequency)
        
        readout_phase = self.deg2reg(cfg["gen_readout_phase"], 
                             gen_ch=cfg["gen_readout_ch"])
        
        self.register_readout = self.ch_page(cfg["gen_readout_ch"])
        self.register_readout_var = self.sreg(cfg["gen_readout_ch"], "gain")
        
        if cfg["param_sweep"] == "gen_readout_gain":
            self.register_readout_start = self.freq2reg(cfg["start"], 
                                            gen_ch=cfg["gen_readout_ch"], 
                                            ro_ch=cfg["ro_readout_ch"])  # get start/step frequencies

            self.register_readout_step =self.freq2reg(cfg["step"], 
                                           gen_ch=cfg["gen_readout_ch"], 
                                           ro_ch=cfg["ro_readout_ch"])
            
            
        else:
            cfg["start"] = cfg["gen_readout_gain"]
            cfg["step"] = 0
            cfg["expts"] = 1
            
            self.register_readout_start = cfg["start"]
            self.register_readout_step = cfg["step"]

        
        self.default_pulse_registers(ch=cfg["gen_readout_ch"], 
                                         freq=readout_freq, 
                                         phase=readout_phase, 
                                         gain=self.register_readout_start)
        
        tpls.add_pls(self, 
                     ch=cfg["gen_readout_ch"], 
                     name="readout", 
                     t_stamp = cfg["gen_readout_t_stamp"],
                     idata=cfg["gen_readout_idata"],
                     qdata=cfg["gen_readout_qdata"]
                )
        
        self.synci(500)  # give processor some time to configure pulses
    
    def body(self):
        cfg=self.cfg   
        
        self.trigger(adcs = [0,1],
                    adc_trig_offset=cfg["ro_readout_cutoff"])
        
        self.set_pulse_registers(ch=cfg["gen_readout_ch"], 
                                 style="arb", 
                                 waveform="readout")
        self.pulse(ch=cfg["gen_readout_ch"], t=0)
        
        self.wait_all()
        self.sync_all(self.us2cycles(cfg["gen_qubit_relax"]))     
        
    def update(self):
        self.mathi(self.register_readout, self.register_readout_var, self.register_readout_var, '+', self.register_readout_step) 
        
        
class two_tone_spectroscopy(readout_spectroscopy):
    def initialize(self):        
        cfg=self.cfg   
        
        # declare dac
        self.declare_gen(ch=cfg["gen_qubit_ch"], nqz=1)
        self.declare_gen(ch=cfg["gen_readout_ch"], nqz=1)

        # declare adc
        for ch in [0,1]:
            self.declare_readout(ch=ch, 
                                 length=cfg["ro_readout_length"],
                                 freq=cfg["gen_readout_freq"], 
                                 gen_ch=cfg["gen_readout_ch"])
        
        # declare qubit pulse
        qubit_length = self.us2cycles(cfg["gen_qubit_length"], 
                                      gen_ch=cfg["gen_qubit_ch"])
        
        qubit_freq = self.freq2reg(cfg["gen_qubit_freq_ge"], 
                                 gen_ch=cfg["gen_qubit_ch"], 
                                 ro_ch=cfg["ro_readout_ch"]) 
        
        qubit_phase = self.deg2reg(cfg["gen_qubit_phase"], 
                             gen_ch=cfg["gen_qubit_ch"])
        
        self.register_qubit = self.ch_page(cfg["gen_qubit_ch"])     
        
        if cfg["param_sweep"] == "gen_qubit_freq_ge":
            self.register_qubit_var = self.sreg(cfg["gen_qubit_ch"], "freq")

            self.register_qubit_start = self.freq2reg(cfg["start"], 
                                        gen_ch=cfg["gen_qubit_ch"], 
                                        ro_ch=cfg["ro_readout_ch"])  

            self.register_qubit_step =self.freq2reg(cfg["step"], 
                                       gen_ch=cfg["gen_qubit_ch"], 
                                       ro_ch=cfg["ro_readout_ch"])
        
            self.set_pulse_registers(ch=cfg["gen_qubit_ch"], 
                                     style="const", 
                                     freq= self.register_qubit_start, 
                                     phase=qubit_phase, 
                                     gain=cfg["gen_qubit_gain"],
                                     length=cfg["gen_qubit_length"])
            
        elif cfg["param_sweep"] == "gen_qubit_gain":
            self.register_qubit_var = self.sreg(cfg["gen_qubit_ch"], "gain")
            self.register_qubit_start = cfg["start"]
            self.register_qubit_step = cfg["step"]

            self.set_pulse_registers(ch=cfg["gen_qubit_ch"], 
                                     style="const", 
                                     freq= qubit_freq, 
                                     phase=qubit_phase, 
                                     gain=self.register_qubit_start,
                                     length=cfg["gen_qubit_length"])
            
            
        else:
            self.register_qubit_var = self.sreg(cfg["gen_qubit_ch"], "gain")
            
            cfg["start"] = cfg["gen_qubit_gain"]
            cfg["step"] = 0
            cfg["expts"] = 1
            
            self.register_qubit_start = cfg["start"]
            self.register_qubit_step = cfg["step"]
            
            self.set_pulse_registers(ch=cfg["gen_qubit_ch"], 
                                     style="const", 
                                     freq= qubit_freq, 
                                     phase=qubit_phase, 
                                     gain=cfg["gen_qubit_gain"],
                                     length=cfg["gen_qubit_length"])
            
        # declare readout pulse
        readout_freq = self.freq2reg(cfg["gen_readout_freq"], 
                             gen_ch=cfg["gen_readout_ch"], 
                             ro_ch=cfg["ro_readout_ch"])  
        
        readout_phase = self.deg2reg(cfg["gen_readout_phase"], 
                             gen_ch=cfg["gen_readout_ch"])
        
        self.default_pulse_registers(ch=cfg["gen_readout_ch"], 
                                     freq=readout_freq, 
                                     phase=readout_phase, 
                                     gain=cfg["gen_readout_gain"])
        
        tpls.add_pls(self, 
                     ch=cfg["gen_readout_ch"], 
                     name="readout", 
                     t_stamp = cfg["gen_readout_t_stamp"],
                     idata=cfg["gen_readout_idata"],
                     qdata=cfg["gen_readout_qdata"]
                )
        
        self.synci(500)  # give processor some time to configure pulses
    
    def body(self):
        cfg=self.cfg   
       
        self.pulse(ch=self.cfg["gen_qubit_ch"])  #play probe pulse
        self.sync_all(self.us2cycles(0.05)) # align channels and wait 50ns

        # readout pulse and measurement
        self.trigger(adcs = [0,1],
                    adc_trig_offset=cfg["ro_readout_cutoff"])
        
        self.set_pulse_registers(ch=cfg["gen_readout_ch"], 
                                 style="arb", 
                                 waveform="readout")
        self.pulse(ch=cfg["gen_readout_ch"], t=0)
        
        self.wait_all()
        self.sync_all(self.us2cycles(cfg["gen_qubit_relax"]))  
        
#         self.measure(pulse_ch=cfg["gen_readout_ch"], 
#              adcs=[0,1],
#              adc_trig_offset=cfg["ro_readout_cutoff"],
#              wait=True,
#              syncdelay=self.us2cycles(cfg["gen_qubit_relax"]))    
        
    def update(self):
        self.mathi(self.register_qubit, self.register_qubit_var, self.register_qubit_var, '+', self.register_qubit_step) 
        
    def acquire_single_shot(self,soc, progress=False):
        super().acquire(soc, progress=progress)
        return self.collect_shots()
        
    def collect_shots(self):
        # print(np.shape(self.get_raw()))
        # [channel, expts, reps, 1, i/q]
        shots_i0=self.get_raw()[0][:,:,0,0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['gen_readout_length']
        shots_q0=self.get_raw()[0][:,:,0,1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['gen_readout_length']
        shots_i1=self.get_raw()[1][:,:,0,0].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['gen_readout_length']
        shots_q1=self.get_raw()[1][:,:,0,1].reshape((self.cfg["expts"],self.cfg["reps"]))/self.cfg['gen_readout_length']
        return shots_i0,shots_q0,shots_i1,shots_q1
    
class simple_characterization(readout_spectroscopy):
    def initialize(self):        
        cfg=self.cfg   
        
        self.register_qubit=self.ch_page(cfg["gen_qubit_ch"]) 
        self.register_qubit_wait = 3
        self.regwi(self.register_qubit, self.register_qubit_wait, cfg["start"])
        
        if cfg["param_sweep"] == "T2":
            self.register_qubit_phase=self.sreg(cfg["gen_qubit_ch"], "phase")
            self.register_qubit_phase_2 = 4
            self.regwi(self.register_qubit, self.register_qubit_phase_2, 4)
        
        # declare dac
        self.declare_gen(ch=cfg["gen_qubit_ch"], nqz=1)
        self.declare_gen(ch=cfg["gen_readout_ch"], nqz=1)

        # declare adc
        for ch in [0,1]:
            self.declare_readout(ch=ch, 
                                 length=cfg["ro_readout_length"],
                                 freq=cfg["gen_readout_freq"], 
                                 gen_ch=cfg["gen_readout_ch"])
        
        # declare qubit pulse
        qubit_length = self.us2cycles(cfg["gen_qubit_length"], 
                                      gen_ch=cfg["gen_qubit_ch"])
        
        qubit_freq = self.freq2reg(cfg["gen_qubit_freq_ge"], 
                                 gen_ch=cfg["gen_qubit_ch"], 
                                 ro_ch=cfg["ro_readout_ch"]) 
        
        self.qubit_phase = self.deg2reg(cfg["gen_qubit_phase"], 
                             gen_ch=cfg["gen_qubit_ch"]) 
        
        self.set_pulse_registers(ch=cfg["gen_qubit_ch"], 
                                     style="const", 
                                     freq= qubit_freq, 
                                     phase=self.qubit_phase, 
                                     gain=cfg["gen_qubit_gain"],
                                     length=cfg["gen_qubit_length"])
            
        # declare readout pulse
        readout_freq = self.freq2reg(cfg["gen_readout_freq"], 
                             gen_ch=cfg["gen_readout_ch"], 
                             ro_ch=cfg["ro_readout_ch"])  
        
        readout_phase = self.deg2reg(cfg["gen_readout_phase"], 
                             gen_ch=cfg["gen_readout_ch"])
        
        self.default_pulse_registers(ch=cfg["gen_readout_ch"], 
                                     freq=readout_freq, 
                                     phase=readout_phase, 
                                     gain=cfg["gen_readout_gain"])
        
        tpls.add_pls(self, 
                     ch=cfg["gen_readout_ch"], 
                     name="readout", 
                     t_stamp = cfg["gen_readout_t_stamp"],
                     idata=cfg["gen_readout_idata"],
                     qdata=cfg["gen_readout_qdata"]
                )
        
        if cfg["pre_selection"]:
            self.regwi(0,1,cfg["threshold"])
            self.regwi(0,2,cfg["number"])
        
        self.synci(500)  # give processor some time to configure pulses
    
    def body(self):
        cfg=self.cfg   

        self.pulse(ch=self.cfg["qubit_ch"])  #play probe pulse
        if cfg["param_sweep"] == "T2":
            self.mathi(self.register_qubit, self.register_qubit_phase, self.register_qubit_phase, self.register_qubit_phase_2)

        self.sync_all()
        self.sync(self.register_qubit, self.register_qubit_wait)
        
        if cfg["param_sweep"] == "T2":
            self.pulse(ch=self.cfg["gen_qubit_ch"])  #play probe pulse
            self.sync_all(self.us2cycles(0.05))
        
        # readout pulse and measurement
        self.trigger(adcs = [0,1],
                    adc_trig_offset=cfg["ro_readout_cutoff"])
        
        self.set_pulse_registers(ch=cfg["gen_readout_ch"], 
                                 style="arb", 
                                 waveform="readout")
        
        if cfg["pre_selection"]:
            self.condj(0,2,'<',1,'LABEL') 
            self.pulse(ch=cfg["gen_readout_ch"], t=0)
            self.label('LABEL')
        else:
            self.pulse(ch=cfg["gen_readout_ch"], t=0)

        self.wait_all()
        self.sync_all(self.us2cycles(cfg["gen_qubit_relax"]))  
        
    def update(self):
        self.mathi(self.register_qubit, self.register_qubit_wait, self.register_qubit_wait, '+', self.us2cycles(self.cfg["step"])) 
        if self.cfg["param_sweep"] == "T2":
            self.mathi(self.register_qubit, self.register_qubit_phase_2, self.register_qubit_phase_2, '+', self.cfg["phase_step"])
