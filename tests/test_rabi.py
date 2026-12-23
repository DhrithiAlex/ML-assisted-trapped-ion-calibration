import unittest
import numpy as np
from ti_calib import RabiSimulator, TrappedIonRabiSimulator, calibrate_pulse

class TestRabi(unittest.TestCase):
    def test_resonant(self):
        s=RabiSimulator()
        for a,t,expected in [(0,np.pi,0),(1,np.pi/2,.5),(1,np.pi,1),(1,2*np.pi,0)]:
            self.assertAlmostEqual(s.simulate_rabi(a,duration=t)[0],expected,places=8)
    def test_detuning(self):
        delta=.4; omega=.7;t=1.3
        s=RabiSimulator(detuning=delta);f=np.hypot(omega,delta)
        self.assertAlmostEqual(s.simulate_rabi(omega,duration=t)[0],(omega/f)**2*np.sin(f*t/2)**2,places=8)
    def test_pulse_ends(self):
        s=RabiSimulator()
        self.assertAlmostEqual(s.simulate_rabi(1,duration=np.pi/2,t_final=5)[0],.5,places=8)
    def test_relaxation(self):
        s=RabiSimulator(decoherence_rate=.1)
        p0=s.simulate_rabi(1,duration=np.pi)[0]
        self.assertAlmostEqual(s.simulate_rabi(1,duration=np.pi,t_final=np.pi+2)[0],p0*np.exp(-.2),places=8)
    def test_calibration(self):
        result=calibrate_pulse(RabiSimulator(),drift_factor=1.12)
        self.assertAlmostEqual(result['optimal_amplitude'],1/1.12,places=3)
        self.assertGreater(result['final_p1'],.99999)
    def test_adapter(self):
        s=TrappedIonRabiSimulator()
        self.assertAlmostEqual(s.simulate_rabi(1)['final_p1'],1,places=8)
