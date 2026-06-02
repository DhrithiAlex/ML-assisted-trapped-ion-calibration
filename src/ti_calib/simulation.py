import numpy as np
from scipy.integrate import solve_ivp
from typing import Tuple, Optional


class RabiSimulator:
    """Simulates trapped-ion Rabi oscillations with laser intensity drift."""
    
    def __init__(self, detuning: float = 0.0, decoherence_rate: float = 0.0):
        self.detuning = detuning
        self.decoherence_rate = decoherence_rate  # simple phenomenological decay
    
    def simulate_rabi(self, 
                     amplitude: float, 
                     drift_factor: float = 1.0,
                     duration: float = np.pi,
                     t_final: float = 10.0) -> Tuple[float, np.ndarray]:
        """
        Simulate driven two-level system.
        Returns final P(|1>) and time series.
        """
        effective_omega = amplitude * drift_factor
        
        def bloch_eq(t, y):
            x, y, z = y
            dx = -self.detuning * y - self.decoherence_rate * x
            dy = self.detuning * x + effective_omega * z - self.decoherence_rate * y
            dz = -effective_omega * y - self.decoherence_rate * (z + 1)
            return [dx, dy, dz]
        
        # Initial state |0>
        y0 = [0.0, 0.0, -1.0]
        
        sol = solve_ivp(bloch_eq, [0, t_final], y0, method='RK45', rtol=1e-8)
        
        # Final P(|1>) = (1 - z)/2
        final_p1 = (1 - sol.y[2, -1]) / 2
        return final_p1, sol.t, (1 - sol.y[2]) / 2  # return time and probability trajectory
