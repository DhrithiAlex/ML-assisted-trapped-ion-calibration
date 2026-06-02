import numpy as np
from scipy.optimize import minimize
from .simulation import RabiSimulator


def loss_function(params: np.ndarray, 
                 simulator: RabiSimulator, 
                 drift_factor: float,
                 target: str = "pi") -> float:
    """Loss for calibration."""
    amplitude = params[0]
    
    if target == "pi":
        p1, _, _ = simulator.simulate_rabi(amplitude, drift_factor, duration=np.pi)
        return (1.0 - p1) ** 2
    else:
        raise ValueError("Unknown target")


def calibrate_pulse(simulator: RabiSimulator,
                   drift_factor: float = 1.0,
                   initial_guess: float = 1.0,
                   method: str = 'Nelder-Mead') -> dict:
    """Perform gradient-free optimization to find optimal pulse amplitude."""
    
    result = minimize(
        loss_function,
        [initial_guess],
        args=(simulator, drift_factor),
        method=method,
        tol=1e-10
    )
    
    optimal_amp = result.x[0]
    final_p1, _, _ = simulator.simulate_rabi(optimal_amp, drift_factor)
    
    return {
        'optimal_amplitude': optimal_amp,
        'final_p1': final_p1,
        'success': result.success,
        'nit': result.nit,
        'drift_factor': drift_factor
    }
