"""
Calibration module supporting both classical optimization and RL-based calibration
"""

import numpy as np
from typing import Dict, Union, Optional
from scipy.optimize import minimize
from .simulation import TrappedIonRabiSimulator
from .rl.environment import TrappedIonCalibrationEnv


def loss_function(params: np.ndarray,
                 simulator: TrappedIonRabiSimulator,
                 drift_factor: float) -> float:
    """Mean squared error for pi-pulse fidelity."""
    amplitude = params[0]
    result = simulator.simulate_rabi(amplitude=amplitude, drift_factor=drift_factor)
    return (1.0 - result['final_p1']) ** 2


def optimize_calibration(simulator: TrappedIonRabiSimulator,
                        drift_factor: float = 1.0,
                        initial_guess: float = 1.0,
                        method: str = 'Nelder-Mead') -> Dict:
    """Classical optimization-based calibration."""
    result = minimize(
        loss_function,
        [initial_guess],
        args=(simulator, drift_factor),
        method=method,
        tol=1e-12,
        options={'maxiter': 200}
    )
    
    optimal_amp = result.x[0]
    final_result = simulator.simulate_rabi(optimal_amp, drift_factor)
    
    return {
        'method': 'optimization',
        'optimal_amplitude': optimal_amp,
        'final_p1': final_result['final_p1'],
        'success': result.success,
        'iterations': result.nit,
        'drift_factor': drift_factor
    }


def rl_calibration(simulator: TrappedIonRabiSimulator,
                  model_path: str = "ti_calib_ppo_agent.zip",
                  max_steps: int = 20) -> Dict:
    """RL-based calibration using a trained agent."""
    try:
        from stable_baselines3 import PPO
        model = PPO.load(model_path)
    except Exception as e:
        raise RuntimeError(f"Could not load RL model: {e}")
    
    env = TrappedIonCalibrationEnv(simulator=simulator, max_steps=max_steps)
    obs, _ = env.reset()
    
    amplitudes = []
    p1_values = []
    
    for _ in range(max_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        amplitudes.append(info['amplitude'])
        p1_values.append(info['p1'])
        
        if terminated or truncated:
            break
    
    return {
        'method': 'reinforcement_learning',
        'optimal_amplitude': info['amplitude'],
        'final_p1': info['p1'],
        'steps_taken': len(p1_values),
        'drift_factor': info['drift'],
        'amplitude_history': amplitudes,
        'p1_history': p1_values
    }


def calibrate_pulse(simulator: TrappedIonRabiSimulator,
                   drift_factor: Optional[float] = None,
                   method: str = 'optimization',
                   **kwargs) -> Dict:
    """Unified calibration interface."""
    if drift_factor is None:
        drift_factor = np.random.uniform(0.85, 1.25)
    
    if method == 'optimization':
        return optimize_calibration(simulator, drift_factor, **kwargs)
    elif method == 'rl':
        return rl_calibration(simulator, **kwargs)
    else:
        raise ValueError(f"Unknown calibration method: {method}")
