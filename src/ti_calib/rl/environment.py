"""
Gymnasium Environment for ML-Assisted Trapped Ion Pulse Calibration
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from typing import Tuple, Dict, Optional
from ..simulation import TrappedIonRabiSimulator
from ..calibration import calibrate_pulse


class TrappedIonCalibrationEnv(gym.Env):
    """
    Reinforcement Learning Environment for calibrating trapped-ion Rabi pulses.
    
    The agent learns to adjust pulse amplitude to compensate for unknown laser intensity drifts.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"]}
    
    def __init__(self,
                 simulator: Optional[TrappedIonRabiSimulator] = None,
                 max_steps: int = 50,
                 drift_range: Tuple[float, float] = (0.85, 1.25),
                 target_fidelity: float = 0.999,
                 reward_scale: float = 100.0):
        
        super().__init__()
        
        self.simulator = simulator or TrappedIonRabiSimulator(
            levels=2, detuning=0.0, decoherence_rate=0.01
        )
        
        self.max_steps = max_steps
        self.drift_range = drift_range
        self.target_fidelity = target_fidelity
        self.reward_scale = reward_scale
        
        # Action: Continuous adjustment to pulse amplitude (delta)
        self.action_space = spaces.Box(
            low=-0.5, high=0.5, shape=(1,), dtype=np.float32
        )
        
        # Observation: 
        # [current_amplitude, estimated_drift, previous_p1, step_count_normalized]
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.5, 0.0, 0.0]),
            high=np.array([3.0, 1.5, 1.0, 1.0]),
            dtype=np.float32
        )
        
        self.current_drift = 1.0
        self.current_amplitude = 1.0
        self.previous_p1 = 0.0
        self.steps = 0
        self.reset()
    
    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> Tuple[np.ndarray, Dict]:
        """Reset environment with new random drift."""
        super().reset(seed=seed)
        
        self.current_drift = np.random.uniform(self.drift_range[0], self.drift_range[1])
        self.current_amplitude = 1.0  # Start with nominal amplitude
        self.previous_p1 = 0.0
        self.steps = 0
        
        observation = self._get_observation()
        return observation, {"drift": self.current_drift}
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """Apply action (amplitude adjustment) and return new state + reward."""
        self.steps += 1
        
        # Apply action: agent suggests delta to amplitude
        delta = float(action[0])
        self.current_amplitude = np.clip(self.current_amplitude + delta, 0.1, 3.0)
        
        # Simulate the pulse with current amplitude and hidden drift
        result = self.simulator.simulate_rabi(
            amplitude=self.current_amplitude,
            drift_factor=self.current_drift,
            duration=np.pi
        )
        
        self.previous_p1 = result['final_p1']
        
        # Compute reward
        fidelity_error = 1.0 - self.previous_p1
        reward = -fidelity_error * self.reward_scale
        
        # Bonus for high fidelity
        if self.previous_p1 >= self.target_fidelity:
            reward += 50.0
        
        # Penalty for too many steps
        if self.steps > self.max_steps * 0.8:
            reward -= 0.5 * self.steps
        
        observation = self._get_observation()
        terminated = self.previous_p1 >= self.target_fidelity
        truncated = self.steps >= self.max_steps
        
        info = {
            "drift": self.current_drift,
            "amplitude": self.current_amplitude,
            "p1": self.previous_p1,
            "fidelity_error": fidelity_error
        }
        
        return observation, reward, terminated, truncated, info
    
    def _get_observation(self) -> np.ndarray:
        """Return current observation vector."""
        return np.array([
            self.current_amplitude,
            self.current_drift,           # Agent shouldn't see true drift, but for training we can include
            self.previous_p1,
            self.steps / self.max_steps   # normalized progress
        ], dtype=np.float32)
    
    def render(self, mode="human"):
        """Simple text render."""
        print(f"Step: {self.steps:2d} | "
              f"Amplitude: {self.current_amplitude:.4f} | "
              f"Drift: {self.current_drift:.4f} | "
              f"P(|1>): {self.previous_p1:.5f}")
