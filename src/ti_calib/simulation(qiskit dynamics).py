"""
Qiskit Dynamics based Rabi Simulator for Trapped Ion Pulse Calibration
"""

import numpy as np
from typing import Tuple, Optional, Dict
from qiskit_dynamics import Solver
from qiskit_dynamics.signals import Constant
from qiskit.quantum_info import Statevector
import qiskit_dynamics as dynamics


class TrappedIonRabiSimulator:
    """
    High-fidelity trapped-ion Rabi oscillation simulator using Qiskit Dynamics.
    Supports laser intensity drift, detuning, and basic decoherence.
    """
    
    def __init__(self, 
                 levels: int = 2,
                 detuning: float = 0.0,
                 decoherence_rate: float = 0.0,
                 rabi_freq_max: float = 1.0):
        
        self.levels = levels
        self.detuning = detuning
        self.decoherence_rate = decoherence_rate
        self.rabi_freq_max = rabi_freq_max
        
        # Build the drift Hamiltonian (diagonal)
        self.H0 = np.diag([0.0] + [detuning] * (levels - 1))
        
        # Build the drive operator (raising/lowering, simplified for two-level initially)
        self.drive_op = np.zeros((levels, levels), dtype=complex)
        self.drive_op[0, 1] = 1.0
        self.drive_op[1, 0] = 1.0  # Real part for simplicity
    
    def simulate_rabi(self,
                     amplitude: float,
                     drift_factor: float = 1.0,
                     duration: float = np.pi,
                     t_final: Optional[float] = None,
                     n_points: int = 200) -> Dict:
        """
        Simulate Rabi oscillation with drift.
        
        Returns:
            Dict containing final P(|1>), time series, and probability trajectory
        """
        if t_final is None:
            t_final = duration * 1.2  # Simulate a bit longer than pulse duration
        
        # Effective Rabi frequency with drift
        effective_amplitude = amplitude * drift_factor * self.rabi_freq_max
        
        # Time-dependent Hamiltonian: H(t) = H0 + effective_amplitude * cos(ωt) * drive_op
        # For rotating frame, we use constant drive
        def hamiltonian(t):
            return self.H0 + effective_amplitude * self.drive_op
        
        # Create solver
        solver = Solver(
            static_hamiltonian=self.H0,
            hamiltonian_operators=[self.drive_op],
            hamiltonian_signals=[Constant(effective_amplitude)],
            rotating_frame=self.H0
        )
        
        # Initial state |0>
        y0 = Statevector.from_label('0' * (self.levels - 1) + '0') if self.levels == 2 else np.zeros(self.levels, dtype=complex)
        y0[0] = 1.0
        
        # Solve
        solution = solver.solve(t_span=[0, t_final], y0=y0, method='DOP853', rtol=1e-8, atol=1e-10)
        
        # Extract probability of |1>
        probs = np.abs(solution.y[1, :])**2 if self.levels == 2 else np.abs(solution.y[1, :])**2
        
        final_p1 = probs[-1]
        
        return {
            'final_p1': final_p1,
            'time': solution.t,
            'p1_trajectory': probs,
            'amplitude': amplitude,
            'drift_factor': drift_factor,
            'effective_rabi_freq': effective_amplitude
        }


# Simple wrapper for backward compatibility
def create_simulator(detuning: float = 0.0, decoherence_rate: float = 0.0):
    return TrappedIonRabiSimulator(
        levels=2,
        detuning=detuning,
        decoherence_rate=decoherence_rate
    )
