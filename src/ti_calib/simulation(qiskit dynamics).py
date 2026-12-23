"""Historical experimental backend superseded by the tested SciPy model.
Use ti_calib.simulation.TrappedIonRabiSimulator. This file is retained as a
compatibility import and does not claim to implement Qiskit Dynamics.
"""
from ti_calib.simulation import TrappedIonRabiSimulator
def create_simulator(detuning=0.,decoherence_rate=0.):
    return TrappedIonRabiSimulator(detuning=detuning,decoherence_rate=decoherence_rate)
