from ti_calib.simulation import RabiSimulator
from ti_calib.calibration import calibrate_pulse

# Simulate hardware drift
drift = 1.12  # 12% effective Rabi amplitude drift

sim = RabiSimulator(detuning=0.0, decoherence_rate=0.02)

result = calibrate_pulse(sim, drift_factor=drift, initial_guess=1.0)

print(f"Drift: {(drift-1)*100:.1f}%")
print(f"Calibrated Amplitude: {result['optimal_amplitude']:.6f}")
print(f"Achieved P(|1>): {result['final_p1']:.6f}")
print(f"Success: {result['success']}")
