from .simulation import RabiSimulator, TrappedIonRabiSimulator
from .calibration import calibrate_pulse

# Optional gymnasium dependency is imported only when the environment is requested.
def __getattr__(name):
    if name=="TrappedIonCalibrationEnv":
        from .rl.environment import TrappedIonCalibrationEnv
        return TrappedIonCalibrationEnv
    raise AttributeError(name)
__all__=["RabiSimulator","TrappedIonRabiSimulator","calibrate_pulse"]
