# ML-Assisted Trapped Ion Pulse Calibration

**Automated calibration framework for trapped-ion quantum gates to compensate for laser intensity drifts using optimization and reinforcement learning.**

## Objective
Develop a robust, extensible framework for real-time calibration of trapped-ion Rabi pulses in the presence of hardware drifts (laser intensity, detuning, etc.).

## Key Features
- High-fidelity simulation using **Qiskit Dynamics**
- Gradient-free optimization (Nelder-Mead, COBYLA, etc.)
- Extensible **Deep Reinforcement Learning** environment (Gymnasium)
- Modular design for easy integration of new error models and control techniques

## Technologies
- **Python 3.9+**
- Qiskit & Qiskit Dynamics
- SciPy, NumPy
- Stable-Baselines3 (for DRL)
- Gymnasium

## Installation

```bash
git clone https://github.com/yourusername/ml-assisted-trapped-ion-calibration.git
cd ml-assisted-trapped-ion-calibration
pip install -e .[dev,rl]
