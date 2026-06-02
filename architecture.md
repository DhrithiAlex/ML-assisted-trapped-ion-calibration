# ML-Assisted Trapped Ion Pulse Calibration - Architecture & Design

## Project Overview
This framework provides a complete research and development environment for automated calibration of trapped-ion quantum gates, focusing on compensating laser intensity drifts using both classical optimization and modern reinforcement learning.

## Core Components

### 1. Simulation Layer (`simulation.py`)
- Uses **Qiskit Dynamics** for high-fidelity simulation of driven two-level systems
- Supports laser intensity drift (`drift_factor`), detuning, and phenomenological decoherence
- Returns full time evolution (`p1_trajectory`) for analysis and visualization

### 2. Calibration Engine (`calibration.py`)
- **Classical Optimization**: Nelder-Mead / COBYLA for fast, reliable calibration
- **RL Calibration**: Uses trained PPO agent to sequentially adjust pulse amplitude
- Unified interface via `calibrate_pulse(method='optimization' | 'rl')`

### 3. Reinforcement Learning Environment (`rl/environment.py`)
- Gymnasium-compatible environment
- Observation space: `[current_amplitude, drift_estimate, previous_p1, progress]`
- Action space: Continuous delta to pulse amplitude
- Dense reward based on fidelity error + success bonus

### 4. Training & Experimentation
- `examples/train_rl_agent.py` — PPO training pipeline
- `examples/basic_usage.py` — Classical calibration demo
- Notebooks for interactive experimentation

## Design Principles
- **Modularity**: Easy to swap simulators, add new error channels, or control parameters
- **Extensibility**: Ready for multi-parameter calibration (amplitude + phase + frequency)
- **Realism**: Built on Qiskit Dynamics to facilitate transition toward real hardware
- **Hybrid Approach**: Classical methods for speed, RL for complex/time-varying drifts

## Future Extensions
- Multi-level ion models (D-level systems)
- Integration with real trapped-ion hardware APIs
- Multi-objective optimization (fidelity + pulse duration + power)
- Transfer learning from simulation → hardware
- Active learning for drift prediction

## File Summary
- `src/ti_calib/simulation.py` — Physics simulator
- `src/ti_calib/calibration.py` — Calibration algorithms
- `src/ti_calib/rl/environment.py` — RL training environment
- `examples/` — Usage and training scripts
- `notebooks/` — Interactive demos
- `architecture.md` — This document

---
