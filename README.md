# Trapped-ion pulse calibration

![Numerical result from the default laboratory configuration](assets/cover.png)

## Interactive numerical laboratory

**Trapped-ion pulse calibration** — a local computational application with parameter controls, calculated metrics, numerical plots and JSON export. Results are derived from the documented model and are not experimental observations.

~~~bash
python -m pip install numpy scipy
python lab.py
~~~

Open http://127.0.0.1:8000. Run the independent reference tests with `python -m unittest discover -s tests -p test_lab.py -v`. Read [the derivation, benchmarks and model limitations](docs/MATHEMATICS.md). The server binds to loopback only.

## Original project and validation record

Two-level **synthetic** rotating-frame Rabi model and numerical amplitude calibration. The tested solver is SciPy, not a hardware model or verified Qiskit Dynamics solver. The optional Gymnasium/PPO example is a research prototype; its trained performance has not been validated. No lab data.

With z=P0-P1 and H=(Omega X+Delta Z)/2 (hbar=1), on resonance without decay P1(t)=sin²(Omega t/2). Omega is amplitude times a positive drift factor, not optical intensity itself. The pulse is applied only for its duration; if t_final is longer the drive is off afterward. The phenomenological decay rate gamma drives z toward +1 and x,y toward zero (equivalent to relaxation gamma and pure-dephasing gamma/2). The optimizer maximizes excited population for a pi-duration pulse; this is state-transfer probability, not average gate fidelity. Pulse-area periodicity admits multiple optima.

Install `python -m pip install -e .`; run `python examples/basic_usage.py` and `python -m unittest discover -s tests -v`. Optional RL: `python -m pip install -e '.[rl]'`. Drift is hidden from the policy observation; training and testing the agent requires the optional stack. No claim of calibrated hardware performance.
