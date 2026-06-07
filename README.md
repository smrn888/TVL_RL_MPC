# Fault-Tolerant RL-TVL-MPC for CMG-Stabilized Motorcycle

[![Python](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![Stable-Baselines3](https://img.shields.io/badge/SB3-SAC-green.svg)](https://stable-baselines3.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A reinforcement learning–based **Time-Varying Linearized Model Predictive Control (RL-TVL-MPC)** framework for real-time stabilization of a Control Moment Gyroscope (CMG)-actuated motorcycle. This repository includes the full v17 implementation, four advanced baselines, and a fault injection evaluation suite (FTC).

---

## Overview

Stabilizing a two-wheeled vehicle under near-limit roll dynamics requires a controller that is simultaneously adaptive, constraint-aware, and computationally viable. This project proposes **RL-TVL-MPC (v17)**, where a Soft Actor-Critic (SAC) agent online-tunes the MPC cost weights `Q` and `R` at each timestep, enabling dynamic reallocation of control effort based on the current operating regime.

The framework is benchmarked against four state-of-the-art baselines under **Curriculum Level 8** (severe near-limit regime) across 200 episodes, and evaluated under **16+ fault injection scenarios** (sensor bias, noise, drift, stuck, dropout, scale, intermittent, multi-fault).

### Key Results (Curriculum Level 8 — 200 Episodes)

| Controller | Survival Rate | Tracking RMSE (rad) | Avg Solve Time |
|---|---|---|---|
| **RL-TVL-MPC v17 (Proposed)** | **95.50%** | **0.1431 ± 0.076** | 13.47 ms |
| Fixed-Weight MPC (B1) | 97.50% | 0.2788 ± 0.142 | 22.34 ms |
| Robust SMC (B2) | 88.50% | 0.1971 ± 0.246 | < 0.1 ms |
| Gain-Scheduling LQR (B3) | 95.50% | 0.1901 ± 0.117 | < 0.1 ms |
| Safe RL — SAC+CBF (B4) | 0.00% | 0.4989 ± 0.159 | < 1.0 ms |

**Highlights:**
- 48.6% RMSE reduction vs Fixed-Weight MPC
- 39.7% computational speedup over Fixed-Weight MPC via adaptive horizon (N ∈ [15, 40])
- Memory footprint of only 226 KiB — compatible with embedded automotive ECUs
- Complete failure of SAC+CBF confirms inadequacy of myopic safety filters for high-inertia systems

---

## Repository Structure

```
fault-tolerant-rl-mpc-motorcycle/
│
├── motorcycle_dynamics.py          # CMG-motorcycle nonlinear dynamics model
├── motorcycle_env_mpc17.py         # RL-MPC Gym environment (v17, 10-dim obs, 4-dim action)
├── train_rl_mpc17.py               # SAC training script for RL-TVL-MPC
├── evaluate_rlmpc.py               # Standard evaluation across episodes
├── evaluate_ftc.py                 # Fault injection evaluation (16+ fault scenarios)
│
├── baselines/
│   ├── baseline1_fixed_mpc.py      # Fixed-Weight MPC
│   ├── baseline2_smc.py            # Robust Sliding Mode Control
│   ├── baseline3_gain_scheduling_lqr.py  # Gain-Scheduling LQR
│   └── baseline4_sac_cbf.py        # Safe RL (SAC + CBF)
│
├── results/
│   ├── results_rlmpc_eval.json     # RL-MPC evaluation results
│   ├── rlmpc_ftc_results.csv       # FTC fault scenario metrics
│   ├── rlmpc_ftc_results.png       # Performance bar charts
│   └── rlmpc_ftc_results_radar.png # Radar comparison plot
│
├── models/
│   └── best_model_v16_seed0/       # Trained SAC model (best checkpoint)
│       └── best_model.zip
│
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/fault-tolerant-rl-mpc-motorcycle.git
cd fault-tolerant-rl-mpc-motorcycle
pip install -r requirements.txt
```

### Requirements

```
stable-baselines3>=2.0.0
gymnasium>=0.26.0
numpy>=1.24.0
scipy
cvxpy
osqp
matplotlib
pandas
```

---

## Usage

### Train the RL-TVL-MPC Agent

```bash
python train_rl_mpc17.py
```

The SAC agent learns to tune MPC cost weights `Q = diag([q1,...,q6])` and `R = diag([r1, r2])` online. The trained model is saved under `models/`.

### Evaluate Trained Model

```bash
python evaluate_rlmpc.py
```

Runs 200 evaluation episodes at Curriculum Level 8 and reports survival rate, RMSE, max roll angle, and solve time statistics.

### Fault Tolerance Evaluation (FTC)

```bash
python evaluate_ftc.py
```

Injects fault conditions into the trained model across 16+ scenarios:

| Fault Type | Description |
|---|---|
| `BIAS` | Constant offset on sensor readings |
| `NOISE` | Additive Gaussian noise |
| `DRIFT` | Slowly increasing offset over time |
| `STUCK` | Sensor frozen at last valid value |
| `DROPOUT` | Random sensor signal loss |
| `SCALE` | Gain error on sensor readings |
| `INTERMITTENT` | Periodic signal interruption |
| `MULTI-FAULT` | Simultaneous combination of faults |

Outputs: CSV metrics, bar charts, and radar plots.

### Run All Baselines

```bash
python baselines/baseline1_fixed_mpc.py
python baselines/baseline2_smc.py
python baselines/baseline3_gain_scheduling_lqr.py
python baselines/baseline4_sac_cbf.py
```

---

## Method

### RL-TVL-MPC Architecture

At each timestep `k`:

1. **SAC Policy** receives the current state `x(k)` (10-dim) and outputs adaptive weights `[Q, R]`
2. **TVL Linearization** linearizes the nonlinear motorcycle dynamics around the current operating point
3. **MPC Inner Loop** solves a constrained QP via OSQP with adaptive horizon `N ∈ [15, 40]`:

```
minimize    Σ [x'Qx + u'Ru + Δu'RΔu]
subject to  x(k+1) = A(k)x(k) + B(k)u(k)   (TVL dynamics)
            |φ| ≤ φ_max                        (roll constraint)
            |τ| ≤ τ_max                        (actuator constraint)
```

4. **Adaptive Horizon**: `N = 15` when `|φ| < 10°`, `N = 40` when `|φ| > 25°`

### Why RL-TVL-MPC Outperforms SAC+CBF

The CBF safety filter acts as a **myopic one-step-ahead guard**, which is physically inadequate for the high-inertia second-order CMG dynamics. When stochastic policies drive the state near the operational boundary, the available single-step torque is insufficient to counteract accumulated momentum. The proposed deep preview horizon (`N = 40`) anticipates and prevents this failure mode.

---

## Computational Profile

| Metric | RL-TVL-MPC v17 |
|---|---|
| Mean solve time (step-level) | 13.47 ms |
| 95th percentile latency | 18.03 ms |
| RAM footprint | 226 KiB |
| Projected embedded (C++/FPGA) | < 2 ms |

> Note: Solve times measured in an uncompiled CPython/OSQP simulation environment. Migration to a compiled C++ stack on ARM Cortex-M7 or FPGA is projected to yield an 8–15× speedup.

---

## Citation

If you use this work, please cite:

```bibtex
@techreport{mehrparvar2025rltvlmpc,
  title     = {Comparative Evaluation of Proposed RL-TVL-MPC against Advanced Control
               and Safe-RL Baselines in Near-Limit Regimes},
  author    = {Mehrparvar, Moein},
  year      = {2025},
  institution = {Department of Mechanical and Control Engineering}
}
```

---

## License

MIT License — see [LICENSE](LICENSE) for details.
