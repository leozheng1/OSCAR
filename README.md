# OSCAR: Trajectory-Optimized Offline Reinforcement Learning for Short-Video Adaptive Bitrate Streaming

Official training code and short-video streaming simulation platform for:
> **Trajectory-Optimized Offline Reinforcement Learning for Short-Video Adaptive Bitrate Streaming (ChinaMM 2026)**  
> Chenyu Ji, Bowei Xu, Hao Chen\*, Zhan Ma — *School of Electronic Science and Engineering, Nanjing University*

---

## 1. Overview

This repository provides the multi-video short-video streaming simulation platform and the offline reinforcement learning training pipeline of **OSCAR**:

1. **Stage 1 — Behavioral Trajectory Collection** (`scripts/collect_trajectories.py`): Collects raw offline behavioral trajectories in the multi-video short-video streaming simulator using the baseline behavioral policy (`Mpc+fixed-preload`).
2. **Stage 2a — Simulator-Backed Dual-Objective Trajectory Optimization** (`oscar/trajectory_optimizer.py`, `oscar/mmgc_runner.py`, `scripts/optimize_trajectories.py`): Performs QoE-oriented safe bitrate upgrading, bandwidth-oriented adaptive prefetch suppression via explicit `PAUSE(250 ms)` conversion (`b_th = 1.0 s`), and simulator rollback verification.
3. **Stage 2b — Distributional Double DQN Critic + Critic-Regularized Regression (CRR)** (`oscar/models.py`, `oscar/losses.py`, `scripts/train_oscar.py`): Trains the 2-layer LSTM temporal backbone with a 51-atom distributional critic (`[-100, 100]`) and a lightweight binary-weighted CRR policy head (`778,064` deployed parameters, `2.968 MiB` FP32).

---

## 2. Project Structure

```text
OSCAR/
├── configs/
│   └── oscar_default.json           # Paper Table 1 hyperparameter configuration
├── oscar/                           # Core OSCAR offline RL framework
│   ├── config.py                    # Configuration loader
│   ├── metrics.py                   # Reward and utility definitions (Eqs. 3 & 16)
│   ├── state_action.py              # StateTracker & 16-action discrete space (PAUSE = 250 ms)
│   ├── trajectory_optimizer.py      # Algorithm 1 dual-objective curation + rollback guard
│   ├── mmgc_runner.py               # Simulator session runner & simulator-backed Algorithm 1 replay
│   ├── models.py                    # OSCARNetwork (2-layer LSTM + Distributional Critic + Policy Head)
│   ├── losses.py                    # Distributional Double DQN TD & CRR losses (Eqs. 10-15)
│   ├── dataset.py                   # Fixed-length recurrent sequence datasets (L_seq = 20)
│   └── agent.py                     # Deployed policy-head-only streaming controller
├── simulator/                       # Multi-video short-video streaming simulation platform
├── baselines/                       # Rule-based SABR policies for Stage 1 trajectory collection
├── data/                            # Simulation traces, video chunk sizes, and user retention curves
└── scripts/                         # Offline data collection, curation, and training CLI scripts
    ├── collect_trajectories.py      # Stage 1: Behavioral trajectory collection
    ├── optimize_trajectories.py     # Stage 2a: Dual-objective offline trajectory curation
    └── train_oscar.py               # Stage 2b: OSCAR offline RL training
```

---

## 3. Environment Setup

```bash
pip install -r requirements.txt
```

---

## 4. Training Hyperparameters (Table 1)

All defaults in `configs/oscar_default.json` and `scripts/train_oscar.py` follow Table 1 and Section 2.4 of the paper:

| Hyperparameter / Setting | Value |
| :--- | :--- |
| Training sequence length (`L_seq`) | `20` consecutive decision steps (zero-initialized per sequence/episode) |
| Discount factor (`gamma`) | `0.99` |
| Distributional return support (`[v_min, v_max]`) | `[-100, 100]` |
| Distributional atoms (`N`) | `51` (`delta_z = 4.0`) |
| Critic TD backup | 1-step Distributional Double DQN (Eqs. 10–12) |
| CRR policy weighting | Binary `I[A(s, a) > 0]`, `V(s) = (1/|A|) sum_a Q(s, a)` (Eqs. 13–14) |
| Optimizer & learning rate | Adam, `1e-4` with cosine annealing to `1e-6` |
| Gradient clipping (max L2-norm) | `1.0` |
| Target-network soft update (`tau_soft`) | `0.005` (after each gradient step) |
| Batch size | `64` sequences |
| Total training budget | `200,000` gradient updates |
| Conservative buffer threshold (`b_th`) | `1.0 s` |

---

## 5. Training Pipeline

### Stage 1: Collect Behavioral Trajectories in the Simulator
```bash
python scripts/collect_trajectories.py \
  --trace-sets oboe fcc \
  --policies mpc_fixed_preload \
  --output logs/raw_trajectories.jsonl
```

### Stage 2a: Simulator-Backed Dual-Objective Trajectory Optimization
```bash
python scripts/optimize_trajectories.py \
  --input logs/raw_trajectories.jsonl \
  --output logs/curated_trajectories.jsonl \
  --b-th 1.0
```

### Stage 2b: Train OSCAR Offline RL Policy
```bash
python scripts/train_oscar.py \
  --data logs/curated_trajectories.jsonl \
  --config configs/oscar_default.json \
  --output logs/oscar_trained.pt
```
