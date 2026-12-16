# OSCAR: Trajectory-Optimized Offline Reinforcement Learning for Short-Video Adaptive Bitrate Streaming

Official training code and short-video streaming simulation platform for:
> **Trajectory-Optimized Offline Reinforcement Learning for Short-Video Adaptive Bitrate Streaming (ChinaMM 2026)**  
> Chenyu Ji, Bowei Xu, Hao Chen\*, Zhan Ma — *School of Electronic Science and Engineering, Nanjing University*

---

## 1. Overview

This repository provides the multi-video short-video streaming simulation platform and the three-stage **offline reinforcement learning** training pipeline of **OSCAR**:

1. **Stage 1 — Multi-Policy Behavioral Trajectory Collection** (`scripts/collect_trajectories.py`): Collects offline behavioral trajectories in the multi-video short-video streaming simulator across list-wise SABR policies (`Mpc+fixed-preload`, `PDAS`, `DHP`, etc.).
2. **Stage 2a — Simulator-Backed Dual-Objective Trajectory Optimization** (`oscar/trajectory_optimizer.py`, `oscar/mmgc_runner.py`, `scripts/optimize_trajectories.py`): Performs QoE-oriented safe bitrate upgrading, bandwidth-oriented adaptive prefetch suppression via explicit `PAUSE(250 ms)` conversion, and simulator rollback verification.
3. **Stage 2b — Distributional Critic + Critic-Regularized Regression (CRR)** (`oscar/models.py`, `oscar/losses.py`, `scripts/train_oscar.py`): Trains the 2-layer LSTM temporal backbone with a 51-atom distributional critic (`[-100, 100]`) and a lightweight CRR policy head.

---

## 2. Project Structure

```text
OSCAR/
├── configs/
│   └── oscar_default.json           # Hyperparameter configuration
├── oscar/                           # Core OSCAR offline RL framework
│   ├── config.py                    # Configuration loader
│   ├── metrics.py                   # Reward and utility definitions
│   ├── state_action.py              # 52-dim StateTracker & 16-action discrete space (tau = 250 ms)
│   ├── trajectory_optimizer.py      # Algorithm 1 dual-objective curation + rollback guard
│   ├── mmgc_runner.py               # Simulator session runner & simulator-backed Algorithm 1 replay
│   ├── models.py                    # OSCARNetwork (2-layer LSTM + Distributional Critic + Policy Head)
│   ├── losses.py                    # Distributional TD & CRR losses
│   ├── dataset.py                   # Fixed-length & n-step recurrent sequence datasets (L_seq = 20)
│   └── agent.py                     # Deployed policy-head-only streaming controller
├── simulator/                       # Multi-video short-video streaming simulation platform
├── baselines/                       # Behavioral policies for Stage 1 trajectory collection
├── data/                            # Simulation platform traces, video chunk sizes, and user retention models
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

## 4. Training Pipeline

### Stage 1: Collect Behavioral Trajectories in the Simulator
```bash
python scripts/collect_trajectories.py \
  --trace-sets oboe fcc \
  --policies mpc_fixed_preload pdas dhp \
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
  --n-step 5 --backup-mode expected_pi --adv-mode td_residual \
  --crr-mode sigmoid --crr-beta 1.5 --v-mode policy \
  --tau-soft 0.03 --critic-warmup 400 --steps 3600 \
  --lr 3e-4 --weight-decay 1e-4 \
  --output logs/oscar_trained.pt
```
