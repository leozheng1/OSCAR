"""Configuration dataclass for OSCAR offline RL training and trajectory optimization."""

from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Tuple


@dataclass
class OSCARConfig:
    # Environment & Action Space (Section 2.2)
    player_num: int = 5
    throughput_window_k: int = 5
    bitrate_levels_kbps: Tuple[int, int, int] = (750, 1200, 1850)
    chunk_duration_sec: float = 1.0
    pause_duration_ms: float = 250.0
    num_actions: int = 16

    # Reward & Utility Weights (Eqs. 3 & 16)
    rebuffer_penalty_mu: float = 1.85
    waste_penalty_nu: float = 0.5
    use_ln_shaping: bool = True

    # Offline Trajectory Optimization (Section 2.3 / Algorithm 1)
    conservative_buffer_threshold_sec: float = 1.0
    enable_qoe_opt: bool = True
    enable_bw_opt: bool = True
    enable_safety_rollback: bool = True

    # Network Architecture (Section 2.4 & Fig. 5)
    input_dim: int = 52
    encoder_dim: int = 128
    lstm_hidden: int = 128
    num_lstm_layers: int = 2
    backbone_dim: int = 256
    critic_hidden: int = 256
    policy_hidden: int = 256
    num_atoms: int = 51
    v_min: float = -100.0
    v_max: float = 100.0

    # Offline RL Training Hyperparameters
    sequence_length: int = 20
    discount_gamma: float = 0.99
    lr_init: float = 1e-4
    lr_min: float = 1e-6
    grad_clip_norm: float = 1.0
    tau_soft: float = 0.005
    batch_size: int = 64
    total_gradient_updates: int = 200_000
    crr_weighting: str = "binary"
    crr_beta: float = 1.0
    crr_max_weight: float = 20.0

    @property
    def delta_z(self) -> float:
        return (self.v_max - self.v_min) / (self.num_atoms - 1)

    @classmethod
    def from_json(cls, path: Path) -> "OSCARConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        env = raw.get("environment", {})
        opt = raw.get("trajectory_optimization", {})
        mdl = raw.get("model", {})
        trn = raw.get("training", {})
        return cls(
            player_num=env.get("player_num", 5),
            throughput_window_k=env.get("throughput_window_k", 5),
            bitrate_levels_kbps=tuple(env.get("bitrate_levels_kbps", (750, 1200, 1850))),
            chunk_duration_sec=env.get("chunk_duration_sec", 1.0),
            pause_duration_ms=env.get("pause_duration_ms", 250.0),
            num_actions=mdl.get("num_actions", env.get("num_actions", 16)),
            rebuffer_penalty_mu=env.get("rebuffer_penalty_mu", 1.85),
            waste_penalty_nu=env.get("waste_penalty_nu", 0.5),
            use_ln_shaping=trn.get("use_ln_shaping", True),
            conservative_buffer_threshold_sec=opt.get("conservative_buffer_threshold_sec", 1.0),
            enable_qoe_opt=opt.get("enable_qoe_opt", True),
            enable_bw_opt=opt.get("enable_bw_opt", True),
            enable_safety_rollback=opt.get("enable_safety_rollback", True),
            input_dim=mdl.get("input_dim", 52),
            encoder_dim=mdl.get("encoder_dim", 128),
            lstm_hidden=mdl.get("lstm_hidden", 128),
            num_lstm_layers=mdl.get("num_lstm_layers", 2),
            backbone_dim=mdl.get("backbone_dim", 256),
            critic_hidden=mdl.get("critic_hidden", 256),
            policy_hidden=mdl.get("policy_hidden", 256),
            num_atoms=mdl.get("num_atoms", 51),
            v_min=mdl.get("v_min", -100.0),
            v_max=mdl.get("v_max", 100.0),
            sequence_length=trn.get("sequence_length", 20),
            discount_gamma=trn.get("discount_gamma", 0.99),
            lr_init=trn.get("lr_init", 1e-4),
            lr_min=trn.get("lr_min", 1e-6),
            grad_clip_norm=trn.get("grad_clip_norm", 1.0),
            tau_soft=trn.get("tau_soft", 0.005),
            batch_size=trn.get("batch_size", 64),
            total_gradient_updates=trn.get("total_gradient_updates", 200_000),
            crr_weighting=trn.get("crr_weighting", "binary"),
            crr_beta=trn.get("crr_beta", 1.0),
            crr_max_weight=trn.get("crr_max_weight", 20.0),
        )

    def to_dict(self) -> dict:
        return asdict(self)
