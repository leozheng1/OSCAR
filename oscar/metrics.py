"""Reward formulation (Eqs. 1-4) and MMGC2022 evaluation metrics (Eq. 16)."""

from dataclasses import dataclass
from typing import Iterable, Sequence, Tuple
import numpy as np


def conditional_watch_probability(p_m: float, p_n: float, eps: float = 1e-8) -> float:
    """Eq. (1): l_j = p_j^n / p_j^m, clipped to [0, 1]."""
    if p_m <= eps:
        return 0.0
    return float(np.clip(p_n / p_m, 0.0, 1.0))


def quality_variation(q_curr_mbps: float, q_prev_mbps: float) -> float:
    """Eq. (2): f_j = |q_j - q_{j-1}| in Mbps."""
    return abs(float(q_curr_mbps) - float(q_prev_mbps))


def compute_step_reward(
    bitrate_mbps: float,
    smoothness_mbps: float,
    rebuffer_sec: float,
    wasted_bw_mb: float,
    cond_watch_prob: float,
    is_watched: bool,
    is_pause: bool = False,
    mu: float = 1.85,
    nu: float = 0.5,
    use_ln_shaping: bool = True,
) -> float:
    """Eq. (3) & Eq. (4): Retention-weighted offline training reward.

    r_t = w_n * l_n * (R_n - S_n) - mu * T_n - nu * bw_n

    When `use_ln_shaping=False` (Table 4 ablation: 'OSCAR w/o l_n shaping'),
    l_n is set to 1.0 so only the binary viewing indicator w_n gates quality.
    """
    if is_pause:
        return float(-mu * rebuffer_sec)

    w_n = 1.0 if is_watched else 0.0
    l_n = float(cond_watch_prob) if use_ln_shaping else 1.0
    quality_term = w_n * l_n * (float(bitrate_mbps) - float(smoothness_mbps))
    return float(quality_term - mu * float(rebuffer_sec) - nu * float(wasted_bw_mb))


@dataclass
class SessionMetrics:
    """Unweighted MMGC2022 per-session evaluation summary (Section 3.1, Eq. 16)."""
    utility: float
    qoe: float
    waste_penalty: float
    mean_played_bitrate_mbps: float
    total_rebuffer_sec: float
    total_smoothness_mbps: float
    wasted_data_mb: float
    total_downloaded_mb: float

    @property
    def bandwidth_wastage_pct(self) -> float:
        """Percentage of downloaded data (Mb) that goes unwatched."""
        if self.total_downloaded_mb <= 0.0:
            return 0.0
        return 100.0 * self.wasted_data_mb / self.total_downloaded_mb


def compute_session_utility(
    played_bitrates_mbps: Sequence[float],
    played_smoothness_mbps: Sequence[float],
    rebuffer_durations_sec: Sequence[float],
    wasted_bandwidth_mb: Sequence[float],
    total_downloaded_mb: float,
    mu: float = 1.85,
    nu: float = 0.5,
) -> SessionMetrics:
    """Eq. (16): U_i = QoE_i - Wastage_i = sum(R_m - S_m) - mu*sum(T_n) - nu*sum(bw_n)."""
    bitrates = np.asarray(played_bitrates_mbps, dtype=np.float64)
    smooth = np.asarray(played_smoothness_mbps, dtype=np.float64)
    rebuf = np.asarray(rebuffer_durations_sec, dtype=np.float64)
    waste = np.asarray(wasted_bandwidth_mb, dtype=np.float64)

    qoe = float(np.sum(bitrates - smooth) - mu * np.sum(rebuf))
    waste_pen = float(nu * np.sum(waste))
    utility = qoe - waste_pen
    mean_br = float(np.mean(bitrates)) if bitrates.size > 0 else 0.0

    return SessionMetrics(
        utility=utility,
        qoe=qoe,
        waste_penalty=waste_pen,
        mean_played_bitrate_mbps=mean_br,
        total_rebuffer_sec=float(np.sum(rebuf)),
        total_smoothness_mbps=float(np.sum(smooth)),
        wasted_data_mb=float(np.sum(waste)),
        total_downloaded_mb=float(total_downloaded_mb),
    )


def paired_bootstrap_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    num_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute paired session-level bootstrap mean difference and (1-alpha) CI (Section 3.2)."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("Paired score arrays must be non-empty and have matching shapes.")
    diff = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(num_bootstrap, diff.size))
    boot_means = diff[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100.0 * alpha / 2.0))
    hi = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return float(diff.mean()), lo, hi
