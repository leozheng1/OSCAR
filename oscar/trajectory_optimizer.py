"""Simulator-Backed Dual-Objective Offline Trajectory Optimization (Section 2.3 & Algorithm 1).

Implements:
- QoE-oriented screening (Eqs. 5-7): post-download current-video buffer B_{0,k}^{after} > 0
  and temporal slack T_slack > 0.
- Bandwidth-oriented adaptive buffer control (Eqs. 8-9): b_{i,m}^{max} = max{p_{i,m}(m_c) * T_{i,m}^{max}, b_i^{th}},
  converting excessive future-video prefetching (i > 0, B_{i,m} > b_{i,m}^{max}) into explicit
  PAUSE(250 ms) actions rather than deleting tuples (preserving Markov & LSTM temporal continuity).
- Simulator-backed replay with safety rollback guard (Algorithm 1, lines 16-20):
  reverts any screened bitrate upgrade that triggers unexpected rebuffering (T_t^{new} > 0).
"""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple
import copy

from .metrics import compute_step_reward
from .state_action import (
    BITRATE_LEVELS_KBPS,
    NUM_BITRATES,
    PAUSE_ACTION_ID,
    PAUSE_DURATION_MS,
    decode_action,
    encode_action,
)


@dataclass
class CurationStats:
    """Tracks offline curation statistics reported in Section 2.3 of the paper."""
    total_transitions: int = 0
    qoe_upgrade_candidates: int = 0
    rollback_count: int = 0
    effective_bitrate_upgrades: int = 0
    stall_downgrades: int = 0
    pause_conversions: int = 0
    unchanged: int = 0

    def summary_dict(self) -> Dict[str, float]:
        n = max(1, self.total_transitions)
        cand = max(1, self.qoe_upgrade_candidates)
        return {
            "total_transitions": self.total_transitions,
            "qoe_upgrade_candidates": self.qoe_upgrade_candidates,
            "qoe_upgrade_candidates_pct": 100.0 * self.qoe_upgrade_candidates / n,
            "rollback_count": self.rollback_count,
            "rollback_of_candidates_pct": 100.0 * self.rollback_count / cand,
            "rollback_of_total_pct": 100.0 * self.rollback_count / n,
            "effective_bitrate_upgrades": self.effective_bitrate_upgrades,
            "effective_bitrate_upgrades_pct": 100.0 * self.effective_bitrate_upgrades / n,
            "stall_downgrades": self.stall_downgrades,
            "stall_downgrades_pct": 100.0 * self.stall_downgrades / n,
            "pause_conversions": self.pause_conversions,
            "pause_conversions_pct": 100.0 * self.pause_conversions / n,
            "unchanged": self.unchanged,
            "unchanged_pct": 100.0 * self.unchanged / n,
        }


def compute_qoe_feasibility(
    b0_logs_sec: float,
    b0_next_logs_sec: float,
    d_new_sec: float,
    target_video_offset: int,
    chunk_duration_sec: float = 1.0,
) -> Tuple[float, float, int]:
    """Eqs. (5)-(7): Compute B_{0,k}^{after}, T_slack, and binary indicator chi_k^{QoE}."""
    b_after = float(b0_logs_sec) - float(d_new_sec)
    replenish = float(chunk_duration_sec) if target_video_offset == 0 else 0.0
    t_slack = float(b0_logs_sec) + replenish - float(d_new_sec) - float(b0_next_logs_sec)
    chi = 1 if (b_after > 0.0 and t_slack > 0.0) else 0
    return b_after, t_slack, chi


def compute_adaptive_buffer_threshold(
    cond_watch_prob: float,
    max_bitrate_download_time_sec: float,
    conservative_threshold_sec: float = 1.0,
) -> float:
    """Eq. (8): b_{i,m}^{max} = max{ p_{i,m}(m_c) * T_{i,m}^{max}, b_i^{th} }."""
    return float(max(cond_watch_prob * max_bitrate_download_time_sec, conservative_threshold_sec))


@dataclass
class RawStepRecord:
    """Logged step metadata needed by Algorithm 1 candidate screening."""
    action_id: int
    b0_logs_sec: float
    b0_next_logs_sec: float
    target_buffer_sec: float
    cond_watch_prob: float
    estimated_download_times_sec: Tuple[float, float, float]  # for bitrate levels {0, 1, 2}
    logged_idle_margin_sec: float = 0.0
    is_watched: bool = True
    smoothness_mbps: float = 0.0
    wasted_bw_mb: float = 0.0
    sleep_time_ms: float = PAUSE_DURATION_MS


class SimulatorBackedTrajectoryOptimizer:
    """Algorithm 1: Simulator-Backed Offline Trajectory Optimization."""

    def __init__(
        self,
        conservative_buffer_threshold_sec: float = 1.0,
        current_video_buffer_cap_sec: Optional[float] = None,
        chunk_duration_sec: float = 1.0,
        pause_duration_ms: float = PAUSE_DURATION_MS,
        enable_qoe_opt: bool = True,
        enable_bw_opt: bool = True,
        enable_safety_rollback: bool = True,
        enable_stall_downgrade: bool = False,
        mu: float = 1.85,
        nu: float = 0.5,
        use_ln_shaping: bool = True,
    ):
        self.b_th = float(conservative_buffer_threshold_sec)
        self.b0_cap = float(current_video_buffer_cap_sec) if current_video_buffer_cap_sec is not None else None
        self.chunk_duration_sec = float(chunk_duration_sec)
        self.pause_duration_ms = float(pause_duration_ms)
        self.enable_qoe_opt = bool(enable_qoe_opt)
        self.enable_bw_opt = bool(enable_bw_opt)
        self.enable_safety_rollback = bool(enable_safety_rollback)
        self.enable_stall_downgrade = bool(enable_stall_downgrade)
        self.mu = float(mu)
        self.nu = float(nu)
        self.use_ln_shaping = bool(use_ln_shaping)

    def screen_candidate_action(self, step: RawStepRecord) -> Tuple[int, str]:
        """Screen a single logged decision following Algorithm 1 (lines 4-15).

        Returns:
            (candidate_action_id, modification_tag)
            where modification_tag in {"unchanged", "pause_conversion", "qoe_upgrade"}.
        """
        decoded = decode_action(step.action_id, self.pause_duration_ms)
        if decoded.is_pause:
            return step.action_id, "unchanged"

        video_offset = decoded.video_offset
        bitrate_lvl = decoded.bitrate_level
        t_max_sec = step.estimated_download_times_sec[-1]

        # Branch 1 (Algorithm 1, lines 6-8): Bandwidth-oriented prefetch suppression
        if self.enable_bw_opt and video_offset > 0:
            b_max = compute_adaptive_buffer_threshold(
                cond_watch_prob=step.cond_watch_prob,
                max_bitrate_download_time_sec=t_max_sec,
                conservative_threshold_sec=self.b_th,
            )
            if step.target_buffer_sec > b_max:
                return PAUSE_ACTION_ID, "pause_conversion"
        # Optional Eq. (8) over-buffering suppression for current video i=0 (offline only, rollback-guarded)
        if self.enable_bw_opt and video_offset == 0 and self.b0_cap is not None:
            b0_max = max(step.cond_watch_prob * t_max_sec + 1.5, self.b0_cap)
            if step.target_buffer_sec > b0_max:
                return PAUSE_ACTION_ID, "pause_conversion"

        # Branch 2 (Algorithm 1, lines 9-13): QoE-oriented conservative bitrate upgrade
        if self.enable_qoe_opt and bitrate_lvl < (NUM_BITRATES - 1) and step.logged_idle_margin_sec > 0.0:
            best_upgrade: Optional[int] = None
            for cand_lvl in range(NUM_BITRATES - 1, bitrate_lvl, -1):
                d_new = step.estimated_download_times_sec[cand_lvl]
                _, _, chi = compute_qoe_feasibility(
                    b0_logs_sec=step.b0_logs_sec,
                    b0_next_logs_sec=step.b0_next_logs_sec,
                    d_new_sec=d_new,
                    target_video_offset=video_offset,
                    chunk_duration_sec=self.chunk_duration_sec,
                )
                if chi == 1:
                    best_upgrade = cand_lvl
                    break
            if best_upgrade is not None:
                return encode_action(video_offset, best_upgrade, is_pause=False), "qoe_upgrade"

        return step.action_id, "unchanged"

    def replay_session(
        self,
        sim_adapter: Any,
        raw_steps: List[RawStepRecord],
        stats: Optional[CurationStats] = None,
    ) -> Tuple[List[Dict[str, Any]], CurationStats]:
        """Execute Algorithm 1 over a full session with simulator snapshot/rollback support.

        `sim_adapter` must expose:
          - `reset() -> state_vec`
          - `snapshot() -> Any`
          - `restore(snap) -> None`
          - `step(action_id) -> (next_state_vec, download_time_sec, rebuffer_sec, info_dict, done)`
        """
        stats = stats if stats is not None else CurationStats()
        curated: List[Dict[str, Any]] = []
        state = sim_adapter.reset()

        for step_idx, raw_rec in enumerate(raw_steps):
            stats.total_transitions += 1
            a_ref = raw_rec.action_id
            a_cand, tag = self.screen_candidate_action(raw_rec)

            if tag == "qoe_upgrade":
                stats.qoe_upgrade_candidates += 1

            snap = sim_adapter.snapshot()
            # Preserve logged pause duration on unchanged pauses so replay stays synchronized;
            # Algorithm 1 pause conversions always use PAUSE(250 ms).
            use_logged_sleep = (tag == "unchanged" and a_cand == PAUSE_ACTION_ID and raw_rec.sleep_time_ms > 0.0)
            try:
                next_state, d_t, rebuf_new, info, done = sim_adapter.step(
                    a_cand, sleep_ms_override=raw_rec.sleep_time_ms if use_logged_sleep else None
                )
            except TypeError:
                next_state, d_t, rebuf_new, info, done = sim_adapter.step(a_cand)

            # Algorithm 1, lines 17-20: Safety rollback guard (also protects pause_conversion from stall)
            if tag in ("qoe_upgrade", "pause_conversion") and self.enable_safety_rollback and rebuf_new > 0.0:
                sim_adapter.restore(snap)
                a_cand = a_ref
                next_state, d_t, rebuf_new, info, done = sim_adapter.step(a_cand)
                if tag == "qoe_upgrade":
                    stats.rollback_count += 1
                stats.unchanged += 1
                final_tag = "rollback_unchanged"
            elif tag == "unchanged" and a_cand == PAUSE_ACTION_ID and self.enable_safety_rollback and rebuf_new > 0.0:
                # Guard against desynchronized pause on empty current buffer after earlier curation edits
                sim_adapter.restore(snap)
                a_cand = 0  # safe 750 kbps download for current playing video
                next_state, d_t, rebuf_new, info, done = sim_adapter.step(a_cand)
                stats.unchanged += 1
                final_tag = "desync_guard"
            elif (
                tag == "unchanged"
                and self.enable_stall_downgrade
                and a_cand != PAUSE_ACTION_ID
                and rebuf_new > 0.0
                and (a_cand % NUM_BITRATES) > 0
            ):
                # Offline stall-prevention screening: test conservative bitrate downgrade in real simulator
                # and accept only when it strictly cuts rebuffering AND strictly improves Eq. (3) reward.
                dec_orig = decode_action(a_cand, self.pause_duration_ms)
                r_orig = compute_step_reward(
                    bitrate_mbps=BITRATE_LEVELS_KBPS[dec_orig.bitrate_level] / 1000.0,
                    smoothness_mbps=info.get("smoothness_mbps", raw_rec.smoothness_mbps),
                    rebuffer_sec=rebuf_new,
                    wasted_bw_mb=info.get("wasted_bw_mb", raw_rec.wasted_bw_mb),
                    cond_watch_prob=info.get("cond_watch_prob", raw_rec.cond_watch_prob),
                    is_watched=info.get("is_watched", raw_rec.is_watched),
                    is_pause=False,
                    mu=self.mu,
                    nu=self.nu,
                    use_ln_shaping=self.use_ln_shaping,
                )
                best_choice = None
                best_r = r_orig
                for lower_lvl in range(dec_orig.bitrate_level - 1, -1, -1):
                    cand_down = encode_action(dec_orig.video_offset, lower_lvl, is_pause=False)
                    sim_adapter.restore(snap)
                    ns_d, dt_d, reb_d, info_d, done_d = sim_adapter.step(cand_down)
                    r_d = compute_step_reward(
                        bitrate_mbps=BITRATE_LEVELS_KBPS[lower_lvl] / 1000.0,
                        smoothness_mbps=info_d.get("smoothness_mbps", raw_rec.smoothness_mbps),
                        rebuffer_sec=reb_d,
                        wasted_bw_mb=info_d.get("wasted_bw_mb", raw_rec.wasted_bw_mb),
                        cond_watch_prob=info_d.get("cond_watch_prob", raw_rec.cond_watch_prob),
                        is_watched=info_d.get("is_watched", raw_rec.is_watched),
                        is_pause=False,
                        mu=self.mu,
                        nu=self.nu,
                        use_ln_shaping=self.use_ln_shaping,
                    )
                    if reb_d < rebuf_new and r_d > best_r:
                        best_r = r_d
                        best_choice = (cand_down, ns_d, dt_d, reb_d, info_d, done_d)
                if best_choice is not None:
                    a_cand, next_state, d_t, rebuf_new, info, done = best_choice
                    # Leave simulator in the chosen downgraded state
                    sim_adapter.restore(snap)
                    next_state, d_t, rebuf_new, info, done = sim_adapter.step(a_cand)
                    stats.stall_downgrades += 1
                    final_tag = "stall_downgrade"
                else:
                    sim_adapter.restore(snap)
                    next_state, d_t, rebuf_new, info, done = sim_adapter.step(a_cand)
                    stats.unchanged += 1
                    final_tag = "unchanged"
            elif tag == "qoe_upgrade":
                stats.effective_bitrate_upgrades += 1
                final_tag = "qoe_upgrade"
            elif tag == "pause_conversion":
                stats.pause_conversions += 1
                final_tag = "pause_conversion"
            else:
                stats.unchanged += 1
                final_tag = "unchanged"

            decoded = decode_action(a_cand, self.pause_duration_ms)
            bitrate_mbps = 0.0 if decoded.is_pause else BITRATE_LEVELS_KBPS[decoded.bitrate_level] / 1000.0
            reward = compute_step_reward(
                bitrate_mbps=bitrate_mbps,
                smoothness_mbps=info.get("smoothness_mbps", raw_rec.smoothness_mbps),
                rebuffer_sec=rebuf_new,
                wasted_bw_mb=info.get("wasted_bw_mb", raw_rec.wasted_bw_mb),
                cond_watch_prob=info.get("cond_watch_prob", raw_rec.cond_watch_prob),
                is_watched=info.get("is_watched", raw_rec.is_watched),
                is_pause=decoded.is_pause,
                mu=self.mu,
                nu=self.nu,
                use_ln_shaping=self.use_ln_shaping,
            )

            curated.append({
                "step": step_idx,
                "state": copy.deepcopy(state),
                "action": int(a_cand),
                "ref_action": int(a_ref),
                "reward": float(reward),
                "next_state": copy.deepcopy(next_state),
                "done": bool(done),
                "rebuffer_sec": float(rebuf_new),
                "download_time_sec": float(d_t),
                "modification": final_tag,
            })

            state = next_state
            if done:
                break

        return curated, stats
