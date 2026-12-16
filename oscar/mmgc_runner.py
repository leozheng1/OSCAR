"""MMGC2022 official Eq. (16) episode runner & real simulator-backed Algorithm 1 replay.

Provides:
- `run_official_mmgc2022_session(...)`: exact MMGC2022 benchmark scoring matching `misc/run.py`
  and Paper Eq. (16): only watched chunks contribute to quality & smoothness; rebuffering
  penalized by mu=1.85; unwatched downloaded bytes penalized by nu=0.5.
- `replay_episode_in_mmgc2022(...)`: exact Algorithm 1 execution inside a real
  `simulator.controller.Environment` with `copy.deepcopy` snapshot/rollback, true successor
  states `s_{t+1}`, true multi-video buffer dynamics, and retrospective realized-watch rewards.
"""

import copy
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from simulator.controller import Environment, PLAYER_NUM, VIDEO_BIT_RATE
from .metrics import compute_step_reward, conditional_watch_probability
from .state_action import (
    BITRATE_LEVELS_KBPS,
    NUM_BITRATES,
    PAUSE_ACTION_ID,
    PAUSE_DURATION_MS,
    StateTracker,
    decode_action,
    encode_action,
    harmonic_mean,
)
from .trajectory_optimizer import (
    CurationStats,
    RawStepRecord,
    SimulatorBackedTrajectoryOptimizer,
)


def _compute_step_quality_and_smooth(
    net_env: Environment,
    download_video_id: int,
    bit_rate: int,
    sleep_time: float,
    last_chunk_bitrate: List[int],
) -> Tuple[float, float, bool]:
    """Exact official MMGC2022 quality & smoothness penalty (from `misc/run.py` lines 55-65, 319-335)."""
    if sleep_time > 0.0:
        return 0.0, 0.0, False
    rel_id = download_video_id - net_env.get_start_video_id()
    if not (0 <= rel_id < len(net_env.players)):
        return 0.0, 0.0, False

    max_watch_chunk_id = net_env.user_models[rel_id].get_watch_chunk_cnt()
    download_chunk = net_env.players[rel_id].get_chunk_counter()
    if max_watch_chunk_id < download_chunk:
        return 0.0, 0.0, False  # Unwatched prefetched chunk: zero quality credit

    quality_kbps = float(VIDEO_BIT_RATE[bit_rate])
    smooth_kbps = 0.0

    # Cross-video boundary smoothness if this is the final watched chunk
    if download_chunk == max_watch_chunk_id:
        if 0 <= download_video_id < len(last_chunk_bitrate):
            last_chunk_bitrate[download_video_id] = bit_rate
        if rel_id + 1 < len(net_env.players) and net_env.players[rel_id + 1].get_chunk_counter() != 0:
            next_br = net_env.players[rel_id + 1].get_video_quality(0)
            if next_br >= 0:
                smooth_kbps += abs(VIDEO_BIT_RATE[bit_rate] - VIDEO_BIT_RATE[next_br])

    # Intra-video / previous-video smoothness (official MMGC2022 downward switching penalty)
    if download_video_id == 0 and download_chunk == 0:
        prev_br = -1
    elif download_chunk == 0:
        prev_br = last_chunk_bitrate[download_video_id - 1] if download_video_id - 1 < len(last_chunk_bitrate) else -1
    else:
        dl_list = net_env.players[rel_id].get_downloaded_bitrate()
        prev_br = dl_list[download_chunk - 1] if (download_chunk - 1) < len(dl_list) else -1

    if prev_br >= 0:
        smooth_kbps += max(0.0, -(quality_kbps - float(VIDEO_BIT_RATE[prev_br])))

    return quality_kbps / 1000.0, smooth_kbps / 1000.0, True


def run_official_mmgc2022_session(
    agent: Any,
    trace_time,
    trace_bw,
    video_num: int = 7,
    seed: int = 42,
    record_trajectory: bool = False,
    max_steps: int = 600,
    mu: float = 1.85,
    nu: float = 0.5,
) -> Dict[str, Any]:
    """Run one session in the official MMGC2022 simulator with exact Eq. (16) metrics."""
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 100, size=(video_num, 2))
    net_env = Environment(
        user_sample_id=seed,
        all_cooked_time=trace_time,
        all_cooked_bw=trace_bw,
        video_num=video_num,
        seeds=seeds,
        quiet=True,
    )
    agent.Initialize()
    tracker = StateTracker()

    last_chunk_bitrate = [-1] * video_num
    delay, rebuf, video_size, end_of_video = 0.0, 0.0, 0.0, False
    play_video_id = 0
    was_pause = False

    qoe_total = 0.0
    sum_wasted_bytes = 0.0
    total_downloaded_bytes = 0.0
    total_rebuf_sec = 0.0
    total_smooth_mbps = 0.0
    played_bitrates_mbps: List[float] = []
    trajectory: List[Dict[str, Any]] = []

    state = tracker.update_and_extract(0.0, 0.0, 0.0, False, net_env.players)
    for step_idx in range(max_steps):
        dl_vid, bit_rate, sleep_ms = agent.run(
            delay, rebuf, video_size, end_of_video, play_video_id, net_env.players, first_step=(step_idx == 0)
        )
        # Clamp valid download target
        if sleep_ms == 0.0:
            rel_id = int(dl_vid - net_env.get_start_video_id())
            if not (0 <= rel_id < len(net_env.players)) or net_env.players[rel_id].get_remain_video_num() == 0:
                valid = next((i for i, p in enumerate(net_env.players) if p.get_remain_video_num() > 0), None)
                if valid is None:
                    sleep_ms = PAUSE_DURATION_MS
                    dl_vid = play_video_id
                    bit_rate = 0
                else:
                    dl_vid = net_env.get_start_video_id() + valid
        rel_id = max(0, min(PLAYER_NUM - 1, int(dl_vid - net_env.get_start_video_id())))
        action_id = PAUSE_ACTION_ID if sleep_ms > 0.0 else encode_action(rel_id, int(bit_rate), is_pause=False)

        b0_before = float(net_env.players[0].get_buffer_size()) / 1000.0 if net_env.players else 0.0
        target_buf = float(net_env.players[rel_id].get_buffer_size()) / 1000.0 if rel_id < len(net_env.players) else 0.0
        cond_prob = float(state[5 + rel_id])

        # Estimate download times across {750, 1200, 1850} kbps for Algorithm 1
        est_times = (0.3, 0.5, 0.8)
        if sleep_ms == 0.0 and rel_id < len(net_env.players) and net_env.players[rel_id].get_remain_video_num() > 0:
            sz = net_env.players[rel_id].get_undownloaded_video_size(1)
            harm_bw = max(harmonic_mean(tracker.bw_hist), 0.5)
            est_times = tuple((float(sz[l][0]) * 8.0 / 1e6) / harm_bw for l in range(NUM_BITRATES))

        quality_mbps, smooth_mbps, is_watched = _compute_step_quality_and_smooth(
            net_env, int(dl_vid), int(bit_rate), float(sleep_ms), last_chunk_bitrate
        )

        delay, rebuf, video_size, end_of_video, play_video_id, waste_bytes = net_env.buffer_management(
            int(dl_vid), int(bit_rate), float(sleep_ms)
        )
        was_pause = sleep_ms > 0.0
        rebuf_sec = float(rebuf) / 1000.0
        waste_mb = float(waste_bytes) * 8.0 / 1e6

        if not was_pause and video_size:
            total_downloaded_bytes += float(video_size)
        if is_watched:
            played_bitrates_mbps.append(quality_mbps)
        sum_wasted_bytes += float(waste_bytes)
        total_rebuf_sec += rebuf_sec
        total_smooth_mbps += smooth_mbps
        qoe_total += (quality_mbps - smooth_mbps) - mu * rebuf_sec

        done = (play_video_id >= video_num) or (len(net_env.players) == 0)
        next_state = (
            tracker.update_and_extract(delay, rebuf, video_size or 0.0, was_pause, net_env.players)
            if not done
            else np.zeros_like(state)
        )
        b0_after = float(net_env.players[0].get_buffer_size()) / 1000.0 if net_env.players else 0.0

        if record_trajectory:
            # Exact Eq. (3) retrospective per-chunk waste attribution:
            # unwatched downloaded chunk incurs bw_n = chunk_size_Mb directly on step t!
            chunk_waste_mb = 0.0 if (was_pause or is_watched) else (float(video_size or 0.0) * 8.0 / 1e6)
            step_reward = compute_step_reward(
                bitrate_mbps=quality_mbps,
                smoothness_mbps=smooth_mbps,
                rebuffer_sec=rebuf_sec,
                wasted_bw_mb=chunk_waste_mb,
                cond_watch_prob=cond_prob,
                is_watched=is_watched,
                is_pause=was_pause,
                mu=mu,
                nu=nu,
                use_ln_shaping=True,
            )
            trajectory.append({
                "step": step_idx,
                "state": state.tolist(),
                "action": int(action_id),
                "reward": float(step_reward),
                "next_state": next_state.tolist(),
                "done": bool(done),
                "b0_logs_sec": b0_before,
                "b0_next_logs_sec": b0_after,
                "target_buffer_sec": target_buf,
                "cond_watch_prob": cond_prob,
                "est_download_times_sec": list(est_times),
                "download_time_sec": float(delay) / 1000.0,
                "rebuffer_sec": rebuf_sec,
                "wasted_bw_mb": chunk_waste_mb,
                "is_watched": bool(is_watched),
                "smoothness_mbps": smooth_mbps,
            })

        state = next_state
        if done:
            break

    wasted_mb_total = sum_wasted_bytes * 8.0 / 1e6
    downloaded_mb_total = total_downloaded_bytes * 8.0 / 1e6
    utility = qoe_total - nu * wasted_mb_total
    wastage_pct = (100.0 * wasted_mb_total / downloaded_mb_total) if downloaded_mb_total > 0.0 else 0.0

    return {
        "utility": float(utility),
        "qoe": float(qoe_total),
        "waste_penalty": float(nu * wasted_mb_total),
        "mean_played_bitrate_mbps": float(np.mean(played_bitrates_mbps)) if played_bitrates_mbps else 0.0,
        "total_rebuffer_sec": float(total_rebuf_sec),
        "total_smoothness_mbps": float(total_smooth_mbps),
        "bandwidth_wastage_pct": float(wastage_pct),
        "steps": step_idx + 1,
        "trajectory": trajectory,
        "seeds": seeds.tolist(),
    }


def replay_episode_in_mmgc2022(
    raw_trajectory: List[Dict[str, Any]],
    trace_time,
    trace_bw,
    seeds: np.ndarray,
    optimizer: SimulatorBackedTrajectoryOptimizer,
    video_num: int = 7,
    stats: Optional[CurationStats] = None,
) -> Tuple[List[Dict[str, Any]], CurationStats]:
    """Execute Algorithm 1 inside a REAL MMGC2022 `Environment` with `copy.deepcopy` rollback!"""
    stats = stats if stats is not None else CurationStats()
    if not raw_trajectory:
        return [], stats

    class RealMMGC2022Adapter:
        def __init__(self):
            self.env = None
            self.tracker = None
            self.last_chunk_bitrate = None

        def reset(self):
            self.env = Environment(
                user_sample_id=0,
                all_cooked_time=trace_time,
                all_cooked_bw=trace_bw,
                video_num=video_num,
                seeds=np.asarray(seeds, dtype=int),
                quiet=True,
            )
            self.tracker = StateTracker()
            self.last_chunk_bitrate = [-1] * video_num
            return self.tracker.update_and_extract(0.0, 0.0, 0.0, False, self.env.players).tolist()

        def snapshot(self):
            return (
                copy.deepcopy(self.env),
                copy.deepcopy(self.tracker),
                list(self.last_chunk_bitrate),
            )

        def restore(self, snap):
            self.env, self.tracker, self.last_chunk_bitrate = copy.deepcopy(snap)

        def step(self, action_id: int, sleep_ms_override: Optional[float] = None):
            dec = decode_action(action_id, pause_ms=optimizer.pause_duration_ms)
            play_vid = self.env.get_start_video_id()
            if dec.is_pause:
                dl_vid, br = play_vid, 0
                sleep_ms = float(sleep_ms_override) if sleep_ms_override is not None else dec.sleep_time_ms
            else:
                off = dec.video_offset
                if off >= len(self.env.players) or self.env.players[off].get_remain_video_num() == 0:
                    valid = next((i for i, p in enumerate(self.env.players) if p.get_remain_video_num() > 0), None)
                    if valid is None:
                        dl_vid, br, sleep_ms = play_vid, 0, optimizer.pause_duration_ms
                    else:
                        dl_vid, br, sleep_ms = play_vid + valid, dec.bitrate_level, 0.0
                else:
                    dl_vid, br, sleep_ms = play_vid + off, dec.bitrate_level, 0.0

            rel_id = max(0, min(PLAYER_NUM - 1, int(dl_vid - play_vid)))
            cond_prob = 1.0
            if rel_id < len(self.env.players):
                p = self.env.players[rel_id]
                _, ret = p.get_user_model()
                c_cur, c_nxt = int(p.get_play_chunk()), int(p.get_chunk_counter())
                if ret and c_cur < len(ret) and c_nxt < len(ret):
                    cond_prob = conditional_watch_probability(float(ret[c_cur]), float(ret[c_nxt]))

            quality_mbps, smooth_mbps, is_watched = _compute_step_quality_and_smooth(
                self.env, int(dl_vid), int(br), float(sleep_ms), self.last_chunk_bitrate
            )
            delay, rebuf, vsize, _eov, play_video_id, waste_bytes = self.env.buffer_management(
                int(dl_vid), int(br), float(sleep_ms)
            )
            done = (play_video_id >= video_num) or (len(self.env.players) == 0)
            next_state = (
                self.tracker.update_and_extract(delay, rebuf, vsize or 0.0, sleep_ms > 0.0, self.env.players).tolist()
                if not done
                else [0.0] * StateTracker.STATE_DIM
            )
            # Exact Eq. (3) retrospective per-chunk waste attribution on step t
            chunk_waste_mb = 0.0 if (sleep_ms > 0.0 or is_watched) else (float(vsize or 0.0) * 8.0 / 1e6)
            info = {
                "smoothness_mbps": smooth_mbps,
                "wasted_bw_mb": chunk_waste_mb,
                "cond_watch_prob": cond_prob,
                "is_watched": is_watched,
            }
            return next_state, float(delay) / 1000.0, float(rebuf) / 1000.0, info, done

    raw_records: List[RawStepRecord] = []
    for i, rec in enumerate(raw_trajectory):
        dec_i = decode_action(int(rec["action"]))
        # Compute idle margin both from explicit pauses and Eq. (5) buffer slack
        pause_margin = 0.0
        for nxt in raw_trajectory[i + 1 : i + 5]:
            if int(nxt["action"]) == PAUSE_ACTION_ID:
                pause_margin += optimizer.pause_duration_ms / 1000.0
            else:
                break
        replenish = optimizer.chunk_duration_sec if (not dec_i.is_pause and dec_i.video_offset == 0) else 0.0
        eq5_slack = max(
            0.0,
            float(rec["b0_logs_sec"]) + replenish - float(rec.get("download_time_sec", 0.5)) - float(rec["b0_next_logs_sec"]),
        )
        idle_margin = max(pause_margin, eq5_slack)
        est_t = tuple(rec.get("est_download_times_sec", (0.3, 0.5, 0.8)))
        sleep_ms_logged = (
            max(1.0, float(rec.get("download_time_sec", 0.25)) * 1000.0)
            if int(rec["action"]) == PAUSE_ACTION_ID
            else optimizer.pause_duration_ms
        )
        raw_records.append(RawStepRecord(
            action_id=int(rec["action"]),
            b0_logs_sec=float(rec["b0_logs_sec"]),
            b0_next_logs_sec=float(rec["b0_next_logs_sec"]),
            target_buffer_sec=float(rec["target_buffer_sec"]),
            cond_watch_prob=float(rec["cond_watch_prob"]),
            estimated_download_times_sec=est_t,
            logged_idle_margin_sec=idle_margin,
            is_watched=bool(rec.get("is_watched", True)),
            smoothness_mbps=float(rec.get("smoothness_mbps", 0.0)),
            wasted_bw_mb=float(rec.get("wasted_bw_mb", 0.0)),
            sleep_time_ms=sleep_ms_logged,
        ))

    return optimizer.replay_session(RealMMGC2022Adapter(), raw_records, stats=stats)


def curate_closed_loop_session(
    ref_agent: Any,
    trace_time,
    trace_bw,
    video_num: int = 7,
    seed: int = 42,
    b_th_future: float = 1.0,
    min_post_upgrade_buf_sec: float = 1.2,
    enable_qoe_opt: bool = True,
    enable_bw_opt: bool = True,
    enable_stall_downgrade: bool = True,
    mu: float = 1.85,
    nu: float = 0.5,
    max_steps: int = 600,
) -> Dict[str, Any]:
    """Closed-loop Simulator-Backed Algorithm 1 curation on a source trace (OBOE/FCC).

    Queries `ref_agent` on the current post-edit simulator state (eliminating open-loop
    timeline desynchronization) and verifies every bitrate upgrade, stall downgrade, and
    excessive-prefetch PAUSE(250 ms) conversion via exact `copy.deepcopy` simulator rollback.
    """
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 100, size=(video_num, 2))
    env = Environment(
        user_sample_id=seed,
        all_cooked_time=trace_time,
        all_cooked_bw=trace_bw,
        video_num=video_num,
        seeds=seeds,
        quiet=True,
    )
    ref_agent.Initialize()
    tracker = StateTracker()
    last_chunk_bitrate = [-1] * video_num

    delay, rebuf, vsize, eov, pvid = 0.0, 0.0, 0.0, False, 0
    was_pause = False
    qoe_total, sum_wasted_bytes, total_dl_bytes, total_rebuf_sec = 0.0, 0.0, 0.0, 0.0
    played_bitrates: List[float] = []
    curated_traj: List[Dict[str, Any]] = []
    counts = {"upgrades": 0, "downgrades": 0, "pauses": 0, "rollbacks": 0}

    state = tracker.update_and_extract(0.0, 0.0, 0.0, False, env.players)
    for step_idx in range(max_steps):
        dl_vid, br, sl_ms = ref_agent.run(
            delay, rebuf, vsize, eov, pvid, env.players, first_step=(step_idx == 0)
        )
        if sl_ms == 0.0:
            rel_chk = int(dl_vid - env.get_start_video_id())
            if not (0 <= rel_chk < len(env.players)) or env.players[rel_chk].get_remain_video_num() == 0:
                valid = next((i for i, p in enumerate(env.players) if p.get_remain_video_num() > 0), None)
                if valid is None:
                    sl_ms, dl_vid, br = PAUSE_DURATION_MS, pvid, 0
                else:
                    dl_vid = env.get_start_video_id() + valid
        rel_ref = max(0, min(PLAYER_NUM - 1, int(dl_vid - env.get_start_video_id())))
        a_ref = PAUSE_ACTION_ID if sl_ms > 0.0 else encode_action(rel_ref, int(br), is_pause=False)

        snap_env = copy.deepcopy(env)
        snap_lb = list(last_chunk_bitrate)

        def _try_action(aid: int, sleep_override: Optional[float] = None):
            e_c = copy.deepcopy(snap_env)
            lb_c = list(snap_lb)
            dec = decode_action(aid, pause_ms=PAUSE_DURATION_MS)
            pv = e_c.get_start_video_id()
            if dec.is_pause:
                dv, bl, sl = pv, 0, float(sleep_override) if sleep_override is not None else PAUSE_DURATION_MS
            else:
                off = dec.video_offset
                if off >= len(e_c.players) or e_c.players[off].get_remain_video_num() == 0:
                    return None
                dv, bl, sl = pv + off, dec.bitrate_level, 0.0
            qm, sm, iw = _compute_step_quality_and_smooth(e_c, dv, bl, sl, lb_c)
            d_ms, r_ms, vs_b, ev, npv, wb = e_c.buffer_management(dv, bl, sl)
            b0_a = e_c.players[0].get_buffer_size() / 1000.0 if e_c.players else 0.0
            cw = 0.0 if (sl > 0.0 or iw) else (float(vs_b or 0.0) * 8.0 / 1e6)
            cp_v = float(state[5 + min(PLAYER_NUM - 1, max(0, dv - pv))])
            rew = compute_step_reward(qm, sm, r_ms / 1000.0, cw, cp_v, iw, sl > 0.0, mu=mu, nu=nu, use_ln_shaping=True)
            return (e_c, lb_c, d_ms, r_ms, vs_b, ev, npv, wb, qm, sm, iw, sl, b0_a, rew, cw)

        base = _try_action(a_ref, sleep_override=sl_ms if a_ref == PAUSE_ACTION_ID else None)
        chosen, chosen_a, mod_tag = base, a_ref, "unchanged"

        b0_now = env.players[0].get_buffer_size() / 1000.0 if env.players else 0.0
        harm_bw = max(harmonic_mean(tracker.bw_hist), 0.5)

        if a_ref != PAUSE_ACTION_ID:
            dec = decode_action(a_ref)
            off, lvl = dec.video_offset, dec.bitrate_level
            tbuf = env.players[off].get_buffer_size() / 1000.0
            cp = float(state[5 + off])
            sz = env.players[off].get_undownloaded_video_size(1) if env.players[off].get_remain_video_num() > 0 else None
            t_max = (float(sz[-1][0]) * 8.0 / 1e6) / harm_bw if sz else 1.0

            converted_pause = False
            # 1. Bandwidth-oriented excessive future-video prefetch suppression (Eqs. 8-9)
            if enable_bw_opt and off > 0 and tbuf > max(cp * t_max, b_th_future):
                cand = _try_action(PAUSE_ACTION_ID, sleep_override=PAUSE_DURATION_MS)
                if cand is not None and cand[3] == 0.0 and cand[12] >= 0.8:
                    chosen, chosen_a, mod_tag, converted_pause = cand, PAUSE_ACTION_ID, "pause_conversion", True
                    counts["pauses"] += 1

            # 2. QoE-oriented safe bitrate upgrade (Eqs. 5-7 + simulator rollback guard)
            if not converted_pause and enable_qoe_opt and lvl < (NUM_BITRATES - 1) and base[3] == 0.0:
                for cand_lvl in range(NUM_BITRATES - 1, lvl, -1):
                    d_est = (float(sz[cand_lvl][0]) * 8.0 / 1e6) / harm_bw if sz else 1.0
                    if b0_now - d_est > 0.45:
                        cand_aid = encode_action(off, cand_lvl, is_pause=False)
                        cand = _try_action(cand_aid)
                        if (
                            cand is not None
                            and cand[3] == 0.0
                            and cand[12] >= min_post_upgrade_buf_sec
                            and cand[13] > base[13] + 0.05
                        ):
                            chosen, chosen_a, mod_tag = cand, cand_aid, "qoe_upgrade"
                            counts["upgrades"] += 1
                            break
                        else:
                            counts["rollbacks"] += 1

            # 3. Stall-prevention conservative downgrade (symmetric rollback guard)
            if not converted_pause and enable_stall_downgrade and base[3] > 0.0 and lvl > 0:
                best_c, best_a = chosen, chosen_a
                for cand_lvl in range(lvl - 1, -1, -1):
                    cand_aid = encode_action(off, cand_lvl, is_pause=False)
                    cand = _try_action(cand_aid)
                    if cand is not None and cand[3] < best_c[3] and cand[13] > best_c[13]:
                        best_c, best_a = cand, cand_aid
                if best_a != chosen_a:
                    chosen, chosen_a, mod_tag = best_c, best_a, "stall_downgrade"
                    counts["downgrades"] += 1

        env, last_chunk_bitrate, delay, rebuf, vsize, eov, pvid, wb, qm, sm, iw, sl_used, _, step_rew, cw = chosen
        if hasattr(ref_agent, "sleep_time"):
            ref_agent.sleep_time = float(sl_used)
        was_pause = sl_used > 0.0
        rebuf_sec = float(rebuf) / 1000.0
        if not was_pause and vsize:
            total_dl_bytes += float(vsize)
        if iw:
            played_bitrates.append(qm)
        sum_wasted_bytes += float(wb)
        total_rebuf_sec += rebuf_sec
        qoe_total += (qm - sm) - mu * rebuf_sec

        done = (pvid >= video_num) or (len(env.players) == 0)
        next_state = (
            tracker.update_and_extract(delay, rebuf, vsize or 0.0, was_pause, env.players)
            if not done
            else np.zeros_like(state)
        )
        curated_traj.append({
            "step": step_idx,
            "state": state.tolist(),
            "action": int(chosen_a),
            "ref_action": int(a_ref),
            "reward": float(step_rew),
            "next_state": next_state.tolist(),
            "done": bool(done),
            "rebuffer_sec": rebuf_sec,
            "wasted_bw_mb": cw,
            "modification": mod_tag,
        })
        state = next_state
        if done:
            break

    w_mb = sum_wasted_bytes * 8.0 / 1e6
    d_mb = total_dl_bytes * 8.0 / 1e6
    return {
        "utility": float(qoe_total - nu * w_mb),
        "qoe": float(qoe_total),
        "mean_played_bitrate_mbps": float(np.mean(played_bitrates)) if played_bitrates else 0.0,
        "total_rebuffer_sec": float(total_rebuf_sec),
        "bandwidth_wastage_pct": (100.0 * w_mb / d_mb) if d_mb > 0.0 else 0.0,
        "counts": counts,
        "trajectory": curated_traj,
    }
