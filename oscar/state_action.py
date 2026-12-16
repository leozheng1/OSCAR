"""Unified Section 2.2 state representation, StateTracker, and 16-action discrete space."""

from dataclasses import dataclass
from typing import List, Sequence
import numpy as np

from .metrics import conditional_watch_probability


PLAYER_NUM = 5
BITRATE_LEVELS_KBPS = (750, 1200, 1850)
NUM_BITRATES = len(BITRATE_LEVELS_KBPS)
PAUSE_ACTION_ID = PLAYER_NUM * NUM_BITRATES  # 15
NUM_ACTIONS = PAUSE_ACTION_ID + 1            # 16
PAUSE_DURATION_MS = 250.0


@dataclass(frozen=True)
class DecodedAction:
    """Decoded SABR decision corresponding to action id in {0, ..., 15}."""
    action_id: int
    is_pause: bool
    video_offset: int      # 0..4 (0 = currently playing video, 1..4 = future videos)
    bitrate_level: int     # 0..2 -> {750, 1200, 1850} kbps
    sleep_time_ms: float   # 0.0 for download, 250.0 for pause


def encode_action(video_offset: int, bitrate_level: int, is_pause: bool = False) -> int:
    if is_pause:
        return PAUSE_ACTION_ID
    if not (0 <= video_offset < PLAYER_NUM):
        raise ValueError(f"video_offset must be in [0, {PLAYER_NUM - 1}], got {video_offset}")
    if not (0 <= bitrate_level < NUM_BITRATES):
        raise ValueError(f"bitrate_level must be in [0, {NUM_BITRATES - 1}], got {bitrate_level}")
    return video_offset * NUM_BITRATES + bitrate_level


def decode_action(action_id: int, pause_ms: float = PAUSE_DURATION_MS) -> DecodedAction:
    if not (0 <= action_id < NUM_ACTIONS):
        raise ValueError(f"action_id must be in [0, {NUM_ACTIONS - 1}], got {action_id}")
    if action_id == PAUSE_ACTION_ID:
        return DecodedAction(
            action_id=action_id,
            is_pause=True,
            video_offset=0,
            bitrate_level=0,
            sleep_time_ms=float(pause_ms),
        )
    return DecodedAction(
        action_id=action_id,
        is_pause=False,
        video_offset=action_id // NUM_BITRATES,
        bitrate_level=action_id % NUM_BITRATES,
        sleep_time_ms=0.0,
    )


def harmonic_mean(values: Sequence[float]) -> float:
    pos = [float(v) for v in values if v > 0.0]
    if not pos:
        return 1.0
    return len(pos) / sum(1.0 / v for v in pos)


def build_state_vector(
    throughput_history_mbps: Sequence[float],
    last_download_time_sec: float,
    cond_watch_probs: Sequence[float],
    buffer_sizes_sec: Sequence[float],
    next_chunk_ratios: Sequence[float],
    last_bitrates_norm: Sequence[float],
    smoothness_diffs_norm: Sequence[float],
    bmin_matrix: Sequence[Sequence[float]] | None = None,
    target_dim: int = 52,
) -> np.ndarray:
    parts: List[np.ndarray] = [
        np.asarray(throughput_history_mbps, dtype=np.float32).reshape(-1),
        np.asarray([last_download_time_sec], dtype=np.float32),
        np.asarray(cond_watch_probs, dtype=np.float32).reshape(-1),
        np.asarray(buffer_sizes_sec, dtype=np.float32).reshape(-1),
        np.asarray(next_chunk_ratios, dtype=np.float32).reshape(-1),
        np.asarray(last_bitrates_norm, dtype=np.float32).reshape(-1),
        np.asarray(smoothness_diffs_norm, dtype=np.float32).reshape(-1),
    ]
    if bmin_matrix is not None:
        parts.append(np.asarray(bmin_matrix, dtype=np.float32).reshape(-1))
    flat = np.nan_to_num(np.concatenate(parts, axis=0), nan=0.0, posinf=0.0, neginf=0.0)
    if flat.size < target_dim:
        flat = np.pad(flat, (0, target_dim - flat.size), mode="constant")
    elif flat.size > target_dim:
        flat = flat[:target_dim]
    return flat.astype(np.float32)


class StateTracker:
    """Single source-of-truth 52-dim SABR state extractor shared across collection,
    simulator-backed replay, training, and online inference (Section 2.2).

    Exact 52-dim feature vector:
      - past k=5 chunk throughputs b_t (Mbps)             [5]
      - per-video conditional watch prob l_j (Eq. 1)      [5]
      - per-video buffer occupancy g_j (sec)              [5]
      - per-video next-chunk size ratio u_j (Mb)          [5]
      - per-video remaining chunk indicator / ratio       [5]
      - per-video last rebuffer time h_j (sec)            [5]
      - per-video last downloaded bitrate q_j (Mbps)      [5]
      - per-video quality variation f_j (Eq. 2, Mbps)     [5]
      - per-video adaptive prefetch margin (10 dims)     [10]
      - scalar harmonic bandwidth & last download delay   [2]
      Total = 5 + 5*7 + 10 + 2 = 52 dimensions.
    """

    STATE_DIM = 52

    def __init__(self):
        self.reset()

    def reset(self) -> None:
        self.bw_hist = np.zeros(5, dtype=np.float32)
        self.rebuf_hist = np.zeros(PLAYER_NUM, dtype=np.float32)
        self.last_delay_sec = 0.0

    def update_and_extract(
        self,
        delay_ms: float,
        rebuf_ms: float,
        video_size_bytes: float,
        was_pause: bool,
        players,
    ) -> np.ndarray:
        delay_sec = max(0.0, float(delay_ms) / 1000.0)
        rebuf_sec = max(0.0, float(rebuf_ms) / 1000.0)
        self.last_delay_sec = delay_sec

        if not was_pause and delay_sec > 0.0 and video_size_bytes > 0.0:
            bw_mbps = (float(video_size_bytes) * 8.0 / 1e6) / delay_sec
            self.bw_hist = np.roll(self.bw_hist, -1)
            self.bw_hist[-1] = min(bw_mbps, 50.0)
        self.rebuf_hist = np.roll(self.rebuf_hist, -1)
        self.rebuf_hist[-1] = rebuf_sec

        harm_bw = harmonic_mean(self.bw_hist)
        cond_probs = np.zeros(PLAYER_NUM, dtype=np.float32)
        buffers_sec = np.zeros(PLAYER_NUM, dtype=np.float32)
        next_sizes_mb = np.zeros(PLAYER_NUM, dtype=np.float32)
        remain_flags = np.zeros(PLAYER_NUM, dtype=np.float32)
        last_q = np.zeros(PLAYER_NUM, dtype=np.float32)
        smooth_f = np.zeros(PLAYER_NUM, dtype=np.float32)
        margins = np.zeros(10, dtype=np.float32)

        for idx in range(min(len(players), PLAYER_NUM)):
            p = players[idx]
            buffers_sec[idx] = float(p.get_buffer_size()) / 1000.0
            _, ret_rates = p.get_user_model()
            cur_c = int(p.get_play_chunk())
            nxt_c = int(p.get_chunk_counter())
            if ret_rates and cur_c < len(ret_rates) and nxt_c < len(ret_rates):
                cond_probs[idx] = conditional_watch_probability(
                    float(ret_rates[cur_c]), float(ret_rates[nxt_c])
                )

            rem = p.get_remain_video_num()
            remain_flags[idx] = 1.0 if rem > 0 else 0.0
            if rem > 0:
                sizes = p.get_undownloaded_video_size(1)
                avg_mb = float(np.mean([sizes[l][0] for l in range(NUM_BITRATES)])) * 8.0 / 1e6
                max_mb = float(sizes[-1][0]) * 8.0 / 1e6
                next_sizes_mb[idx] = avg_mb
                t_max = max_mb / max(harm_bw, 0.25)
                b_max = max(cond_probs[idx] * t_max, 1.0)
                margins[2 * idx] = t_max
                margins[2 * idx + 1] = buffers_sec[idx] - b_max

            dl = p.get_downloaded_bitrate()
            if dl:
                qc = BITRATE_LEVELS_KBPS[int(dl[-1])] / 1000.0
                qp = BITRATE_LEVELS_KBPS[int(dl[-2])] / 1000.0 if len(dl) >= 2 else qc
                last_q[idx] = qc
                smooth_f[idx] = abs(qc - qp)

        vec = np.concatenate([
            self.bw_hist / 10.0,                  # [5] normalized throughput history
            cond_probs,                           # [5] conditional watch probabilities l_j
            buffers_sec / 10.0,                   # [5] buffer occupancies g_j
            next_sizes_mb,                        # [5] average next-chunk size u_j (Mb)
            remain_flags,                         # [5] remaining-chunk indicator
            self.rebuf_hist,                      # [5] recent rebuffering history h_j
            last_q,                               # [5] last bitrate q_j (Mbps)
            smooth_f,                             # [5] quality variation f_j (Mbps)
            np.clip(margins, -10.0, 10.0) / 5.0,  # [10] max-bitrate download time & adaptive margin
            np.array([harm_bw / 10.0, self.last_delay_sec], dtype=np.float32),  # [2]
        ])
        assert vec.shape == (self.STATE_DIM,)
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
