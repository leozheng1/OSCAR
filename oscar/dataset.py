"""Sequence dataset for recurrent offline RL training (Table 1: L_seq = 20)."""

import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np
import torch
from torch.utils.data import Dataset


class OfflineSequenceDataset(Dataset):
    """Fixed-length sequence dataset respecting episode boundaries (Table 1).

    Each item returns:
      - states:      [L_seq, input_dim]
      - next_states: [L_seq, input_dim]
      - action:      scalar int64 (action at final step of window)
      - reward:      scalar float32 (reward at final step)
      - done:        scalar float32 (done flag at final step)
    """

    def __init__(
        self,
        episodes: Sequence[Sequence[Dict]],
        sequence_length: int = 20,
        input_dim: int = 52,
    ):
        self.sequence_length = int(sequence_length)
        self.input_dim = int(input_dim)
        self.windows: List[Tuple[np.ndarray, np.ndarray, int, float, float]] = []
        self.action_counts = np.zeros(16, dtype=np.int64)

        for ep in episodes:
            if not ep:
                continue
            states = np.asarray([self._fit_dim(step["state"]) for step in ep], dtype=np.float32)
            next_states = np.asarray([self._fit_dim(step["next_state"]) for step in ep], dtype=np.float32)
            actions = [int(step["action"]) for step in ep]
            rewards = [float(step["reward"]) for step in ep]
            dones = [1.0 if step.get("done", False) else 0.0 for step in ep]

            for a in actions:
                if 0 <= a < 16:
                    self.action_counts[a] += 1

            ep_len = len(ep)
            for end_idx in range(ep_len):
                start_idx = max(0, end_idx - self.sequence_length + 1)
                s_win = states[start_idx : end_idx + 1]
                ns_win = next_states[start_idx : end_idx + 1]
                if s_win.shape[0] < self.sequence_length:
                    pad_n = self.sequence_length - s_win.shape[0]
                    # Zero-pad prefix so LSTM hidden states start clean at episode boundaries
                    s_win = np.concatenate([np.zeros((pad_n, self.input_dim), dtype=np.float32), s_win], axis=0)
                    ns_win = np.concatenate([np.zeros((pad_n, self.input_dim), dtype=np.float32), ns_win], axis=0)
                self.windows.append((s_win, ns_win, actions[end_idx], rewards[end_idx], dones[end_idx]))

    def _fit_dim(self, vec) -> np.ndarray:
        arr = np.nan_to_num(np.asarray(vec, dtype=np.float32).reshape(-1), nan=0.0)
        if arr.size < self.input_dim:
            arr = np.pad(arr, (0, self.input_dim - arr.size), mode="constant")
        elif arr.size > self.input_dim:
            arr = arr[: self.input_dim]
        return arr

    def empirical_action_support_mask(self, min_freq: float = 0.05) -> torch.Tensor:
        """Return boolean mask over 16 actions whose logged frequency >= min_freq (Table 4)."""
        total = max(1, int(self.action_counts.sum()))
        freqs = self.action_counts / float(total)
        mask = freqs >= float(min_freq)
        if not mask.any():
            mask[:] = True
        return torch.tensor(mask, dtype=torch.bool)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        s_win, ns_win, act, rew, done = self.windows[idx]
        return (
            torch.from_numpy(s_win),
            torch.from_numpy(ns_win),
            torch.tensor(act, dtype=torch.long),
            torch.tensor(rew, dtype=torch.float32),
            torch.tensor(done, dtype=torch.float32),
        )


class FullSequenceDataset(Dataset):
    """Consecutive L_seq-step recurrent blocks strictly inside episode boundaries (Table 1).

    Supports both 1-step and n-step multi-step distributional Bellman returns with exact
    continuous LSTM hidden-state alignment between s_t and s_{t+K} in a single forward pass.
    """

    def __init__(
        self,
        episodes: Sequence[Sequence[Dict]],
        sequence_length: int = 20,
        input_dim: int = 52,
        stride: int = 5,
        n_step: int = 1,
        gamma: float = 0.99,
    ):
        self.sequence_length = int(sequence_length)
        self.input_dim = int(input_dim)
        self.n_step = max(1, int(n_step))
        self.gamma = float(gamma)
        self.ext_len = self.sequence_length + self.n_step
        self.blocks: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        self.action_counts = np.zeros(16, dtype=np.int64)

        for ep in episodes:
            if not ep:
                continue
            ep_len = len(ep)
            states = np.asarray([self._fit_dim(step["state"]) for step in ep], dtype=np.float32)
            next_states = np.asarray([self._fit_dim(step["next_state"]) for step in ep], dtype=np.float32)
            actions = np.asarray([int(step["action"]) for step in ep], dtype=np.int64)
            rewards = np.asarray([float(step["reward"]) for step in ep], dtype=np.float32)
            dones = np.asarray([1.0 if step.get("done", False) else 0.0 for step in ep], dtype=np.float32)

            for a in actions:
                if 0 <= a < 16:
                    self.action_counts[a] += 1

            # Extended state sequence [s_0, ..., s_{T-1}, s_T] for single-pass recurrent alignment
            full_states = np.concatenate([states, next_states[-1:]], axis=0)

            # Precompute exact n-step discounted return, done flag, discount gamma^K, step horizon K,
            # and full-trajectory discounted return-to-go G_t (for unbiased MC+TD CRR advantage)
            r_n = np.zeros(ep_len, dtype=np.float32)
            d_n = np.zeros(ep_len, dtype=np.float32)
            g_n = np.zeros(ep_len, dtype=np.float32)
            k_n = np.ones(ep_len, dtype=np.int64)
            mc_ret = np.zeros(ep_len, dtype=np.float32)
            g_acc = 0.0
            for t in range(ep_len - 1, -1, -1):
                g_acc = float(rewards[t]) + (0.0 if dones[t] > 0.5 else self.gamma * g_acc)
                mc_ret[t] = g_acc
            for t in range(ep_len):
                acc = 0.0
                g_pow = 1.0
                hit_done = False
                steps_taken = 0
                for k in range(self.n_step):
                    if t + k >= ep_len:
                        break
                    acc += g_pow * float(rewards[t + k])
                    steps_taken = k + 1
                    g_pow *= self.gamma
                    if dones[t + k] > 0.5:
                        hit_done = True
                        break
                r_n[t] = acc
                d_n[t] = 1.0 if hit_done else 0.0
                g_n[t] = 0.0 if hit_done else (self.gamma ** steps_taken)
                k_n[t] = steps_taken

            starts = list(range(0, max(1, ep_len - self.sequence_length + 1), max(1, int(stride))))
            if ep_len > self.sequence_length and starts[-1] != ep_len - self.sequence_length:
                starts.append(ep_len - self.sequence_length)

            for st in starts:
                en = min(ep_len, st + self.sequence_length)
                valid_len = en - st
                avail = min(self.ext_len, (ep_len + 1) - st)

                s_ext = np.zeros((self.ext_len, self.input_dim), dtype=np.float32)
                s_ext[:avail] = full_states[st : st + avail]

                a_blk = np.zeros((self.sequence_length,), dtype=np.int64)
                r_blk = np.zeros((self.sequence_length,), dtype=np.float32)
                d_blk = np.ones((self.sequence_length,), dtype=np.float32)
                g_blk = np.zeros((self.sequence_length,), dtype=np.float32)
                mc_blk = np.zeros((self.sequence_length,), dtype=np.float32)
                npos_blk = np.zeros((self.sequence_length,), dtype=np.int64)
                m_blk = np.zeros((self.sequence_length,), dtype=np.float32)

                a_blk[:valid_len] = actions[st:en]
                r_blk[:valid_len] = r_n[st:en]
                d_blk[:valid_len] = d_n[st:en]
                g_blk[:valid_len] = g_n[st:en]
                mc_blk[:valid_len] = mc_ret[st:en]
                npos_blk[:valid_len] = np.clip(
                    np.arange(valid_len, dtype=np.int64) + k_n[st:en], 0, self.ext_len - 1
                )
                m_blk[:valid_len] = 1.0
                self.blocks.append((s_ext, a_blk, r_blk, d_blk, g_blk, mc_blk, npos_blk, m_blk))

    def _fit_dim(self, vec) -> np.ndarray:
        arr = np.nan_to_num(np.asarray(vec, dtype=np.float32).reshape(-1), nan=0.0)
        if arr.size < self.input_dim:
            arr = np.pad(arr, (0, self.input_dim - arr.size), mode="constant")
        elif arr.size > self.input_dim:
            arr = arr[: self.input_dim]
        return arr

    def empirical_action_support_mask(self, min_freq: float = 0.05) -> torch.Tensor:
        total = max(1, int(self.action_counts.sum()))
        freqs = self.action_counts / float(total)
        mask = freqs >= float(min_freq)
        if not mask.any():
            mask[:] = True
        return torch.tensor(mask, dtype=torch.bool)

    def __len__(self) -> int:
        return len(self.blocks)

    def __getitem__(self, idx: int):
        s_ext, a, r, d, g, mc, npos, m = self.blocks[idx]
        return (
            torch.from_numpy(s_ext),
            torch.from_numpy(a),
            torch.from_numpy(r),
            torch.from_numpy(d),
            torch.from_numpy(g),
            torch.from_numpy(mc),
            torch.from_numpy(npos),
            torch.from_numpy(m),
        )


def load_episodes_jsonl(path: Path) -> List[List[Dict]]:
    """Load trajectory episodes from a JSONL file (one JSON list/dict per line)."""
    episodes: List[List[Dict]] = []
    current: List[Dict] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if isinstance(obj, list):
                episodes.append(obj)
            elif isinstance(obj, dict) and "trajectory" in obj and isinstance(obj["trajectory"], list):
                episodes.append(obj["trajectory"])
            elif isinstance(obj, dict):
                current.append(obj)
                if obj.get("done", False):
                    episodes.append(current)
                    current = []
    if current:
        episodes.append(current)
    return episodes


def split_sessions(items: Sequence, train_ratio: float = 0.8, seed: int = 42) -> Tuple[List, List]:
    """Deterministic session/pairing-level 80/20 split (Section 3.1)."""
    indices = np.arange(len(items))
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    cut = int(round(len(items) * train_ratio))
    train_items = [items[i] for i in indices[:cut]]
    test_items = [items[i] for i in indices[cut:]]
    return train_items, test_items
