"""Clean TF2-compatible inference wrappers for DAM and Incendio checkpoints (Section 3.1)."""

import math
from pathlib import Path
import threading
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CACHE = {}
_LOCK = threading.Lock()


class _TFActorGraph:
    def __init__(self, name: str):
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        import tensorflow as tf
        tf.compat.v1.disable_eager_execution()
        if name == "DAM":
            prefix = PROJECT_ROOT / "checkpoints" / "dam" / "nn_model_ep_23100.ckpt"
        else:
            prefix = PROJECT_ROOT / "checkpoints" / "incendio" / "nn_model_ep_14000.ckpt"
        self.graph = tf.Graph()
        with self.graph.as_default():
            saver = tf.compat.v1.train.import_meta_graph(str(prefix) + ".meta", clear_devices=True)
        cfg = tf.compat.v1.ConfigProto(
            device_count={"GPU": 0}, intra_op_parallelism_threads=1, inter_op_parallelism_threads=1
        )
        self.session = tf.compat.v1.Session(graph=self.graph, config=cfg)
        saver.restore(self.session, str(prefix))

        shape = [None, 5, 5] if name == "DAM" else [None, 8, 6]
        inputs = [
            op.outputs[0]
            for op in self.graph.get_operations()
            if op.type == "Placeholder" and "_actor/" in op.name
            and op.outputs[0].shape.rank == 3 and op.outputs[0].shape.as_list() == shape
        ]
        self.input = inputs[0]
        actors = [
            op.outputs[0]
            for op in self.graph.get_operations()
            if op.type == "Softmax" and "_actor" in op.name and "gradients" not in op.name
        ]
        if name == "DAM":
            actors = [t for t in actors if t.shape.as_list()[-1] == 16]
        else:
            actors.sort(key=lambda t: -t.shape.as_list()[-1])
        self.outputs = actors
        self.lock = threading.Lock()

    def predict(self, state: np.ndarray):
        with self.lock:
            out = self.session.run(self.outputs, {self.input: state[None].astype(np.float32)})
        return [np.asarray(x[0], dtype=np.float64) for x in out]


def _get_graph(name: str) -> _TFActorGraph:
    with _LOCK:
        if name not in _CACHE:
            _CACHE[name] = _TFActorGraph(name)
    return _CACHE[name]


class TFBaselineAlgorithm:
    """MMGC2022-compatible controller for DAM or Incendio pretrained checkpoints."""

    def __init__(self, name: str):
        assert name in ("DAM", "Incendio")
        self.name = name
        self.actor = _get_graph(name)
        self.Initialize()

    def Initialize(self):
        self.state = np.zeros((5, 5) if self.name == "DAM" else (8, 6), dtype=np.float32)
        self.bandwidth = 0.0
        self.bandwidth_list = np.zeros(5, dtype=np.float64)
        self.harmonic_bw = 0.0
        self.sleep_time = 0.0
        self.last_sleep_time = 0.0
        # Persistent per-slot arrays matching original misc/DAM.py and misc/Incendio.py
        self.next_chunk_ratio = [0.0] * 5
        self.condition_prob = [0.0] * 5
        self.buffer_size = [0.0] * 5
        self.last_bitrate = [1] * 5
        self.lastlast_bitrate = [1] * 5
        self.bmin = [0.0] * 5

    def run(self, delay, rebuf, video_size, end_of_video, play_video_id, Players, first_step=False):
        if first_step:
            self.Initialize()
        delay_s = float(delay) / 1000.0
        video_size_mb = float(video_size) * 8.0 / 1e6
        self.last_sleep_time = self.sleep_time

        if self.last_sleep_time == 0.0 and delay_s > 0.0:
            self.bandwidth = video_size_mb / delay_s
            self.bandwidth_list = np.roll(self.bandwidth_list, -1)
            self.bandwidth_list[-1] = self.bandwidth
            pos = [v for v in self.bandwidth_list if v > 0.0]
            self.harmonic_bw = len(pos) / sum(1.0 / v for v in pos) if pos else 1.0

        for i in range(min(len(Players), 5)):
            p = Players[i]
            if p.get_remain_video_num() > 0:
                sizes = p.get_undownloaded_video_size(1)
                ratio = sum(
                    sizes[q][0] * 8.0 / 1e6 * 5.0 / [750, 1200, 1850][q] for q in range(3)
                ) / 3.0
            else:
                ratio = 1.0
            self.next_chunk_ratio[i] = ratio
            _, rates = p.get_user_model()
            c_dl = min(int(p.get_chunk_counter()), len(rates) - 1)
            c_pl = min(int(p.get_play_chunk()), len(rates) - 1)
            self.condition_prob[i] = float(rates[c_dl]) / max(float(rates[c_pl]), 1e-8)
            self.buffer_size[i] = float(p.get_buffer_size()) / 1000.0
            dl = p.get_downloaded_bitrate()
            if len(dl) > 0:
                self.last_bitrate[i] = int(dl[-1])
                self.lastlast_bitrate[i] = int(dl[-2] - dl[-1]) if len(dl) > 1 else 0
            self.bmin[i] = math.exp(-2.0 * self.harmonic_bw - i)

        if self.name == "DAM":
            rows = [
                [self.bandwidth],
                self.next_chunk_ratio,
                self.condition_prob,
                self.buffer_size,
                self.last_bitrate,
            ]
        else:
            rows = [
                [self.bandwidth] if self.last_sleep_time == 0.0 else [],
                self.bmin,
                self.condition_prob,
                self.buffer_size,
                self.next_chunk_ratio,
                [float(rebuf)],
                self.last_bitrate,
                self.lastlast_bitrate,
            ]

        self.state = np.roll(self.state, -1, axis=1)
        for i, row in enumerate(rows):
            for j, val in enumerate(row):
                self.state[i, -j - 1] = val

        masks = [True] * 6
        if self.name == "DAM":
            if Players[0].get_remain_video_num() == 0 or self.buffer_size[0] > 2.0:
                masks[5] = False
            for i in range(min(len(Players), 5)):
                if Players[i].get_remain_video_num() > 0 and self.buffer_size[i] < 3.0:
                    masks[i] = False
                    if self.buffer_size[i] == 0.0:
                        break
            prob = self.actor.predict(self.state)[0].copy()
            for i in range(5):
                if masks[i]:
                    prob[i * 3 : i * 3 + 3] = 0.0
            if masks[5]:
                prob[3:15] = 0.0
            action = int(prob.argmax()) if prob[:15].any() else 15
            if action == 15:
                self.sleep_time = 250.0
                return int(play_video_id), 0, 250.0
            offset, quality = divmod(action, 3)
            self.sleep_time = 0.0
            return int(play_video_id + offset), int(quality), 0.0
        else:
            if self.buffer_size[0] > 0.5 or Players[0].get_remain_video_num() == 0:
                masks[5] = False
            for i in range(min(len(Players), 5)):
                if Players[i].get_remain_video_num() > 0 and self.buffer_size[i] < 3.0:
                    masks[i] = False
            buf_prob, _ = self.actor.predict(self.state)
            bp = buf_prob.copy()
            for i in range(6):
                if masks[i]:
                    bp[i] = 0.0
            offset = int(bp.argmax()) if bp.any() else 5
            if offset == 5:
                self.sleep_time = 250.0
                return int(play_video_id), 0, 250.0
            # Two-pass bitrate prediction matching misc/Incendio.py lines 281-300
            for row_idx in range(2, 8):
                self.state[row_idx, 0] = self.state[row_idx, -1 - offset]
            _, br_prob = self.actor.predict(self.state)
            quality = int(br_prob.argmax())
            if offset >= len(Players) or Players[offset].get_remain_video_num() == 0:
                self.sleep_time = 200.0
                return int(play_video_id), 0, 200.0
            self.sleep_time = 0.0
            return int(play_video_id + offset), int(quality), 0.0
