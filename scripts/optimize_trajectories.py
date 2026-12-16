"""Stage 2a (Section 2.3 & Algorithm 1): Simulator-backed dual-objective offline trajectory optimization.

Replays logged episodes inside the short-video streaming simulator with snapshot/rollback guards,
PAUSE(250 ms) excessive-prefetch suppression, and recomputed successor states & realized rewards.

Example:
    python scripts/optimize_trajectories.py --input logs/raw_trajectories.jsonl --output logs/curated_trajectories.jsonl --b-th 1.0
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from simulator.short_video_load_trace import load_trace
from oscar.mmgc_runner import replay_episode_in_mmgc2022
from oscar.trajectory_optimizer import CurationStats, SimulatorBackedTrajectoryOptimizer


TRACE_DIRS = {
    "medium": PROJECT_ROOT / "data" / "network_traces" / "medium",
    "mixed": PROJECT_ROOT / "data" / "network_traces" / "mixed",
    "high": PROJECT_ROOT / "data" / "network_traces" / "high",
    "low": PROJECT_ROOT / "data" / "network_traces" / "low",
    "oboe": PROJECT_ROOT / "data" / "network_traces" / "oboe",
    "fcc": PROJECT_ROOT / "data" / "network_traces" / "fcc",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--b-th", type=float, default=1.0, help="Conservative buffer threshold b_i^{th} (s)")
    args = parser.parse_args()

    optimizer = SimulatorBackedTrajectoryOptimizer(
        conservative_buffer_threshold_sec=args.b_th,
        enable_qoe_opt=True,
        enable_bw_opt=True,
        enable_safety_rollback=True,
        use_ln_shaping=True,
    )
    trace_cache = {}
    stats = CurationStats()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.input.open("r", encoding="utf-8") as fin, args.output.open("w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            bundle = json.loads(line)
            tset = bundle["trace_set"]
            if tset not in trace_cache:
                trace_cache[tset] = load_trace(str(TRACE_DIRS[tset]) + "/")
            times, bws = trace_cache[tset]
            t_idx = int(bundle["trace_idx"])
            curated, stats = replay_episode_in_mmgc2022(
                raw_trajectory=bundle["trajectory"],
                trace_time=times[t_idx],
                trace_bw=bws[t_idx],
                seeds=bundle["seeds"],
                optimizer=optimizer,
                video_num=int(bundle.get("video_num", 7)),
                stats=stats,
            )
            fout.write(json.dumps(curated) + "\n")

    print(json.dumps(stats.summary_dict(), indent=2))


if __name__ == "__main__":
    main()
