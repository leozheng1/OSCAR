"""Stage 1 (Section 2.2): Collect raw offline behavioral trajectories in the MMGC2022 simulator.

Supports all 5 list-wise SABR behavioral policies from Section 3.1:
  mpc_fixed_preload, pdas, dhp, dam, incendio

Example:
    python scripts/collect_trajectories.py --trace-set oboe --policies mpc_fixed_preload pdas dhp dam incendio --max-traces 40 --output logs/raw_trajectories.jsonl
"""

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from simulator.short_video_load_trace import load_trace
from baselines.mpc_fixed_preload import Algorithm as MpcFixedPreload
from baselines.pdas import Algorithm as PDAS
from baselines.dhp import Algorithm as DHP
from baselines.tf_baselines import TFBaselineAlgorithm
from oscar.mmgc_runner import run_official_mmgc2022_session


TRACE_DIRS = {
    "medium": PROJECT_ROOT / "data" / "network_traces" / "medium",
    "mixed": PROJECT_ROOT / "data" / "network_traces" / "mixed",
    "high": PROJECT_ROOT / "data" / "network_traces" / "high",
    "low": PROJECT_ROOT / "data" / "network_traces" / "low",
    "oboe": PROJECT_ROOT / "data" / "network_traces" / "oboe",
    "fcc": PROJECT_ROOT / "data" / "network_traces" / "fcc",
}


def build_policy(name: str):
    if name == "mpc_fixed_preload":
        return MpcFixedPreload()
    if name == "pdas":
        return PDAS()
    if name == "dhp":
        return DHP()
    if name == "dam":
        return TFBaselineAlgorithm("DAM")
    if name == "incendio":
        return TFBaselineAlgorithm("Incendio")
    raise ValueError(f"Unknown behavioral policy: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-sets", nargs="+", choices=list(TRACE_DIRS.keys()), default=["oboe", "fcc"])
    parser.add_argument(
        "--policies",
        nargs="+",
        choices=["mpc_fixed_preload", "pdas", "dhp", "dam", "incendio"],
        default=["mpc_fixed_preload", "pdas", "dhp"],
    )
    parser.add_argument("--max-traces-per-set", type=int, default=0, help="0 = all traces in each set")
    parser.add_argument("--video-num", type=int, default=7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "logs" / "raw_trajectories.jsonl")
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    total_transitions = 0
    with args.output.open("w", encoding="utf-8") as f:
        for tset in args.trace_sets:
            times, bws = load_trace(str(TRACE_DIRS[tset]) + "/")
            n_traces = len(times) if args.max_traces_per_set <= 0 else min(len(times), args.max_traces_per_set)
            for pol_name in args.policies:
                agent = build_policy(pol_name)
                pol_steps = 0
                for t_idx in range(n_traces):
                    res = run_official_mmgc2022_session(
                        agent, times[t_idx], bws[t_idx],
                        video_num=args.video_num, seed=args.seed + t_idx,
                        record_trajectory=True,
                    )
                    ep_bundle = {
                        "policy": pol_name,
                        "trace_set": tset,
                        "trace_idx": t_idx,
                        "video_num": args.video_num,
                        "seeds": res["seeds"],
                        "raw_utility": res["utility"],
                        "trajectory": res["trajectory"],
                    }
                    f.write(json.dumps(ep_bundle) + "\n")
                    pol_steps += len(res["trajectory"])
                total_transitions += pol_steps
                print(f"  [{tset} | {pol_name}] {n_traces} sessions -> {pol_steps} transitions", flush=True)

    print(f"Total collected: {total_transitions} transitions -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
