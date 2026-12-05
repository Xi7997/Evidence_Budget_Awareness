"""Accuracy, coverage and PRM cost of saved runs, with paired bootstrap differences.

Each --runs entry is NAME=DIR[,DIR...]: the repetitions of one method at one budget (directories written by
run_experiment.py). Per problem the outcome is averaged over repetitions; methods are compared on the problems present
in all their runs, and differences are bootstrapped over problems (10,000 resamples, 95% interval).

  python scripts/aggregate.py \\
      --runs full=outputs/q_full_r1_b30k,outputs/q_full_r2_b30k,outputs/q_full_r3_b30k \\
             base=outputs/q_base_r1_b30k,outputs/q_base_r2_b30k,outputs/q_base_r3_b30k \\
      --budget 30000 --compare full base
"""
import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evidence_search.metrics import evaluate  # noqa: E402

KEYS = ("vote", "max", "coverage")


def load(dirs, budget):
    """pid -> list over repetitions of metric dicts (plus PRM tokens)."""
    out = {}
    for d in dirs:
        for f in Path(d).glob("*.json"):
            r = json.loads(f.read_text())
            m = evaluate(r["nodes"], budget)
            m["prm_tokens"] = sum(n["prm_tokens"] for n in r["nodes"] if n["total_cost"] <= budget)
            out.setdefault(r["id"], []).append(m)
    return out


def boot(d, n=10000, seed=0):
    rng = random.Random(seed)
    bs = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return float(np.mean(d)), bs[int(0.025 * n) - 1], bs[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, metavar="NAME=DIR[,DIR...]")
    ap.add_argument("--budget", type=float, required=True, help="read candidates created within this budget")
    ap.add_argument("--compare", nargs="*", default=[], help="pairs of method names: A B [C D ...] -> A - B")
    a = ap.parse_args()

    data = {}
    for spec in a.runs:
        name, dirs = spec.split("=", 1)
        data[name] = load(dirs.split(","), a.budget)
    common = sorted(set.intersection(*(set(v) for v in data.values())))
    print(f"{len(common)} problems in common, budget {a.budget:g}")
    mean = {name: {p: {k: np.mean([m[k] for m in v[p]]) for k in (*KEYS, "prm_tokens")} for p in common}
            for name, v in data.items()}
    print(f"{'method':16s}" + "".join(f"{k:>10s}" for k in KEYS) + f"{'PRM tok':>12s}")
    for name, per in mean.items():
        row = [np.mean([per[p][k] for p in common]) for k in KEYS]
        prm = np.mean([per[p]["prm_tokens"] for p in common])
        print(f"{name:16s}" + "".join(f"{v:10.3f}" for v in row) + f"{prm / 1000:11.0f}K")
    for x, y in zip(a.compare[::2], a.compare[1::2]):
        d, lo, hi = boot([mean[x][p]["vote"] - mean[y][p]["vote"] for p in common])
        star = "*" if lo > 0 or hi < 0 else ""
        print(f"weighted vote {x} - {y}: {d * 100:+.1f} [{lo * 100:+.1f}, {hi * 100:+.1f}]{star}")


if __name__ == "__main__":
    main()
