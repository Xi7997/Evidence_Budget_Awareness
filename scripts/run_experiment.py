"""Run the search over a benchmark split at one budget.

One JSON tree per problem is written to <out>/<run-name>/<pid>.json; finished problems are skipped, so an
interrupted run resumes where it stopped. Run each budget (e.g. 5K / 10K / 20K / 30K) and each repetition as its own
run name. The policy model and the PRM must already be served (scripts/start_servers.sh).

  python scripts/run_experiment.py --data data/math500.jsonl --split data/splits/math500_level5.txt \\
      --model Qwen/Qwen2.5-7B-Instruct --template qwen2.5 --gen-port 10030 --prm-port 10040 \\
      --preset full --budget 30000 --run-name qwen25_full_r1_b30k --n-jobs 24
"""
import argparse
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evidence_search.policy import StepPolicy  # noqa: E402
from evidence_search.prm import PRMClient  # noqa: E402
from evidence_search.runner import solve_to_file  # noqa: E402
from evidence_search.search import PRESETS, SearchConfig, make_config  # noqa: E402
from evidence_search.tasks import load_problems  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="JSONL written by scripts/prepare_data.py")
    ap.add_argument("--split", help="file with one problem id per line (default: all problems)")
    ap.add_argument("--model", required=True, help="policy model name as served by vLLM")
    ap.add_argument("--template", required=True, choices=["qwen2.5", "llama3.1", "granite3.3"])
    ap.add_argument("--gen-port", type=int, default=10030)
    ap.add_argument("--prm-port", type=int, default=10040)
    ap.add_argument("--preset", default="full", choices=list(PRESETS))
    ap.add_argument("--budget", type=float, required=True, help="generated-token budget")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--n-jobs", type=int, default=24, help="problems searched in parallel")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help=f"override SearchConfig fields, e.g. gate_m=3 rollouts_per_child=2 "
                         f"(fields: {', '.join(SearchConfig.__dataclass_fields__)})")
    a = ap.parse_args()

    overrides = {"budget": a.budget}
    for kv in a.set:
        k, v = kv.split("=", 1)
        default = SearchConfig.__dataclass_fields__[k].default
        overrides[k] = v.lower() in ("1", "true", "yes") if isinstance(default, bool) else type(default)(v)
    cfg = make_config(a.preset, **overrides)

    out_dir = Path(a.out) / a.run_name
    problems = [p for p in load_problems(a.data, a.split) if not (out_dir / f"{p.id}.json").exists()]
    print(f"{a.run_name}: {len(problems)} problems to run, config {cfg}", flush=True)
    policy = StepPolicy(a.model, a.gen_port, a.template, max_model_len=a.max_model_len, temperature=a.temperature)
    prm = PRMClient(a.prm_port)

    failed = 0
    with ThreadPoolExecutor(a.n_jobs) as pool:
        futures = {pool.submit(solve_to_file, p, cfg, policy, prm, out_dir / f"{p.id}.json"): p for p in problems}
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                fut.result()
                print(f"[{k}/{len(problems)}] {futures[fut].id} done", flush=True)
            except Exception:
                failed += 1
                print(f"[{k}/{len(problems)}] {futures[fut].id} failed\n{traceback.format_exc()}", flush=True)
    print(f"{a.run_name}: finished, {failed} failed (rerun the same command to retry them)")


if __name__ == "__main__":
    main()
