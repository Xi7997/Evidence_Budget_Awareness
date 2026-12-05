"""Run the search on one problem and save its tree."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path

from .policy import StepPolicy, partial_solution
from .prm import PRMClient
from .search import EvidenceSearch, SearchConfig
from .tasks import Problem, check_answer, task_prompt


def solve(problem: Problem, cfg: SearchConfig, policy: StepPolicy, prm: PRMClient) -> dict:
    prompt = task_prompt(problem.problem)

    def generate(parent, rollout, max_tokens):
        return policy.generate(prompt, partial_solution(parent.path()), rollout, max_tokens)

    def score(parent, text):
        return prm.score_node(problem.problem, [n.text for n in parent.path()], text)

    def grade(text):
        return check_answer(problem, text)

    start = time.time()
    search = EvidenceSearch(cfg, generate, score, grade)
    tree = search.run()
    nodes = tree.to_records()
    return {"id": problem.id, "answer": problem.answer, "config": asdict(cfg), "budget_used": search.cost_used,
            "prm_tokens": sum(n["prm_tokens"] for n in nodes), "seconds": round(time.time() - start, 1),
            "nodes": nodes}


def solve_to_file(problem: Problem, cfg: SearchConfig, policy: StepPolicy, prm: PRMClient, out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    result = solve(problem, cfg, policy, prm)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False))
    tmp.replace(out)   # a file exists only for finished problems, so interrupted runs can be resumed
    return out
