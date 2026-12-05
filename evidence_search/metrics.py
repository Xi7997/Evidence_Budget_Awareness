"""Final-answer metrics of a saved search tree.

Candidates are all answered nodes (steps and rollouts) created within budget B.
- weighted vote (main metric): group candidates by answer, sum their PRM scores, pick the answer with the largest sum;
- max score: the single highest-scored candidate;
- coverage: whether any candidate is correct.
"""
from __future__ import annotations

from typing import Dict, List


def candidates(nodes: List[dict], budget: float) -> List[dict]:
    return [n for n in nodes if n["status"] != "process" and n["total_cost"] <= budget]


def evaluate(nodes: List[dict], budget: float) -> Dict[str, float]:
    cands = candidates(nodes, budget)
    if not cands:
        return {"vote": 0.0, "max": 0.0, "coverage": 0.0, "answers": 0}
    votes, correct = {}, {}
    for n in cands:
        votes[n["answer_key"]] = votes.get(n["answer_key"], 0.0) + n["score"]
        correct[n["answer_key"]] = n["status"] == "correct"
    best = max(cands, key=lambda n: n["score"])
    return {"vote": float(correct[max(votes, key=votes.get)]),
            "max": float(best["status"] == "correct"),
            "coverage": float(any(n["status"] == "correct" for n in cands)),
            "answers": len(votes)}
