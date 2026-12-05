"""Client for the PRM scoring server (prm_server.py).

A node is scored on its whole path: the solution text from "Step 1:" to the end of the node is split into steps,
every step is scored, and the node score is the score of its last step.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
from typing import List, Tuple

STEP_SPLIT = re.compile(r"\n\s*Step \d+:")
TRAILING_MARK = re.compile(r"\n\s*Step\s*$")


def split_steps(text: str) -> List[str]:
    """`text` starts right after the first "Step 1:"; the trailing "Step" stop marker is dropped."""
    text = TRAILING_MARK.sub("", text)
    return [s.strip() for s in STEP_SPLIT.split(text) if s.strip()]


class PRMClient:
    def __init__(self, port: int, host: str = "127.0.0.1", retries: int = 30) -> None:
        self.url = f"http://{host}:{port}/score"
        self.retries = retries

    def score_steps(self, question: str, steps: List[str]) -> Tuple[List[float], float]:
        """Returns (step scores, PRM input tokens)."""
        if not steps:
            return [], 0.0
        body = json.dumps({"question": question, "steps": steps}).encode()
        err = None
        for attempt in range(self.retries):
            try:
                req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=600) as r:
                    out = json.loads(r.read())
                if "error" not in out:
                    return out["step"], float(out["n_tok"])
                err = out["error"]
            except Exception as e:   # server busy or restarting
                err = repr(e)
            time.sleep(min(60, 2 ** attempt))
        raise RuntimeError(f"PRM request failed: {err}")

    def score_node(self, question: str, path_texts: List[str], text: str) -> Tuple[float, List[float], float]:
        """path_texts: texts of the ancestors (root's child first); text: the new node.
        Returns (node score = last step score, all step scores, PRM input tokens)."""
        steps = split_steps("".join(path_texts) + text)
        scores, n_tok = self.score_steps(question, steps)
        if not scores:
            return 0.0, [0.0], 0.0
        return float(scores[-1]), [float(s) for s in scores], n_tok
