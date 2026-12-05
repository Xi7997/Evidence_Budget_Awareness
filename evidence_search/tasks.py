"""Benchmarks, task prompt and answer checking.

Problems are read from JSONL files written by scripts/prepare_data.py ({"id", "problem", "answer", ...}).
Answers are checked with math_verify against the reference; for OlympiadBench two corrections are applied: a
numerical answer followed by a unit counts if its leading number equals the reference, and references containing a
factorial are re-checked against the raw text (the generic check removes "!" from the prediction).
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import sympy
from latex2sympy2_extended import NormalizationConfig
from math_verify import LatexExtractionConfig, parse, verify

# equations=True keeps the checker's behaviour identical across math_verify versions; silence its per-call notice
logging.getLogger("latex2sympy2_extended.math_normalization").setLevel(logging.ERROR)

EXTRACT = [LatexExtractionConfig(
    try_extract_without_anchor=True, boxed_match_priority=55,
    normalization_config=NormalizationConfig(basic_latex=True, units=True, malformed_operators=True, nits=True,
                                             boxed="all", equations=True))]


def task_prompt(problem: str) -> str:
    return f"""
Solve the following math problem efficiently and clearly.  The last line of your response should be of the following format: 'Therefore, the final answer is: $\\boxed{{ANSWER}}$. I hope it is correct' (without quotes) where ANSWER is the final number or expression in LaTeX format. Think step by step before answering.
Example:
Example Problem:
Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?
Example Solution:
Step 1: Natalia sold 48 clips in April.

Step 2: In May, she sold half as many clips as in April. Half of 48 is 48 / 2 = 24 clips.

Step 3: To find the total number of clips sold in April and May, add the number of clips sold in each month: 48 + 24 = 72.

Step 4: Therefore the final answer is: $\\boxed{{72}}$. I hope it is correct.

Now, solve the following question: {problem}
"""


@dataclass
class Problem:
    id: str
    problem: str
    answer: str
    answer_type: Optional[str] = None   # OlympiadBench only ("Numerical", "Expression", ...)


def load_problems(jsonl: str | Path, split: str | Path | None = None) -> List[Problem]:
    rows = {r["id"]: r for r in map(json.loads, Path(jsonl).read_text().splitlines()) if r}
    ids = [l.strip() for l in Path(split).read_text().splitlines() if l.strip()] if split else list(rows)
    return [Problem(id=i, problem=rows[i]["problem"], answer=rows[i]["answer"], answer_type=rows[i].get("answer_type"))
            for i in ids]


# ---------------------------------------------------------------- OlympiadBench helpers
LEADING = re.compile(r"^\s*([-+]?(?:\d+\.?\d*|\.\d+))\s*(?:(?:\\times|\\cdot|\\,|\*|x)\s*10\s*\^\s*\{?\s*([-+−]?\s*\d+)\s*\}?"
                     r"|[eE]([-+]?\d+))?")
MATH_AFTER = re.compile(r"(?:/|\^|_|[-+*()\[\]0-9.=<>!]|\\(?:frac|dfrac|tfrac|sqrt|pi|cdot|times|left|right|ln|log|exp|sin|cos|tan))")
LATEX_NUMBER_WORDS = re.compile(r"\\(?:times|cdot|frac|dfrac|tfrac|sqrt|left|right|pi|,|;|!| )|\\mathrm\{e\}|[eE](?=[-+]?\d)")
DEGREE = re.compile(r"\^\s*\{?\s*\\circ\s*\}?|°|\\degree")


def as_number(parsed) -> Optional[float]:
    for x in parsed:
        if isinstance(x, sympy.Basic):
            try:
                v = complex(sympy.N(x))
            except (TypeError, ValueError, AttributeError):
                continue
            if abs(v.imag) < 1e-12:
                return v.real
    return None


def leading_number(text) -> Optional[float]:
    """Number at the start of an answer that may be followed by a unit ('774 \\, N'); None for '1/2', '2\\sqrt{3}'."""
    if not isinstance(text, str):
        return None
    m = LEADING.match(text.replace("{,}", "").replace("−", "-"))
    if not m:
        return None
    rest = re.sub(r"^(?:\s|\\[,;!:]|~)+", "", text[m.end():])
    if MATH_AFTER.match(rest):
        return None
    exp = m.group(2) or m.group(3)
    return float(m.group(1)) * (10 ** int(exp.replace(" ", "").replace("−", "-")) if exp else 1)


def numeric_like(answer: str) -> bool:
    return not re.search(r"[A-Za-z]", LATEX_NUMBER_WORDS.sub("", answer))


def close(pred, gold, rel) -> bool:
    if pred is None or gold is None:
        return False
    return abs(pred - gold) <= (rel * abs(gold) if gold != 0 else 1e-9)


# ---------------------------------------------------------------- checking
def answer_key(parsed) -> str:
    """Answer used for voting: the extracted answer string (the last element math_verify returns)."""
    return str(parsed[-1]) if parsed else ""


def check_answer(problem: Problem, text: str) -> Tuple[bool, str]:
    """Returns (correct, answer key) for the text of an answered node."""
    gold = parse("\\boxed{" + problem.answer + "}", extraction_config=EXTRACT)
    pred = parse(text.replace("!", ""), extraction_config=EXTRACT)
    try:
        ok = bool(verify(pred, gold))
    except Exception:   # malformed expressions
        ok = False
    if ok or problem.answer_type is None:
        return ok, answer_key(pred)
    raw = next((x for x in reversed(pred) if isinstance(x, str)), None)
    if problem.answer_type == "Numerical":
        ref = DEGREE.sub("", problem.answer).strip()
        if numeric_like(ref):
            gold_number = as_number(parse("\\boxed{" + ref + "}", extraction_config=EXTRACT))
            if close(leading_number(raw), gold_number, rel=1e-9):
                return True, answer_key(pred)
    if "!" in problem.answer:
        try:
            if verify(gold, parse(text, extraction_config=EXTRACT)):
                return True, answer_key(pred)
        except Exception:
            pass
    return False, answer_key(pred)
