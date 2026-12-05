"""Download the benchmarks and write data/<name>.jsonl ({"id", "problem", "answer", ...}).

  MATH500 Level 5:         HuggingFaceH4/MATH-500 (134 problems listed in data/splits/math500_level5.txt)
  OlympiadBench (math):    Hothan/OlympiadBench, subset OE_TO_maths_en_COMP (text-only, open-ended, English
                           competition math; 200 single-answer problems listed in data/splits/olympiadbench_math200.txt)

  python scripts/prepare_data.py
"""
import json
from pathlib import Path

from datasets import load_dataset

DATA = Path(__file__).resolve().parents[1] / "data"


def write(name, rows):
    DATA.mkdir(exist_ok=True)
    with open(DATA / f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)} problems -> {DATA / f'{name}.jsonl'}")


def math500():
    rows = []
    for r in load_dataset("HuggingFaceH4/MATH-500", split="test"):
        pid = r["unique_id"].removesuffix(".json").replace("/", "_")   # test/algebra/1031.json -> test_algebra_1031
        rows.append({"id": pid, "problem": r["problem"], "answer": r["answer"], "subject": r["subject"],
                     "level": r["level"]})
    write("math500", rows)


def olympiadbench():
    rows = []
    for r in load_dataset("Hothan/OlympiadBench", "OE_TO_maths_en_COMP", split="train"):
        if r.get("is_multiple_answer"):
            continue
        problem = r["question"] if not r.get("context") else f"{r['context']}\n\n{r['question']}"
        rows.append({"id": f"olympiad_{int(r['id'])}", "problem": problem,
                     "answer": str(r["final_answer"][0]).strip().strip("$").strip(),
                     "answer_type": r["answer_type"], "unit": r.get("unit"), "subfield": r.get("subfield")})
    write("olympiadbench", rows)


if __name__ == "__main__":
    math500()
    olympiadbench()
