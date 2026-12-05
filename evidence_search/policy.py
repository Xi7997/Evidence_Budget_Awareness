"""Step-wise generation with a policy model served by vLLM (OpenAI-compatible API).

The conversation is [user: task prompt, assistant: "Step 1:" + the steps written so far]. The server and the local
tokenizer use a chat template from templates/ that leaves the final assistant turn open, so the model continues the
partial solution. A step ends at the next "Step" marker; a rollout runs to the end of the solution.
"""
from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import List, Tuple

from openai import OpenAI
from transformers import AutoTokenizer

ANSWERED = re.compile(r"answer is(.*)\\boxed\{.*?\}")
STEP_STOP = ["\n\nStep", "\nStep"]
CONTINUE_PROMPT = "But wait, Let me think about the problem again.\n\nStep 1: "
FIRST_STEP = "Step 1:"

# assistant-turn header of each template, used to find where the partial solution starts when the context is cut
ASSISTANT_HEADER = {
    "qwen2.5": "<|im_start|>assistant\n",
    "llama3.1": "<|start_header_id|>assistant<|end_header_id|>\n\n",
    "granite3.3": "<|start_of_role|>assistant<|end_of_role|>",
}


def partial_solution(path) -> str:
    """Assistant text for continuing below the last node of `path` (nodes from the root's child downwards). After an
    answered node the model is asked to re-think the problem."""
    text = FIRST_STEP
    for n in path:
        text += n.text + (CONTINUE_PROMPT if n.answered else "")
    return text


class StepPolicy:
    def __init__(self, model: str, port: int, template: str, max_model_len: int = 16384,
                 temperature: float = 0.6, top_p: float = 1.0, where_cut: str = "middle") -> None:
        """template: one of ASSISTANT_HEADER's keys (file templates/<template>.jinja)."""
        self.model = model
        self.client = OpenAI(api_key="EMPTY", base_url=f"http://127.0.0.1:{port}/v1", timeout=3600)
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        path = Path(__file__).resolve().parents[1] / "templates" / f"{template}.jinja"
        self.tokenizer.chat_template = path.read_text(encoding="utf-8")
        self.header = ASSISTANT_HEADER[template]
        self.max_model_len, self.temperature, self.top_p, self.where_cut = max_model_len, temperature, top_p, where_cut

    def _fit(self, messages: List[dict], max_tokens: int) -> List[dict]:
        """If prompt + max_tokens exceeds the context, drop tokens from the partial solution (middle or front)."""
        ids = self.tokenizer.apply_chat_template(messages, tokenize=True)
        if len(ids) + max_tokens <= self.max_model_len:
            return messages
        pattern = self.tokenizer.encode(self.header, add_special_tokens=False)
        start = next((i + len(pattern) for i in range(len(ids)) if ids[i:i + len(pattern)] == pattern), 0)
        cut = len(ids) + max_tokens - self.max_model_len + 150
        dots = self.tokenizer.encode("...", add_special_tokens=False)[-1:]
        if self.where_cut == "middle":
            mid = start + 2 * (len(ids) - start) // 5
            new_ids = ids[:mid - (cut + 1) // 2] + dots + ids[mid + (cut + 1) // 2:]
        else:
            new_ids = ids[:start] + dots + ids[start + cut:]
        out = copy.deepcopy(messages)
        out[-1]["content"] = self.tokenizer.decode(new_ids[start:])
        return out

    def generate(self, prompt: str, partial: str, rollout: bool, max_tokens: int) -> Tuple[str, bool, float]:
        """Returns (text, answered, output_tokens). rollout=False generates one step, True a complete solution."""
        messages = self._fit([{"role": "user", "content": prompt}, {"role": "assistant", "content": partial}],
                             max_tokens)
        r = self.client.chat.completions.create(
            model=self.model, messages=messages, max_tokens=max_tokens, temperature=self.temperature,
            top_p=self.top_p, **({} if rollout else {"stop": STEP_STOP}),
            extra_body={"repetition_penalty": 1.0, "include_stop_str_in_output": True,
                        "add_generation_prompt": False})
        choice = r.choices[0]
        text = choice.message.content or ""
        has_answer = bool(ANSWERED.search(text))
        if rollout:
            answered = choice.finish_reason == "stop" or has_answer
        elif choice.finish_reason == "length":   # cut inside a step: always continue with a new step
            text += "\n\nStep"
            answered = False
        else:   # stopped at the next step marker, or the model ended its turn
            answered = has_answer or not (text.endswith("\n\nStep") or text.endswith("\nStep"))
        return text, answered, float(r.usage.completion_tokens)
