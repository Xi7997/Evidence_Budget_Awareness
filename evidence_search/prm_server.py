"""HTTP scoring server for a discriminative step-level PRM (Qwen2.5-Math-PRM style), with dynamic batching.

POST /score  {"question": str, "steps": [str, ...]}  ->  {"step": [p_1, ..., p_k], "n_tok": int}
GET  /       ->  {"ok": true, ...}

The steps are joined with the <extra_0> separator in the assistant turn; p_i is the probability of the positive class
at the i-th separator. Requests that arrive within --wait-ms are batched under a token budget.

  CUDA_VISIBLE_DEVICES=0 python -m evidence_search.prm_server --model Qwen/Qwen2.5-Math-PRM-7B --port 10040
"""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
SEP = "<extra_0>"


def encode(tok, question, steps):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question},
            {"role": "assistant", "content": SEP.join(steps) + SEP}]
    return tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))


@torch.inference_mode()
def step_probs(model, ids, att, sep_id):
    logits = model(input_ids=ids, attention_mask=att, use_cache=False)[0].float()
    pos = F.softmax(logits, dim=-1)[..., 1].to(ids.device)
    mask = (ids == sep_id) & (att == 1)
    return [pos[k][mask[k]].tolist() for k in range(ids.size(0))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Math-PRM-7B")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=10040)
    ap.add_argument("--tokens-per-batch", type=int, default=32768)
    ap.add_argument("--wait-ms", type=float, default=5)
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(a.model, torch_dtype=getattr(torch, a.dtype), trust_remote_code=True,
                                      attn_implementation="sdpa").cuda().eval()
    sep_id = tok.encode(SEP)[0]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    jobs: "queue.Queue[dict]" = queue.Queue()
    stats = {"requests": 0, "batches": 0, "tokens": 0, "start": time.time()}

    def worker():
        while True:
            batch = [jobs.get()]
            deadline = time.time() + a.wait_ms / 1000
            while True:
                try:
                    batch.append(jobs.get(timeout=max(0.0, deadline - time.time())))
                except queue.Empty:
                    break
                if max(len(j["ids"]) for j in batch) * len(batch) >= a.tokens_per_batch:
                    break
            batch.sort(key=lambda j: len(j["ids"]))
            subs, cur = [], []   # sub-batches whose padded size respects the token budget
            for j in batch:
                if cur and len(j["ids"]) * (len(cur) + 1) > a.tokens_per_batch:
                    subs.append(cur)
                    cur = []
                cur.append(j)
            subs.append(cur)
            for sub in subs:
                try:
                    L = max(len(j["ids"]) for j in sub)
                    ids = torch.full((len(sub), L), pad_id, dtype=torch.long)
                    att = torch.zeros((len(sub), L), dtype=torch.long)
                    for k, j in enumerate(sub):
                        ids[k, :len(j["ids"])] = torch.tensor(j["ids"])
                        att[k, :len(j["ids"])] = 1
                    for j, probs in zip(sub, step_probs(model, ids.cuda(), att.cuda(), sep_id)):
                        j["out"] = {"step": probs, "n_tok": len(j["ids"])}
                except Exception as e:   # report the failure to every waiting request instead of hanging
                    for j in sub:
                        j["out"] = {"error": repr(e)}
                stats["batches"] += 1
                for j in sub:
                    stats["requests"] += 1
                    stats["tokens"] += len(j["ids"])
                    j["done"].set()

    threading.Thread(target=worker, daemon=True).start()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, {"ok": True, "model": a.model, **stats})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not req["steps"]:
                return self._send(200, {"step": [], "n_tok": 0})
            job = {"ids": encode(tok, req["question"], req["steps"]), "done": threading.Event()}
            jobs.put(job)
            job["done"].wait()
            self._send(500 if "error" in job["out"] else 200, job["out"])

    ThreadingHTTPServer.request_queue_size = 1024   # many concurrent search workers
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.daemon_threads = True
    print(f"serving {a.model} ({a.dtype}) on {a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
