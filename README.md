# When the Verifier Cannot Pick a Winner: Evidence-Seeking Tree Search for Budgeted LLM Reasoning

This repository implements a budget-aware, PRM-guided tree search for mathematical reasoning. The search spends a
fixed budget of generated tokens. Its central idea: when the process reward model (PRM) **cannot pick a winner**
among sibling steps, the search does not follow the PRM's noisy ranking. It spends a little budget on
**rollouts**, which complete each tied step into a full solution, and decides with that evidence.

![Overview of the framework](figures/overview.png)

**(a)** Budget-aware tree search. The remaining budget share ρ = 1 − C/B steers the search from exploring (wide
trees while ρ ≈ 1) to finishing (completing promising paths as ρ → 0).
**(b)** At a node *p*, the search checks whether the PRM can separate *p*'s children.
- If one child clearly wins, the search follows the PRM.
- If the children are tied, every tied child gets one rollout, and its value becomes the PRM score of the completed
  solution. Selection then uses these values, and the rollout solutions also enter the final vote.

**(c)** The final answer is chosen by PRM-weighted voting over all candidate solutions: scores are summed per answer
and the answer with the highest total wins.

## Method

The search runs on one problem at a time. Every node holds one reasoning step (`Step k: ...`). The PRM scores the
whole path, and the node score *s* is the score of the node's last step.

### Budget-aware tree search

Selection descends from the root. At node *p* it compares two quantities:
- The best child under a budget-dependent PUCT score:

  S(p, c) = Q̃(c) + c · ρ · P(c | p) · √(ln N(p) / N(c))

- The value of generating a new child of *p* (widening):

  E_gen(p) = mean_c v(c) + λ · ρ · var_c v(c)

A new step is generated below *p* as soon as E_gen(p) ≥ max_c S(p, c). Otherwise the search moves to the best child.

- Q̃(c) averages a depth-aware node value over c's subtree.
- P(c | p) is a softmax prior over the children's values.
- Both the exploration bonus and the variance bonus shrink as the budget is spent.

The budget control follows BG-MCTS. The choice between widening and descending at every node follows the adaptive
branching idea of AB-MCTS.

### Evidence-seeking rollouts where the PRM cannot pick a winner (main component)

Let ℓ(c) be the PRM logit of child *c*. With a margin *m* (default 4), the PRM cannot pick a winner at *p* when at
least max(2, ⌈q·k⌉) of the *k* distinct children lie within *m* logits of the best one:

  A(p) = { c : ℓ(c) ≥ max_c' ℓ(c') − m },  tie(p) ⇔ |A(p)| ≥ max(2, ⌈q·k⌉).

On a tie, every unanswered child in A(p) receives K rollouts (default 1). A rollout is a complete solution sampled
from that child, scored by the PRM, and attached to the child as a marked leaf. The child's value v(c) becomes the
mean rollout score, replacing the single-step score in the prior and in E_gen. Once every tied child has its
evidence, selection resumes and is now driven by the rollout values. Rollout solutions are ordinary candidates for
the final vote.

### Bounded completion bias

With β > 0 (default 0.5), Q̃ uses the node value

  (1 − β) · s(x) + β · [ρ (1 − u) + (1 − ρ) u],  u = min(1, d(x) / d_ans),

where d(x) is the node's step depth and d_ans the running mean answer depth. Shallow nodes are preferred while the
budget is ample, and deep, nearly finished nodes once it runs low. All scores stay in [0, 1].

### Sibling deduplication (add-on)

A step that near-duplicates an earlier sibling joins that sibling's equivalence class. Two steps are near-duplicates
when their normalised texts have character similarity ≥ τ = 0.9 and contain the same numbers. Duplicates are
handled in three ways:
- They are down-weighted (ζ = 0.05) in selection, so they are practically never expanded.
- Their PRM score is copied from the sibling, without a PRM call.
- Widening at a parent that keeps producing duplicates is damped: h(d) = 1 / (1 + (d/5)⁴), applied at non-root
  nodes.

This removes the redundant subtrees that remain under repeated steps.

## Repository layout

```
evidence_search/
  search.py       the search: budget-aware selection and widening, tie detection and rollouts,
                  bounded completion bias, deduplication (SearchConfig, PRESETS, EvidenceSearch)
  tree.py         tree and node data structures
  dedup.py        near-duplicate test for sibling steps
  policy.py       step-wise generation and rollouts with a vLLM-served policy model
  prm.py          PRM client (path splitting, node score = last step score)
  prm_server.py   HTTP server for Qwen2.5-Math-PRM-style PRMs with dynamic batching
  tasks.py        task prompt, benchmark loading, answer checking (math_verify)
  runner.py       runs the search on one problem and stores the tree
  metrics.py      weighted vote, max score and coverage of a stored tree
templates/        chat templates that keep the last assistant turn open (Qwen2.5, Llama 3.1, Granite 3.3)
scripts/
  prepare_data.py     downloads MATH500 and OlympiadBench into data/*.jsonl
  start_servers.sh    starts the policy model (vLLM) and the PRM on one GPU
  run_experiment.py   runs a benchmark split at one budget (parallel over problems, resumable)
  aggregate.py        accuracy, coverage, PRM cost and paired bootstrap differences across runs
data/splits/      problem ids: MATH500 Level 5 (134) and OlympiadBench math (200)
figures/          overview figure
```

## Installation

```bash
pip install -r requirements.txt
```

The servers need a GPU. On one 96 GB GPU the PRM (Qwen2.5-Math-PRM-7B in float16) and a 7–8B policy model run side
by side, with vLLM at `--gpu-memory-utilization 0.50`. The servers may live in a separate environment from the search
client; the client only needs the packages in the first block of `requirements.txt`.

## Usage

**1. Data.** Download the benchmarks into `data/math500.jsonl` and `data/olympiadbench.jsonl`:

```bash
python scripts/prepare_data.py
```

**2. Servers.** Start the policy model and the PRM on one GPU, with the matching chat template:

```bash
bash scripts/start_servers.sh 0 Qwen/Qwen2.5-7B-Instruct qwen2.5 10030 10040
# meta-llama/Llama-3.1-8B-Instruct -> llama3.1,  ibm-granite/granite-3.3-8b-instruct -> granite3.3
```

**3. Search.** Each budget and each repetition is a separate run. One tree per problem is written to
`outputs/<run-name>/<id>.json`. Finished problems are skipped, so rerunning the same command resumes a run.

```bash
for r in r1 r2 r3; do
  for b in 5000 10000 20000 30000; do
    python scripts/run_experiment.py --data data/math500.jsonl --split data/splits/math500_level5.txt \
        --model Qwen/Qwen2.5-7B-Instruct --template qwen2.5 --gen-port 10030 --prm-port 10040 \
        --preset full --budget $b --run-name qwen25_full_${r}_b$((b / 1000))k --n-jobs 24
  done
done
```

For OlympiadBench, use `--data data/olympiadbench.jsonl --split data/splits/olympiadbench_math200.txt`.

**4. Results.** Weighted-vote accuracy (main metric), max-score accuracy, coverage and PRM input tokens, with paired
bootstrap differences between methods:

```bash
python scripts/aggregate.py --budget 30000 \
    --runs full=outputs/qwen25_full_r1_b30k,outputs/qwen25_full_r2_b30k,outputs/qwen25_full_r3_b30k \
           base=outputs/qwen25_base_r1_b30k,outputs/qwen25_base_r2_b30k,outputs/qwen25_base_r3_b30k \
    --compare full base
```

### Presets (ablation)

| `--preset` | tie rollouts | completion bias | deduplication |
|---|:---:|---|:---:|
| `full` (the method) | ✓ | bounded, β = 0.5 | ✓ |
| `rollout_only` | ✓ | additive, κ_d = κ_w = 1 | – |
| `dedup_only` | – | additive, κ_d = 1 | ✓ |
| `base` (budget-aware MCTS) | – | additive, κ_d = 1 | – |

The two forms of the completion bias make the same decisions (β = 0.5 corresponds to κ_d = κ_w = 1), except that the
bounded form clips depths beyond d_ans.

### Main hyperparameters (`SearchConfig`)

| field | default | meaning |
|---|---|---|
| `budget` | 30000 | budget B in generated tokens (the paper uses 5K / 10K / 20K / 30K) |
| `samples_per_action` | 2 | samples when a leaf is expanded for the first time |
| `exploration_weight` | 2 | c = √2 in the PUCT score |
| `variance_weight` | 1 | λ in E_gen |
| `gate_m` | 4 | logit margin m of the tie test |
| `gate_q` | 1 | tie if \|A(p)\| ≥ max(2, ⌈q·k⌉) |
| `rollouts_per_child` | 1 | K rollouts per tied child |
| `beta` | 0.5 | bounded completion bias; 0 selects the additive form (`depth_weight`, `width_weight`) |
| `dedup`, `tau`, `zeta`, `gamma`, `widen_d0`, `widen_k`, `inherit_prm` | on, 0.9, 0.05, 0.1, 5, 4, on | deduplication |

Any field can be overridden from the command line, e.g. `--set gate_m=3 rollouts_per_child=2`.

### Budget accounting

Only generated tokens are charged to the budget: steps, rollouts, and the short prompt prefixes added when a new
solution is started from the root or after an answer (4 and 15 tokens). PRM input tokens are reported separately
(`prm_tokens` in every tree file and in `aggregate.py`). A run with budget B is an independent search; candidates are
read from the nodes created within B.

## Setting used in the paper

- Policy models: Qwen2.5-7B-Instruct, Llama-3.1-8B-Instruct, Granite-3.3-8B-Instruct. Sampling temperature 0.6,
  context length 16,384.
- PRM: Qwen2.5-Math-PRM-7B. The same model guides the search and selects the final answer.
- Benchmarks: MATH500 Level 5 (134 problems) and the OlympiadBench open-ended competition-math subset (200 problems).
- Budgets of 5K / 10K / 20K / 30K generated tokens, three repetitions each. Weighted-vote accuracy, with paired
  bootstrap over problems.

## Citation

The paper is under review; the citation will be added here.
