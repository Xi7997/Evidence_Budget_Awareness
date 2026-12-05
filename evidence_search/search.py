"""Evidence-seeking, budget-aware tree search.

The search grows a tree of reasoning steps under a token budget B. Every node is scored by a process reward model
(PRM); rho = 1 - C / B is the share of the budget still unused (C = tokens charged so far).

Base search (budget-aware MCTS).
  Selection walks down from the root. At node p it compares the best child under a budget-dependent PUCT score
      S(p, c) = Q~(c) + c_w * rho * P(c | p) * sqrt(ln N(p) / N(c))
  with the "widening" value of generating a new child at p,
      E_gen(p) = mean_c v(c) + lambda * rho * var_c v(c),
  and stops at p (a new child of p is generated) when E_gen(p) >= max_c S(p, c). Q~(c) is the mean over c's subtree
  of a depth-aware node value, P(c | p) is a softmax prior over the children's values, and N counts visits. A new
  leaf is expanded with `samples_per_action` samples, a node that already has children with one. This budget control
  follows BG-MCTS (budget-scaled exploration, variance-driven widening, a completion bias that grows as the budget
  is used up).

Main component: evidence-seeking rollouts where the PRM cannot pick a winner.
  At node p, let l_c = logit(s_c) be the PRM logits of p's distinct step children. The PRM cannot pick a winner at
  p when at least max(2, ceil(q k)) of the k children lie within m logits of the best one:
      A(p) = {c : l_c >= max_c' l_c' - m},   tie(p)  <=>  |A(p)| >= max(2, ceil(q k)).
  Instead of committing to the noisy best child, every unanswered child in A(p) that has fewer than K rollouts
  receives one: a complete solution sampled from that child and scored by the PRM. The rollout is attached to the
  child as a marked leaf, and the child's value v(c) becomes the mean rollout score (the step score otherwise).
  v(c) replaces the step score in the prior and in E_gen. When every child in A(p) has its rollouts, selection
  continues with the rule above, now driven by the rollout evidence.

Bounded completion bias (beta > 0).
  Q~ uses the node value  (1 - beta) s(x) + beta * [rho (1 - u) + (1 - rho) u],  u = min(1, d(x) / d_ans),
  with d(x) the node's step depth and d_ans the running mean answer depth: while the budget is ample shallow nodes
  are preferred (more breadth), and the preference turns to depth (completion) as the budget runs out. The
  exploration term is scaled by (1 - beta) and E_gen becomes (1 - beta)[mean + lambda rho var] + beta rho, so all
  scores stay in [0, 1]. With beta = 0 the additive bias s(x) + [kappa_d (1 - rho) - kappa_w rho] d(x) / d_ans is
  used (kappa_w = 0 gives the plain completion bias of BG-MCTS).

Add-on: deduplication of sibling steps.
  A step child that near-duplicates an earlier sibling (dedup.is_duplicate) joins that sibling's equivalence class.
  The gate always compares class representatives. With `dedup=True` additionally:
  - duplicates get weight w = zeta in selection (score and prior), so they are practically never expanded;
  - E_gen uses w-weighted statistics, times exp(-gamma rho (1 - mean w)) and, at non-root parents, a widening
    penalty h(d_p) = 1 / (1 + (d_p / d0)^k) where d_p counts duplicates created by widening;
  - a duplicate inherits its sibling's PRM score without a PRM call.

Presets (see PRESETS): "full" (rollouts + bounded bias + dedup), "rollout_only", "dedup_only", "base".
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Tuple

from .dedup import is_duplicate, normalize_step
from .tree import CORRECT, INCORRECT, PROCESS, Node, Tree

STEP_MARK = re.compile(r"\n\s*Step \d+:")
EPS = 1e-6


def logit(p: float) -> float:
    p = min(max(p, EPS), 1 - EPS)
    return math.log(p / (1 - p))


def softmax(xs: List[float]) -> List[float]:
    top = max(xs)
    e = [math.exp(x - top) for x in xs]
    s = sum(e)
    return [x / s for x in e]


@dataclass
class SearchConfig:
    budget: float = 30000                # generated-token budget B
    samples_per_action: int = 2          # samples when a leaf is expanded for the first time
    exploration_weight: float = 2.0      # c_w = sqrt(exploration_weight)
    depth_weight: float = 1.0            # kappa_d of the additive completion bias (beta = 0)
    width_weight: float = 0.0            # kappa_w of the additive bias (beta = 0); 0 = plain completion bias
    variance_weight: float = 1.0         # lambda in E_gen
    # main component: evidence-seeking rollouts at ties
    tie_rollouts: bool = True
    gate_m: float = 4.0                  # logit margin m
    gate_q: float = 1.0                  # tie if |A(p)| >= max(2, ceil(q k))
    rollouts_per_child: int = 1          # K
    beta: float = 0.5                    # bounded completion bias; 0 = additive bias
    # add-on: deduplication
    dedup: bool = True
    tau: float = 0.9                     # near-duplicate similarity threshold
    zeta: float = 0.05                   # selection weight of a duplicate
    gamma: float = 0.1                   # E_gen weight on the duplicate share
    widen_d0: float = 5.0                # non-root widening penalty h(d_p) = 1 / (1 + (d_p / d0)^k); 0 = off
    widen_k: float = 4.0
    inherit_prm: bool = True             # duplicates reuse the sibling's PRM score
    # prompt overhead charged to the budget (tokens of the prefilled "Step 1:" / of the re-thinking prompt)
    root_overhead: float = 4.0
    continue_overhead: float = 15.0
    max_tokens: int = 8192               # cap on one generation call


PRESETS: Dict[str, dict] = {
    "full": {},                                                       # the proposed method
    "rollout_only": {"dedup": False, "beta": 0.0, "width_weight": 1.0},
    "dedup_only": {"tie_rollouts": False, "beta": 0.0},
    "base": {"tie_rollouts": False, "beta": 0.0, "dedup": False},     # budget-aware MCTS without either component
}


def make_config(preset: str = "full", **overrides) -> SearchConfig:
    return replace(SearchConfig(), **{**PRESETS[preset], **overrides})


# Callbacks supplied by the caller (see runner.py):
#   generate(parent, rollout, max_tokens) -> (text, answered, output_tokens)
#   score(parent, text) -> (score, step_scores, prm_tokens)
#   grade(text) -> (correct, answer_key)
GenerateFn = Callable[[Node, bool, int], Tuple[str, bool, float]]
ScoreFn = Callable[[Node, str], Tuple[float, List[float], float]]
GradeFn = Callable[[str], Tuple[bool, str]]


class EvidenceSearch:
    def __init__(self, cfg: SearchConfig, generate: GenerateFn, score: ScoreFn, grade: GradeFn) -> None:
        self.cfg = cfg
        self.generate, self.score_fn, self.grade = generate, score, grade
        self.tree = Tree()
        self.cost_used = 0.0
        self.visits: Dict[int, int] = {}          # root visits are not counted, so ln N(root) = 0
        self.subtree: Dict[int, List[int]] = {}   # idx -> idx of every node in its subtree (itself included)
        self.depth: Dict[int, int] = {-1: 0}      # step depth used by the completion bias
        self.priors: Dict[int, float] = {}
        self.ans_depths: List[int] = []
        self.ans_depth = 0.0
        self.queue: List[Tuple[Node, bool]] = []
        self._rep: Dict[int, int] = {}            # idx -> idx of its class representative
        self.c_w = math.sqrt(cfg.exploration_weight)

    # ------------------------------------------------------------------ driver
    def run(self) -> Tree:
        while self.cost_used < self.cfg.budget:
            self.step()
        return self.tree

    def step(self) -> Node:
        if not self.queue:
            node, roll = self._select()
            n = 1 if roll or self._step_children(node) else self.cfg.samples_per_action
            self.queue.extend([(node, roll)] * n)
        parent, roll = self.queue.pop(0)
        new = self._expand(parent, roll)
        self._record(new)
        if roll:
            if new.answered:   # a rollout's answer depth counts its steps, not one node
                steps = 1 + len(STEP_MARK.findall(new.text))
                self.ans_depths[-1] = self.depth[parent.idx] + steps
                self.ans_depth = sum(self.ans_depths) / len(self.ans_depths)
            if parent.parent is not None:
                self._update_priors(parent.parent)
        return new

    # ------------------------------------------------------------------ expansion
    def _expand(self, parent: Node, roll: bool) -> Node:
        cfg = self.cfg
        overhead = cfg.root_overhead if parent.is_root else cfg.continue_overhead if parent.answered else 0.0
        if self.cost_used + overhead >= cfg.budget:   # budget exhausted by the prompt overhead: empty node
            cost = cfg.budget - self.cost_used
            self.cost_used = cfg.budget
            return self.tree.add(parent, cost=cost, total_cost=self.cost_used, rollout=roll)
        left = cfg.budget - self.cost_used - overhead
        text, answered, out_tokens = self.generate(parent, roll, int(min(cfg.max_tokens, left)))
        donor = self._duplicate_donor(parent, text) if cfg.dedup and cfg.inherit_prm else None
        if donor is not None:
            score, step_scores, prm_tokens = donor.score, list(donor.step_scores), 0.0
        else:
            score, step_scores, prm_tokens = self.score_fn(parent, text)
        status, key = PROCESS, ""
        if answered:
            correct, key = self.grade(text)
            status = CORRECT if correct else INCORRECT
        cost = overhead + max(1.0, out_tokens)
        self.cost_used += cost
        return self.tree.add(parent, text=text, status=status, answer_key=key, score=score, step_scores=step_scores,
                             cost=cost, total_cost=self.cost_used, prm_tokens=prm_tokens, rollout=roll,
                             inherited_from=donor.idx if donor is not None else None)

    def _duplicate_donor(self, parent: Node, text: str) -> Optional[Node]:
        t = normalize_step(text)
        for s in sorted(parent.children, key=lambda c: c.idx):
            if is_duplicate(t, normalize_step(s.text), self.cfg.tau):
                return s
        return None

    def _record(self, new: Node) -> None:
        i = new.idx
        self.visits[i] = 1
        self.subtree[i] = [i]
        self.depth[i] = self._step_depth(new)
        if new.answered:
            self.ans_depths.append(self.depth[new.parent.idx] + 1)
            self.ans_depth = sum(self.ans_depths) / len(self.ans_depths)
        elif not self.ans_depths and new.depth > self.ans_depth:
            self.ans_depth = new.depth
        cur = new.parent
        while not cur.is_root:   # backpropagation
            self.visits[cur.idx] = self.visits.get(cur.idx, 0) + 1
            self.subtree[cur.idx].append(i)
            cur = cur.parent
        if len(new.parent.children) > 1:
            self._update_priors(new.parent)

    @staticmethod
    def _step_depth(node: Node) -> int:
        """0 for an answer; otherwise the number of consecutive unanswered nodes from `node` up to the root or to the
        last answer on the path (steps written after a re-thinking prompt count from that answer)."""
        if node.answered:
            return 0
        d, cur = 0, node
        while not cur.is_root and not cur.answered:
            d += 1
            cur = cur.parent
        return d

    # ------------------------------------------------------------------ equivalence classes
    @staticmethod
    def _step_children(node: Node) -> List[Node]:
        return sorted((c for c in node.children if not c.rollout), key=lambda c: c.idx)

    @staticmethod
    def _rollouts(node: Node) -> List[Node]:
        return [c for c in node.children if c.rollout]

    def _rep_of(self, node: Node) -> int:
        if node.idx not in self._rep:
            t = normalize_step(node.text)
            rep = next((s for s in self._step_children(node.parent)
                        if s.idx < node.idx and self._rep_of(s) == s.idx
                        and is_duplicate(t, normalize_step(s.text), self.cfg.tau)), None)
            self._rep[node.idx] = rep.idx if rep is not None else node.idx
        return self._rep[node.idx]

    def _reps(self, node: Node) -> List[Node]:
        return [c for c in self._step_children(node) if self._rep_of(c) == c.idx]

    def _w(self, node: Node) -> float:
        if not self.cfg.dedup:
            return 1.0
        return 1.0 if self._rep_of(node) == node.idx else self.cfg.zeta

    # ------------------------------------------------------------------ values
    def _rho(self) -> float:
        return max(0.0, 1.0 - self.cost_used / self.cfg.budget)

    def _value(self, c: Node) -> float:
        """v(c): mean rollout score if c has rollouts, else its step score."""
        r = self._rollouts(c)
        return sum(x.score for x in r) / len(r) if r else c.score

    def _node_value(self, n: Node) -> float:
        """Depth-aware value entering Q~ (bounded or additive completion bias)."""
        cfg, rho = self.cfg, self._rho()
        rel = self.depth[n.idx] / max(self.ans_depth, 1e-9)
        if cfg.beta > 0:
            u = min(1.0, rel)
            return (1 - cfg.beta) * n.score + cfg.beta * (rho * (1 - u) + (1 - rho) * u)
        return n.score + (cfg.depth_weight * (1 - rho) - cfg.width_weight * rho) * rel

    def _update_priors(self, parent: Node) -> None:
        if self.cfg.dedup:   # the prior is computed with the selection weights in _puct
            return
        kids = self._step_children(parent)
        if len(kids) < 2:
            return
        for c, p in zip(kids, softmax([self._value(c) for c in kids])):
            self.priors[c.idx] = p

    def _puct(self, c: Node, parent: Node) -> float:
        cfg = self.cfg
        sub = self.subtree[c.idx]
        q = sum(self._node_value(self.tree.get(i)) for i in sub) / len(sub)
        if cfg.dedup:
            kids = self._step_children(parent)
            top = max(self._value(k) for k in kids)
            z = sum(self._w(k) * math.exp(self._value(k) - top) for k in kids)
            prior = self._w(c) * math.exp(self._value(c) - top) / z
        else:
            prior = self.priors.get(c.idx, 1.0)
        explore = self.c_w * self._rho() * prior * math.sqrt(
            math.log(self.visits.get(parent.idx, 1)) / self.visits.get(c.idx, 1))
        if cfg.beta > 0:
            explore *= 1 - cfg.beta
        return self._w(c) * (q + explore)

    def _widen_value(self, parent: Node) -> float:
        """E_gen(p): value of generating one more child at p."""
        cfg, rho = self.cfg, self._rho()
        kids = self._step_children(parent)
        w = [self._w(c) for c in kids]
        vals = [self._value(c) for c in kids]
        mean = sum(a * b for a, b in zip(w, vals)) / sum(w)
        var = sum(a * (b - mean) ** 2 for a, b in zip(w, vals)) / sum(w)
        h = 1.0
        if cfg.dedup:
            if not parent.is_root and cfg.widen_d0 > 0:
                d_p = sum(self._rep_of(c) != c.idx for c in kids[cfg.samples_per_action:])
                h = 1.0 / (1.0 + (d_p / cfg.widen_d0) ** cfg.widen_k)
            h *= math.exp(-cfg.gamma * rho * (1 - sum(w) / len(w)))
        if cfg.beta > 0:
            return h * ((1 - cfg.beta) * (mean + cfg.variance_weight * rho * var) + cfg.beta * rho)
        return h * (mean + cfg.variance_weight * rho * var)

    # ------------------------------------------------------------------ selection
    def _tie_set(self, node: Node) -> Optional[List[Node]]:
        """A(p) if the PRM cannot pick a winner among p's distinct step children, else None."""
        if not self.cfg.tie_rollouts or node.answered:
            return None
        kids = self._reps(node)
        if len(kids) < 2:
            return None
        ls = [logit(c.score) for c in kids]
        top = max(ls)
        a = [c for c, l in zip(kids, ls) if l >= top - self.cfg.gate_m]
        return a if len(a) >= max(2, math.ceil(self.cfg.gate_q * len(kids))) else None

    def _select(self) -> Tuple[Node, bool]:
        """Returns (node, rollout): expand `node` with a new step, or attach a rollout to it."""
        node = self.tree.root
        while True:
            kids = self._step_children(node)
            if not kids:
                return node, False
            tie = self._tie_set(node)
            if tie is not None:
                need = [c for c in tie if not c.answered and len(self._rollouts(c)) < self.cfg.rollouts_per_child]
                if need:
                    return need[0], True
            best = max(kids, key=lambda c: self._puct(c, node))
            if self._widen_value(node) >= self._puct(best, node):
                return node, False
            node = best
