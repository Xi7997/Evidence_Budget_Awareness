"""Search tree data structures.

A node holds one generated step (or, for a rollout, one complete continuation) together with its PRM score and its
token costs. Nodes are numbered in creation order (`idx`); the root has idx -1 and holds no text.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

PROCESS = "process"       # an unfinished step
CORRECT = "correct"       # a graded final answer
INCORRECT = "incorrect"


@dataclass
class Node:
    idx: int
    parent: Optional["Node"] = None
    children: List["Node"] = field(default_factory=list)
    text: str = ""                      # generated text of this node (continues the parent's text)
    status: str = PROCESS               # PROCESS, CORRECT or INCORRECT
    answer_key: str = ""                # extracted final answer (answer nodes only); used for answer voting
    score: float = 0.0                  # PRM score of this node's last step, in [0, 1]
    step_scores: List[float] = field(default_factory=list)   # PRM scores of every step on the path
    cost: float = 0.0                   # tokens charged to the budget when this node was created
    total_cost: float = 0.0             # cumulative budget used after this node was created
    prm_tokens: float = 0.0             # PRM input tokens spent on this node (0 when the score was inherited)
    rollout: bool = False               # True for evidence-seeking rollouts (complete solutions from a step)
    inherited_from: Optional[int] = None  # idx of the sibling whose PRM score was reused, if any

    @property
    def is_root(self) -> bool:
        return self.parent is None

    @property
    def answered(self) -> bool:
        return self.status != PROCESS

    @property
    def depth(self) -> int:
        d, cur = 0, self
        while cur.parent is not None:
            d, cur = d + 1, cur.parent
        return d

    def path(self) -> List["Node"]:
        """Nodes from the first step below the root down to this node."""
        out, cur = [], self
        while cur is not None and not cur.is_root:
            out.append(cur)
            cur = cur.parent
        return out[::-1]

    def subtree(self) -> List["Node"]:
        out, stack = [], [self]
        while stack:
            cur = stack.pop()
            out.append(cur)
            stack.extend(cur.children)
        return out


class Tree:
    def __init__(self) -> None:
        self.root = Node(idx=-1)
        self.nodes: List[Node] = []     # non-root nodes in creation order; nodes[i].idx == i

    def add(self, parent: Node, **fields) -> Node:
        node = Node(idx=len(self.nodes), parent=parent, **fields)
        parent.children.append(node)
        self.nodes.append(node)
        return node

    def get(self, idx: int) -> Node:
        return self.root if idx < 0 else self.nodes[idx]

    def to_records(self) -> List[dict]:
        """JSON-serialisable records of all non-root nodes (parent -1 = root)."""
        return [{"idx": n.idx, "parent": n.parent.idx, "depth": n.depth, "text": n.text, "status": n.status,
                 "answer_key": n.answer_key, "score": n.score, "step_scores": n.step_scores, "cost": n.cost,
                 "total_cost": n.total_cost, "prm_tokens": n.prm_tokens, "rollout": n.rollout,
                 "inherited_from": n.inherited_from}
                for n in self.nodes]
