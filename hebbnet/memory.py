"""Persistent local memory primitives for AI agents."""

from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Optional, Union

import torch
import torch.nn.functional as F


class AgentMemory:
    """Small local embedding memory with novelty filtering and consolidation."""

    def __init__(
        self,
        dim: int = 512,
        working_cap: int = 8,
        episodic_cap: int = 256,
        semantic_cap: int = 1024,
        novelty_threshold: float = 0.08,
        consolidation_rate: float = 0.02,
        hopfield_decay: float = 0.995,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)
        self.working_cap = int(working_cap)
        self.episodic_cap = int(episodic_cap)
        self.semantic_cap = int(semantic_cap)
        self.novelty_threshold = float(novelty_threshold)
        self.consolidation_rate = float(consolidation_rate)
        self.hopfield_decay = float(hopfield_decay)

        self._working = torch.zeros(self.working_cap, self.dim)
        self._episodic = torch.zeros(self.episodic_cap, self.dim)
        self._semantic = torch.zeros(self.semantic_cap, self.dim)
        self._hopfield_W = torch.zeros(self.dim, self.dim)

        self._w_ptr = 0
        self._e_ptr = 0
        self._s_ptr = 0
        self._episodic_meta: List[Dict] = []
        self._n_patterns = 0
        self.n_experiences = 0
        self.n_recalls = 0

    def _as_vector(self, x: Union[torch.Tensor, List[float]]) -> torch.Tensor:
        if isinstance(x, list):
            x = torch.tensor(x, dtype=torch.float32)
        if not isinstance(x, torch.Tensor):
            raise TypeError("embedding/query must be a tensor or list of floats")
        x = x.detach().float()
        if x.dim() > 1:
            x = x.reshape(-1, x.shape[-1]).mean(0)
        if x.numel() != self.dim:
            raise ValueError(f"expected embedding dim {self.dim}, got {x.numel()}")
        return F.normalize(x.reshape(self.dim), p=2, dim=0)

    def _episodic_count(self) -> int:
        return min(self._e_ptr, self.episodic_cap)

    def _semantic_count(self) -> int:
        return min(self._s_ptr, self.semantic_cap)

    def experience(
        self,
        embedding: Union[torch.Tensor, List[float]],
        metadata: Optional[Dict] = None,
    ) -> bool:
        """Store and learn from an embedding. Returns True if stored episodically."""

        e = self._as_vector(embedding)
        self._working[self._w_ptr] = e
        self._w_ptr = (self._w_ptr + 1) % self.working_cap

        self._hopfield_W.mul_(self.hopfield_decay)
        self._hopfield_W.add_(torch.outer(e, e) / self.dim)
        self._hopfield_W.fill_diagonal_(0)
        max_abs = self._hopfield_W.abs().max().clamp(min=1.0)
        self._hopfield_W.div_(max_abs)
        self._n_patterns += 1

        n_ep = self._episodic_count()
        if n_ep == 0:
            is_novel = True
        else:
            sims = F.cosine_similarity(e.unsqueeze(0), self._episodic[:n_ep], dim=1)
            is_novel = (1.0 - sims.max().item()) > self.novelty_threshold

        stored = False
        if is_novel:
            idx = self._e_ptr % self.episodic_cap
            self._episodic[idx] = e
            meta = dict(metadata or {})
            meta.setdefault("timestamp", datetime.now().isoformat())
            meta.setdefault("experience_idx", self.n_experiences)
            if len(self._episodic_meta) <= idx:
                self._episodic_meta.append(meta)
            else:
                self._episodic_meta[idx] = meta
            self._e_ptr += 1
            stored = True

        self.n_experiences += 1
        return stored

    def recall(
        self,
        query: Union[torch.Tensor, List[float]],
        top_k: int = 3,
        blend: float = 0.25,
    ) -> torch.Tensor:
        """Return a normalized context embedding relevant to ``query``."""

        q = self._as_vector(query)
        self.n_recalls += 1
        pieces = []
        weights = []

        n_ep = self._episodic_count()
        if n_ep > 0:
            sims = F.cosine_similarity(q.unsqueeze(0), self._episodic[:n_ep], dim=1)
            k = min(max(1, top_k), n_ep)
            vals, idx = sims.topk(k)
            positive = vals.clamp(min=0)
            if positive.sum() > 0:
                episodic = (self._episodic[idx] * positive.unsqueeze(1)).sum(0) / positive.sum()
            else:
                episodic = self._episodic[idx].mean(0)
            pieces.append(F.normalize(episodic, p=2, dim=0))
            weights.append(1.0 - blend)

        n_sem = self._semantic_count()
        if n_sem > 0:
            sims = F.cosine_similarity(q.unsqueeze(0), self._semantic[:n_sem], dim=1)
            semantic = self._semantic[sims.argmax()]
            pieces.append(semantic)
            weights.append(0.15)

        if self._n_patterns > 0:
            x = q.clone()
            for _ in range(8):
                x_new = torch.tanh(self._hopfield_W @ x)
                if torch.allclose(x_new, x, atol=1e-4):
                    break
                x = x_new
            pieces.append(F.normalize(x, p=2, dim=0))
            weights.append(blend)

        if not pieces:
            return q

        total = torch.zeros(self.dim)
        for weight, piece in zip(weights, pieces):
            total += weight * piece
        return F.normalize(total, p=2, dim=0)

    def recall_with_metadata(
        self,
        query: Union[torch.Tensor, List[float]],
        top_k: int = 5,
    ) -> List[Dict]:
        """Return top episodic matches with metadata and embeddings."""

        q = self._as_vector(query)
        n_ep = self._episodic_count()
        if n_ep == 0:
            return []
        sims = F.cosine_similarity(q.unsqueeze(0), self._episodic[:n_ep], dim=1)
        vals, idx = sims.topk(min(top_k, n_ep))
        results: List[Dict] = []
        for sim, item_idx in zip(vals.tolist(), idx.tolist()):
            row = {
                "embedding": self._episodic[item_idx].clone(),
                "similarity": float(sim),
            }
            if item_idx < len(self._episodic_meta):
                row.update(self._episodic_meta[item_idx])
            results.append(row)
        return results

    def sleep(self, n_cycles: int = 5) -> int:
        """Simple offline consolidation from episodic to semantic memory."""

        n_ep = self._episodic_count()
        if n_ep < 2:
            return 0
        consolidated = 0
        for _ in range(max(1, n_cycles)):
            idx = torch.randperm(n_ep)[: min(16, n_ep)]
            candidate = F.normalize(self._episodic[idx].mean(0), p=2, dim=0)
            n_sem = self._semantic_count()
            if n_sem == 0:
                novel = True
            else:
                sims = F.cosine_similarity(candidate.unsqueeze(0), self._semantic[:n_sem], dim=1)
                novel = (1.0 - sims.max().item()) > 0.12
            if novel:
                self._semantic[self._s_ptr % self.semantic_cap] = candidate
                self._s_ptr += 1
                consolidated += 1
        return consolidated

    def clear_working(self) -> None:
        self._working.zero_()
        self._w_ptr = 0

    @property
    def stats(self) -> Dict:
        return {
            "dim": self.dim,
            "n_experiences": self.n_experiences,
            "n_recalls": self.n_recalls,
            "episodic_stored": self._episodic_count(),
            "episodic_capacity": self.episodic_cap,
            "semantic_stored": self._semantic_count(),
            "semantic_capacity": self.semantic_cap,
            "hopfield_patterns": self._n_patterns,
            "hopfield_capacity_estimate": int(0.14 * self.dim),
        }

    def save(self, path: str) -> None:
        state = {
            "dim": self.dim,
            "working_cap": self.working_cap,
            "episodic_cap": self.episodic_cap,
            "semantic_cap": self.semantic_cap,
            "novelty_threshold": self.novelty_threshold,
            "consolidation_rate": self.consolidation_rate,
            "hopfield_decay": self.hopfield_decay,
            "working": self._working,
            "episodic": self._episodic,
            "semantic": self._semantic,
            "hopfield_W": self._hopfield_W,
            "w_ptr": self._w_ptr,
            "e_ptr": self._e_ptr,
            "s_ptr": self._s_ptr,
            "episodic_meta": self._episodic_meta,
            "n_patterns": self._n_patterns,
            "n_experiences": self.n_experiences,
            "n_recalls": self.n_recalls,
        }
        torch.save(state, path)

    @classmethod
    def load(cls, path: str) -> "AgentMemory":
        state = torch.load(path, map_location="cpu")
        mem = cls(
            dim=state["dim"],
            working_cap=state["working_cap"],
            episodic_cap=state["episodic_cap"],
            semantic_cap=state["semantic_cap"],
            novelty_threshold=state["novelty_threshold"],
            consolidation_rate=state["consolidation_rate"],
            hopfield_decay=state.get("hopfield_decay", 0.995),
        )
        mem._working = state["working"]
        mem._episodic = state["episodic"]
        mem._semantic = state["semantic"]
        mem._hopfield_W = state["hopfield_W"]
        mem._w_ptr = state["w_ptr"]
        mem._e_ptr = state["e_ptr"]
        mem._s_ptr = state["s_ptr"]
        mem._episodic_meta = state.get("episodic_meta", [])
        mem._n_patterns = state["n_patterns"]
        mem.n_experiences = state["n_experiences"]
        mem.n_recalls = state["n_recalls"]
        return mem

    def __repr__(self) -> str:
        s = self.stats
        return (
            f"AgentMemory(dim={s['dim']}, "
            f"episodic={s['episodic_stored']}/{s['episodic_capacity']}, "
            f"semantic={s['semantic_stored']}/{s['semantic_capacity']}, "
            f"experiences={s['n_experiences']})"
        )
