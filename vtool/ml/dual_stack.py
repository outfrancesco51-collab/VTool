"""
Dual-stack ranking for VTool 6.5.1.0

Part A — classic / ensemble Reinforcement Learning (kept fully intact)
Part B — Machine Learning ranker + Deep RL policy head

Both parts contribute scores; neither replaces the other.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence


class StackPart(str, Enum):
    RL_ENSEMBLE = "rl_ensemble"
    ML_RANKER = "ml_ranker"
    DEEP_RL = "deep_rl"


@dataclass
class DualStackConfig:
    w_rl: float = 0.40
    w_ml: float = 0.35
    w_deep_rl: float = 0.25
    max_results: int = 200


class DualStackRanker:
    """Fuse ensemble RL + ML ranker + Deep RL without removing existing RL."""

    def __init__(self, config: Optional[DualStackConfig] = None) -> None:
        self.config = config or DualStackConfig()
        self._rl = None
        self._ml = None
        self._deep = None
        self._init_parts()

    def _init_parts(self) -> None:
        try:
            from vtool.ensemble_rl import EnsembleRL  # type: ignore
            self._rl = EnsembleRL()
        except Exception:
            self._rl = None
        try:
            from vtool.ml_ranker import MLRanker  # type: ignore
            self._ml = MLRanker()
        except Exception:
            self._ml = None
        try:
            from vtool.hybrid_agent import HybridAgent  # type: ignore
            self._deep = HybridAgent()
        except Exception:
            self._deep = None

    def score_item(self, item: Dict[str, Any]) -> Dict[str, float]:
        parts = {
            StackPart.RL_ENSEMBLE.value: self._safe_score(self._rl, item, default=0.5),
            StackPart.ML_RANKER.value: self._safe_score(self._ml, item, default=0.5),
            StackPart.DEEP_RL.value: self._safe_score(self._deep, item, default=0.5),
        }
        cfg = self.config
        fused = (
            cfg.w_rl * parts[StackPart.RL_ENSEMBLE.value]
            + cfg.w_ml * parts[StackPart.ML_RANKER.value]
            + cfg.w_deep_rl * parts[StackPart.DEEP_RL.value]
        )
        parts["fused"] = fused
        return parts

    def rank(self, items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for it in items:
            scores = self.score_item(it)
            row = dict(it)
            row["dual_stack"] = scores
            row["score"] = scores["fused"]
            out.append(row)
        out.sort(key=lambda r: r.get("score", 0.0), reverse=True)
        return out[: self.config.max_results]

    @staticmethod
    def _safe_score(model: Any, item: Dict[str, Any], default: float = 0.5) -> float:
        if model is None:
            return default
        for name in ("score", "predict", "rank_score"):
            fn = getattr(model, name, None)
            if callable(fn):
                try:
                    v = fn(item)
                    return float(v) if v is not None else default
                except Exception:
                    continue
        return default
