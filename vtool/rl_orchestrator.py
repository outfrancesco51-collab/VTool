"""Advanced RL orchestrator: ensemble of bandit + DQN + PPO (6.5.1.0).

Wraps the existing agents (``rl.ContextualBandit``, ``drl.DQNAgent``,
``drl.PPOAgent`` / fallback) behind one explainable interface:

- **Hedge / multiplicative weights** over members: after each feedback a
  member that predicted the reward sign well gains weight,
  ``w_i <- w_i * exp(-eta * loss_i)`` with ``loss_i = (pred_i - r)^2``.
- **Disagreement** = weighted variance of member predictions; high
  disagreement shrinks the ensemble bonus toward 0 (probit-style) and
  raises the UCB exploration term instead of trusting a split vote.
- **Prioritised replay** of feedback transitions (features, event,
  reward, priority) with importance-sampling weights, so rare strong
  signals (download / block) are replayed more than weak clicks.
- **Reward shaping** reuses ``rl.shaped_reward``; every feedback is
  propagated to members that expose ``update_features``/``update``.
- Deterministic given the same feedback sequence; stdlib only.
  Member state persistence stays with the members themselves; this
  class serialises only ensemble meta-state (weights, counts, replay
  priorities summary) via ``to_dict``/``from_dict``.

Honesty: this is a ranking-feedback learner, not a general AI. It
learns which *result features* the user rewards; it does not identify
people and vision signals stay generic object/scene context.
"""
from __future__ import annotations

import math
import random
from collections import deque

from .rl import shaped_reward

__all__ = ["AdvancedRLEnsemble", "PrioritisedReplay", "make_advanced_ensemble"]

_EPS = 1e-12


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


class PrioritisedReplay:
    """Bounded replay buffer sampled proportionally to priority^alpha."""

    def __init__(self, capacity: int = 2000, alpha: float = 0.6,
                 beta: float = 0.4, seed: int = 42):
        self.capacity = max(1, int(capacity))
        self.alpha, self.beta = float(alpha), float(beta)
        self._rng = random.Random(seed)
        self._items: deque = deque(maxlen=self.capacity)

    def add(self, features, event: str, reward: float,
            priority: float | None = None) -> None:
        p = abs(float(reward)) + 0.05 if priority is None else abs(priority)
        self._items.append({
            "features": [float(x) for x in (features or [])],
            "event": str(event), "reward": float(reward),
            "priority": max(p, 1e-4)})

    def sample(self, k: int = 16) -> list[dict]:
        items = list(self._items)
        if not items or k <= 0:
            return []
        weights = [it["priority"] ** self.alpha for it in items]
        total = sum(weights) or 1.0
        probs = [w / total for w in weights]
        picked = self._rng.choices(items, weights=probs,
                                   k=min(k, len(items)))
        n = len(items)
        out = []
        for it in picked:
            p = probs[items.index(it)] if it in items else 1.0 / n
            is_weight = (n * max(p, _EPS)) ** (-self.beta)
            out.append({**it, "is_weight": round(is_weight, 6)})
        # Normalise IS weights to max 1 (standard PER correction).
        top = max((o["is_weight"] for o in out), default=1.0) or 1.0
        for o in out:
            o["is_weight"] = round(o["is_weight"] / top, 6)
        return out

    def __len__(self) -> int:
        return len(self._items)

    def stats(self) -> dict:
        if not self._items:
            return {"size": 0, "capacity": self.capacity,
                    "mean_priority": 0.0, "events": {}}
        events: dict[str, int] = {}
        for it in self._items:
            events[it["event"]] = events.get(it["event"], 0) + 1
        return {"size": len(self._items), "capacity": self.capacity,
                "mean_priority": round(
                    sum(i["priority"] for i in self._items)
                    / len(self._items), 4),
                "events": events}


class AdvancedRLEnsemble:
    """Hedge-weighted ensemble over RL members with explainable output."""

    def __init__(self, members: dict | None = None, eta: float = 0.35,
                 ucb_c: float = 0.08, seed: int = 42):
        # members: name -> agent with predict_features/predict (+update*)
        self.members: dict = dict(members or {})
        self.eta, self.ucb_c = float(eta), float(ucb_c)
        self._log_w = {name: 0.0 for name in self.members}
        self.feedback_total = 0
        self.reward_sum = 0.0
        self.events: dict[str, int] = {}
        self._visits: dict[str, int] = {}
        self.replay = PrioritisedReplay(seed=seed)
        self.last: dict = {}

    # -- weights ------------------------------------------------------
    def weights(self) -> dict[str, float]:
        if not self._log_w:
            return {}
        top = max(self._log_w.values())
        exps = {k: math.exp(v - top) for k, v in self._log_w.items()}
        total = sum(exps.values()) or 1.0
        return {k: v / total for k, v in exps.items()}

    @staticmethod
    def _bucket(features) -> str:
        f = [float(x) for x in (features or [])] + [0.0] * 8
        b = lambda v: min(2, int(_clip(v, 0.0, 1.0) * 3))
        return f"t{b(f[0])}|c{b(f[1])}|p{b(f[2])}|d{b(f[3])}|v{b(f[5])}"

    def _member_predict(self, agent, features) -> float:
        try:
            if hasattr(agent, "predict_features"):
                return float(agent.predict_features(features))
            return float(agent.predict("ensemble", features))
        except Exception:
            return 0.0

    # -- inference ----------------------------------------------------
    def predict(self, features) -> dict:
        """Ensemble bonus + per-member votes, disagreement, UCB term."""
        feats = [float(x) for x in (features or [])]
        w = self.weights()
        votes = {name: _clip(self._member_predict(agent, feats), -1.0, 1.0)
                 for name, agent in self.members.items()}
        mean = sum(w.get(k, 0.0) * v for k, v in votes.items())
        var = sum(w.get(k, 0.0) * (v - mean) ** 2 for k, v in votes.items())
        # Probit-style shrink: split vote -> trust the mean less.
        shrunk = mean / math.sqrt(1.0 + math.pi * var / 8.0) if votes else 0.0
        bucket = self._bucket(feats)
        visits = self._visits.get(bucket, 0)
        ucb = self.ucb_c * math.sqrt(
            math.log(self.feedback_total + 2.0) / (visits + 1.0))
        bonus = _clip(shrunk + ucb, -0.35, 0.35)
        self.last = {"bonus": round(bonus, 6), "mean": round(mean, 6),
                     "disagreement": round(math.sqrt(var), 6),
                     "ucb": round(ucb, 6), "weights": {
                         k: round(v, 6) for k, v in w.items()},
                     "votes": {k: round(v, 6) for k, v in votes.items()},
                     "bucket": bucket, "bucket_visits": visits}
        return dict(self.last)

    def predict_features(self, features) -> float:
        return self.predict(features)["bonus"]

    # -- learning -----------------------------------------------------
    def feedback(self, features, event: str = "like",
                 reward: float | None = None, state: str = "web") -> dict:
        feats = [float(x) for x in (features or [])]
        r = shaped_reward(event or "feedback", reward)
        before = self.predict(feats)
        # Hedge update from each member's squared prediction error.
        for name, vote in before["votes"].items():
            loss = (vote - _clip(r, -1.0, 1.0)) ** 2
            self._log_w[name] = self._log_w.get(name, 0.0) - self.eta * loss
        # Propagate to members that learn.
        propagated = []
        for name, agent in self.members.items():
            try:
                if hasattr(agent, "update_features"):
                    agent.update_features(feats, event=event)
                elif hasattr(agent, "update"):
                    agent.update(state, event=event, features=feats)
                else:
                    continue
                propagated.append(name)
            except Exception:
                continue
        self.feedback_total += 1
        self.reward_sum += r
        self.events[event] = self.events.get(event, 0) + 1
        bucket = self._bucket(feats)
        self._visits[bucket] = self._visits.get(bucket, 0) + 1
        self.replay.add(feats, event, r)
        return {"ok": True, "event": event, "reward": round(r, 6),
                "bonus_before": before["bonus"],
                "disagreement": before["disagreement"],
                "weights": {k: round(v, 6)
                            for k, v in self.weights().items()},
                "propagated_to": propagated,
                "feedback_total": self.feedback_total}

    # -- reporting / persistence --------------------------------------
    def stats(self) -> dict:
        member_stats = {}
        for name, agent in self.members.items():
            try:
                member_stats[name] = agent.stats() if hasattr(
                    agent, "stats") else {"engine": name}
            except Exception as exc:  # never let stats kill the API
                member_stats[name] = {"engine": name, "error": str(exc)}
        w = self.weights()
        return {
            "engine": "advanced-ensemble",
            "members": list(self.members),
            "weights": {k: round(v, 6) for k, v in w.items()},
            "effective_members": round(
                1.0 / sum(v * v for v in w.values()), 3) if w else 0.0,
            "feedback_total": self.feedback_total,
            "reward_mean": round(self.reward_sum / self.feedback_total, 4)
            if self.feedback_total else 0.0,
            "events": dict(self.events),
            "replay": self.replay.stats(),
            "last_prediction": self.last,
            "member_stats": member_stats,
            "method": ("Hedge multiplicative weights + probit disagreement "
                       "shrink + UCB exploration + prioritised replay; "
                       "members: contextual bandit / DQN / PPO"),
        }

    def to_dict(self) -> dict:
        return {"log_weights": dict(self._log_w), "eta": self.eta,
                "ucb_c": self.ucb_c,
                "feedback_total": self.feedback_total,
                "reward_sum": self.reward_sum,
                "events": dict(self.events), "visits": dict(self._visits)}

    def from_dict(self, data: dict) -> "AdvancedRLEnsemble":
        if isinstance(data, dict):
            self._log_w = {str(k): float(v) for k, v in
                           (data.get("log_weights") or {}).items()
                           if k in self.members} or self._log_w
            self.feedback_total = int(data.get("feedback_total", 0))
            self.reward_sum = float(data.get("reward_sum", 0.0))
            self.events = {str(k): int(v) for k, v in
                           (data.get("events") or {}).items()}
            self._visits = {str(k): int(v) for k, v in
                            (data.get("visits") or {}).items()}
        return self


def make_advanced_ensemble(profile: str = "default",
                           engines=("bandit", "dqn", "ppo"),
                           seed: int = 42) -> AdvancedRLEnsemble:
    """Build the real ensemble; DQN/PPO degrade to fallback w/o numpy."""
    members: dict = {}
    for engine in engines:
        name = str(engine).strip().lower()
        try:
            if name in ("bandit", "tabular", "stable"):
                from .rl import ContextualBandit
                members["bandit"] = ContextualBandit(profile=profile)
            elif name in ("dqn", "drl", "ppo"):
                from .drl import make_agent
                agent = make_agent(name, profile=profile, seed=seed)
                # A fallback duplicate of the bandit adds no signal.
                if getattr(agent, "engine", name) == "fallback" \
                        and "bandit" in members:
                    members[f"{name}-fallback"] = agent
                else:
                    members[name] = agent
        except Exception:
            continue
    return AdvancedRLEnsemble(members=members, seed=seed)
