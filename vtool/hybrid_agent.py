"""Agente ibrido VTool: DQN + PPO + tabulare + ensemble, meta-controllato.

Strato di orchestrazione *sopra* i moduli esistenti, senza modificarli:

- ``vtool.rl.ContextualBandit``: membro tabulare+lineare (scala reward);
- ``vtool.drl.DQNAgent``: DQN numpy, ``predict_features`` = max_a Q(s,a)
  (scala reward, azioni-aggiustamento discrete in [-0.20, +0.20]);
- ``vtool.drl.PPOAgent``: PPO actor-critic numpy, ``predict_features`` =
  media dell'actor, cioe un *aggiustamento* in [-0.3, +0.3], NON un valore
  in scala reward: qui viene riportato in scala reward con
  ``atanh(adj / 0.3)`` (inversa del tanh dell'actor), altrimenti
  l'ensemble confronterebbe mele con arance e PPO sembrerebbe sempre
  "quasi neutro" rispetto agli altri membri;
- ``vtool.ensemble_rl.EnsembleRL``: Hedge/multiplicative-weights,
  meta-learning del learning rate per contesto (IDBD), calibrazione e
  regret, alimentato con adapter gia normalizzati in scala reward.

Il meta-controller di questo modulo calcola i pesi finali dei membri in
log-space e li normalizza con softmax + pavimento di esplorazione:

    score_i = log(prior_i)
              + hedge_coef * clip(log(w_hedge_i), -3, 0)
              - perf_eta   * RMSE_i(contesto, con shrinkage sul globale)
              - ema_eta    * sqrt(EMA loss_i)          (deriva recente)
              - cal_eta    * ECE_i                     (calibrazione)
              - brier_eta  * Brier_i
              + ucb_coef   * sqrt(ln(1+T) / (1+n_i))   (esplorazione)
              - robust_lambda * eccesso outlier_i      (vs mediana membri)
    w = (1 - floor) * softmax(score) + floor / k

Performance e calibrazione sono misurate ex-ante: a ogni feedback le
predizioni vengono registrate *prima* di propagare l'apprendimento ai
membri, cosi chi aveva ragione viene premiato e chi imparera dal
feedback non viene giudicato col senno di poi. La calibrazione per
membro usa probabilita ``sigmoid(pred / T_i)`` contro esito
``reward > 0`` con temperature scaling fittato periodicamente
(``ensemble_rl.fit_temperature``): un membro overconfident viene
penalizzato finche la sua temperatura non lo ricalibra.

Fallback senza numpy: se numpy manca (o ``force_fallback=True``) DQN e
PPO non vengono costruiti affatto (niente triplo conteggio dello stesso
bandit come accadrebbe istanziando tre ``FallbackAgent`` sullo stesso
profilo): restano tabulare + ensemble, e ``stats``/``explain``
dichiarano esplicitamente chi manca e perche.

Persistenza: un unico JSON con checksum SHA-256 (come ``rl.py`` /
``drl.py``) contenente stato meta-controller, stato ensemble, tracker
per membro/contesto e payload dei membri; ``load`` automatico all'avvio
ripristina solo il meta-stato (i membri caricano gia i loro file),
``import_state`` ripristina anche i membri. Con ``state_dir`` tutti i
file (tabulare, DQN, PPO, ibrido) vivono li dentro: isolamento totale
per test offline deterministici, senza toccare ``~/.vtool``.

Onesta intellettuale: sono modelli piccoli addestrati online da pochi
feedback; il meta-controller riduce il danno di un membro scarso o
miscalibrato, non crea informazione dal nulla. La conversione PPO
aggiustamento->valore e un'euristica di scala, dichiarata sopra.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from . import drl as _drl
from .drl import DQNAgent, PPOAgent
from .ensemble_rl import (BetaPosterior, EnsembleRL, WelfordStats,
                          calibration_report, entropy, fit_temperature,
                          sigmoid, softmax)
from .rl import (FEATURE_NAMES, PROFILES_DIR, ContextualBandit, Experience,
                 sanitize_profile, shaped_reward)

__all__ = ["HybridAgent", "make_hybrid_agent", "HYBRID_VERSION"]

HYBRID_VERSION = 1
_VALUE_CLIP = 2.5          # scala reward comune dei membri
_PPO_MAX_ADJ = PPOAgent.MAX_ADJ
_RESERVED = ("tabular", "dqn", "ppo")
_DEFAULT_PRIORS = {"tabular": 1.0, "dqn": 1.0, "ppo": 0.85}


def _finite(value, default=0.0) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _clip(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def _checksum(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True,
                           ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _features_list(features) -> list[float]:
    """Feature (lista o FeatureVector) -> 8 float finiti, bias incluso."""
    if features is None:
        return [0.0] * 7 + [1.0]
    values = (features.as_list() if hasattr(features, "as_list")
              else list(features))
    out = [_finite(v) for v in values[:8]]
    out += [0.0] * (8 - len(out))
    if len(values) < 8:
        out[-1] = 1.0
    return out


def normalize_prediction(kind: str, raw: float) -> float:
    """Predizione grezza di un membro -> scala reward comune [-2.5, 2.5].

    Tabulare e DQN sono gia in scala reward; PPO restituisce un
    aggiustamento ``0.3 * tanh(raw_actor)`` e viene invertito con
    ``atanh(adj / 0.3)`` (adj 0.15 -> ~0.55, adj 0.27 -> ~1.47).
    """
    value = _finite(raw)
    if kind == "ppo":
        ratio = _clip(value / _PPO_MAX_ADJ, -0.999, 0.999)
        value = math.atanh(ratio)
    return _clip(value, -_VALUE_CLIP, _VALUE_CLIP)


def _feature_state_key(features) -> str:
    """Chiave di contesto dalle sole feature (bucket terzili, come drl)."""
    f = _features_list(features)
    bucket = lambda v: min(2, int(_clip(v, 0.0, 1.0) * 3))  # noqa: E731
    return (f"hybrid|t{bucket(f[0])}|c{bucket(f[1])}|p{bucket(f[2])}"
            f"|d{bucket(f[3])}|v{bucket(f[5])}")


def _context_group(state: str) -> str:
    """Gruppo di contesto per le statistiche per-membro.

    Da ``match:alto|pop:alta|dur:media|youtube`` tiene match+piattaforma:
    abbastanza specifico da distinguere dove un membro va bene, abbastanza
    grossolano da accumulare campioni (shrinkage sul globale comunque).
    """
    parts = [p for p in str(state or "").split("|") if p]
    if len(parts) >= 2:
        return f"{parts[0]}|{parts[-1]}"
    return parts[0] if parts else "*"


# ----------------------------------------------------------------------
# Membri DRL con state_path isolabile in state_dir (senza toccare drl.py)
# ----------------------------------------------------------------------
class _HybridDQN(DQNAgent):
    """DQNAgent che, con state_dir, salva/carica solo li dentro."""

    def __init__(self, profile, seed, state_dir, **kwargs):
        self._hybrid_state_dir = Path(state_dir) if state_dir else None
        super().__init__(profile=profile, seed=seed, **kwargs)

    @property
    def state_path(self) -> Path:
        if getattr(self, "_hybrid_state_dir", None) is not None:
            return self._hybrid_state_dir / f"{self.profile}.dqn.json"
        return super().state_path


class _HybridPPO(PPOAgent):
    """PPOAgent che, con state_dir, salva/carica solo li dentro."""

    def __init__(self, profile, seed, state_dir, **kwargs):
        self._hybrid_state_dir = Path(state_dir) if state_dir else None
        super().__init__(profile=profile, seed=seed, **kwargs)

    @property
    def state_path(self) -> Path:
        if getattr(self, "_hybrid_state_dir", None) is not None:
            return self._hybrid_state_dir / f"{self.profile}.ppo.json"
        return super().state_path


class _MemberAdapter:
    """Adapter in scala reward per EnsembleRL (predict(state, features))."""

    def __init__(self, hybrid: "HybridAgent", name: str):
        self._hybrid = hybrid
        self._name = name

    def predict(self, state: str = "", features=None) -> float:
        return self._hybrid._normalized_prediction(self._name, state,
                                                   features)


# ----------------------------------------------------------------------
# Tracker per membro: performance, deriva, calibrazione
# ----------------------------------------------------------------------
@dataclass
class _MemberTracker:
    pulls: int = 0
    cum_loss: float = 0.0
    loss: WelfordStats = field(default_factory=WelfordStats)
    error: WelfordStats = field(default_factory=WelfordStats)
    ema_loss: float | None = None
    beta: BetaPosterior = field(default_factory=BetaPosterior)
    temperature: float = 1.0
    last_prediction: float | None = None
    last_error: str | None = None
    calibration: deque = field(default_factory=lambda: deque(maxlen=500))
    _cal_cache_key: tuple | None = field(default=None, repr=False)
    _cal_cache: dict | None = field(default=None, repr=False)

    def record(self, prediction: float, reward: float,
               ema_decay: float) -> float:
        loss = (prediction - reward) ** 2
        self.pulls += 1
        self.cum_loss += loss
        self.loss.update(loss)
        self.error.update(reward - prediction)
        self.ema_loss = (loss if self.ema_loss is None else
                         ema_decay * self.ema_loss
                         + (1.0 - ema_decay) * loss)
        self.beta.update(reward)
        self.last_prediction = prediction
        if reward != 0.0:
            self.calibration.append((prediction, 1 if reward > 0 else 0))
        return loss

    def calibration_summary(self) -> dict:
        """ECE/Brier/log-loss con probabilita ricalibrate sigmoid(p/T)."""
        key = (self.pulls, round(self.temperature, 12),
               len(self.calibration))
        if self._cal_cache_key == key and self._cal_cache is not None:
            return self._cal_cache
        if not self.calibration:
            summary = {"n": 0, "ece": None, "mce": None, "brier": None,
                       "log_loss": None, "temperature": self.temperature}
        else:
            probs = [sigmoid(p / self.temperature)
                     for p, _ in self.calibration]
            outcomes = [y for _, y in self.calibration]
            report = calibration_report(probs, outcomes)
            summary = {"n": report["n"], "ece": report["ece"],
                       "mce": report["mce"], "brier": report["brier"],
                       "brier_skill": report["brier_skill"],
                       "log_loss": report["log_loss"],
                       "base_rate": report["base_rate"],
                       "temperature": self.temperature}
        self._cal_cache_key, self._cal_cache = key, summary
        return summary

    def to_dict(self) -> dict:
        return {"pulls": self.pulls, "cum_loss": self.cum_loss,
                "loss": self.loss.to_dict(), "error": self.error.to_dict(),
                "ema_loss": self.ema_loss, "beta": self.beta.to_dict(),
                "temperature": self.temperature,
                "last_prediction": self.last_prediction,
                "calibration": [list(p) for p in self.calibration]}

    @classmethod
    def from_dict(cls, data: dict, capacity: int = 500) -> "_MemberTracker":
        tracker = cls(
            pulls=int(data.get("pulls", 0)),
            cum_loss=_finite(data.get("cum_loss")),
            loss=WelfordStats.from_dict(data.get("loss", {})),
            error=WelfordStats.from_dict(data.get("error", {})),
            ema_loss=(None if data.get("ema_loss") is None
                      else _finite(data["ema_loss"])),
            beta=BetaPosterior.from_dict(data.get("beta", {})),
            temperature=_clip(_finite(data.get("temperature"), 1.0),
                              0.05, 20.0),
            last_prediction=data.get("last_prediction"),
            calibration=deque(maxlen=max(10, capacity)))
        for pred, outcome in data.get("calibration", []):
            tracker.calibration.append((_finite(pred), int(outcome)))
        return tracker


# ----------------------------------------------------------------------
# Agente ibrido
# ----------------------------------------------------------------------
class HybridAgent:
    """DQN + PPO + tabulare sotto un meta-controller performance/calibration.

    Interfaccia compatibile con bandit/DRL: ``predict``/``bonus``/
    ``update`` (come ``ContextualBandit`` ed ``EnsembleRL``),
    ``predict_features``/``update_features`` (come gli agenti DRL),
    piu ``explain``/``stats``/``weights``/``score_candidates`` e
    persistenza JSON con checksum (``save``/``load``/``export_state``/
    ``import_state``).

    ``extra_members``: dict nome -> callable ``(state, features)->float``
    o oggetto con ``predict``/``predict_features`` (scala reward);
    se sa imparare (``update``/``update_features``) riceve il feedback.
    Non e serializzabile: in import va fornito di nuovo con lo stesso nome.
    """

    engine = "hybrid"

    def __init__(self, profile: str = "default", seed: int = 42, *,
                 state_dir=None, force_fallback: bool = False,
                 enable_tabular: bool = True, enable_dqn: bool = True,
                 enable_ppo: bool = True, extra_members: dict | None = None,
                 prior_weights: dict | None = None,
                 hedge_eta: float = 0.3, hedge_coef: float = 0.20,
                 perf_eta: float = 1.1, ema_eta: float = 0.4,
                 cal_eta: float = 1.5, brier_eta: float = 0.5,
                 ucb_coef: float = 0.25, robust_lambda: float = 0.10,
                 weight_floor: float = 0.06,
                 context_shrinkage: float = 4.0, prior_loss: float = 1.0,
                 prior_pulls: float = 4.0, ema_decay: float = 0.95,
                 calibration_capacity: int = 500,
                 calibration_fit_every: int = 20,
                 autosave: bool = True, load_state: bool = True,
                 dqn_kwargs: dict | None = None,
                 ppo_kwargs: dict | None = None):
        self.profile = sanitize_profile(profile)
        self.seed = int(seed)
        self.state_dir = Path(state_dir) if state_dir else None
        if self.state_dir is not None:
            self.state_dir.mkdir(parents=True, exist_ok=True)
        self.autosave = bool(autosave)
        self._lock = threading.RLock()
        self.rng = random.Random(self.seed)
        self.numpy_available = _drl.np is not None
        self.config = {
            "hedge_eta": max(0.0, _finite(hedge_eta, 0.3)),
            "hedge_coef": _finite(hedge_coef, 0.20),
            "perf_eta": _finite(perf_eta, 1.1),
            "ema_eta": _finite(ema_eta, 0.4),
            "cal_eta": _finite(cal_eta, 1.5),
            "brier_eta": _finite(brier_eta, 0.5),
            "ucb_coef": _finite(ucb_coef, 0.25),
            "robust_lambda": max(0.0, _finite(robust_lambda, 0.10)),
            "weight_floor": _clip(_finite(weight_floor, 0.06), 0.0, 0.9),
            "context_shrinkage": max(0.0, _finite(context_shrinkage, 4.0)),
            "prior_loss": max(0.0, _finite(prior_loss, 1.0)),
            "prior_pulls": max(0.0, _finite(prior_pulls, 4.0)),
            "ema_decay": _clip(_finite(ema_decay, 0.95), 0.0, 0.999),
            "calibration_capacity": max(10, int(calibration_capacity)),
            "calibration_fit_every": max(1, int(calibration_fit_every)),
        }

        self.members: dict[str, object] = {}
        self.kinds: dict[str, str] = {}
        self.unavailable: dict[str, str] = {}
        self.disabled: list[str] = []
        self._build_members(enable_tabular, enable_dqn, enable_ppo,
                            force_fallback, extra_members or {},
                            dqn_kwargs or {}, ppo_kwargs or {})
        if not self.members:
            raise ValueError("agente ibrido senza membri attivi")

        priors = dict(_DEFAULT_PRIORS)
        priors.update({str(k): _finite(v, 1.0)
                       for k, v in (prior_weights or {}).items()})
        self.priors = {}
        for name in self.members:
            prior = priors.get(name, 1.0)
            if prior <= 0:
                raise ValueError(f"prior non positivo per {name!r}")
            self.priors[name] = prior

        self._trackers = {name: _MemberTracker(
            calibration=deque(maxlen=self.config["calibration_capacity"]))
            for name in self.members}
        self._context_stats: dict[str, dict[str, dict]] = {}
        self._context_counts: dict[str, int] = {}
        self._reward_stats = WelfordStats()
        self._calibration: deque = deque(
            maxlen=self.config["calibration_capacity"])
        self._temperature_cal = 1.0
        self.total_feedback = 0
        self.reward_sum = 0.0
        self.events: dict[str, int] = {}
        self._cum_loss = 0.0
        self.ensemble = self._new_ensemble()
        if load_state:
            self.load()

    # -- costruzione membri ---------------------------------------------
    def _build_members(self, enable_tabular, enable_dqn, enable_ppo,
                       force_fallback, extra_members,
                       dqn_kwargs, ppo_kwargs) -> None:
        if enable_tabular:
            path = (self.state_dir / f"{self.profile}.json"
                    if self.state_dir else None)
            self.members["tabular"] = ContextualBandit(
                state_path=path, profile=self.profile)
            self.kinds["tabular"] = "tabular"
        else:
            self.disabled.append("tabular")

        drl_reason = None
        if force_fallback:
            drl_reason = ("fallback forzato (force_fallback=True): "
                          "uso tabulare + ensemble")
        elif not self.numpy_available:
            drl_reason = (f"numpy non disponibile ({_drl._NUMPY_ERROR}): "
                          "DQN/PPO richiedono numpy, uso tabulare + ensemble")
        for name, enabled, cls, kwargs, seed_off in (
                ("dqn", enable_dqn, _HybridDQN, dqn_kwargs, 0),
                ("ppo", enable_ppo, _HybridPPO, ppo_kwargs, 101)):
            if not enabled:
                self.disabled.append(name)
            elif drl_reason:
                self.unavailable[name] = drl_reason
            else:
                try:
                    self.members[name] = cls(
                        self.profile, self.seed + seed_off,
                        self.state_dir, **kwargs)
                    self.kinds[name] = name
                except Exception as exc:  # membro rotto: si degrada, non si muore
                    self.unavailable[name] = f"costruzione fallita: {exc}"

        for name, member in extra_members.items():
            name = str(name)
            if name in _RESERVED or name in self.members:
                raise ValueError(f"nome membro riservato/duplicato: {name!r}")
            if not (callable(member)
                    or callable(getattr(member, "predict", None))
                    or callable(getattr(member, "predict_features", None))):
                raise TypeError(f"membro extra non utilizzabile: {name!r}")
            self.members[name] = member
            self.kinds[name] = "custom"

    def _new_ensemble(self) -> EnsembleRL:
        adapters = {name: _MemberAdapter(self, name) for name in self.members}
        return EnsembleRL(adapters, mode="hedge",
                          hedge_eta=self.config["hedge_eta"],
                          seed=self.seed,
                          prior_weights=dict(self.priors),
                          calibration_capacity=max(
                              100, self.config["calibration_capacity"]))

    @property
    def fallback(self) -> bool:
        """True se un membro DRL abilitato non e disponibile."""
        return bool(self.unavailable)

    @property
    def state_path(self) -> Path:
        base = self.state_dir if self.state_dir else PROFILES_DIR
        return base / f"{self.profile}.hybrid.json"

    def __repr__(self) -> str:
        return (f"HybridAgent(profile={self.profile!r}, "
                f"members={list(self.members)}, "
                f"unavailable={list(self.unavailable)}, "
                f"feedback={self.total_feedback})")

    # -- predizioni grezze e normalizzate --------------------------------
    def _raw_prediction(self, name: str, state: str, features) -> float:
        member, kind = self.members[name], self.kinds[name]
        if kind == "tabular":
            return _finite(member.predict(state, features))
        if kind in ("dqn", "ppo"):
            return _finite(member.predict_features(_features_list(features)))
        predict = getattr(member, "predict", None)
        if callable(predict):
            return _finite(predict(state, features))
        predict_features = getattr(member, "predict_features", None)
        if callable(predict_features):
            return _finite(predict_features(features))
        return _finite(member(state, features))

    def _normalized_prediction(self, name: str, state: str,
                               features) -> float:
        return normalize_prediction(
            self.kinds[name], self._raw_prediction(name, state, features))

    def member_predictions(self, state: str = "", features=None) -> dict:
        """Predizioni dei membri in scala reward comune."""
        state = self._effective_state(state, features)
        return {name: self._normalized_prediction(name, state, features)
                for name in self.members}

    def raw_member_predictions(self, state: str = "",
                               features=None) -> dict:
        """Predizioni grezze (PPO = aggiustamento in [-0.3, 0.3])."""
        state = self._effective_state(state, features)
        return {name: self._raw_prediction(name, state, features)
                for name in self.members}

    @staticmethod
    def _effective_state(state, features) -> str:
        if state:
            return str(state)
        return _feature_state_key(features) if features is not None \
            else "hybrid|default"

    # -- meta-controller: pesi -------------------------------------------
    def _weight_rows(self, state: str,
                     predictions: dict | None = None) -> list[dict]:
        """Righe peso con breakdown completo dei componenti dello score."""
        cfg = self.config
        hedge = self.ensemble.weights("hedge")
        group = _context_group(state)
        ctx = self._context_stats.get(group, {})
        median = None
        if predictions:
            ordered = sorted(predictions.values())
            mid = len(ordered) // 2
            median = (ordered[mid] if len(ordered) % 2
                      else 0.5 * (ordered[mid - 1] + ordered[mid]))
        rows = []
        for name in self.members:
            tracker = self._trackers[name]
            global_loss = ((tracker.cum_loss
                            + cfg["prior_pulls"] * cfg["prior_loss"])
                           / (tracker.pulls + cfg["prior_pulls"]))
            ctx_row = ctx.get(name)
            if ctx_row and ctx_row["n"]:
                blended_loss = ((ctx_row["cum_loss"]
                                 + cfg["context_shrinkage"] * global_loss)
                                / (ctx_row["n"]
                                   + cfg["context_shrinkage"]))
            else:
                blended_loss = global_loss
            rmse = math.sqrt(max(0.0, blended_loss))
            ema_rmse = (math.sqrt(max(0.0, tracker.ema_loss))
                        if tracker.ema_loss is not None else rmse)
            cal = tracker.calibration_summary()
            n_cal = cal["n"]
            shrink = n_cal / (n_cal + 10.0)
            ece = (cal["ece"] or 0.0) * shrink + 0.10 * (1.0 - shrink)
            brier = (cal["brier"] if cal["brier"] is not None else 0.25) \
                * shrink + 0.25 * (1.0 - shrink)
            ucb = math.sqrt(math.log(1.0 + self.total_feedback)
                            / (1.0 + tracker.pulls))
            outlier = 0.0
            if predictions is not None and median is not None:
                outlier = max(0.0, abs(predictions[name] - median) - 0.75)
            components = {
                "log_prior": math.log(self.priors[name]),
                "hedge": cfg["hedge_coef"]
                         * _clip(math.log(max(hedge[name], 1e-12)), -3.0, 0.0),
                "performance": -cfg["perf_eta"] * rmse,
                "ema": -cfg["ema_eta"] * ema_rmse,
                "calibration_ece": -cfg["cal_eta"] * ece,
                "calibration_brier": -cfg["brier_eta"] * brier,
                "ucb": cfg["ucb_coef"] * ucb,
                "outlier": -cfg["robust_lambda"] * outlier,
            }
            rows.append({
                "name": name, "kind": self.kinds[name],
                "score": sum(components.values()),
                "components": components,
                "hedge_weight": hedge[name],
                "rmse": rmse,
                "rmse_global": math.sqrt(max(0.0, global_loss)),
                "ema_rmse": ema_rmse,
                "ece": ece, "ece_raw": cal["ece"],
                "brier": brier, "brier_raw": cal["brier"],
                "temperature": tracker.temperature,
                "calibration_n": n_cal,
                "ucb_bonus": ucb, "outlier_excess": outlier,
                "pulls": tracker.pulls,
                "context_pulls": int(ctx_row["n"]) if ctx_row else 0,
                "context_group": group,
            })
        probs = softmax([r["score"] for r in rows])
        floor = cfg["weight_floor"]
        for row, prob in zip(rows, probs):
            row["weight_softmax"] = prob
            row["weight"] = (1.0 - floor) * prob + floor / len(rows)
        return rows

    def weights(self, state: str = "", features=None) -> dict[str, float]:
        """Pesi finali del meta-controller per il contesto (somma 1)."""
        with self._lock:
            state = self._effective_state(state, features)
            predictions = self.member_predictions(state, features)
            return {r["name"]: r["weight"]
                    for r in self._weight_rows(state, predictions)}

    def rank_members(self, state: str = "", features=None) -> list[dict]:
        """Membri ordinati per peso decrescente, con breakdown."""
        with self._lock:
            state = self._effective_state(state, features)
            predictions = self.member_predictions(state, features)
            rows = self._weight_rows(state, predictions)
            for row in rows:
                row["prediction"] = predictions[row["name"]]
                row["contribution"] = row["weight"] * row["prediction"]
            return sorted(rows, key=lambda r: r["weight"], reverse=True)

    def sample_member(self, state: str = "", features=None) -> str:
        """Campiona un membro dai pesi correnti (rng con seed: deterministico)."""
        weights = self.weights(state, features)
        draw, cumulative = self.rng.random(), 0.0
        for name, weight in weights.items():
            cumulative += weight
            if draw < cumulative:
                return name
        return next(reversed(weights))

    # -- predizione --------------------------------------------------------
    def _combine(self, predictions: dict, rows: list[dict]):
        mean = sum(r["weight"] * predictions[r["name"]] for r in rows)
        variance = sum(r["weight"] * (predictions[r["name"]] - mean) ** 2
                       for r in rows)
        return _clip(mean, -_VALUE_CLIP, _VALUE_CLIP), variance

    def predict(self, state: str = "", features=None) -> float:
        """Valore ibrido in scala reward [-2.5, 2.5]."""
        with self._lock:
            state = self._effective_state(state, features)
            predictions = self.member_predictions(state, features)
            mean, _ = self._combine(predictions,
                                    self._weight_rows(state, predictions))
            return mean

    def predict_features(self, features, state: str = "") -> float:
        """Compatibilita interfaccia DRL (features prima dello stato)."""
        return self.predict(state, features)

    def bonus(self, state: str = "", features=None) -> float:
        """Bonus di ranking in [-0.2, 0.2], compatibile col bandit."""
        return 0.20 * math.tanh(self.predict(state, features))

    def adjustment(self, state: str = "", features=None) -> float:
        """Aggiustamento di score ibrido (= bonus)."""
        return self.bonus(state, features)

    def confidence(self, state: str = "", features=None) -> float:
        """P(reward > 0) ricalibrata, penalizzata dal disaccordo membri."""
        with self._lock:
            state = self._effective_state(state, features)
            predictions = self.member_predictions(state, features)
            mean, variance = self._combine(
                predictions, self._weight_rows(state, predictions))
            logit = mean / self._temperature_cal
            return sigmoid(logit
                           / math.sqrt(1.0 + math.pi * variance / 8.0))

    def channel_adjustment(self, channel: str) -> float:
        """Delega al tabulare (canali bloccati/preferiti), se presente."""
        tabular = self.members.get("tabular")
        if tabular is not None and hasattr(tabular, "channel_adjustment"):
            return float(tabular.channel_adjustment(channel))
        return 0.0


    # -- apprendimento -----------------------------------------------------
    def update(self, state: str = "", reward: float | None = None, *,
               event: str = "feedback", features=None, next_features=None,
               watch_seconds=None, duration=None,
               optimal_reward: float | None = None,
               propagate: bool = True) -> dict:
        """Registra un feedback: meta-controller, ensemble e membri imparano.

        Ordine (anti senno-di-poi): predizioni e pesi ex-ante -> reward
        modellata (``rl.shaped_reward``) -> tracker performance/
        calibrazione e pesi Hedge -> propagazione dello stesso feedback
        a tabulare, DQN e PPO (ognuno col suo meccanismo: Q tabulare,
        replay+target, rollout PPO) -> fit calibrazione periodico ->
        autosave JSON con checksum. Ritorna il report completo.
        """
        if reward is not None and not math.isfinite(float(reward)):
            raise ValueError("reward non finita")
        with self._lock:
            state = self._effective_state(state, features)
            r = shaped_reward(event or "feedback", reward,
                              watch_seconds, duration)
            predictions = self.member_predictions(state, features)
            rows_before = self._weight_rows(state, predictions)
            weights_before = {row["name"]: row["weight"]
                              for row in rows_before}
            hybrid_pred, variance = self._combine(predictions, rows_before)

            ensemble_report = self.ensemble.update(
                state, r, event=event or "feedback", features=features,
                next_features=next_features,
                optimal_reward=optimal_reward, propagate=False)

            group = _context_group(state)
            ctx = self._context_stats.setdefault(group, {})
            losses = {}
            for name, pred in predictions.items():
                tracker = self._trackers[name]
                losses[name] = tracker.record(
                    pred, r, self.config["ema_decay"])
                row = ctx.setdefault(name, {"n": 0, "cum_loss": 0.0,
                                            "ema_loss": None})
                row["n"] += 1
                row["cum_loss"] += losses[name]
                row["ema_loss"] = (
                    losses[name] if row["ema_loss"] is None else
                    self.config["ema_decay"] * row["ema_loss"]
                    + (1.0 - self.config["ema_decay"]) * losses[name])
            self._prune_contexts()
            self._cum_loss += (hybrid_pred - r) ** 2
            if r != 0.0:
                self._calibration.append((hybrid_pred, 1 if r > 0 else 0))
            self._context_counts[state] = \
                self._context_counts.get(state, 0) + 1
            sequence = self.total_feedback
            self.total_feedback += 1
            self.reward_sum += r
            self._reward_stats.update(r)
            if event:
                self.events[event] = self.events.get(event, 0) + 1

            propagated, errors = {}, {}
            if propagate:
                propagated, errors = self._propagate(
                    state, r, event or "feedback", features, sequence)
            calibration = None
            if self.total_feedback % self.config["calibration_fit_every"] == 0:
                calibration = self.fit_calibration()
            saved = self.save() if self.autosave else False
            return {
                "reward": r, "event": event, "state": state,
                "context_group": group,
                "hybrid_prediction": hybrid_pred,
                "disagreement_std": math.sqrt(variance),
                "member_predictions": predictions,
                "member_losses": losses,
                "weights_before": weights_before,
                "weights": self.weights(state, features),
                "hedge_weights": self.ensemble.weights("hedge"),
                "ensemble": {
                    "prediction": ensemble_report["ensemble_prediction"],
                    "eta": ensemble_report["eta"],
                    "meta_lr": ensemble_report["meta_lr"],
                    "external_regret":
                        ensemble_report["external_regret"],
                },
                "external_regret": self.external_regret(),
                "propagated": propagated, "propagation_errors": errors,
                "calibration_fit": calibration,
                "feedback_totali": self.total_feedback,
                "saved": saved,
            }

    def update_features(self, features, event=None, reward=None,
                        state: str = "") -> float:
        """Compatibilita interfaccia DRL: ritorna la reward modellata."""
        report = self.update(state, reward, event=event or "feedback",
                             features=features)
        return report["reward"]

    def _propagate(self, state, reward, event, features, sequence):
        propagated, errors = {}, {}
        feat_list = _features_list(features)
        for name, member in self.members.items():
            kind = self.kinds[name]
            try:
                if kind == "tabular":
                    # Il replay del bandit usa il random globale: seme
                    # derivato dalla sequenza, stato globale ripristinato.
                    saved_state = random.getstate()
                    try:
                        random.seed(self.seed * 1_000_003 + sequence)
                        member.update(state, reward, event=event,
                                      features=features)
                    finally:
                        random.setstate(saved_state)
                elif kind in ("dqn", "ppo"):
                    member.update_features(feat_list, event=event,
                                           reward=reward)
                elif callable(getattr(member, "update_features", None)):
                    member.update_features(features, event=event,
                                           reward=reward)
                elif callable(getattr(member, "update", None)):
                    try:
                        member.update(state, reward, event=event,
                                      features=features)
                    except TypeError:
                        member.update(state, reward)
                else:
                    propagated[name] = False
                    continue
                propagated[name] = True
                self._trackers[name].last_error = None
            except Exception as exc:  # un membro guasto non blocca gli altri
                propagated[name] = False
                errors[name] = str(exc)
                self._trackers[name].last_error = str(exc)
        return propagated, errors

    def _prune_contexts(self, cap: int = 1024) -> None:
        if len(self._context_stats) <= cap:
            return
        ranked = sorted(
            self._context_stats.items(),
            key=lambda item: sum(r["n"] for r in item[1].values()))
        for group, _ in ranked[:len(self._context_stats) - cap]:
            del self._context_stats[group]

    def flush(self) -> dict:
        """Forza l'update PPO sul rollout parziale e salva lo stato."""
        with self._lock:
            loss = None
            ppo = self.members.get("ppo")
            if ppo is not None and hasattr(ppo, "flush"):
                loss = float(ppo.flush())
            return {"ppo_loss": loss,
                    "saved": self.save() if self.autosave else False}

    def fit_calibration(self, min_samples: int = 20) -> dict:
        """Fitta le temperature di calibrazione (membri, ensemble, ibrido)."""
        with self._lock:
            temperatures = {}
            for name, tracker in self._trackers.items():
                if len(tracker.calibration) >= min_samples:
                    tracker.temperature = _clip(fit_temperature(
                        [p for p, _ in tracker.calibration],
                        [y for _, y in tracker.calibration]), 0.05, 20.0)
                    tracker._cal_cache_key = None
                temperatures[name] = tracker.temperature
            if len(self._calibration) >= min_samples:
                self._temperature_cal = _clip(fit_temperature(
                    [p for p, _ in self._calibration],
                    [y for _, y in self._calibration]), 0.05, 20.0)
            return {"members": temperatures,
                    "hybrid": self._temperature_cal,
                    "ensemble": self.ensemble.fit_calibration(min_samples)}

    def external_regret(self) -> float:
        """Loss cumulativa ibrida - loss del miglior membro ex-post."""
        if not self.total_feedback:
            return 0.0
        best = min(t.cum_loss for t in self._trackers.values())
        return self._cum_loss - best

    def calibration(self) -> dict:
        """Report di calibrazione ibrido + per membro."""
        out = {"temperature": self._temperature_cal,
               "members": {name: t.calibration_summary()
                           for name, t in self._trackers.items()}}
        if self._calibration:
            probs = [sigmoid(p / self._temperature_cal)
                     for p, _ in self._calibration]
            report = calibration_report(
                probs, [y for _, y in self._calibration])
            out.update({"n": report["n"], "ece": report["ece"],
                        "mce": report["mce"], "brier": report["brier"],
                        "log_loss": report["log_loss"]})
        else:
            out.update({"n": 0, "ece": None, "mce": None,
                        "brier": None, "log_loss": None})
        return out

    # -- spiegabilita e statistiche -----------------------------------------
    def explain(self, state: str = "", features=None) -> dict:
        """Breakdown completo: pesi, componenti, calibrazione, motivi."""
        with self._lock:
            state = self._effective_state(state, features)
            predictions = self.member_predictions(state, features)
            raw = self.raw_member_predictions(state, features)
            rows = self._weight_rows(state, predictions)
            mean, variance = self._combine(predictions, rows)
            std = math.sqrt(variance)
            members = []
            for row in rows:
                name = row["name"]
                extra = {}
                member = self.members[name]
                if name == "dqn" and hasattr(member, "adjustment"):
                    extra = {"adjustment": member.adjustment(
                                 _features_list(features)),
                             "q_values": member.q_values(
                                 _features_list(features)),
                             "epsilon": getattr(member, "epsilon", None)}
                elif name == "ppo":
                    extra = {"raw_adjustment": raw[name],
                             "std_azione": getattr(member, "std", None)}
                elif name == "tabular":
                    extra = {"q_contesto": getattr(member, "q", {})
                             .get(state, 0.0),
                             "visite_contesto": getattr(member, "counts", {})
                             .get(state, 0)}
                members.append({
                    **row, "prediction": predictions[name],
                    "raw_prediction": raw[name],
                    "contribution": row["weight"] * predictions[name],
                    "beta_mean": self._trackers[name].beta.mean,
                    "mean_error": (self._trackers[name].error.mean
                                   if self._trackers[name].pulls else None),
                    "last_error": self._trackers[name].last_error,
                    **extra})
            members.sort(key=lambda r: r["weight"], reverse=True)
            weights = [r["weight"] for r in rows]
            reasons = []
            if members:
                top = members[0]
                reasons.append(
                    f"membro dominante: {top['name']} "
                    f"(peso {top['weight']:.2f}, RMSE {top['rmse']:.3f}, "
                    f"ECE {top['ece']:.3f}, predizione "
                    f"{top['prediction']:+.3f})")
            reasons.append(
                "membri concordi" if std < 0.1 else
                "disaccordo moderato tra membri" if std < 0.35 else
                "forte disaccordo tra membri: confidenza ridotta")
            worst_cal = max(members, key=lambda r: r["ece"], default=None)
            if worst_cal and worst_cal["calibration_n"] >= 10 \
                    and worst_cal["ece"] > 0.15:
                reasons.append(
                    f"{worst_cal['name']} miscalibrato "
                    f"(ECE {worst_cal['ece']:.3f}, temperatura "
                    f"{worst_cal['temperature']:.2f}): peso penalizzato")
            for name, reason in self.unavailable.items():
                reasons.append(f"{name} non disponibile: {reason}")
            return {
                "state": state, "context_group": _context_group(state),
                "prediction": mean, "bonus": 0.20 * math.tanh(mean),
                "confidence": self.confidence(state, features),
                "disagreement_std": std, "disagreement_var": variance,
                "weight_entropy": entropy(weights),
                "effective_members": 1.0 / sum(w * w for w in weights),
                "members": members,
                "unavailable": dict(self.unavailable),
                "disabled": list(self.disabled),
                "fallback": self.fallback,
                "numpy": self.numpy_available,
                "feedback_totali": self.total_feedback,
                "external_regret": self.external_regret(),
                "ensemble": self.ensemble.explain(state, features),
                "reasons": reasons,
            }

    def explain_text(self, state: str = "", features=None) -> str:
        info = self.explain(state, features)
        lines = [f"predizione ibrida {info['prediction']:+.3f} "
                 f"(bonus {info['bonus']:+.3f}, confidenza "
                 f"{info['confidence']:.2f}, disaccordo "
                 f"{info['disagreement_std']:.3f}, membri effettivi "
                 f"{info['effective_members']:.2f})"]
        for row in info["members"]:
            lines.append(
                f"  {row['name']}: peso {row['weight']:.2f} "
                f"(hedge {row['hedge_weight']:.2f}), predizione "
                f"{row['prediction']:+.3f}, contributo "
                f"{row['contribution']:+.3f}, RMSE {row['rmse']:.3f}, "
                f"ECE {row['ece']:.3f} su {row['pulls']} feedback")
        lines.extend(f"  - {r}" for r in info["reasons"])
        return "\n".join(lines)

    def stats(self) -> dict:
        with self._lock:
            member_stats = {}
            for name, member in self.members.items():
                tracker = self._trackers[name]
                entry = {"kind": self.kinds[name],
                         "pulls": tracker.pulls,
                         "cum_loss": tracker.cum_loss,
                         "rmse": (math.sqrt(tracker.loss.mean)
                                  if tracker.pulls else None),
                         "ema_rmse": (math.sqrt(tracker.ema_loss)
                                      if tracker.ema_loss is not None
                                      else None),
                         "mean_error": (tracker.error.mean
                                        if tracker.pulls else None),
                         "beta_mean": tracker.beta.mean,
                         "calibration": tracker.calibration_summary(),
                         "last_error": tracker.last_error}
                if hasattr(member, "stats"):
                    try:
                        entry["agent"] = member.stats()
                    except Exception as exc:
                        entry["agent_error"] = str(exc)
                member_stats[name] = entry
            return {
                "motore": self.engine, "engine": self.engine,
                "profilo": self.profile, "seed": self.seed,
                "numpy": self.numpy_available, "fallback": self.fallback,
                "membri_attivi": list(self.members),
                "unavailable": dict(self.unavailable),
                "disabled": list(self.disabled),
                "feedback_totali": self.total_feedback,
                "reward_media": (round(self.reward_sum
                                       / self.total_feedback, 3)
                                 if self.total_feedback else 0.0),
                "eventi": dict(self.events),
                "weights": self.weights(),
                "members": member_stats,
                "external_regret": self.external_regret(),
                "average_external_regret": (
                    self.external_regret() / self.total_feedback
                    if self.total_feedback else 0.0),
                "calibration": self.calibration(),
                "contexts_seen": len(self._context_counts),
                "context_groups_seen": len(self._context_stats),
                "ensemble": self.ensemble.stats(),
                "config": dict(self.config),
                "priors": dict(self.priors),
                "stato": str(self.state_path),
            }

    def score_candidates(self, candidates, *,
                         exploration_coef: float = 0.05) -> list[dict]:
        """Ordina candidati {id, state, features} per predizione + UCB contesto."""
        with self._lock:
            total = max(1, self.total_feedback)
            rows = []
            for cand in candidates:
                state = self._effective_state(cand.get("state", ""),
                                              cand.get("features"))
                features = cand.get("features")
                prediction = self.predict(state, features)
                n_ctx = self._context_counts.get(state, 0)
                bonus = exploration_coef * math.sqrt(
                    math.log(1 + total) / (1 + n_ctx))
                rows.append({
                    "id": cand.get("id", state), "state": state,
                    "score": prediction + bonus,
                    "prediction": prediction,
                    "exploration_bonus": bonus,
                    "confidence": self.confidence(state, features),
                    "weights": self.weights(state, features),
                    "explanation": self.explain(state, features),
                })
            rows.sort(key=lambda r: r["score"], reverse=True)
            return rows

    def reset_meta(self) -> dict:
        """Azzera meta-controller/ensemble/tracker (membri intatti)."""
        with self._lock:
            capacity = self.config["calibration_capacity"]
            self._trackers = {name: _MemberTracker(
                calibration=deque(maxlen=capacity))
                for name in self.members}
            self._context_stats, self._context_counts = {}, {}
            self._reward_stats = WelfordStats()
            self._calibration = deque(maxlen=capacity)
            self._temperature_cal = 1.0
            self.total_feedback = 0
            self.reward_sum = 0.0
            self.events = {}
            self._cum_loss = 0.0
            self.ensemble = self._new_ensemble()
            return {"reset": True,
                    "saved": self.save() if self.autosave else False}


    # -- persistenza JSON con checksum --------------------------------------
    def _member_payloads(self) -> dict:
        payloads = {}
        for name, member in self.members.items():
            kind = self.kinds[name]
            if kind == "tabular" and hasattr(member, "_state_payload"):
                payloads[name] = member._state_payload()
            elif kind in ("dqn", "ppo") and hasattr(member, "_payload"):
                payloads[name] = member._payload()
        return payloads

    def _rng_states(self) -> dict:
        states = {}
        for name, member in self.members.items():
            rng = getattr(member, "rng", None)
            bit_generator = getattr(rng, "bit_generator", None)
            if bit_generator is not None:
                try:
                    states[name] = bit_generator.state
                except Exception:
                    pass
        return states

    def _payload(self) -> dict:
        rng_state = self.rng.getstate()
        return {
            "version": HYBRID_VERSION, "engine": self.engine,
            "profile": self.profile, "seed": self.seed,
            "config": dict(self.config), "priors": dict(self.priors),
            "members": list(self.members),
            "unavailable": dict(self.unavailable),
            "total_feedback": self.total_feedback,
            "reward_sum": self.reward_sum, "events": dict(self.events),
            "cum_loss": self._cum_loss,
            "reward_stats": self._reward_stats.to_dict(),
            "temperature_cal": self._temperature_cal,
            "calibration": [list(p) for p in self._calibration],
            "trackers": {n: t.to_dict()
                         for n, t in self._trackers.items()},
            "context_stats": self._context_stats,
            "context_counts": self._context_counts,
            "ensemble": self.ensemble.to_dict(),
            "member_payloads": self._member_payloads(),
            "member_rng_states": self._rng_states(),
            "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
        }

    def _restore_tabular(self, payload: dict) -> None:
        bandit = self.members["tabular"]
        bandit.q = {str(k): float(v) for k, v in payload.get("q", {}).items()}
        bandit.counts = {str(k): int(v)
                         for k, v in payload.get("counts", {}).items()}
        bandit.weights = {n: float(payload.get("weights", {}).get(n, 0.0))
                          for n in FEATURE_NAMES}
        bandit.total_feedback = int(payload.get("total_feedback", 0))
        bandit.reward_sum = float(payload.get("reward_sum", 0.0))
        bandit.epsilon = float(payload.get("epsilon", bandit.epsilon))
        bandit.events = {str(k): int(v)
                         for k, v in payload.get("events", {}).items()}
        bandit.intensity = float(payload.get("intensity", 1.0))
        bandit.blocked_channels = {str(c).lower() for c in
                                   payload.get("blocked_channels", [])}
        bandit.favorite_channels = {str(c).lower() for c in
                                    payload.get("favorite_channels", [])}
        bandit.replay = deque(
            (Experience.from_dict(e) for e in payload.get("replay", [])),
            maxlen=bandit.replay.maxlen)
        bandit.save()

    def _apply_payload(self, payload: dict,
                       restore_members: bool = False) -> dict:
        if not isinstance(payload, dict) \
                or payload.get("engine") not in (None, self.engine):
            raise ValueError("stato non dell'agente ibrido")
        if int(payload.get("version", HYBRID_VERSION)) > HYBRID_VERSION:
            raise ValueError("versione stato ibrido non supportata")
        for key, value in payload.get("config", {}).items():
            if key in self.config:
                self.config[key] = value
        for name, value in payload.get("priors", {}).items():
            if name in self.priors and _finite(value) > 0:
                self.priors[name] = _finite(value)
        capacity = self.config["calibration_capacity"]
        for name, raw in payload.get("trackers", {}).items():
            if name in self._trackers:
                self._trackers[name] = _MemberTracker.from_dict(raw, capacity)
        self._context_stats = {
            str(group): {str(name): {
                "n": int(row.get("n", 0)),
                "cum_loss": _finite(row.get("cum_loss")),
                "ema_loss": (None if row.get("ema_loss") is None
                             else _finite(row["ema_loss"]))}
                for name, row in rows.items() if name in self.members}
            for group, rows in payload.get("context_stats", {}).items()}
        self._context_counts = {str(k): int(v) for k, v in
                                payload.get("context_counts", {}).items()}
        self._reward_stats = WelfordStats.from_dict(
            payload.get("reward_stats", {}))
        self._calibration = deque(maxlen=capacity)
        for pred, outcome in payload.get("calibration", []):
            self._calibration.append((_finite(pred), int(outcome)))
        self._temperature_cal = _clip(
            _finite(payload.get("temperature_cal"), 1.0), 0.05, 20.0)
        self.total_feedback = int(payload.get("total_feedback", 0))
        self.reward_sum = float(payload.get("reward_sum", 0.0))
        self.events = {str(k): int(v)
                       for k, v in payload.get("events", {}).items()}
        self._cum_loss = _finite(payload.get("cum_loss"))
        if payload.get("ensemble"):
            adapters = {name: _MemberAdapter(self, name)
                        for name in self.members}
            self.ensemble = EnsembleRL.from_dict(adapters,
                                                 payload["ensemble"])
        rng_state = payload.get("rng_state")
        if rng_state:
            self.rng.setstate((int(rng_state[0]), tuple(rng_state[1]),
                               rng_state[2]))
        restored, skipped = [], []
        if restore_members:
            for name, member_payload in \
                    payload.get("member_payloads", {}).items():
                if name not in self.members:
                    skipped.append(name)
                    continue
                member = self.members[name]
                if self.kinds[name] == "tabular":
                    self._restore_tabular(member_payload)
                elif hasattr(member, "_apply_payload"):
                    member._apply_payload(member_payload)
                    member.save()
                else:
                    skipped.append(name)
                    continue
                restored.append(name)
            for name, state in payload.get("member_rng_states", {}).items():
                rng = getattr(self.members.get(name), "rng", None)
                if rng is not None and hasattr(rng, "bit_generator"):
                    try:
                        rng.bit_generator.state = state
                    except Exception:
                        skipped.append(f"{name}:rng")
        return {"restored_members": restored, "skipped_members": skipped}

    def _export_doc(self) -> dict:
        payload = self._payload()
        return {"format": "vtool-hybrid-export",
                "exported_at": time.time(), "engine": self.engine,
                "profile": self.profile, "state": payload,
                "checksum": _checksum(payload)}

    def save(self, path=None) -> bool:
        """Salva lo stato ibrido (atomico, best-effort come rl/drl)."""
        with self._lock:
            dest = Path(path) if path else self.state_path
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(self._export_doc(),
                                          ensure_ascii=False),
                               encoding="utf-8")
                os.replace(tmp, dest)
                return True
            except OSError:
                return False

    def load(self, path=None) -> bool:
        """Carica il meta-stato salvato; False se assente/corrotto.

        I membri NON vengono ripristinati qui: caricano gia i loro file
        in costruzione. Per un ripristino completo usare import_state.
        """
        with self._lock:
            source = Path(path) if path else self.state_path
            try:
                doc = json.loads(source.read_text(encoding="utf-8"))
                payload = doc.get("state", doc)
                if doc.get("checksum") != _checksum(payload):
                    return False
                self._apply_payload(payload, restore_members=False)
                return True
            except (OSError, ValueError, KeyError, TypeError,
                    AttributeError):
                return False

    def export_state(self, path) -> dict:
        """Esporta stato completo (meta + membri) con checksum SHA-256."""
        with self._lock:
            doc = self._export_doc()
            dest = Path(path)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(doc, ensure_ascii=False, indent=1),
                            encoding="utf-8")
            return {"path": str(dest), "profile": self.profile,
                    "engine": self.engine, "checksum": doc["checksum"],
                    "feedback": self.total_feedback,
                    "members": list(self.members),
                    "unavailable": dict(self.unavailable)}

    def import_state(self, path, restore_members: bool = True) -> dict:
        """Importa un export validando checksum; poi salva nel profilo."""
        with self._lock:
            doc = json.loads(Path(path).read_text(encoding="utf-8"))
            if not isinstance(doc, dict):
                raise ValueError("file di stato non valido")
            payload = doc.get("state", doc)
            if "checksum" in doc and doc["checksum"] != _checksum(payload):
                raise ValueError("checksum non valido: file corrotto "
                                 "o modificato")
            result = self._apply_payload(
                payload, restore_members=restore_members)
            self.save()
            return {"profile": self.profile, "engine": self.engine,
                    "feedback": self.total_feedback, **result}


def make_hybrid_agent(profile: str = "default", seed: int = 42,
                      **kwargs) -> HybridAgent:
    """Factory: agente ibrido DQN+PPO+tabulare+ensemble per un profilo."""
    return HybridAgent(profile=profile, seed=seed, **kwargs)
