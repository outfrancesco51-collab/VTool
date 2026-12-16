"""Ensemble RL, meta-learning e spiegabilita per VTool (solo stdlib).

Strato *sopra* gli agenti esistenti, senza modificarli: ogni membro e
un callable ``(state, features) -> float``, un oggetto con
``predict(state, features)`` (``ContextualBandit``, agenti DRL) o con
``predict_features(features)``. L'ensemble espone la stessa interfaccia
del bandit (``predict`` / ``bonus`` / ``update``), quindi puo sostituirlo
nello scoring, e con ``propagate=True`` inoltra il feedback ai membri
che sanno imparare.

Matematica implementata (offline, deterministica a parita di seed):

- **Pesi ensemble**: Hedge / multiplicative weights sui log-pesi
  (``w_i ~ exp(-eta * loss_i)``), in alternativa Thompson sampling su
  posteriori Beta per membro, UCB1 sulla loss media, softmax sulla
  loss con temperatura, o greedy. Disaccordo = varianza pesata delle
  predizioni; membri effettivi ``1 / sum(w^2)``; entropia dei pesi.
- **Thompson / UCB per bracci** (contesti candidati): posteriori
  Beta(alpha, beta), bonus ``c * sqrt(ln t / n)``, scelta greedy /
  UCB / Thompson / softmax(temperatura).
- **Welford** online (media/varianza numericamente stabili, merge di
  Chan et al.) per loss dei membri, reward dei bracci, normalizzazione.
- **Reward shaping**: potential-based ``F = gamma*Phi(s') - Phi(s)``
  (invarianza della policy ottima, Ng et al. 1999), bonus di novita
  ``c / sqrt(1 + n)``, trasformazioni a rendimenti decrescenti,
  normalizzazione z-score Welford con clipping, tutto con breakdown.
- **Meta-learning del learning rate per contesto** (stile IDBD,
  Sutton 1992): log-lr per contesto aggiornato dall'hypergradient
  ``beta += theta * e * h`` con trace ``h``; shrinkage gerarchico
  globale -> piattaforma -> match -> contesto completo, cosi un
  contesto nuovo eredita un lr sensato invece di ripartire da zero.
- **Calibrazione**: ECE/MCE, Brier, log-loss, reliability bins,
  temperature scaling (fit deterministico via golden-section sul NLL)
  e regressione isotonica (PAVA). La confidenza ensemble usa
  l'approssimazione probit ``sigmoid(mu / sqrt(1 + pi*var/8))``:
  piu i membri dissentono, piu la probabilita torna verso 0.5.
- **Regret**: regret esterno vs miglior membro in hindsight,
  pseudo-regret, regret cumulativo vs ottimo noto, bound UCB
  ``sum_a 8 ln t / Delta_a`` (Auer et al. 2002, forma semplificata).

Nessuna rete, nessun file scritto di default: la persistenza e
esplicita (``to_dict``/``from_dict``, ``save``/``load`` JSON) e
serializza solo lo stato meta, non i membri.
"""
from __future__ import annotations

import json
import math
import random
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

from .rl import shaped_reward as _bandit_shaped_reward

__all__ = [
    "WelfordStats", "softmax", "log_softmax", "entropy", "sigmoid",
    "BetaPosterior", "ucb_bonus", "ucb_score",
    "potential_based_shaping", "novelty_bonus", "diminishing_reward",
    "potential_from_features", "RewardShaper", "ShapedReward",
    "brier_score", "log_loss", "expected_calibration_error",
    "calibration_report", "fit_temperature", "IsotonicCalibrator",
    "cumulative_regret", "pseudo_regret", "ucb_regret_bound",
    "RegretTracker", "MetaLRAdapter", "EnsembleRL", "wrap_bandit",
]

_EPS = 1e-12


def _finite(value, default=0.0):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _clip(v, lo, hi):
    return lo if v < lo else hi if v > hi else v


def sigmoid(x: float) -> float:
    """Sigmoide numericamente stabile."""
    x = _finite(x)
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x)) if x < 745 else 1.0
    e = math.exp(x) if x > -745 else 0.0
    return e / (1.0 + e)


def softmax(values, temperature: float = 1.0) -> list[float]:
    """Softmax con temperatura: T->0 argmax, T->inf uniforme.

    Invariante per shift (sottrae il max prima dell'esponenziale).
    """
    vals = [_finite(v) for v in values]
    if not vals:
        return []
    tau = max(_finite(temperature, 1.0), _EPS)
    scaled = [v / tau for v in vals]
    top = max(scaled)
    exps = [math.exp(s - top) for s in scaled]
    total = sum(exps)
    return [e / total for e in exps]


def log_softmax(values, temperature: float = 1.0) -> list[float]:
    vals = [_finite(v) for v in values]
    if not vals:
        return []
    tau = max(_finite(temperature, 1.0), _EPS)
    scaled = [v / tau for v in vals]
    top = max(scaled)
    log_z = top + math.log(sum(math.exp(s - top) for s in scaled))
    return [s - log_z for s in scaled]


def entropy(probabilities) -> float:
    """Entropia di Shannon in nat: 0 deterministica, ln(k) uniforme."""
    return -sum(p * math.log(p) for p in probabilities if p > 0)


# ----------------------------------------------------------------------
# Statistiche online: Welford + merge parallelo di Chan
# ----------------------------------------------------------------------
@dataclass
class WelfordStats:
    """Media/varianza online in O(1) memoria, stabile numericamente.

    Aggiornamento: ``delta = x - mean; mean += delta/n;
    M2 += delta * (x - mean)``. Niente somma di quadrati grezza,
    che perde precisione quando media >> deviazione standard.
    """
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, x: float) -> float:
        x = _finite(x)
        self.n += 1
        delta = x - self.mean
        self.mean += delta / self.n
        self.m2 += delta * (x - self.mean)
        return self.mean

    @property
    def variance(self) -> float:
        """Varianza di popolazione M2/n."""
        return self.m2 / self.n if self.n else 0.0

    @property
    def sample_variance(self) -> float:
        return self.m2 / (self.n - 1) if self.n > 1 else 0.0

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)

    @property
    def sem(self) -> float:
        """Errore standard della media: std / sqrt(n)."""
        return self.std / math.sqrt(self.n) if self.n else 0.0

    def ci95(self) -> tuple[float, float]:
        half = 1.96 * self.sem
        return (self.mean - half, self.mean + half)

    def zscore(self, x: float) -> float:
        if self.n < 2 or self.std <= _EPS:
            return 0.0
        return (_finite(x) - self.mean) / self.std

    def merge(self, other: "WelfordStats") -> "WelfordStats":
        """Merge esatto di due accumulatori (Chan et al. 1979)."""
        if other.n == 0:
            return WelfordStats(self.n, self.mean, self.m2)
        if self.n == 0:
            return WelfordStats(other.n, other.mean, other.m2)
        n = self.n + other.n
        delta = other.mean - self.mean
        mean = self.mean + delta * other.n / n
        m2 = self.m2 + other.m2 + delta * delta * self.n * other.n / n
        return WelfordStats(n, mean, m2)

    def to_dict(self) -> dict:
        return {"n": self.n, "mean": self.mean, "m2": self.m2}

    @classmethod
    def from_dict(cls, data: dict) -> "WelfordStats":
        return cls(int(data.get("n", 0)), _finite(data.get("mean")),
                   max(0.0, _finite(data.get("m2"))))


# ----------------------------------------------------------------------
# Thompson sampling (Beta) e UCB1
# ----------------------------------------------------------------------
@dataclass
class BetaPosterior:
    """Posteriori Beta(alpha, beta) sulla probabilita di reward > 0.

    Prior uniforme Beta(1,1). Update frazionario: un reward r viene
    mappato in p in [0,1] (vedi ``reward_to_prob``) e contribuisce
    ``alpha += w*p``, ``beta += w*(1-p)`` con peso w = |r| limitato:
    un feedback forte (favorite/perfect) pesa piu di un open.
    """
    alpha: float = 1.0
    beta: float = 1.0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def variance(self) -> float:
        a, b = self.alpha, self.beta
        return a * b / ((a + b) ** 2 * (a + b + 1.0))

    @property
    def std(self) -> float:
        return math.sqrt(self.variance)

    @property
    def effective_n(self) -> float:
        return self.alpha + self.beta - 2.0

    @staticmethod
    def reward_to_prob(reward: float) -> float:
        """Reward in [-3, 3] (scala rl.py) -> p in (0, 1) via sigmoide."""
        return sigmoid(_clip(_finite(reward), -3.0, 3.0))

    def update(self, reward: float, weight: float | None = None) -> None:
        r = _finite(reward)
        w = _clip(abs(r), 0.1, 2.0) if weight is None else max(0.0, weight)
        p = self.reward_to_prob(r)
        self.alpha += w * p
        self.beta += w * (1.0 - p)

    def sample(self, rng: random.Random) -> float:
        return rng.betavariate(self.alpha, self.beta)

    def ci95(self) -> tuple[float, float]:
        half = 1.96 * self.std
        return (_clip(self.mean - half, 0.0, 1.0),
                _clip(self.mean + half, 0.0, 1.0))

    def to_dict(self) -> dict:
        return {"alpha": self.alpha, "beta": self.beta}

    @classmethod
    def from_dict(cls, data: dict) -> "BetaPosterior":
        return cls(max(_EPS, _finite(data.get("alpha"), 1.0)),
                   max(_EPS, _finite(data.get("beta"), 1.0)))


def ucb_bonus(pulls: int, total_pulls: int, c: float = math.sqrt(2.0)) -> float:
    """Bonus di esplorazione UCB1: c * sqrt(ln(t) / n); inf se n=0."""
    if pulls <= 0:
        return math.inf
    if total_pulls <= 1:
        return 0.0
    return c * math.sqrt(math.log(total_pulls) / pulls)


def ucb_score(mean: float, pulls: int, total_pulls: int,
              c: float = math.sqrt(2.0)) -> float:
    bonus = ucb_bonus(pulls, total_pulls, c)
    return math.inf if math.isinf(bonus) else _finite(mean) + bonus


# ----------------------------------------------------------------------
# Reward shaping spiegabile
# ----------------------------------------------------------------------
def potential_based_shaping(phi: float, phi_next: float,
                            gamma: float = 0.99) -> float:
    """F = gamma*Phi(s') - Phi(s): non cambia la policy ottima."""
    return _finite(gamma) * _finite(phi_next) - _finite(phi)


def novelty_bonus(count: int, coef: float = 0.1) -> float:
    """Bonus di esplorazione intrinseco c / sqrt(1 + n)."""
    return _finite(coef) / math.sqrt(1 + max(0, int(count)))


def diminishing_reward(reward: float, mode: str = "identity") -> float:
    """Trasformazioni monotone a rendimenti decrescenti (segno preservato)."""
    r = _finite(reward)
    if mode == "identity":
        return r
    if mode == "tanh":
        return math.tanh(r)
    if mode == "log1p":
        return math.copysign(math.log1p(abs(r)), r)
    if mode == "sqrt":
        return math.copysign(math.sqrt(abs(r)), r)
    raise ValueError(f"trasformazione reward sconosciuta: {mode!r}")


def potential_from_features(features) -> float:
    """Potenziale Phi(s) in (-1, 1) dalle feature normalizzate [0,1].

    Media pesata (testo/canale contano di piu, bias escluso) centrata
    su 0.5 e compressa con tanh: contesti promettenti hanno Phi > 0.
    """
    values = (features.as_list() if hasattr(features, "as_list")
              else list(features or []))
    weights = (0.30, 0.20, 0.10, 0.10, 0.10, 0.15, 0.05)
    total, wsum = 0.0, 0.0
    for w, v in zip(weights, values):
        total += w * _clip(_finite(v), 0.0, 1.0)
        wsum += w
    if not wsum:
        return 0.0
    return math.tanh(2.0 * (total / wsum - 0.5))


@dataclass
class ShapedReward:
    total: float
    components: dict

    def __float__(self) -> float:
        return self.total


@dataclass
class RewardShaper:
    """Pipeline di shaping con breakdown per componente (spiegabile).

    Ordine: trasformazione a rendimenti decrescenti -> potential-based
    -> novita -> normalizzazione z-score Welford opzionale -> clip.
    La normalizzazione usa le statistiche *prima* dell'update, cosi il
    reward corrente non si auto-normalizza.
    """
    gamma: float = 0.99
    novelty_coef: float = 0.0
    transform: str = "identity"
    normalize: bool = False
    clip: float = 3.0
    stats: WelfordStats = field(default_factory=WelfordStats)

    def shape(self, reward: float, *, features=None, next_features=None,
              phi: float | None = None, phi_next: float | None = None,
              context_count: int = 0, update_stats: bool = True) -> ShapedReward:
        base = _finite(reward)
        transformed = diminishing_reward(base, self.transform)
        p = potential_from_features(features) if phi is None else _finite(phi)
        if phi_next is None and next_features is not None:
            phi_next = potential_from_features(next_features)
        potential = (potential_based_shaping(p, phi_next, self.gamma)
                     if phi_next is not None else 0.0)
        novelty = novelty_bonus(context_count, self.novelty_coef)
        raw = transformed + potential + novelty
        normalized = raw
        if self.normalize and self.stats.n >= 2 and self.stats.std > _EPS:
            normalized = _clip(self.stats.zscore(raw), -3.0, 3.0)
        if update_stats:
            self.stats.update(raw)
        total = _clip(normalized, -abs(self.clip), abs(self.clip))
        return ShapedReward(total, {
            "base": base, "transformed": transformed,
            "potential": potential, "novelty": novelty,
            "raw": raw, "normalized": normalized, "total": total,
            "phi": p, "phi_next": phi_next,
        })

    def to_dict(self) -> dict:
        return {"gamma": self.gamma, "novelty_coef": self.novelty_coef,
                "transform": self.transform, "normalize": self.normalize,
                "clip": self.clip, "stats": self.stats.to_dict()}

    @classmethod
    def from_dict(cls, data: dict) -> "RewardShaper":
        return cls(gamma=_finite(data.get("gamma"), 0.99),
                   novelty_coef=_finite(data.get("novelty_coef")),
                   transform=str(data.get("transform", "identity")),
                   normalize=bool(data.get("normalize", False)),
                   clip=_finite(data.get("clip"), 3.0),
                   stats=WelfordStats.from_dict(data.get("stats", {})))


# ----------------------------------------------------------------------
# Calibrazione: ECE / Brier / log-loss / temperature / isotonica
# ----------------------------------------------------------------------
def _paired(probabilities, outcomes):
    pairs = [(_clip(_finite(p), 0.0, 1.0), 1.0 if o else 0.0)
             for p, o in zip(probabilities, outcomes)]
    if not pairs:
        raise ValueError("servono almeno una probabilita e un esito")
    return pairs


def brier_score(probabilities, outcomes) -> float:
    """MSE probabilistico mean((p - y)^2): 0 perfetto, 0.25 = p=0.5."""
    pairs = _paired(probabilities, outcomes)
    return sum((p - y) ** 2 for p, y in pairs) / len(pairs)


def log_loss(probabilities, outcomes, eps: float = 1e-15) -> float:
    pairs = _paired(probabilities, outcomes)
    return -sum(y * math.log(max(p, eps))
                + (1 - y) * math.log(max(1 - p, eps))
                for p, y in pairs) / len(pairs)


def _reliability_bins(pairs, bins: int):
    buckets = [[] for _ in range(bins)]
    for p, y in pairs:
        buckets[min(bins - 1, int(p * bins))].append((p, y))
    out = []
    for i, bucket in enumerate(buckets):
        if not bucket:
            continue
        out.append({
            "bin": i, "range": (i / bins, (i + 1) / bins),
            "count": len(bucket),
            "mean_predicted": sum(p for p, _ in bucket) / len(bucket),
            "observed_rate": sum(y for _, y in bucket) / len(bucket),
        })
    return out


def expected_calibration_error(probabilities, outcomes,
                               bins: int = 10) -> float:
    """ECE: media pesata |probabilita media - frequenza osservata| per bin."""
    pairs = _paired(probabilities, outcomes)
    return sum(b["count"] / len(pairs)
               * abs(b["mean_predicted"] - b["observed_rate"])
               for b in _reliability_bins(pairs, max(1, bins)))


def calibration_report(probabilities, outcomes, bins: int = 10) -> dict:
    pairs = _paired(probabilities, outcomes)
    reliability = _reliability_bins(pairs, max(1, bins))
    gaps = [abs(b["mean_predicted"] - b["observed_rate"])
            for b in reliability]
    base_rate = sum(y for _, y in pairs) / len(pairs)
    return {
        "n": len(pairs), "base_rate": base_rate,
        "ece": sum(b["count"] / len(pairs) * g
                   for b, g in zip(reliability, gaps)),
        "mce": max(gaps, default=0.0),
        "brier": brier_score(probabilities, outcomes),
        # Brier skill vs previsione costante = base rate (>0: meglio).
        "brier_skill": (1.0 - brier_score(probabilities, outcomes)
                        / (base_rate * (1 - base_rate))
                        if 0 < base_rate < 1 else 0.0),
        "log_loss": log_loss(probabilities, outcomes),
        "bins": reliability,
    }


def fit_temperature(logits, outcomes, lo: float = 0.05, hi: float = 20.0,
                    iterations: int = 80) -> float:
    """Temperature scaling: T che minimizza il NLL di sigmoid(logit/T).

    Golden-section search deterministica (NLL convessa in 1/T, quasi
    ovunque unimodale in T). T > 1: modello overconfident da ammorbidire.
    """
    pairs = [(_finite(z), 1.0 if y else 0.0)
             for z, y in zip(logits, outcomes)]
    if not pairs:
        raise ValueError("servono logit ed esiti per fittare la temperatura")

    def nll(t):
        return log_loss([sigmoid(z / t) for z, _ in pairs],
                        [y for _, y in pairs])

    inv_phi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = max(_EPS, lo), max(hi, lo + _EPS)
    c, d = b - inv_phi * (b - a), a + inv_phi * (b - a)
    fc, fd = nll(c), nll(d)
    for _ in range(iterations):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv_phi * (b - a)
            fc = nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + inv_phi * (b - a)
            fd = nll(d)
    return (a + b) / 2.0


class IsotonicCalibrator:
    """Regressione isotonica (PAVA): mappa score -> probabilita monotona."""

    def __init__(self):
        self.thresholds: list[float] = []   # bordo destro di ogni blocco
        self.values: list[float] = []       # media del blocco

    def fit(self, scores, outcomes) -> "IsotonicCalibrator":
        pairs = sorted((_finite(s), 1.0 if y else 0.0)
                       for s, y in zip(scores, outcomes))
        if not pairs:
            raise ValueError("servono score ed esiti per l'isotonica")
        blocks = []  # [somma_y, count, max_score]
        for score, y in pairs:
            blocks.append([y, 1, score])
            while (len(blocks) > 1 and blocks[-2][0] / blocks[-2][1]
                   > blocks[-1][0] / blocks[-1][1]):
                top = blocks.pop()
                blocks[-1][0] += top[0]
                blocks[-1][1] += top[1]
                blocks[-1][2] = top[2]
        self.thresholds = [b[2] for b in blocks]
        self.values = [b[0] / b[1] for b in blocks]
        return self

    def predict(self, score: float) -> float:
        if not self.values:
            return sigmoid(score)
        s = _finite(score)
        for threshold, value in zip(self.thresholds, self.values):
            if s <= threshold:
                return value
        return self.values[-1]

    def to_dict(self) -> dict:
        return {"thresholds": self.thresholds, "values": self.values}

    @classmethod
    def from_dict(cls, data: dict) -> "IsotonicCalibrator":
        obj = cls()
        obj.thresholds = [_finite(v) for v in data.get("thresholds", [])]
        obj.values = [_clip(_finite(v), 0.0, 1.0)
                      for v in data.get("values", [])]
        return obj


# ----------------------------------------------------------------------
# Regret
# ----------------------------------------------------------------------
def cumulative_regret(rewards, optimal_reward: float) -> list[float]:
    """Serie R_t = sum_{s<=t} (r* - r_s) contro ottimo per-round noto."""
    out, total = [], 0.0
    for r in rewards:
        total += _finite(optimal_reward) - _finite(r)
        out.append(total)
    return out


def pseudo_regret(means, pulls) -> float:
    """sum_a n_a * (mu* - mu_a): regret atteso dai conteggi di pull."""
    mus = [_finite(m) for m in means]
    if not mus:
        return 0.0
    best = max(mus)
    return sum(max(0, int(n)) * (best - mu)
               for mu, n in zip(mus, pulls))


def ucb_regret_bound(deltas, t: int) -> float:
    """Bound UCB1 semplificato sum_{a: Delta>0} 8 ln t / Delta_a."""
    if t <= 1:
        return 0.0
    return sum(8.0 * math.log(t) / d for d in
               (_finite(x) for x in deltas) if d > 0)


@dataclass
class RegretTracker:
    """Regret cumulativo/medio contro un ottimo dichiarato per round."""
    rounds: int = 0
    total_reward: float = 0.0
    total_optimal: float = 0.0
    reward_stats: WelfordStats = field(default_factory=WelfordStats)

    def update(self, reward: float, optimal: float) -> float:
        self.rounds += 1
        self.total_reward += _finite(reward)
        self.total_optimal += _finite(optimal)
        self.reward_stats.update(reward)
        return self.cumulative

    @property
    def cumulative(self) -> float:
        return self.total_optimal - self.total_reward

    @property
    def average(self) -> float:
        return self.cumulative / self.rounds if self.rounds else 0.0

    def summary(self) -> dict:
        return {"rounds": self.rounds, "cumulative_regret": self.cumulative,
                "average_regret": self.average,
                "mean_reward": self.reward_stats.mean,
                "reward_std": self.reward_stats.std}

    def to_dict(self) -> dict:
        return {"rounds": self.rounds, "total_reward": self.total_reward,
                "total_optimal": self.total_optimal,
                "reward_stats": self.reward_stats.to_dict()}

    @classmethod
    def from_dict(cls, data: dict) -> "RegretTracker":
        return cls(int(data.get("rounds", 0)),
                   _finite(data.get("total_reward")),
                   _finite(data.get("total_optimal")),
                   WelfordStats.from_dict(data.get("reward_stats", {})))


# ----------------------------------------------------------------------
# Meta-learning: learning rate per contesto (IDBD + shrinkage gerarchico)
# ----------------------------------------------------------------------
@dataclass
class _LRState:
    log_lr: float
    trace: float = 0.0
    n: int = 0
    errors: WelfordStats = field(default_factory=WelfordStats)


class MetaLRAdapter:
    """Learning rate adattivo per contesto, stile IDBD (Sutton 1992).

    Per ogni chiave di contesto: ``beta = log(lr)``, trace ``h``.
    A ogni errore ``e = reward - predizione`` (stesso segno =>
    stiamo sottocorreggendo, lr su; segno alterno => oscillazione,
    lr giu): ``beta += theta * e * h`` poi
    ``h = h * (1 - lr) + lr * e``, con beta clippato in
    ``[log(lr_min), log(lr_max)]``.

    Gerarchia delle chiavi da uno stato bucketize
    ``match|pop|dur|...|platform``: globale, piattaforma, match,
    contesto completo. Il lr effettivo e la media pesata dei log-lr
    con pesi ``n / (n + shrinkage)``: contesti visti poco ereditano
    dai livelli superiori invece di fidarsi di 1-2 campioni.
    """

    def __init__(self, base_lr: float = 0.25, theta: float = 0.05,
                 lr_min: float = 0.005, lr_max: float = 2.0,
                 shrinkage: float = 8.0):
        self.base_lr = _clip(_finite(base_lr, 0.25), _EPS, 10.0)
        self.theta = _finite(theta, 0.05)
        self.lr_min = max(_EPS, _finite(lr_min, 0.005))
        self.lr_max = max(self.lr_min, _finite(lr_max, 2.0))
        self.shrinkage = max(0.0, _finite(shrinkage, 8.0))
        self._states: dict[str, _LRState] = {}

    @staticmethod
    def context_keys(state: str) -> list[str]:
        parts = [p for p in str(state or "").split("|") if p]
        keys = ["*"]
        if parts:
            keys.append(f"platform:{parts[-1]}")
            keys.append(f"match:{parts[0]}")
            keys.append("ctx:" + "|".join(parts))
        return keys

    def _state(self, key: str) -> _LRState:
        if key not in self._states:
            self._states[key] = _LRState(math.log(self.base_lr))
        return self._states[key]

    def lr(self, state: str = "") -> float:
        """Lr effettivo per il contesto, con shrinkage gerarchico."""
        weighted, weights = 0.0, 0.0
        for depth, key in enumerate(self.context_keys(state)):
            st = self._states.get(key)
            if st is None or st.n == 0:
                continue
            # Livelli piu specifici pesano di piu a parita di n.
            w = (depth + 1) * st.n / (st.n + self.shrinkage)
            weighted += w * st.log_lr
            weights += w
        if not weights:
            return self.base_lr
        # Prior debole sul base_lr: mai fidarsi del tutto di pochi dati.
        prior_w = 0.25
        log_lr = (weighted + prior_w * math.log(self.base_lr)) \
            / (weights + prior_w)
        return _clip(math.exp(log_lr), self.lr_min, self.lr_max)

    def update(self, state: str, error: float) -> float:
        """Un passo IDBD su tutti i livelli; ritorna il nuovo lr."""
        e = _clip(_finite(error), -3.0, 3.0)
        lo, hi = math.log(self.lr_min), math.log(self.lr_max)
        for key in self.context_keys(state):
            st = self._state(key)
            st.log_lr = _clip(st.log_lr + self.theta * e * st.trace, lo, hi)
            lr = math.exp(st.log_lr)
            st.trace = st.trace * (1.0 - min(lr, 1.0)) + lr * e
            st.n += 1
            st.errors.update(e)
        return self.lr(state)

    def explain(self, state: str = "") -> dict:
        levels = []
        for key in self.context_keys(state):
            st = self._states.get(key)
            levels.append({
                "key": key, "n": st.n if st else 0,
                "lr": math.exp(st.log_lr) if st else self.base_lr,
                "mean_error": st.errors.mean if st else 0.0,
                "error_std": st.errors.std if st else 0.0,
            })
        return {"lr": self.lr(state), "base_lr": self.base_lr,
                "levels": levels}

    def to_dict(self) -> dict:
        return {"base_lr": self.base_lr, "theta": self.theta,
                "lr_min": self.lr_min, "lr_max": self.lr_max,
                "shrinkage": self.shrinkage,
                "states": {k: {"log_lr": s.log_lr, "trace": s.trace,
                               "n": s.n, "errors": s.errors.to_dict()}
                           for k, s in self._states.items()}}

    @classmethod
    def from_dict(cls, data: dict) -> "MetaLRAdapter":
        obj = cls(base_lr=_finite(data.get("base_lr"), 0.25),
                  theta=_finite(data.get("theta"), 0.05),
                  lr_min=_finite(data.get("lr_min"), 0.005),
                  lr_max=_finite(data.get("lr_max"), 2.0),
                  shrinkage=_finite(data.get("shrinkage"), 8.0))
        for key, raw in data.get("states", {}).items():
            obj._states[str(key)] = _LRState(
                _finite(raw.get("log_lr"), math.log(obj.base_lr)),
                _finite(raw.get("trace")), int(raw.get("n", 0)),
                WelfordStats.from_dict(raw.get("errors", {})))
        return obj


# ----------------------------------------------------------------------
# Ensemble
# ----------------------------------------------------------------------
@dataclass
class _MemberStats:
    pulls: int = 0
    loss: WelfordStats = field(default_factory=WelfordStats)    # (pred-r)^2
    error: WelfordStats = field(default_factory=WelfordStats)   # r - pred
    beta: BetaPosterior = field(default_factory=BetaPosterior)
    cum_loss: float = 0.0

    def to_dict(self) -> dict:
        return {"pulls": self.pulls, "loss": self.loss.to_dict(),
                "error": self.error.to_dict(), "beta": self.beta.to_dict(),
                "cum_loss": self.cum_loss}

    @classmethod
    def from_dict(cls, data: dict) -> "_MemberStats":
        return cls(int(data.get("pulls", 0)),
                   WelfordStats.from_dict(data.get("loss", {})),
                   WelfordStats.from_dict(data.get("error", {})),
                   BetaPosterior.from_dict(data.get("beta", {})),
                   _finite(data.get("cum_loss")))


@dataclass
class _ArmStats:
    pulls: int = 0
    reward: WelfordStats = field(default_factory=WelfordStats)
    beta: BetaPosterior = field(default_factory=BetaPosterior)

    def to_dict(self) -> dict:
        return {"pulls": self.pulls, "reward": self.reward.to_dict(),
                "beta": self.beta.to_dict()}

    @classmethod
    def from_dict(cls, data: dict) -> "_ArmStats":
        return cls(int(data.get("pulls", 0)),
                   WelfordStats.from_dict(data.get("reward", {})),
                   BetaPosterior.from_dict(data.get("beta", {})))


def _member_predict(member, state, features) -> float:
    """Predizione da callable / predict(state, f) / predict_features(f)."""
    predict = getattr(member, "predict", None)
    if callable(predict):
        return _finite(predict(state, features))
    predict_features = getattr(member, "predict_features", None)
    if callable(predict_features):
        return _finite(predict_features(features))
    if callable(member):
        return _finite(member(state, features))
    raise TypeError(f"membro ensemble non utilizzabile: {member!r}")


class EnsembleRL:
    """Ensemble di predittori RL con pesi appresi e spiegazioni.

    ``members``: dict nome -> predittore (vedi docstring modulo).
    ``mode``: come combinare i membri in ``predict``:
    ``hedge`` (default), ``thompson``, ``ucb``, ``softmax``, ``greedy``.
    ``hedge_eta``: tasso dei multiplicative weights; a ogni update
    viene scalato dal rapporto ``meta_lr / base_lr`` del contesto,
    cosi contesti stabili/prevedibili imparano i pesi piu in fretta.
    """

    MODES = ("hedge", "thompson", "ucb", "softmax", "greedy")

    def __init__(self, members: dict, *, mode: str = "hedge",
                 hedge_eta: float = 0.5, temperature: float = 0.25,
                 ucb_c: float = math.sqrt(2.0), seed: int = 42,
                 prior_weights: dict | None = None,
                 shaper: RewardShaper | None = None,
                 meta_lr: MetaLRAdapter | None = None,
                 calibration_capacity: int = 2000):
        if not members:
            raise ValueError("ensemble senza membri")
        if mode not in self.MODES:
            raise ValueError(f"mode sconosciuta: {mode!r} (usa {self.MODES})")
        self.members = dict(members)
        self.mode = mode
        self.hedge_eta = max(0.0, _finite(hedge_eta, 0.5))
        self.temperature = max(_EPS, _finite(temperature, 0.25))
        self.ucb_c = _finite(ucb_c, math.sqrt(2.0))
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        priors = prior_weights or {}
        self._log_weights = {
            name: math.log(max(_EPS, _finite(priors.get(name), 1.0)))
            for name in self.members}
        self._stats = {name: _MemberStats() for name in self.members}
        self._arms: dict[str, _ArmStats] = {}
        self._context_counts: dict[str, int] = {}
        self.shaper = shaper if shaper is not None else RewardShaper()
        self.meta = meta_lr if meta_lr is not None else MetaLRAdapter()
        self.regret = RegretTracker()
        self.total_feedback = 0
        self._ensemble_cum_loss = 0.0
        self._temperature_cal = 1.0
        self._calibration: deque = deque(maxlen=max(10, calibration_capacity))

    # -- pesi ----------------------------------------------------------
    def weights(self, mode: str | None = None) -> dict[str, float]:
        """Pesi correnti per la mode data (default: quella dell'ensemble)."""
        mode = mode or self.mode
        names = list(self.members)
        if mode == "hedge":
            probs = softmax([self._log_weights[n] for n in names])
        elif mode == "thompson":
            samples = [self._stats[n].beta.sample(self.rng) for n in names]
            total = sum(samples)
            probs = ([s / total for s in samples] if total > _EPS
                     else [1.0 / len(names)] * len(names))
        elif mode in ("ucb", "softmax", "greedy"):
            total_pulls = sum(self._stats[n].pulls for n in names)
            utilities = []
            for n in names:
                st = self._stats[n]
                if st.pulls == 0:
                    utilities.append(0.0)  # mai provato: neutro, non inf
                    continue
                utility = -math.sqrt(st.loss.mean)  # -RMSE
                if mode == "ucb":
                    utility += ucb_bonus(st.pulls, max(2, total_pulls),
                                         self.ucb_c) * 0.1
                utilities.append(utility)
            if mode == "greedy":
                best = max(range(len(names)), key=lambda i: utilities[i])
                probs = [1.0 if i == best else 0.0 for i in range(len(names))]
            else:
                probs = softmax(utilities, self.temperature)
        else:
            raise ValueError(f"mode sconosciuta: {mode!r}")
        return dict(zip(names, probs))

    # -- predizione e spiegabilita ------------------------------------
    def member_predictions(self, state: str = "", features=None) -> dict:
        return {name: _member_predict(m, state, features)
                for name, m in self.members.items()}

    def _combine(self, predictions: dict, weights: dict):
        mean = sum(weights[n] * predictions[n] for n in predictions)
        variance = sum(weights[n] * (predictions[n] - mean) ** 2
                       for n in predictions)
        return mean, variance

    def predict(self, state: str = "", features=None,
                mode: str | None = None) -> float:
        """Valore ensemble (stessa scala reward del bandit)."""
        predictions = self.member_predictions(state, features)
        mean, _ = self._combine(predictions, self.weights(mode))
        return mean

    def bonus(self, state: str = "", features=None) -> float:
        """Bonus di ranking in [-0.2, 0.2], compatibile col bandit."""
        return 0.20 * math.tanh(self.predict(state, features))

    def confidence(self, state: str = "", features=None,
                   mode: str | None = None) -> float:
        """P(reward > 0) calibrata, penalizzata dal disaccordo membri."""
        predictions = self.member_predictions(state, features)
        mean, variance = self._combine(predictions, self.weights(mode))
        logit = mean / self._temperature_cal
        return sigmoid(logit / math.sqrt(1.0 + math.pi * variance / 8.0))

    def explain(self, state: str = "", features=None,
                mode: str | None = None) -> dict:
        """Breakdown completo: chi contribuisce, quanto, perche fidarsi."""
        predictions = self.member_predictions(state, features)
        weights = self.weights(mode)
        mean, variance = self._combine(predictions, weights)
        total_pulls = sum(s.pulls for s in self._stats.values())
        rows = []
        for name in self.members:
            st = self._stats[name]
            rows.append({
                "name": name, "prediction": predictions[name],
                "weight": weights[name],
                "contribution": weights[name] * predictions[name],
                "pulls": st.pulls,
                "rmse": math.sqrt(st.loss.mean) if st.pulls else None,
                "mean_error": st.error.mean if st.pulls else None,
                "beta_mean": st.beta.mean, "beta_std": st.beta.std,
                "ucb_bonus": (ucb_bonus(st.pulls, total_pulls, self.ucb_c)
                              if st.pulls else None),
            })
        rows.sort(key=lambda r: abs(r["contribution"]), reverse=True)
        reasons = []
        if rows:
            top = rows[0]
            reasons.append(
                f"membro dominante: {top['name']} "
                f"(peso {top['weight']:.2f}, predizione "
                f"{top['prediction']:+.3f})")
        std = math.sqrt(variance)
        reasons.append(
            "membri concordi" if std < 0.1 else
            "disaccordo moderato tra membri" if std < 0.35 else
            "forte disaccordo tra membri: confidenza ridotta")
        meta = self.meta.explain(state)
        reasons.append(f"meta lr contesto: {meta['lr']:.3f} "
                       f"(base {meta['base_lr']:.3f})")
        return {
            "state": state, "mode": mode or self.mode,
            "prediction": mean, "bonus": 0.20 * math.tanh(mean),
            "confidence": sigmoid(
                (mean / self._temperature_cal)
                / math.sqrt(1.0 + math.pi * variance / 8.0)),
            "disagreement_std": std, "disagreement_var": variance,
            "weight_entropy": entropy(list(weights.values())),
            "effective_members": 1.0 / sum(w * w for w in weights.values()),
            "members": rows, "meta_lr": meta,
            "context_count": self._context_counts.get(state, 0),
            "novelty_bonus": novelty_bonus(
                self._context_counts.get(state, 0),
                self.shaper.novelty_coef),
            "reasons": reasons,
        }

    def explain_text(self, state: str = "", features=None,
                     mode: str | None = None) -> str:
        info = self.explain(state, features, mode)
        lines = [f"predizione {info['prediction']:+.3f} "
                 f"(bonus {info['bonus']:+.3f}, confidenza "
                 f"{info['confidence']:.2f}, disaccordo "
                 f"{info['disagreement_std']:.3f})"]
        for row in info["members"]:
            rmse = f"{row['rmse']:.3f}" if row["rmse"] is not None else "n/d"
            lines.append(f"  {row['name']}: peso {row['weight']:.2f}, "
                         f"predizione {row['prediction']:+.3f}, "
                         f"contributo {row['contribution']:+.3f}, "
                         f"RMSE {rmse} su {row['pulls']} feedback")
        lines.extend(f"  - {r}" for r in info["reasons"])
        return "\n".join(lines)

    # -- apprendimento --------------------------------------------------
    def update(self, state: str = "", reward: float | None = None, *,
               event: str = "feedback", features=None,
               next_features=None, watch_seconds=None, duration=None,
               optimal_reward: float | None = None,
               propagate: bool = False) -> dict:
        """Registra un feedback e aggiorna pesi/meta/calibrazione/regret.

        Le predizioni dei membri sono prese *prima* dell'eventuale
        propagazione, cosi loss e pesi Hedge misurano chi aveva ragione
        ex-ante. ``reward=None`` usa lo shaping eventi di ``rl.py``;
        poi la pipeline ``RewardShaper`` dell'ensemble. Con
        ``propagate=True`` inoltra ai membri con ``update`` (bandit) o
        ``update_features`` (DRL) lo stesso feedback.
        """
        base_reward = _bandit_shaped_reward(event, reward, watch_seconds,
                                            duration)
        shaped = self.shaper.shape(
            base_reward, features=features, next_features=next_features,
            context_count=self._context_counts.get(state, 0))
        r = shaped.total
        predictions = self.member_predictions(state, features)
        weights_before = self.weights("hedge")
        ensemble_pred, _ = self._combine(predictions, weights_before)
        eta = self.hedge_eta * (self.meta.lr(state) / self.meta.base_lr)
        losses = {}
        for name, pred in predictions.items():
            loss = (pred - r) ** 2
            losses[name] = loss
            st = self._stats[name]
            st.pulls += 1
            st.loss.update(loss)
            st.error.update(r - pred)
            st.beta.update(r)
            st.cum_loss += loss
            self._log_weights[name] -= eta * loss
        # Rinormalizza i log-pesi (shift invariance) per stabilita.
        top = max(self._log_weights.values())
        for name in self._log_weights:
            self._log_weights[name] -= top
        self._ensemble_cum_loss += (ensemble_pred - r) ** 2
        self.meta.update(state, r - ensemble_pred)
        if r != 0.0:
            self._calibration.append((ensemble_pred, 1 if r > 0 else 0))
        if optimal_reward is not None:
            self.regret.update(r, optimal_reward)
        self._context_counts[state] = self._context_counts.get(state, 0) + 1
        self.total_feedback += 1
        if propagate:
            self._propagate(state, base_reward, event, features,
                            watch_seconds, duration)
        return {
            "reward": r, "base_reward": base_reward,
            "shaping": shaped.components,
            "ensemble_prediction": ensemble_pred,
            "member_predictions": predictions, "member_losses": losses,
            "weights": self.weights("hedge"), "eta": eta,
            "meta_lr": self.meta.lr(state),
            "external_regret": self.external_regret(),
        }

    def _propagate(self, state, reward, event, features,
                   watch_seconds, duration) -> None:
        for member in self.members.values():
            update = getattr(member, "update", None)
            if callable(update):
                try:
                    update(state, reward, event=event, features=features,
                           watch_seconds=watch_seconds, duration=duration)
                    continue
                except TypeError:
                    update(state, reward)
                    continue
            update_features = getattr(member, "update_features", None)
            if callable(update_features):
                update_features(features, event=event, reward=reward)

    def external_regret(self) -> float:
        """Loss cumulativa ensemble - loss del miglior membro ex-post.

        Hedge garantisce O(sqrt(T ln k)); puo essere negativo se
        l'ensemble batte ogni singolo membro (diversificazione).
        """
        if not self.total_feedback:
            return 0.0
        best = min(s.cum_loss for s in self._stats.values())
        return self._ensemble_cum_loss - best

    # -- bracci / candidati ---------------------------------------------
    def update_arm(self, arm: str, reward: float) -> dict:
        """Feedback su un braccio/contesto candidato (Beta + Welford)."""
        st = self._arms.setdefault(str(arm), _ArmStats())
        st.pulls += 1
        st.reward.update(reward)
        st.beta.update(reward)
        return self.arm_stats(arm)

    def arm_stats(self, arm: str) -> dict:
        st = self._arms.get(str(arm), _ArmStats())
        total = sum(a.pulls for a in self._arms.values())
        return {"arm": str(arm), "pulls": st.pulls,
                "mean_reward": st.reward.mean, "reward_std": st.reward.std,
                "beta_mean": st.beta.mean, "beta_std": st.beta.std,
                "ucb": (ucb_score(st.reward.mean, st.pulls, total,
                                  self.ucb_c) if st.pulls else None)}

    def choose_arm(self, arms, strategy: str = "ucb",
                   temperature: float = 1.0) -> dict:
        """Sceglie un braccio: greedy/ucb/thompson/softmax(temperatura).

        Thompson campiona dalla Beta di ogni braccio; softmax campiona
        da softmax(mean_reward / T). Deterministico a parita di seed
        e di sequenza di chiamate.
        """
        arms = [str(a) for a in arms]
        if not arms:
            raise ValueError("nessun braccio tra cui scegliere")
        total = sum(a.pulls for a in self._arms.values())
        scores = {}
        for arm in arms:
            st = self._arms.get(arm, _ArmStats())
            if strategy == "greedy":
                scores[arm] = st.reward.mean if st.pulls else 0.0
            elif strategy == "ucb":
                scores[arm] = ucb_score(st.reward.mean, st.pulls, total,
                                        self.ucb_c)
            elif strategy == "thompson":
                scores[arm] = st.beta.sample(self.rng)
            elif strategy == "softmax":
                scores[arm] = st.reward.mean if st.pulls else 0.0
            else:
                raise ValueError(f"strategy sconosciuta: {strategy!r}")
        if strategy == "softmax":
            probs = softmax([scores[a] for a in arms], temperature)
            draw, cumulative, chosen = self.rng.random(), 0.0, arms[-1]
            for arm, p in zip(arms, probs):
                cumulative += p
                if draw < cumulative:
                    chosen = arm
                    break
            return {"arm": chosen, "strategy": strategy, "scores": scores,
                    "probabilities": dict(zip(arms, probs))}
        chosen = max(arms, key=lambda a: scores[a])
        return {"arm": chosen, "strategy": strategy, "scores": scores}

    def score_candidates(self, candidates, *, exploration_coef: float = 0.05,
                         mode: str | None = None) -> list[dict]:
        """Ordina candidati {id, state, features} per predizione + UCB.

        Score = predizione ensemble + coef * sqrt(ln(1+T) / (1+n_ctx)):
        contesti mai visti ricevono il bonus di esplorazione massimo.
        Ogni riga include l'explain completo del candidato.
        """
        total = max(1, self.total_feedback)
        rows = []
        for cand in candidates:
            state = str(cand.get("state", ""))
            features = cand.get("features")
            info = self.explain(state, features, mode)
            n_ctx = self._context_counts.get(state, 0)
            bonus = exploration_coef * math.sqrt(
                math.log(1 + total) / (1 + n_ctx))
            rows.append({"id": cand.get("id", state), "state": state,
                         "score": info["prediction"] + bonus,
                         "prediction": info["prediction"],
                         "exploration_bonus": bonus,
                         "confidence": info["confidence"],
                         "explanation": info})
        rows.sort(key=lambda r: r["score"], reverse=True)
        return rows

    # -- calibrazione ----------------------------------------------------
    def calibration(self, bins: int = 10) -> dict:
        """Report ECE/Brier/log-loss sulle predizioni passate (pre-update)."""
        if not self._calibration:
            return {"n": 0, "ece": None, "brier": None, "log_loss": None,
                    "temperature": self._temperature_cal, "bins": []}
        probs = [sigmoid(p / self._temperature_cal)
                 for p, _ in self._calibration]
        outcomes = [y for _, y in self._calibration]
        report = calibration_report(probs, outcomes, bins)
        report["temperature"] = self._temperature_cal
        return report

    def fit_calibration(self, min_samples: int = 20) -> float:
        """Fitta la temperatura di calibrazione; ritorna la T usata."""
        if len(self._calibration) >= min_samples:
            self._temperature_cal = fit_temperature(
                [p for p, _ in self._calibration],
                [y for _, y in self._calibration])
        return self._temperature_cal

    # -- statistiche e persistenza ---------------------------------------
    def stats(self) -> dict:
        return {
            "mode": self.mode, "seed": self.seed,
            "feedback_totali": self.total_feedback,
            "weights": self.weights("hedge"),
            "members": {name: {
                "pulls": st.pulls,
                "rmse": math.sqrt(st.loss.mean) if st.pulls else None,
                "mean_error": st.error.mean if st.pulls else None,
                "beta_mean": st.beta.mean, "cum_loss": st.cum_loss}
                for name, st in self._stats.items()},
            "external_regret": self.external_regret(),
            "average_external_regret": (
                self.external_regret() / self.total_feedback
                if self.total_feedback else 0.0),
            "regret": self.regret.summary(),
            "calibration": self.calibration(),
            "contexts_seen": len(self._context_counts),
            "arms": {arm: self.arm_stats(arm) for arm in self._arms},
        }

    def to_dict(self) -> dict:
        rng_state = self.rng.getstate()
        return {
            "version": 1, "mode": self.mode, "seed": self.seed,
            "hedge_eta": self.hedge_eta, "temperature": self.temperature,
            "ucb_c": self.ucb_c, "log_weights": self._log_weights,
            "member_stats": {n: s.to_dict() for n, s in self._stats.items()},
            "arms": {a: s.to_dict() for a, s in self._arms.items()},
            "context_counts": self._context_counts,
            "shaper": self.shaper.to_dict(), "meta": self.meta.to_dict(),
            "regret": self.regret.to_dict(),
            "total_feedback": self.total_feedback,
            "ensemble_cum_loss": self._ensemble_cum_loss,
            "temperature_cal": self._temperature_cal,
            "calibration": [list(p) for p in self._calibration],
            "rng_state": [rng_state[0], list(rng_state[1]), rng_state[2]],
        }

    @classmethod
    def from_dict(cls, members: dict, data: dict) -> "EnsembleRL":
        """Ricostruisce lo stato meta su nuovi membri (stessi nomi)."""
        obj = cls(members, mode=str(data.get("mode", "hedge")),
                  hedge_eta=_finite(data.get("hedge_eta"), 0.5),
                  temperature=_finite(data.get("temperature"), 0.25),
                  ucb_c=_finite(data.get("ucb_c"), math.sqrt(2.0)),
                  seed=int(data.get("seed", 42)),
                  shaper=RewardShaper.from_dict(data.get("shaper", {})),
                  meta_lr=MetaLRAdapter.from_dict(data.get("meta", {})))
        for name, value in data.get("log_weights", {}).items():
            if name in obj._log_weights:
                obj._log_weights[name] = _finite(value)
        for name, raw in data.get("member_stats", {}).items():
            if name in obj._stats:
                obj._stats[name] = _MemberStats.from_dict(raw)
        obj._arms = {str(a): _ArmStats.from_dict(raw)
                     for a, raw in data.get("arms", {}).items()}
        obj._context_counts = {str(k): int(v) for k, v in
                               data.get("context_counts", {}).items()}
        obj.regret = RegretTracker.from_dict(data.get("regret", {}))
        obj.total_feedback = int(data.get("total_feedback", 0))
        obj._ensemble_cum_loss = _finite(data.get("ensemble_cum_loss"))
        obj._temperature_cal = max(_EPS, _finite(
            data.get("temperature_cal"), 1.0))
        for pred, outcome in data.get("calibration", []):
            obj._calibration.append((_finite(pred), int(outcome)))
        state = data.get("rng_state")
        if state:
            obj.rng.setstate((int(state[0]), tuple(state[1]), state[2]))
        return obj

    def save(self, path) -> dict:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), ensure_ascii=False),
                        encoding="utf-8")
        return {"path": str(dest), "feedback": self.total_feedback}

    @classmethod
    def load(cls, members: dict, path) -> "EnsembleRL":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(members, data)


def wrap_bandit(bandit, extra_members: dict | None = None,
                **kwargs) -> EnsembleRL:
    """Ensemble con il ``ContextualBandit`` esistente come membro base.

    Esempio: ``ens = wrap_bandit(bandit, {"dqn": dqn_agent})``;
    ``ens.bonus(state, features)`` sostituisce ``bandit.bonus(...)``
    e ``ens.update(state, event="like", features=fv, propagate=True)``
    allena sia i pesi ensemble sia i membri.
    """
    members = {"bandit": bandit}
    members.update(extra_members or {})
    return EnsembleRL(members, **kwargs)
