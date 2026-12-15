"""Agente RL avanzato per il ranking dei risultati VTool.

Architettura ibrida, zero dipendenze (solo stdlib):

1. **Q-learning tabulare contestuale** — il contesto di un risultato
   (match testuale, canale, popolarità, durata, recency, piattaforma,
   segnale visivo) viene discretizzato in bucket; l'agente impara il
   valore Q di ogni contesto dai feedback dell'utente.
2. **Generalizzazione lineare** — un vettore di feature continuo viene
   combinato con pesi appresi via gradient descent sulla ricompensa,
   così l'agente generalizza anche a contesti mai visti identici.
3. **Experience replay** — le esperienze (contesto, feature, reward,
   evento) finiscono in un buffer circolare e vengono rigiocate in
   mini-batch per consolidare l'apprendimento, come nei DQN classici
   ma in forma tabulare/lineare leggera.
4. **Reward shaping** — download, 👍/👎, salti e tempo di visione
   dichiarato producono ricompense modellate e limitate.
5. **Esplorazione epsilon-greedy con decay** e learning rate adattivo
   per stato (decade con le visite) e globale.

Lo stato è salvato in JSON locale versionato (v2, con migrazione
automatica dal formato v1), senza server né cloud: l'apprendimento
resta sul tuo computer.
"""
from __future__ import annotations

import json
import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_STATE_PATH = Path.home() / ".vtool" / "rl_state.json"
STATE_VERSION = 2
REPLAY_CAPACITY = 2000
REPLAY_BATCH = 16

# Ricompense base per tipo di evento (prima dello shaping).
EVENT_REWARDS = {
    "download": 1.0,
    "like": 0.5,
    "open": 0.25,
    "skip": -0.3,
    "dislike": -1.0,
    "feedback": 0.0,  # reward passata esplicitamente dal chiamante
}

FEATURE_NAMES = (
    "text_score", "channel_score", "log_views", "duration_norm",
    "recency", "vision_signal", "detections_norm", "bias",
)


# ----------------------------------------------------------------------
# Feature engineering
# ----------------------------------------------------------------------
@dataclass
class FeatureVector:
    """Feature continue di un risultato, tutte normalizzate in [0, 1]."""
    text_score: float = 0.0
    channel_score: float = 0.0
    log_views: float = 0.0
    duration_norm: float = 0.0
    recency: float = 0.0
    vision_signal: float = 0.0
    detections_norm: float = 0.0
    bias: float = 1.0

    def as_list(self) -> list[float]:
        return [getattr(self, name) for name in FEATURE_NAMES]

    def as_dict(self) -> dict:
        return {name: round(getattr(self, name), 4)
                for name in FEATURE_NAMES}


def _recency_score(upload_date: str) -> float:
    """upload_date yt-dlp 'YYYYMMDD' -> 1.0 oggi, decade in ~2 anni."""
    if not upload_date or len(upload_date) != 8:
        return 0.3  # ignota: neutro-basso
    try:
        import datetime
        uploaded = datetime.datetime.strptime(upload_date, "%Y%m%d")
        age_days = max(0.0, (datetime.datetime.now() - uploaded).days)
    except (ValueError, OverflowError):
        return 0.3
    return math.exp(-age_days / 365.0)


def extract_features(text_score: float = 0.0, channel_score: float = 0.0,
                     views: int | None = None,
                     duration: int | None = None,
                     upload_date: str = "",
                     vision_signal: float = 0.0,
                     detections: list | None = None) -> FeatureVector:
    """Costruisce il vettore di feature normalizzato di un risultato."""
    log_views = min(1.0, math.log10((views or 0) + 1) / 7.0)  # 10M = 1
    # Durata ideale ~10 minuti: curva gaussiana in scala log.
    if duration:
        duration_norm = math.exp(
            -((math.log10(duration + 1) - math.log10(601)) ** 2) / 1.2)
    else:
        duration_norm = 0.3
    det = detections or []
    detections_norm = min(1.0, len(det) / 5.0)
    return FeatureVector(
        text_score=max(0.0, min(1.0, text_score)),
        channel_score=max(0.0, min(1.0, channel_score)),
        log_views=log_views,
        duration_norm=duration_norm,
        recency=_recency_score(upload_date),
        vision_signal=max(0.0, min(1.0, vision_signal)),
        detections_norm=detections_norm,
    )


def bucketize(text_score: float, views: int | None, duration: int | None,
              platform: str, channel_score: float | None = None,
              upload_date: str = "",
              vision_signal: float | None = None) -> str:
    """Discretizza il contesto in una chiave di stato.

    Con i soli 4 argomenti storici produce la chiave v1
    ``match|pop|dur|platform`` (retrocompatibilità); passando anche
    canale/recency/visione aggiunge i segmenti corrispondenti.
    """
    if text_score >= 0.85:
        match = "match:alto"
    elif text_score >= 0.55:
        match = "match:medio"
    else:
        match = "match:basso"

    v = views or 0
    if v >= 1_000_000:
        pop = "pop:virale"
    elif v >= 50_000:
        pop = "pop:alta"
    elif v >= 1_000:
        pop = "pop:media"
    else:
        pop = "pop:bassa"

    d = duration or 0
    if d == 0:
        dur = "dur:ignota"
    elif d < 60:
        dur = "dur:short"
    elif d < 600:
        dur = "dur:media"
    elif d < 3600:
        dur = "dur:lunga"
    else:
        dur = "dur:xl"

    parts = [match, pop, dur]
    if channel_score is not None:
        parts.append("chan:alto" if channel_score >= 0.7 else
                     "chan:medio" if channel_score >= 0.35 else "chan:basso")
    if upload_date:
        r = _recency_score(upload_date)
        parts.append("eta:nuovo" if r >= 0.7 else
                     "eta:medio" if r >= 0.35 else "eta:vecchio")
    if vision_signal is not None:
        parts.append("vis:forte" if vision_signal >= 0.6 else
                     "vis:medio" if vision_signal >= 0.25 else "vis:debole")
    parts.append(platform.lower())
    return "|".join(parts)


def shaped_reward(event: str, reward: float | None = None,
                  watch_seconds: float | None = None,
                  duration: int | None = None) -> float:
    """Reward shaping: evento + tempo di visione dichiarato.

    Guardare a lungo un video è un segnale positivo forte anche senza
    download; abbandonarlo subito è un segnale negativo lieve.
    Risultato limitato in [-1.5, +1.8].
    """
    base = EVENT_REWARDS.get(event, 0.0) if reward is None else reward
    if watch_seconds is not None and duration:
        ratio = max(0.0, min(1.0, watch_seconds / duration))
        if ratio >= 0.8:
            base += 0.8
        elif ratio >= 0.4:
            base += 0.4
        elif ratio < 0.05 and watch_seconds < 15:
            base -= 0.2
    return max(-1.5, min(1.8, base))


@dataclass
class Experience:
    state: str
    reward: float
    event: str = "feedback"
    features: list = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return {"state": self.state, "reward": self.reward,
                "event": self.event, "features": self.features,
                "timestamp": self.timestamp}

    @classmethod
    def from_dict(cls, data: dict) -> "Experience":
        return cls(state=str(data.get("state", "")),
                   reward=float(data.get("reward", 0.0)),
                   event=str(data.get("event", "feedback")),
                   features=list(data.get("features", [])),
                   timestamp=float(data.get("timestamp", 0.0)))


# ----------------------------------------------------------------------
# Agente
# ----------------------------------------------------------------------
class ContextualBandit:
    """Agente RL ibrido tabulare + lineare con experience replay.

    API storica mantenuta: ``update(state, reward)``, ``bonus(state)``,
    ``stats()``, attributi ``q``, ``counts``, ``total_feedback``.
    """

    def __init__(self, state_path: Path | None = None, alpha: float = 0.25,
                 epsilon: float = 0.10, gamma: float = 0.0,
                 epsilon_min: float = 0.01, epsilon_decay: float = 0.995):
        self.state_path = Path(state_path) if state_path else DEFAULT_STATE_PATH
        self.alpha = alpha
        self.epsilon_start = epsilon
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.gamma = gamma  # bandit: 0; >0 abilita bootstrap TD
        self.q: dict[str, float] = {}
        self.counts: dict[str, int] = {}
        self.weights: dict[str, float] = {n: 0.0 for n in FEATURE_NAMES}
        self.replay: deque[Experience] = deque(maxlen=REPLAY_CAPACITY)
        self.total_feedback = 0
        self.reward_sum = 0.0
        self.events: dict[str, int] = {}
        self.load()

    # -- persistenza versionata --------------------------------------
    def load(self) -> None:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        # v1 e v2 condividono q/counts/total_feedback: migrazione libera.
        self.q = {str(k): float(v) for k, v in data.get("q", {}).items()}
        self.counts = {str(k): int(v)
                       for k, v in data.get("counts", {}).items()}
        self.total_feedback = int(data.get("total_feedback", 0))
        self.reward_sum = float(data.get("reward_sum", 0.0))
        self.epsilon = float(data.get("epsilon", self.epsilon_start))
        self.events = {str(k): int(v)
                       for k, v in data.get("events", {}).items()}
        for name, value in data.get("weights", {}).items():
            if name in self.weights:
                self.weights[name] = float(value)
        for item in data.get("replay", [])[-REPLAY_CAPACITY:]:
            try:
                self.replay.append(Experience.from_dict(item))
            except (ValueError, TypeError, AttributeError):
                continue

    def save(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({
                "version": STATE_VERSION,
                "q": self.q,
                "counts": self.counts,
                "weights": self.weights,
                "total_feedback": self.total_feedback,
                "reward_sum": self.reward_sum,
                "epsilon": self.epsilon,
                "events": self.events,
                "replay": [e.to_dict() for e in self.replay],
            }, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except OSError:
            pass  # l'apprendimento è best-effort, mai bloccante

    # -- predizione ---------------------------------------------------
    def _linear_value(self, features) -> float:
        if features is None:
            return 0.0
        values = (features.as_list() if isinstance(features, FeatureVector)
                  else list(features))
        return sum(self.weights[name] * float(v)
                   for name, v in zip(FEATURE_NAMES, values))

    def predict(self, state: str, features=None) -> float:
        """Valore stimato: Q tabulare + generalizzazione lineare."""
        return self.q.get(state, 0.0) + 0.5 * self._linear_value(features)

    def bonus(self, state: str, features=None) -> float:
        """Bonus di ranking limitato, con esplorazione epsilon-greedy."""
        value = 0.12 * math.tanh(self.predict(state, features))
        if random.random() < self.epsilon:
            value += random.uniform(-0.03, 0.03)
        return value

    # -- apprendimento ------------------------------------------------
    def _learn_one(self, exp: Experience, lr_scale: float = 1.0) -> None:
        visits = self.counts.get(exp.state, 0)
        # Learning rate adattivo: decade con le visite allo stato.
        lr = self.alpha / (1.0 + 0.15 * visits) * lr_scale
        old = self.q.get(exp.state, 0.0)
        target = exp.reward + self.gamma * old
        self.q[exp.state] = max(-1.5, min(1.5, old + lr * (target - old)))
        self.counts[exp.state] = visits + 1
        # Gradient descent sui pesi lineari (errore di predizione).
        if exp.features:
            pred = self._linear_value(exp.features)
            error = exp.reward - pred
            wlr = 0.05 * lr_scale / (1.0 + self.total_feedback / 500.0)
            for name, value in zip(FEATURE_NAMES, exp.features):
                self.weights[name] = max(
                    -1.0, min(1.0,
                              self.weights[name] + wlr * error * float(value)))

    def _replay_batch(self) -> None:
        """Rigioca un mini-batch casuale dal buffer (consolidamento)."""
        if len(self.replay) < 8:
            return
        batch = random.sample(list(self.replay),
                              min(REPLAY_BATCH, len(self.replay)))
        for exp in batch:
            self._learn_one(exp, lr_scale=0.3)

    def update(self, state: str, reward: float | None = None, *,
               event: str = "feedback", features=None,
               watch_seconds: float | None = None,
               duration: int | None = None) -> float:
        """Registra un feedback e aggiorna l'agente.

        Retrocompatibile: ``update(state, 1.0)``. Forme ricche:
        ``update(state, event="download", features=fv)`` oppure con
        ``watch_seconds`` per lo shaping da tempo di visione.
        """
        shaped = shaped_reward(event, reward, watch_seconds, duration)
        feat_list = []
        if features is not None:
            feat_list = (features.as_list()
                         if isinstance(features, FeatureVector)
                         else [float(v) for v in features])
        exp = Experience(state=state, reward=shaped, event=event,
                         features=feat_list)
        self.replay.append(exp)
        self._learn_one(exp)
        self._replay_batch()
        self.total_feedback += 1
        self.reward_sum += shaped
        self.events[event] = self.events.get(event, 0) + 1
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)
        self.save()
        return self.q.get(state, 0.0)

    # -- statistiche ---------------------------------------------------
    def stats(self) -> dict:
        ranked = sorted(self.q.items(), key=lambda kv: kv[1], reverse=True)
        platforms: dict[str, list] = {}
        for state, q in self.q.items():
            plat = state.rsplit("|", 1)[-1]
            platforms.setdefault(plat, []).append(q)
        return {
            "versione_stato": STATE_VERSION,
            "stati_appresi": len(self.q),
            "feedback_totali": self.total_feedback,
            "reward_media": (round(self.reward_sum / self.total_feedback, 3)
                             if self.total_feedback else 0.0),
            "epsilon": round(self.epsilon, 4),
            "replay_buffer": len(self.replay),
            "eventi": dict(self.events),
            "pesi_feature": {k: round(v, 3)
                             for k, v in self.weights.items()},
            "preferenze_piattaforma": {
                p: round(sum(v) / len(v), 3)
                for p, v in sorted(platforms.items())},
            "contesti_preferiti": [
                {"contesto": k, "q": round(v, 3)} for k, v in ranked[:5]],
            "contesti_evitati": [
                {"contesto": k, "q": round(v, 3)} for k, v in ranked[-5:]
                if v < 0],
        }
