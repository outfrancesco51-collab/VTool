"""Agenti DRL alternativi per VTool: DQN e PPO in numpy puro.

Onesta intellettuale: sono reti piccole (MLP 8->32->32, backprop
manuale, niente PyTorch/TensorFlow) addestrate online in modo leggero
dai feedback dell'utente sulle 8 feature di ``rl.FeatureVector``.
Non e un LLM, non capisce il testo e non impara da solo: con pochi
feedback si comporta quasi come il bandit tabulare di ``rl.py``, e il
suo vantaggio potenziale e solo generalizzare tra contesti simili.
Il feedback e sul risultato mostrato, non sull'aggiustamento di score
proposto dall'agente: per assegnare credito all'azione la reward
registrata nelle transizioni e modellata come ``r * (1 + azione)``
(boostare un risultato piaciuto vale di piu, boostarne uno sgradito
costa di piu). E un'euristica di credit assignment, non un segnale
controfattuale vero: senza di essa la reward sarebbe indipendente
dall'azione e DQN/PPO non avrebbero nulla da ottimizzare.

Agenti (interfaccia comune):

- ``DQNAgent``: azioni discrete = aggiustamenti di score
  (-0.20..+0.20), replay buffer, target network con soft update,
  epsilon decay. ``predict_features`` restituisce max_a Q(s,a) in
  scala reward (come il ``predict`` del bandit; l'argmax tra azioni
  e rumoroso con pochi dati, il valore no); ``adjustment()`` da
  l'aggiustamento discreto greedy.
- ``PPOAgent``: actor-critic, azione continua = aggiustamento di
  score gaussiano (media in [-0.3, 0.3]), clipping PPO, GAE.
  Accumula un rollout di ``rollout_size`` feedback poi aggiorna;
  ``flush()``/``update_batch()`` forzano l'update su batch/traiettoria.
  ``predict_features`` e la media dell'actor (aggiustamento, scala
  piu delicata del valore DQN/fallback; nel beta entrambi passano
  comunque da tanh).
- ``FallbackAgent``: se numpy manca (o su richiesta) delega al
  ``ContextualBandit`` tabulare, con ``fallback_reason`` esplicito.

Stato per profilo+motore in ``~/.vtool/profiles/<profilo>.<engine>.json``
(fallback: stato tabulare ``<profilo>.json``, per delega), export/import
con checksum SHA-256 come in ``rl.py``. Reward da ``EVENT_REWARDS``.
Seed deterministico per init, replay sampling e azioni PPO; gli
ottimizzatori Adam non vengono persistiti (ripartono a ogni load).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections import deque
from pathlib import Path

try:
    import numpy as np
    _NUMPY_ERROR = None
except ImportError as exc:  # numpy assente: si usa il fallback tabulare
    np = None
    _NUMPY_ERROR = str(exc)

from .rl import (EVENT_REWARDS, PROFILES_DIR, ContextualBandit,
                 sanitize_profile, shaped_reward)

STATE_DIM = 8
DRL_VERSION = 1


def _as_list(features) -> list[float]:
    """Feature (lista o FeatureVector) -> lista di 8 float finiti."""
    values = (features.as_list() if hasattr(features, "as_list")
              else list(features or []))
    out = []
    for v in values[:STATE_DIM]:
        v = float(v)
        out.append(v if math.isfinite(v) else 0.0)
    out += [0.0] * (STATE_DIM - len(out))
    if len(values) < STATE_DIM:
        out[-1] = 1.0  # bias, come in FeatureVector
    return out


def _checksum(payload: dict) -> str:
    canonical = json.dumps(payload, sort_keys=True,
                           ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


# ----------------------------------------------------------------------
# MLP con backprop manuale (tanh nascosti, uscita lineare, Adam)
# ----------------------------------------------------------------------
class MLP:
    """Perceptron multistrato numpy: forward, backprop, Adam, clipping."""

    def __init__(self, sizes: list[int], seed: int = 42,
                 lr: float = 0.005, rng=None):
        if np is None:
            raise RuntimeError(f"numpy non disponibile: {_NUMPY_ERROR}")
        self.sizes = list(sizes)
        self.lr = float(lr)
        rng = rng if rng is not None else np.random.default_rng(seed)
        self.weights = [rng.standard_normal((a, b)) * math.sqrt(2.0 / a)
                        for a, b in zip(sizes, sizes[1:])]
        self.biases = [np.zeros(b) for b in sizes[1:]]
        self._m = [np.zeros_like(w) for w in self.weights] + \
                  [np.zeros_like(b) for b in self.biases]
        self._v = [np.zeros_like(p) for p in self._m]
        self._t = 0
        self._acts: list = []

    def forward(self, x):
        """x (n, in) -> uscita (n, out); cache per apply_gradients."""
        acts = [np.atleast_2d(np.asarray(x, dtype=float))]
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = acts[-1] @ w + b
            acts.append(np.tanh(z) if i < len(self.weights) - 1 else z)
        self._acts = acts
        return acts[-1]

    def predict(self, x):
        return self.forward(x)

    def apply_gradients(self, grad_out) -> None:
        """Backprop di grad_out (dLoss/dUscita) + step Adam con clipping."""
        delta = np.atleast_2d(np.asarray(grad_out, dtype=float))
        grads_w, grads_b = [None] * len(self.weights), [None] * len(self.biases)
        for i in reversed(range(len(self.weights))):
            grads_w[i] = self._acts[i].T @ delta
            grads_b[i] = delta.sum(axis=0)
            if i:
                delta = (delta @ self.weights[i].T) * (1.0 - self._acts[i] ** 2)
        grads = grads_w + grads_b
        norm = math.sqrt(sum(float((g ** 2).sum()) for g in grads))
        if norm > 1.0:
            grads = [g / norm for g in grads]
        self._t += 1
        params = self.weights + self.biases
        for j, (p, g) in enumerate(zip(params, grads)):
            self._m[j] = 0.9 * self._m[j] + 0.1 * g
            self._v[j] = 0.999 * self._v[j] + 0.001 * g ** 2
            m_hat = self._m[j] / (1.0 - 0.9 ** self._t)
            v_hat = self._v[j] / (1.0 - 0.999 ** self._t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def train_batch(self, x, y, mask=None) -> float:
        """Un passo MSE verso y; mask (n,out) limita le uscite allenate."""
        out = self.forward(x)
        diff = out - np.atleast_2d(np.asarray(y, dtype=float))
        if mask is not None:
            diff = diff * np.asarray(mask, dtype=float)
        self.apply_gradients(2.0 * diff / max(1, len(diff)))
        return float((diff ** 2).sum(axis=1).mean())

    def get_weights(self) -> dict:
        return {"sizes": self.sizes,
                "weights": [w.tolist() for w in self.weights],
                "biases": [b.tolist() for b in self.biases]}

    def set_weights(self, data: dict) -> None:
        weights = [np.asarray(w, dtype=float) for w in data["weights"]]
        biases = [np.asarray(b, dtype=float) for b in data["biases"]]
        if ([w.shape for w in weights] != [w.shape for w in self.weights]
                or [b.shape for b in biases]
                != [b.shape for b in self.biases]):
            raise ValueError("forme dei pesi MLP incompatibili")
        self.weights, self.biases = weights, biases

    def clone(self) -> "MLP":
        twin = MLP(self.sizes, lr=self.lr)
        twin.set_weights(self.get_weights())
        return twin

    def copy_from(self, other: "MLP", tau: float = 1.0) -> None:
        """Hard update (tau=1) o soft update verso ``other``."""
        for mine, theirs in zip(self.weights + self.biases,
                                other.weights + other.biases):
            mine *= (1.0 - tau)
            mine += tau * theirs


# ----------------------------------------------------------------------
# Base comune: profilo, persistenza con checksum, statistiche
# ----------------------------------------------------------------------
class _BaseAgent:
    engine = "base"

    def __init__(self, profile: str = "default", seed: int = 42):
        if np is None:
            raise RuntimeError(
                f"numpy non disponibile ({_NUMPY_ERROR}): "
                "usa make_agent() per il FallbackAgent tabulare")
        self.profile = sanitize_profile(profile)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.total_feedback = 0
        self.reward_sum = 0.0
        self.events: dict[str, int] = {}

    @property
    def state_path(self) -> Path:
        return PROFILES_DIR / f"{self.profile}.{self.engine}.json"

    @staticmethod
    def _reward(event, reward) -> float:
        return shaped_reward(event or "feedback", reward)

    def _record(self, event, reward: float) -> None:
        self.total_feedback += 1
        self.reward_sum += reward
        if event:
            self.events[event] = self.events.get(event, 0) + 1

    def _common(self) -> dict:
        return {"version": DRL_VERSION, "engine": self.engine,
                "profile": self.profile, "seed": self.seed,
                "total_feedback": self.total_feedback,
                "reward_sum": self.reward_sum, "events": self.events}

    def _apply_common(self, payload: dict) -> None:
        self.total_feedback = int(payload.get("total_feedback", 0))
        self.reward_sum = float(payload.get("reward_sum", 0.0))
        self.events = {str(k): int(v)
                       for k, v in payload.get("events", {}).items()}

    def _payload(self) -> dict:
        raise NotImplementedError

    def _apply_payload(self, payload: dict) -> None:
        raise NotImplementedError

    def _export_doc(self) -> dict:
        payload = self._payload()
        return {"format": "vtool-drl-export", "exported_at": time.time(),
                "engine": self.engine, "profile": self.profile,
                "state": payload, "checksum": _checksum(payload)}

    def save(self) -> bool:
        """Salva lo stato del profilo+motore (best-effort, come rl.py)."""
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self._export_doc(),
                                      ensure_ascii=False),
                           encoding="utf-8")
            os.replace(tmp, self.state_path)
            return True
        except OSError:
            return False

    def load(self) -> bool:
        """Carica lo stato salvato; False se assente/corrotto."""
        try:
            doc = json.loads(self.state_path.read_text(encoding="utf-8"))
            payload = doc.get("state", doc)
            if doc.get("checksum") != _checksum(payload):
                return False
            self._apply_payload(payload)
            return True
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return False

    def export_state(self, path) -> dict:
        doc = self._export_doc()
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(doc, ensure_ascii=False, indent=1),
                        encoding="utf-8")
        return {"path": str(dest), "profile": self.profile,
                "engine": self.engine, "checksum": doc["checksum"],
                "feedback": self.total_feedback}

    def import_state(self, path) -> dict:
        """Importa un export validando checksum e motore; poi salva."""
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("file di stato non valido")
        payload = doc.get("state", doc)
        if "checksum" in doc and doc["checksum"] != _checksum(payload):
            raise ValueError("checksum non valido: file corrotto "
                             "o modificato")
        if not isinstance(payload, dict) \
                or payload.get("engine") not in (None, self.engine):
            raise ValueError(f"stato non del motore {self.engine}")
        self._apply_payload(payload)
        self.save()
        return {"profile": self.profile, "engine": self.engine,
                "feedback": self.total_feedback}

    def predict(self, state: str, features=None) -> float:
        """Compatibilita con l'interfaccia bandit (state ignorato)."""
        return self.predict_features(_as_list(features))

    def stats(self) -> dict:
        return {"motore": self.engine, "engine": self.engine,
                "profilo": self.profile, "fallback": False,
                "numpy": True, "seed": self.seed,
                "feedback_totali": self.total_feedback,
                "reward_media": (round(self.reward_sum / self.total_feedback, 3)
                                 if self.total_feedback else 0.0),
                "eventi": dict(self.events),
                "stato": str(self.state_path)}


# ----------------------------------------------------------------------
# DQN
# ----------------------------------------------------------------------
class DQNAgent(_BaseAgent):
    """DQN con azioni-aggiustamento discrete, replay e target network."""

    engine = "dqn"
    ACTIONS = (-0.20, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20)

    def __init__(self, profile: str = "default", seed: int = 42,
                 gamma: float = 0.9, lr: float = 0.005,
                 epsilon: float = 0.30, epsilon_min: float = 0.02,
                 epsilon_decay: float = 0.995, batch_size: int = 32,
                 replay_capacity: int = 2000, target_tau: float = 0.02,
                 hidden: tuple = (32, 32)):
        super().__init__(profile, seed)
        self.gamma, self.batch_size = gamma, batch_size
        self.epsilon, self.epsilon_min = epsilon, epsilon_min
        self.epsilon_decay, self.target_tau = epsilon_decay, target_tau
        sizes = [STATE_DIM, *hidden, len(self.ACTIONS)]
        self.online = MLP(sizes, lr=lr, rng=self.rng)
        self.online.weights[-1] *= 0.1  # Q iniziale quasi neutro
        # Bias iniziale: azione neutra preferita, estreme da guadagnare.
        self.online.biases[-1] = np.array([-abs(a) for a in self.ACTIONS])
        self.target = self.online.clone()
        self.replay: deque = deque(maxlen=replay_capacity)
        self.train_steps = 0
        self.last_loss = 0.0
        self.load()

    def q_values(self, features) -> list[float]:
        state = np.array([_as_list(features)])
        return [float(v) for v in self.online.predict(state)[0]]

    def act(self, features, explore: bool = False) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(self.ACTIONS)))
        return int(np.argmax(self.q_values(features)))

    def predict_features(self, features) -> float:
        """Valore stimato max_a Q(s,a), limitato in [-2.5, 2.5]."""
        return max(-2.5, min(2.5, max(self.q_values(features))))

    def adjustment(self, features) -> float:
        """Aggiustamento discreto greedy in [-0.20, +0.20]."""
        return float(self.ACTIONS[self.act(features)])

    def add_transition(self, state, action: int, reward: float,
                       next_state=None, done: bool = True) -> None:
        self.replay.append({
            "state": _as_list(state), "action": int(action),
            "reward": float(reward),
            "next_state": _as_list(next_state if next_state is not None
                                   else state),
            "done": bool(done)})

    def train_step(self, batch_size: int | None = None) -> float:
        """Un passo DQN su mini-batch dal replay; ritorna la loss."""
        if not self.replay:
            return 0.0
        n = min(batch_size or self.batch_size, len(self.replay))
        idx = self.rng.integers(0, len(self.replay), size=n)
        batch = [self.replay[int(i)] for i in idx]
        states = np.array([t["state"] for t in batch])
        next_states = np.array([t["next_state"] for t in batch])
        actions = np.array([t["action"] for t in batch])
        rewards = np.array([t["reward"] for t in batch])
        dones = np.array([float(t["done"]) for t in batch])
        targets = self.online.predict(states)
        bootstrap = self.target.predict(next_states).max(axis=1)
        targets[np.arange(n), actions] = \
            rewards + self.gamma * (1.0 - dones) * bootstrap
        mask = np.zeros_like(targets)
        mask[np.arange(n), actions] = 1.0
        self.last_loss = self.online.train_batch(states, targets, mask)
        self.target.copy_from(self.online, tau=self.target_tau)
        self.train_steps += 1
        return self.last_loss

    def update_features(self, features, event=None, reward=None) -> float:
        """Feedback online: transizione terminale + train step + save.

        L'azione registrata e epsilon-greedy (esplorazione durante
        l'apprendimento; predict resta greedy) e la reward e modellata
        con l'aggiustamento scelto: r * (1 + azione) (vedi docstring).
        """
        r = self._reward(event, reward)
        action = self.act(features, explore=True)
        shaped = r * (1.0 + self.ACTIONS[action])
        self.add_transition(features, action, shaped, done=True)
        self.epsilon = max(self.epsilon_min,
                           self.epsilon * self.epsilon_decay)
        if len(self.replay) >= 8:
            self.train_step()
        self._record(event, r)
        self.save()
        return r

    def _payload(self) -> dict:
        return {**self._common(), "epsilon": self.epsilon,
                "train_steps": self.train_steps,
                "online": self.online.get_weights(),
                "target": self.target.get_weights(),
                "replay": list(self.replay)}

    def _apply_payload(self, payload: dict) -> None:
        self._apply_common(payload)
        self.online.set_weights(payload["online"])
        self.target.set_weights(payload["target"])
        self.epsilon = float(payload.get("epsilon", self.epsilon))
        self.train_steps = int(payload.get("train_steps", 0))
        self.replay = deque(payload.get("replay", []),
                            maxlen=self.replay.maxlen)

    def stats(self) -> dict:
        return {**super().stats(), "epsilon": round(self.epsilon, 4),
                "replay_buffer": len(self.replay),
                "train_steps": self.train_steps,
                "ultima_loss": round(self.last_loss, 4),
                "azioni": list(self.ACTIONS)}


# ----------------------------------------------------------------------
# PPO actor-critic
# ----------------------------------------------------------------------
class PPOAgent(_BaseAgent):
    """PPO con azione continua gaussiana, clipping e GAE."""

    engine = "ppo"
    MAX_ADJ = 0.3  # media actor in [-0.3, 0.3]

    def __init__(self, profile: str = "default", seed: int = 42,
                 gamma: float = 0.99, gae_lambda: float = 0.95,
                 clip_eps: float = 0.2, epochs: int = 4,
                 rollout_size: int = 8, lr_actor: float = 0.003,
                 lr_critic: float = 0.005, entropy_coef: float = 0.001,
                 hidden: tuple = (32, 32)):
        super().__init__(profile, seed)
        self.gamma, self.gae_lambda = gamma, gae_lambda
        self.clip_eps, self.epochs = clip_eps, epochs
        self.rollout_size, self.entropy_coef = rollout_size, entropy_coef
        self.lr_actor = lr_actor
        sizes = [STATE_DIM, *hidden, 1]
        self.actor = MLP(sizes, lr=lr_actor, rng=self.rng)
        self.actor.weights[-1] *= 0.1  # media iniziale quasi neutra
        self.critic = MLP(sizes, lr=lr_critic, rng=self.rng)
        self.log_std = math.log(0.15)
        self.buffer: list[dict] = []
        self.updates = 0
        self.last_actor_loss = self.last_critic_loss = 0.0
        self.load()

    @property
    def std(self) -> float:
        return math.exp(self.log_std)

    def _mean(self, states):
        raw = self.actor.forward(states)
        return self.MAX_ADJ * np.tanh(raw), raw

    def predict_features(self, features) -> float:
        """Aggiustamento di score medio dell'actor in [-0.3, 0.3]."""
        mu, _ = self._mean(np.array([_as_list(features)]))
        return float(mu[0, 0])

    def _logprob(self, action: float, mu: float) -> float:
        z = (action - mu) / self.std
        return -0.5 * z * z - self.log_std - 0.5 * math.log(2 * math.pi)

    def add_transition(self, state, action: float, reward: float,
                       done: bool = True) -> None:
        s = _as_list(state)
        mu, _ = self._mean(np.array([s]))
        value = float(self.critic.predict(np.array([s]))[0, 0])
        self.buffer.append({"state": s, "action": float(action),
                            "logprob": self._logprob(action, float(mu[0, 0])),
                            "reward": float(reward), "value": value,
                            "done": bool(done)})

    def update_features(self, features, event=None, reward=None) -> float:
        """Accumula feedback nel rollout; aggiorna a rollout pieno."""
        r = self._reward(event, reward)
        mu = self.predict_features(features)
        action = float(np.clip(mu + self.std * self.rng.standard_normal(),
                               -0.6, 0.6))
        # Reward modellata con l'azione campionata: r * (1 + azione).
        self.add_transition(features, action, r * (1.0 + action),
                            done=True)
        self._record(event, r)
        if len(self.buffer) >= self.rollout_size:
            self.train_step()
        self.save()
        return r

    def update_batch(self, trajectory: list) -> float:
        """Update immediato su traiettoria di dict features/reward/event.

        Ogni elemento: {"features"|"state": [...], "reward": float} o
        {"event": "like"}; "action"/"done" opzionali (default: azione
        campionata dall'actor, done=True). Ritorna la loss totale.
        """
        for step in trajectory or []:
            state = step.get("features", step.get("state"))
            r = self._reward(step.get("event"), step.get("reward"))
            action = step.get("action")
            if action is None:
                action = float(np.clip(
                    self.predict_features(state)
                    + self.std * self.rng.standard_normal(), -0.6, 0.6))
            self.add_transition(state, float(action),
                                r * (1.0 + float(action)),
                                done=bool(step.get("done", True)))
            self._record(step.get("event"), r)
        loss = self.train_step()
        self.save()
        return loss

    def flush(self) -> float:
        """Forza l'update PPO sul rollout parziale e salva."""
        loss = self.train_step()
        self.save()
        return loss

    def train_step(self) -> float:
        """Update PPO (GAE + clipping) sul buffer; poi lo svuota."""
        if not self.buffer:
            return 0.0
        buf, self.buffer = self.buffer, []
        states = np.array([t["state"] for t in buf])
        actions = np.array([t["action"] for t in buf])
        rewards = np.array([t["reward"] for t in buf])
        values = np.array([t["value"] for t in buf])
        old_logp = np.array([t["logprob"] for t in buf])
        dones = np.array([float(t["done"]) for t in buf])
        # GAE all'indietro; ultimo next-value 0 se terminale, else V(s).
        advantages = np.zeros(len(buf))
        gae, next_value = 0.0, (0.0 if dones[-1] else values[-1])
        for i in reversed(range(len(buf))):
            delta = rewards[i] + self.gamma * (1 - dones[i]) * next_value \
                - values[i]
            gae = delta + self.gamma * self.gae_lambda * (1 - dones[i]) * gae
            advantages[i], next_value = gae, values[i]
        returns = advantages + values
        if len(buf) > 1 and advantages.std() > 1e-8:
            advantages = (advantages - advantages.mean()) / advantages.std()
        n = len(buf)
        for _ in range(self.epochs):
            mu, raw = self._mean(states)
            mu = mu[:, 0]
            z = (actions - mu) / self.std
            logp = -0.5 * z ** 2 - self.log_std \
                - 0.5 * math.log(2 * math.pi)
            ratio = np.exp(np.clip(logp - old_logp, -20, 20))
            clipped = np.clip(ratio, 1 - self.clip_eps, 1 + self.clip_eps)
            objective = np.minimum(ratio * advantages,
                                   clipped * advantages)
            self.last_actor_loss = float(-objective.mean())
            active = ~(((advantages > 0) & (ratio > 1 + self.clip_eps))
                       | ((advantages < 0) & (ratio < 1 - self.clip_eps)))
            grad_mu = np.where(active, -advantages * ratio
                               * (actions - mu) / self.std ** 2 / n, 0.0)
            grad_out = (grad_mu * self.MAX_ADJ
                        * (1.0 - np.tanh(raw[:, 0]) ** 2)).reshape(-1, 1)
            self.actor.apply_gradients(grad_out)  # usa cache di _mean
            grad_log_std = float(np.where(
                active, -advantages * ratio * (z ** 2 - 1.0) / n,
                0.0).sum()) - self.entropy_coef
            self.log_std = float(np.clip(
                self.log_std - self.lr_actor * grad_log_std, -3.0, -0.5))
            self.last_critic_loss = self.critic.train_batch(
                states, returns.reshape(-1, 1))
        self.updates += 1
        return self.last_actor_loss + self.last_critic_loss

    def _payload(self) -> dict:
        return {**self._common(), "log_std": self.log_std,
                "updates": self.updates, "buffer": self.buffer,
                "actor": self.actor.get_weights(),
                "critic": self.critic.get_weights()}

    def _apply_payload(self, payload: dict) -> None:
        self._apply_common(payload)
        self.actor.set_weights(payload["actor"])
        self.critic.set_weights(payload["critic"])
        self.log_std = float(payload.get("log_std", self.log_std))
        self.updates = int(payload.get("updates", 0))
        self.buffer = list(payload.get("buffer", []))

    def stats(self) -> dict:
        return {**super().stats(), "std_azione": round(self.std, 4),
                "rollout_buffer": len(self.buffer),
                "rollout_size": self.rollout_size,
                "updates": self.updates,
                "ultima_loss_actor": round(self.last_actor_loss, 4),
                "ultima_loss_critic": round(self.last_critic_loss, 4)}


# ----------------------------------------------------------------------
# Fallback tabulare (numpy assente o motore richiesto esplicitamente)
# ----------------------------------------------------------------------
class FallbackAgent:
    """Stessa interfaccia DRL, delega al ContextualBandit di rl.py."""

    engine = "fallback"

    def __init__(self, profile: str = "default", seed: int = 42,
                 engine_requested: str = "dqn",
                 fallback_reason: str | None = None):
        self.profile = sanitize_profile(profile)
        self.seed = int(seed)
        self.engine_requested = engine_requested
        self.fallback_reason = fallback_reason or (
            f"numpy non disponibile ({_NUMPY_ERROR}); "
            "uso il ContextualBandit tabulare di rl.py"
            if np is None else
            "motore fallback/tabular richiesto esplicitamente")
        self.bandit = ContextualBandit(profile=self.profile)

    @property
    def state_path(self) -> Path:
        return self.bandit.state_path  # <profilo>.json, per delega

    @property
    def counts(self) -> dict:
        return self.bandit.counts

    @staticmethod
    def _state_key(features) -> str:
        f = _as_list(features)
        bucket = lambda v: min(2, int(max(0.0, min(1.0, v)) * 3))
        return (f"fb|t{bucket(f[0])}|c{bucket(f[1])}|p{bucket(f[2])}"
                f"|d{bucket(f[3])}|v{bucket(f[5])}")

    def predict_features(self, features) -> float:
        f = _as_list(features)
        return float(self.bandit.predict(self._state_key(f), f))

    def predict(self, state: str, features=None) -> float:
        return float(self.bandit.predict(state, features))

    def channel_adjustment(self, channel: str) -> float:
        return self.bandit.channel_adjustment(channel)

    def update_features(self, features, event=None, reward=None) -> float:
        f = _as_list(features)
        r = shaped_reward(event or "feedback", reward)
        self.bandit.update(self._state_key(f), reward=r,
                           event=event or "feedback", features=f)
        return r

    def save(self) -> bool:
        self.bandit.save()
        return self.state_path.exists()

    def load(self) -> bool:
        self.bandit.load()
        return self.state_path.exists()

    def export_state(self, path) -> dict:
        return {**self.bandit.export_state(path), "engine": self.engine,
                "engine_requested": self.engine_requested,
                "fallback_reason": self.fallback_reason}

    def import_state(self, path) -> dict:
        return {**self.bandit.import_state(path), "engine": self.engine,
                "fallback_reason": self.fallback_reason}

    def stats(self) -> dict:
        return {"motore": self.engine, "engine": self.engine,
                "engine_requested": self.engine_requested,
                "profilo": self.profile, "fallback": True,
                "fallback_reason": self.fallback_reason,
                "numpy": np is not None,
                "feedback_totali": self.bandit.total_feedback,
                "stato": str(self.state_path),
                "bandit": self.bandit.stats()}


def make_agent(engine: str, profile: str = "default", seed: int = 42,
               **kwargs):
    """Crea l'agente per motore: 'dqn', 'ppo' o 'fallback'/'tabular'.

    Se numpy manca, dqn/ppo restituiscono un FallbackAgent con
    ``fallback_reason`` chiaro invece di sollevare un errore.
    """
    name = (engine or "").strip().lower()
    aliases = {"dqn": "dqn", "drl": "dqn", "ppo": "ppo", "fallback": "fallback",
               "tabular": "fallback", "tabulare": "fallback",
               "bandit": "fallback", "stable": "fallback"}
    if name not in aliases:
        raise ValueError(f"motore DRL sconosciuto: {engine!r} "
                         "(usa dqn, ppo o fallback)")
    name = aliases[name]
    if name == "fallback":
        return FallbackAgent(profile=profile, seed=seed,
                             engine_requested=name)
    if np is None:
        return FallbackAgent(
            profile=profile, seed=seed, engine_requested=name,
            fallback_reason=f"numpy non disponibile ({_NUMPY_ERROR}); "
                            f"{name} richiede numpy, uso il "
                            "ContextualBandit tabulare di rl.py")
    cls = DQNAgent if name == "dqn" else PPOAgent
    return cls(profile=profile, seed=seed, **kwargs)
