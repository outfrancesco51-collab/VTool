"""Motore di scoring "beta" di VTool: ranking testuale piu preciso.

Alternativa sperimentale allo scoring stabile di ``core.py``, solo
stdlib e senza rete. Rispetto al motore stabile aggiunge:

1. **BM25** (Okapi, k1=1.5, b=0.75) sul corpus titoli+canali del set
   di risultati: i token rari pesano piu di quelli comuni e la
   frequenza nel documento satura invece di crescere linearmente.
2. **Embedding testuali leggeri**: hashing trick deterministico a
   256 dimensioni (unigrammi + bigrammi, segno pseudo-casuale da
   blake2b, TF sublineare, normalizzazione L2) con similarita coseno.
   Non e un modello semantico: cattura sovrapposizione lessicale con
   pesi diversi da BM25, non sinonimi o significato.
3. **Cross-feature** query x canale / piattaforma / durata /
   popolarita: premiano i risultati in cui il match testuale si
   combina con canale giusto, durata coerente con l'intento della
   query (es. "short", "lungo", "live") e popolarita.
4. **Calibrazione sigmoidale**: la somma pesata delle componenti
   viene mappata con una sigmoide centrata a 0.45, cosi gli score
   finali si distribuiscono su tutto [0, 1] invece di addensarsi
   a meta scala come nella somma lineare stabile.
5. **Bonus di incertezza esplorativo** ``1/sqrt(visite+1)`` (stile
   UCB): i contesti mai valutati ricevono una piccola spinta che
   decade con i feedback, per non seppellire risultati nuovi.

La scomposizione (``beta_breakdown``) ha la stessa forma di quella
stabile (componenti/contributi/pesi/finale) piu ``motore="beta"``,
cosi UI ed explain possono trattare i due motori allo stesso modo e
``compare_engines`` puo confrontarli in A/B sullo stesso risultato.
"""
from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from collections import Counter
from datetime import datetime

# Pesi beta (somma = 1.0): testo dominante, RL e cross-feature forti.
BETA_WEIGHTS = {
    "bm25": 0.24,         # BM25 saturato su titoli+canali
    "embedding": 0.16,    # coseno hashing embedding query/documento
    "canale": 0.10,       # match query <-> canale
    "cross": 0.14,        # cross-feature query x contesto
    "rl": 0.12,           # (tanh(rl_raw)+1)/2, come nel motore stabile
    "popolarita": 0.06,   # log10(views) normalizzato
    "recency": 0.05,      # decadimento esponenziale eta
    "durata": 0.05,       # gaussiana log-durata, ottimo ~10 min
    "visione": 0.05,      # vision_signal OpenCV/YOLOv5
    "incertezza": 0.03,   # 1/sqrt(visite+1), esplorazione UCB
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Stopword IT/EN: escluse da BM25/embedding (non da tokenize) perche
# diluiscono il match; se la query e solo stopword si usano tutte.
_STOPWORDS = frozenset(
    "il lo la i gli le un uno una di a da in con su per tra fra e o ma "
    "che del della dei delle nel nella al alla the of and or to for "
    "with on at by an is are be this that it as".split())


def tokenize(text: str) -> list[str]:
    """Token minuscoli senza accenti: 'Città, ep.3!' -> ['citta','ep','3']."""
    norm = unicodedata.normalize("NFKD", (text or "").lower())
    norm = "".join(c for c in norm if not unicodedata.combining(c))
    return _TOKEN_RE.findall(norm)


def _content_tokens(text: str) -> list[str]:
    toks = tokenize(text)
    kept = [t for t in toks if t not in _STOPWORDS]
    return kept or toks


def _get(result, name, default=None):
    """Legge un campo da oggetto con attributi o da dict."""
    if isinstance(result, dict):
        return result.get(name, default)
    return getattr(result, name, default)


def _doc_text(doc) -> str:
    """Testo del documento BM25/embedding: titolo + canale."""
    if isinstance(doc, str):
        return doc
    return f"{_get(doc, 'title', '') or ''} {_get(doc, 'channel', '') or ''}"


# ----------------------------------------------------------------------
# BM25
# ----------------------------------------------------------------------
def bm25_scores(query: str, docs: list) -> list[float]:
    """BM25 Okapi della query su ogni documento (grezzo, >= 0).

    ``docs``: lista di stringhe oppure risultati/dict con title+channel.
    IDF Robertson: log(1 + (N-df+0.5)/(df+0.5)), sempre positivo.
    """
    q_tokens = _content_tokens(query)
    if not q_tokens or not docs:
        return [0.0] * len(docs or [])
    doc_tokens = [_content_tokens(_doc_text(d)) for d in docs]
    n = len(doc_tokens)
    avg_len = sum(len(t) for t in doc_tokens) / n or 1.0
    df = Counter()
    for toks in doc_tokens:
        df.update(set(toks))
    idf = {t: math.log(1.0 + (n - df.get(t, 0) + 0.5) / (df.get(t, 0) + 0.5))
           for t in set(q_tokens)}
    k1, b = 1.5, 0.75
    scores = []
    for toks in doc_tokens:
        tf = Counter(toks)
        norm = 1.0 - b + b * len(toks) / avg_len
        total = 0.0
        for tok in q_tokens:
            f = tf.get(tok, 0)
            if f:
                total += idf[tok] * f * (k1 + 1.0) / (f + k1 * norm)
        scores.append(total)
    return scores


# ----------------------------------------------------------------------
# Hashing embedding + coseno
# ----------------------------------------------------------------------
def hashing_embedding(text: str, dim: int = 256) -> list[float]:
    """Embedding hashing trick deterministico, L2-normalizzato.

    Feature: unigrammi (peso 1) e bigrammi adiacenti (peso 0.6), TF
    sublineare 1+log(count), indice e segno da blake2b (stabile tra
    esecuzioni, a differenza di hash()). Testo vuoto -> vettore zero.
    """
    toks = _content_tokens(text)
    vec = [0.0] * dim
    if not toks or dim <= 0:
        return vec
    feats = Counter(toks)
    feats.update({f"{a} {b}": 0.6 * c for (a, b), c in
                  Counter(zip(toks, toks[1:])).items()})
    for feat, count in feats.items():
        digest = hashlib.blake2b(feat.encode("utf-8"),
                                 digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        vec[h % dim] += (1.0 if h >> 63 else -1.0) * (1.0 + math.log(count))
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def cosine(a: list[float], b: list[float]) -> float:
    """Similarita coseno in [-1, 1]; vettore zero -> 0.0."""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


# ----------------------------------------------------------------------
# Componenti ausiliarie (stesse curve del motore stabile)
# ----------------------------------------------------------------------
def _popolarity(views) -> float:
    return min(1.0, math.log10((views or 0) + 1) / 7.0)  # 10M = 1


def _duration_score(duration) -> float:
    if not duration:
        return 0.3
    return math.exp(-((math.log10(duration + 1) - math.log10(601)) ** 2) / 1.2)


def _recency(upload_date) -> float:
    if not upload_date or len(str(upload_date)) != 8:
        return 0.3
    try:
        age = max(0.0, (datetime.now()
                        - datetime.strptime(str(upload_date), "%Y%m%d")).days)
    except (ValueError, OverflowError):
        return 0.3
    return math.exp(-age / 365.0)


def _channel_match(query: str, channel: str, stored: float) -> float:
    """Copertura token query nel canale, fusa col channel_score salvato."""
    q = set(_content_tokens(query))
    c = set(tokenize(channel))
    cover = len(q & c) / len(q) if q else 0.0
    if channel and query.strip().lower() in channel.lower():
        cover = max(cover, 0.9)
    return max(0.0, min(1.0, max(cover, float(stored or 0.0))))


def _cross_features(query: str, result, bm25_norm: float,
                    canale: float) -> dict:
    """Interazioni query x contesto, ognuna in [0, 1]."""
    q = set(tokenize(query))
    platform = str(_get(result, "platform", "") or "").lower()
    duration = _get(result, "duration") or 0
    # Intento durata nella query: short/lungo/live cambiano l'ottimo.
    if q & {"short", "shorts", "breve", "clip"}:
        dur_fit = 1.0 if 0 < duration <= 90 else 0.2 if duration else 0.4
    elif q & {"lungo", "lunga", "completo", "full", "documentario"}:
        dur_fit = min(1.0, duration / 1800.0) if duration else 0.4
    elif "live" in q or "diretta" in q:
        dur_fit = 0.9 if duration == 0 else _duration_score(duration)
    else:
        dur_fit = _duration_score(duration)
    return {
        # Il match testuale vale di piu se anche il canale e quello giusto.
        "query_x_canale": bm25_norm * canale,
        # Piattaforma nominata in query: match pieno; altrimenti neutro.
        "query_x_piattaforma": (1.0 if platform and platform in q
                                else 0.5),
        "query_x_durata": bm25_norm * dur_fit,
        # Popolarita amplifica solo risultati gia pertinenti.
        "query_x_popolarita": bm25_norm * _popolarity(_get(result, "views")),
    }


# ----------------------------------------------------------------------
# Breakdown beta
# ----------------------------------------------------------------------
def beta_breakdown(query: str, result, corpus, rl_raw: float = 0.0,
                   visits: int = 0, channel_adj: float = 0.0) -> dict:
    """Scomposizione beta di un risultato (oggetto o dict).

    ``corpus``: risultati/dict/stringhe del set corrente, per BM25.
    Se ``result`` non e nel corpus viene aggiunto in coda. Non muta
    ``result``: imposta score/score_breakdown solo ``beta_rank``.
    finale = clamp(sigmoide(6*(somma_contributi-0.45)) + channel_adj).
    """
    docs = list(corpus) if corpus else [result]
    idx = next((i for i, d in enumerate(docs) if d is result), None)
    if idx is None:  # dict uguale o stesso id/url: riusa la posizione
        key = _get(result, "id") or _get(result, "url")
        idx = next((i for i, d in enumerate(docs)
                    if key and (_get(d, "id") or _get(d, "url")) == key),
                   None)
    if idx is None:
        docs.append(result)
        idx = len(docs) - 1
    bm25_raw = bm25_scores(query, docs)[idx]
    bm25_norm = bm25_raw / (bm25_raw + 2.5)  # saturazione in [0, 1)
    emb = max(0.0, cosine(hashing_embedding(query),
                          hashing_embedding(_doc_text(result))))
    canale = _channel_match(query, _get(result, "channel", "") or "",
                            _get(result, "channel_score", 0.0))
    cross = _cross_features(query, result, bm25_norm, canale)
    uncertainty = 1.0 / math.sqrt(max(0, int(visits)) + 1)
    components = {
        "bm25": bm25_norm,
        "embedding": emb,
        "canale": canale,
        "cross": sum(cross.values()) / len(cross),
        "rl": (math.tanh(float(rl_raw or 0.0)) + 1.0) / 2.0,
        "popolarita": _popolarity(_get(result, "views")),
        "recency": _recency(_get(result, "upload_date", "")),
        "durata": _duration_score(_get(result, "duration")),
        "visione": max(0.0, min(1.0, float(_get(result, "vision_signal", 0.0)
                                           or 0.0))),
        "incertezza": uncertainty,
    }
    weighted = {k: BETA_WEIGHTS[k] * v for k, v in components.items()}
    pre = sum(weighted.values())
    calibrated = 1.0 / (1.0 + math.exp(-6.0 * (pre - 0.45)))
    final = max(0.0, min(1.0, calibrated + float(channel_adj or 0.0)))
    return {
        "motore": "beta",
        "componenti": {k: round(v, 3) for k, v in components.items()},
        "contributi": {k: round(v, 4) for k, v in weighted.items()},
        "pesi": dict(BETA_WEIGHTS),
        "cross_feature": {k: round(v, 3) for k, v in cross.items()},
        "bm25_grezzo": round(bm25_raw, 3),
        "coseno_embedding": round(emb, 3),
        "q_rl": round(float(rl_raw or 0.0), 3),
        "visite_contesto": max(0, int(visits)),
        "bonus_incertezza": round(uncertainty, 3),
        "pre_calibrazione": round(pre, 4),
        "aggiustamento_canale": float(channel_adj or 0.0),
        "finale": round(final, 4),
    }


def _feature_list(result, text_score: float, channel_score: float) -> list:
    """Feature 8-dim per l'agente: features() se disponibile, else stima."""
    feats = _get(result, "features")
    if callable(feats):
        try:
            vec = feats()
            return list(vec.as_list() if hasattr(vec, "as_list") else vec)
        except Exception:
            pass
    detections = _get(result, "detections") or []
    return [text_score, channel_score, _popolarity(_get(result, "views")),
            _duration_score(_get(result, "duration")),
            _recency(_get(result, "upload_date", "")),
            max(0.0, min(1.0, float(_get(result, "vision_signal", 0.0)
                                    or 0.0))),
            min(1.0, len(detections) / 5.0), 1.0]


def _set(result, name: str, value) -> None:
    if isinstance(result, dict):
        result[name] = value
    elif hasattr(result, name):
        setattr(result, name, value)


def beta_rank(results: list, query: str, agent=None) -> list:
    """Ordina i risultati col motore beta, impostando score/breakdown.

    ``agent`` opzionale, due interfacce supportate: DRL con
    ``predict_features(list[float]) -> float`` oppure bandit stabile
    con ``predict(state, features) -> float`` (piu ``counts`` per le
    visite e ``channel_adjustment`` se presenti). Aggiorna anche
    text_score/channel_score, come fa il rank stabile, cosi feature
    e state_key riflettono il match beta.
    """
    results = list(results or [])
    if not results:
        return results
    raw = bm25_scores(query, results)
    q_emb = hashing_embedding(query)
    for result, bm25_raw in zip(results, raw):
        emb = max(0.0, cosine(q_emb, hashing_embedding(_doc_text(result))))
        text = max(0.0, min(1.0, 0.6 * (bm25_raw / (bm25_raw + 2.5))
                            + 0.4 * emb))
        canale = _channel_match(query, _get(result, "channel", "") or "",
                                _get(result, "channel_score", 0.0))
        _set(result, "text_score", round(text, 4))
        _set(result, "channel_score", round(canale, 4))
        rl_raw, visits, adj = 0.0, 0, 0.0
        if agent is not None:
            feat_list = _feature_list(result, text, canale)
            if hasattr(agent, "predict_features"):
                rl_raw = float(agent.predict_features(feat_list))
            elif hasattr(agent, "predict"):
                feats = _get(result, "features")
                rl_raw = float(agent.predict(
                    _get(result, "state_key", "") or "",
                    feats() if callable(feats) else feat_list))
            counts = getattr(agent, "counts", None) or {}
            visits = int(counts.get(_get(result, "state_key", ""), 0))
            if hasattr(agent, "channel_adjustment"):
                adj = float(agent.channel_adjustment(
                    _get(result, "channel", "") or ""))
        breakdown = beta_breakdown(query, result, results, rl_raw=rl_raw,
                                   visits=visits, channel_adj=adj)
        _set(result, "score", breakdown["finale"])
        _set(result, "score_breakdown", breakdown)
    return sorted(results, key=lambda r: _get(r, "score", 0.0) or 0.0,
                  reverse=True)


# ----------------------------------------------------------------------
# Confronto A/B stabile vs beta
# ----------------------------------------------------------------------
def compare_engines(stable_breakdown: dict, beta_breakdown: dict) -> dict:
    """Confronto A/B tra breakdown stabile e beta dello stesso risultato.

    Restituisce finali, delta (beta-stabile), vincitore e delta per
    componente/contributo sulle chiavi comuni ai due motori.
    """
    stable = stable_breakdown or {}
    beta = beta_breakdown or {}

    def finale(b: dict) -> float:
        if b.get("finale") is not None:
            return float(b["finale"])
        return float(sum((b.get("contributi") or {}).values()))

    f_stable, f_beta = finale(stable), finale(beta)
    delta = f_beta - f_stable

    def deltas(key: str) -> dict:
        s, b = stable.get(key) or {}, beta.get(key) or {}
        return {k: round(float(b[k]) - float(s[k]), 4)
                for k in sorted(set(s) & set(b))}

    vincitore = ("beta" if delta > 0.005
                 else "stable" if delta < -0.005 else "pari")
    return {
        "motori": {"A": "stable", "B": "beta"},
        "finale_stable": round(f_stable, 4),
        "finale_beta": round(f_beta, 4),
        "delta": round(delta, 4),
        "vincitore": vincitore,
        "delta_componenti": deltas("componenti"),
        "delta_contributi": deltas("contributi"),
        "solo_beta": sorted(set(beta.get("componenti") or {})
                            - set(stable.get("componenti") or {})),
        "interpretazione": (
            f"beta {'sopra' if delta > 0 else 'sotto'} stabile di "
            f"{abs(delta):.3f}" if vincitore != "pari"
            else "motori sostanzialmente d'accordo (|delta| <= 0.005)"),
    }
