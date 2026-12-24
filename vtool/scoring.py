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


def vision_reliability(result) -> float:
    """How much the vision signal can be trusted, in [0, 1] (6.5.1.0).

    0.0 when the thumbnail was never analysed (no ``vision_signal``,
    no detections, no explicit ``vision_analyzed`` flag): an absent
    signal must not silently count as a neutral 0.05-weighted zero.
    With analysis present, reliability grows with detector confidence
    (``vision_confidence``) and number of detections, saturating at 1.
    Presence/scene context only -- never facial recognition.
    """
    signal = _get(result, "vision_signal")
    detections = _get(result, "detections") or []
    analyzed = bool(_get(result, "vision_analyzed", False))
    if signal is None and not detections and not analyzed:
        return 0.0
    confidence = _get(result, "vision_confidence")
    base = 0.45 if analyzed or signal is not None else 0.3
    conf = max(0.0, min(1.0, float(confidence))) \
        if confidence is not None else 0.5
    det = min(1.0, len(detections) / 5.0)
    return max(0.0, min(1.0, base + 0.35 * conf + 0.20 * det))


def dynamic_beta_weights(result) -> dict:
    """Beta weights with a dynamic vision weight (6.5.1.0).

    Vision weight = 0 when unanalysed, else 0.05 + 0.07*reliability
    (cap 0.12). The other weights are rescaled proportionally so the
    total stays exactly 1.0: analysed thumbnails genuinely move the
    ranking, unanalysed ones no longer drag it toward zero.
    """
    reliability = vision_reliability(result)
    vision_w = 0.0 if reliability == 0.0 else min(
        0.12, BETA_WEIGHTS["visione"] + 0.07 * reliability)
    others = {k: v for k, v in BETA_WEIGHTS.items() if k != "visione"}
    scale = (1.0 - vision_w) / sum(others.values())
    weights = {k: v * scale for k, v in others.items()}
    weights["visione"] = vision_w
    return weights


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
    weights = dynamic_beta_weights(result)
    weighted = {k: weights[k] * v for k, v in components.items()}
    pre = sum(weighted.values())
    calibrated = 1.0 / (1.0 + math.exp(-6.0 * (pre - 0.45)))
    final = max(0.0, min(1.0, calibrated + float(channel_adj or 0.0)))
    return {
        "motore": "beta",
        "componenti": {k: round(v, 3) for k, v in components.items()},
        "contributi": {k: round(v, 4) for k, v in weighted.items()},
        "pesi": {k: round(v, 4) for k, v in weights.items()},
        "pesi_base": dict(BETA_WEIGHTS),
        "visione_affidabilita": round(vision_reliability(result), 3),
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


# ======================================================================
# Motore avanzato offline (v2): expansion, BM25F/TF-IDF, fusione,
# dedup/clustering, LTR feature, bandit/provider weighting, explain,
# metriche IR. Solo stdlib, deterministico: nessuna rete, nessun RNG
# non seminato, tie-break sempre esplicito (score, poi titolo/url).
# ======================================================================
import urllib.parse as _urlparse
from dataclasses import dataclass, field as _dc_field

# Sinonimi IT/EN del dominio video/ricerca: espansione pesata, non
# sostituzione (il termine originale pesa sempre 1.0).
SYNONYMS: dict[str, tuple[str, ...]] = {
    "video": ("clip", "filmato"), "clip": ("video",),
    "film": ("movie", "pellicola"), "movie": ("film",),
    "canzone": ("song", "brano", "musica"), "song": ("canzone", "brano"),
    "musica": ("music", "canzone"), "music": ("musica",),
    "live": ("diretta", "streaming"), "diretta": ("live", "streaming"),
    "tutorial": ("guida", "howto", "lezione"), "guida": ("tutorial",),
    "recensione": ("review", "prova"), "review": ("recensione",),
    "gratis": ("free", "gratuito"), "free": ("gratis",),
    "nuovo": ("new", "ultimo"), "new": ("nuovo",),
    "migliore": ("best", "top"), "best": ("migliore", "top"),
    "completo": ("full", "integrale"), "full": ("completo",),
    "episodio": ("episode", "ep"), "episode": ("episodio", "ep"),
    "stagione": ("season",), "season": ("stagione",),
    "trailer": ("anteprima", "teaser"), "anteprima": ("trailer",),
    "documentario": ("documentary",), "documentary": ("documentario",),
    "gioco": ("game", "gameplay"), "game": ("gioco",),
    "auto": ("car", "macchina", "automobile"), "car": ("auto",),
    "notizie": ("news", "novita"), "news": ("notizie",),
    "come": ("howto",), "scaricare": ("download",),
    "download": ("scaricare",), "alta": ("hd",), "qualita": ("hd", "4k"),
    "veloce": ("fast", "quick"), "lungo": ("long",), "breve": ("short",),
    "short": ("breve", "shorts"), "cucina": ("ricetta", "recipe"),
    "ricetta": ("recipe", "cucina"), "recipe": ("ricetta",),
    "viaggio": ("travel", "tour"), "travel": ("viaggio",),
    "calcio": ("football", "soccer"), "football": ("calcio",),
    "anime": ("animazione",), "manga": ("fumetto",),
    "codice": ("code", "programmazione"), "code": ("codice",),
    "intelligenza": ("ai",), "artificiale": ("ai",),
}
_STEM_SUFFIXES = ("amente", "azioni", "azione", "amente", "ando", "endo",
                  "are", "ere", "ire", "ato", "uto", "ita", "ito",
                  "ing", "edly", "ed", "es", "s", "a", "e", "i", "o")


def stem_lite(token: str) -> str:
    """Stemming leggero IT/EN: toglie un suffisso comune se resta >=3 char.

    Non e Porter/Snowball: e una normalizzazione conservativa e
    deterministica per far combaciare 'video/videos', 'canzone/canzoni'
    senza collassare parole corte o diverse ('re' resta 're').
    """
    t = (token or "").lower()
    if len(t) <= 4 or t.isdigit():
        return t
    for suf in _STEM_SUFFIXES:
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            return t[: -len(suf)]
    return t


def char_ngrams(text: str, n: int = 3) -> list[str]:
    """N-grammi di carattere con padding, per match fuzzy/typo."""
    t = " " + " ".join(tokenize(text)) + " "
    if n <= 0 or len(t) < n:
        return [t.strip()] if t.strip() else []
    return [t[i:i + n] for i in range(len(t) - n + 1)]


def edit_distance(a: str, b: str, max_dist: int | None = None) -> int:
    """Levenshtein con taglio opzionale (ritorna max_dist+1 se superato)."""
    a, b = a or "", b or ""
    if abs(len(a) - len(b)) > (max_dist if max_dist is not None else 10 ** 9):
        return (max_dist or 0) + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        if max_dist is not None and min(cur) > max_dist:
            return max_dist + 1
        prev = cur
    return prev[-1]


def jaccard(a, b) -> float:
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) if sa or sb else 1.0


def dice(a, b) -> float:
    sa, sb = set(a), set(b)
    return 2 * len(sa & sb) / (len(sa) + len(sb)) if sa or sb else 1.0


def correct_typos(query: str, vocabulary, max_dist: int = 2) -> dict[str, str]:
    """Corregge token assenti dal vocabolario col vicino piu prossimo.

    Deterministico: a parita di distanza vince il termine lessicografico
    minore. Token corti (<=3) e numeri non vengono mai corretti.
    """
    vocab = sorted({str(v).lower() for v in vocabulary if v})
    vocab_set = set(vocab)
    out: dict[str, str] = {}
    for tok in tokenize(query):
        if tok in vocab_set or len(tok) <= 3 or tok.isdigit():
            continue
        best, best_d = None, max_dist + 1
        for cand in vocab:
            if abs(len(cand) - len(tand := tok)) > max_dist:
                continue
            d = edit_distance(tand, cand, max_dist)
            if d < best_d:
                best, best_d = cand, d
        if best is not None:
            out[tok] = best
    return out


def detect_intent(query: str) -> dict:
    """Intento euristico dichiarato: formato, qualita, freschezza, tipo."""
    q = set(tokenize(query))
    return {
        "short": bool(q & {"short", "shorts", "breve", "clip"}),
        "long": bool(q & {"lungo", "lunga", "completo", "full",
                          "documentario", "documentary"}),
        "live": bool(q & {"live", "diretta", "streaming"}),
        "hd": bool(q & {"hd", "4k", "8k", "1080p", "2160p", "uhd"}),
        "recent": bool(q & {"nuovo", "new", "ultimo", "2024", "2025",
                            "2026", "oggi", "today"}),
        "tutorial": bool(q & {"tutorial", "guida", "come", "howto"}),
        "music": bool(q & {"canzone", "song", "musica", "music", "album"}),
        "news": bool(q & {"notizie", "news", "oggi", "today"}),
        "episode": bool(q & {"episodio", "episode", "ep", "stagione",
                             "season"}),
        "question": "?" in (query or "") or bool(
            q & {"come", "cosa", "perche", "quando", "dove", "chi",
                 "how", "what", "why", "when", "where", "who"}),
    }


def expand_query(query: str, vocabulary=None, max_terms: int = 24) -> dict:
    """Query expansion pesata: originali 1.0, sinonimi 0.45, stem 0.3,
    correzioni typo 0.8, termini intento 0.35. Ritorna termini+varianti.

    Le varianti sono stringhe pronte per provider diversi (originale,
    sinonimi, frase esatta, intento); i pesi guidano BM25F pesato.
    """
    toks = _content_tokens(query)
    weights: dict[str, float] = {}
    sources: dict[str, str] = {}

    def add(term: str, w: float, why: str) -> None:
        if term and weights.get(term, 0.0) < w:
            weights[term] = w
            sources[term] = why

    for t in toks:
        add(t, 1.0, "originale")
    corrections = correct_typos(query, vocabulary) if vocabulary else {}
    for wrong, right in corrections.items():
        add(right, 0.8, f"correzione di '{wrong}'")
    for t in list(toks):
        for syn in SYNONYMS.get(t, ()):
            add(syn, 0.45, f"sinonimo di '{t}'")
        st = stem_lite(t)
        if st != t:
            add(st, 0.3, f"stem di '{t}'")
    intent = detect_intent(query)
    intent_terms = {"short": "shorts", "live": "live", "hd": "hd",
                    "recent": "2026", "tutorial": "tutorial"}
    for key, term in intent_terms.items():
        if intent.get(key):
            add(term, 0.35, f"intento {key}")
    ranked = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))
    ranked = ranked[:max(1, max_terms)]
    syn_terms = [t for t, _ in ranked if sources[t].startswith("sinonimo")]
    variants = [{"text": query.strip(), "weight": 1.0, "kind": "originale"}]
    if syn_terms:
        variants.append({"text": " ".join(toks + syn_terms[:4]),
                         "weight": 0.7, "kind": "sinonimi"})
    if len(toks) > 1:
        variants.append({"text": '"' + " ".join(toks) + '"',
                         "weight": 0.85, "kind": "frase"})
    if corrections:
        fixed = " ".join(corrections.get(t, t) for t in tokenize(query))
        variants.append({"text": fixed, "weight": 0.9, "kind": "corretta"})
    return {
        "query": query, "tokens": toks, "intent": intent,
        "corrections": corrections,
        "terms": [{"term": t, "weight": round(w, 3), "source": sources[t]}
                  for t, w in ranked],
        "term_weights": {t: w for t, w in ranked},
        "variants": variants,
    }


def rocchio_expand(query: str, relevant=(), non_relevant=(),
                   alpha: float = 1.0, beta: float = 0.6,
                   gamma: float = 0.25, top: int = 12) -> dict:
    """Pseudo-relevance feedback di Rocchio sui centroidi TF.

    q' = alpha*q + beta*centroide(rilevanti) - gamma*centroide(non
    rilevanti), pesi negativi scartati. Utile dopo un primo giro di
    risultati o da click espliciti dell'utente.
    """
    vec: dict[str, float] = {}
    for t in _content_tokens(query):
        vec[t] = vec.get(t, 0.0) + alpha

    def centroid(docs, coef):
        docs = list(docs or [])
        if not docs:
            return
        for doc in docs:
            for t, c in Counter(_content_tokens(_doc_text(doc))).items():
                vec[t] = vec.get(t, 0.0) + coef * (1.0 + math.log(c)) / len(docs)

    centroid(relevant, beta)
    centroid(non_relevant, -gamma)
    terms = sorted(((t, w) for t, w in vec.items() if w > 0),
                   key=lambda kv: (-kv[1], kv[0]))[:top]
    return {"terms": [{"term": t, "weight": round(w, 4)} for t, w in terms],
            "term_weights": dict(terms),
            "expanded_query": " ".join(t for t, _ in terms)}


# ----------------------------------------------------------------------
# TF-IDF, BM25+/BM25F pesati, embedding v2
# ----------------------------------------------------------------------
def _field_texts(doc) -> dict[str, str]:
    if isinstance(doc, str):
        return {"title": doc}
    return {
        "title": str(_get(doc, "title", "") or ""),
        "channel": str(_get(doc, "channel", "") or ""),
        "description": str(_get(doc, "description", "")
                           or _get(doc, "snippet", "") or ""),
        "platform": str(_get(doc, "platform", "")
                        or _get(doc, "provider", "") or ""),
    }


FIELD_WEIGHTS = {"title": 3.0, "channel": 1.6, "description": 1.0,
                 "platform": 0.5}


def _idf_map(doc_token_lists) -> dict[str, float]:
    n = len(doc_token_lists)
    df = Counter()
    for toks in doc_token_lists:
        df.update(set(toks))
    return {t: math.log(1.0 + (n - c + 0.5) / (c + 0.5))
            for t, c in df.items()}


def tfidf_vectors(docs) -> tuple[list[dict[str, float]], dict[str, float]]:
    """Vettori TF-IDF sparsi (TF sublineare, IDF Robertson, L2-norm)."""
    token_lists = [_content_tokens(" ".join(_field_texts(d).values()))
                   for d in docs or []]
    idf = _idf_map(token_lists)
    vectors = []
    for toks in token_lists:
        vec = {t: (1.0 + math.log(c)) * idf.get(t, 0.0)
               for t, c in Counter(toks).items()}
        norm = math.sqrt(sum(v * v for v in vec.values()))
        vectors.append({t: v / norm for t, v in vec.items()} if norm else {})
    return vectors, idf


def sparse_cosine(a: dict, b: dict) -> float:
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    dot = sum(v * b.get(t, 0.0) for t, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def tfidf_scores(query: str, docs, term_weights: dict | None = None
                 ) -> list[float]:
    """Coseno TF-IDF query/documenti; query espansa se pesi forniti."""
    docs = list(docs or [])
    if not docs:
        return []
    vectors, idf = tfidf_vectors(docs)
    weights = term_weights or {t: 1.0 for t in _content_tokens(query)}
    qvec = {t: w * idf.get(t, math.log(1.0 + len(docs)))
            for t, w in weights.items()}
    return [max(0.0, sparse_cosine(qvec, v)) for v in vectors]


def bm25f_scores(query: str, docs, term_weights: dict | None = None,
                 field_weights: dict | None = None, k1: float = 1.5,
                 b: float = 0.75, delta: float = 0.5) -> list[float]:
    """BM25F (campi pesati) con delta BM25+ e termini query pesati.

    Il TF di campo e normalizzato per lunghezza di campo, combinato coi
    pesi FIELD_WEIGHTS, poi saturato una sola volta (vero BM25F, non
    somma di BM25 separati). delta>0 evita punteggi zero per match in
    documenti lunghi (BM25+ di Lv & Zhai).
    """
    docs = list(docs or [])
    if not docs:
        return []
    weights = term_weights or {t: 1.0 for t in _content_tokens(query)}
    if not weights:
        return [0.0] * len(docs)
    fw = {**FIELD_WEIGHTS, **(field_weights or {})}
    per_doc_fields = []
    all_tokens = []
    for doc in docs:
        fields = {name: _content_tokens(text)
                  for name, text in _field_texts(doc).items()}
        per_doc_fields.append(fields)
        all_tokens.append([t for toks in fields.values() for t in toks])
    idf = _idf_map(all_tokens)
    default_idf = math.log(1.0 + len(docs))
    avg_len = {}
    for name in fw:
        lens = [len(f.get(name, [])) for f in per_doc_fields]
        avg_len[name] = (sum(lens) / len(lens)) if lens else 1.0
    scores = []
    for fields in per_doc_fields:
        total = 0.0
        counters = {name: Counter(toks) for name, toks in fields.items()}
        for term, qw in weights.items():
            combined_tf = 0.0
            for name, weight in fw.items():
                tf = counters.get(name, Counter()).get(term, 0)
                if not tf:
                    continue
                length = len(fields.get(name, [])) or 1
                norm = 1.0 - b + b * length / (avg_len[name] or 1.0)
                combined_tf += weight * tf / max(norm, 0.05)
            if combined_tf:
                sat = combined_tf * (k1 + 1.0) / (combined_tf + k1)
                total += qw * idf.get(term, default_idf) * (sat + delta)
        scores.append(total)
    return scores


def phrase_score(query: str, doc) -> float:
    """1.0 frase esatta nel titolo, 0.6 in descrizione, altrimenti
    frazione di bigrammi query adiacenti presenti (proximity)."""
    q = _content_tokens(query)
    if len(q) < 2:
        return 1.0 if q and q[0] in _content_tokens(_doc_text(doc)) else 0.0
    fields = _field_texts(doc)
    phrase = " ".join(q)
    if phrase in " ".join(tokenize(fields.get("title", ""))):
        return 1.0
    if phrase in " ".join(tokenize(fields.get("description", ""))):
        return 0.6
    doc_toks = tokenize(" ".join(fields.values()))
    doc_bigrams = set(zip(doc_toks, doc_toks[1:]))
    q_bigrams = list(zip(q, q[1:]))
    hits = sum(1 for bg in q_bigrams if bg in doc_bigrams)
    return 0.5 * hits / len(q_bigrams) if q_bigrams else 0.0


def hashing_embedding_v2(text: str, dim: int = 512) -> list[float]:
    """Embedding hashing v2: unigrammi+bigrammi+char-trigrammi (fuzzy).

    I char n-grammi rendono il coseno robusto a typo/varianti
    morfologiche senza modello esterno. Deterministico (blake2b).
    """
    toks = _content_tokens(text)
    vec = [0.0] * dim
    if not toks or dim <= 0:
        return vec
    feats: Counter = Counter()
    for t, c in Counter(toks).items():
        feats[("w", t)] += c
        feats[("s", stem_lite(t))] += 0.5 * c
    for (a, b), c in Counter(zip(toks, toks[1:])).items():
        feats[("b", f"{a} {b}")] += 0.6 * c
    for gram, c in Counter(char_ngrams(text, 3)).items():
        feats[("c", gram)] += 0.25 * c
    for (kind, feat), count in feats.items():
        digest = hashlib.blake2b(f"{kind}:{feat}".encode(),
                                 digest_size=8).digest()
        h = int.from_bytes(digest, "little")
        vec[h % dim] += (1.0 if h >> 63 else -1.0) * (1.0 + math.log1p(count))
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm else vec


def simhash64(text: str) -> int:
    """SimHash 64-bit su token pesati TF: testi simili -> Hamming piccolo."""
    weights = [0.0] * 64
    for tok, count in Counter(_content_tokens(text)).items():
        h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8)
                           .digest(), "little")
        w = 1.0 + math.log(count)
        for bit in range(64):
            weights[bit] += w if (h >> bit) & 1 else -w
    out = 0
    for bit, w in enumerate(weights):
        if w > 0:
            out |= 1 << bit
    return out


def hamming64(a: int, b: int) -> int:
    return bin((a ^ b) & ((1 << 64) - 1)).count("1")


# ----------------------------------------------------------------------
# Fusione ranking + diversificazione MMR
# ----------------------------------------------------------------------
def rrf_fuse(rankings, weights=None, k: float = 60.0) -> list[tuple]:
    """Reciprocal Rank Fusion pesata su liste di id ordinate.

    Ritorna [(id, score)] ordinata; tie-break sull'id (str) per
    determinismo totale anche con id eterogenei.
    """
    rankings = [list(r or []) for r in rankings or []]
    weights = list(weights or [1.0] * len(rankings))
    scores: dict = {}
    for ranking, w in zip(rankings, weights):
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + w / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: (-kv[1], str(kv[0])))


def comb_fuse(score_lists, method: str = "mnz") -> list[tuple]:
    """CombSUM/CombMNZ su liste [(id, score)]: normalizza per lista."""
    total: dict = {}
    hits: Counter = Counter()
    for lst in score_lists or []:
        items = list(lst or [])
        if not items:
            continue
        mx = max(s for _, s in items) or 1.0
        for item, s in items:
            total[item] = total.get(item, 0.0) + max(0.0, s) / mx
            hits[item] += 1
    if method == "mnz":
        total = {i: s * hits[i] for i, s in total.items()}
    elif method != "sum":
        raise ValueError(f"method sconosciuto: {method}")
    return sorted(total.items(), key=lambda kv: (-kv[1], str(kv[0])))


def borda_fuse(rankings) -> list[tuple]:
    """Borda count: punti = N-rango per lista (N = lunghezza lista)."""
    scores: dict = {}
    for ranking in rankings or []:
        ranking = list(ranking or [])
        for rank, item in enumerate(ranking):
            scores[item] = scores.get(item, 0.0) + (len(ranking) - rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], str(kv[0])))


def mmr_rerank(results, relevance, lam: float = 0.7, top: int | None = None
               ) -> list[int]:
    """Maximal Marginal Relevance: indici ordinati bilanciando
    rilevanza e diversita (coseno embedding v2 tra documenti)."""
    results = list(results or [])
    relevance = list(relevance or [])
    if not results:
        return []
    embs = [hashing_embedding_v2(_doc_text(r) + " " +
                                 _field_texts(r).get("description", ""))
            for r in results]
    remaining = set(range(len(results)))
    chosen: list[int] = []
    limit = min(top or len(results), len(results))
    while remaining and len(chosen) < limit:
        best, best_key = None, None
        for i in remaining:
            redundancy = max((cosine(embs[i], embs[j]) for j in chosen),
                             default=0.0)
            score = lam * relevance[i] - (1.0 - lam) * max(0.0, redundancy)
            key = (score, relevance[i], -i)
            if best_key is None or key > best_key:
                best, best_key = i, key
        chosen.append(best)
        remaining.discard(best)
    return chosen


# ----------------------------------------------------------------------
# Dedup / clustering
# ----------------------------------------------------------------------
_TRACKING_PARAMS = frozenset(
    "utm_source utm_medium utm_campaign utm_term utm_content fbclid "
    "gclid ref si feature".split())


def canonical_url(url: str) -> str:
    """URL canonica: scheme/host minuscoli, niente www/tracking/fragment,
    slash finale rimosso, parametri ordinati. '' se url vuota."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    if "://" not in raw:
        raw = "https://" + raw
    parts = _urlparse.urlsplit(raw)
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    # YouTube: youtu.be/<id> == youtube.com/watch?v=<id>
    if host == "youtu.be" and parts.path.strip("/"):
        return f"youtube.com/watch?v={parts.path.strip('/').split('/')[0]}"
    query = [(k, v) for k, v in _urlparse.parse_qsl(parts.query)
             if k.lower() not in _TRACKING_PARAMS]
    query.sort()
    path = parts.path.rstrip("/") or "/"
    qs = _urlparse.urlencode(query)
    return host + path + (f"?{qs}" if qs else "")


def _result_key(result, fallback: int) -> str:
    return (canonical_url(str(_get(result, "url", "") or ""))
            or str(_get(result, "id", "") or f"idx:{fallback}"))


def cluster_results(results, threshold: float = 0.72) -> list[dict]:
    """Clustering near-duplicate (union-find): stessa URL canonica,
    SimHash titolo vicino (Hamming<=6) o Jaccard token titolo>=soglia.

    Ritorna cluster con rappresentante = primo elemento (ordine input,
    quindi il meglio rankato se l'input e gia ordinato).
    """
    results = list(results or [])
    n = len(results)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    titles = [str(_get(r, "title", "") or r if isinstance(r, str) else
                  _get(r, "title", "") or "") for r in results]
    token_sets = [set(_content_tokens(t)) for t in titles]
    hashes = [simhash64(t) for t in titles]
    urls = [canonical_url(str(_get(r, "url", "") or "")) for r in results]
    for i in range(n):
        for j in range(i + 1, n):
            if urls[i] and urls[i] == urls[j]:
                union(i, j)
            elif titles[i] and titles[j] and (
                    hamming64(hashes[i], hashes[j]) <= 6
                    or jaccard(token_sets[i], token_sets[j]) >= threshold):
                union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [{"representative": idxs[0], "members": idxs, "size": len(idxs)}
            for idxs in sorted(groups.values(), key=lambda v: v[0])]


def dedupe_results(results, threshold: float = 0.72) -> tuple[list, list[dict]]:
    """(risultati deduplicati in ordine, cluster). Annota duplicate_count
    sul rappresentante (dict o oggetto con attributo)."""
    results = list(results or [])
    clusters = cluster_results(results, threshold)
    kept = []
    for cluster in clusters:
        rep = results[cluster["representative"]]
        _set(rep, "duplicate_count", cluster["size"] - 1)
        _set(rep, "cluster_members", cluster["members"])
        kept.append(rep)
    return kept, clusters


# ----------------------------------------------------------------------
# Learning-to-rank: feature nominate e stabili (ordine = contratto)
# ----------------------------------------------------------------------
LTR_FEATURE_NAMES = (
    "bm25f_norm", "bm25_norm", "tfidf", "embedding", "embedding_v2",
    "phrase", "title_cover", "channel_cover", "desc_cover",
    "query_in_title", "title_len_norm", "desc_len_norm",
    "popolarita", "recency", "durata", "durata_intent_fit",
    "visione", "thumbnail", "provider_weight", "rl_norm",
    "cross_query_canale", "cross_query_popolarita", "exact_id_match",
    "bias",
)


def ltr_features(query: str, result, corpus=None,
                 provider_weight: float = 0.5, rl_raw: float = 0.0,
                 term_weights: dict | None = None) -> dict[str, float]:
    """Feature LTR in [0,1] (bias=1) per modelli lineari/GBM/bandit.

    Con corpus calcola BM25F/TF-IDF reali; senza, usa il solo documento
    (IDF degenere ma feature comunque definite e confrontabili).
    """
    docs = list(corpus) if corpus else [result]
    idx = next((i for i, d in enumerate(docs) if d is result), None)
    if idx is None:
        key = _result_key(result, -1)
        idx = next((i for i, d in enumerate(docs)
                    if _result_key(d, -2) == key), None)
    if idx is None:
        docs.append(result)
        idx = len(docs) - 1
    weights = term_weights or expand_query(query)["term_weights"]
    bm25f = bm25f_scores(query, docs, weights)[idx]
    bm25 = bm25_scores(query, docs)[idx]
    tfidf = tfidf_scores(query, docs, weights)[idx]
    fields = _field_texts(result)
    q = set(_content_tokens(query))

    def cover(text):
        toks = set(_content_tokens(text))
        return len(q & toks) / len(q) if q else 0.0

    cross = _cross_features(query, result, bm25f / (bm25f + 3.0),
                            cover(fields["channel"]))
    intent = detect_intent(query)
    duration = _get(result, "duration") or 0
    if intent["short"]:
        dur_fit = 1.0 if 0 < duration <= 90 else 0.2
    elif intent["long"]:
        dur_fit = min(1.0, duration / 1800.0) if duration else 0.4
    else:
        dur_fit = _duration_score(duration)
    rid = str(_get(result, "id", "") or "")
    feats = {
        "bm25f_norm": bm25f / (bm25f + 3.0),
        "bm25_norm": bm25 / (bm25 + 2.5),
        "tfidf": tfidf,
        "embedding": max(0.0, cosine(hashing_embedding(query),
                                     hashing_embedding(_doc_text(result)))),
        "embedding_v2": max(0.0, cosine(
            hashing_embedding_v2(query),
            hashing_embedding_v2(_doc_text(result) + " " +
                                 fields["description"]))),
        "phrase": phrase_score(query, result),
        "title_cover": cover(fields["title"]),
        "channel_cover": cover(fields["channel"]),
        "desc_cover": cover(fields["description"]),
        "query_in_title": 1.0 if query.strip().lower()
        and query.strip().lower() in fields["title"].lower() else 0.0,
        "title_len_norm": min(1.0, len(fields["title"]) / 100.0),
        "desc_len_norm": min(1.0, len(fields["description"]) / 500.0),
        "popolarita": _popolarity(_get(result, "views")),
        "recency": _recency(_get(result, "upload_date", "")),
        "durata": _duration_score(duration),
        "durata_intent_fit": dur_fit,
        "visione": max(0.0, min(1.0, float(
            _get(result, "vision_signal", 0.0) or 0.0))),
        "thumbnail": 1.0 if _get(result, "thumbnail") else 0.0,
        "provider_weight": max(0.0, min(1.0, float(provider_weight))),
        "rl_norm": (math.tanh(float(rl_raw or 0.0)) + 1.0) / 2.0,
        "cross_query_canale": cross["query_x_canale"],
        "cross_query_popolarita": cross["query_x_popolarita"],
        "exact_id_match": 1.0 if rid and rid.lower() in query.lower()
        else 0.0,
        "bias": 1.0,
    }
    return {name: round(float(feats[name]), 6)
            for name in LTR_FEATURE_NAMES}


def ltr_feature_vector(query: str, result, corpus=None, **kw) -> list[float]:
    feats = ltr_features(query, result, corpus, **kw)
    return [feats[name] for name in LTR_FEATURE_NAMES]


# Pesi lineari di default (somma ~1, bias escluso): prior dichiarati,
# sostituibili dai pesi appresi da ml_ranker.LogisticRanker.
LTR_DEFAULT_WEIGHTS = {
    "bm25f_norm": 0.20, "bm25_norm": 0.08, "tfidf": 0.12,
    "embedding": 0.06, "embedding_v2": 0.10, "phrase": 0.08,
    "title_cover": 0.08, "channel_cover": 0.03, "desc_cover": 0.03,
    "query_in_title": 0.04, "title_len_norm": 0.01, "desc_len_norm": 0.01,
    "popolarita": 0.03, "recency": 0.02, "durata": 0.01,
    "durata_intent_fit": 0.03, "visione": 0.02, "thumbnail": 0.01,
    "provider_weight": 0.03, "rl_norm": 0.04,
    "cross_query_canale": 0.02, "cross_query_popolarita": 0.01,
    "exact_id_match": 0.05, "bias": 0.0,
}


def linear_ltr_score(features: dict, weights: dict | None = None) -> dict:
    """Score lineare + contributi per feature (base dell'explain)."""
    w = {**LTR_DEFAULT_WEIGHTS, **(weights or {})}
    contrib = {k: w.get(k, 0.0) * float(features.get(k, 0.0))
               for k in LTR_FEATURE_NAMES}
    total = sum(contrib.values())
    return {"score": max(0.0, min(1.0, total)), "raw": total,
            "contributi": {k: round(v, 5) for k, v in contrib.items()}}


# ----------------------------------------------------------------------
# Provider weighting + bandit (UCB / Beta / LinUCB), feedback RL
# ----------------------------------------------------------------------
@dataclass
class ProviderStats:
    pulls: int = 0
    reward_sum: float = 0.0
    successes: float = 1.0   # prior Beta(1,1)
    failures: float = 1.0
    latency_ms_sum: float = 0.0
    errors: int = 0

    @property
    def mean_reward(self) -> float:
        return self.reward_sum / self.pulls if self.pulls else 0.5

    @property
    def beta_mean(self) -> float:
        return self.successes / (self.successes + self.failures)


class ProviderWeighter:
    """Pesi provider da feedback: media Beta + bonus UCB - penalita
    latenza/errori. Deterministico (niente Thompson sampling RNG):
    a parita vince il nome lessicografico minore."""

    def __init__(self, providers=(), exploration: float = 0.35):
        self.stats: dict[str, ProviderStats] = {
            str(p): ProviderStats() for p in providers}
        self.exploration = float(exploration)
        self.total_pulls = 0

    def _ensure(self, provider: str) -> ProviderStats:
        return self.stats.setdefault(str(provider), ProviderStats())

    def update(self, provider: str, reward: float,
               latency_ms: float | None = None, error: bool = False,
               decay: float = 1.0) -> None:
        """reward in [0,1] (click/download=1, skip=0, parziale in mezzo).
        decay<1 sconta la storia (drift dei provider nel tempo)."""
        st = self._ensure(provider)
        if decay < 1.0:
            st.successes = 1.0 + (st.successes - 1.0) * decay
            st.failures = 1.0 + (st.failures - 1.0) * decay
            st.reward_sum *= decay
            st.pulls = int(st.pulls * decay)
        r = max(0.0, min(1.0, float(reward)))
        st.pulls += 1
        self.total_pulls += 1
        st.reward_sum += r
        st.successes += r
        st.failures += 1.0 - r
        if latency_ms is not None:
            st.latency_ms_sum += max(0.0, float(latency_ms))
        if error:
            st.errors += 1

    def ucb(self, provider: str) -> float:
        st = self._ensure(provider)
        if st.pulls == 0:
            return 1.0  # esplora sempre un provider mai provato
        bonus = self.exploration * math.sqrt(
            math.log(self.total_pulls + 1) / st.pulls)
        latency_pen = 0.0
        if st.pulls:
            avg_ms = st.latency_ms_sum / st.pulls
            latency_pen = 0.05 * min(1.0, avg_ms / 5000.0)
        error_pen = 0.1 * (st.errors / st.pulls if st.pulls else 0.0)
        return max(0.0, min(1.5, st.beta_mean + bonus
                            - latency_pen - error_pen))

    def weights(self, providers=None) -> dict[str, float]:
        names = [str(p) for p in (providers or sorted(self.stats))]
        raw = {name: self.ucb(name) for name in names}
        total = sum(raw.values())
        if not total:
            return {name: 1.0 / len(names) for name in names} if names else {}
        return {name: raw[name] / total for name in names}

    def ranking(self, providers=None) -> list[str]:
        w = self.weights(providers)
        return sorted(w, key=lambda p: (-w[p], p))

    def to_dict(self) -> dict:
        return {"total_pulls": self.total_pulls,
                "exploration": self.exploration,
                "providers": {name: vars(st)
                              for name, st in sorted(self.stats.items())}}

    @classmethod
    def from_dict(cls, data: dict) -> "ProviderWeighter":
        obj = cls(exploration=(data or {}).get("exploration", 0.35))
        obj.total_pulls = int((data or {}).get("total_pulls", 0))
        for name, st in ((data or {}).get("providers") or {}).items():
            obj.stats[str(name)] = ProviderStats(**{
                k: st[k] for k in ProviderStats.__dataclass_fields__
                if k in st})
        return obj


def _mat_inverse(matrix: list[list[float]]) -> list[list[float]]:
    """Inversa Gauss-Jordan con pivot parziale (matrici piccole, LinUCB)."""
    n = len(matrix)
    aug = [list(map(float, row)) + [1.0 if i == j else 0.0
                                    for j in range(n)]
           for i, row in enumerate(matrix)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            raise ValueError("matrice singolare")
        aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        aug[col] = [v / div for v in aug[col]]
        for row in range(n):
            if row != col and aug[row][col]:
                factor = aug[row][col]
                aug[row] = [v - factor * p
                            for v, p in zip(aug[row], aug[col])]
    return [row[n:] for row in aug]


class LinUCBBandit:
    """Bandit contestuale LinUCB (Li et al.): per braccio A (dxd) e b,
    theta=A^-1 b, score=theta.x + alpha*sqrt(x^T A^-1 x). Pure Python,
    adatto a d<=~32 (feature LTR). Reward in [0,1] o reale."""

    def __init__(self, dim: int, alpha: float = 1.0, ridge: float = 1.0):
        if dim <= 0:
            raise ValueError("dim deve essere positiva")
        self.dim, self.alpha, self.ridge = dim, float(alpha), float(ridge)
        self._a: dict[str, list[list[float]]] = {}
        self._b: dict[str, list[float]] = {}
        self.pulls: Counter = Counter()

    def _ensure(self, arm: str) -> None:
        if arm not in self._a:
            self._a[arm] = [[self.ridge if i == j else 0.0
                             for j in range(self.dim)]
                            for i in range(self.dim)]
            self._b[arm] = [0.0] * self.dim

    def _check(self, x) -> list[float]:
        x = [float(v) for v in x]
        if len(x) != self.dim:
            raise ValueError(f"feature dim {len(x)} != {self.dim}")
        return x

    def score(self, arm: str, x) -> dict:
        x = self._check(x)
        self._ensure(str(arm))
        a_inv = _mat_inverse(self._a[str(arm)])
        theta = [sum(a_inv[i][j] * self._b[str(arm)][j]
                     for j in range(self.dim)) for i in range(self.dim)]
        mean = sum(t * v for t, v in zip(theta, x))
        var = sum(x[i] * a_inv[i][j] * x[j]
                  for i in range(self.dim) for j in range(self.dim))
        bonus = self.alpha * math.sqrt(max(0.0, var))
        return {"arm": str(arm), "mean": mean, "bonus": bonus,
                "ucb": mean + bonus, "pulls": self.pulls[str(arm)]}

    def choose(self, contexts: dict) -> dict:
        """contexts: {arm: feature_vector} -> braccio con UCB massimo."""
        if not contexts:
            raise ValueError("nessun braccio")
        scored = [self.score(arm, x) for arm, x in contexts.items()]
        return max(scored, key=lambda s: (s["ucb"], s["mean"]))

    def update(self, arm: str, x, reward: float) -> None:
        x = self._check(x)
        self._ensure(str(arm))
        a = self._a[str(arm)]
        for i in range(self.dim):
            for j in range(self.dim):
                a[i][j] += x[i] * x[j]
            self._b[str(arm)][i] += float(reward) * x[i]
        self.pulls[str(arm)] += 1

    def to_dict(self) -> dict:
        return {"dim": self.dim, "alpha": self.alpha, "ridge": self.ridge,
                "a": self._a, "b": self._b, "pulls": dict(self.pulls)}

    @classmethod
    def from_dict(cls, data: dict) -> "LinUCBBandit":
        obj = cls(int(data["dim"]), data.get("alpha", 1.0),
                  data.get("ridge", 1.0))
        obj._a = {k: [list(map(float, r)) for r in v]
                  for k, v in (data.get("a") or {}).items()}
        obj._b = {k: list(map(float, v))
                  for k, v in (data.get("b") or {}).items()}
        obj.pulls = Counter(data.get("pulls") or {})
        return obj


# ----------------------------------------------------------------------
# Metriche IR offline (valutazione ranking, A/B)
# ----------------------------------------------------------------------
def precision_at_k(relevances, k: int) -> float:
    rel = list(relevances or [])[:k]
    return sum(1 for r in rel if r > 0) / k if k > 0 else 0.0


def recall_at_k(relevances, k: int, total_relevant: int | None = None
                ) -> float:
    rel = list(relevances or [])
    total = total_relevant if total_relevant is not None else \
        sum(1 for r in rel if r > 0)
    return (sum(1 for r in rel[:k] if r > 0) / total) if total else 0.0


def mrr(relevances) -> float:
    for i, r in enumerate(relevances or [], 1):
        if r > 0:
            return 1.0 / i
    return 0.0


def average_precision(relevances) -> float:
    hits, total = 0, 0.0
    for i, r in enumerate(relevances or [], 1):
        if r > 0:
            hits += 1
            total += hits / i
    return total / hits if hits else 0.0


def dcg(relevances, k: int | None = None) -> float:
    rel = list(relevances or [])[:k] if k else list(relevances or [])
    return sum((2 ** float(r) - 1.0) / math.log2(i + 2)
               for i, r in enumerate(rel))


def ndcg(relevances, k: int | None = None) -> float:
    ideal = dcg(sorted(relevances or [], reverse=True), k)
    return dcg(relevances, k) / ideal if ideal else 0.0


def evaluate_ranking(ranked_ids, judgments: dict, k: int = 10) -> dict:
    """judgments: {id: rilevanza graduata}. Metriche @k complete."""
    rels = [float(judgments.get(i, 0.0)) for i in ranked_ids or []]
    total_rel = sum(1 for v in judgments.values() if v > 0)
    return {"precision_at_k": round(precision_at_k(rels, k), 4),
            "recall_at_k": round(recall_at_k(rels, k, total_rel), 4),
            "mrr": round(mrr(rels), 4),
            "map": round(average_precision(rels), 4),
            "ndcg_at_k": round(ndcg(rels, k), 4), "k": k,
            "relevant_total": total_rel}


# ----------------------------------------------------------------------
# Explainability + pipeline avanzata
# ----------------------------------------------------------------------
_FEATURE_LABELS_IT = {
    "bm25f_norm": "match testuale pesato per campo (BM25F)",
    "bm25_norm": "match testuale BM25", "tfidf": "similarita TF-IDF",
    "embedding": "embedding lessicale",
    "embedding_v2": "embedding fuzzy (char n-grammi)",
    "phrase": "frase/prossimita termini",
    "title_cover": "copertura query nel titolo",
    "channel_cover": "canale corrispondente",
    "desc_cover": "copertura query nella descrizione",
    "query_in_title": "query esatta nel titolo",
    "popolarita": "popolarita", "recency": "freschezza",
    "durata_intent_fit": "durata coerente con l'intento",
    "provider_weight": "affidabilita provider (feedback)",
    "rl_norm": "preferenza appresa (RL/feedback)",
    "exact_id_match": "id esatto nella query",
    "visione": "segnale visivo", "thumbnail": "thumbnail presente",
}


def explain_features(features: dict, weights: dict | None = None,
                     top: int = 5) -> dict:
    """Spiegazione: contributi ordinati, positivi/negativi, testo IT."""
    scored = linear_ltr_score(features, weights)
    contrib = scored["contributi"]
    ordered = sorted(contrib.items(), key=lambda kv: (-abs(kv[1]), kv[0]))
    reasons = []
    for name, value in ordered:
        if abs(value) < 0.005 or name == "bias":
            continue
        label = _FEATURE_LABELS_IT.get(name, name)
        reasons.append({
            "feature": name, "label": label,
            "value": round(float(features.get(name, 0.0)), 4),
            "contribution": value,
            "direction": "positivo" if value > 0 else "negativo"})
        if len(reasons) >= top:
            break
    text = "; ".join(
        f"{r['label']} ({r['contribution']:+.3f})" for r in reasons)
    return {"score": round(scored["score"], 4), "reasons": reasons,
            "text": text or "nessun segnale forte",
            "contributi": contrib}


def explain_result(query: str, result, corpus=None, **kw) -> dict:
    feats = ltr_features(query, result, corpus, **kw)
    out = explain_features(feats)
    out.update({"query": query,
                "title": str(_get(result, "title", "") or ""),
                "url": str(_get(result, "url", "") or ""),
                "features": feats,
                "matched_terms": sorted(
                    set(_content_tokens(query)) &
                    set(_content_tokens(_doc_text(result))))})
    return out


def advanced_rank(results, query: str, provider_weighter=None,
                  weights: dict | None = None, diversify: float = 0.0,
                  dedupe: bool = True, vocabulary=None,
                  rl_scores: dict | None = None) -> list:
    """Pipeline completa offline: expansion -> BM25F/TF-IDF/embedding
    -> feature LTR lineari -> fusione RRF dei sotto-ranking -> dedup
    -> MMR opzionale. Imposta score/score_breakdown/explain.

    diversify: lambda MMR in (0,1]; 0 = disattivata (pura rilevanza).
    rl_scores: {id-o-url: rl_raw} da agente RL/bandit esterno.
    """
    results = list(results or [])
    if not results:
        return results
    expansion = expand_query(query, vocabulary=vocabulary)
    term_weights = expansion["term_weights"]
    providers = [str(_get(r, "platform", "") or _get(r, "provider", "")
                     or "other") for r in results]
    pw = (provider_weighter.weights(sorted(set(providers)))
          if provider_weighter is not None else {})
    max_pw = max(pw.values()) if pw else 1.0
    scored = []
    for i, result in enumerate(results):
        provider_norm = (pw.get(providers[i], 0.0) / max_pw) if pw else 0.5
        rl_raw = 0.0
        if rl_scores:
            rl_raw = float(rl_scores.get(_result_key(result, i),
                                         rl_scores.get(
                                             str(_get(result, "id", "")),
                                             0.0)) or 0.0)
        feats = ltr_features(query, result, results,
                             provider_weight=provider_norm, rl_raw=rl_raw,
                             term_weights=term_weights)
        linear = linear_ltr_score(feats, weights)
        scored.append({"index": i, "result": result, "features": feats,
                       "linear": linear["score"],
                       "provider": providers[i],
                       "provider_weight": provider_norm})
    # Fusione RRF dei sotto-ranking (robustezza: un segnale rotto non
    # affonda il risultato se gli altri concordano).
    def ranking_by(key):
        return [s["index"] for s in sorted(
            scored, key=lambda s: (-s["features"][key], s["index"]))]
    fused = dict(rrf_fuse(
        [ranking_by("bm25f_norm"), ranking_by("tfidf"),
         ranking_by("embedding_v2"),
         [s["index"] for s in sorted(
             scored, key=lambda s: (-s["linear"], s["index"]))]],
        weights=[1.2, 1.0, 1.0, 1.5]))
    max_fused = max(fused.values()) if fused else 1.0
    for s in scored:
        s["rrf"] = fused.get(s["index"], 0.0) / max_fused
        s["final"] = max(0.0, min(1.0, 0.75 * s["linear"] + 0.25 * s["rrf"]))
    ordered = sorted(scored, key=lambda s: (
        -s["final"], str(_get(s["result"], "title", "") or ""),
        str(_get(s["result"], "url", "") or ""), s["index"]))
    if dedupe:
        kept_keys = set()
        deduped, clusters = dedupe_results(
            [s["result"] for s in ordered])
        kept_ids = {id(r) for r in deduped}
        ordered = [s for s in ordered if id(s["result"]) in kept_ids]
    else:
        clusters = []
    if diversify and 0.0 < diversify < 1.0 and len(ordered) > 1:
        relevance = [s["final"] for s in ordered]
        order_idx = mmr_rerank([s["result"] for s in ordered], relevance,
                               lam=diversify)
        ordered = [ordered[i] for i in order_idx]
    out = []
    for rank, s in enumerate(ordered, 1):
        result = s["result"]
        explain = explain_features(s["features"], weights)
        breakdown = {
            "motore": "avanzato-v2", "finale": round(s["final"], 4),
            "rank": rank, "lineare_ltr": round(s["linear"], 4),
            "rrf_norm": round(s["rrf"], 4),
            "componenti": {k: round(v, 4)
                           for k, v in s["features"].items()},
            "contributi": explain["contributi"],
            "provider": s["provider"],
            "provider_weight": round(s["provider_weight"], 4),
            "expansion_terms": expansion["terms"][:8],
            "explain": explain["text"], "reasons": explain["reasons"],
        }
        _set(result, "score", breakdown["finale"])
        _set(result, "score_breakdown", breakdown)
        _set(result, "explain", explain["text"])
        out.append(result)
    return out


__all__ = [
    "BETA_WEIGHTS", "tokenize", "bm25_scores", "hashing_embedding",
    "cosine", "beta_breakdown", "beta_rank", "compare_engines",
    "SYNONYMS", "FIELD_WEIGHTS", "LTR_FEATURE_NAMES",
    "LTR_DEFAULT_WEIGHTS", "stem_lite", "char_ngrams", "edit_distance",
    "jaccard", "dice", "correct_typos", "detect_intent", "expand_query",
    "rocchio_expand", "tfidf_vectors", "tfidf_scores", "sparse_cosine",
    "bm25f_scores", "phrase_score", "hashing_embedding_v2", "simhash64",
    "hamming64", "rrf_fuse", "comb_fuse", "borda_fuse", "mmr_rerank",
    "canonical_url", "cluster_results", "dedupe_results",
    "ltr_features", "ltr_feature_vector", "linear_ltr_score",
    "ProviderStats", "ProviderWeighter", "LinUCBBandit",
    "precision_at_k", "recall_at_k", "mrr", "average_precision",
    "dcg", "ndcg", "evaluate_ranking", "explain_features",
    "explain_result", "advanced_rank",
]
