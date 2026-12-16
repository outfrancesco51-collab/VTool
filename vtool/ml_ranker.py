"""ML ranker custom PyTorch (.pt) con fallback numpy.

Impara dai feedback (query, risultato, label 0/1) a stimare P(click
giusto) e riordina i risultati preservando il link esatto. Se torch
non c'e', stessa architettura MLP in numpy puro (pesi .npz/json).
Nessun download, nessun riconoscimento facciale: solo metadati.
"""
from __future__ import annotations
import json, math, os, re
from pathlib import Path
PLATFORMS=["youtube","dailymotion","peertube","archive","commons","nasa","loc","soundcloud","openverse","other"]
def _tok(t): return set(re.findall(r"[a-z0-9à-ÿ]+",str(t or "").lower()))
def features(query,result):
    q=_tok(query); title=str(result.get("title","")); desc=str(result.get("description",""))
    tt,dt,ct=_tok(title),_tok(desc),_tok(result.get("channel",""))
    inter=lambda s: len(q&s)/max(1,len(q))
    views=result.get("views") or 0; dur=result.get("duration") or 0
    f=[inter(tt),inter(dt),inter(ct),1.0 if query.lower() in title.lower() and query else 0,
       min(1,len(title)/100),math.log1p(max(0,views))/20,min(1,dur/3600),
       1.0 if result.get("thumbnail") else 0, float(result.get("score") or 0)]
    plat=str(result.get("platform","other")).lower()
    f+=[1.0 if plat==p else 0.0 for p in PLATFORMS]
    return f
DIM=len(features("",{}))
def _sigmoid(x): return 1/(1+math.exp(-max(-30,min(30,x))))
class NumpyMLP:
    def __init__(self,hidden=32,seed=7):
        import numpy as np; rng=np.random.default_rng(seed)
        self.W1=rng.normal(0,.3,(DIM,hidden));self.b1=np.zeros(hidden)
        self.W2=rng.normal(0,.3,(hidden,1));self.b2=np.zeros(1)
    def forward(self,X):
        import numpy as np; h=np.tanh(X@self.W1+self.b1); return 1/(1+np.exp(-(h@self.W2+self.b2))),h
    def train(self,X,y,epochs=300,lr=.05):
        import numpy as np
        for _ in range(epochs):
            p,h=self.forward(X); d=(p-y)/len(y)
            gW2=h.T@d; gb2=d.sum(0); dh=(d@self.W2.T)*(1-h*h)
            self.W2-=lr*gW2;self.b2-=lr*gb2;self.W1-=lr*(X.T@dh);self.b1-=lr*dh.sum(0)
        return float(((p.ravel()>=.5)==y.ravel()).mean())
    def save(self,path):
        import numpy as np; np.savez(path,W1=self.W1,b1=self.b1,W2=self.W2,b2=self.b2)
    @classmethod
    def load(cls,path):
        import numpy as np; d=np.load(path);m=cls(d["W1"].shape[1])
        m.W1,m.b1,m.W2,m.b2=d["W1"],d["b1"],d["W2"],d["b2"];return m
def torch_available():
    try:
        import torch; return True
    except Exception: return False
def train_ranker(examples,path="~/.vtool/ranker.pt",epochs=300):
    """examples: [{query,result,label}]. Salva .pt se torch, else .npz."""
    import numpy as np
    X=np.array([features(e["query"],e["result"]) for e in examples],dtype="float64")
    y=np.array([[float(e["label"])] for e in examples],dtype="float64")
    path=str(Path(path).expanduser()); Path(path).parent.mkdir(parents=True,exist_ok=True)
    if torch_available():
        import torch; torch.manual_seed(7)
        net=torch.nn.Sequential(torch.nn.Linear(DIM,32),torch.nn.Tanh(),torch.nn.Linear(32,1))
        opt=torch.optim.Adam(net.parameters(),lr=.01); lossf=torch.nn.BCEWithLogitsLoss()
        Xt,yt=torch.tensor(X,dtype=torch.float32),torch.tensor(y,dtype=torch.float32)
        for _ in range(epochs):
            opt.zero_grad(); loss=lossf(net(Xt),yt); loss.backward(); opt.step()
        acc=float(((torch.sigmoid(net(Xt))>=.5)==(yt>=.5)).float().mean())
        torch.save({"state_dict":net.state_dict(),"dim":DIM,"hidden":32,"platforms":PLATFORMS},path)
        return {"backend":"pytorch","path":path,"accuracy":acc,"examples":len(examples)}
    m=NumpyMLP(); acc=m.train(X,y,epochs=epochs)
    out=path if path.endswith(".npz") else path+".npz"; m.save(out)
    return {"backend":"numpy-fallback","path":out,"accuracy":acc,"examples":len(examples),
            "note":"torch assente: installa torch per il .pt nativo"}
def predict_scores(query,results,path="~/.vtool/ranker.pt"):
    import numpy as np
    X=np.array([features(query,r) for r in results],dtype="float64") if results else np.zeros((0,DIM))
    p=str(Path(path).expanduser())
    if torch_available() and os.path.isfile(p):
        import torch; ck=torch.load(p,map_location="cpu",weights_only=True)
        net=torch.nn.Sequential(torch.nn.Linear(ck["dim"],ck["hidden"]),torch.nn.Tanh(),torch.nn.Linear(ck["hidden"],1))
        net.load_state_dict(ck["state_dict"]);net.eval()
        with torch.no_grad(): return [float(x) for x in torch.sigmoid(net(torch.tensor(X,dtype=torch.float32))).ravel()]
    npz=p if p.endswith(".npz") else p+".npz"
    if os.path.isfile(npz):
        m=NumpyMLP.load(npz); return [float(x) for x in m.forward(X)[0].ravel()]
    return [_sigmoid(3*f[0]+f[2]+f[3]-.5) for f in X]  # euristica dichiarata
def rank_results(query,results,path="~/.vtool/ranker.pt"):
    scores=predict_scores(query,results,path); out=[]
    for r,s in zip(results,scores):
        item=dict(r); item["ml_score"]=round(s,4); item["url"]=r.get("url",""); out.append(item)
    return sorted(out,key=lambda r:-r["ml_score"])
__all__=["features","train_ranker","predict_scores","rank_results","torch_available","DIM"]


# ======================================================================
# ML v2 pure-Python (nessuna dipendenza obbligatoria: numpy/torch
# restano opzionali per il percorso storico sopra). Feature ricche,
# regressione logistica L2, pairwise RankNet, gradient boosting su
# stump, validazione e metriche. Tutto deterministico (seed fissi,
# niente shuffle non seminato).
# ======================================================================
import random as _random
from collections import Counter as _Counter

FEATURE_NAMES_V2 = (
    "title_cover", "desc_cover", "channel_cover", "query_in_title",
    "query_in_desc", "phrase_title", "first_token_match",
    "title_len_norm", "desc_len_norm", "log_views", "duration_norm",
    "has_thumbnail", "base_score", "token_jaccard_title",
    "char_trigram_dice", "stem_cover", "synonym_cover",
    "title_digit_match", "channel_in_query", "platform_known",
) + tuple(f"platform_{p}" for p in PLATFORMS)
DIM_V2 = len(FEATURE_NAMES_V2)


def features_v2(query, result):
    """Feature v2 nominate (ordine = FEATURE_NAMES_V2), valori ~[0,1].

    Usa scoring.py per stem/sinonimi/frase se importabile; fallback
    locale identico per i pezzi critici, cosi il modulo resta autonomo.
    """
    result = result or {}
    try:
        from .scoring import SYNONYMS, phrase_score, stem_lite, tokenize
    except Exception:  # pragma: no cover - scoring e nello stesso pkg
        SYNONYMS, stem_lite = {}, lambda t: t
        tokenize = lambda t: sorted(_tok(t))
        phrase_score = lambda q, r: 0.0
    q_toks = tokenize(query or "")
    q = set(q_toks)
    title = str(result.get("title", "") or "")
    desc = str(result.get("description", "") or result.get("snippet", "")
               or "")
    channel = str(result.get("channel", "") or "")
    tt, dt, ct = set(tokenize(title)), set(tokenize(desc)), \
        set(tokenize(channel))
    cover = lambda s: len(q & s) / max(1, len(q))
    syn = set()
    for t in q:
        syn.update(SYNONYMS.get(t, ()))
    stems_q = {stem_lite(t) for t in q}
    stems_t = {stem_lite(t) for t in tt}
    tri = lambda s: {s[i:i + 3] for i in range(max(0, len(s) - 2))}
    q_tri, t_tri = tri(" ".join(q_toks)), tri(" ".join(tokenize(title)))
    dice_tri = (2 * len(q_tri & t_tri) / (len(q_tri) + len(t_tri))
                if q_tri and t_tri else 0.0)
    views = result.get("views") or 0
    dur = result.get("duration") or 0
    plat = str(result.get("platform", "other") or "other").lower()
    f = [
        cover(tt), cover(dt), cover(ct),
        1.0 if query and query.lower() in title.lower() else 0.0,
        1.0 if query and query.lower() in desc.lower() else 0.0,
        phrase_score(query or "", result),
        1.0 if q_toks and tokenize(title)[:1] == q_toks[:1] else 0.0,
        min(1.0, len(title) / 100.0), min(1.0, len(desc) / 500.0),
        min(1.0, math.log1p(max(0, views)) / 18.0),
        min(1.0, dur / 3600.0),
        1.0 if result.get("thumbnail") else 0.0,
        max(0.0, min(1.0, float(result.get("score") or 0.0))),
        len(q & tt) / len(q | tt) if q or tt else 0.0,
        dice_tri,
        len(stems_q & stems_t) / max(1, len(stems_q)),
        len(syn & tt) / max(1, len(syn)) if syn else 0.0,
        1.0 if {t for t in q if t.isdigit()}
        and {t for t in q if t.isdigit()} <= tt else 0.0,
        1.0 if channel and channel.lower() in (query or "").lower()
        else 0.0,
        1.0 if plat in PLATFORMS and plat != "other" else 0.0,
    ]
    f += [1.0 if plat == p else 0.0 for p in PLATFORMS]
    return [round(float(v), 6) for v in f]


def _xy(examples, feat_fn=features_v2):
    X = [feat_fn(e["query"], e["result"]) for e in examples]
    y = [max(0.0, min(1.0, float(e["label"]))) for e in examples]
    return X, y


def logloss(y, p):
    eps = 1e-12
    return -sum(yi * math.log(max(eps, pi))
                + (1 - yi) * math.log(max(eps, 1 - pi))
                for yi, pi in zip(y, p)) / max(1, len(y))


def auc(y, p):
    """AUC Mann-Whitney con gestione pareggi (0.5 se una sola classe)."""
    pos = [pi for yi, pi in zip(y, p) if yi >= 0.5]
    neg = [pi for yi, pi in zip(y, p) if yi < 0.5]
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if a > b else 0.5 if a == b else 0.0
               for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def accuracy(y, p):
    return (sum(1 for yi, pi in zip(y, p) if (pi >= 0.5) == (yi >= 0.5))
            / max(1, len(y)))


class LogisticRanker:
    """Regressione logistica L2 pure-Python (SGD deterministico).

    Pesi iniziali = prior sulle prime feature testuali, cosi anche con
    zero training il ranking e sensato e dichiarato.
    """

    def __init__(self, dim=DIM_V2, l2=1e-3, lr=0.3):
        self.dim, self.l2, self.lr = dim, float(l2), float(lr)
        self.weights = [0.0] * dim
        for i, w in enumerate((1.6, 0.5, 0.7, 1.2, 0.3, 1.0)):
            if i < dim:
                self.weights[i] = w
        self.bias = -1.2
        self.trained_examples = 0

    def predict_one(self, x):
        z = self.bias + sum(w * v for w, v in zip(self.weights, x))
        return _sigmoid(z)

    def predict(self, X):
        return [self.predict_one(x) for x in X]

    def fit(self, X, y, epochs=200):
        idx = list(range(len(X)))
        rng = _random.Random(7)
        for epoch in range(epochs):
            rng.shuffle(idx)
            rate = self.lr / (1.0 + epoch * 0.02)
            for i in idx:
                err = self.predict_one(X[i]) - y[i]
                for j in range(self.dim):
                    grad = err * X[i][j] + self.l2 * self.weights[j]
                    self.weights[j] -= rate * grad
                self.bias -= rate * err
        self.trained_examples = len(X)
        p = self.predict(X)
        return {"accuracy": accuracy(y, p), "auc": auc(y, p),
                "logloss": logloss(y, p), "examples": len(X)}

    def explain(self, x, names=FEATURE_NAMES_V2, top=5):
        contrib = sorted(
            ((names[j] if j < len(names) else f"f{j}",
              self.weights[j] * x[j]) for j in range(self.dim)),
            key=lambda kv: (-abs(kv[1]), kv[0]))
        return [{"feature": n, "contribution": round(c, 4)}
                for n, c in contrib[:top] if abs(c) > 1e-6]

    def to_dict(self):
        return {"model": "logistic-v2", "dim": self.dim,
                "weights": self.weights, "bias": self.bias,
                "feature_names": list(FEATURE_NAMES_V2[:self.dim]),
                "trained_examples": self.trained_examples}

    @classmethod
    def from_dict(cls, data):
        obj = cls(dim=int(data["dim"]))
        obj.weights = [float(w) for w in data["weights"]]
        obj.bias = float(data["bias"])
        obj.trained_examples = int(data.get("trained_examples", 0))
        return obj

    def save(self, path):
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return str(p)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(
            Path(path).expanduser().read_text(encoding="utf-8")))


class PairwiseRanker(LogisticRanker):
    """RankNet-lite: minimizza log(1+exp(-(s_pos-s_neg))) sulle coppie
    (rilevante, non rilevante) della stessa query; fallback a coppie
    globali se le query non si ripetono. Ottimizza l'ordine, non la
    calibrazione: predict resta una sigmoide monotona nello score."""

    def fit_pairs(self, examples, epochs=120):
        groups = {}
        for e in examples:
            groups.setdefault(e["query"], []).append(e)
        pairs = []
        for group in groups.values():
            pos = [e for e in group if float(e["label"]) >= 0.5]
            neg = [e for e in group if float(e["label"]) < 0.5]
            pairs += [(p, n) for p in pos for n in neg]
        if not pairs:  # query tutte distinte: coppie globali
            pos = [e for e in examples if float(e["label"]) >= 0.5]
            neg = [e for e in examples if float(e["label"]) < 0.5]
            pairs = [(p, n) for p in pos for n in neg]
        if not pairs:
            raise ValueError("servono esempi positivi e negativi")
        cache = {id(e): features_v2(e["query"], e["result"])
                 for pair in pairs for e in pair}
        rng = _random.Random(11)
        for epoch in range(epochs):
            rng.shuffle(pairs)
            rate = self.lr / (1.0 + epoch * 0.02)
            for pos_e, neg_e in pairs:
                xp, xn = cache[id(pos_e)], cache[id(neg_e)]
                diff = [a - b for a, b in zip(xp, xn)]
                margin = sum(w * d for w, d in zip(self.weights, diff))
                grad_scale = -_sigmoid(-margin)  # d loss / d margin
                for j in range(self.dim):
                    self.weights[j] -= rate * (
                        grad_scale * diff[j] + self.l2 * self.weights[j])
        self.trained_examples = len(examples)
        X, y = _xy(examples)
        p = self.predict(X)
        correct = sum(1 for a, b in pairs
                      if self.predict_one(cache[id(a)])
                      > self.predict_one(cache[id(b)]))
        return {"pairs": len(pairs),
                "pairwise_accuracy": correct / len(pairs),
                "auc": auc(y, p), "accuracy": accuracy(y, p),
                "examples": len(examples)}


class StumpBoostRanker:
    """Gradient boosting su decision stump (log-loss), pure Python.

    Ogni stump: feature+soglia che minimizza SSE sui residui; shrinkage
    lr. Interpretabile: gli stump sono elencabili in explain().
    """

    def __init__(self, dim=DIM_V2, rounds=60, lr=0.15):
        self.dim, self.rounds, self.lr = dim, int(rounds), float(lr)
        self.base = 0.0
        self.stumps = []  # (feature, threshold, left, right)
        self.trained_examples = 0

    def _raw_one(self, x):
        total = self.base
        for feat, thr, left, right in self.stumps:
            total += self.lr * (left if x[feat] <= thr else right)
        return total

    def predict_one(self, x):
        return _sigmoid(self._raw_one(x))

    def predict(self, X):
        return [self.predict_one(x) for x in X]

    def fit(self, X, y):
        if not X:
            raise ValueError("nessun esempio")
        mean = min(0.99, max(0.01, sum(y) / len(y)))
        self.base = math.log(mean / (1 - mean))
        raw = [self.base] * len(X)
        for _ in range(self.rounds):
            resid = [yi - _sigmoid(r) for yi, r in zip(y, raw)]
            best = None
            for feat in range(self.dim):
                values = sorted({row[feat] for row in X})
                thresholds = [values[0] - 1e-9] + [
                    (a + b) / 2 for a, b in zip(values, values[1:])]
                for thr in thresholds:
                    left = [resid[i] for i in range(len(X))
                            if X[i][feat] <= thr]
                    right = [resid[i] for i in range(len(X))
                             if X[i][feat] > thr]
                    if not left or not right:
                        continue
                    lm, rm = sum(left) / len(left), sum(right) / len(right)
                    sse = (sum((v - lm) ** 2 for v in left)
                           + sum((v - rm) ** 2 for v in right))
                    if best is None or sse < best[0]:
                        best = (sse, feat, thr, lm, rm)
            if best is None:
                break
            _, feat, thr, lm, rm = best
            self.stumps.append((feat, thr, lm, rm))
            for i in range(len(X)):
                raw[i] += self.lr * (lm if X[i][feat] <= thr else rm)
        self.trained_examples = len(X)
        p = self.predict(X)
        return {"accuracy": accuracy(y, p), "auc": auc(y, p),
                "logloss": logloss(y, p), "stumps": len(self.stumps),
                "examples": len(X)}

    def explain(self, top=8):
        counts = _Counter(feat for feat, *_ in self.stumps)
        return [{"feature": FEATURE_NAMES_V2[f] if f < DIM_V2 else f"f{f}",
                 "stumps": c} for f, c in counts.most_common(top)]

    def to_dict(self):
        return {"model": "stump-boost-v2", "dim": self.dim,
                "base": self.base, "lr": self.lr,
                "stumps": [list(s) for s in self.stumps],
                "trained_examples": self.trained_examples}

    @classmethod
    def from_dict(cls, data):
        obj = cls(dim=int(data["dim"]), lr=float(data.get("lr", 0.15)))
        obj.base = float(data["base"])
        obj.stumps = [(int(f), float(t), float(l), float(r))
                      for f, t, l, r in data.get("stumps", [])]
        obj.trained_examples = int(data.get("trained_examples", 0))
        return obj

    def save(self, path):
        p = Path(path).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict()), encoding="utf-8")
        return str(p)

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(
            Path(path).expanduser().read_text(encoding="utf-8")))


_MODELS = {"logistic": LogisticRanker, "pairwise": PairwiseRanker,
           "boost": StumpBoostRanker}


def load_model_v2(path):
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    kind = str(data.get("model", ""))
    if kind.startswith("stump"):
        return StumpBoostRanker.from_dict(data)
    return (PairwiseRanker if kind.startswith("pairwise")
            else LogisticRanker).from_dict(data)


def balance_examples(examples, max_ratio=3.0):
    """Downsample deterministico della classe maggioritaria (ratio max)
    + dedup (query,url): dataset feedback spesso sbilanciati."""
    seen, unique = set(), []
    for e in examples or []:
        key = (e.get("query", ""),
               str((e.get("result") or {}).get("url", "")))
        if key not in seen:
            seen.add(key)
            unique.append(e)
    pos = [e for e in unique if float(e["label"]) >= 0.5]
    neg = [e for e in unique if float(e["label"]) < 0.5]
    if pos and neg:
        cap = int(max(len(pos), len(neg)) and
                  min(len(pos), len(neg)) * max_ratio)
        pos, neg = pos[:max(cap, len(pos)) if len(pos) <= len(neg)
                   else cap], neg[:max(cap, len(neg))
                                   if len(neg) <= len(pos) else cap]
    return pos + neg


def train_ranker_v2(examples, path="~/.vtool/ranker-v2.json",
                    model="logistic", epochs=200, balance=True):
    """Addestra un modello v2 pure-Python e lo salva JSON (niente .pt)."""
    if model not in _MODELS:
        raise ValueError(f"model sconosciuto: {model} ({sorted(_MODELS)})")
    data = balance_examples(examples) if balance else list(examples)
    if len(data) < 2:
        raise ValueError("servono almeno 2 esempi")
    net = _MODELS[model]()
    if model == "pairwise":
        metrics = net.fit_pairs(data, epochs=epochs)
    elif model == "boost":
        X, y = _xy(data)
        metrics = net.fit(X, y)
    else:
        X, y = _xy(data)
        metrics = net.fit(X, y, epochs=epochs)
    saved = net.save(path)
    return {"backend": f"pure-python-{model}", "path": saved,
            "examples": len(data), "dim": DIM_V2, **metrics}


def predict_scores_v2(query, results, path="~/.vtool/ranker-v2.json"):
    """Score v2; senza modello salvato usa i prior dichiarati logistici."""
    p = Path(path).expanduser()
    model = load_model_v2(p) if p.is_file() else LogisticRanker()
    return [round(model.predict_one(features_v2(query, r)), 6)
            for r in results or []]


def rank_results_v2(query, results, path="~/.vtool/ranker-v2.json",
                    explain=False):
    p = Path(path).expanduser()
    model = load_model_v2(p) if p.is_file() else LogisticRanker()
    out = []
    for r in results or []:
        item = dict(r)
        feats = features_v2(query, r)
        item["ml_score"] = round(model.predict_one(feats), 4)
        item["url"] = r.get("url", "")
        if explain and hasattr(model, "explain"):
            try:
                item["ml_explain"] = model.explain(feats)
            except TypeError:
                item["ml_explain"] = model.explain()
        out.append(item)
    return sorted(out, key=lambda r: (-r["ml_score"],
                                      str(r.get("title", "")),
                                      str(r.get("url", ""))))


def cross_validate(examples, model="logistic", folds=5, epochs=120):
    """K-fold deterministico stratificato (round-robin per classe)."""
    data = list(examples or [])
    if folds < 2 or len(data) < folds:
        raise ValueError("dati insufficienti per la cross-validation")
    pos = [e for e in data if float(e["label"]) >= 0.5]
    neg = [e for e in data if float(e["label"]) < 0.5]
    buckets = [[] for _ in range(folds)]
    for i, e in enumerate(pos + neg):
        buckets[i % folds].append(e)
    # stratificazione vera: distribuisci le classi separatamente
    buckets = [[] for _ in range(folds)]
    for cls in (pos, neg):
        for i, e in enumerate(cls):
            buckets[i % folds].append(e)
    fold_metrics = []
    for f in range(folds):
        test = buckets[f]
        train = [e for i, b in enumerate(buckets) if i != f for e in b]
        if not test or not train:
            continue
        net = _MODELS[model]()
        if model == "pairwise":
            net.fit_pairs(train, epochs=epochs)
        elif model == "boost":
            net.fit(*_xy(train))
        else:
            net.fit(*_xy(train), epochs=epochs)
        X, y = _xy(test)
        p = net.predict(X)
        fold_metrics.append({"fold": f, "n": len(test),
                             "auc": auc(y, p), "accuracy": accuracy(y, p),
                             "logloss": logloss(y, p)})
    mean = lambda k: (sum(m[k] for m in fold_metrics)
                      / max(1, len(fold_metrics)))
    return {"model": model, "folds": fold_metrics,
            "mean_auc": round(mean("auc"), 4),
            "mean_accuracy": round(mean("accuracy"), 4),
            "mean_logloss": round(mean("logloss"), 4)}


__all__ += ["features_v2", "FEATURE_NAMES_V2", "DIM_V2",
            "LogisticRanker", "PairwiseRanker", "StumpBoostRanker",
            "train_ranker_v2", "predict_scores_v2", "rank_results_v2",
            "load_model_v2", "balance_examples", "cross_validate",
            "auc", "logloss", "accuracy"]
