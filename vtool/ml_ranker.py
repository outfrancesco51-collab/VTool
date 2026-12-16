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
