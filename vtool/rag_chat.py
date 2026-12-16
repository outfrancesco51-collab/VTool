"""Chatbot RAG estrattivo su risultati/metadati VTool.

Indicizza titolo/canale/descrizione/piattaforma dei risultati (e
l'analisi Lens), recupera con TF-IDF coseno e risponde SOLO con
evidenze citate [n] + link esatto. Niente allucinazioni: se non
trova evidenze lo dice.
"""
from __future__ import annotations
import math,re
from collections import Counter
def _tok(t): return [w for w in re.findall(r"[a-z0-9à-ÿ]+",str(t or "").lower()) if len(w)>2]
class RagIndex:
    def __init__(self,results=None,lens=None):
        self.docs=[]
        for r in results or []:
            text=" ".join(str(r.get(k,"")) for k in ("title","channel","description","platform"))
            self.docs.append({"title":r.get("title",""),"channel":r.get("channel",""),
              "url":r.get("url",""),"platform":r.get("platform",""),"text":text})
        if lens:
            self.docs.append({"title":"Analisi immagine/video (Lens)","channel":"",
              "url":"","platform":"lens","text":str(lens.get("summary") or lens)[:2000]})
        df=Counter()
        for d in self.docs: df.update(set(_tok(d["text"])))
        n=max(1,len(self.docs)); self.idf={w:math.log(1+n/(1+c)) for w,c in df.items()}
        for d in self.docs:
            c=Counter(_tok(d["text"])); d["vec"]={w:(1+math.log(v))*self.idf.get(w,1) for w,v in c.items()}
            d["norm"]=math.sqrt(sum(v*v for v in d["vec"].values())) or 1
    def search(self,question,top_k=5):
        q=Counter(_tok(question)); qv={w:(1+math.log(c))*self.idf.get(w,1) for w,c in q.items()}
        qn=math.sqrt(sum(v*v for v in qv.values())) or 1; scored=[]
        for i,d in enumerate(self.docs):
            s=sum(qv[w]*d["vec"].get(w,0) for w in qv)/(qn*d["norm"])
            if question.lower() in d["text"].lower(): s+=0.25
            if any(w in d["channel"].lower() for w in q): s+=0.15
            if s>0: scored.append((s,i,d))
        return [{"score":round(s,4),"citation":i+1,**{k:d[k] for k in ("title","channel","url","platform")}} 
                for s,i,d in sorted(scored,reverse=True)[:top_k]]
    def answer(self,question,top_k=5):
        hits=self.search(question,top_k)
        if not hits:
            return {"answer":"Non ho evidenze nei risultati correnti per rispondere: fai prima una ricerca o carica un'immagine/video.","citations":[],"grounded":False}
        lines=[]
        for h in hits:
            lines.append(f"[{h['citation']}] {h['title']}" + (f" — {h['channel']}" if h["channel"] else "")
                         + (f" ({h['platform']})" if h["platform"] else "") + (f"\n{h['url']}" if h["url"] else ""))
        return {"answer":"Dai risultati/metadati indicizzati:\n"+"\n".join(lines),
                "citations":hits,"grounded":True,
                "note":"Risposta estrattiva RAG: solo evidenze citate, link esatti."}
    def save(self,path):
        import json,pathlib; pathlib.Path(path).write_text(json.dumps(
          [{k:d[k] for k in ("title","channel","url","platform","text")} for d in self.docs],ensure_ascii=False))
    @classmethod
    def load(cls,path):
        import json,pathlib; docs=json.loads(pathlib.Path(path).read_text())
        return cls([{"title":d["title"],"channel":d["channel"],"url":d["url"],
                     "platform":d["platform"],"description":d["text"]} for d in docs])
def rag_answer(question,results=None,lens=None): return RagIndex(results,lens).answer(question)
__all__=["RagIndex","rag_answer"]
