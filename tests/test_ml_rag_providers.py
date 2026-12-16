import unittest, tempfile, os, importlib.util
from vtool.ml_ranker import train_ranker, rank_results, features
from vtool.rag_chat import rag_answer
from vtool.providers import parse_openverse, parse_europeana, DEFAULT_SITES
from vtool.query import keyword_boost_plan
from vtool.vision_models import compare_qwen3_vs_25
class T(unittest.TestCase):
 @unittest.skipUnless(importlib.util.find_spec("numpy"),
                      "numpy richiesto dal ML ranker (in requirements.txt)")
 def test_ml_train_rank(self):
  ex=[{"query":"conan film","result":{"title":"Conan film completo","channel":"x","url":"https://a/1","platform":"youtube","views":1000},"label":1},
      {"query":"conan film","result":{"title":"ricetta pasta","channel":"y","url":"https://a/2","platform":"youtube"},"label":0}]*20
  with tempfile.TemporaryDirectory() as d:
   r=train_ranker(ex,os.path.join(d,"ranker.pt"),epochs=200); self.assertGreater(r["accuracy"],.8)
   ranked=rank_results("conan film",[e["result"] for e in ex[:2]],os.path.join(d,"ranker.pt"))
   self.assertEqual(ranked[0]["url"],"https://a/1")
 def test_rag_cites(self):
  a=rag_answer("conan autore",[{"title":"Conan film","channel":"CanaleX","url":"https://a/1","platform":"youtube"}])
  self.assertTrue(a["grounded"]); self.assertIn("https://a/1",a["answer"])
 def test_providers(self):
  self.assertIn("openverse",DEFAULT_SITES)
  self.assertEqual(parse_openverse({"results":[{"title":"t","foreign_landing_url":"https://x"}]})[0]["platform"],"openverse")
  self.assertEqual(parse_europeana({"items":[{"title":["t"],"guid":"https://y"}]})[0]["url"],"https://y")
 def test_keyword_boost(self): self.assertTrue(any("intitle" in v["query"] for v in keyword_boost_plan("conan film")))
 def test_compare(self): self.assertEqual(compare_qwen3_vs_25()["winner"],"Qwen3-VL")
if __name__=="__main__": unittest.main()
