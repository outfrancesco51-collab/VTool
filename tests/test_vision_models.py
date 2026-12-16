import unittest
from vtool.vision_models import CATALOG, recommend, launch_commands
from vtool.frame_search import VisionConfig, search_from_frame, search_frame
class T(unittest.TestCase):
 def test_recommended_fits_8gb(self):
  r=recommend(8); self.assertLessEqual(r["recommended"]["vram_gb_8k"],7.6); self.assertTrue(r["recommended"]["abliterated"])
 def test_catalog_qwen3vl(self): self.assertIn("Qwen3-VL-8B",CATALOG[0].repo)
 def test_launch_env(self): self.assertIn("VTOOL_VISION_SERVER",launch_commands()["env"])
 def test_server_config(self):
  c=VisionConfig.from_env({"VTOOL_VISION_SERVER":"http://127.0.0.1:8080/v1/"}); self.assertTrue(c.configured); self.assertFalse(c.server_url.endswith("/"))
 def test_alias(self): self.assertIs(search_from_frame,search_frame)
if __name__=="__main__": unittest.main()
