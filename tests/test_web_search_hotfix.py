import re
import shutil
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from vtool.web import PAGE


def inline_script():
    scripts = re.findall(r"<script>(.*?)</script>", PAGE, re.S)
    assert scripts, "PAGE has no inline <script>"
    return scripts[-1]


class WebSearchHotfixTest(unittest.TestCase):
    def test_inline_script_has_no_duplicate_esc_declaration(self):
        # Regression 6.5.0.58: a second `const esc` killed the whole
        # inline script, so the browser search form never ran.
        script = inline_script()
        self.assertEqual(len(re.findall(r"\bconst\s+esc\s*=", script)), 1)
        self.assertIn('$("#f").addEventListener("submit"', script)
        self.assertIn("/api/search?q=", script)

    def test_inline_script_has_no_duplicate_top_level_declarations(self):
        # Any duplicated top-level const/let is a SyntaxError that
        # silently kills the whole inline script in the browser.
        script = inline_script()
        names = re.findall(r"(?m)^(?:const|let)\s+([A-Za-z_$][\w$]*)\s*=", script)
        duplicates = [n for n, c in Counter(names).items() if c > 1]
        self.assertEqual(duplicates, [])

    def test_inline_script_parses_with_node(self):
        node = shutil.which("node")
        if not node:
            self.skipTest("node not available for inline script syntax check")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "inline.js"
            path.write_text(inline_script(), encoding="utf-8")
            result = subprocess.run(
                [node, "--check", str(path)],
                capture_output=True, text=True, timeout=30,
            )
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
