"""Single source of truth for the VTool version (6.5.1.0).

Every Python surface imports ``__version__`` from here. Non-Python
surfaces that cannot import it (Inno Setup script, frontend
package.json, CI workflow artifact names) must carry the same literal
string; ``tests/test_v651.py`` fails if they drift apart.
"""

__version__ = "6.5.1.0"
VERSION = __version__
__all__ = ["__version__", "VERSION"]
