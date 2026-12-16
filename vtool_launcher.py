"""Entry point PyInstaller (import assoluti, niente relative import)."""
import sys
from vtool.cli import main
if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
