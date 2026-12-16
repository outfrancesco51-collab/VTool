"""Entry point: `python -m vtool` e script PyInstaller.

PyInstaller esegue questo file come script top-level (niente package
padre), quindi l'import relativo fallisce con "attempted relative
import with no known parent package": in quel caso usa l'import
assoluto, valido perche' il package vtool e' raccolto nel bundle.
"""
try:
    from .cli import main
except ImportError:  # eseguito come script (PyInstaller / path diretto)
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from vtool.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
