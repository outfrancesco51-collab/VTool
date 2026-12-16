# -*- mode: python ; coding: utf-8 -*-
"""Spec PyInstaller di VTool (Windows + Linux, onefile, console).

Perche' una spec e non flag in CI:
- Niente --collect-submodules (ne' vtool ne' yt_dlp): collect importa ogni
  sottomodulo in fase di analisi ed e' fragile con dipendenze opzionali.
  I moduli vtool caricati dinamicamente (vtool/qa.py usa
  importlib.import_module(f"vtool.{n}")) sono elencati esplicitamente in
  HIDDEN_IMPORTS: se aggiungi un file in vtool/, aggiungilo anche qui.
- yt-dlp e numpy forniscono i propri hook PyInstaller: bastano gli
  hidden-import di compatibilita' gia' usati in precedenza.
- Le dipendenze pesanti/opzionali (torch, cv2, transformers, ...) sono
  importate solo lazy dal codice e NON sono in requirements.txt: sono
  escluse esplicitamente cosi' l'exe resta deterministico anche se la
  macchina di build le ha installate.
- UPX disattivato: su Windows e' una causa classica di falsi positivi
  antivirus e di exe che non partono.
- Icona: assets/icon.ico generata da tools/make_icon.py (richiede
  Pillow, ora in requirements.txt). Su Linux PyInstaller non usa .ico,
  quindi l'icona e' passata solo su Windows e solo se il file esiste.

Uso (dalla root del repo):
    python tools/make_icon.py
    python -m PyInstaller --clean --noconfirm installer/VTool.spec
"""
import os
import sys

# SPECPATH e' la cartella di questa spec (installer/): la root e' sopra.
ROOT = os.path.dirname(os.path.abspath(SPECPATH))

HIDDEN_IMPORTS = [
    # Moduli vtool (import dinamici inclusi: vedi vtool/qa.py).
    "vtool.advanced_search",
    "vtool.agent_loop",
    "vtool.all_in_one",
    "vtool.animation",
    "vtool.api",
    "vtool.cli",
    "vtool.computer_tools",
    "vtool.core",
    "vtool.drl",
    "vtool.enhance",
    "vtool.ensemble_rl",
    "vtool.frame_search",
    "vtool.hardware",
    "vtool.hybrid_agent",
    "vtool.image_gen",
    "vtool.images",
    "vtool.integrations",
    "vtool.lens",
    "vtool.ml_ranker",
    "vtool.music_player",
    "vtool.native_bridge",
    "vtool.providers",
    "vtool.qa",
    "vtool.quality",
    "vtool.query",
    "vtool.qwen_multimodal",
    "vtool.rag_chat",
    "vtool.rl",
    "vtool.scoring",
    "vtool.search_ai",
    "vtool.settings",
    "vtool.streaming",
    "vtool.tools_extra",
    "vtool.tts",
    "vtool.unsloth_module_service",
    "vtool.video_analysis",
    "vtool.vision",
    "vtool.vision_models",
    "vtool.vision_pro",
    "vtool.web",
    # yt-dlp: hook ufficiale + shim di compatibilita' caricati a runtime.
    "yt_dlp.compat._legacy",
    "yt_dlp.compat._deprecated",
]

# Opzionali pesanti, importati solo lazy: mai nell'exe di release.
EXCLUDES = [
    "torch",
    "cv2",
    "transformers",
    "diffusers",
    "unsloth",
    "ultralytics",
    "pytesseract",
    "gtts",
    "psutil",
    "tkinter",
]

# vtool/web.py legge <root>/assets/icon.svg: in onefile __file__ sta in
# _MEIPASS/vtool/, quindi l'asset va in _MEIPASS/assets/.
_icon_svg = os.path.join(ROOT, "assets", "icon.svg")
DATAS = [(_icon_svg, "assets")] if os.path.isfile(_icon_svg) else []

_icon_ico = os.path.join(ROOT, "assets", "icon.ico")
ICON = _icon_ico if (sys.platform == "win32" and os.path.isfile(_icon_ico)) else None

a = Analysis(
    [os.path.join(ROOT, "vtool_launcher.py")],
    pathex=[ROOT],
    binaries=[],
    datas=DATAS,
    hiddenimports=HIDDEN_IMPORTS,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name="VTool",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=ICON,
)
