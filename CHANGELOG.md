## 6.5.0.58
- Build fix: Pillow in requirements + CI build deps (make_icon.py importava PIL), AppId Inno Setup GUID valido (prima conteneva `VTOOL65057`), PyInstaller via `installer/VTool.spec` (hidden-import espliciti, niente `--collect-submodules`, icona generata prima della build, UPX off).
- CI: job Electron (Node 20, frontend typecheck/build, electron-builder `--dir`, ZIP Windows/Linux in release).
- Bootstrap senza Python (`bootstrap/bootstrap.bat|.ps1|.sh`): venv temporaneo se Python ≥ 3.11 presente, embeddable ufficiale python.org verificato su Windows altrimenti; conferma prima di ogni download (`--yes` per saltarla), pulizia automatica.
- TypeScript multi-page UI + party/music clients; Electron Anime Party window/menu.
- C++ extra header: RMS/peak/ZCR, frame diff, palette k-means, RRF, EMA + tests.
- Installer adds install dir (default C:\\VTool) to PATH (Inno registry + PowerShell user PATH).
- CI fix: PyInstaller asset copied not moved, so Inno Setup finds dist/VTool.exe.

## 6.5.0.57
- Windows installer (Inno Setup) default C:\VTool, selectable path, shortcuts, uninstaller; PowerShell fallback.

# Changelog

## 6.5.0
- All-in-one hub: game tools, local codegen, hardware planner (6GB VRAM), agent loop, advanced federated search, animation studio (OpenToonz/CSP/Procreate/Photoshop palettes, frame palette, RL colour finder yes/no/almost, xsheet/bundles).

# Changelog
## 0.5.2
ML PyTorch ranker, RAG chatbot, Openverse/Europeana, keyword boost,
Qwen3-VL abliterated catalog + local server frame search, PyInstaller
launcher fix.

## 6.5 TTS/API/QA
- TTS, API v2/v1, Strata/OpenCode, QA
