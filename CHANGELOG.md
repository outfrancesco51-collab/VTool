## 6.5.0.61
- **Deep Reinforcement Learning** system expanded (hybrid tabular RL + DQN/DRL + PPO under meta-controller, stronger reward shaping and calibration).
- **Site rewrite from zero**: web UI / backend paths that were broken have been rewritten and rebuilt from scratch.
- **Lens improved ~80%**: reverse search now studies the full subject / scene (person + foreground object, composition, context) for faster and more accurate source matching — not facial recognition / person identification.
- Reverse-search behaviour inspired by public reverse-image workflows (e.g. multi-source ranking like sherlocksearch.com style pipelines) while remaining local-first and privacy-preserving: objects, scene, visible text and presence only; no face ID.
- **build.yaml**: Raspberry Pi (arm64 / aarch64) support added in the new CI builds.
- **Standalone C++ app** arrives: native core with modern UI (Dear ImGui or equivalent modern toolkit), intended as true standalone binary.
- **Chat / Anime Party** ported with WebRTC (screen share, video previews improved).
- **Electron** remains standalone and gains the same WebRTC party / screen-sharing path.
- **Hub All-in-one** continues to land with more advanced Game Asset tools and local code-generation helpers.
- Video preview pipeline polished.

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
