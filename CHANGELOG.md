## 6.5.1.0
- **Dynamic vision weight** (beta scoring): analysed thumbnails up to 0.12 by confidence/detections, unanalysed 0 with renormalisation; breakdown exposes `pesi`/`pesi_base`/`visione_affidabilita`.
- **A/B logging** (`vtool/ab_logging.py`): stable-vs-beta JSONL locally, query hashed only, win-rate/reward aggregation for weight calibration.
- **Single version source** `vtool/version.py`; installer/frontend aligned, drift test. Branch updated over main (hotfix `const esc` included).
- **README from scratch x10 languages**: en/de/it/fr/es/ar/hi/pt/ja/zh with selector and honest limits.
- **vtool-VL-S / M / XL** — three ML+Vision catalog variants (edge → workstation). Huge weights are catalog metadata only; **never auto-downloaded** (`VTOOL_VL_*_WEIGHTS`). Docs: `docs/VL_VARIANTS.md`.
- **Separate text + vision towers** — `TextSearchModel` (name/entity/intent, multi-pass queries) and `VisionSearchModel` (subject/scene photo pipeline) in `vtool/models/`.
- **Mega search** — `search_mega.py` + `search_engine.py`: search-by-name and search-by-photo/hybrid, provider registry extensible toward large site meshes, dual-stack rank fusion. Docs: `docs/MEGA_SEARCH.md`.
- **Dual-stack ranking**: ML ranker + Deep RL *alongside* full ensemble RL (not a replacement).
- **vtool-vision-1**: subject/scene/object reverse search, up to **200 matches**. No facial recognition / person identification.
- **TypeScript modules**: vision-client, dual-stack-client, webrtc-party.
- **CI / RPi porting**: `build-rpi` arm64 source bundle + `pi.env.example` + `docs/RPI_PORTING.md`; standalone C++ job; multi-OS tests; release tag `v6.5.1.0`.
- **Native standalone**: CMake `BUILD_STANDALONE` + Dear ImGui shell.
- **Icon**: clean geometric SVG.
- Docs: VL_VARIANTS, MEGA_SEARCH, RPI_PORTING, VTOOL_VISION_1, DUAL_STACK_RL_ML, ROADMAP_6.5.1.

## 6.5.0.61
- Deep RL expanded; site rewrite; Lens subject-aware (~+80%); RPi notes; C++/WebRTC party; Hub expansion.

## 6.5.0.58
- Installer PATH, Electron CI, bootstrap, TypeScript multi-page, C++ extras.

## 6.5.0.57
- Windows Inno Setup installer.

## 6.5.0
- All-in-one hub, animation studio, hardware planner, agent loop.

## 0.5.2 / TTS-API-QA
- ML ranker, RAG, providers, Qwen vision catalog, TTS/API/QA.
