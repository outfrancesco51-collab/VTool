## 6.5.1.0
- **Wave-3 (chat/musica/party/compositing/MCP)**: chatbot nero stile ChatGPT con allegati foto/video a chunk, Qwen locale utente via Ollama/Unsloth + auto-tune GGUF/AWQ per profili RAM/VRAM, router intenti PyTorch/NumPy; musica offline tipo Spotify (player/playlist/coda, FX WebAudio EQ/bass/reverb/8D, cache Documenti/VTool/media, raccomandazione embedding, catalogo schema 440 brani/11 lingue solo metadati, identifica-brano da foto/OCR); party PeerJS codice invito chat+voce + fallback LAN/relay; temi personalizzabili; **406 impostazioni** cercabili persistenti; ricerca espansa paginata parallela con match % spiegato (E2E: 203 risultati reali) e registro provider/extractor onesto (nessuna garanzia migliaia di siti); `core/vtool_dlp` wrapper yt-dlp; vision training presenza/scena 400-600 immagini (mai identità).
- **Compositing Rust originale** `rust/vtool-composite` (MIT, zero dipendenze core, no_std-friendly): node graph, layer/timeline/keyframe/easing, maschere/blend, blur/bloom/glow/chromatic/grade, transform 3D+camera, strumenti immagine, render PPM/PNG, profili Windows/Linux/Raspberry/VM/mini/PSP-lite (PSP non testata), backend CPU testato + design wgpu-ready (GPU reale planned). Venturi (GPL-3.0) solo ispirazione concettuale, nessun codice copiato. UI Vue Compositing con timeline/nodi.
- **CLI Rust ufficiale** estesa: search-expanded/download (rights-confirmed)/music/party-create/composite/ai/settings/providers/features/mcp-info. **MCP server** stdio 10 tool + config Claude/Claude Code/Codex/Gemini (`docs/mcp/`). **Logo ufficiale** SVG + generatore PNG/ICO. Catalogo 460 voci con stato onesto (`docs/FEATURE_CATALOG.md`), QA gate `docs/QA_6.5.1.md`.
- **Vue 3 + Vite UI** (`frontend/src-vue/`, built to `frontend/dist-app/`, served at `/app`; classic UI stays at `/`): modern dark glass UI wired to the real API — search plan/fan-out panel, MMR rerank metadata, score breakdowns, AI·RL dashboard (Hedge weights, disagreement, UCB, replay), images, settings.
- **Extended search** (`advanced_search.extended_search_plan`/`rerank_results`): weighted query variants, intent-aware provider fan-out budget, canonical+fuzzy dedup, MMR diversity rerank with soft provider cap; `/api/search` returns `search_plan`+`rerank`, new `GET /api/search/plan`, CLI `search-plan` upgraded.
- **Advanced RL ensemble** (`vtool/rl_orchestrator.py`): Bandit+DQN+PPO under Hedge multiplicative weights, probit disagreement shrink, UCB exploration, prioritised replay; `GET /api/rl/advanced`, `POST /api/rl/feedback`.
- **README redesigned**: badges (shields.io), brand icons (simple-icons CDN), architecture diagram, API table; badge header added to all 9 translations.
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
