# VTool

<p align="center"><img src="assets/icon.svg" width="128" alt="VTool icon — hand-drawn wrench V"></p>

**VTool is an advanced open-source AI video finder and downloader.** Type a person, a channel, keywords, an image, a frame, or an MP4: VTool searches many sites at once, understands the query, ranks results with reinforcement learning that learns your taste, analyzes frames locally, and downloads what you have the rights to.

![Python](https://img.shields.io/badge/Python-3.11+-black)
![AI](https://img.shields.io/badge/AI-Deep%20RL%20%2B%20DRL%20%2B%20PPO%20%2B%20Qwen-black)
![UI](https://img.shields.io/badge/UI-Black%20%26%20White%20%2B%20Dear%20ImGui-black)
![License](https://img.shields.io/badge/License-MIT-black)
![RPi](https://img.shields.io/badge/Raspberry%20Pi-arm64-black)

> **Legal note:** download only content you own or that is freely licensed, respecting each site's Terms of Service and copyright. VTool is a generic tool, like a browser. Vision features detect objects, scene and face *presence* only — **never facial recognition or person identification**.

## What's new in v6.5.0.61 — Deep RL, subject-aware Lens, RPi, C++ standalone, WebRTC party

- **Deep Reinforcement Learning** system expanded (hybrid tabular RL + DQN/DRL + PPO under meta-controller).
- **Site rewritten from zero**: broken web paths fixed and rebuilt from scratch.
- **Lens ~+80%**: reverse search now studies the full **subject / scene** (person + foreground object, composition, context) for faster, more accurate source matching. Example: a person standing in front of a specific object → the pipeline ranks candidates that match both subject and context. Still objects/scene/visible text + presence only — **no face ID**.
- Reverse-search ranking style inspired by multi-source public reverse-image pipelines (similar spirit to tools like [sherlocksearch.com](https://www.sherlocksearch.com/) style workflows), kept local-first and privacy-preserving.
- **build.yaml**: Raspberry Pi (arm64 / aarch64) support in the new CI builds.
- **Standalone C++ app**: native core with modern UI (Dear ImGui or equivalent modern toolkit).
- **Chat / Anime Party** with WebRTC (screen share, improved video previews).
- **Electron** stays fully standalone and gains the same WebRTC party / screen-sharing path.
- **Hub All-in-one** continues to land with more advanced Game Asset tools and local code-generation helpers.
- Video preview pipeline polished.

Download the latest release assets from the Releases page (Windows Setup, Windows/Linux binaries, source zip). Raspberry Pi builds appear when the new workflow completes.

**No Python?** From a repo/ZIP copy, `bootstrap\bootstrap.bat --yes` (Windows) or `./bootstrap/bootstrap.sh --yes` (Linux/macOS) runs VTool from a temporary environment: it reuses Python ≥ 3.11 if present, otherwise on Windows it downloads the official python.org embeddable package — never silently: it shows URLs/checksums and asks first (`--yes` skips). See `bootstrap/README.md`.

## Previous highlight — v6.5.0.58

TypeScript multi-page UI, C++ extra (audio features, palette k-means, RRF), PATH installer (`VTool-Setup-6.5.0.58.exe`), Electron party window.

## v6.5.0 — all-in-one

- **All-in-one hub** (`vtool/all_in_one.py`, `python -m vtool allinone tools`):
  game tools (asset manifest + duplicates, palette, FPS/frame-time math,
  mod scan, save-backup plan) plus **local code generation**
  (`python -m vtool codegen "..."`) through the Unsloth/Qwen service.
  Generated code is never executed automatically.
- **Hardware planner** (`vtool/hardware.py`, `python -m vtool hardware
  --vram 6 --ram 16`): squeezes SSD/CPU/GPU/RAM — quantisation choice,
  GPU layer offload, KV-cache sizing, MoE CPU-offload tips and honest
  token/sec estimates for **6-8 GB VRAM**. Verified catalog includes
  Qwen3-8B/4B and Qwen3-Coder-30B-A3B GGUF (MoE offload on small GPUs);
  any newer/custom model id works via `VTOOL_MODEL` — nothing downloads
  automatically.
- **Agent loop** (`vtool/agent_loop.py`, `python -m vtool agent-loop
  "..."`): plan -> act -> observe -> reflect with step/time/token
  budgets and repeat detection; only allow-listed safe tools run,
  downloads/execution are proposed for approval.
- **Advanced search** (`vtool/advanced_search.py`, `python -m vtool
  search-plan "..."`): intent routing (video/image/audio/code/game/
  frame), provider fan-out weights, exact/intitle variants, negative
  terms, reciprocal-rank fusion with canonical-URL dedup.
- **Animation studio** (`vtool/animation.py`, `python -m vtool anim ...`,
  docs/ANIMATION.md): OpenToonz / Clip Studio Paint / Procreate /
  Photoshop palette interchange (.aco/.ase/.gpl/.swatches), palette
  extraction from a frame (k-means++), hand-drawn non-generative
  assist (stroke stabiliser, perspective guides, onion skin, xsheet
  timing, project bundles) and an **RL colour finder**: ask for a
  desaturated blue or a faded vivid red, answer yes/no/almost, and a
  bandit+Q-learning policy over HSV nudges learns your taste with
  mathematical scores (Gaussian HSV terms + DeltaE).
- Cleanup pass: stale caches removed, version unified at 6.5.0.

## What's new in v0.5.0

- **Smarter reinforcement learning** — ensemble RL with Thompson sampling, UCB exploration, reward shaping, meta-learning rate adaptation, calibration (Brier/ECE), regret tracking and explainable scores (`vtool/ensemble_rl.py`), plus a **hybrid agent** running tabular RL, DQN (DRL) and PPO together under a meta-controller (`vtool/hybrid_agent.py`).
- **Multi-site search, expanded** — YouTube, SoundCloud, Dailymotion, Internet Archive, Wikimedia Commons, PeerTube, Library of Congress and NASA, with deep multi-pass query understanding: synonyms IT/EN, entities, intents, typo correction and reciprocal-rank fusion.
- **Local Qwen via Unsloth** — `vtool/unsloth_module_service.py` talks to configurable Qwen models (default `Qwen/Qwen3-8B`) with optional Unsloth, 4/8-bit quantization, KV-cache and batch planning for **8 GB VRAM / 16 GB RAM**, compressed SSD cache, honest token/sec estimates, extractive fallback. No automatic downloads, ever.
- **Qwen Image & Audio** — catalog and planners for `Qwen/Qwen-Image-2.1` (+ Turbo), `Qwen2-Audio-7B-Instruct`, `Qwen3-Omni-30B-A3B`, `Qwen2.5-Omni`, Qwen3-TTS/ASR, LoRA fine-tuning preparation (`vtool/qwen_multimodal.py`). Qwen-Image-2.1 weights use the Qwen Research License (non-commercial).
- **Lens + chatbot UI** — upload an image or MP4 in the black-and-white web UI: objects, scene, colors, text, frame-by-frame video study, reverse search for likely source/author with honest confidence, chat about the findings.
- **Frame search & enhancement** — find a video from one frame; small/degraded frames are enhanced at runtime (upscale, denoise, sharpen, contrast) with before/after metrics. Enhancement cannot invent detail that was never there.
- **Native C++ core + TypeScript client** — perceptual hashing and fast ranking in C++20 (`native/`, Python fallback) and a typed API client (`frontend/`).
- **Responsive light mode** — phone and low-RAM friendly.
- **Executables** — CI builds Windows `.exe` and Linux binaries with PyInstaller for automatic releases.

## Quick start

```bash
pip install -r requirements.txt
python -m vtool search "Lyon among us" --explain-query
python -m vtool web            # black-and-white UI on http://127.0.0.1:8765
python -m vtool frame frame.jpg
python -m vtool lens analyze photo.jpg
python -m vtool llm plan
python -m vtool qwen catalog
```

Optional extras (lazy, nothing downloads automatically): `opencv-python`, `numpy`, `torch`, `unsloth`, `diffusers`, `transformers`, `pytesseract`.

## Architecture

```
query ─► providers.py ─► core.py ─► scoring.py ─► ensemble_rl / hybrid Deep RL (RL+DQN+PPO)
image/MP4 ─► enhance.py ─► lens.py (subject/scene-aware) / video_analysis.py ─► frame_search.py
local LLM ─► unsloth_module_service.py (Qwen, SSD cache, 8GB planner)
multimodal ─► qwen_multimodal.py · native/ C++20 (+ Dear ImGui standalone) · frontend/ TypeScript · web.py B/W UI · WebRTC party
```

## Honest limits

- Local models are optional and user-configured; fallbacks say so.
- Token/sec figures are estimates, not measurements.
- Reverse-search confidence is calibrated, never 100%.
- Speculative decoding is planned, not active without a draft model.
- Vision: objects, scene, presence — **never facial recognition or person identification**.

## License

MIT. Model weights keep their own licenses.

## Vision model abliterated (frame / photo reverse search)

Recommended for 8 GB VRAM: **Qwen3-VL-8B-Instruct-abliterated-v2 GGUF
Q4_K_M** (`mradermacher/Qwen3-VL-8B-Instruct-abliterated-v2-GGUF`,
~5.0 GB file, ~6.7 GB at 8K context; Q5_K_M ~7.6 GB is tighter).
Run it locally yourself (VTool never auto-downloads models):

```bash
llama-server -hf mradermacher/Qwen3-VL-8B-Instruct-abliterated-v2-GGUF:Q4_K_M -c 8192 --host 127.0.0.1 --port 8080
export VTOOL_VISION_SERVER=http://127.0.0.1:8080/v1
export VTOOL_VISION_MODEL=mradermacher/Qwen3-VL-8B-Instruct-abliterated-v2-GGUF
python -m vtool vision-model --vram 8
python -m vtool frame path/to/frame.png
```

The model describes objects/scene/visible text only — no facial
recognition or person identification. Probable author comes only from
candidate video metadata, with calibrated confidence (never 100%).

## ML ranker, RAG chat, more providers

- Custom PyTorch ranker (`vtool/ml_ranker.py`): train from feedback
  JSONL (`python -m vtool ml train feedback.jsonl`) to
  `~/.vtool/ranker.pt`; without torch it falls back to a NumPy MLP.
  Ranking preserves exact result links.
- RAG chatbot (`vtool/rag_chat.py`): extractive TF-IDF retrieval over
  search results/metadata + Lens analysis, answers with citations and
  exact links, says so when there is no evidence.
- Providers: Openverse Audio added by default; Europeana activates
  with `VTOOL_EUROPEANA_KEY`. Keyword boost plan adds exact-phrase /
  intitle / core-keyword variants.
- Qwen3-VL vs Qwen2.5-VL: Qwen3-VL wins (256K context, long-video
  timestamps, wider multilingual OCR, normalized grounding); 2.5-VL
  abliterated stays as a mature fallback in the catalog.


## Brand icon

Hand-drawn in code (no image generation): two open-ended wrenches leaning into a **V**, black & white, slightly uneven ink strokes — [`assets/icon.svg`](assets/icon.svg). Export PNG/ICO with `python tools/make_icon.py` (Pillow, deterministic hand jitter).


## TTS, API, Strata/OpenCode, QA

Navigator-style Italian TTS, expanded local backend API (`/api/v2`, OpenAI-compatible `/v1`), configurable Strata/OpenCode integrations, computer/game tools and full offline QA (`python -m vtool qa`). See [docs/TTS_API_QA.md](docs/TTS_API_QA.md).
