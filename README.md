# VTool

<p align="center"><img src="assets/icon.svg" width="128" alt="VTool icon"></p>

**VTool is an advanced open-source AI video finder and downloader.** Type a person, a channel, keywords, an image, a frame, or an MP4: VTool searches many sites at once, understands the query, ranks results with a **dual stack** of ensemble Reinforcement Learning **plus** Machine Learning + Deep RL, analyzes frames locally with **vtool-vision-1**, and downloads what you have the rights to.

![Python](https://img.shields.io/badge/Python-3.11+-black)
![AI](https://img.shields.io/badge/AI-Dual%20Stack%20RL%20%2B%20ML%20%2B%20vtool--vision--1-black)
![UI](https://img.shields.io/badge/UI-TS%20%2B%20Electron%20%2B%20Dear%20ImGui-black)
![License](https://img.shields.io/badge/License-MIT-black)
![RPi](https://img.shields.io/badge/Raspberry%20Pi-arm64-black)
![Branch](https://img.shields.io/badge/branch-v6.5.1.0-blue)

> **Legal note:** download only content you own or that is freely licensed, respecting each site's Terms of Service and copyright. VTool is a generic tool, like a browser. Vision features detect objects, scene and face *presence* only — **never facial recognition or person identification**.

## What's new in v6.5.1.0 — dual-stack ML+Deep-RL, vtool-vision-1, RPi, standalone

Branch: [`v6.5.1.0`](https://github.com/outfrancesco51-collab/VTool/tree/v6.5.1.0)

- **Dual-stack ranking** — ensemble RL stays fully intact; Machine Learning ranker + Deep RL policy head are **added** (not substituted). Fusion weights configurable; up to **200** ranked results. Docs: [DUAL_STACK_RL_ML.md](docs/DUAL_STACK_RL_ML.md).
- **vtool-vision-1** — custom vision model for subject/scene/object-aware reverse search (≤200 matches, calibrated confidence). Local-first; multi-source ranking breadth inspired by public reverse-image workflows. **No face ID.** Docs: [VTOOL_VISION_1.md](docs/VTOOL_VISION_1.md).
- **TypeScript modules** — `frontend/src/modules/`: `VisionClient`, `DualStackClient`, `WebRTCPartySession`.
- **CI** — Raspberry Pi arm64 source package; standalone C++ job; macOS tests; version `6.5.1.0`.
- **Native standalone** — CMake `BUILD_STANDALONE` + Dear ImGui integration shell.
- **Clean icon** — geometric SVG refresh.
- Roadmap: [ROADMAP_6.5.1.md](docs/ROADMAP_6.5.1.md).

## Previous — v6.5.0.61

Deep RL expansion, site rewrite, Lens subject-aware (+~80%), RPi build notes, C++/WebRTC party path, Hub expansion.

## Quick start

```bash
pip install -r requirements.txt
python -m vtool search "Lyon among us" --explain-query
python -m vtool web            # UI on http://127.0.0.1:8765
python -m vtool frame frame.jpg
python -m vtool lens analyze photo.jpg
# Vision (vtool-vision-1)
python -c "from vtool.vision import VToolVision1; print(VToolVision1().MODEL_ID)"
```

Optional extras (lazy, nothing downloads automatically): `opencv-python`, `numpy`, `torch`, `unsloth`, `diffusers`, `transformers`, `pytesseract`.

## Architecture (6.5.1.0)

```
query ─► providers ─► core ─► DualStackRanker (ensemble RL + ML + Deep RL)
image/MP4 ─► enhance ─► vtool-vision-1 (subject/scene, ≤200 matches) ─► frame_search
local LLM ─► unsloth / Qwen planner
UI ─► TypeScript modules + Electron + native standalone (Dear ImGui path)
```

## Honest limits

- Local models optional; fallbacks are explicit.
- Token/sec figures are estimates.
- Reverse-search confidence is calibrated, never 100%.
- Vision: objects, scene, presence — **never facial recognition or person identification**.

## License

MIT. Model weights keep their own licenses.
