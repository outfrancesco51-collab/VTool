**Languages:** [English](README.md) · [Deutsch](README.de.md) · [Italiano](README.it.md) · [Français](README.fr.md) · [Español](README.es.md) · [العربية](README.ar.md) · [हिन्दी](README.hi.md) · [Português](README.pt.md) · [日本語](README.ja.md) · [中文](README.zh.md)

# VTool 6.5.1.0

> Intelligent multi-site video & image search, ranking and download — local-first, explainable, privacy-respecting.

## What is VTool?

VTool searches several public video/image sources at once, ranks the merged results with transparent scoring engines (stable + beta), learns from your feedback with RL/DRL/PPO agents, analyses thumbnails with OpenCV/YOLO-style vision (objects and scene context only), and downloads media you have the rights to, up to verified 8K beta where the source really provides it.

## Features

- Multi-site search (YouTube, Dailymotion, Internet Archive, Wikimedia Commons, SoundCloud and more via yt-dlp/public APIs)
- Explainable ranking: BM25, hashing embeddings, cross-features, sigmoid calibration, UCB exploration — every score has a breakdown
- **6.5.1.0 dynamic vision weight**: analysed thumbnails count more (up to 0.12), unanalysed ones no longer drag the score toward zero
- **6.5.1.0 A/B logging**: stable-vs-beta comparisons recorded locally (query hashed) to calibrate weights on real feedback
- RL / DRL / PPO agents and provider weighting that learn from clicks, skips and downloads
- Reverse image / frame search, lens-style subject search, image search with pixel analysis
- Web UI, CLI, local HTTP API, TypeScript frontend, Electron shell, Windows installer (default `C:\VTool`, added to PATH)

## Install

Windows: run `VTool-Setup-6.5.1.0.exe` from Releases (installs to `C:\VTool` by default and registers PATH, so `vtool` works in any terminal). From source: Python 3.11+, then:

```bash
pip install -r requirements.txt
python -m vtool --help
```

## Usage

`vtool search "query"` · `vtool --help` for all commands · web UI and API start from the CLI. Scores can be inspected per result (breakdown) and engines compared in A/B.

## Limits & honesty

- Download only content you have the rights to; respect each platform's terms and copyright. VTool does not bypass DRM or paywalls.
- Vision detects generic objects, scene context and face *presence* only — **no facial recognition, no person identification**.
- Hashing embeddings are lexical, not semantic models; beta weights are hand-set priors until A/B logs calibrate them.
- 8K is beta and verified against the real stream; if a source only offers lower quality, VTool says so instead of upscaling silently.
- Some providers depend on yt-dlp and public APIs and can break when sites change.

## License

MIT — see [LICENSE](LICENSE). Version **6.5.1.0** (single source of truth: `vtool/version.py`).
