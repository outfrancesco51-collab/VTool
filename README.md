<div align="center">

<img src="assets/icon.svg" width="96" alt="VTool logo" />

# VTool 6.5.1.0

### 🔎 Search everywhere. 🧠 Understand why it wins. 🎛️ Teach it your taste.

**Intelligent multi-site video & image search, explainable ranking and download —
local-first, privacy-respecting, with a modern Vue/Vite UI and an RL ensemble
(Bandit + DQN + PPO) that learns from your feedback.**

[![CI](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml/badge.svg?branch=v6.5.1.0)](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml)
[![Version](https://img.shields.io/badge/version-6.5.1.0-171717?style=flat-square)](vtool/version.py)
[![Python](https://img.shields.io/badge/Python-3.11%2B-171717?style=flat-square&logo=python&logoColor=white)](https://www.python.org)
[![Vue](https://img.shields.io/badge/Vue-3-171717?style=flat-square&logo=vuedotjs&logoColor=white)](frontend/src-vue)
[![Vite](https://img.shields.io/badge/Vite-6-171717?style=flat-square&logo=vite&logoColor=white)](frontend/vite.config.ts)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-171717?style=flat-square&logo=typescript&logoColor=white)](frontend/src)
[![License: MIT](https://img.shields.io/badge/License-MIT-171717?style=flat-square)](LICENSE)
[![Local-first](https://img.shields.io/badge/local--first-no%20cloud%20account-171717?style=flat-square)](#-privacy--honest-limits)

**Languages:** [English](README.md) · [Deutsch](README.de.md) · [Italiano](README.it.md) · [Français](README.fr.md) · [Español](README.es.md) · [العربية](README.ar.md) · [हिन्दी](README.hi.md) · [Português](README.pt.md) · [日本語](README.ja.md) · [中文](README.zh.md)

<img src="https://cdn.simpleicons.org/python/3776AB" width="28" alt="Python" />&nbsp;
<img src="https://cdn.simpleicons.org/vuedotjs/4FC08D" width="28" alt="Vue" />&nbsp;
<img src="https://cdn.simpleicons.org/vite/646CFF" width="28" alt="Vite" />&nbsp;
<img src="https://cdn.simpleicons.org/typescript/3178C6" width="28" alt="TypeScript" />&nbsp;
<img src="https://cdn.simpleicons.org/youtube/FF0000" width="28" alt="YouTube" />&nbsp;
<img src="https://cdn.simpleicons.org/dailymotion/0A0A0A" width="28" alt="Dailymotion" />&nbsp;
<img src="https://cdn.simpleicons.org/soundcloud/FF5500" width="28" alt="SoundCloud" />&nbsp;
<img src="https://cdn.simpleicons.org/internetarchive/666666" width="28" alt="Internet Archive" />&nbsp;
<img src="https://cdn.simpleicons.org/wikimediacommons/006699" width="28" alt="Wikimedia Commons" />&nbsp;
<img src="https://cdn.simpleicons.org/opencv/5C3EE8" width="28" alt="OpenCV" />&nbsp;
<img src="https://cdn.simpleicons.org/pytorch/EE4C2C" width="28" alt="PyTorch" />&nbsp;
<img src="https://cdn.simpleicons.org/rust/DEA584" width="28" alt="Rust" />&nbsp;
<img src="https://cdn.simpleicons.org/electron/47848F" width="28" alt="Electron" />

</div>

---

## ✨ What is VTool?

Type one query. VTool builds an **explainable search plan** (weighted query
variants + per-provider budget), fans out to several public sources at once,
fuses the rankings, removes duplicates, re-ranks for diversity, and shows you
**exactly why each result scored what it scored**. Your 👍 / 👎 / ★ / download
feedback trains an ensemble of reinforcement-learning agents, so tomorrow's
ranking fits *your* taste — all locally, no account, no cloud profile.

| | Feature | How it works |
|---|---|---|
| 🌐 | **Federated multi-site search** | YouTube, Dailymotion, Internet Archive, Wikimedia Commons, SoundCloud, PeerTube, NASA, LOC, Openverse, Europeana via public APIs / yt-dlp |
| 🧭 | **Weighted query expansion** | Exact → phrase → `intitle:` → synonym/translation expansions (IT↔EN) → intent suffix, each with a weight; negatives for game intent (`-reaction -shorts`) |
| 🎯 | **Provider fan-out budget** | Intent-aware weights allocate a result budget per provider (largest-remainder rounding) — see the plan live in the UI |
| 🧮 | **Explainable ranking** | BM25 + hashing embeddings + cross-features + sigmoid calibration + UCB exploration; every score ships a breakdown |
| 🔀 | **RRF fusion + MMR rerank** | Reciprocal-rank fusion across passes/providers, canonical-URL + fuzzy-title dedup, Maximal Marginal Relevance diversity, soft provider cap |
| 🧠 | **Advanced RL ensemble** | Contextual bandit + DQN (replay, target net) + PPO, combined by **Hedge multiplicative weights**, probit disagreement shrink, UCB bonus, prioritised replay |
| 👁️ | **Vision signal** | OpenCV/YOLO-style thumbnail analysis: generic objects & scene context, dynamic weight up to 0.12 when analysed — **never identity** |
| 🖼️ | **Images & reverse search** | Free-image search (Commons/Openverse), lens-style subject search, frame search |
| ⬇️ | **Download** | Media you have the rights to, up to *verified* 8K beta where the source really provides it |
| 🖥️ | **Every surface** | Vue/Vite web UI (`/app`), classic UI (`/`), CLI, local HTTP API, TypeScript client, Electron shell, Rust CLI, Windows installer |

## 🎬🎵🎉 6.5.1.0 wave-3: chat, music, party, compositing, MCP

| | Feature | How it works |
|---|---|---|
| 🚀 | **Expanded search** | Parallel pagination (variants × pages), dedup, MMR rerank, **explained match %** per result — E2E verified: 203 real results. Coverage = public APIs + installed yt-dlp extractors; **no "thousands of sites guaranteed"** |
| 💬 | **Local AI chat** | ChatGPT-style black UI, no login, `+` attach image/video (chunked frames), user-chosen Qwen via Ollama/Unsloth/llama.cpp, GGUF/AWQ auto-tune profiles (8GB RAM/6GB VRAM, 12GB VRAM, 16GB RAM…), PyTorch intent router (NumPy fallback) |
| 🎵 | **Music** | Spotify-style offline player (your library, `Documents/VTool/media` cache), playlists/queue, WebAudio EQ10/bass/reverb/8D, metadata-embedding recommender, 440-track schema catalog in 11 languages (metadata only), song ID from photo/OCR/text |
| 🎉 | **Party** | Invite code, PeerJS WebRTC chat+voice, public signaling + LAN PeerServer fallback, backend chat relay — no Docker |
| 🎬 | **Compositing (Rust)** | Original MIT crate `rust/vtool-composite`: node graph, layers, timeline, keyframes/easing, masks, blend, blur/bloom/glow/chromatic/grade, 3D transform+camera, image tools (brush/eraser/clone/fill/selection), PPM/PNG render, CPU tested + wgpu-ready design. Inspired by modern NLE concepts (Venturi is GPL-3.0: **no code copied**) |
| 🦀 | **Rust CLI** | `vtool-cli search-expanded / download --rights-confirmed / music / party-create / composite / ai / settings / providers / features` — Windows CMD & Linux |
| 🔌 | **MCP server** | `python -m vtool.mcp_server`, 10 tools, ready configs for Claude Desktop, Claude Code, Codex, Gemini in `docs/mcp/` |
| ⚙️ | **406 settings + themes** | Searchable grouped settings UI (slider/toggle/select/color), 8 theme presets + custom colors, persistent validated backend |
| 🎨 | **Official logo** | `assets/icon.svg` + `scripts/make_logo.py` → PNG/ICO multi-size for the Windows installer |
| 📋 | **Feature catalog** | [docs/FEATURE_CATALOG.md](docs/FEATURE_CATALOG.md): 460 entries with honest status (`implemented`/`config`/`planned`) |
| 🖥️ | **Platform profiles** | Windows, Linux, Raspberry, VM, mini, PSP-lite (no_std-friendly core, **not tested on real PSP**) |


## 🎬 Compositing (Rust) — how to run it

Yes, it is included in the Rust part of the project: the original MIT crate
`rust/vtool-composite` (library `vtool_composite` + binary `vtool-composite`,
node graph, layers, timeline, keyframes/easing, masks, blend modes,
blur/bloom/glow/chromatic/grade and more effects, 3D transform + camera,
image tools, PNG/PPM render). The official Rust CLI depends on it
(`vtool-composite = { path = "../vtool-composite" }` in
`rust/vtool-cli/Cargo.toml`), so both binaries can render a frame.

**1) From the Release binaries (no Rust toolchain needed).** Download
`vtool-composite-windows-x64.exe` and/or `vtool-cli-windows-x64.exe`
(Linux: `vtool-composite-linux-x64`, `vtool-cli-linux-x64`, then
`chmod +x vtool-composite-linux-x64 vtool-cli-linux-x64`):

```powershell
# Windows CMD / PowerShell — render one frame of the built-in demo scene
.\vtool-composite-windows-x64.exe demo --out frame.png --time 1.2 --width 960 --height 540
# render a 30-frame PNG sequence (frame-0000.png, frame-0001.png, ...)
.\vtool-composite-windows-x64.exe demo --out frame.png --frames 30
.\vtool-composite-windows-x64.exe profiles
.\vtool-composite-windows-x64.exe info
# same engine through the official Rust CLI
.\vtool-cli-windows-x64.exe composite --out frame.png --time 1.2 --width 960 --height 540
.\vtool-cli-windows-x64.exe composite-profiles
```

```bash
# Linux
./vtool-composite-linux-x64 demo --out frame.png --time 1.2 --width 960 --height 540
./vtool-cli-linux-x64 composite --out frame.png --time 1.2
```

**2) From source (Rust toolchain):**

```bash
cargo run --release --manifest-path rust/vtool-composite/Cargo.toml -- demo --out frame.png --time 1.2 --width 960 --height 540
cargo run --release --manifest-path rust/vtool-cli/Cargo.toml -- composite --out frame.png --time 1.2
cargo test --manifest-path rust/vtool-composite/Cargo.toml
```

**3) In the app UI:** start VTool, open the Vue UI at `/app` and pick the
**Composite** view (node graph / timeline / preview); the backend exposes
`GET /api/composite/info`.

Honest scope: the engine renders the built-in demo scene to PNG/PPM frames
(CPU backend, tested in CI with a real smoke render on Windows and Linux;
wgpu-ready design, GPU backend not wired yet). It is the compositing engine
core, not yet a full After Effects-style timeline editor GUI.

## 🚀 Quick start

### Windows installer
Run `VTool-Setup-6.5.1.0.exe` from Releases — installs to `C:\VTool` by default
and registers PATH, so `vtool` works in any terminal.

### From source (Python 3.11+)
```bash
pip install -r requirements.txt
python -m vtool --help
python -m vtool search "gattini divertenti"   # CLI search
```

### 🖥️ Vue/Vite UI (the modern one)
The built UI is committed in `frontend/dist-app/` and served by the Python
backend — just start VTool's web server and open **`/app`**:

```bash
python -m vtool web            # then open http://127.0.0.1:8765/app
```

Rebuild or develop it with hot-reload (API proxied to `:8765`):

```bash
npm --prefix frontend install
npm --prefix frontend run build:vue   # production build -> frontend/dist-app
npm --prefix frontend run dev         # Vite dev server on :5173
```

The UI talks to the **real local API** — search plan, fan-out, MMR rerank
metadata, score breakdowns, RL ensemble weights/disagreement/replay, images,
settings. No mock data path.

## 🏗️ Architecture

```mermaid
flowchart LR
    Q["🔎 Query"] --> P["🧭 Search plan<br/>weighted variants + fan-out budget"]
    P --> F["🌐 Providers<br/>YouTube · Dailymotion · Archive<br/>Commons · SoundCloud · …"]
    F --> R["🧮 Ranking<br/>BM25 · embeddings · cross-features<br/>stable + beta engines"]
    R --> M["🔀 RRF fusion → dedup →<br/>MMR rerank + provider cap"]
    M --> UI["🖥️ Vue/Vite UI /app<br/>breakdowns · plan · feedback"]
    UI -- "👍 👎 ★ ⬇ feedback" --> RL["🧠 RL ensemble<br/>Bandit + DQN + PPO<br/>Hedge weights · UCB · PER replay"]
    RL -- "bonus + exploration" --> R
    UI -- "A/B stable-vs-beta" --> AB["📊 Local JSONL log<br/>query hashed only"]
```

## 🧠 The RL ensemble, honestly

Three agents vote on every result's feature vector (text match, channel,
popularity, duration, recency, vision signal):

- **Contextual bandit** — fast tabular learning per feature bucket.
- **DQN** — MLP Q-network, experience replay, target network, ε-decay.
- **PPO** — clipped-surrogate actor-critic for stable policy updates.

`vtool/rl_orchestrator.py` combines them with **Hedge weights**
`wᵢ ← wᵢ·exp(−η·lossᵢ)` (who predicted your feedback best weighs more),
shrinks the bonus when members **disagree** (probit approximation), adds a
**UCB exploration** term for under-visited buckets, and keeps a
**prioritised replay** buffer so rare strong signals (download/block) are
replayed more than weak clicks. Watch it live in the UI's **AI · RL** tab or
`GET /api/rl/advanced`. Without NumPy, DQN/PPO degrade to the tabular
fallback and say so — no silent fake "deep" claims.

## 🔌 Local API (selection)

| Endpoint | What |
|---|---|
| `GET /api/health` | version + TTS backend status |
| `GET /api/search?q=&deep=1` | results + `search_plan` + `rerank` metadata + breakdowns |
| `GET /api/search/plan?q=` | weighted variants + provider fan-out, without searching |
| `GET /api/keywords?q=` | query analysis + multi-pass plan |
| `GET /api/images?q=` | free-image search with ranking |
| `GET /api/rl/advanced` | ensemble weights, disagreement, UCB, replay, member stats |
| `POST /api/rl/feedback` | `{features, event}` → reward, new Hedge weights |
| `POST /api/download` | download a result you have rights to |
| `GET/POST /api/settings` | validated/clamped settings |
| `GET /app` | Vue/Vite UI · `GET /` classic UI |

## 🧪 Tests & CI

```bash
python -m unittest discover -s tests -q     # full Python suite
npm --prefix frontend run build:vue         # Vue/Vite production build
npm --prefix frontend run typecheck         # typed TS client
```

CI runs Python 3.11/3.12 on Ubuntu/Windows/macOS, the Rust CLI on three OSes,
the TypeScript frontend, PyInstaller builds and an RPi source bundle.

## 🔒 Privacy & honest limits

- ⬇️ **Download only content you have the rights to**; respect each
  platform's terms and copyright. VTool does not bypass DRM or paywalls.
- 👁️ Vision detects generic objects, scene context and face *presence* only —
  **no facial recognition, no person identification**, ever.
- 🧮 Hashing embeddings are lexical, not semantic foundation models; beta
  weights are hand-set priors until the local A/B log calibrates them.
- 🎞️ 8K is beta and verified against the real stream; if a source offers
  less, VTool says so instead of silently upscaling.
- 🌐 Some providers depend on yt-dlp / public APIs and can break when sites
  change; failures are reported per provider, not hidden.
- 📊 A/B logging is a local JSONL file; the query is stored only as a hash
  unless you explicitly opt in.

## 📚 Docs

[Architecture](docs/ARCHITECTURE.md) · [Mega search](docs/MEGA_SEARCH.md) ·
[Dual-stack RL/ML](docs/DUAL_STACK_RL_ML.md) · [Vision](docs/VTOOL_VISION_1.md) ·
[Vue UI + RL + search](docs/VUE_UI_RL_SEARCH.md) · [Roadmap 6.5.1](docs/ROADMAP_6.5.1.md) ·
[Changelog](CHANGELOG.md)

## 📄 License

MIT — see [LICENSE](LICENSE). Version **6.5.1.0**, single source of truth:
[`vtool/version.py`](vtool/version.py).
