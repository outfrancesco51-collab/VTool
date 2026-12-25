**Languages:** [English](README.md) · [Deutsch](README.de.md) · [Italiano](README.it.md) · [Français](README.fr.md) · [Español](README.es.md) · [العربية](README.ar.md) · [हिन्दी](README.hi.md) · [Português](README.pt.md) · [日本語](README.ja.md) · [中文](README.zh.md)

[![CI](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml/badge.svg?branch=v6.5.1.0)](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml) ![Version](https://img.shields.io/badge/version-6.5.1.0-171717?style=flat-square) ![Python](https://img.shields.io/badge/Python-3.11%2B-171717?style=flat-square&logo=python&logoColor=white) ![Vue](https://img.shields.io/badge/Vue-3-171717?style=flat-square&logo=vuedotjs&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-6-171717?style=flat-square&logo=vite&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-171717?style=flat-square)


# VTool 6.5.1.0

> Ricerca intelligente multi-sito di video e immagini, ranking spiegabile e download — local-first, rispettosa della privacy.

## Cos'è VTool?

VTool cerca su più fonti pubbliche di video/immagini insieme, ordina i risultati uniti con motori di scoring trasparenti (stabile + beta), impara dai tuoi feedback con agenti RL/DRL/PPO, analizza le miniature con visione OpenCV/YOLO (solo oggetti e contesto di scena) e scarica contenuti di cui hai i diritti, fino a 8K beta verificato dove la sorgente lo offre davvero.

## Funzionalità

- Ricerca multi-sito (YouTube, Dailymotion, Internet Archive, Wikimedia Commons, SoundCloud e altri via yt-dlp/API pubbliche)
- Ranking spiegabile: BM25, embedding hashing, cross-feature, calibrazione sigmoidale, esplorazione UCB — ogni score ha la sua scomposizione
- **6.5.1.0 peso visione dinamico**: le miniature analizzate contano di più (fino a 0,12), quelle non analizzate non trascinano più lo score verso zero
- **6.5.1.0 logging A/B**: confronti stabile-vs-beta registrati in locale (query hashata) per tarare i pesi sui feedback veri
- Agenti RL/DRL/PPO e pesatura provider che imparano da click, skip e download
- Ricerca inversa per immagine/frame, ricerca soggetto stile Lens, ricerca immagini con analisi pixel
- UI web, CLI, API HTTP locale, frontend TypeScript, shell Electron, installer Windows (default `C:\VTool`, aggiunto al PATH)

## Installazione

Windows: esegui `VTool-Setup-6.5.1.0.exe` dalle Releases (installa in `C:\VTool` di default e registra il PATH, così `vtool` funziona in ogni terminale). Da sorgente: Python 3.11+, poi:

```bash
pip install -r requirements.txt
python -m vtool --help
```

## Uso

`vtool search "query"` · `vtool --help` per tutti i comandi · UI web e API partono dalla CLI. Gli score si ispezionano per risultato (breakdown) e i motori si confrontano in A/B.

## 🎬 Compositing (Rust) — come si avvia

Sì, è incluso nella parte Rust del progetto: crate originale MIT
`rust/vtool-composite` (libreria `vtool_composite` + binario
`vtool-composite`: grafo di nodi, layer, timeline, keyframe/easing, maschere,
blend, blur/bloom/glow/chromatic/grade e altri effetti, trasformazioni 3D +
camera, strumenti immagine, render PNG/PPM). La CLI Rust ufficiale lo usa
come dipendenza (`vtool-composite = { path = "../vtool-composite" }` in
`rust/vtool-cli/Cargo.toml`), quindi entrambi i binari renderizzano frame.

**1) Dai binari della Release (niente toolchain Rust).** Scarica
`vtool-composite-windows-x64.exe` e/o `vtool-cli-windows-x64.exe`
(Linux: `vtool-composite-linux-x64`, `vtool-cli-linux-x64`, poi
`chmod +x vtool-composite-linux-x64 vtool-cli-linux-x64`):

```powershell
# Windows CMD / PowerShell — un frame della scena demo integrata
.\vtool-composite-windows-x64.exe demo --out frame.png --time 1.2 --width 960 --height 540
# sequenza di 30 frame PNG (frame-0000.png, frame-0001.png, ...)
.\vtool-composite-windows-x64.exe demo --out frame.png --frames 30
.\vtool-composite-windows-x64.exe profiles
.\vtool-composite-windows-x64.exe info
# stesso motore dalla CLI Rust ufficiale
.\vtool-cli-windows-x64.exe composite --out frame.png --time 1.2 --width 960 --height 540
.\vtool-cli-windows-x64.exe composite-profiles
```

**2) Da sorgente (toolchain Rust):**

```bash
cargo run --release --manifest-path rust/vtool-composite/Cargo.toml -- demo --out frame.png --time 1.2 --width 960 --height 540
cargo run --release --manifest-path rust/vtool-cli/Cargo.toml -- composite --out frame.png --time 1.2
cargo test --manifest-path rust/vtool-composite/Cargo.toml
```

**3) Nell'interfaccia:** avvia VTool, apri la UI Vue su `/app` e scegli la
vista **Composite** (nodi / timeline / anteprima); il backend espone
`GET /api/composite/info`.

Ambito onesto: il motore renderizza la scena demo integrata in frame PNG/PPM
(backend CPU, testato in CI con smoke render reale su Windows e Linux;
design wgpu-ready, backend GPU non ancora collegato). È il core del motore
di compositing, non ancora un editor timeline completo stile After Effects.

## Limiti e onestà

- Scarica solo contenuti di cui hai i diritti; rispetta termini delle piattaforme e copyright. VTool non aggira DRM o paywall.
- La visione rileva oggetti generici, contesto di scena e *presenza* di volti — **niente riconoscimento facciale, niente identificazione di persone**.
- Gli embedding hashing sono lessicali, non modelli semantici; i pesi beta sono prior scelti a mano finché i log A/B non li tarano.
- L'8K è beta e verificato sullo stream reale; se una sorgente offre meno, VTool lo dice invece di upscalare in silenzio.
- Alcuni provider dipendono da yt-dlp e API pubbliche e possono rompersi quando i siti cambiano.

## Licenza

MIT — vedi [LICENSE](LICENSE). Versione **6.5.1.0** (fonte unica: `vtool/version.py`). Torna a [README.md](README.md).
