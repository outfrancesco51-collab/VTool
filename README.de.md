**Languages:** [English](README.md) · [Deutsch](README.de.md) · [Italiano](README.it.md) · [Français](README.fr.md) · [Español](README.es.md) · [العربية](README.ar.md) · [हिन्दी](README.hi.md) · [Português](README.pt.md) · [日本語](README.ja.md) · [中文](README.zh.md)

[![CI](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml/badge.svg?branch=v6.5.1.0)](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml) ![Version](https://img.shields.io/badge/version-6.5.1.0-171717?style=flat-square) ![Python](https://img.shields.io/badge/Python-3.11%2B-171717?style=flat-square&logo=python&logoColor=white) ![Vue](https://img.shields.io/badge/Vue-3-171717?style=flat-square&logo=vuedotjs&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-6-171717?style=flat-square&logo=vite&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-171717?style=flat-square)


# VTool 6.5.1.0

> Intelligente Multi-Site-Suche für Videos & Bilder mit erklärbarem Ranking und Download — local-first, datenschutzfreundlich.

## Was ist VTool?

VTool durchsucht mehrere öffentliche Video-/Bildquellen gleichzeitig, bewertet die zusammengeführten Ergebnisse mit transparenten Scoring-Engines (stable + beta), lernt per RL/DRL/PPO aus Ihrem Feedback, analysiert Thumbnails mit OpenCV/YOLO-Vision (nur Objekte und Szenenkontext) und lädt Medien herunter, an denen Sie die Rechte besitzen — bis zu verifiziertem 8K-Beta, wo die Quelle es wirklich anbietet.

## Funktionen

- Multi-Site-Suche (YouTube, Dailymotion, Internet Archive, Wikimedia Commons, SoundCloud u. a. via yt-dlp/öffentliche APIs)
- Erklärbares Ranking: BM25, Hashing-Embeddings, Cross-Features, Sigmoid-Kalibrierung, UCB-Exploration — jeder Score mit Aufschlüsselung
- **6.5.1.0 dynamisches Vision-Gewicht**: analysierte Thumbnails zählen mehr (bis 0,12), nicht analysierte ziehen den Score nicht mehr gegen null
- **6.5.1.0 A/B-Logging**: Stable-vs-Beta-Vergleiche werden lokal aufgezeichnet (Query gehasht), um Gewichte an echtem Feedback zu kalibrieren
- RL-/DRL-/PPO-Agenten und Provider-Gewichtung, die aus Klicks, Skips und Downloads lernen
- Reverse-Image-/Frame-Suche, Lens-artige Motivsuche, Bildsuche mit Pixelanalyse
- Web-UI, CLI, lokale HTTP-API, TypeScript-Frontend, Electron-Shell, Windows-Installer (Standard `C:\VTool`, in PATH eingetragen)

## Installation

Windows: `VTool-Setup-6.5.1.0.exe` aus den Releases ausführen (installiert standardmäßig nach `C:\VTool` und registriert PATH, sodass `vtool` in jedem Terminal läuft). Aus dem Quellcode: Python 3.11+, dann:

```bash
pip install -r requirements.txt
python -m vtool --help
```

## Verwendung

`vtool search "query"` · `vtool --help` für alle Befehle · Web-UI und API starten über die CLI. Scores lassen sich pro Ergebnis prüfen (Breakdown) und Engines im A/B vergleichen.

## Grenzen & Ehrlichkeit

- Laden Sie nur Inhalte herunter, an denen Sie die Rechte besitzen; respektieren Sie Nutzungsbedingungen und Urheberrecht. VTool umgeht weder DRM noch Paywalls.
- Vision erkennt generische Objekte, Szenenkontext und Gesichts*präsenz* — **keine Gesichtserkennung, keine Personenidentifikation**.
- Hashing-Embeddings sind lexikalisch, keine semantischen Modelle; Beta-Gewichte sind handgesetzte Prioren, bis A/B-Logs sie kalibrieren.
- 8K ist Beta und wird am echten Stream verifiziert; bietet eine Quelle weniger, sagt VTool das, statt still hochzuskalieren.
- Einige Provider hängen von yt-dlp und öffentlichen APIs ab und können brechen, wenn sich Sites ändern.

## Lizenz

MIT — siehe [LICENSE](LICENSE). Version **6.5.1.0** (einzige Wahrheitsquelle: `vtool/version.py`). Zurück zu [README.md](README.md).
