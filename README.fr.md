**Languages:** [English](README.md) · [Deutsch](README.de.md) · [Italiano](README.it.md) · [Français](README.fr.md) · [Español](README.es.md) · [العربية](README.ar.md) · [हिन्दी](README.hi.md) · [Português](README.pt.md) · [日本語](README.ja.md) · [中文](README.zh.md)

[![CI](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml/badge.svg?branch=v6.5.1.0)](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml) ![Version](https://img.shields.io/badge/version-6.5.1.0-171717?style=flat-square) ![Python](https://img.shields.io/badge/Python-3.11%2B-171717?style=flat-square&logo=python&logoColor=white) ![Vue](https://img.shields.io/badge/Vue-3-171717?style=flat-square&logo=vuedotjs&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-6-171717?style=flat-square&logo=vite&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-171717?style=flat-square)


# VTool 6.5.1.0

> Recherche intelligente multi-sites de vidéos et d'images, classement explicable et téléchargement — local-first, respectueux de la vie privée.

## Qu'est-ce que VTool ?

VTool interroge plusieurs sources publiques vidéo/image à la fois, classe les résultats fusionnés avec des moteurs de scoring transparents (stable + beta), apprend de vos retours avec des agents RL/DRL/PPO, analyse les miniatures par vision OpenCV/YOLO (objets et contexte de scène uniquement) et télécharge les médias dont vous avez les droits, jusqu'à la 8K beta vérifiée quand la source la fournit vraiment.

## Fonctionnalités

- Recherche multi-sites (YouTube, Dailymotion, Internet Archive, Wikimedia Commons, SoundCloud et autres via yt-dlp/API publiques)
- Classement explicable : BM25, embeddings par hachage, cross-features, calibration sigmoïde, exploration UCB — chaque score est décomposé
- **6.5.1.0 poids vision dynamique** : les miniatures analysées comptent plus (jusqu'à 0,12), les autres ne tirent plus le score vers zéro
- **6.5.1.0 journal A/B** : comparaisons stable-vs-beta enregistrées en local (requête hachée) pour calibrer les poids sur de vrais retours
- Agents RL/DRL/PPO et pondération des fournisseurs qui apprennent des clics, skips et téléchargements
- Recherche inversée image/frame, recherche de sujet type Lens, recherche d'images avec analyse de pixels
- UI web, CLI, API HTTP locale, frontend TypeScript, shell Electron, installeur Windows (défaut `C:\VTool`, ajouté au PATH)

## Installation

Windows : lancez `VTool-Setup-6.5.1.0.exe` depuis les Releases (installe dans `C:\VTool` par défaut et enregistre le PATH, donc `vtool` marche dans tout terminal). Depuis les sources : Python 3.11+, puis :

```bash
pip install -r requirements.txt
python -m vtool --help
```

## Utilisation

`vtool search "query"` · `vtool --help` pour toutes les commandes · UI web et API démarrent depuis la CLI. Les scores s'inspectent par résultat (breakdown) et les moteurs se comparent en A/B.

## Limites et honnêteté

- Ne téléchargez que des contenus dont vous avez les droits ; respectez les conditions des plateformes et le droit d'auteur. VTool ne contourne ni DRM ni paywalls.
- La vision détecte objets génériques, contexte de scène et *présence* de visages — **aucune reconnaissance faciale, aucune identification de personnes**.
- Les embeddings par hachage sont lexicaux, pas des modèles sémantiques ; les poids beta sont des priors manuels jusqu'à calibration par les journaux A/B.
- La 8K est beta et vérifiée sur le flux réel ; si une source offre moins, VTool le dit au lieu d'upscaler en silence.
- Certains fournisseurs dépendent de yt-dlp et d'API publiques et peuvent casser quand les sites changent.

## Licence

MIT — voir [LICENSE](LICENSE). Version **6.5.1.0** (source unique : `vtool/version.py`). Retour à [README.md](README.md).
