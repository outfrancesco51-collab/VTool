**Languages:** [English](README.md) · [Deutsch](README.de.md) · [Italiano](README.it.md) · [Français](README.fr.md) · [Español](README.es.md) · [العربية](README.ar.md) · [हिन्दी](README.hi.md) · [Português](README.pt.md) · [日本語](README.ja.md) · [中文](README.zh.md)

[![CI](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml/badge.svg?branch=v6.5.1.0)](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml) ![Version](https://img.shields.io/badge/version-6.5.1.0-7c5cff?style=flat-square) ![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white) ![Vue](https://img.shields.io/badge/Vue-3-4FC08D?style=flat-square&logo=vuedotjs&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-6-646CFF?style=flat-square&logo=vite&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)


# VTool 6.5.1.0

> Busca inteligente multissite de vídeo e imagem, ranking explicável e download — local-first, respeita a privacidade.

## O que é o VTool?

O VTool busca em várias fontes públicas de vídeo/imagem ao mesmo tempo, ordena os resultados combinados com motores de scoring transparentes (stable + beta), aprende com o seu feedback via agentes RL/DRL/PPO, analisa miniaturas com visão OpenCV/YOLO (apenas objetos e contexto de cena) e baixa mídia da qual você tem direitos, até 8K beta verificado onde a fonte realmente oferece.

## Recursos

- Busca multissite (YouTube, Dailymotion, Internet Archive, Wikimedia Commons, SoundCloud e mais via yt-dlp/APIs públicas)
- Ranking explicável: BM25, embeddings hashing, cross-features, calibração sigmoide, exploração UCB — cada score tem breakdown
- **6.5.1.0 peso de visão dinâmico**: miniaturas analisadas pesam mais (até 0,12), as não analisadas não arrastam mais o score para zero
- **6.5.1.0 log A/B**: comparações stable-vs-beta gravadas localmente (consulta com hash) para calibrar pesos com feedback real
- Agentes RL/DRL/PPO e ponderação de provedores que aprendem com cliques, skips e downloads
- Busca reversa de imagem/frame, busca de assunto estilo Lens, busca de imagens com análise de pixels
- UI web, CLI, API HTTP local, frontend TypeScript, shell Electron, instalador Windows (padrão `C:\VTool`, adicionado ao PATH)

## Instalação

Windows: execute `VTool-Setup-6.5.1.0.exe` das Releases (instala em `C:\VTool` por padrão e registra o PATH, então `vtool` funciona em qualquer terminal). Do código: Python 3.11+, depois:

```bash
pip install -r requirements.txt
python -m vtool --help
```

## Uso

`vtool search "query"` · `vtool --help` para todos os comandos · UI web e API partem da CLI. Scores podem ser inspecionados por resultado (breakdown) e motores comparados em A/B.

## Limites e honestidade

- Baixe apenas conteúdo do qual você tem direitos; respeite os termos das plataformas e o copyright. O VTool não contorna DRM nem paywalls.
- A visão detecta objetos genéricos, contexto de cena e *presença* de rostos — **sem reconhecimento facial, sem identificação de pessoas**.
- Embeddings hashing são lexicais, não modelos semânticos; pesos beta são priors manuais até os logs A/B calibrarem.
- 8K é beta e verificado no stream real; se a fonte oferece menos, o VTool diz em vez de fazer upscale em silêncio.
- Alguns provedores dependem de yt-dlp e APIs públicas e podem quebrar quando os sites mudam.

## Licença

MIT — veja [LICENSE](LICENSE). Versão **6.5.1.0** (fonte única: `vtool/version.py`). Voltar a [README.md](README.md).
