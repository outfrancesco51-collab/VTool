**Languages:** [English](README.md) · [Deutsch](README.de.md) · [Italiano](README.it.md) · [Français](README.fr.md) · [Español](README.es.md) · [العربية](README.ar.md) · [हिन्दी](README.hi.md) · [Português](README.pt.md) · [日本語](README.ja.md) · [中文](README.zh.md)

[![CI](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml/badge.svg?branch=v6.5.1.0)](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml) ![Version](https://img.shields.io/badge/version-6.5.1.0-171717?style=flat-square) ![Python](https://img.shields.io/badge/Python-3.11%2B-171717?style=flat-square&logo=python&logoColor=white) ![Vue](https://img.shields.io/badge/Vue-3-171717?style=flat-square&logo=vuedotjs&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-6-171717?style=flat-square&logo=vite&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-171717?style=flat-square)


# VTool 6.5.1.0

> Búsqueda inteligente multisitio de vídeo e imágenes, ranking explicable y descarga — local-first, respetuosa con la privacidad.

## ¿Qué es VTool?

VTool busca en varias fuentes públicas de vídeo/imagen a la vez, ordena los resultados fusionados con motores de scoring transparentes (stable + beta), aprende de tu feedback con agentes RL/DRL/PPO, analiza miniaturas con visión OpenCV/YOLO (solo objetos y contexto de escena) y descarga contenido del que tienes derechos, hasta 8K beta verificado donde la fuente lo ofrece de verdad.

## Funciones

- Búsqueda multisitio (YouTube, Dailymotion, Internet Archive, Wikimedia Commons, SoundCloud y más vía yt-dlp/API públicas)
- Ranking explicable: BM25, embeddings hashing, cross-features, calibración sigmoide, exploración UCB — cada score tiene su desglose
- **6.5.1.0 peso de visión dinámico**: las miniaturas analizadas cuentan más (hasta 0,12), las no analizadas ya no arrastran el score a cero
- **6.5.1.0 registro A/B**: comparaciones stable-vs-beta guardadas en local (consulta hasheada) para calibrar pesos con feedback real
- Agentes RL/DRL/PPO y ponderación de proveedores que aprenden de clics, skips y descargas
- Búsqueda inversa de imagen/frame, búsqueda de sujeto tipo Lens, búsqueda de imágenes con análisis de píxeles
- UI web, CLI, API HTTP local, frontend TypeScript, shell Electron, instalador Windows (defecto `C:\VTool`, añadido al PATH)

## Instalación

Windows: ejecuta `VTool-Setup-6.5.1.0.exe` desde Releases (instala en `C:\VTool` por defecto y registra el PATH, así `vtool` funciona en cualquier terminal). Desde el código: Python 3.11+, luego:

```bash
pip install -r requirements.txt
python -m vtool --help
```

## Uso

`vtool search "query"` · `vtool --help` para todos los comandos · la UI web y la API arrancan desde la CLI. Los scores se inspeccionan por resultado (breakdown) y los motores se comparan en A/B.

## Límites y honestidad

- Descarga solo contenido del que tengas derechos; respeta los términos de cada plataforma y el copyright. VTool no elude DRM ni paywalls.
- La visión detecta objetos genéricos, contexto de escena y *presencia* de rostros — **sin reconocimiento facial ni identificación de personas**.
- Los embeddings hashing son léxicos, no modelos semánticos; los pesos beta son priors manuales hasta que los registros A/B los calibren.
- El 8K es beta y se verifica contra el stream real; si una fuente ofrece menos, VTool lo dice en vez de reescalar en silencio.
- Algunos proveedores dependen de yt-dlp y API públicas y pueden romperse cuando los sitios cambian.

## Licencia

MIT — ver [LICENSE](LICENSE). Versión **6.5.1.0** (fuente única: `vtool/version.py`). Volver a [README.md](README.md).
