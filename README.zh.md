**Languages:** [English](README.md) · [Deutsch](README.de.md) · [Italiano](README.it.md) · [Français](README.fr.md) · [Español](README.es.md) · [العربية](README.ar.md) · [हिन्दी](README.hi.md) · [Português](README.pt.md) · [日本語](README.ja.md) · [中文](README.zh.md)

[![CI](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml/badge.svg?branch=v6.5.1.0)](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml) ![Version](https://img.shields.io/badge/version-6.5.1.0-171717?style=flat-square) ![Python](https://img.shields.io/badge/Python-3.11%2B-171717?style=flat-square&logo=python&logoColor=white) ![Vue](https://img.shields.io/badge/Vue-3-171717?style=flat-square&logo=vuedotjs&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-6-171717?style=flat-square&logo=vite&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-171717?style=flat-square)


# VTool 6.5.1.0

> 智能多站点视频与图片搜索、可解释排名与下载 — 本地优先，尊重隐私。

## VTool 是什么？

VTool 同时搜索多个公开视频/图片来源，用透明的评分引擎（stable + beta）对合并结果排名，通过 RL/DRL/PPO 智能体从你的反馈中学习，用 OpenCV/YOLO 视觉分析缩略图（仅物体与场景上下文），并下载你拥有权利的媒体 — 在来源确实提供时最高支持经验证的 8K beta。

## 功能

- 多站点搜索（YouTube、Dailymotion、Internet Archive、Wikimedia Commons、SoundCloud 等，经 yt-dlp/公开 API）
- 可解释排名：BM25、哈希嵌入、交叉特征、sigmoid 校准、UCB 探索 — 每个分数都有明细
- **6.5.1.0 动态视觉权重**：已分析缩略图权重更高（最高 0.12），未分析的不再把分数拖向零
- **6.5.1.0 A/B 日志**：stable 与 beta 对比本地记录（查询经哈希），用真实反馈校准权重
- 从点击、跳过和下载中学习的 RL/DRL/PPO 智能体与提供方加权
- 反向图片/帧搜索、Lens 风格主体搜索、带像素分析的图片搜索
- Web UI、CLI、本地 HTTP API、TypeScript 前端、Electron 外壳、Windows 安装程序（默认 `C:\VTool`，加入 PATH）

## 安装

Windows：运行 Releases 中的 `VTool-Setup-6.5.1.0.exe`（默认安装到 `C:\VTool` 并注册 PATH，`vtool` 可在任意终端使用）。从源码：Python 3.11+，然后：

```bash
pip install -r requirements.txt
python -m vtool --help
```

## 使用

`vtool search "query"` · `vtool --help` 查看全部命令 · Web UI 与 API 从 CLI 启动。可按结果查看分数明细（breakdown），并 A/B 比较引擎。

## 限制与诚实说明

- 仅下载你拥有权利的内容；遵守各平台条款与版权。VTool 不绕过 DRM 或付费墙。
- 视觉仅检测通用物体、场景上下文和人脸*存在* — **无人脸识别、无人物身份识别**。
- 哈希嵌入是词汇性的，不是语义模型；在 A/B 日志校准之前，beta 权重是手工先验。
- 8K 为 beta 并按真实流验证；来源只提供较低质量时，VTool 会明说而不是静默放大。
- 部分提供方依赖 yt-dlp 与公开 API，站点变化时可能失效。

## 许可证

MIT — 见 [LICENSE](LICENSE)。版本 **6.5.1.0**（单一事实源：`vtool/version.py`）。返回 [README.md](README.md)。
