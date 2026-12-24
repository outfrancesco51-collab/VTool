**Languages:** [English](README.md) · [Deutsch](README.de.md) · [Italiano](README.it.md) · [Français](README.fr.md) · [Español](README.es.md) · [العربية](README.ar.md) · [हिन्दी](README.hi.md) · [Português](README.pt.md) · [日本語](README.ja.md) · [中文](README.zh.md)

[![CI](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml/badge.svg?branch=v6.5.1.0)](https://github.com/outfrancesco51-collab/VTool/actions/workflows/build.yaml) ![Version](https://img.shields.io/badge/version-6.5.1.0-171717?style=flat-square) ![Python](https://img.shields.io/badge/Python-3.11%2B-171717?style=flat-square&logo=python&logoColor=white) ![Vue](https://img.shields.io/badge/Vue-3-171717?style=flat-square&logo=vuedotjs&logoColor=white) ![Vite](https://img.shields.io/badge/Vite-6-171717?style=flat-square&logo=vite&logoColor=white) ![License: MIT](https://img.shields.io/badge/License-MIT-171717?style=flat-square)


# VTool 6.5.1.0

> インテリジェントなマルチサイト動画・画像検索、説明可能なランキングとダウンロード — ローカルファースト、プライバシー尊重。

## VToolとは？

VToolは複数の公開動画・画像ソースを同時に検索し、統合結果を透明なスコアリングエンジン（stable + beta）で順位付けし、RL/DRL/PPOエージェントでフィードバックから学習し、OpenCV/YOLOビジョンでサムネイルを解析し（物体とシーン文脈のみ）、権利を持つメディアをダウンロードします。ソースが実際に提供する場合は検証済み8Kベータまで対応します。

## 機能

- マルチサイト検索（YouTube、Dailymotion、Internet Archive、Wikimedia Commons、SoundCloudなど、yt-dlp／公開API経由）
- 説明可能なランキング：BM25、ハッシング埋め込み、クロス特徴、シグモイド較正、UCB探索 — 全スコアに内訳あり
- **6.5.1.0 動的ビジョン重み**：解析済みサムネイルはより重く（最大0.12）、未解析のものはスコアをゼロへ引っ張らなくなりました
- **6.5.1.0 A/Bロギング**：stable対betaの比較をローカル記録（クエリはハッシュ化）し、実フィードバックで重みを較正
- クリック・スキップ・ダウンロードから学ぶRL/DRL/PPOエージェントとプロバイダ重み付け
- 逆画像／フレーム検索、Lens風の被写体検索、ピクセル解析付き画像検索
- Web UI、CLI、ローカルHTTP API、TypeScriptフロントエンド、Electronシェル、Windowsインストーラー（既定 `C:\VTool`、PATH登録）

## インストール

Windows：Releasesの `VTool-Setup-6.5.1.0.exe` を実行（既定で `C:\VTool` にインストールしPATH登録、`vtool` がどのターミナルでも使えます）。ソースから：Python 3.11+、その後：

```bash
pip install -r requirements.txt
python -m vtool --help
```

## 使い方

`vtool search "query"` · 全コマンドは `vtool --help` · Web UIとAPIはCLIから起動。スコアは結果ごとに確認でき（breakdown）、エンジンはA/B比較できます。

## 制限と正直さ

- 権利を持つコンテンツのみダウンロードしてください。各プラットフォームの規約と著作権を尊重してください。VToolはDRMやペイウォールを回避しません。
- ビジョンは一般物体、シーン文脈、顔の*存在*のみ検出 — **顔認識なし、人物特定なし**。
- ハッシング埋め込みは語彙的で意味モデルではありません。beta重みはA/Bログで較正されるまで手設定の事前値です。
- 8Kはベータで実ストリームに対して検証されます。ソースが低品質のみなら、黙ってアップスケールせず明示します。
- 一部のプロバイダはyt-dlpと公開APIに依存し、サイト変更で壊れることがあります。

## ライセンス

MIT — [LICENSE](LICENSE) を参照。バージョン **6.5.1.0**（単一の真実源：`vtool/version.py`）。[README.md](README.md) に戻る。
