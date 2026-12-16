# TTS, Backend API, Integrations, QA (v6.5)

## Text-to-speech — navigator voice
- Web UI: TTS panel uses the Web Speech API and prefers the Italian
  system voice (Chrome: "Google italiano", navigator-style). VTool does
  not bundle or redistribute Google voices.
- CLI: `python -m vtool tts status|plan|speak "testo" [--backend ...]`
- Optional backends: Piper local (`VTOOL_PIPER_MODEL=/path/model.onnx`,
  binary `piper`) and gTTS if installed. No automatic downloads.
- Settings: `tts_backend/lang/rate/pitch/volume/voice_hint/enabled`.

## Backend API (local HTTP)
- `GET /api/health`, `GET /api/v2/health|tools|system|games`
- `POST /api/tts/plan`, `POST /api/v2/tts/plan|subtitles|ai/chat`
- OpenAI-compatible: `GET /v1/models`, `POST /v1/chat/completions`
  (proxies to a local Strata/Ollama/llama.cpp server when reachable,
  otherwise answers with the local RAG and says so).

## Integrations (verified Dec 2026, configurable, no auto-install)
- Strata (github.com/Niko1221/Strata, MIT): local inference engine,
  OpenAI/Anthropic-compatible server, default `127.0.0.1:8080`.
  `VTOOL_AI_SERVER=http://127.0.0.1:8080/v1 python -m vtool ai probe`
- OpenCode (github.com/anomalyco/opencode, MIT): coding agent,
  `opencode.json`, `provider/model` ids, local providers via baseURL.
  `python -m vtool ai opencode-config > opencode.json`
- Computer/game tools: `python -m vtool computer system|disks|processes|games|benchmark`
- Extra tools: `python -m vtool tools subtitles|transcript|chapters|dedupe|duplicates|probe|playlist|safe-name`

## QA
`python -m vtool qa` (full) / `--quick`: compile, imports, CLI help,
offline CLI smoke, settings roundtrip, TTS plan, web handler in-process
(incl. /v1), unit tests. Live providers, GPU, PyInstaller and browser
voices are not verified by offline QA.

## Vision Pro, image generation, streaming, themes, music
- YOLO large configurable (`vision-pro catalog|detect|opencv|motion|track-demo`):
  generic COCO classes only, anonymous track IDs, no person identification,
  no automatic weight downloads.
- Image generation local (`imagegen catalog|status|generate|dataset|finetune-plan`):
  Qwen Image 2.1/Turbo default, FLUX/SDXL configurable, LoRA fine-tuning plans.
- Streaming (`stream check|party-create|info`): legal/user content only,
  HLS/DASH/direct/local/YouTube embed, watch-party chat+sync, WebRTC signaling.
  8K only when the source really offers 4320p.
- 8 seasonal themes in `frontend/src/themes.ts` + WebAudio sounds in
  `frontend/src/sounds.ts`; Electron desktop in `frontend/electron/`.
- Music offline (`music scan|import|search|state|download-plan`): local
  library/playlists/queue; yt-dlp audio only for content you have rights to.
