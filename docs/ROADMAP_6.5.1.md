# Roadmap v6.5.1.0 — expand the project

Branch: `v6.5.1.0`

## Shipped on this branch (foundation)

- Dual-stack ML + Deep RL (RL not replaced)
- `vtool-vision-1` subject/scene reverse search (≤200 matches)
- CI: Raspberry Pi source package + standalone C++ job + multi-OS tests
- Clean icon.svg
- TypeScript modules: vision-client, dual-stack-client, webrtc-party
- Docs for vision + dual stack

## Next increments (same branch / follow-up PRs)

1. Wire `/api/v2/vision/*` and `/api/v2/rank/dual-stack` fully in `web.py`
2. Dear ImGui panels: search, lens, party, library
3. Expand providers + reciprocal-rank fusion for 200-match lists
4. Feedback JSONL → ML ranker training loop polish
5. Electron + native WebRTC screen share end-to-end tests
6. ARM64 native wheel / Pi binary when runners available
7. Hub All-in-one game-asset + local codegen panels
8. More TS pages: Vision Lab, Dual-Stack debugger, Match gallery

## Privacy invariant

Always: objects, scene, presence — **never** facial recognition or person identification.
