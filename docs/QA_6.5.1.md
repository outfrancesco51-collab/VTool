# QA avanzato VTool 6.5.1.0 — gate GO / NO-GO

Data: 2026-12-24 · Branch: `v6.5.1.0` · Regola Francy: merge su `main`
**solo se CI verde + QA GO**. Questo documento è il gate: se una riga
"bloccante" è rossa, è NO-GO anche con CI verde.

## Evidenze raccolte in ambiente (2026-12-24)

| Area | Prova | Esito |
|---|---|---|
| Test Python | `python -m unittest discover -s tests` → **381 test OK, 1 skipped** | ✅ |
| Test Rust composite | `cargo test` in `rust/vtool-composite` → 10/10 (easing, keyframe, blend, blur/bloom, chromatic/mask/grade, PNG/PPM, node graph+ciclo, brush/eraser/clone/fill/selection, transform 3D, demo+profili) | ✅ |
| Core no_std | `cargo test --no-default-features --features no-std --lib` → 10/10 su host (core alloc, **non** PSP reale) | ✅ con limite dichiarato |
| Test Rust CLI | `cargo test` in `rust/vtool-cli` → 2/2; `composite`, `composite-profiles`, `download` senza `--rights-confirmed` bloccato, `--help` completo | ✅ |
| Build frontend | `npm run build:vue` OK (dist-app rigenerata, JS ~223 kB) | ✅ |
| E2E ricerca reale | Playwright: query "gattini divertenti" → **38 risultati**, piano varianti/fan-out, toast, spinner | ✅ |
| E2E ricerca espansa | Toggle 🚀 Espansa → **203 risultati reali**, 203 badge Match % spiegato | ✅ |
| E2E musica | Ricerca "phonk" → 17 brani, play anteprima synth dichiarata, player/FX | ✅ |
| E2E settings/temi | 406 opzioni, ricerca "riverbero" → 4, tema Sunset applicato+salvato (toast) | ✅ |
| E2E chat | "che brano è Notte Luna?" → risposta identify con 5 candidati cliccabili | ✅ |
| E2E compositing UI | Canvas preview, timeline 4 layer con keyframe, node graph 9 nodi, ispettore bloom/chromatic/rotX | ✅ |
| Render Rust | `vtool-composite demo` 960×540 PNG (frame ispezionato visivamente) | ✅ |
| Logo | SVG nuovo + PNG/ICO generati da `scripts/make_logo.py`, ispezionati | ✅ (binari: vedi limiti) |
| MCP | initialize/tools-list/tools-call via stdio; config JSON validate | ✅ |
| Party signaling LAN | PeerServer locale: host+guest registrati (log server), codice, membri, chat relay backend | ✅ |
| Party P2P data/voce | Data channel WebRTC **non aperto** in sandbox (ICE/UDP ambiente); cloud PeerJS bloccato da proxy ambiente. Codice PeerJS standard + diagnostica ICE in UI | ⚠️ non bloccante dichiarato |

## Limiti onesti (non nascosti, non bloccanti se dichiarati)

- **Copertura siti**: API pubbliche + extractor yt-dlp installati.
  Nessuna promessa "migliaia di siti garantiti" (voce `planned` in catalogo).
- **GPU compositing**: design wgpu-ready, backend CPU testato; GPU reale
  `planned`. Export MP4 dal compositor Rust `planned` (frame PPM/PNG sì).
- **PSP lite**: core no_std-friendly e profilo documentato; **mai testato
  su PSP reale** (`planned`).
- **Musica catalogo**: schema metadati 440 brani/11 lingue, anteprima
  synth dichiarata; audio vero solo libreria utente con diritti.
- **Vision**: presenza persona/scena generica; **mai** riconoscimento
  facciale/identificazione. Training sintetico = accuratezza sintetica.
- **Chat router**: classificatore intenti, non un LLM; LLM = modello
  locale scelto dall'utente (Qwen via Ollama/Unsloth), nessun download auto.
- **Logo PNG/ICO**: generati e consegnati; il push snapshot del connettore
  GitHub accetta solo UTF-8, quindi i binari vanno caricati via web GitHub
  o generati in CI/installer con `scripts/make_logo.py` (SVG nel repo).
- **Settings**: 406 persistenti validate; quelle `config` nel catalogo
  hanno effetto nel modulo che le legge, non tutte cablate in UI.
- **Thumbnail** alcuni provider irraggiungibili dall'ambiente di test
  (proxy): card con fallback, nessun alt-text rotto.

## Gate

- [x] Test locali Python/Rust/frontend verdi
- [x] E2E browser reale (ricerca, espansa, musica, settings, chat, compositing)
- [x] Limiti dichiarati in README/catalogo/QA
- [ ] **CI GitHub verde su tutte le piattaforme** ← run 51614096512:
  Python Ubuntu/Windows/macOS-3.12, Rust Ubuntu/Windows, Frontend verdi;
  Python macOS 3.11 + Rust macOS **cancelled in coda** (runner non
  acquisito), job dipendenti skipped. Non è verde: re-push per nuova run,
  merge solo a run interamente verde.
- [ ] Merge su `main` solo dopo CI verde (istruzione Francy 2026-12-24)

**Verdetto QA: GO condizionato alla CI verde.** Se CI rossa per codice:
NO-GO, fix dal log reale e re-push. Se rossa solo per runner non
acquisito (infrastruttura), dichiararlo e non spacciarlo per verde.
