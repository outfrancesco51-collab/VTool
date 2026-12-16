# VTool frontend (TypeScript)

Client tipizzato, senza framework e senza dipendenze runtime, per l'API HTTP
di VTool (`vtool/web.py`). Solo `fetch` standard: browser moderni e Node ≥ 18.

## Struttura

- `src/api-client.ts` — `VToolClient` con timeout, abort esterno ed errori
  tipizzati (`VToolApiError`, `VToolTimeoutError`, `VToolNetworkError`)
- `src/types.ts` — tipi dei payload reali del backend (campi in snake_case)

## Uso

```ts
import { VToolClient, VToolApiError } from "./src/api-client.js";

// Stessa origine della Web UI; da Node o altra origine:
// new VToolClient({ baseUrl: "http://127.0.0.1:8765", timeoutMs: 30_000 })
const client = new VToolClient();

const { results, analysis } = await client.search("video ep 3", { deep: true });
const images = await client.images("camion rosso");
const saved = await client.downloadImage(images.results[0]);

const lens = await client.lens(fileInput.files[0]); // File/Blob/byte/base64
const reply = await client.chat("Che colori ci sono?", lens);

const settings = await client.getSettings();
await client.updateSettings({ scoring_engine: "beta", deep_search: false });

try {
  await client.search("query", { timeoutMs: 5_000 });
} catch (err) {
  if (err instanceof VToolApiError) console.error(err.status, err.message);
  else throw err; // VToolTimeoutError / VToolNetworkError / abort esterno
}
```

Metodi: `search`, `keywords`, `images`, `downloadImage`, `lens`, `chat`,
`getSettings`, `updateSettings`. Ogni metodo accetta `{ timeoutMs, signal,
headers }`; `timeoutMs: 0` disattiva il timeout (default 60 s).

Note: `lens` rifiuta immagini oltre 12 MB prima dell'invio, come il server;
l'analisi è locale e i volti sono solo presenza, mai identificazione.

## Build

```bash
npm install        # solo TypeScript (devDependency)
npm run typecheck  # tsc --noEmit, strict
npm run build      # emette dist/*.js + dist/*.d.ts (ESM)
```
