/**
 * Client tipizzato per l'API HTTP di VTool (`vtool/web.py`).
 *
 * Zero dipendenze, solo `fetch` standard (browser e Node >= 18):
 *
 * ```ts
 * import { VToolClient } from "./api-client.js";
 *
 * const client = new VToolClient(); // stessa origine della Web UI
 * const { results } = await client.search("video ep 3", { deep: true });
 * const settings = await client.updateSettings({ scoring_engine: "beta" });
 * ```
 *
 * Fuori dal browser (o con frontend su un'altra origine) passa `baseUrl`,
 * es. `new VToolClient({ baseUrl: "http://127.0.0.1:8765" })`.
 */

import type {
  ApiErrorBody,
  ChatResponse,
  ImageDownloadResponse,
  ImageResult,
  ImagesResponse,
  KeywordsResponse,
  LensAnalysis,
  LensInput,
  SearchResponse,
  Settings,
  SettingsPatch,
} from "./types.js";

export type {
  ApiErrorBody,
  ChatResponse,
  Detection,
  ImageDownloadResponse,
  ImageResult,
  ImagesResponse,
  KeywordsResponse,
  LensAnalysis,
  LensInput,
  Provider,
  Quality,
  QueryAnalysis,
  RlEngine,
  ScoringEngine,
  SearchResponse,
  Settings,
  SettingsPatch,
  VideoResult,
} from "./types.js";

/** Timeout di default: la ricerca multi-sito può richiedere decine di secondi. */
export const DEFAULT_TIMEOUT_MS = 60_000;

/** Limite upload Lens lato server (`/api/lens` rifiuta oltre 12 MB). */
export const MAX_LENS_BYTES = 12_000_000;

/** Errore base del client: `code` è stabile e pensato per il controllo di flusso. */
export class VToolError extends Error {
  readonly code: string;

  constructor(message: string, code: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = new.target.name;
    this.code = code;
  }
}

/** Il server ha risposto con uno status non-2xx (o `{"ok": false}`). */
export class VToolApiError extends VToolError {
  readonly status: number;
  readonly url: string;
  readonly body: ApiErrorBody | string | null;

  constructor(
    message: string,
    init: {
      status: number;
      url: string;
      body: ApiErrorBody | string | null;
      code?: string;
    },
  ) {
    super(message, init.code ?? "api_error");
    this.status = init.status;
    this.url = init.url;
    this.body = init.body;
  }
}

/** La richiesta ha superato il timeout configurato ed è stata abortita. */
export class VToolTimeoutError extends VToolError {
  readonly timeoutMs: number;
  readonly url: string;

  constructor(url: string, timeoutMs: number) {
    super(`Richiesta a ${url} scaduta dopo ${timeoutMs} ms`, "timeout");
    this.timeoutMs = timeoutMs;
    this.url = url;
  }
}

/** `fetch` è fallita prima di una risposta (rete, DNS, CORS, server giù). */
export class VToolNetworkError extends VToolError {
  readonly url: string;

  constructor(url: string, cause: unknown) {
    super(
      `Impossibile raggiungere ${url}: ${
        cause instanceof Error ? cause.message : String(cause)
      }`,
      "network_error",
      { cause },
    );
    this.url = url;
  }
}

export interface VToolClientOptions {
  /** Origine del server VTool; default `""` (stessa origine del frontend). */
  baseUrl?: string;
  /** Timeout per richiesta in ms; default {@link DEFAULT_TIMEOUT_MS}. `0` = nessun timeout. */
  timeoutMs?: number;
  /** Header aggiuntivi inviati con ogni richiesta. */
  headers?: HeadersInit;
  /** `fetch` alternativa (test, polyfill); default quella globale. */
  fetchFn?: typeof fetch;
}

export interface RequestOptions {
  /** Timeout per questa singola richiesta; `0` = nessun timeout. */
  timeoutMs?: number;
  /** Segnale di abort esterno, combinato con il timeout. */
  signal?: AbortSignal;
  headers?: HeadersInit;
}

export interface SearchOptions extends RequestOptions {
  /**
   * Ricerca approfondita multi-pass. Se omesso, vale l'impostazione
   * `deep_search` salvata sul server.
   */
  deep?: boolean;
}

export interface LensOptions extends RequestOptions {
  /** Nome file originale (utile per il controllo estensione lato server). */
  filename?: string;
}

export class VToolClient {
  readonly baseUrl: string;
  readonly timeoutMs: number;
  readonly #headers: HeadersInit | undefined;
  readonly #fetchFn: typeof fetch;

  constructor(options: VToolClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "").replace(/\/+$/, "");
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.#headers = options.headers;
    const fetchFn = options.fetchFn ?? globalThis.fetch;
    if (typeof fetchFn !== "function") {
      throw new VToolError(
        "fetch non disponibile: usa un browser moderno o Node >= 18, " +
          "oppure passa fetchFn nelle opzioni",
        "fetch_unavailable",
      );
    }
    // Bind: in alcuni browser fetch non legato solleva "Illegal invocation".
    this.#fetchFn = fetchFn.bind(globalThis);
  }

  /** `GET /api/search` — ricerca video multi-sito con ranking AI. */
  async search(query: string, options: SearchOptions = {}): Promise<SearchResponse> {
    const params = new URLSearchParams({ q: requireText(query, "query") });
    if (options.deep !== undefined) {
      params.set("deep", options.deep ? "1" : "0");
    }
    return this.#request<SearchResponse>(`/api/search?${params}`, {}, options);
  }

  /** `GET /api/keywords` — analisi query e piano multi-pass, senza cercare. */
  async keywords(query: string, options: RequestOptions = {}): Promise<KeywordsResponse> {
    const params = new URLSearchParams({ q: requireText(query, "query") });
    return this.#request<KeywordsResponse>(`/api/keywords?${params}`, {}, options);
  }

  /** `GET /api/images` — ricerca immagini libere (Commons/Openverse) con ranking. */
  async images(query: string, options: RequestOptions = {}): Promise<ImagesResponse> {
    const params = new URLSearchParams({ q: requireText(query, "query") });
    return this.#request<ImagesResponse>(`/api/images?${params}`, {}, options);
  }

  /** `POST /api/images/download` — salva sul server un'immagine dai risultati. */
  async downloadImage(
    image: ImageResult,
    options: RequestOptions = {},
  ): Promise<ImageDownloadResponse> {
    if (!image?.url) {
      throw new VToolError("downloadImage: image.url mancante", "invalid_argument");
    }
    return this.#request<ImageDownloadResponse>(
      "/api/images/download",
      { method: "POST", body: JSON.stringify(image) },
      options,
    );
  }

  /**
   * `POST /api/lens` — analisi locale di un'immagine (colori, oggetti,
   * presenza volti, OCR, scena, query suggerite). Nessuna identificazione.
   * Accetta `File`/`Blob`, `ArrayBuffer`, `Uint8Array` o base64/data URL.
   */
  async lens(input: LensInput, options: LensOptions = {}): Promise<LensAnalysis> {
    const { image_b64, filename } = await encodeLensInput(input, options.filename);
    return this.#request<LensAnalysis>(
      "/api/lens",
      { method: "POST", body: JSON.stringify({ image_b64, filename }) },
      options,
    );
  }

  /**
   * `POST /api/chat` — domanda in linguaggio naturale sull'immagine
   * analizzata con {@link lens}; passa l'analisi per risposte ancorate ai dati.
   */
  async chat(
    question: string,
    lens?: LensAnalysis | null,
    options: RequestOptions = {},
  ): Promise<ChatResponse> {
    return this.#request<ChatResponse>(
      "/api/chat",
      {
        method: "POST",
        body: JSON.stringify({
          question: requireText(question, "question"),
          lens: lens ?? null,
        }),
      },
      options,
    );
  }

  /** `GET /api/settings` — impostazioni correnti. */
  async getSettings(options: RequestOptions = {}): Promise<Settings> {
    return this.#request<Settings>("/api/settings", {}, options);
  }

  /**
   * `POST /api/settings` — applica una patch validata/clampata dal server
   * e restituisce le impostazioni risultanti.
   */
  async updateSettings(
    patch: SettingsPatch,
    options: RequestOptions = {},
  ): Promise<Settings> {
    return this.#request<Settings>(
      "/api/settings",
      { method: "POST", body: JSON.stringify(patch) },
      options,
    );
  }

  async #request<T>(
    path: string,
    init: { method?: string; body?: string },
    options: RequestOptions,
  ): Promise<T> {
    if (options.signal?.aborted) throw options.signal.reason;
    const url = `${this.baseUrl}${path}`;
    const timeoutMs = options.timeoutMs ?? this.timeoutMs;
    const controller = new AbortController();
    let timedOut = false;
    const timer =
      timeoutMs > 0
        ? setTimeout(() => {
            timedOut = true;
            controller.abort();
          }, timeoutMs)
        : undefined;
    const onExternalAbort = () => controller.abort(options.signal?.reason);
    if (options.signal) {
      if (options.signal.aborted) controller.abort(options.signal.reason);
      else options.signal.addEventListener("abort", onExternalAbort, { once: true });
    }

    const headers = new Headers(this.#headers);
    if (options.headers) {
      new Headers(options.headers).forEach((value, key) => headers.set(key, value));
    }
    if (!headers.has("Accept")) headers.set("Accept", "application/json");
    if (init.body !== undefined && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }

    let response: Response;
    try {
      response = await this.#fetchFn(url, {
        method: init.method ?? "GET",
        headers,
        signal: controller.signal,
        ...(init.body !== undefined ? { body: init.body } : {}),
      });
    } catch (cause) {
      if (timedOut) throw new VToolTimeoutError(url, timeoutMs);
      if (options.signal?.aborted) throw options.signal.reason ?? cause;
      throw new VToolNetworkError(url, cause);
    } finally {
      if (timer !== undefined) clearTimeout(timer);
      options.signal?.removeEventListener("abort", onExternalAbort);
    }

    const text = await response.text();
    let parsed: unknown = null;
    if (text) {
      try {
        parsed = JSON.parse(text) as unknown;
      } catch {
        parsed = null;
      }
    }

    if (!response.ok || (isRecord(parsed) && parsed["ok"] === false)) {
      const body: ApiErrorBody | string | null = isRecord(parsed)
        ? (parsed as ApiErrorBody)
        : text
          ? text.slice(0, 500)
          : null;
      const serverMessage =
        isRecord(parsed) && typeof parsed["error"] === "string"
          ? parsed["error"]
          : null;
      throw new VToolApiError(
        serverMessage ?? `VTool API: HTTP ${response.status} su ${path}`,
        {
          status: response.status,
          url,
          body,
          ...(isRecord(parsed) && typeof parsed["code"] === "string"
            ? { code: parsed["code"] }
            : {}),
        },
      );
    }

    if (parsed === null) {
      throw new VToolApiError(`Risposta non JSON da ${path}`, {
        status: response.status,
        url,
        body: text ? text.slice(0, 500) : null,
        code: "invalid_response",
      });
    }
    return parsed as T;
  }
}

function requireText(value: string, name: string): string {
  const trimmed = typeof value === "string" ? value.trim() : "";
  if (!trimmed) {
    throw new VToolError(`${name} non può essere vuota`, "invalid_argument");
  }
  return trimmed;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

async function encodeLensInput(
  input: LensInput,
  filename: string | undefined,
): Promise<{ image_b64: string; filename: string }> {
  if (typeof input === "string") {
    // Accetta base64 puro o data URL ("data:image/png;base64,....").
    const base64 = input.replace(/^data:[^;,]*;base64,/, "").replace(/\s/g, "");
    if (!base64) {
      throw new VToolError("lens: immagine base64 vuota", "invalid_argument");
    }
    // Stima byte decodificati senza decodificare davvero.
    const padding = base64.endsWith("==") ? 2 : base64.endsWith("=") ? 1 : 0;
    assertLensSize(Math.floor((base64.length * 3) / 4) - padding);
    return { image_b64: base64, filename: filename ?? "" };
  }

  let bytes: Uint8Array;
  let name = filename ?? "";
  if (input instanceof Uint8Array) {
    bytes = input;
  } else if (input instanceof ArrayBuffer) {
    bytes = new Uint8Array(input);
  } else if (typeof Blob !== "undefined" && input instanceof Blob) {
    bytes = new Uint8Array(await input.arrayBuffer());
    if (!name && "name" in input && typeof input.name === "string") {
      name = input.name; // File
    }
  } else {
    throw new VToolError(
      "lens: input non supportato (usa File/Blob, ArrayBuffer, Uint8Array o base64)",
      "invalid_argument",
    );
  }
  assertLensSize(bytes.byteLength);
  return { image_b64: bytesToBase64(bytes), filename: name };
}

function assertLensSize(byteLength: number): void {
  if (byteLength === 0) {
    throw new VToolError("lens: immagine vuota", "invalid_argument");
  }
  if (byteLength > MAX_LENS_BYTES) {
    throw new VToolError(
      `lens: immagine troppo grande (${byteLength} byte, max ${MAX_LENS_BYTES})`,
      "image_too_large",
    );
  }
}

function bytesToBase64(bytes: Uint8Array): string {
  const nodeBuffer = (
    globalThis as { Buffer?: { from(data: Uint8Array): { toString(enc: string): string } } }
  ).Buffer;
  if (nodeBuffer) return nodeBuffer.from(bytes).toString("base64");
  // Browser: btoa a chunk per non sforare lo stack con immagini grandi.
  let binary = "";
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    binary += String.fromCharCode(...bytes.subarray(i, i + CHUNK));
  }
  return btoa(binary);
}
