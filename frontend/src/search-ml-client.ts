/**
 * Client per la ricerca ML multi-provider: prova gli endpoint server
 * (`/api/search-ai`, `/api/search-ai/plan`, feedback) e, se non sono
 * disponibili, ricade sul motore locale di `search-ml.ts` riordinando
 * i risultati gia ottenuti. Nessuna chiave lato client: i provider
 * con API key restano configurati solo sul server (env dell'utente).
 */
import {
  ProviderWeighter,
  advancedRank,
  canonicalUrl,
  expandQuery,
  rrfFuse,
  type QueryExpansion,
  type RankedDocument,
  type SearchDocument,
} from "./search-ml.js";

export const AI_PROVIDERS = [
  "perplexity", "tavily", "brave", "searxng", "local_rag",
] as const;
export type AiProvider = (typeof AI_PROVIDERS)[number];

export interface SearchMlSettings {
  /** Lambda MMR: 1 = pura rilevanza, valori bassi = piu diversita. */
  diversify: number;
  dedupe: boolean;
  expansion: boolean;
  maxSources: number;
  /** Peso del consenso multi-provider aggiunto allo score. */
  consensusBonus: number;
  preferredProvider: AiProvider | "auto";
  explain: boolean;
}

export const DEFAULT_SEARCH_ML_SETTINGS: SearchMlSettings = {
  diversify: 0,
  dedupe: true,
  expansion: true,
  maxSources: 10,
  consensusBonus: 0.02,
  preferredProvider: "auto",
  explain: true,
};

export function clampSettings(
  patch: Partial<SearchMlSettings>,
  base: SearchMlSettings = DEFAULT_SEARCH_ML_SETTINGS,
): SearchMlSettings {
  const merged = { ...base, ...patch };
  return {
    diversify: Math.min(1, Math.max(0, merged.diversify || 0)),
    dedupe: Boolean(merged.dedupe),
    expansion: Boolean(merged.expansion),
    maxSources: Math.min(50, Math.max(1, Math.round(merged.maxSources || 10))),
    consensusBonus: Math.min(0.2, Math.max(0, merged.consensusBonus || 0)),
    preferredProvider:
      merged.preferredProvider === "auto" ||
      (AI_PROVIDERS as readonly string[]).includes(merged.preferredProvider)
        ? merged.preferredProvider
        : "auto",
    explain: Boolean(merged.explain),
  };
}

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
}

const SETTINGS_KEY = "vtool.search-ml.settings";
const FEEDBACK_KEY = "vtool.search-ml.feedback";

function defaultStorage(): StorageLike | undefined {
  try {
    return typeof localStorage !== "undefined" ? localStorage : undefined;
  } catch {
    return undefined;
  }
}

/** Impostazioni + feedback persistiti localmente (storage iniettabile). */
export class SearchMlStore {
  settings: SearchMlSettings;
  weighter: ProviderWeighter;

  constructor(private readonly storage: StorageLike | undefined = defaultStorage()) {
    this.settings = { ...DEFAULT_SEARCH_ML_SETTINGS };
    this.weighter = new ProviderWeighter([...AI_PROVIDERS]);
    try {
      const rawSettings = this.storage?.getItem(SETTINGS_KEY);
      if (rawSettings) {
        this.settings = clampSettings(
          JSON.parse(rawSettings) as Partial<SearchMlSettings>,
        );
      }
      const rawFeedback = this.storage?.getItem(FEEDBACK_KEY);
      if (rawFeedback) {
        this.weighter = ProviderWeighter.fromJSON(
          JSON.parse(rawFeedback) as ReturnType<ProviderWeighter["toJSON"]>,
        );
      }
    } catch {
      // Storage corrotto/non disponibile: si riparte dai default.
    }
  }

  saveSettings(patch: Partial<SearchMlSettings>): SearchMlSettings {
    this.settings = clampSettings(patch, this.settings);
    this.storage?.setItem(SETTINGS_KEY, JSON.stringify(this.settings));
    return this.settings;
  }

  recordFeedback(
    provider: string,
    action: "click" | "download" | "dwell" | "impression" | "skip" | "error",
    latencyMs?: number,
  ): number {
    const rewards = {
      click: 1, download: 1, dwell: 0.7, impression: 0.4, skip: 0.2,
      error: 0,
    } as const;
    const reward = rewards[action];
    this.weighter.update(provider, reward, {
      ...(latencyMs !== undefined ? { latencyMs } : {}),
      error: action === "error",
      decay: 0.995,
    });
    this.storage?.setItem(FEEDBACK_KEY, JSON.stringify(this.weighter.toJSON()));
    return reward;
  }

  providerWeights(): Record<string, number> {
    return this.weighter.weights([...AI_PROVIDERS]);
  }

  providerRanking(): string[] {
    return this.weighter.ranking([...AI_PROVIDERS]);
  }
}

export interface MergedSource extends SearchDocument {
  providers: string[];
  foundIn: number;
  rrfScore: number;
}

/** Fonde fonti di piu provider: dedup URL canonica + RRF pesato. */
export function mergeSources(
  resultsByProvider: Record<string, SearchDocument[]>,
  weighter?: ProviderWeighter,
): MergedSource[] {
  const providers = Object.keys(resultsByProvider).sort();
  const weights = weighter?.weights(providers) ?? {};
  const byKey = new Map<string, MergedSource>();
  const rankings: string[][] = [];
  const rankingWeights: number[] = [];
  for (const provider of providers) {
    const ranking: string[] = [];
    (resultsByProvider[provider] ?? []).forEach((raw, rank) => {
      if (!raw.title && !raw.url) return;
      const key = canonicalUrl(raw.url) || `${provider}:${rank}:${raw.title}`;
      ranking.push(key);
      const existing = byKey.get(key);
      if (!existing) {
        byKey.set(key, {
          ...raw,
          provider,
          providers: [provider],
          foundIn: 1,
          rrfScore: 0,
        });
      } else {
        if (!existing.providers.includes(provider)) {
          existing.providers.push(provider);
          existing.foundIn = existing.providers.length;
        }
        const snippet = raw.snippet ?? raw.description ?? "";
        if (snippet.length > (existing.snippet ?? "").length) {
          existing.snippet = snippet;
        }
        if (!existing.title) existing.title = raw.title;
      }
    });
    rankings.push(ranking.map((key) => key));
    rankingWeights.push((weights[provider] ?? 1) * providers.length);
  }
  // RRF su indici numerici: mappa chiave -> indice stabile.
  const keys = [...byKey.keys()];
  const keyIndex = new Map(keys.map((key, i) => [key, i]));
  const fused = new Map(
    rrfFuse(
      rankings.map((ranking) =>
        ranking
          .map((key) => keyIndex.get(key))
          .filter((i): i is number => i !== undefined),
      ),
      rankingWeights,
    ),
  );
  return keys
    .map((key, i) => {
      const src = byKey.get(key) as MergedSource;
      src.rrfScore = fused.get(i) ?? 0;
      return src;
    })
    .sort(
      (a, b) =>
        b.rrfScore - a.rrfScore ||
        b.foundIn - a.foundIn ||
        a.title.localeCompare(b.title),
    );
}

export interface SearchMlResult {
  query: string;
  expansion: QueryExpansion;
  sources: RankedDocument<MergedSource>[];
  citations: string;
  providerWeights: Record<string, number>;
  mergedCount: number;
  /** "server" se ha risposto l'API, "local" per il fallback offline. */
  origin: "server" | "local";
}

/** Pipeline locale completa su risultati gia raccolti dai provider. */
export function rankLocally(
  query: string,
  resultsByProvider: Record<string, SearchDocument[]>,
  store: SearchMlStore = new SearchMlStore(undefined),
): SearchMlResult {
  const merged = mergeSources(resultsByProvider, store.weighter);
  const ranked = advancedRank(query, merged, {
    weighter: store.weighter,
    diversify: store.settings.diversify,
    dedupe: store.settings.dedupe,
  });
  for (const item of ranked) {
    if (item.doc.foundIn > 1) {
      item.score = Math.min(
        1,
        item.score + store.settings.consensusBonus * (item.doc.foundIn - 1),
      );
    }
  }
  ranked.sort((a, b) => b.score - a.score || a.doc.title.localeCompare(b.doc.title));
  const sources = ranked.slice(0, store.settings.maxSources);
  return {
    query,
    expansion: expandQuery(query),
    sources,
    citations: sources
      .map((s, i) => `[${i + 1}] ${s.doc.title} — ${s.doc.url}`)
      .join("\n"),
    providerWeights: store.providerWeights(),
    mergedCount: merged.length,
    origin: "local",
  };
}

export interface SearchMlClientOptions {
  baseUrl?: string;
  fetchFn?: typeof fetch;
  store?: SearchMlStore;
}

/**
 * Client HTTP con fallback locale: se `/api/search-ai` non risponde
 * (server vecchio, offline), `searchLocal` resta sempre disponibile
 * sui risultati che il chiamante ha gia.
 */
export class SearchMlClient {
  readonly store: SearchMlStore;
  private readonly baseUrl: string;
  private readonly fetchFn: typeof fetch | undefined;

  constructor(options: SearchMlClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? "").replace(/\/+$/, "");
    this.fetchFn = options.fetchFn ?? globalThis.fetch?.bind(globalThis);
    this.store = options.store ?? new SearchMlStore();
  }

  async providerStatus(): Promise<Record<string, unknown> | null> {
    return this.getJson("/api/search-ai/status");
  }

  async plan(query: string): Promise<Record<string, unknown> | null> {
    return this.getJson(
      `/api/search-ai/plan?q=${encodeURIComponent(query)}`,
    );
  }

  /** Ricerca AI sul server; null se endpoint assente/irraggiungibile. */
  async searchServer(
    query: string,
    provider?: AiProvider | "auto",
  ): Promise<Record<string, unknown> | null> {
    const chosen = provider ?? this.store.settings.preferredProvider;
    const params = new URLSearchParams({ q: query });
    if (chosen !== "auto") params.set("provider", chosen);
    return this.getJson(`/api/search-ai?${params.toString()}`);
  }

  searchLocal(
    query: string,
    resultsByProvider: Record<string, SearchDocument[]>,
  ): SearchMlResult {
    return rankLocally(query, resultsByProvider, this.store);
  }

  async sendFeedback(
    provider: string,
    action: "click" | "download" | "dwell" | "impression" | "skip" | "error",
  ): Promise<boolean> {
    this.store.recordFeedback(provider, action);
    if (!this.fetchFn) return false;
    try {
      const response = await this.fetchFn(
        `${this.baseUrl}/api/search-ai/feedback`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ provider, action }),
        },
      );
      return response.ok;
    } catch {
      return false; // feedback locale gia salvato: non e un errore utente
    }
  }

  private async getJson(path: string): Promise<Record<string, unknown> | null> {
    if (!this.fetchFn) return null;
    try {
      const response = await this.fetchFn(`${this.baseUrl}${path}`, {
        headers: { Accept: "application/json" },
      });
      if (!response.ok) return null;
      const data: unknown = await response.json();
      return typeof data === "object" && data !== null
        ? (data as Record<string, unknown>)
        : null;
    } catch {
      return null;
    }
  }
}
