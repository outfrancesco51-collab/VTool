// Typed client for the real local VTool HTTP API (vtool/web.py).
// Every call hits the Python backend; there is no mock data path.
export interface SearchResult {
  id: string; title: string; url: string; channel?: string;
  duration?: number | null; views?: number | null; thumbnail?: string;
  platform?: string; upload_date?: string; description?: string;
  score?: number; text_score?: number; rl_bonus?: number;
  vision_signal?: number; detections?: unknown[];
  score_breakdown?: Record<string, unknown>;
  rerank?: { relevance: number; query_overlap: number; mmr_value: number;
             max_title_similarity: number; provider_rank: number };
  state_key?: string; features?: number[]; embed_url?: string;
  match?: { percent: number; reasons: string[] };
  preview?: { thumbnail: string; preview_url: string; embed_url: string };
}
export interface SearchPlan {
  intent: string; negatives: string[]; fusion: string; rerank: string;
  variants_weighted: { text: string; weight: number; kind: string }[];
  fanout: { name: string; weight: number; limit: number }[];
}
export interface SearchResponse {
  query: string; deep: boolean; results: SearchResult[];
  search_plan?: SearchPlan;
  rerank?: { input: number; kept: number; duplicates_dropped: number;
             providers: Record<string, number>; method: string };
  analysis?: Record<string, unknown>; error?: string;
}
export interface RlAdvanced {
  engine: string; members: string[]; weights: Record<string, number>;
  effective_members: number; feedback_total: number; reward_mean: number;
  events: Record<string, number>; method: string;
  replay: { size: number; capacity: number; mean_priority: number;
            events: Record<string, number> };
  last_prediction?: { bonus?: number; disagreement?: number; ucb?: number;
                      votes?: Record<string, number> };
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json" }, ...init,
  });
  const data = (await res.json().catch(() => ({}))) as T & { error?: string };
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

export const api = {
  health: () => req<{ ok: boolean; version: string }>("/api/health"),
  search: (q: string, deep: boolean) =>
    req<SearchResponse>(`/api/search?q=${encodeURIComponent(q)}&deep=${deep ? 1 : 0}`),
  searchExpanded: (q: string, pages = 3, perPage = 20) =>
    req<SearchResponse & { meta?: Record<string, unknown> }>(
      `/api/search/expanded?q=${encodeURIComponent(q)}&pages=${pages}&per_page=${perPage}`),
  providers: () => req<Record<string, unknown>>("/api/providers/registry"),
  compositeInfo: () => req<Record<string, unknown>>("/api/composite/info"),
  plan: (q: string) =>
    req<SearchPlan>(`/api/search/plan?q=${encodeURIComponent(q)}`),
  images: (q: string) =>
    req<{ results: Record<string, unknown>[]; errors?: unknown }>(
      `/api/images?q=${encodeURIComponent(q)}`),
  rlAdvanced: () => req<RlAdvanced>("/api/rl/advanced"),
  rlFeedback: (features: number[], event: string, state?: string) =>
    req<{ ok: boolean; reward: number; weights: Record<string, number> }>(
      "/api/rl/feedback",
      { method: "POST", body: JSON.stringify({ features, event, state }) }),
  download: (url: string, features?: number[], state?: string) =>
    req<{ ok: boolean; path?: string; error?: string }>("/api/download", {
      method: "POST",
      body: JSON.stringify({ url, quality: "best", features, state }),
    }),
  settings: () => req<Record<string, unknown>>("/api/settings"),
  saveSettings: (patch: Record<string, unknown>) =>
    req<Record<string, unknown>>("/api/settings",
      { method: "POST", body: JSON.stringify(patch) }),
  profiles: () =>
    req<{ active: string; profiles: { name: string }[] }>("/api/profiles"),
};

export interface ExtSetting { key: string; label: string; type: string;
  default: unknown; value: unknown; group: string; description?: string;
  min?: number; max?: number; step?: number; options?: string[]; unit?: string }
export interface MusicTrack { id: string; title: string; artist: string;
  language: string; genre: string; bpm: number; duration_s: number;
  energy: number; valence: number; danceability: number; source: string;
  path?: string; score?: number; why?: string; match_score?: number;
  in_library?: boolean }

export const api2 = {
  chatbot: (body: Record<string, unknown>) =>
    req<{ ok: boolean; answer: string; source: string;
          citations?: unknown[]; identify?: { candidates: MusicTrack[] } }>(
      "/api/chatbot", { method: "POST", body: JSON.stringify(body) }),
  videoPlan: (duration_s: number, profile: string) =>
    req<{ chunks: { index: number; start_s: number; end_s: number;
          frame_timestamps: number[] }[]; total_frames: number }>(
      "/api/chatbot/video-plan",
      { method: "POST", body: JSON.stringify({ duration_s, profile }) }),
  hardware: () => req<Record<string, unknown>>("/api/hardware/profiles"),
  models: (profile: string) =>
    req<{ models: Record<string, unknown>[] }>(
      `/api/models/local?profile=${encodeURIComponent(profile)}`),
  settingsExtended: () =>
    req<{ count: number; values: Record<string, unknown>;
          groups: { name: string; settings: ExtSetting[] }[] }>(
      "/api/settings/extended"),
  saveSettingsExtended: (values: Record<string, unknown>) =>
    req<{ ok: boolean; applied: Record<string, unknown> }>(
      "/api/settings/extended",
      { method: "POST", body: JSON.stringify({ values }) }),
  musicCatalog: (q = "", language = "") =>
    req<{ tracks: MusicTrack[]; total: number; library_count: number;
          languages: string[] }>(
      `/api/music/catalog?q=${encodeURIComponent(q)}&language=${language}`),
  musicRecommend: (liked_ids: string[], language = "") =>
    req<{ recommendations: MusicTrack[]; catalog_size: number;
          cold_start: boolean }>(
      "/api/music/recommend",
      { method: "POST", body: JSON.stringify({ liked_ids, language, limit: 24 }) }),
  musicFeedback: (track_id: string, event: string) =>
    req<{ ok: boolean }>("/api/music/feedback",
      { method: "POST", body: JSON.stringify({ track_id, event }) }),
  musicIdentify: (body: Record<string, unknown>) =>
    req<{ verdict: string; ocr_text: string; lens_note: string;
          candidates: MusicTrack[] }>(
      "/api/music/identify", { method: "POST", body: JSON.stringify(body) }),
  musicCache: (cache_dir: string, create = true) =>
    req<{ ok: boolean; cache_dir: string; exists: boolean;
          imported: number; library: number; note: string }>(
      "/api/music/cache",
      { method: "POST", body: JSON.stringify({ cache_dir, create }) }),
  partyCreate: (host: string, title: string) =>
    req<Record<string, any>>("/api/party/create",
      { method: "POST", body: JSON.stringify({ host, title }) }),
  partyJoin: (code: string, nickname: string) =>
    req<Record<string, any>>("/api/party/join",
      { method: "POST", body: JSON.stringify({ code, nickname }) }),
  partyChat: (code: string, nickname: string, text: string) =>
    req<{ ok: boolean; chat: { nickname: string; text: string }[] }>(
      "/api/party/chat",
      { method: "POST", body: JSON.stringify({ code, nickname, text }) }),
  partyState: (code: string) =>
    req<Record<string, any>>(`/api/party/state?code=${encodeURIComponent(code)}`),
};
