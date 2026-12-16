/**
 * Tipi dell'API HTTP di VTool (`vtool/web.py`).
 *
 * Rispecchiano i payload JSON reali del backend Python: i nomi dei campi
 * restano in snake_case, come li restituisce il server. I campi che il
 * backend può estendere in futuro (vision, scene, breakdown) sono tipizzati
 * in modo aperto con `Record<string, unknown>` dove la forma non è stabile.
 */

/** Provider di ricerca video noti al backend (`settings.KNOWN_PROVIDERS`). */
export type Provider =
  | "youtube"
  | "dailymotion"
  | "archive"
  | "commons"
  | "soundcloud"
  | "vimeo"
  | "twitch"
  | "tiktok"
  | "peertube"
  | "loc"
  | "nasa";

export type ScoringEngine = "stable" | "beta";
export type RlEngine = "rl" | "drl" | "ppo" | "ensemble";
export type Quality =
  | "best"
  | "4320"
  | "2160"
  | "1440"
  | "1080"
  | "720"
  | "480"
  | "360"
  | "audio";
export type Quantization = "4bit" | "8bit" | "none";

/** Impostazioni persistite (`vtool/settings.py`, `~/.vtool/settings.json`). */
export interface Settings {
  inline_preview: boolean;
  scoring_engine: ScoringEngine;
  /** Funzioni 8K sperimentali (download/verifica). */
  beta_8k: boolean;
  rl_engine: RlEngine;
  providers: Provider[];
  /** Intensità di training RL, clampata dal server in [0.1, 5]. */
  training_intensity: number;
  blur_faces: boolean;
  quality: Quality;
  profile: string;
  /** Analisi OpenCV/YOLOv5 opzionale sulle thumbnail. */
  vision: boolean;
  /** Ricerca approfondita multi-pass. */
  deep_search: boolean;
  /** Varianti query massime, clampate dal server in [1, 32]. */
  max_variants: number;
  llm_model: string;
  llm_enabled: boolean;
  /** Budget GPU in GB, clampato dal server in [2, 80]. */
  vram_gb: number;
  quantization: Quantization;
  /** Cache SSD; stringa vuota = default `~/.vtool/cache`. */
  cache_dir: string;
  /** Dimensione cache max in MB, clampata dal server in [64, 65536]. */
  cache_max_mb: number;
}

/**
 * Patch parziale per `POST /api/settings`: il server valida e clampa,
 * ignorando chiavi/valori non validi, e restituisce le impostazioni finali.
 */
export type SettingsPatch = Partial<Settings>;

/** Bounding box normalizzata [0, 1]. */
export interface BoundingBox {
  x: number;
  y: number;
  w: number;
  h: number;
}

/**
 * Detection generica (oggetto COCO o volto). Solo classi generiche e
 * presenza: mai identità o riconoscimento facciale.
 */
export interface Detection {
  label: string;
  confidence: number | null;
  box: BoundingBox | null;
  /** Presente (`true`) solo per le detection di volti. */
  presence_only?: boolean;
}

/** Entità riconosciuta nella query (gioco, città, canale, persona…). */
export interface QueryEntity {
  kind: string;
  value: string;
  alias: string;
}

/** Variante di query generata per la ricerca multi-pass. */
export interface QueryVariant {
  text: string;
  weight: number;
  /** originale | normalizzata | tradotta | sinonimi | entita | … */
  kind: string;
  pass_no: number;
}

/** Analisi della query (`vtool/query.py: QueryAnalysis.to_dict`). */
export interface QueryAnalysis {
  original: string;
  normalized: string;
  tokens: string[];
  keywords: string[];
  stems: string[];
  entities: QueryEntity[];
  intents: Record<string, unknown>;
  episode: number | null;
  part: number | null;
  season: number | null;
  year: number | null;
  quality: string;
  language: string;
  content_types: string[];
  /** Correzioni typo: forma errata → forma corretta. */
  corrections: Record<string, string>;
  synonyms: Record<string, string[]>;
  expanded_terms: string[];
  variants: QueryVariant[];
}

/** Passata del piano di ricerca multi-pass (`GET /api/keywords`). */
export interface SearchPass {
  number: number;
  name: string;
  weight: number;
  /** Passata 4: query derivate dai migliori risultati. */
  dynamic: boolean;
  queries: QueryVariant[];
}

export interface KeywordsResponse {
  analysis: QueryAnalysis;
  plan: SearchPass[];
}

/** Risultato video (`vtool/core.py: VideoResult` + campi aggiunti dalla web API). */
export interface VideoResult {
  id: string;
  title: string;
  url: string;
  channel: string;
  channel_url: string;
  /** Durata in secondi, se nota. */
  duration: number | null;
  views: number | null;
  thumbnail: string;
  platform: string;
  upload_date: string;
  description: string;
  /** Punteggio finale di ranking in [0, 1]. */
  score: number;
  text_score: number;
  vision_signal: number;
  detections: Detection[];
  vision: Record<string, unknown>;
  channel_score: number;
  rl_bonus: number;
  score_breakdown: Record<string, unknown>;
  scene: Record<string, unknown>;
  /** Stream diretto mp4/webm per l'anteprima, se noto. */
  preview_url: string;
  /** Embed youtube-nocookie, se YouTube. */
  embed_url: string;
  matched_keywords: string[];
  matched_entities: string[];
  intent_match: number;
  keyword_bonus: number;
  rrf_score: number;
  found_in_passes: number[];
  /** Chiave di contesto RL, da rimandare con feedback/download. */
  state_key: string;
  /** Vettore di feature RL, da rimandare con feedback/download. */
  features: number[];
}

export interface SearchResponse {
  query: string;
  deep: boolean;
  analysis: QueryAnalysis;
  results: VideoResult[];
}

/** Analisi pixel di un'immagine (`vtool/images.py: analyze_pixels`). */
export interface PixelAnalysis {
  format: string;
  width: number | null;
  height: number | null;
  bytes: number;
  /** `false` se OpenCV/numpy assenti: solo dimensioni da header. */
  available: boolean;
  histogram: number[];
  sharpness: number | null;
  edge_density: number | null;
  brightness: number | null;
  saturation: number | null;
  dominant_colors: Array<{ hex: string; fraction: number }>;
  saliency: Record<string, unknown>;
  /** Volti presenti (solo presenza, nessuna identificazione). */
  faces: Detection[];
  face_count: number;
  megapixels?: number;
  aspect?: number | null;
  note?: string;
  [key: string]: unknown;
}

/** Risultato immagine (`vtool/images.py: ImageResult`). */
export interface ImageResult {
  id: string;
  title: string;
  /** URL diretto del file immagine. */
  url: string;
  thumbnail: string;
  /** openverse | commons */
  source: string;
  author: string;
  license: string;
  width: number | null;
  height: number | null;
  score: number;
  pixel: Partial<PixelAnalysis>;
  detections: Detection[];
  matched_keywords: string[];
  matched_entities: string[];
}

export interface ImagesResponse {
  query: string;
  /** Errori per provider: un provider in errore non blocca gli altri. */
  errors: Record<string, string>;
  results: ImageResult[];
}

export interface ImageDownloadResponse {
  ok: true;
  /** Percorso locale del file salvato sul server. */
  path: string;
}

/** Colore dominante Lens con nome IT/EN. */
export interface LensColor {
  hex: string;
  rgb: [number, number, number];
  name_it: string;
  name_en: string;
  fraction: number;
}

export interface LensSceneTag {
  tag: string;
  confidence: number;
  reason: string;
  heuristic: boolean;
}

export interface LensSearchQuery {
  query: string;
  kind: string;
  reason: string;
}

/**
 * Analisi Lens di un'immagine caricata (`vtool/lens.py: analyze_image`,
 * più `search_query` aggiunto dalla web API). Volti solo come presenza,
 * EXIF senza GPS. La forma è aperta: statistiche pixel aggiuntive possono
 * comparire a seconda delle dipendenze disponibili sul server.
 */
export interface LensAnalysis {
  format: string;
  width: number;
  height: number;
  bytes: number;
  megapixels: number;
  aspect: number | null;
  orientation: string;
  sha256: string;
  /** `false` nel fallback header-only senza Pillow. */
  available: boolean;
  colors: LensColor[];
  objects: Detection[];
  objects_source: string;
  faces: Detection[];
  face_count: number;
  faces_checked?: boolean;
  faces_note?: string;
  phash: { dhash: string; ahash: string; bits: number } | null;
  exif: Record<string, unknown>;
  ocr: {
    requested: boolean;
    available: boolean;
    text: string;
    engine?: string;
    lang?: string;
    note?: string;
  };
  scene: { label: string; tags: LensSceneTag[]; note: string };
  summary: string;
  search_queries: LensSearchQuery[];
  /** Prima query suggerita, pronta per `search()`. */
  search_query?: string;
  brightness?: number;
  contrast?: number;
  saturation?: number;
  sharpness?: number;
  edge_density?: number;
  histogram?: number[];
  entropy_bits?: number;
  is_grayscale?: boolean;
  privacy: string;
  note?: string;
  [key: string]: unknown;
}

/** Input accettati da `lens()`: file/blob, byte grezzi o base64 (anche data URL). */
export type LensInput = Blob | ArrayBuffer | Uint8Array | string;

/** Risposta chat sull'immagine analizzata (`chat_about_image`). */
export interface ChatResponse {
  answer: string;
  intent: string;
  evidence: Record<string, unknown>;
  suggestions: string[];
}

/** Corpo d'errore restituito dal backend (`{"error": "..."}`). */
export interface ApiErrorBody {
  error?: string;
  code?: string;
  ok?: boolean;
  [key: string]: unknown;
}
