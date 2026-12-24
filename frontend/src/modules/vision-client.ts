/**
 * VTool Vision client — vtool-vision-1
 * Subject/scene-aware reverse search (up to 200 matches).
 * No facial recognition / person identification.
 */

export interface VisionMatch {
  rank: number;
  source_url: string;
  title: string;
  confidence: number;
  cues: Record<string, number>;
  subject_tags: string[];
  scene_tags: string[];
  explanation: string;
}

export interface VisionSearchResult {
  model: string;
  version: string;
  match_count: number;
  max_matches: number;
  matches: VisionMatch[];
  privacy: {
    facial_recognition: boolean;
    person_identification: boolean;
    note: string;
  };
}

export interface VisionClientOptions {
  baseUrl?: string;
  maxMatches?: number;
}

export class VisionClient {
  private baseUrl: string;
  private maxMatches: number;

  constructor(opts: VisionClientOptions = {}) {
    this.baseUrl = (opts.baseUrl ?? "http://127.0.0.1:8765").replace(/\/$/, "");
    this.maxMatches = opts.maxMatches ?? 200;
  }

  async analyze(file: Blob | File): Promise<Record<string, unknown>> {
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch(`${this.baseUrl}/api/v2/vision/analyze`, {
      method: "POST",
      body: fd,
    });
    if (!res.ok) throw new Error(`vision analyze failed: ${res.status}`);
    return res.json();
  }

  async search(file: Blob | File, limit = this.maxMatches): Promise<VisionSearchResult> {
    const fd = new FormData();
    fd.append("file", file);
    fd.append("max_matches", String(Math.min(200, Math.max(1, limit))));
    const res = await fetch(`${this.baseUrl}/api/v2/vision/search`, {
      method: "POST",
      body: fd,
    });
    if (!res.ok) throw new Error(`vision search failed: ${res.status}`);
    return res.json();
  }
}

export default VisionClient;
