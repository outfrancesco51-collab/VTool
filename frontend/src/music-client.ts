/** Offline music client: local library, playlists, queue (no ads, no DRM bypass). */
export interface Track { id: string; title: string; artist: string; album: string; path: string; duration_s: number; favorite: boolean; plays: number }
export interface MusicState { ok: boolean; queue: Track[]; index: number; playing: boolean; shuffle: boolean; repeat: string; volume: number }
async function post<T>(path: string, body: unknown): Promise<T> {
  const r = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json() as Promise<T>;
}
export const music = {
  importDirs: (dirs: string[]) => post<{ ok: boolean; count: number; tracks: Track[] }>("/api/v2/music/import", { dirs }),
  search: (q: string) => post<{ ok: boolean; tracks: Track[] }>("/api/v2/music/search", { q }),
  play: (id: string) => post<MusicState>("/api/v2/music/play", { id }),
  control: (action: string, value?: number) => post<MusicState>("/api/v2/music/control", { action, value }),
  state: async (): Promise<MusicState> => (await fetch("/api/v2/music/state")).json() as Promise<MusicState>,
};
export function fmtDuration(s: number): string {
  if (!Number.isFinite(s) || s <= 0) return "--:--";
  const m = Math.floor(s / 60); const sec = Math.floor(s % 60);
  return `${m}:${String(sec).padStart(2, "0")}`;
}
