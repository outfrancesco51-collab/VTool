/** Multi-page UI (hash router): Home, Search, Anime Party, Music, Library, Settings. */
import { party, PartyPeer } from "../party-client.js";
import { music, fmtDuration, type Track } from "../music-client.js";
import { renderSearchMlDashboard } from "./search-dashboard.js";
import { renderProviders } from "./providers.js";
import { renderRankingExplain } from "./ranking-explain.js";
import { renderSearchSettings } from "./search-settings.js";

export { renderSearchMlDashboard } from "./search-dashboard.js";
export { renderProviders } from "./providers.js";
export { renderRankingExplain } from "./ranking-explain.js";
export { renderSearchSettings } from "./search-settings.js";

export type PageId = "home" | "search" | "search-ml" | "providers" | "ranking-explain" | "search-settings" | "anime-party" | "music" | "library" | "settings";
export const PAGES: { id: PageId; title: string; icon: string }[] = [
  { id: "home", title: "Home", icon: "⌂" },
  { id: "search", title: "Ricerca", icon: "⌕" },
  { id: "search-ml", title: "Search ML", icon: "✦" },
  { id: "providers", title: "Provider", icon: "⇄" },
  { id: "ranking-explain", title: "Explain ranking", icon: "≡" },
  { id: "search-settings", title: "Impostazioni ricerca", icon: "⚖" },
  { id: "anime-party", title: "Anime Party", icon: "▶" },
  { id: "music", title: "Musica offline", icon: "♪" },
  { id: "library", title: "Libreria", icon: "▦" },
  { id: "settings", title: "Impostazioni", icon: "⚙" },
];
const el = (tag: string, text = "", cls = ""): HTMLElement => {
  const n = document.createElement(tag); n.textContent = text; if (cls) n.className = cls; return n;
};
function shell(root: HTMLElement, title: string): HTMLElement {
  root.replaceChildren(el("h1", title));
  const body = el("section", "", "page-body"); root.append(body); return body;
}
export function renderHome(root: HTMLElement): void {
  const b = shell(root, "VTool 6.5.0.58");
  b.append(el("p", "Video finder AI, anime watch-party WebRTC, musica offline e strumenti all-in-one."));
  for (const p of PAGES.slice(1)) {
    const a = el("a", `${p.icon} ${p.title}`, "card") as HTMLAnchorElement;
    a.href = `#/${p.id}`; b.append(a);
  }
}
export function renderSearch(root: HTMLElement): void {
  const b = shell(root, "Ricerca video");
  const input = document.createElement("input"); input.placeholder = "Titolo, autore, frame…";
  const out = el("div"); const btn = el("button", "Cerca");
  btn.onclick = async () => {
    out.textContent = "Ricerca…";
    const r = await fetch(`/api/search?q=${encodeURIComponent(input.value)}&deep=true`);
    const d = (await r.json()) as { results?: { title: string; url: string }[] };
    out.replaceChildren(...(d.results ?? []).map((x) => {
      const a = el("a", x.title) as HTMLAnchorElement; a.href = x.url; a.target = "_blank"; return a;
    }));
  };
  b.append(input, btn, out);
}
export function renderAnimeParty(root: HTMLElement): void {
  const b = shell(root, "Anime Party — WebRTC");
  const name = document.createElement("input"); name.placeholder = "Nome party";
  const user = document.createElement("input"); user.placeholder = "Il tuo nome";
  const log = el("div", "", "party-log"); const peer = new PartyPeer();
  peer.onMessage = (m) => log.append(el("p", `peer: ${m}`));
  const create = el("button", "Crea party");
  create.onclick = async () => {
    const s = await party.create(name.value || "Anime party", user.value || "Francy");
    log.append(el("p", `Party ${s.id} creato — condividi il codice.`));
    log.append(el("p", `Offerta WebRTC: ${(await peer.offer()).slice(0, 80)}…`));
  };
  b.append(name, user, create, log);
}
export function renderMusic(root: HTMLElement): void {
  const b = shell(root, "Musica offline");
  const q = document.createElement("input"); q.placeholder = "Cerca nella libreria locale";
  const list = el("ul", "", "tracks"); const now = el("p", "Nessun brano in riproduzione");
  const draw = (tracks: Track[]): void => list.replaceChildren(...tracks.map((t) => {
    const li = el("li", `${t.artist ? `${t.artist} — ` : ""}${t.title} (${fmtDuration(t.duration_s)})`);
    li.onclick = async () => { await music.play(t.id); now.textContent = `▶ ${t.title}`; };
    return li;
  }));
  q.oninput = async () => draw((await music.search(q.value)).tracks);
  const controls = el("div");
  for (const [label, action] of [["⏮", "prev"], ["⏯", "toggle"], ["⏭", "next"], ["🔀", "shuffle"]] as const) {
    const btn = el("button", label);
    btn.onclick = async () => { const s = await music.control(action); now.textContent = s.playing ? "▶ In riproduzione" : "⏸ Pausa"; };
    controls.append(btn);
  }
  b.append(q, controls, now, list);
  void music.search("").then((d) => draw(d.tracks)).catch(() => undefined);
}
export function renderLibrary(root: HTMLElement): void {
  const b = shell(root, "Libreria");
  b.append(el("p", "Download, playlist e cronologia locali. Solo contenuti con diritti."));
}
export function renderSettings(root: HTMLElement): void {
  const b = shell(root, "Impostazioni");
  b.append(el("p", "Tema, qualità streaming (fino a 8K se la sorgente lo offre), modelli locali e TTS."));
}
const RENDER: Record<PageId, (r: HTMLElement) => void> = {
  home: renderHome, search: renderSearch,
  "search-ml": renderSearchMlDashboard, providers: renderProviders,
  "ranking-explain": renderRankingExplain,
  "search-settings": renderSearchSettings,
  "anime-party": renderAnimeParty,
  music: renderMusic, library: renderLibrary, settings: renderSettings,
};
export function startRouter(root: HTMLElement): void {
  const route = (): void => {
    const id = (location.hash.replace("#/", "") || "home") as PageId;
    (RENDER[id] ?? renderHome)(root);
  };
  addEventListener("hashchange", route); route();
}
