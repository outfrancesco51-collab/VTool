/**
 * Motore di ricerca ML lato client (offline, deterministico, zero
 * dipendenze): query expansion, BM25F, TF-IDF, embedding hashing,
 * fusione RRF, dedup/clustering, MMR, provider weighting con bandit
 * UCB/Beta, explainability e metriche IR.
 *
 * Rispecchia `vtool/scoring.py` e `native/include/vtool_search.hpp`
 * (stesse formule e tie-break). L'hashing qui e FNV-1a come nel C++:
 * i vettori non sono intercambiabili con quelli Python (blake2b), ma
 * il ranking interno e coerente. Utile per riordinare/ spiegare i
 * risultati gia scaricati senza un giro extra sul server.
 */

export interface SearchDocument {
  id?: string;
  title: string;
  url: string;
  channel?: string;
  description?: string;
  snippet?: string;
  platform?: string;
  provider?: string;
  views?: number | null;
  duration?: number | null;
  thumbnail?: string;
  score?: number;
  upload_date?: string;
}

export interface WeightedTerm {
  term: string;
  weight: number;
  source: string;
}

export interface QueryIntent {
  short: boolean;
  long: boolean;
  live: boolean;
  hd: boolean;
  recent: boolean;
  tutorial: boolean;
  music: boolean;
  news: boolean;
  episode: boolean;
  question: boolean;
}

export interface QueryExpansion {
  query: string;
  tokens: string[];
  intent: QueryIntent;
  corrections: Record<string, string>;
  terms: WeightedTerm[];
  variants: { text: string; weight: number; kind: string }[];
}

export interface RankedDocument<T extends SearchDocument = SearchDocument> {
  doc: T;
  index: number;
  score: number;
  rrfNorm: number;
  features: Record<string, number>;
  contributions: Record<string, number>;
  explain: string;
  reasons: { feature: string; label: string; contribution: number }[];
  duplicateCount: number;
}

const STOPWORDS = new Set(
  (
    "il lo la i gli le un uno una di a da in con su per tra fra e o ma " +
    "che del della dei delle nel nella al alla the of and or to for " +
    "with on at by an is are be this that it as"
  ).split(" "),
);

export const SYNONYMS: Record<string, string[]> = {
  video: ["clip", "filmato"], clip: ["video"],
  film: ["movie", "pellicola"], movie: ["film"],
  canzone: ["song", "brano", "musica"], song: ["canzone", "brano"],
  musica: ["music", "canzone"], music: ["musica"],
  live: ["diretta", "streaming"], diretta: ["live", "streaming"],
  tutorial: ["guida", "howto", "lezione"], guida: ["tutorial"],
  recensione: ["review", "prova"], review: ["recensione"],
  gratis: ["free", "gratuito"], free: ["gratis"],
  nuovo: ["new", "ultimo"], new: ["nuovo"],
  migliore: ["best", "top"], best: ["migliore", "top"],
  completo: ["full", "integrale"], full: ["completo"],
  episodio: ["episode", "ep"], episode: ["episodio", "ep"],
  stagione: ["season"], season: ["stagione"],
  trailer: ["anteprima", "teaser"], documentario: ["documentary"],
  gioco: ["game", "gameplay"], game: ["gioco"],
  auto: ["car", "macchina"], car: ["auto"],
  notizie: ["news", "novita"], news: ["notizie"],
  scaricare: ["download"], download: ["scaricare"],
  breve: ["short"], short: ["breve", "shorts"],
  ricetta: ["recipe", "cucina"], recipe: ["ricetta"],
  viaggio: ["travel", "tour"], travel: ["viaggio"],
  calcio: ["football", "soccer"], football: ["calcio"],
  codice: ["code"], code: ["codice"],
};

/** Token minuscoli senza accenti: "Città, ep.3!" -> ["citta","ep","3"]. */
export function tokenize(text: string): string[] {
  const norm = (text ?? "")
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "");
  return norm.match(/[a-z0-9]+/g) ?? [];
}

export function contentTokens(text: string): string[] {
  const toks = tokenize(text);
  const kept = toks.filter((t) => !STOPWORDS.has(t));
  return kept.length ? kept : toks;
}

const STEM_SUFFIXES = [
  "amente", "azioni", "azione", "ando", "endo", "are", "ere", "ire",
  "ato", "uto", "ita", "ito", "ing", "edly", "ed", "es", "s", "a",
  "e", "i", "o",
];

export function stemLite(token: string): string {
  const t = token.toLowerCase();
  if (t.length <= 4 || /^\d+$/.test(t)) return t;
  for (const suf of STEM_SUFFIXES) {
    if (t.endsWith(suf) && t.length - suf.length >= 3) {
      return t.slice(0, -suf.length);
    }
  }
  return t;
}

export function charNgrams(text: string, n = 3): string[] {
  const joined = ` ${tokenize(text).join(" ")} `;
  if (n <= 0 || joined.length < n) return [];
  const out: string[] = [];
  for (let i = 0; i + n <= joined.length; i++) out.push(joined.slice(i, i + n));
  return out;
}

export function editDistance(a: string, b: string): number {
  let prev = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const cur = [i];
    for (let j = 1; j <= b.length; j++) {
      cur.push(
        Math.min(
          (prev[j] ?? 0) + 1,
          (cur[j - 1] ?? 0) + 1,
          (prev[j - 1] ?? 0) + (a[i - 1] === b[j - 1] ? 0 : 1),
        ),
      );
    }
    prev = cur;
  }
  return prev[b.length] ?? 0;
}

export function jaccard<T>(a: Iterable<T>, b: Iterable<T>): number {
  const sa = new Set(a);
  const sb = new Set(b);
  if (!sa.size && !sb.size) return 1;
  let inter = 0;
  for (const x of sa) if (sb.has(x)) inter++;
  return inter / (sa.size + sb.size - inter);
}

export function correctTypos(
  query: string,
  vocabulary: Iterable<string>,
  maxDist = 2,
): Record<string, string> {
  const vocab = [...new Set([...vocabulary].map((v) => v.toLowerCase()))].sort();
  const vocabSet = new Set(vocab);
  const out: Record<string, string> = {};
  for (const tok of tokenize(query)) {
    if (vocabSet.has(tok) || tok.length <= 3 || /^\d+$/.test(tok)) continue;
    let best: string | undefined;
    let bestDist = maxDist + 1;
    for (const cand of vocab) {
      if (Math.abs(cand.length - tok.length) > maxDist) continue;
      const d = editDistance(tok, cand);
      if (d < bestDist) {
        best = cand;
        bestDist = d;
      }
    }
    if (best !== undefined) out[tok] = best;
  }
  return out;
}

export function detectIntent(query: string): QueryIntent {
  const q = new Set(tokenize(query));
  const has = (...words: string[]): boolean => words.some((w) => q.has(w));
  return {
    short: has("short", "shorts", "breve", "clip"),
    long: has("lungo", "lunga", "completo", "full", "documentario"),
    live: has("live", "diretta", "streaming"),
    hd: has("hd", "4k", "8k", "1080p", "2160p", "uhd"),
    recent: has("nuovo", "new", "ultimo", "2024", "2025", "2026", "oggi"),
    tutorial: has("tutorial", "guida", "come", "howto"),
    music: has("canzone", "song", "musica", "music", "album"),
    news: has("notizie", "news", "oggi", "today"),
    episode: has("episodio", "episode", "ep", "stagione", "season"),
    question:
      query.includes("?") ||
      has("come", "cosa", "perche", "quando", "dove", "chi", "how", "what"),
  };
}

/** Expansion pesata: originali 1, correzioni 0.8, sinonimi 0.45, stem 0.3. */
export function expandQuery(
  query: string,
  vocabulary?: Iterable<string>,
  maxTerms = 24,
): QueryExpansion {
  const toks = contentTokens(query);
  const best = new Map<string, WeightedTerm>();
  const add = (term: string, weight: number, source: string): void => {
    const existing = best.get(term);
    if (!existing || existing.weight < weight) {
      best.set(term, { term, weight, source });
    }
  };
  for (const t of toks) add(t, 1, "originale");
  const corrections = vocabulary ? correctTypos(query, vocabulary) : {};
  for (const [wrong, right] of Object.entries(corrections)) {
    add(right, 0.8, `correzione di '${wrong}'`);
  }
  for (const t of toks) {
    for (const syn of SYNONYMS[t] ?? []) add(syn, 0.45, `sinonimo di '${t}'`);
    const stem = stemLite(t);
    if (stem !== t) add(stem, 0.3, `stem di '${t}'`);
  }
  const intent = detectIntent(query);
  const intentTerms: [keyof QueryIntent, string][] = [
    ["short", "shorts"], ["live", "live"], ["hd", "hd"],
    ["recent", "2026"], ["tutorial", "tutorial"],
  ];
  for (const [key, term] of intentTerms) {
    if (intent[key]) add(term, 0.35, `intento ${key}`);
  }
  const terms = [...best.values()]
    .sort((a, b) => b.weight - a.weight || a.term.localeCompare(b.term))
    .slice(0, Math.max(1, maxTerms));
  const synTerms = terms
    .filter((t) => t.source.startsWith("sinonimo"))
    .map((t) => t.term);
  const variants = [{ text: query.trim(), weight: 1, kind: "originale" }];
  if (synTerms.length) {
    variants.push({
      text: [...toks, ...synTerms.slice(0, 4)].join(" "),
      weight: 0.7,
      kind: "sinonimi",
    });
  }
  if (toks.length > 1) {
    variants.push({ text: `"${toks.join(" ")}"`, weight: 0.85, kind: "frase" });
  }
  if (Object.keys(corrections).length) {
    variants.push({
      text: tokenize(query).map((t) => corrections[t] ?? t).join(" "),
      weight: 0.9,
      kind: "corretta",
    });
  }
  return { query, tokens: toks, intent, corrections, terms, variants };
}

// ---------------------------------------------------------------------
// BM25F / TF-IDF / embedding
// ---------------------------------------------------------------------
export const FIELD_WEIGHTS: Record<string, number> = {
  title: 3.0, channel: 1.6, description: 1.0, platform: 0.5,
};

function fieldTexts(doc: SearchDocument): Record<string, string> {
  return {
    title: doc.title ?? "",
    channel: doc.channel ?? "",
    description: doc.description ?? doc.snippet ?? "",
    platform: doc.platform ?? doc.provider ?? "",
  };
}

function idfMap(docTokens: string[][]): Map<string, number> {
  const n = docTokens.length;
  const df = new Map<string, number>();
  for (const toks of docTokens) {
    for (const t of new Set(toks)) df.set(t, (df.get(t) ?? 0) + 1);
  }
  const idf = new Map<string, number>();
  for (const [term, count] of df) {
    idf.set(term, Math.log(1 + (n - count + 0.5) / (count + 0.5)));
  }
  return idf;
}

export function bm25fScores(
  query: string,
  docs: SearchDocument[],
  termWeights?: Map<string, number>,
): number[] {
  if (!docs.length) return [];
  const weights =
    termWeights ??
    new Map(contentTokens(query).map((t) => [t, 1] as [string, number]));
  if (!weights.size) return docs.map(() => 0);
  const perDoc = docs.map((doc) => {
    const fields: Record<string, string[]> = {};
    for (const [name, text] of Object.entries(fieldTexts(doc))) {
      fields[name] = contentTokens(text);
    }
    return fields;
  });
  const allTokens = perDoc.map((f) => Object.values(f).flat());
  const idf = idfMap(allTokens);
  const defaultIdf = Math.log(1 + docs.length);
  const avgLen: Record<string, number> = {};
  for (const name of Object.keys(FIELD_WEIGHTS)) {
    avgLen[name] =
      perDoc.reduce((sum, f) => sum + (f[name]?.length ?? 0), 0) / docs.length;
  }
  const k1 = 1.5;
  const b = 0.75;
  const delta = 0.5;
  return perDoc.map((fields) => {
    let total = 0;
    for (const [term, qw] of weights) {
      let combinedTf = 0;
      for (const [name, weight] of Object.entries(FIELD_WEIGHTS)) {
        const toks = fields[name] ?? [];
        const tf = toks.filter((t) => t === term).length;
        if (!tf) continue;
        const norm = 1 - b + (b * Math.max(1, toks.length)) / (avgLen[name] || 1);
        combinedTf += (weight * tf) / Math.max(norm, 0.05);
      }
      if (combinedTf) {
        const sat = (combinedTf * (k1 + 1)) / (combinedTf + k1);
        total += qw * (idf.get(term) ?? defaultIdf) * (sat + delta);
      }
    }
    return total;
  });
}

export function tfidfScores(
  query: string,
  docs: SearchDocument[],
  termWeights?: Map<string, number>,
): number[] {
  if (!docs.length) return [];
  const docTokens = docs.map((d) =>
    contentTokens(Object.values(fieldTexts(d)).join(" ")),
  );
  const idf = idfMap(docTokens);
  const weights =
    termWeights ??
    new Map(contentTokens(query).map((t) => [t, 1] as [string, number]));
  const qvec = new Map<string, number>();
  for (const [term, w] of weights) {
    qvec.set(term, w * (idf.get(term) ?? Math.log(1 + docs.length)));
  }
  return docTokens.map((toks) => {
    const counts = new Map<string, number>();
    for (const t of toks) counts.set(t, (counts.get(t) ?? 0) + 1);
    const vec = new Map<string, number>();
    for (const [term, count] of counts) {
      vec.set(term, (1 + Math.log(count)) * (idf.get(term) ?? 0));
    }
    return Math.max(0, sparseCosine(qvec, vec));
  });
}

export function sparseCosine(
  a: Map<string, number>,
  b: Map<string, number>,
): number {
  if (!a.size || !b.size) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (const [term, v] of a) {
    na += v * v;
    dot += v * (b.get(term) ?? 0);
  }
  for (const v of b.values()) nb += v * v;
  return na && nb ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 0;
}

function fnv1a(text: string): number {
  // FNV-1a 32-bit (JS numbers): indice+segno deterministici.
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 0x01000193);
  }
  return h >>> 0;
}

/** Embedding hashing: unigrammi+bigrammi+stem+char-trigrammi, L2-norm. */
export function hashingEmbedding(text: string, dim = 512): number[] {
  const vec = new Array<number>(dim).fill(0);
  const toks = contentTokens(text);
  if (!toks.length || dim <= 0) return vec;
  const feats = new Map<string, number>();
  const add = (feat: string, w: number): void => {
    feats.set(feat, (feats.get(feat) ?? 0) + w);
  };
  const counts = new Map<string, number>();
  for (const t of toks) counts.set(t, (counts.get(t) ?? 0) + 1);
  for (const [t, c] of counts) {
    add(`w:${t}`, c);
    add(`s:${stemLite(t)}`, 0.5 * c);
  }
  for (let i = 0; i + 1 < toks.length; i++) add(`b:${toks[i]} ${toks[i + 1]}`, 0.6);
  const grams = new Map<string, number>();
  for (const g of charNgrams(text, 3)) grams.set(g, (grams.get(g) ?? 0) + 1);
  for (const [g, c] of grams) add(`c:${g}`, 0.25 * c);
  for (const [feat, count] of feats) {
    const h = fnv1a(feat);
    const idx = h % dim;
    vec[idx] = (vec[idx] ?? 0) + ((h >>> 31) ? 1 : -1) * (1 + Math.log1p(count));
  }
  const norm = Math.sqrt(vec.reduce((s, v) => s + v * v, 0));
  return norm ? vec.map((v) => v / norm) : vec;
}

export function cosine(a: number[], b: number[]): number {
  if (a.length !== b.length) throw new Error("cosine: dimension mismatch");
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    dot += (a[i] ?? 0) * (b[i] ?? 0);
    na += (a[i] ?? 0) ** 2;
    nb += (b[i] ?? 0) ** 2;
  }
  return na && nb ? dot / (Math.sqrt(na) * Math.sqrt(nb)) : 0;
}

export function phraseScore(query: string, doc: SearchDocument): number {
  const q = contentTokens(query);
  const fields = fieldTexts(doc);
  if (q.length < 2) {
    const toks = contentTokens(`${fields["title"]} ${fields["channel"]}`);
    return q.length && toks.includes(q[0] ?? "") ? 1 : 0;
  }
  const phrase = q.join(" ");
  if (tokenize(fields["title"] ?? "").join(" ").includes(phrase)) return 1;
  if (tokenize(fields["description"] ?? "").join(" ").includes(phrase)) {
    return 0.6;
  }
  const all = tokenize(Object.values(fields).join(" "));
  const bigrams = new Set<string>();
  for (let i = 0; i + 1 < all.length; i++) bigrams.add(`${all[i]} ${all[i + 1]}`);
  let hits = 0;
  for (let i = 0; i + 1 < q.length; i++) {
    if (bigrams.has(`${q[i]} ${q[i + 1]}`)) hits++;
  }
  return (0.5 * hits) / (q.length - 1);
}

// ---------------------------------------------------------------------
// Fusione ranking + MMR
// ---------------------------------------------------------------------
export function rrfFuse(
  rankings: number[][],
  weights?: number[],
  k = 60,
): [number, number][] {
  const scores = new Map<number, number>();
  rankings.forEach((ranking, r) => {
    const w = weights?.[r] ?? 1;
    ranking.forEach((id, rank) => {
      scores.set(id, (scores.get(id) ?? 0) + w / (k + rank + 1));
    });
  });
  return [...scores.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
}

export function combFuse(
  lists: [number, number][][],
  method: "sum" | "mnz" = "mnz",
): [number, number][] {
  const total = new Map<number, number>();
  const hits = new Map<number, number>();
  for (const list of lists) {
    if (!list.length) continue;
    const mx = Math.max(...list.map(([, s]) => s)) || 1;
    for (const [id, s] of list) {
      total.set(id, (total.get(id) ?? 0) + Math.max(0, s) / mx);
      hits.set(id, (hits.get(id) ?? 0) + 1);
    }
  }
  if (method === "mnz") {
    for (const [id, s] of total) total.set(id, s * (hits.get(id) ?? 1));
  }
  return [...total.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
}

export function bordaFuse(rankings: number[][]): [number, number][] {
  const scores = new Map<number, number>();
  for (const ranking of rankings) {
    ranking.forEach((id, rank) => {
      scores.set(id, (scores.get(id) ?? 0) + (ranking.length - rank));
    });
  }
  return [...scores.entries()].sort((a, b) => b[1] - a[1] || a[0] - b[0]);
}

export function mmrRerank(
  docs: SearchDocument[],
  relevance: number[],
  lambda = 0.7,
  top?: number,
): number[] {
  const embs = docs.map((d) =>
    hashingEmbedding(`${d.title} ${d.description ?? d.snippet ?? ""}`),
  );
  const remaining = new Set(docs.map((_, i) => i));
  const chosen: number[] = [];
  const limit = Math.min(top ?? docs.length, docs.length);
  while (remaining.size && chosen.length < limit) {
    let best = -1;
    let bestScore = -Infinity;
    for (const i of remaining) {
      const redundancy = chosen.length
        ? Math.max(...chosen.map((j) => cosine(embs[i] ?? [], embs[j] ?? [])))
        : 0;
      const score =
        lambda * (relevance[i] ?? 0) - (1 - lambda) * Math.max(0, redundancy);
      if (
        score > bestScore ||
        (score === bestScore && (relevance[i] ?? 0) > (relevance[best] ?? 0))
      ) {
        best = i;
        bestScore = score;
      }
    }
    chosen.push(best);
    remaining.delete(best);
  }
  return chosen;
}

// ---------------------------------------------------------------------
// Dedup / clustering
// ---------------------------------------------------------------------
const TRACKING_PARAMS = new Set(
  "utm_source utm_medium utm_campaign utm_term utm_content fbclid gclid ref si feature".split(
    " ",
  ),
);

export function canonicalUrl(url: string): string {
  const raw = (url ?? "").trim();
  if (!raw) return "";
  let parsed: URL;
  try {
    parsed = new URL(raw.includes("://") ? raw : `https://${raw}`);
  } catch {
    return raw.toLowerCase();
  }
  let host = parsed.hostname.toLowerCase();
  if (host.startsWith("www.")) host = host.slice(4);
  if (host === "youtu.be" && parsed.pathname.length > 1) {
    return `youtube.com/watch?v=${parsed.pathname.slice(1).split("/")[0]}`;
  }
  const params: [string, string][] = [];
  parsed.searchParams.forEach((value, key) => {
    if (!TRACKING_PARAMS.has(key.toLowerCase())) params.push([key, value]);
  });
  params.sort(([a], [b]) => a.localeCompare(b));
  const path = parsed.pathname.replace(/\/+$/, "") || "/";
  const qs = new URLSearchParams(params).toString();
  return host + path + (qs ? `?${qs}` : "");
}

/** SimHash a 32 bit (limite interi JS): testi simili -> Hamming piccolo. */
export function simhash32(text: string): number {
  const weights = new Array<number>(32).fill(0);
  const counts = new Map<string, number>();
  for (const t of contentTokens(text)) counts.set(t, (counts.get(t) ?? 0) + 1);
  for (const [tok, count] of counts) {
    const h = fnv1a(tok);
    const w = 1 + Math.log(count);
    for (let bit = 0; bit < 32; bit++) {
      weights[bit] = (weights[bit] ?? 0) + (((h >>> bit) & 1) ? w : -w);
    }
  }
  let out = 0;
  for (let bit = 0; bit < 32; bit++) {
    if ((weights[bit] ?? 0) > 0) out |= 1 << bit;
  }
  return out >>> 0;
}

export function hamming32(a: number, b: number): number {
  let x = (a ^ b) >>> 0;
  let count = 0;
  while (x) {
    count += x & 1;
    x >>>= 1;
  }
  return count;
}

export interface DocCluster {
  representative: number;
  members: number[];
}

export function clusterDocuments(
  docs: SearchDocument[],
  threshold = 0.72,
): DocCluster[] {
  const parent = docs.map((_, i) => i);
  const find = (x: number): number => {
    let root = x;
    while (parent[root] !== root) root = parent[root] ?? root;
    parent[x] = root;
    return root;
  };
  const unite = (a: number, b: number): void => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[Math.max(ra, rb)] = Math.min(ra, rb);
  };
  const urls = docs.map((d) => canonicalUrl(d.url));
  const hashes = docs.map((d) => simhash32(d.title));
  const titleSets = docs.map((d) => new Set(contentTokens(d.title)));
  for (let i = 0; i < docs.length; i++) {
    for (let j = i + 1; j < docs.length; j++) {
      if (urls[i] && urls[i] === urls[j]) unite(i, j);
      else if (
        docs[i]?.title &&
        docs[j]?.title &&
        (hamming32(hashes[i] ?? 0, hashes[j] ?? 0) <= 3 ||
          jaccard(titleSets[i] ?? [], titleSets[j] ?? []) >= threshold)
      ) {
        unite(i, j);
      }
    }
  }
  const groups = new Map<number, number[]>();
  docs.forEach((_, i) => {
    const root = find(i);
    groups.set(root, [...(groups.get(root) ?? []), i]);
  });
  return [...groups.values()]
    .map((members) => ({ representative: members[0] ?? 0, members }))
    .sort((a, b) => a.representative - b.representative);
}

// ---------------------------------------------------------------------
// Provider weighting (bandit UCB/Beta, deterministico)
// ---------------------------------------------------------------------
export interface ProviderStats {
  pulls: number;
  rewardSum: number;
  successes: number;
  failures: number;
  latencyMsSum: number;
  errors: number;
}

const freshStats = (): ProviderStats => ({
  pulls: 0, rewardSum: 0, successes: 1, failures: 1,
  latencyMsSum: 0, errors: 0,
});

export class ProviderWeighter {
  readonly stats = new Map<string, ProviderStats>();
  totalPulls = 0;

  constructor(
    providers: string[] = [],
    readonly exploration = 0.35,
  ) {
    for (const p of providers) this.stats.set(p, freshStats());
  }

  update(
    provider: string,
    reward: number,
    options: { latencyMs?: number; error?: boolean; decay?: number } = {},
  ): void {
    const st = this.stats.get(provider) ?? freshStats();
    const decay = options.decay ?? 1;
    if (decay < 1) {
      st.successes = 1 + (st.successes - 1) * decay;
      st.failures = 1 + (st.failures - 1) * decay;
      st.rewardSum *= decay;
      st.pulls = Math.floor(st.pulls * decay);
    }
    const r = Math.min(1, Math.max(0, reward));
    st.pulls++;
    this.totalPulls++;
    st.rewardSum += r;
    st.successes += r;
    st.failures += 1 - r;
    if (options.latencyMs !== undefined) {
      st.latencyMsSum += Math.max(0, options.latencyMs);
    }
    if (options.error) st.errors++;
    this.stats.set(provider, st);
  }

  ucb(provider: string): number {
    const st = this.stats.get(provider);
    if (!st || st.pulls === 0) return 1; // esplora i mai provati
    const betaMean = st.successes / (st.successes + st.failures);
    const bonus =
      this.exploration * Math.sqrt(Math.log(this.totalPulls + 1) / st.pulls);
    const latencyPen = 0.05 * Math.min(1, st.latencyMsSum / st.pulls / 5000);
    const errorPen = (0.1 * st.errors) / st.pulls;
    return Math.min(1.5, Math.max(0, betaMean + bonus - latencyPen - errorPen));
  }

  weights(providers?: string[]): Record<string, number> {
    const names = providers ?? [...this.stats.keys()].sort();
    const raw: Record<string, number> = {};
    let total = 0;
    for (const name of names) {
      raw[name] = this.ucb(name);
      total += raw[name] ?? 0;
    }
    if (!total) {
      for (const name of names) raw[name] = names.length ? 1 / names.length : 0;
      return raw;
    }
    for (const name of names) raw[name] = (raw[name] ?? 0) / total;
    return raw;
  }

  ranking(providers?: string[]): string[] {
    const w = this.weights(providers);
    return Object.keys(w).sort(
      (a, b) => (w[b] ?? 0) - (w[a] ?? 0) || a.localeCompare(b),
    );
  }

  toJSON(): { totalPulls: number; exploration: number; providers: Record<string, ProviderStats> } {
    return {
      totalPulls: this.totalPulls,
      exploration: this.exploration,
      providers: Object.fromEntries(this.stats),
    };
  }

  static fromJSON(data: {
    totalPulls?: number;
    exploration?: number;
    providers?: Record<string, ProviderStats>;
  }): ProviderWeighter {
    const obj = new ProviderWeighter([], data.exploration ?? 0.35);
    obj.totalPulls = data.totalPulls ?? 0;
    for (const [name, st] of Object.entries(data.providers ?? {})) {
      obj.stats.set(name, { ...freshStats(), ...st });
    }
    return obj;
  }
}

// ---------------------------------------------------------------------
// Metriche IR + explain + pipeline
// ---------------------------------------------------------------------
export function precisionAtK(rel: number[], k: number): number {
  if (k <= 0) return 0;
  return rel.slice(0, k).filter((r) => r > 0).length / k;
}

export function recallAtK(rel: number[], k: number, totalRelevant?: number): number {
  const total = totalRelevant ?? rel.filter((r) => r > 0).length;
  return total ? rel.slice(0, k).filter((r) => r > 0).length / total : 0;
}

export function mrr(rel: number[]): number {
  const idx = rel.findIndex((r) => r > 0);
  return idx >= 0 ? 1 / (idx + 1) : 0;
}

export function dcg(rel: number[], k?: number): number {
  return rel
    .slice(0, k ?? rel.length)
    .reduce((sum, r, i) => sum + (2 ** r - 1) / Math.log2(i + 2), 0);
}

export function ndcg(rel: number[], k?: number): number {
  const ideal = dcg([...rel].sort((a, b) => b - a), k);
  return ideal ? dcg(rel, k) / ideal : 0;
}

export const LTR_DEFAULT_WEIGHTS: Record<string, number> = {
  bm25f_norm: 0.28, tfidf: 0.16, embedding: 0.16, phrase: 0.1,
  title_cover: 0.1, channel_cover: 0.04, desc_cover: 0.04,
  popularity: 0.04, duration_fit: 0.03, provider_weight: 0.05, bias: 0,
};

export const FEATURE_LABELS_IT: Record<string, string> = {
  bm25f_norm: "match testuale pesato per campo (BM25F)",
  tfidf: "similarita TF-IDF",
  embedding: "embedding fuzzy (char n-grammi)",
  phrase: "frase/prossimita termini",
  title_cover: "copertura query nel titolo",
  channel_cover: "canale corrispondente",
  desc_cover: "copertura query nella descrizione",
  popularity: "popolarita",
  duration_fit: "durata coerente",
  provider_weight: "affidabilita provider (feedback)",
};

export function explainFeatures(
  features: Record<string, number>,
  weights: Record<string, number> = LTR_DEFAULT_WEIGHTS,
  top = 5,
): {
  score: number;
  contributions: Record<string, number>;
  reasons: { feature: string; label: string; contribution: number }[];
  text: string;
} {
  const contributions: Record<string, number> = {};
  let total = 0;
  for (const [name, value] of Object.entries(features)) {
    const contrib = (weights[name] ?? 0) * value;
    contributions[name] = contrib;
    total += contrib;
  }
  const reasons = Object.entries(contributions)
    .filter(([name, v]) => name !== "bias" && Math.abs(v) >= 0.005)
    .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]) || a[0].localeCompare(b[0]))
    .slice(0, top)
    .map(([feature, contribution]) => ({
      feature,
      label: FEATURE_LABELS_IT[feature] ?? feature,
      contribution,
    }));
  const text = reasons
    .map((r) => `${r.label} (${r.contribution >= 0 ? "+" : ""}${r.contribution.toFixed(3)})`)
    .join("; ");
  return {
    score: Math.min(1, Math.max(0, total)),
    contributions,
    reasons,
    text: text || "nessun segnale forte",
  };
}

export interface AdvancedRankOptions {
  weighter?: ProviderWeighter;
  weights?: Record<string, number>;
  /** Lambda MMR in (0,1); 0/assente = pura rilevanza. */
  diversify?: number;
  dedupe?: boolean;
  vocabulary?: Iterable<string>;
}

/** Pipeline completa: expansion -> BM25F/TF-IDF/embedding -> LTR ->
 * fusione RRF -> dedup -> MMR opzionale. Deterministica. */
export function advancedRank<T extends SearchDocument>(
  query: string,
  docs: T[],
  options: AdvancedRankOptions = {},
): RankedDocument<T>[] {
  if (!docs.length) return [];
  const expansion = expandQuery(query, options.vocabulary);
  const termWeights = new Map(expansion.terms.map((t) => [t.term, t.weight]));
  const bm25 = bm25fScores(query, docs, termWeights);
  const tfidf = tfidfScores(query, docs, termWeights);
  const qEmb = hashingEmbedding(query);
  const qSet = new Set(contentTokens(query));
  const cover = (text: string): number => {
    if (!qSet.size) return 0;
    const toks = new Set(contentTokens(text));
    let hits = 0;
    for (const t of qSet) if (toks.has(t)) hits++;
    return hits / qSet.size;
  };
  const providers = [
    ...new Set(docs.map((d) => d.platform ?? d.provider ?? "other")),
  ].sort();
  const pw = options.weighter?.weights(providers) ?? {};
  const maxPw = Math.max(1e-9, ...Object.values(pw), 0);
  const scored = docs.map((doc, index) => {
    const fields = fieldTexts(doc);
    const duration = doc.duration ?? 0;
    const features: Record<string, number> = {
      bm25f_norm: (bm25[index] ?? 0) / ((bm25[index] ?? 0) + 3),
      tfidf: tfidf[index] ?? 0,
      embedding: Math.max(
        0,
        cosine(qEmb, hashingEmbedding(
          `${doc.title} ${doc.channel ?? ""} ${fields["description"]}`,
        )),
      ),
      phrase: phraseScore(query, doc),
      title_cover: cover(doc.title),
      channel_cover: cover(doc.channel ?? ""),
      desc_cover: cover(fields["description"] ?? ""),
      popularity: Math.min(1, Math.log10((doc.views ?? 0) + 1) / 7),
      duration_fit: duration
        ? Math.exp(-((Math.log10(duration + 1) - Math.log10(601)) ** 2) / 1.2)
        : 0.3,
      provider_weight: options.weighter
        ? (pw[doc.platform ?? doc.provider ?? "other"] ?? 0) / maxPw
        : 0.5,
      bias: 1,
    };
    const explained = explainFeatures(
      features,
      { ...LTR_DEFAULT_WEIGHTS, ...options.weights },
    );
    return { doc, index, features, linear: explained.score, explained };
  });
  const rankingBy = (key: string): number[] =>
    [...scored]
      .sort((a, b) =>
        key === "linear"
          ? b.linear - a.linear || a.index - b.index
          : (b.features[key] ?? 0) - (a.features[key] ?? 0) ||
            a.index - b.index,
      )
      .map((s) => s.index);
  const fused = new Map(
    rrfFuse(
      [rankingBy("bm25f_norm"), rankingBy("tfidf"),
       rankingBy("embedding"), rankingBy("linear")],
      [1.2, 1.0, 1.0, 1.5],
    ),
  );
  const maxFused = Math.max(1e-9, ...fused.values());
  let out: RankedDocument<T>[] = scored
    .map((s) => {
      const rrfNorm = (fused.get(s.index) ?? 0) / maxFused;
      return {
        doc: s.doc,
        index: s.index,
        score: Math.min(1, Math.max(0, 0.75 * s.linear + 0.25 * rrfNorm)),
        rrfNorm,
        features: s.features,
        contributions: s.explained.contributions,
        explain: s.explained.text,
        reasons: s.explained.reasons,
        duplicateCount: 0,
      };
    })
    .sort(
      (a, b) =>
        b.score - a.score ||
        a.doc.title.localeCompare(b.doc.title) ||
        a.doc.url.localeCompare(b.doc.url),
    );
  if (options.dedupe !== false) {
    const clusters = clusterDocuments(out.map((r) => r.doc));
    const keep = new Map(
      clusters.map((c) => [c.representative, c.members.length - 1]),
    );
    out = out.filter((r, i) => {
      const dup = keep.get(i);
      if (dup === undefined) return false;
      r.duplicateCount = dup;
      return true;
    });
  }
  if (options.diversify && options.diversify > 0 && options.diversify < 1
      && out.length > 1) {
    const order = mmrRerank(
      out.map((r) => r.doc),
      out.map((r) => r.score),
      options.diversify,
    );
    out = order.map((i) => out[i]).filter(
      (r): r is RankedDocument<T> => r !== undefined,
    );
  }
  return out;
}
