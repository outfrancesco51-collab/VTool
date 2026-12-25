<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { api, type MusicTrack, type RlAdvanced, type SearchPlan, type SearchResult } from "./api";
import ChatView from "./components/ChatView.vue";
import MusicView from "./components/MusicView.vue";
import PartyView from "./components/PartyView.vue";
import CompositeView from "./components/CompositeView.vue";
import SettingsView from "./components/SettingsView.vue";
import { applyTheme, loadTheme, THEMES } from "./themes";

type View = "search" | "images" | "ai" | "settings" | "chat" | "music" | "party" | "composite";
const view = ref<View>("search");
const query = ref("");
const deep = ref(true);
const expanded = ref(false);
const loading = ref(false);
const error = ref("");
const notice = ref("");
const results = ref<SearchResult[]>([]);
const plan = ref<SearchPlan | null>(null);
const rerankMeta = ref<{ duplicates_dropped: number; providers: Record<string, number> } | null>(null);
const images = ref<Record<string, unknown>[]>([]);
const rl = ref<RlAdvanced | null>(null);
const version = ref("6.5.1.0");
const online = ref(false);
const platform = ref("all");
const sort = ref("score");
const history = ref<string[]>(JSON.parse(localStorage.getItem("vtool-history") || "[]"));
const settings = ref<Record<string, unknown>>({});
const feedbackDone = ref<Record<string, string>>({});
const toasts = ref<{ id: number; text: string }[]>([]);
const searched = ref(false);
const musicRef = ref<InstanceType<typeof MusicView> | null>(null);
function toast(text: string) {
  const id = Date.now() + Math.random();
  toasts.value.push({ id, text });
  setTimeout(() => { toasts.value = toasts.value.filter(t => t.id !== id); }, 5200);
}
function playExternal(track: MusicTrack) {
  view.value = "music";
  setTimeout(() => musicRef.value?.play(track), 350);
}

const platforms = computed(() => ["all", ...new Set(results.value.map(r => r.platform || "web"))]);
const visible = computed(() => {
  let list = results.value.filter(r => platform.value === "all" || (r.platform || "web") === platform.value);
  if (sort.value === "views") list = [...list].sort((a, b) => (b.views || 0) - (a.views || 0));
  if (sort.value === "duration") list = [...list].sort((a, b) => (a.duration || 0) - (b.duration || 0));
  if (sort.value === "recent") list = [...list].sort((a, b) => String(b.upload_date || "").localeCompare(String(a.upload_date || "")));
  return list;
});
const fanoutTotal = computed(() => plan.value?.fanout.reduce((s, f) => s + f.limit, 0) || 0);

function fmtDuration(s?: number | null) {
  if (!s) return "";
  const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = Math.floor(s % 60);
  return h ? `${h}:${String(m).padStart(2, "0")}:${String(sec).padStart(2, "0")}`
           : `${m}:${String(sec).padStart(2, "0")}`;
}
function fmtViews(v?: number | null) {
  if (!v) return "";
  return v >= 1e6 ? `${(v / 1e6).toFixed(1)}M` : v >= 1e3 ? `${(v / 1e3).toFixed(1)}K` : String(v);
}
function breakdown(r: SearchResult) {
  const b = (r.score_breakdown || {}) as Record<string, unknown>;
  const rows: [string, number][] = [];
  for (const [k, v] of Object.entries(b)) {
    if (typeof v === "number" && k !== "finale") rows.push([k, v]);
    else if (v && typeof v === "object")
      for (const [k2, v2] of Object.entries(v as Record<string, unknown>))
        if (typeof v2 === "number") rows.push([`${k}.${k2}`, v2]);
  }
  return rows.slice(0, 6);
}

async function refreshRl() { try { rl.value = await api.rlAdvanced(); } catch { /* dashboard optional */ } }

async function doSearch(q = query.value) {
  const text = q.trim();
  if (!text || loading.value) return;
  query.value = text; loading.value = true; searched.value = true;
  error.value = ""; notice.value = "";
  toast(expanded.value ? `Ricerca espansa paginata parallela «${text}»…`
                         : `Cerco «${text}» su più provider…`);
  history.value = [text, ...history.value.filter(h => h !== text)].slice(0, 8);
  localStorage.setItem("vtool-history", JSON.stringify(history.value));
  try {
    plan.value = await api.plan(text).catch(() => null);
    const data = expanded.value ? await api.searchExpanded(text)
                                : await api.search(text, deep.value);
    results.value = data.results || [];
    plan.value = data.search_plan || plan.value;
    rerankMeta.value = data.rerank || null;
    if (!results.value.length) notice.value = "";
    else toast(`${results.value.length} risultati per «${text}»`);
  } catch (e) {
    error.value = `Ops, la ricerca non è partita: ${(e as Error).message}. ` +
      "Controlla che il backend VTool sia acceso (python -m vtool web), poi premi Riprova.";
    toast("Ricerca fallita: backend da verificare");
  } finally { loading.value = false; }
}

async function doImages() {
  if (!query.value.trim()) return;
  loading.value = true; error.value = "";
  try { images.value = (await api.images(query.value.trim())).results || []; }
  catch (e) { error.value = (e as Error).message; }
  finally { loading.value = false; }
}

async function feedback(r: SearchResult, event: string) {
  feedbackDone.value[r.id] = event;
  try {
    const out = await api.rlFeedback(r.features || [], event, r.state_key);
    notice.value = `Feedback "${event}" registrato · reward ${out.reward} · pesi ensemble aggiornati.`;
    await refreshRl();
  } catch (e) { error.value = (e as Error).message; }
}

async function download(r: SearchResult) {
  if (!confirm("Scarica solo contenuti di cui hai i diritti, rispettando termini e copyright della piattaforma. Continuare?")) return;
  notice.value = "Download in corso…";
  try {
    const out = await api.download(r.url, r.features, r.state_key);
    notice.value = out.ok ? `Scaricato: ${out.path || "ok"}` : `Errore: ${out.error || "download fallito"}`;
  } catch (e) { error.value = (e as Error).message; }
}

async function loadSettings() {
  try { settings.value = await api.settings(); } catch { settings.value = {}; }
}
async function saveSettings() {
  try { settings.value = await api.saveSettings(settings.value); notice.value = "Impostazioni salvate."; }
  catch (e) { error.value = (e as Error).message; }
}

onMounted(async () => {
  try { const h = await api.health(); online.value = h.ok; version.value = h.version; }
  catch { online.value = false; }
  const themeParam = new URLSearchParams(location.search).get("theme");
  const preset = THEMES.find(t => t.name === themeParam);
  applyTheme(preset || loadTheme());
  await refreshRl(); await loadSettings();
  // Deep-link / screenshot support: /app/?q=...&view=ai
  const params = new URLSearchParams(location.search);
  const v = params.get("view");
  if (v === "ai" || v === "images" || v === "settings" || v === "chat"
      || v === "music" || v === "party" || v === "composite") view.value = v;
  const q = params.get("q");
  if (q) { query.value = q; plan.value = await api.plan(q).catch(() => null); if (params.get("run") === "1") doSearch(q); }
});
</script>

<template>
  <div class="bg" aria-hidden="true"><span class="orb o1"></span><span class="orb o2"></span><span class="grid"></span></div>

  <header class="topbar">
    <a class="brand" href="#" @click.prevent="view = 'search'">
      <img class="logo-img" :src="'/app/icon.svg'" alt="VTool" />
      <span><strong>VTool</strong><small>{{ version }} · Vue/Vite</small></span>
    </a>
    <nav>
      <button :class="{ on: view === 'search' }" @click="view = 'search'"> Ricerca</button>
      <button :class="{ on: view === 'images' }" @click="view = 'images'"> Immagini</button>
      <button :class="{ on: view === 'ai' }" @click="view = 'ai'; refreshRl()"> AI · RL</button>
      <button :class="{ on: view === 'chat' }" @click="view = 'chat'"> Chat AI</button>
      <button :class="{ on: view === 'music' }" @click="view = 'music'"> Musica</button>
      <button :class="{ on: view === 'party' }" @click="view = 'party'"> Party</button>
      <button :class="{ on: view === 'composite' }" @click="view = 'composite'"> Compositing</button>
      <button :class="{ on: view === 'settings' }" @click="view = 'settings'"> Impostazioni</button>
    </nav>
    <span class="status" :class="{ off: !online }"><i></i>{{ online ? "Backend online" : "Backend offline" }}</span>
  </header>

  <main :class="{ 'main-composite': view === 'composite' }">
    <section v-if="view === 'search' || view === 'images' || view === 'ai'" class="hero">
      <p class="eyebrow">Ricerca federata · ranking spiegabile · RL ensemble</p>
      <h1>Cerca ovunque.<br /><em>Capisci perché vince.</em></h1>
      <p class="sub">YouTube, Dailymotion, Archive, Commons, SoundCloud e altri provider in un unico piano:
        espansione query pesata, fusione RRF, rerank MMR anti-duplicati e un ensemble
        Bandit + DQN + PPO che impara dai tuoi feedback. Solo contenuti con diritti, niente riconoscimento facciale.</p>

      <form class="searchbar" @submit.prevent="view === 'images' ? doImages() : doSearch()">
        <span class="lens">⌕</span>
        <input v-model="query" type="search" autofocus
               placeholder="Cerca video, canali, gameplay, tutorial…  (es. gattini divertenti)"
               aria-label="Query di ricerca" />
        <label class="deep" title="Ricerca approfondita multi-pass">
          <input v-model="deep" type="checkbox" /> Deep
        </label>
        <label class="deep" title="Paginazione parallela varianti×pagine, dedup, match % spiegato">
          <input v-model="expanded" type="checkbox" />Espansa
        </label>
        <button class="cta" :disabled="loading">{{ loading ? "Cerco…" : "Cerca" }}</button>
      </form>

      <div v-if="history.length" class="chips">
        <button v-for="h in history" :key="h" @click="doSearch(h)">{{ h }}</button>
      </div>
      <div class="stats">
        <div><strong>{{ plan?.fanout.length || 10 }}</strong><span>provider nel fan-out</span></div>
        <div><strong>{{ plan?.variants_weighted.length || 0 }}</strong><span>varianti query pesate</span></div>
        <div><strong>{{ fanoutTotal || 96 }}</strong><span>budget risultati</span></div>
        <div><strong>{{ rl?.members.length || 3 }}</strong><span>agenti RL ensemble</span></div>
        <div><strong>{{ rl?.feedback_total ?? 0 }}</strong><span>feedback appresi</span></div>
      </div>
    </section>

    <div class="toasts" aria-live="polite">
      <div v-for="t in toasts" :key="t.id" class="toast">{{ t.text }}</div>
    </div>
    <div v-if="loading" class="searching" role="status">
      <span class="spinner big"></span>
      <div><strong>Sto cercando su più siti…</strong>
        <small>Espando la query, interrogo i provider, fondo e riordino
          i risultati (MMR anti-duplicati). Qualche secondo.</small></div>
    </div>
    <p v-if="error" class="alert err">{{ error }}
      <button class="ghost" @click="doSearch()">↻ Riprova</button></p>
    <p v-if="notice" class="alert ok">{{ notice }}</p>
    <div v-if="loading" class="skeletons"><span v-for="i in 6" :key="i"></span></div>

    <!-- Piano di ricerca -->
    <section v-if="plan && view === 'search'" class="panel">
      <div class="panel-head">
        <h2>Piano di ricerca <span class="tag">intent: {{ plan.intent }}</span></h2>
        <span class="muted">{{ plan.fusion }} · {{ plan.rerank }}</span>
      </div>
      <div class="plan-grid">
        <div>
          <h3>Varianti pesate</h3>
          <div v-for="v in plan.variants_weighted" :key="v.text" class="variant">
            <button @click="doSearch(v.text)">{{ v.text }}</button>
            <span class="bar"><i :style="{ width: `${v.weight * 100}%` }"></i></span>
            <b>{{ v.weight.toFixed(2) }}</b><small>{{ v.kind }}</small>
          </div>
          <p v-if="plan.negatives.length" class="muted">Esclusioni: {{ plan.negatives.join(" ") }}</p>
        </div>
        <div>
          <h3>Fan-out provider</h3>
          <div v-for="f in plan.fanout" :key="f.name" class="variant">
            <span class="provider">{{ f.name }}</span>
            <span class="bar alt"><i :style="{ width: `${f.weight * 100}%` }"></i></span>
            <b>×{{ f.limit }}</b><small>peso {{ f.weight }}</small>
          </div>
          <p v-if="rerankMeta" class="muted">
            Rerank: {{ rerankMeta.duplicates_dropped }} duplicati rimossi ·
            provider finali {{ Object.entries(rerankMeta.providers).map(([k, v]) => `${k}:${v}`).join(" · ") }}
          </p>
        </div>
      </div>
    </section>

    <section v-if="view === 'search' && searched && !loading && !results.length && !error"
             class="panel empty">
      <div class="empty-icon"></div>
      <h2>Nessun risultato per «{{ query }}»</h2>
      <p>Succede: prova una variante del piano qui sopra, togli parole
        rare, cambia lingua (IT↔EN) o disattiva Deep per una passata
        più larga. I provider possono anche essere momentaneamente giù.</p>
      <div class="chips">
        <button v-for="v in (plan?.variants_weighted || []).slice(1, 5)"
                :key="v.text" @click="doSearch(v.text)">{{ v.text }}</button>
        <button @click="deep = false; doSearch()">Riprova senza Deep</button>
      </div>
    </section>

    <ChatView v-if="view === 'chat'" @toast="toast"
              @play-track="playExternal" />
    <MusicView v-if="view === 'music'" ref="musicRef" @toast="toast" />
    <PartyView v-if="view === 'party'" @toast="toast" />
    <CompositeView v-if="view === 'composite'" @toast="toast" />

    <!-- Risultati -->
    <section v-if="view === 'search' && results.length">
      <div class="toolbar">
        <h2>{{ visible.length }} risultati</h2>
        <label>Piattaforma
          <select v-model="platform"><option v-for="p in platforms" :key="p" :value="p">{{ p }}</option></select>
        </label>
        <label>Ordina
          <select v-model="sort">
            <option value="score">Score AI + MMR</option><option value="views">Visualizzazioni</option>
            <option value="recent">Più recenti</option><option value="duration">Durata</option>
          </select>
        </label>
      </div>
      <div class="cards">
        <article v-for="(r, i) in visible" :key="r.id + r.url" class="card">
          <a class="thumb" :href="r.url" target="_blank" rel="noopener">
            <img v-if="r.thumbnail" :src="r.thumbnail" alt="" loading="lazy" @error="($event.target as HTMLImageElement).style.display = 'none'" />
            <span v-else class="no-thumb">V</span>
            <span class="rank">#{{ i + 1 }}</span>
            <span v-if="r.duration" class="dur">{{ fmtDuration(r.duration) }}</span>
            <span class="score">{{ ((r.score || 0) * 100).toFixed(0) }}</span>
          </a>
          <div class="body">
            <h3><a :href="r.url" target="_blank" rel="noopener">{{ r.title }}</a></h3>
            <p class="meta">{{ r.channel || "—" }} · {{ r.platform || "web" }}
              <template v-if="r.views"> · {{ fmtViews(r.views) }} views</template>
              <template v-if="r.upload_date"> · {{ r.upload_date }}</template></p>
            <div class="badges">
              <span class="badge ai">AI {{ ((r.score || 0) * 100).toFixed(1) }}</span>
              <span v-if="r.match" class="badge match" :title="r.match.reasons.join(' · ')">
                 Match {{ r.match.percent }}%</span>
              <span v-if="r.rl_bonus" class="badge">RL {{ r.rl_bonus > 0 ? "+" : "" }}{{ r.rl_bonus.toFixed(3) }}</span>
              <span v-if="r.rerank" class="badge">MMR {{ r.rerank.mmr_value.toFixed(3) }}</span>
              <span v-if="r.vision_signal" class="badge">Vision {{ r.vision_signal.toFixed(2) }}</span>
            </div>
            <div v-if="breakdown(r).length" class="breakdown">
              <div v-for="[k, v] in breakdown(r)" :key="k">
                <span>{{ k }}</span><span class="bar"><i :style="{ width: `${Math.min(100, Math.abs(v) * 100)}%` }"></i></span><b>{{ v.toFixed(2) }}</b>
              </div>
            </div>
            <div class="actions">
              <button :class="{ done: feedbackDone[r.id] === 'like' }" @click="feedback(r, 'like')" title="Mi piace: reward positivo">+1</button>
              <button :class="{ done: feedbackDone[r.id] === 'dislike' }" @click="feedback(r, 'dislike')" title="Non mi piace">−1</button>
              <button :class="{ done: feedbackDone[r.id] === 'favorite' }" @click="feedback(r, 'favorite')" title="Canale preferito">Preferito</button>
              <button class="dl" @click="download(r)">Scarica</button>
            </div>
          </div>
        </article>
      </div>
    </section>

    <!-- Immagini -->
    <section v-if="view === 'images'" class="panel">
      <h2>Immagini libere</h2>
      <p class="muted">Commons / Openverse con ranking. Cerca dalla barra qui sopra.</p>
      <div class="cards small">
        <article v-for="(img, i) in images" :key="i" class="card">
          <a class="thumb" :href="String(img.url || img.page_url || '#')" target="_blank" rel="noopener">
            <img :src="String(img.thumbnail || img.url || '')" :alt="String(img.title || '')" loading="lazy" />
          </a>
          <div class="body"><h3>{{ img.title || "Immagine" }}</h3>
            <p class="meta">{{ img.source || img.provider || "" }} · {{ img.license || "" }}</p></div>
        </article>
      </div>
      <p v-if="!images.length && !loading" class="muted">Nessuna immagine ancora: scrivi una query e premi Cerca.</p>
    </section>

    <!-- AI / RL -->
    <section v-if="view === 'ai'" class="panel">
      <div class="panel-head"><h2> Ensemble RL avanzato</h2>
        <button class="ghost" @click="refreshRl">Aggiorna</button></div>
      <template v-if="rl">
        <p class="muted">{{ rl.method }}</p>
        <div class="ai-grid">
          <div class="metric"><strong>{{ rl.feedback_total }}</strong><span>feedback totali</span></div>
          <div class="metric"><strong>{{ rl.reward_mean.toFixed(3) }}</strong><span>reward media</span></div>
          <div class="metric"><strong>{{ rl.effective_members.toFixed(2) }}</strong><span>membri effettivi</span></div>
          <div class="metric"><strong>{{ rl.replay.size }}/{{ rl.replay.capacity }}</strong><span>replay prioritizzato</span></div>
          <div class="metric"><strong>{{ (rl.last_prediction?.disagreement ?? 0).toFixed(3) }}</strong><span>disaccordo ensemble</span></div>
          <div class="metric"><strong>{{ (rl.last_prediction?.ucb ?? 0).toFixed(3) }}</strong><span>bonus esplorazione UCB</span></div>
        </div>
        <h3>Pesi Hedge dei membri <small class="muted">(chi predice meglio i tuoi feedback pesa di più)</small></h3>
        <div v-for="(w, name) in rl.weights" :key="name" class="variant big">
          <span class="provider">{{ name }}</span>
          <span class="bar"><i :style="{ width: `${w * 100}%` }"></i></span>
          <b>{{ (w * 100).toFixed(1) }}%</b>
          <small v-if="rl.last_prediction?.votes">voto {{ (rl.last_prediction.votes[name] ?? 0).toFixed(3) }}</small>
        </div>
        <h3>Eventi appresi</h3>
        <div class="chips left">
          <span v-for="(n, ev) in rl.events" :key="ev" class="chip-static">{{ ev }} · {{ n }}</span>
          <span v-if="!Object.keys(rl.events).length" class="muted">Ancora nessun feedback: usa    sui risultati.</span>
        </div>
        <p class="muted">Il learner ottimizza le feature dei risultati che premi (testo, canale, popolarità, durata, visione generica).
          Nessun riconoscimento facciale, nessuna identificazione di persone, A/B log locale con query hashata.</p>
      </template>
      <p v-else class="muted">Dashboard RL non raggiungibile: avvia il backend VTool.</p>
    </section>

    <SettingsView v-if="view === 'settings'" @toast="toast" />
  </main>

  <footer v-if="view !== 'composite'">
    VTool {{ version }} · UI Vue 3 + Vite · API locale Python ·
    Scarica solo contenuti con diritti · Vision = oggetti/scena, mai identità ·
    <a href="/" >UI classica</a>
  </footer>
</template>
