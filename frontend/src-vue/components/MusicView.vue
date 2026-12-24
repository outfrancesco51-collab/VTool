<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { api2, type MusicTrack } from "../api";

const emit = defineEmits<{ (e: "toast", text: string): void }>();
const props = defineProps<{ externalTrack?: MusicTrack | null }>();

const query = ref("");
const language = ref("");
const tracks = ref<MusicTrack[]>([]);
const recommended = ref<MusicTrack[]>([]);
const liked = ref<string[]>(JSON.parse(
  localStorage.getItem("vtool-liked") || "[]"));
const playlists = ref<Record<string, MusicTrack[]>>(JSON.parse(
  localStorage.getItem("vtool-playlists") || "{}"));
const queue = ref<MusicTrack[]>([]);
const current = ref<MusicTrack | null>(null);
const playing = ref(false);
const progress = ref(0);
const duration = ref(0);
const loading = ref(false);
const error = ref("");
const cacheDir = ref(localStorage.getItem("vtool-music-cache")
  || "~/Documents/VTool/media");
const fx = ref({ eq: true, bass: 4, reverb: 0, eightD: false,
                 volume: 0.85, preset: "flat" });
const eqBands = ref([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
const bandFreqs = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000];

let audio: HTMLAudioElement | null = null;
let ctx: AudioContext | null = null;
let nodes: Record<string, AudioNode> = {};
let demoOsc: OscillatorNode | null = null;
let demoTimer: number | undefined;

const coverHue = (t: MusicTrack) =>
  [...(t.artist + t.title)].reduce((s, c) => s + c.charCodeAt(0), 0) % 360;
const fmt = (s: number) => `${Math.floor(s / 60)}:${String(
  Math.floor(s % 60)).padStart(2, "0")}`;

async function loadCatalog() {
  loading.value = true; error.value = "";
  try {
    const data = await api2.musicCatalog(query.value, language.value);
    tracks.value = data.tracks;
    const reco = await api2.musicRecommend(liked.value, language.value);
    recommended.value = reco.recommendations;
  } catch (e) {
    error.value = `Catalogo non raggiungibile: ${(e as Error).message}`;
  } finally { loading.value = false; }
}

function ensureGraph() {
  if (ctx || !audio) return;
  ctx = new AudioContext();
  const source = ctx.createMediaElementSource(audio);
  const input = ctx.createGain();
  let head: AudioNode = input;
  const filters = bandFreqs.map((freq, i) => {
    const f = ctx!.createBiquadFilter();
    f.type = i === 0 ? "lowshelf" : i === bandFreqs.length - 1
      ? "highshelf" : "peaking";
    f.frequency.value = freq; f.Q.value = 1.0;
    f.gain.value = fx.value.eq ? eqBands.value[i] : 0;
    head.connect(f); head = f;
    return f;
  });
  const bass = ctx.createBiquadFilter();
  bass.type = "lowshelf"; bass.frequency.value = 120;
  bass.gain.value = fx.value.bass;
  head.connect(bass); head = bass;
  // Generated impulse-response reverb (no external IR file).
  const convolver = ctx.createConvolver();
  const rate = ctx.sampleRate, len = rate * 2;
  const ir = ctx.createBuffer(2, len, rate);
  for (let ch = 0; ch < 2; ch++) {
    const data = ir.getChannelData(ch);
    for (let i = 0; i < len; i++)
      data[i] = (Math.random() * 2 - 1) * Math.pow(1 - i / len, 2.6);
  }
  convolver.buffer = ir;
  const wet = ctx.createGain(); wet.gain.value = fx.value.reverb;
  const dry = ctx.createGain(); dry.gain.value = 1 - fx.value.reverb * 0.5;
  head.connect(dry); head.connect(convolver); convolver.connect(wet);
  const panner = ctx.createStereoPanner();
  dry.connect(panner); wet.connect(panner);
  const comp = ctx.createDynamicsCompressor();
  comp.threshold.value = -18; comp.ratio.value = 3;
  const master = ctx.createGain(); master.gain.value = fx.value.volume;
  panner.connect(comp); comp.connect(master); master.connect(ctx.destination);
  nodes = { source, input, filters: filters as unknown as AudioNode,
            bass, wet, dry, panner, master };
  source.connect(input);
  // 8D rotation LFO on the stereo panner.
  const lfo = ctx.createOscillator(); lfo.frequency.value = 0.12;
  const lfoGain = ctx.createGain();
  lfoGain.gain.value = fx.value.eightD ? 0.85 : 0;
  lfo.connect(lfoGain); lfoGain.connect(panner.pan); lfo.start();
  nodes.lfoGain = lfoGain;
}

function applyFx() {
  if (!ctx) return;
  (nodes.filters as unknown as BiquadFilterNode[]).forEach((f, i) => {
    f.gain.value = fx.value.eq ? eqBands.value[i] : 0;
  });
  (nodes.bass as BiquadFilterNode).gain.value = fx.value.bass;
  (nodes.wet as GainNode).gain.value = fx.value.reverb;
  (nodes.dry as GainNode).gain.value = 1 - fx.value.reverb * 0.5;
  (nodes.lfoGain as GainNode).gain.value = fx.value.eightD ? 0.85 : 0;
  (nodes.master as GainNode).gain.value = fx.value.volume;
}

function applyPreset(name: string) {
  fx.value.preset = name;
  const presets: Record<string, Partial<typeof fx.value> & { eq?: number[] }> = {
    flat: { bass: 0, reverb: 0, eightD: false, eq: Array(10).fill(0) },
    "bass+": { bass: 9, reverb: 0.05, eq: [6, 5, 3, 1, 0, 0, 0, 1, 2, 2] },
    vocal: { bass: 1, reverb: 0.12, eq: [-2, -1, 0, 2, 4, 4, 3, 2, 1, 0] },
    lofi: { bass: 4, reverb: 0.25, eq: [3, 3, 2, 0, -2, -3, -4, -5, -6, -7] },
    concert: { bass: 3, reverb: 0.45, eq: [2, 2, 1, 0, 1, 2, 2, 2, 1, 1] },
    "8d-party": { bass: 7, reverb: 0.2, eightD: true,
                  eq: [5, 4, 2, 0, 0, 1, 2, 3, 3, 2] },
    night: { bass: 5, reverb: 0.3, eq: [4, 3, 1, 0, -1, -1, 0, 1, 1, 0] },
  };
  const preset = presets[name];
  if (preset) {
    Object.assign(fx.value, preset);
    if (preset.eq) eqBands.value = preset.eq;
  }
  applyFx();
}

function stopDemo() {
  demoOsc?.stop(); demoOsc = null;
  window.clearInterval(demoTimer);
}

async function play(track: MusicTrack, fromQueue = false) {
  current.value = track;
  if (!fromQueue && !queue.value.find(t => t.id === track.id))
    queue.value = [track, ...queue.value].slice(0, 50);
  stopDemo();
  if (track.source === "user-library" && track.path) {
    if (!audio) {
      audio = new Audio();
      audio.crossOrigin = "anonymous";
      audio.ontimeupdate = () => { progress.value = audio!.currentTime; };
      audio.onloadedmetadata = () => { duration.value = audio!.duration; };
      audio.onended = () => next();
    }
    audio.src = `/api/music/file?id=${encodeURIComponent(track.id)}`;
    ensureGraph();
    await ctx?.resume();
    await audio.play().catch(e => emit("toast", `Play fallito: ${e.message}`));
    playing.value = true;
  } else {
    // Seed catalog has metadata only: honest synth preview tone,
    // clearly labelled — real audio comes from the user's library.
    audio?.pause();
    ctx = ctx || new AudioContext();
    await ctx.resume();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    const base = 196 * Math.pow(2, (coverHue(track) % 12) / 12);
    osc.frequency.value = base; osc.type = "triangle";
    gain.gain.value = 0.0001;
    gain.gain.exponentialRampToValueAtTime(0.08 * fx.value.volume,
                                            ctx.currentTime + 0.4);
    osc.connect(gain); gain.connect(ctx.destination); osc.start();
    demoOsc = osc;
    duration.value = Math.min(track.duration_s || 30, 30);
    progress.value = 0; playing.value = true;
    emit("toast", "Anteprima synth del catalogo metadati: per l'audio " +
         "vero aggiungi il brano alla libreria offline (tuoi diritti).");
    demoTimer = window.setInterval(() => {
      progress.value += 0.25;
      if (progress.value >= duration.value) next();
    }, 250);
  }
  api2.musicFeedback(track.id, "play").catch(() => {});
}

function toggle() {
  if (!current.value) return;
  if (demoOsc) { stopDemo(); playing.value = false; return; }
  if (!audio) return;
  if (audio.paused) { audio.play(); playing.value = true; }
  else { audio.pause(); playing.value = false; }
}
function next() {
  const idx = queue.value.findIndex(t => t.id === current.value?.id);
  const upcoming = queue.value[idx + 1] || recommended.value[0];
  if (upcoming) play(upcoming, true);
  else { playing.value = false; stopDemo(); }
}
function seek(event: Event) {
  const value = Number((event.target as HTMLInputElement).value);
  progress.value = value;
  if (audio && current.value?.source === "user-library")
    audio.currentTime = value;
}
function toggleLike(track: MusicTrack) {
  liked.value = liked.value.includes(track.id)
    ? liked.value.filter(id => id !== track.id)
    : [...liked.value, track.id];
  localStorage.setItem("vtool-liked", JSON.stringify(liked.value));
  api2.musicFeedback(track.id,
    liked.value.includes(track.id) ? "like" : "dislike").catch(() => {});
  loadCatalog();
}
function addToPlaylist(track: MusicTrack) {
  const name = prompt("Nome playlist", "Preferiti VTool");
  if (!name) return;
  playlists.value[name] = [...(playlists.value[name] || []), track];
  localStorage.setItem("vtool-playlists", JSON.stringify(playlists.value));
  emit("toast", `Aggiunto a «${name}»`);
}
async function saveCache() {
  localStorage.setItem("vtool-music-cache", cacheDir.value);
  try {
    const out = await api2.musicCache(cacheDir.value, true);
    emit("toast", `Cache: ${out.cache_dir} · ${out.imported} brani ` +
         `importati · libreria ${out.library}. ${out.note}`);
    loadCatalog();
  } catch (e) { emit("toast", `Cache fallita: ${(e as Error).message}`); }
}
const languages = computed(() =>
  ["", "it", "fr", "es", "ar", "ru", "uk", "en", "de", "pt", "ja", "ko"]);

onMounted(loadCatalog);
defineExpose({ play });
</script>

<template>
  <section class="music-shell">
    <div class="music-head">
      <div><h2> VTool Music</h2>
        <p class="muted">Player offline tipo Spotify: libreria utente, playlist,
          coda, FX WebAudio. Catalogo seed = soli metadati multilingua,
          audio vero solo da file tuoi/con diritti.</p></div>
      <div class="cache-box">
        <label>Cache/media offline
          <input v-model="cacheDir" /></label>
        <button class="ghost" @click="saveCache">Usa + scansiona</button>
      </div>
    </div>

    <form class="music-search" @submit.prevent="loadCatalog">
      <input v-model="query" placeholder="Cerca brano, autore, genere… (es. phonk, luna, trap)" />
      <select v-model="language">
        <option v-for="l in languages" :key="l" :value="l">
          {{ l ? l.toUpperCase() : "Tutte le lingue" }}</option>
      </select>
      <button class="cta">Cerca</button>
    </form>
    <p v-if="error" class="alert err">{{ error }}
      <button class="ghost" @click="loadCatalog">Riprova</button></p>
    <div v-if="loading" class="loading-line"><span class="spinner"></span>
      Carico catalogo e raccomandazioni…</div>

    <h3> Consigliati per te <small class="muted">(embedding metadati +
      modello leggero preaddestrato + feedback)</small></h3>
    <div class="track-grid">
      <article v-for="t in recommended.slice(0, 8)" :key="t.id" class="track-card">
        <div class="cover" :style="{ background:
          `linear-gradient(160deg,hsl(0 0% ${18+(coverHue(t)%38)}%),hsl(0 0% ${8+(coverHue(t)%20)}%))` }">
          <span>{{ t.title.slice(0, 1) }}</span>
          <button class="cover-play" @click="play(t)">▶</button>
        </div>
        <strong>{{ t.title }}</strong>
        <small>{{ t.artist }} · {{ t.genre }}</small>
        <small class="muted">{{ t.language.toUpperCase() }} · {{ t.bpm }} BPM ·
          {{ fmt(t.duration_s) }}</small>
        <small class="why">{{ t.why }}</small>
        <div class="track-actions">
          <button @click="play(t)">▶ Play</button>
          <button @click="queue = [...queue, t]; emit('toast', 'In coda')">+ Coda</button>
          <button :class="{ done: liked.includes(t.id) }"
                  @click="toggleLike(t)"></button>
          <button @click="addToPlaylist(t)">Playlist</button>
        </div>
      </article>
    </div>

    <h3> Risultati <small class="muted">{{ tracks.length }} brani</small></h3>
    <div v-if="!loading && !tracks.length" class="empty">
      <strong>Nessun brano trovato.</strong>
      <p>Prova un altro titolo/autore, cambia lingua, oppure scansiona la
        cartella cache con i tuoi file audio.</p>
      <button class="ghost" @click="query = ''; language = ''; loadCatalog()">
        Mostra tutto il catalogo</button>
    </div>
    <div class="track-list">
      <article v-for="t in tracks.slice(0, 40)" :key="t.id" class="track-row"
               :class="{ active: current?.id === t.id }">
        <div class="cover small" :style="{ background:
          `linear-gradient(160deg,hsl(0 0% ${18+(coverHue(t)%38)}%),hsl(0 0% ${8+(coverHue(t)%20)}%))` }">
          {{ t.title.slice(0, 1) }}</div>
        <div class="track-meta"><strong>{{ t.title }}</strong>
          <small>{{ t.artist }} · {{ t.genre }} ·
            {{ t.language.toUpperCase() }}</small></div>
        <span class="muted">{{ t.bpm }} BPM</span>
        <span class="muted">{{ fmt(t.duration_s) }}</span>
        <span v-if="t.source === 'user-library'" class="badge ai">offline</span>
        <div class="track-actions">
          <button @click="play(t)">▶</button>
          <button @click="queue = [...queue, t]; emit('toast', 'Aggiunto alla coda')">+ Coda</button>
          <button :class="{ done: liked.includes(t.id) }"
                  @click="toggleLike(t)"></button>
          <button @click="addToPlaylist(t)">Playlist</button>
        </div>
      </article>
    </div>

    <div class="music-bottom">
      <div class="fx-panel">
        <h3> FX WebAudio</h3>
        <div class="fx-row">
          <label>Preset<select :value="fx.preset"
            @change="applyPreset(($event.target as HTMLSelectElement).value)">
            <option>flat</option><option>bass+</option><option>vocal</option>
            <option>lofi</option><option>concert</option>
            <option>8d-party</option><option>night</option>
          </select></label>
          <label><input type="checkbox" v-model="fx.eq" @change="applyFx" /> EQ</label>
          <label><input type="checkbox" v-model="fx.eightD" @change="applyFx" /> 8D</label>
        </div>
        <div class="eq">
          <label v-for="(freq, i) in bandFreqs" :key="freq">
            <input type="range" min="-12" max="12" step="0.5"
                   v-model.number="eqBands[i]" @input="applyFx" />
            <span>{{ freq >= 1000 ? `${freq / 1000}k` : freq }}</span>
            <b>{{ eqBands[i] > 0 ? "+" : "" }}{{ eqBands[i] }}</b>
          </label>
        </div>
        <div class="fx-sliders">
          <label>Bass {{ fx.bass }} dB<input type="range" min="0" max="15"
            step="0.5" v-model.number="fx.bass" @input="applyFx" /></label>
          <label>Riverbero {{ Math.round(fx.reverb * 100) }}%
            <input type="range" min="0" max="0.9" step="0.01"
              v-model.number="fx.reverb" @input="applyFx" /></label>
          <label>Volume {{ Math.round(fx.volume * 100) }}%
            <input type="range" min="0" max="1" step="0.01"
              v-model.number="fx.volume" @input="applyFx" /></label>
        </div>
      </div>
      <div class="queue-panel">
        <h3> Coda & playlist</h3>
        <p v-if="!queue.length" class="muted">Coda vuota: premi + Coda su un brano.</p>
        <ol><li v-for="t in queue" :key="t.id">
          <button @click="play(t, true)">{{ t.artist }} — {{ t.title }}</button>
        </li></ol>
        <div v-for="(list, name) in playlists" :key="name">
          <strong>{{ name }}</strong> <small class="muted">{{ list.length }} brani</small>
          <button class="ghost" @click="queue = [...list]; list[0] && play(list[0], true)">
            ▶ Riproduci</button>
        </div>
      </div>
    </div>

    <div class="player-bar" v-if="current">
      <div class="cover small" :style="{ background:
        `linear-gradient(160deg,hsl(0 0% ${18+(coverHue(current)%38)}%),hsl(0 0% ${8+(coverHue(current)%20)}%))` }">
        {{ current.title.slice(0, 1) }}</div>
      <div class="track-meta"><strong>{{ current.title }}</strong>
        <small>{{ current.artist }} · {{ current.genre }}</small></div>
      <button class="play-main" @click="toggle">{{ playing ? "❚❚" : "▶" }}</button>
      <button class="ghost" @click="next">⏭</button>
      <span>{{ fmt(progress) }}</span>
      <input class="seek" type="range" min="0" :max="duration || 0"
             step="0.25" :value="progress" @input="seek" />
      <span>{{ fmt(duration) }}</span>
    </div>
  </section>
</template>
