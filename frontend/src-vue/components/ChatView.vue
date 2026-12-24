<script setup lang="ts">
import { nextTick, ref } from "vue";
import { api2, type MusicTrack } from "../api";

interface Msg { role: "user" | "assistant"; content: string;
  source?: string; image?: string; candidates?: MusicTrack[] }
const emit = defineEmits<{ (e: "toast", text: string): void;
  (e: "play-track", track: MusicTrack): void }>();

const messages = ref<Msg[]>([{
  role: "assistant",
  content: "Ciao! Sono VTool AI, locale e senza login. Posso cercare nei risultati, " +
    "analizzare foto/frame video, e aiutarti a trovare un brano che non riesci ad ascoltare: " +
    "premi + e carica cover/screenshot, oppure scrivi «che brano è…» con un frammento di titolo/testo.",
}]);
const input = ref("");
const busy = ref(false);
const attachment = ref<{ name: string; kind: "image" | "video";
  dataUrl: string; duration?: number } | null>(null);
const fileInput = ref<HTMLInputElement | null>(null);
const scroller = ref<HTMLElement | null>(null);
const config = ref(JSON.parse(localStorage.getItem("vtool-llm") || "{}"));
config.value = { endpoint: "http://127.0.0.1:11434", model: "qwen3:8b",
  kind: "ollama", profile: "12gb-vram", context: 8192, ...config.value };
const showConfig = ref(false);
const suggestions = ["Che brano è questo? (carica foto cover)",
  "Riassumi i risultati della ricerca", "Consigliami musica italiana energica",
  "Come ottimizzo Qwen su 6GB VRAM?"];

async function scrollDown() {
  await nextTick();
  scroller.value?.scrollTo({ top: scroller.value.scrollHeight,
                             behavior: "smooth" });
}

function onFile(event: Event) {
  const file = (event.target as HTMLInputElement).files?.[0];
  if (!file) return;
  const reader = new FileReader();
  reader.onload = () => {
    const dataUrl = String(reader.result);
    if (file.type.startsWith("video/")) {
      const video = document.createElement("video");
      video.preload = "metadata";
      video.onloadedmetadata = () => {
        attachment.value = { name: file.name, kind: "video", dataUrl,
                             duration: video.duration };
        emit("toast", `Video allegato: ${Math.round(video.duration)}s — ` +
             "estraggo frame a chunk per il modello vision.");
      };
      video.src = dataUrl;
    } else {
      attachment.value = { name: file.name, kind: "image", dataUrl };
      if (!input.value) input.value = "Che brano è questo dalla foto?";
    }
  };
  reader.readAsDataURL(file);
}

async function extractFrames(dataUrl: string, duration: number):
    Promise<string[]> {
  const plan = await api2.videoPlan(duration, config.value.profile)
    .catch(() => null);
  const stamps = plan?.chunks.flatMap(c => c.frame_timestamps.slice(0, 3))
    .slice(0, 12) || [duration / 2];
  const video = document.createElement("video");
  video.muted = true; video.src = dataUrl;
  await new Promise(r => { video.onloadedmetadata = r; });
  const canvas = document.createElement("canvas");
  canvas.width = 640;
  canvas.height = Math.round(640 * video.videoHeight /
                             Math.max(1, video.videoWidth));
  const ctx = canvas.getContext("2d")!;
  const frames: string[] = [];
  for (const t of stamps) {
    video.currentTime = Math.min(t, Math.max(0, duration - 0.1));
    await new Promise(r => { video.onseeked = r; });
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    frames.push(canvas.toDataURL("image/jpeg", 0.72));
  }
  return frames;
}

async function send(text = input.value) {
  const content = text.trim();
  if ((!content && !attachment.value) || busy.value) return;
  const att = attachment.value;
  messages.value.push({ role: "user",
    content: content || (att?.kind === "video" ? "Analizza questo video"
                                               : "Analizza questa foto"),
    image: att?.kind === "image" ? att.dataUrl : undefined });
  input.value = ""; attachment.value = null; busy.value = true;
  localStorage.setItem("vtool-llm", JSON.stringify(config.value));
  await scrollDown();
  try {
    let images: string[] = [];
    let note = "";
    if (att?.kind === "image") images = [att.dataUrl];
    if (att?.kind === "video") {
      images = await extractFrames(att.dataUrl, att.duration || 0);
      note = `\n[Video ${Math.round(att.duration || 0)}s: ${images.length} frame ` +
             "estratti a chunk, analizza scena/azioni, presenza persone solo generica.]";
    }
    const history = messages.value.slice(-12).map(m => ({
      role: m.role, content: m.content }));
    history[history.length - 1] = {
      role: "user", content: (content || "Analizza.") + note,
      ...(images.length ? { images } : {}),
    } as never;
    const out = await api2.chatbot({
      messages: history, config: config.value,
      image_b64: att?.kind === "image" ? att.dataUrl : "",
      identify: Boolean(att?.kind === "image"),
    });
    messages.value.push({ role: "assistant", content: out.answer,
      source: out.source,
      candidates: out.identify?.candidates });
  } catch (e) {
    messages.value.push({ role: "assistant",
      content: `⚠️ Qualcosa è andato storto: ${(e as Error).message}. ` +
        "Controlla che il backend VTool sia acceso e riprova — " +
        "se il modello locale è spento rispondo col RAG sui risultati." });
  } finally { busy.value = false; await scrollDown(); }
}
</script>

<template>
  <section class="chat-shell">
    <div class="chat-head">
      <div><strong>💬 VTool AI</strong>
        <small>locale · nessun login · Qwen via Ollama/llama.cpp/Unsloth</small></div>
      <button class="ghost" @click="showConfig = !showConfig">⚙ Modello</button>
    </div>

    <div v-if="showConfig" class="chat-config">
      <label>Endpoint<input v-model="config.endpoint" /></label>
      <label>Modello locale (anche abliterated)
        <input v-model="config.model" placeholder="qwen3:8b" /></label>
      <label>Tipo<select v-model="config.kind">
        <option value="ollama">Ollama</option>
        <option value="openai">OpenAI-compatible</option>
        <option value="llama.cpp">llama.cpp / Unsloth</option>
      </select></label>
      <label>Profilo hardware<select v-model="config.profile">
        <option value="8gb-ram-6gb-vram">8GB RAM · 6GB VRAM</option>
        <option value="12gb-vram">12GB VRAM</option>
        <option value="16gb-ram">16GB RAM · 8GB VRAM</option>
        <option value="cpu-only">Solo CPU</option>
        <option value="workstation">Workstation 24GB</option>
      </select></label>
      <label>Contesto<input v-model.number="config.context" type="number"
        min="1024" max="131072" step="1024" /></label>
      <p class="muted">Nessun download automatico: usa un modello che hai già
        (GGUF/AWQ). Se è spento, fallback RAG onesto sui risultati.</p>
    </div>

    <div ref="scroller" class="chat-messages">
      <div v-for="(m, i) in messages" :key="i" class="msg" :class="m.role">
        <span class="avatar">{{ m.role === "user" ? "Tu" : "V" }}</span>
        <div class="bubble">
          <img v-if="m.image" :src="m.image" alt="allegato" />
          <p>{{ m.content }}</p>
          <div v-if="m.candidates?.length" class="candidates">
            <button v-for="c in m.candidates" :key="c.id"
                    @click="emit('play-track', c)">
              ▶ {{ c.artist }} — {{ c.title }}
              <small>{{ Math.round((c.match_score || 0) * 100) }}%</small>
            </button>
          </div>
          <small v-if="m.source" class="source">fonte: {{ m.source }}</small>
        </div>
      </div>
      <div v-if="busy" class="msg assistant">
        <span class="avatar">V</span>
        <div class="bubble typing"><span></span><span></span><span></span></div>
      </div>
    </div>

    <div class="suggestions">
      <button v-for="s in suggestions" :key="s" @click="send(s)">{{ s }}</button>
    </div>

    <div v-if="attachment" class="attach-chip">
      {{ attachment.kind === "video" ? "🎬" : "🖼" }} {{ attachment.name }}
      <template v-if="attachment.duration">
        · {{ Math.round(attachment.duration) }}s</template>
      <button @click="attachment = null" aria-label="Rimuovi allegato">✕</button>
    </div>

    <form class="composer" @submit.prevent="send()">
      <button type="button" class="plus" title="Allega immagine o video"
              @click="fileInput?.click()">+</button>
      <input ref="fileInput" type="file" accept="image/*,video/*" hidden
             @change="onFile" />
      <textarea v-model="input" rows="1"
        placeholder="Messaggio a VTool AI… (foto cover → trova il brano)"
        @keydown.enter.exact.prevent="send()"></textarea>
      <button class="send" :disabled="busy" aria-label="Invia">↑</button>
    </form>
    <p class="chat-note">Il modello locale può sbagliare: verifica titoli/link.
      Vision = scena/presenza generica, mai identità.</p>
  </section>
</template>
