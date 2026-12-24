<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";

const emit = defineEmits<{ (e: "toast", text: string): void }>();
const canvas = ref<HTMLCanvasElement | null>(null);
const time = ref(1.2);
const playing = ref(false);
const bloom = ref(1.4);
const chromatic = ref(2);
const rotX = ref(58);
const selected = ref("Sfere glow");
const layers = ref([
  { name: "Sfondo gradiente", kind: "Source · Gradient", color: "#8b5cff", on: true },
  { name: "Pavimento 3D", kind: "Checker · Transform3D rotX", color: "#22d3ee", on: true },
  { name: "Sfere glow", kind: "Circles · Bloom + Chromatic", color: "#ff4d8d", on: true },
  { name: "Barre titolo", kind: "Bars · Mask feather · Opacity KF", color: "#ffd166", on: true },
]);
const nodes = [
  { name: "Gradient", x: 2, y: 8 }, { name: "Checker 3D", x: 2, y: 38 },
  { name: "Circles", x: 2, y: 68 }, { name: "Bloom", x: 34, y: 68 },
  { name: "Chromatic", x: 58, y: 68 }, { name: "Blend Screen", x: 58, y: 38 },
  { name: "Mask", x: 34, y: 8 }, { name: "Grade+Vignette", x: 80, y: 38 },
  { name: "Output PNG", x: 80, y: 72 },
];
const duration = 4;
let raf = 0;
let last = 0;
const playheadPct = computed(() => (time.value / duration) * 100);

function draw() {
  const c = canvas.value;
  if (!c) return;
  const ctx = c.getContext("2d");
  if (!ctx) return;
  const W = c.width, H = c.height, t = time.value;
  const grad = ctx.createLinearGradient(0, 0, W, H);
  grad.addColorStop(0, "#171233"); grad.addColorStop(0.55, "#0b0e1d");
  grad.addColorStop(1, "#03131c");
  ctx.fillStyle = layers.value[0].on ? grad : "#05060d";
  ctx.fillRect(0, 0, W, H);
  if (layers.value[1].on) {
    const horizon = H * (0.78 - rotX.value / 400);
    const cell = 42;
    for (let row = 0; row < 7; row++) {
      const y = horizon + row * row * 2.2 + row * 8;
      const h = 10 + row * 7;
      for (let x = -2; x < W / cell + 2; x++) {
        ctx.fillStyle = (x + row) % 2 ? "rgba(2,90,115,.85)" : "rgba(26,20,72,.9)";
        ctx.fillRect(x * cell + (row % 2) * 12, y, cell - 2, h);
      }
    }
  }
  if (layers.value[2].on) {
    const shift = Math.sin((t / duration) * Math.PI * 2) * 40;
    for (let i = 0; i < 14; i++) {
      const seed = (i * 2654435761) % 1000 / 1000;
      const seed2 = ((i * 40503) % 1000) / 1000;
      const x = seed * W + Math.sin(t * 0.9 + i) * 18 + shift;
      const y = seed2 * H * 0.82 + Math.cos(t * 0.7 + i * 1.3) * 14;
      const r = 12 + (i % 5) * 11;
      for (const [dx, col] of [[-chromatic.value, "rgba(255,60,120,.35)"],
                               [chromatic.value, "rgba(60,220,255,.35)"]] as const) {
        const g = ctx.createRadialGradient(x + dx, y, 0, x + dx, y, r * (1 + bloom.value * 0.55));
        g.addColorStop(0, col); g.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = g;
        ctx.beginPath(); ctx.arc(x + dx, y, r * (1 + bloom.value * 0.55), 0, 7); ctx.fill();
      }
      const g = ctx.createRadialGradient(x, y, 0, x, y, r);
      g.addColorStop(0, "rgba(220,250,255,1)");
      g.addColorStop(0.35, "rgba(80,200,255,.9)");
      g.addColorStop(1, "rgba(0,80,160,0)");
      ctx.fillStyle = g;
      ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fill();
    }
  }
  if (layers.value[3].on) {
    const opacity = Math.min(1, t / 0.8);
    ctx.globalAlpha = opacity;
    const colors = ["#8b5cff", "#22d3ee", "#ff4d8d"];
    colors.forEach((col, i) => {
      ctx.fillStyle = col;
      ctx.fillRect(W * 0.24 + i * W * 0.175, H * 0.13, W * 0.175, 22);
    });
    ctx.globalAlpha = 1;
    ctx.fillStyle = "rgba(255,255,255,.92)";
    ctx.font = "700 25px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("VTOOL COMPOSITE · Rust", W / 2, H * 0.13 + 58);
  }
  const vg = ctx.createRadialGradient(W / 2, H / 2, H * 0.35, W / 2, H / 2, W * 0.72);
  vg.addColorStop(0, "rgba(0,0,0,0)"); vg.addColorStop(1, "rgba(0,0,0,.5)");
  ctx.fillStyle = vg; ctx.fillRect(0, 0, W, H);
}
function loop(ts: number) {
  if (!playing.value) return;
  if (last) time.value = (time.value + (ts - last) / 1000) % duration;
  last = ts;
  raf = requestAnimationFrame(loop);
}
function togglePlay() {
  playing.value = !playing.value;
  last = 0;
  if (playing.value) raf = requestAnimationFrame(loop);
  else cancelAnimationFrame(raf);
}
function exportPng() {
  const c = canvas.value;
  if (!c) return;
  const a = document.createElement("a");
  a.href = c.toDataURL("image/png");
  a.download = `vtool-composite-${time.value.toFixed(2)}s.png`;
  a.click();
  emit("toast", "Frame PNG esportato 🎬 (render Rust: vtool-composite demo)");
}
watch([time, bloom, chromatic, rotX, layers], draw, { deep: true });
onMounted(draw);
onBeforeUnmount(() => cancelAnimationFrame(raf));
</script>

<template>
  <section class="panel composite-shell">
    <div class="panel-head">
      <h2>🎬 Compositing <span class="tag">Rust vtool-composite</span></h2>
      <span class="muted">Nodi · layer · timeline · keyframe · bloom/glow ·
        transform 3D — motore originale MIT, CPU testato, wgpu-ready</span>
    </div>
    <div class="composite-grid">
      <div class="composite-stage">
        <canvas ref="canvas" width="960" height="540"></canvas>
        <div class="transport">
          <button class="cta" @click="togglePlay">{{ playing ? "⏸ Pausa" : "▶ Play" }}</button>
          <input v-model.number="time" type="range" min="0" max="4" step="0.01" />
          <b>{{ time.toFixed(2) }}s / 4.00s · 30fps</b>
          <button class="ghost" @click="exportPng">⬇ Frame PNG</button>
        </div>
        <div class="timeline">
          <div class="playhead" :style="{ left: playheadPct + '%' }"></div>
          <div v-for="layer in layers" :key="layer.name" class="tl-row">
            <span class="tl-name"><i :style="{ background: layer.color }"></i>{{ layer.name }}</span>
            <span class="tl-clip" :style="{ background: layer.color + '55',
                                           borderColor: layer.color }">
              <i class="kf" style="left:4%"></i><i class="kf" style="left:48%"></i>
              <i class="kf" style="left:96%"></i>
            </span>
          </div>
        </div>
      </div>
      <aside class="composite-side">
        <h3>Layer</h3>
        <button v-for="layer in layers" :key="layer.name" class="layer-row"
                :class="{ on: selected === layer.name }"
                @click="selected = layer.name">
          <i :style="{ background: layer.color }"></i>
          <span><strong>{{ layer.name }}</strong><small>{{ layer.kind }}</small></span>
          <input type="checkbox" v-model="layer.on" @click.stop />
        </button>
        <h3>Ispettore · {{ selected }}</h3>
        <label>Bloom intensity {{ bloom.toFixed(1) }}
          <input v-model.number="bloom" type="range" min="0" max="3" step="0.1" /></label>
        <label>Chromatic offset {{ chromatic }}px
          <input v-model.number="chromatic" type="range" min="0" max="10" step="1" /></label>
        <label>Pavimento rotX {{ rotX }}°
          <input v-model.number="rotX" type="range" min="0" max="85" step="1" /></label>
        <p class="muted small">Preview canvas fedele alla scena demo Rust:
          il render autorevole è <code>vtool-composite demo --out frame.png</code>
          (PPM/PNG, profili Windows/Linux/Raspberry/VM/mini/PSP-lite).</p>
      </aside>
    </div>
    <h3>Node graph</h3>
    <div class="node-graph">
      <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
        <path d="M18 16 L34 16 M18 46 L58 46 M18 76 L34 76 M50 76 L58 76
                 M74 76 L80 80 M74 46 L80 46 M50 16 L80 42" />
      </svg>
      <button v-for="node in nodes" :key="node.name" class="node"
              :style="{ left: node.x + '%', top: node.y + '%' }"
              @click="selected = node.name; emit('toast', `Nodo ${node.name} selezionato`)">
        {{ node.name }}<small>● in&nbsp;&nbsp;out ●</small>
      </button>
    </div>
  </section>
</template>
