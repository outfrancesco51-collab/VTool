<script setup lang="ts">
/**
 * VTool — Editor timeline (compositing) originale, singolo file.
 * Preview canvas reale della timeline (pattern B/N deterministici dal nome
 * clip: nessun file media collegato), keyframe, effetti approssimati su
 * canvas, transizioni, mixer demo, export .vtoolproj / OTIO, autosave locale.
 * Nessun codice o asset copiato da altri editor.
 */
import { computed, nextTick, onBeforeUnmount, onMounted, ref, watch } from "vue";

const emit = defineEmits<{ (e: "toast", text: string): void }>();

/* ------------------------------------------------------------------ tipi */
type Easing = "hold" | "linear" | "ease-in" | "ease-out" | "ease-in-out";
interface Keyframe { time: number; value: number; easing: Easing }
interface AnimProp { value: number; keys: Keyframe[] }
type PropName = "opacity" | "positionX" | "positionY" | "scale" | "rotation" | "gainDb" | "pan";
/** Id effetto dal catalogo (stringa: gli EffectSpec "render Rust" e gli
 *  import futuri non devono rompere il modello). */
type EffectKind = string;
interface ClipEffect {
  kind: EffectKind; amount: number; amount2: number; enabled: boolean;
  /** "preview" = approssimato davvero sul canvas; "rust" = solo spec,
   *  la preview lo salta e il render autorevole è il motore Rust. */
  render?: "preview" | "rust";
}
type ClipKind = "media" | "solid" | "title" | "adjustment" | "compound";
type TrackKind = "video" | "audio" | "adjustment" | "title";
type TransitionKind = "dissolve" | "wipe" | "slide" | "zoom" | "dip";

interface Clip {
  id: string; name: string; kind: ClipKind;
  start: number; duration: number; sourceIn: number; speed: number;
  enabled: boolean; linkedId?: string; color: string; text: string; blend: string;
  props: Record<PropName, AnimProp>; effects: ClipEffect[]; children?: Clip[];
}
interface Transition { id: string; kind: TransitionKind; at: number; duration: number }
interface Track {
  id: string; name: string; kind: TrackKind; clips: Clip[]; transitions: Transition[];
  muted: boolean; solo: boolean; locked: boolean; gainDb: number; pan: number;
}
interface Marker { time: number; name: string }
interface Project {
  name: string; fps: number; width: number; height: number;
  tracks: Track[]; markers: Marker[];
}
interface ClipEntry { track: Track; clip: Clip }

/* -------------------------------------------------------------- costanti */
const HEADER_W = 200, RULER_H = 40, ROW_H = 46;
const STORAGE_KEY = "vtool-composite-project-v1";
const HISTORY_CAP = 100;
const PROP_DEFS: { name: PropName; label: string; min: number; max: number; step: number; unit: string }[] = [
  { name: "opacity", label: "Opacità", min: 0, max: 100, step: 1, unit: "%" },
  { name: "positionX", label: "Posizione X", min: -480, max: 480, step: 1, unit: "px" },
  { name: "positionY", label: "Posizione Y", min: -270, max: 270, step: 1, unit: "px" },
  { name: "scale", label: "Scala", min: 10, max: 300, step: 1, unit: "%" },
  { name: "rotation", label: "Rotazione", min: -180, max: 180, step: 0.5, unit: "°" },
  { name: "gainDb", label: "Gain clip", min: -60, max: 12, step: 0.5, unit: "dB" },
  { name: "pan", label: "Pan clip", min: -100, max: 100, step: 1, unit: "" },
];
interface EffectDef {
  kind: string; label: string; labelEn: string; category: string;
  preview: boolean; amountLabel: string; amount2Label?: string; def: number; def2: number;
}
const EFFECT_CATEGORIES = ["Blur/Sharpen", "Color", "Distort", "Generate", "Keying",
  "Matte", "Noise/Grain", "Perspective", "Simulation", "Stylize", "Time",
  "Transition", "Utility"];
/** Catalogo effetti originale in stile AE: preview=true significa che il
 *  canvas lo approssima davvero; preview=false = EffectSpec "render Rust"
 *  (aggiunto alla clip, saltato dalla preview, dichiarato in UI). */
const EFFECT_DEFS: EffectDef[] = [
  { kind: "blur", label: "Sfocatura gaussiana", labelEn: "Gaussian Blur", category: "Blur/Sharpen", preview: true, amountLabel: "Raggio", def: 35, def2: 0 },
  { kind: "directional-blur", label: "Sfocatura direzionale", labelEn: "Directional Blur", category: "Blur/Sharpen", preview: true, amountLabel: "Lunghezza", amount2Label: "Angolo", def: 40, def2: 0 },
  { kind: "sharpen", label: "Nitidezza", labelEn: "Sharpen", category: "Blur/Sharpen", preview: true, amountLabel: "Intensità", def: 45, def2: 0 },
  { kind: "unsharp", label: "Maschera di contrasto", labelEn: "Unsharp Mask", category: "Blur/Sharpen", preview: true, amountLabel: "Quantità", amount2Label: "Raggio", def: 50, def2: 30 },
  { kind: "grade", label: "Grade B/N", labelEn: "Color Grade / Lumetri", category: "Color", preview: true, amountLabel: "Luminosità (50 = neutro)", amount2Label: "Contrasto (50 = neutro)", def: 52, def2: 56 },
  { kind: "curves", label: "Curve", labelEn: "Curves", category: "Color", preview: true, amountLabel: "Contrasto curva S", def: 55, def2: 0 },
  { kind: "levels", label: "Livelli", labelEn: "Levels", category: "Color", preview: true, amountLabel: "Gamma", amount2Label: "Punto nero", def: 50, def2: 20 },
  { kind: "grayscale", label: "Scala di grigi", labelEn: "Black & White", category: "Color", preview: true, amountLabel: "Quantità", def: 100, def2: 0 },
  { kind: "invert", label: "Inverti", labelEn: "Invert", category: "Color", preview: true, amountLabel: "Quantità", def: 100, def2: 0 },
  { kind: "sepia", label: "Seppia", labelEn: "Sepia / Tritone", category: "Color", preview: true, amountLabel: "Quantità", def: 70, def2: 0 },
  { kind: "posterize", label: "Posterizza", labelEn: "Posterize", category: "Color", preview: true, amountLabel: "Livelli (inverso)", def: 60, def2: 0 },
  { kind: "hue-saturation", label: "Tonalità / Saturazione", labelEn: "Hue/Saturation", category: "Color", preview: false, amountLabel: "Saturazione", amount2Label: "Tonalità", def: 50, def2: 50 },
  { kind: "pixelate", label: "Pixelate", labelEn: "Pixelate", category: "Distort", preview: true, amountLabel: "Dimensione blocco", def: 40, def2: 0 },
  { kind: "glitch", label: "Glitch RGB shift", labelEn: "Glitch / RGB Shift", category: "Distort", preview: true, amountLabel: "Intensità", amount2Label: "Fette", def: 55, def2: 50 },
  { kind: "mirror", label: "Specchio", labelEn: "Mirror", category: "Distort", preview: true, amountLabel: "Quantità", def: 100, def2: 0 },
  { kind: "wave-warp", label: "Deformazione onda", labelEn: "Wave Warp", category: "Distort", preview: false, amountLabel: "Altezza onda", amount2Label: "Larghezza onda", def: 40, def2: 50 },
  { kind: "displacement", label: "Mappa di spostamento", labelEn: "Displacement Map", category: "Distort", preview: false, amountLabel: "Spostamento X", amount2Label: "Spostamento Y", def: 30, def2: 30 },
  { kind: "kaleidoscope", label: "Caleidoscopio", labelEn: "Kaleidoscope", category: "Distort", preview: false, amountLabel: "Riflessioni", def: 50, def2: 0 },
  { kind: "fractal-noise", label: "Rumore frattale", labelEn: "Fractal Noise", category: "Generate", preview: true, amountLabel: "Contrasto", amount2Label: "Scala", def: 45, def2: 50 },
  { kind: "lens-flare", label: "Riflesso lente", labelEn: "Lens Flare", category: "Generate", preview: true, amountLabel: "Luminosità", amount2Label: "Posizione X", def: 55, def2: 70 },
  { kind: "grid", label: "Griglia", labelEn: "Grid", category: "Generate", preview: true, amountLabel: "Opacità", amount2Label: "Passo", def: 35, def2: 45 },
  { kind: "ramp", label: "Gradiente", labelEn: "Ramp / Gradient", category: "Generate", preview: true, amountLabel: "Opacità", amount2Label: "Angolo", def: 35, def2: 50 },
  { kind: "lightning", label: "Fulmine", labelEn: "Advanced Lightning", category: "Generate", preview: false, amountLabel: "Energia", def: 50, def2: 0 },
  { kind: "luma-key", label: "Chiave di luminanza", labelEn: "Luma Key", category: "Keying", preview: false, amountLabel: "Soglia", amount2Label: "Morbidezza", def: 50, def2: 20 },
  { kind: "chroma-key", label: "Chiave cromatica", labelEn: "Chroma Key", category: "Keying", preview: false, amountLabel: "Tolleranza", amount2Label: "Morbidezza", def: 40, def2: 20 },
  { kind: "keylight", label: "Keylight", labelEn: "Keylight", category: "Keying", preview: false, amountLabel: "Gain schermo", amount2Label: "Clip nero", def: 50, def2: 20 },
  { kind: "matte-choker", label: "Stringi matte", labelEn: "Matte Choker", category: "Matte", preview: false, amountLabel: "Stringimento", def: 30, def2: 0 },
  { kind: "simple-choker", label: "Choker semplice", labelEn: "Simple Choker", category: "Matte", preview: false, amountLabel: "Stringimento", def: 30, def2: 0 },
  { kind: "track-matte", label: "Matte mobile", labelEn: "Track Matte", category: "Matte", preview: false, amountLabel: "Opacità matte", def: 100, def2: 0 },
  { kind: "grain", label: "Grana pellicola", labelEn: "Film Grain", category: "Noise/Grain", preview: true, amountLabel: "Quantità", def: 30, def2: 0 },
  { kind: "noise", label: "Rumore", labelEn: "Noise", category: "Noise/Grain", preview: true, amountLabel: "Quantità", def: 35, def2: 0 },
  { kind: "dust-scratches", label: "Polvere e graffi", labelEn: "Dust & Scratches", category: "Noise/Grain", preview: true, amountLabel: "Quantità", def: 40, def2: 0 },
  { kind: "vhs", label: "VHS scanline", labelEn: "VHS / Scanlines", category: "Noise/Grain", preview: true, amountLabel: "Intensità", amount2Label: "Tracking", def: 55, def2: 40 },
  { kind: "median", label: "Mediana", labelEn: "Median", category: "Noise/Grain", preview: false, amountLabel: "Raggio", def: 30, def2: 0 },
  { kind: "shadow", label: "Ombra portata", labelEn: "Drop Shadow", category: "Perspective", preview: true, amountLabel: "Intensità", amount2Label: "Offset Y", def: 50, def2: 40 },
  { kind: "corner-pin", label: "Perni angolo", labelEn: "Corner Pin", category: "Perspective", preview: false, amountLabel: "Prospettiva", def: 50, def2: 0 },
  { kind: "bevel", label: "Smusso e rilievo", labelEn: "Bevel & Emboss", category: "Perspective", preview: false, amountLabel: "Profondità", def: 40, def2: 0 },
  { kind: "transform-3d", label: "Trasformazione 3D", labelEn: "3D Transform", category: "Perspective", preview: false, amountLabel: "Rotazione X", amount2Label: "Rotazione Y", def: 50, def2: 50 },
  { kind: "rain-snow", label: "Pioggia / neve", labelEn: "Rain / Snowfall", category: "Simulation", preview: true, amountLabel: "Densità", amount2Label: "Velocità", def: 45, def2: 50 },
  { kind: "particles", label: "Particelle", labelEn: "Particle World", category: "Simulation", preview: false, amountLabel: "Nascite/s", amount2Label: "Gravità", def: 50, def2: 50 },
  { kind: "shatter", label: "Frantumazione", labelEn: "Shatter", category: "Simulation", preview: false, amountLabel: "Forza", def: 50, def2: 0 },
  { kind: "foam", label: "Schiuma / bolle", labelEn: "Foam", category: "Simulation", preview: false, amountLabel: "Densità", def: 45, def2: 0 },
  { kind: "bloom", label: "Bloom", labelEn: "Bloom", category: "Stylize", preview: true, amountLabel: "Intensità", def: 45, def2: 0 },
  { kind: "glow", label: "Bagliore", labelEn: "Glow", category: "Stylize", preview: true, amountLabel: "Raggio", amount2Label: "Soglia", def: 50, def2: 40 },
  { kind: "vignette", label: "Vignettatura", labelEn: "CC Vignette", category: "Stylize", preview: true, amountLabel: "Intensità", def: 40, def2: 0 },
  { kind: "mosaic", label: "Mosaico", labelEn: "Mosaic", category: "Stylize", preview: true, amountLabel: "Blocchi", def: 40, def2: 0 },
  { kind: "chromatic", label: "Aberrazione cromatica", labelEn: "Chromatic Aberration", category: "Stylize", preview: true, amountLabel: "Offset", def: 40, def2: 0 },
  { kind: "find-edges", label: "Trova bordi", labelEn: "Find Edges", category: "Stylize", preview: true, amountLabel: "Intensità", def: 60, def2: 0 },
  { kind: "cartoon", label: "Cartoon", labelEn: "Cartoon", category: "Stylize", preview: false, amountLabel: "Dettaglio", amount2Label: "Soglia", def: 50, def2: 40 },
  { kind: "roughen-edges", label: "Bordi irregolari", labelEn: "Roughen Edges", category: "Stylize", preview: false, amountLabel: "Bordo", amount2Label: "Scala", def: 40, def2: 50 },
  { kind: "echo", label: "Eco / scia", labelEn: "Echo", category: "Time", preview: true, amountLabel: "Intensità scia", amount2Label: "Distanza", def: 45, def2: 45 },
  { kind: "posterize-time", label: "Posterizza tempo", labelEn: "Posterize Time", category: "Time", preview: true, amountLabel: "Frame rate ridotto", def: 55, def2: 0 },
  { kind: "motion-blur", label: "Sfocatura movimento", labelEn: "Motion Blur", category: "Time", preview: true, amountLabel: "Otturatore", def: 45, def2: 0 },
  { kind: "time-remap", label: "Rimappa tempo", labelEn: "Time Remapping", category: "Time", preview: false, amountLabel: "Velocità", def: 50, def2: 0 },
  { kind: "block-dissolve", label: "Dissolvenza a blocchi", labelEn: "Block Dissolve", category: "Transition", preview: true, amountLabel: "Completamento", amount2Label: "Dimensione blocco", def: 35, def2: 45 },
  { kind: "linear-wipe", label: "Tendina lineare", labelEn: "Linear Wipe", category: "Transition", preview: true, amountLabel: "Completamento", amount2Label: "Morbidezza", def: 30, def2: 30 },
  { kind: "iris-wipe", label: "Tendina a iride", labelEn: "Iris Wipe", category: "Transition", preview: true, amountLabel: "Completamento", def: 35, def2: 0 },
  { kind: "venetian-blinds", label: "Persiana", labelEn: "Venetian Blinds", category: "Transition", preview: true, amountLabel: "Completamento", amount2Label: "Larghezza", def: 35, def2: 45 },
  { kind: "transform", label: "Trasformazione", labelEn: "Transform", category: "Utility", preview: true, amountLabel: "Scala extra", amount2Label: "Offset X", def: 50, def2: 50 },
  { kind: "solid-composite", label: "Composito tinta unita", labelEn: "Solid Composite", category: "Utility", preview: true, amountLabel: "Opacità grigio", def: 25, def2: 0 },
  { kind: "cineon", label: "Convertitore Cineon", labelEn: "Cineon Converter", category: "Utility", preview: false, amountLabel: "Gamma", def: 50, def2: 0 },
  { kind: "grow-bounds", label: "Espandi limiti", labelEn: "Grow Bounds", category: "Utility", preview: false, amountLabel: "Pixel", def: 30, def2: 0 },
];
const effectDef = (kind: string): EffectDef | undefined =>
  EFFECT_DEFS.find(d => d.kind === kind);
const PREVIEW_EFFECT_COUNT = EFFECT_DEFS.filter(d => d.preview).length;
const TRANSITION_DEFS: { kind: TransitionKind; label: string }[] = [
  { kind: "dissolve", label: "Dissolvenza" }, { kind: "wipe", label: "Wipe →" },
  { kind: "slide", label: "Slide" }, { kind: "zoom", label: "Zoom" },
  { kind: "dip", label: "Dip to black" },
];
const BLENDS = ["normal", "screen", "multiply", "overlay", "soft-light", "lighten", "darken", "difference"];
const GRAYS = ["#171717", "#262626", "#404040", "#525252", "#737373", "#a3a3a3", "#d4d4d4", "#f5f5f5"];
const ICONS: Record<string, string> = {
  play: "M8 5v14l11-7z", pause: "M7 5h3.5v14H7zM13.5 5H17v14h-3.5z",
  split: "M12 3v18M5 7l7 5-7 5M19 7l-7 5 7 5",
  ripple: "M4 5v14M20 5v14M9 12H4m5 0-2.5-3M9 12l-2.5 3M15 12h5m-5 0 2.5-3M15 12l2.5 3",
  duplicate: "M9 9h11v11H9zM5 15H4V4h11v1",
  trash: "M4 7h16M9 7V4h6v3M6.5 7l1 13h9l1-13M10 11v6M14 11v6",
  plus: "M12 5v14M5 12h14", marker: "M6 21V4h11l-2.5 4L17 12H6",
  transition: "M12 3l7 9-7 9-7-9z",
  precomp: "M4 4h16v16H4zM4 12h16M12 4v8",
  decompose: "M8 4H4v4M16 20h4v-4M4 4l6.5 6.5M20 20l-6.5-6.5",
  magnet: "M6 3v9a6 6 0 0 0 12 0V3M6 3h4v6H6zM14 3h4v6h-4z",
  undo: "M9 14 4 9l5-5M4 9h9.5a6.5 6.5 0 0 1 0 13H10",
  redo: "m15 14 5-5-5-5M20 9h-9.5a6.5 6.5 0 0 0 0 13H14",
  download: "M12 4v11m0 0 5-5m-5 5-5-5M5 20h14",
  upload: "M12 15V4m0 0 5 5m-5-5-5 5M5 20h14",
  film: "M4 5h16v14H4zM4 9.5h16M4 14.5h16M8.5 5v14M15.5 5v14",
  image: "M4 5h16v14H4zM4 16l5-5 4 4 3-3 4 4M9 9h.01",
  unlink: "M9 15l6-6M11 5.5 13 3.5a4 4 0 0 1 5.7 5.7l-2 2M13 18.5l-2 2a4 4 0 0 1-5.7-5.7l2-2",
};

/* ---------------------------------------------------------------- helper */
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const r3 = (v: number) => Math.round(v * 1000) / 1000;
const uid = () => `id-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 9)}`;
const clone = <T,>(v: T): T => JSON.parse(JSON.stringify(v)) as T;
function hash(str: string): number {
  let h = 2166136261;
  for (let i = 0; i < str.length; i++) { h ^= str.charCodeAt(i); h = Math.imul(h, 16777619); }
  return h >>> 0;
}
function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const P = (value: number, keys: Keyframe[] = []): AnimProp => ({ value, keys });
const K = (time: number, value: number, easing: Easing = "linear"): Keyframe => ({ time, value, easing });
function defaultProps(): Record<PropName, AnimProp> {
  return {
    opacity: P(100), positionX: P(0), positionY: P(0), scale: P(100),
    rotation: P(0), gainDb: P(0), pan: P(0),
  };
}
function makeClip(partial: Partial<Clip> & { name: string }): Clip {
  const clip: Clip = {
    id: partial.id ?? uid(), name: partial.name, kind: partial.kind ?? "media",
    start: partial.start ?? 0, duration: Math.max(0.1, partial.duration ?? 3),
    sourceIn: partial.sourceIn ?? 0, speed: partial.speed ?? 1,
    enabled: partial.enabled ?? true, color: partial.color ?? "#525252",
    text: partial.text ?? "", blend: partial.blend ?? "normal",
    props: partial.props ?? defaultProps(), effects: partial.effects ?? [],
  };
  if (partial.linkedId) clip.linkedId = partial.linkedId;
  if (partial.children) clip.children = partial.children;
  return clip;
}
const fx = (kind: EffectKind, amount: number, amount2 = 0): ClipEffect => ({
  kind, amount, amount2, enabled: true,
  render: effectDef(kind)?.preview === false ? "rust" : "preview",
});

function easeValue(easing: Easing, t: number): number {
  switch (easing) {
    case "hold": return 0;
    case "ease-in": return t * t;
    case "ease-out": return 1 - (1 - t) * (1 - t);
    case "ease-in-out": return t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2;
    default: return t;
  }
}
/** Valore di un parametro animato al tempo locale della clip (secondi).
 *  L'easing di una key governa il segmento verso la key successiva. */
function evalProp(prop: AnimProp, localTime: number): number {
  if (!prop.keys.length) return prop.value;
  const keys = [...prop.keys].sort((a, b) => a.time - b.time);
  const first = keys[0]!, last = keys[keys.length - 1]!;
  if (localTime <= first.time) return first.value;
  if (localTime >= last.time) return last.value;
  for (let i = 0; i < keys.length - 1; i++) {
    const a = keys[i]!, b = keys[i + 1]!;
    if (localTime >= a.time && localTime <= b.time) {
      const t = b.time === a.time ? 1 : (localTime - a.time) / (b.time - a.time);
      return a.value + (b.value - a.value) * easeValue(a.easing, t);
    }
  }
  return last.value;
}
function formatTC(seconds: number, fps: number): string {
  const totalFrames = Math.max(0, Math.round(seconds * fps));
  const f = totalFrames % fps;
  const s = Math.floor(totalFrames / fps) % 60;
  const m = Math.floor(totalFrames / (fps * 60)) % 60;
  const h = Math.floor(totalFrames / (fps * 3600));
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${pad(h)}:${pad(m)}:${pad(s)}:${pad(f)}`;
}
const fmtSec = (v: number) => `${v.toFixed(2)}s`;
/** Waveform DEMO deterministica dal nome clip (nessun audio reale). */
function waveBars(clip: Clip, count = 64): number[] {
  const rand = rng(hash(clip.name + clip.id.slice(0, 4)));
  const raw = Array.from({ length: count }, () => 0.15 + rand() * 0.85);
  return raw.map((v, i) => {
    const env = Math.pow(Math.sin((Math.PI * (i + 0.5)) / count), 0.35);
    const smooth = (raw[Math.max(0, i - 1)]! + v * 2 + raw[Math.min(count - 1, i + 1)]!) / 4;
    return clamp(smooth * (0.35 + 0.65 * env), 0.05, 1);
  });
}

/* ---------------------------------------------------------- progetto demo */
function demoProject(): Project {
  const titleProps = defaultProps();
  titleProps.opacity = P(100, [K(0, 0, "ease-out"), K(0.5, 100), K(3.4, 100, "ease-in"), K(4, 0)]);
  titleProps.positionY = P(0, [K(0, 26, "ease-out"), K(0.6, 0)]);
  const title2Props = defaultProps();
  title2Props.opacity = P(100, [K(0, 0, "ease-out"), K(0.4, 100), K(3, 100, "ease-in"), K(3.5, 0)]);
  const solidProps = defaultProps();
  solidProps.opacity = P(18, [K(0, 0, "ease-in-out"), K(0.8, 22), K(1.6, 22, "ease-in-out"), K(2, 0)]);
  solidProps.positionX = P(0, [K(0, -260, "ease-in-out"), K(2, 260)]);
  solidProps.scale = P(55);
  solidProps.rotation = P(-8);
  const aProps = defaultProps();
  aProps.scale = P(100, [K(0, 102, "ease-in-out"), K(4, 114)]);
  const bProps = defaultProps();
  bProps.positionX = P(0, [K(0, -34, "ease-in-out"), K(4, 34)]);
  bProps.scale = P(108);
  const cProps = defaultProps();
  cProps.scale = P(112, [K(0, 112, "ease-out"), K(4, 101)]);
  const musicProps = defaultProps();
  musicProps.gainDb = P(-8, [K(0, -26, "ease-out"), K(1, -8), K(11, -8, "ease-in"), K(12, -32)]);
  const voiceProps = defaultProps();
  voiceProps.gainDb = P(0, [K(0, -14, "ease-out"), K(0.3, 0), K(3.7, 0, "ease-in"), K(4, -14)]);

  return {
    name: "Demo VTool — Montaggio B/N", fps: 25, width: 1920, height: 1080,
    markers: [
      { time: 0, name: "Inizio" }, { time: 4, name: "Taglio 1" },
      { time: 8, name: "Taglio 2" }, { time: 11.5, name: "Finale" },
    ],
    tracks: [
      {
        id: "trk-v3", name: "V3 · Titoli", kind: "title", muted: false, solo: false,
        locked: false, gainDb: 0, pan: 0, transitions: [],
        clips: [
          makeClip({
            id: "demo-title-1", name: "Titolo principale", kind: "title", start: 0.5,
            duration: 4, color: "#f5f5f5", text: "VTOOL\nEditor timeline",
            props: titleProps, effects: [fx("shadow", 55, 45)],
          }),
          makeClip({
            id: "demo-title-2", name: "Titolo finale", kind: "title", start: 8.2,
            duration: 3.5, color: "#d4d4d4", text: "Fine · Export OTIO",
            props: title2Props, effects: [fx("shadow", 45, 35)],
          }),
        ],
      },
      {
        id: "trk-v2", name: "V2 · Adjustment / Overlay", kind: "adjustment",
        muted: false, solo: false, locked: false, gainDb: 0, pan: 0, transitions: [],
        clips: [
          makeClip({
            id: "demo-adj", name: "Adjustment · look B/N", kind: "adjustment",
            start: 0, duration: 12, color: "#262626",
            effects: [fx("grade", 52, 56), fx("vignette", 38), fx("grain", 16)],
          }),
          makeClip({
            id: "demo-solid", name: "Solido · luce overlay", kind: "solid",
            start: 5, duration: 2, color: "#d4d4d4", blend: "screen",
            props: solidProps, effects: [fx("blur", 55)],
          }),
        ],
      },
      {
        id: "trk-v1", name: "V1 · Video", kind: "video", muted: false, solo: false,
        locked: false, gainDb: 0, pan: 0,
        transitions: [
          { id: "demo-tr-1", kind: "dissolve", at: 4, duration: 0.8 },
          { id: "demo-tr-2", kind: "wipe", at: 8, duration: 0.6 },
        ],
        clips: [
          makeClip({
            id: "demo-v1-a", name: "01 · Apertura città", start: 0, duration: 4,
            color: "#404040", props: aProps, effects: [fx("grade", 54, 58)],
          }),
          makeClip({
            id: "demo-v1-b", name: "02 · Dettaglio macchina", start: 4, duration: 4,
            sourceIn: 12.5, color: "#525252", linkedId: "demo-a2-voice",
            props: bProps, effects: [fx("sharpen", 45), fx("bloom", 28)],
          }),
          makeClip({
            id: "demo-v1-c", name: "03 · Chiusura", start: 8, duration: 4,
            sourceIn: 30, color: "#333333", props: cProps,
            effects: [fx("vignette", 30), fx("grain", 12)],
          }),
        ],
      },
      {
        id: "trk-a1", name: "A1 · Musica", kind: "audio", muted: false, solo: false,
        locked: false, gainDb: -3, pan: 0, transitions: [],
        clips: [makeClip({
          id: "demo-a1-music", name: "Musica · tema B/N (demo)", start: 0, duration: 12,
          color: "#2e2e2e", props: musicProps,
        })],
      },
      {
        id: "trk-a2", name: "A2 · Voce", kind: "audio", muted: false, solo: false,
        locked: false, gainDb: 0, pan: 0, transitions: [],
        clips: [makeClip({
          id: "demo-a2-voice", name: "Voce · clip 02 (demo)", start: 4, duration: 4,
          color: "#3d3d3d", linkedId: "demo-v1-b", props: voiceProps,
        })],
      },
    ],
  };
}

/** Normalizza/valida un progetto importato o da autosave. Null se invalido. */
function normalizeProject(raw: unknown): Project | null {
  if (!raw || typeof raw !== "object") return null;
  const root = raw as Record<string, unknown>;
  const tl = (root.timeline && typeof root.timeline === "object"
    ? root.timeline : root) as Record<string, unknown>;
  if (!Array.isArray(tl.tracks) || !tl.tracks.length) return null;
  const num = (v: unknown, fallback: number) =>
    typeof v === "number" && Number.isFinite(v) ? v : fallback;
  const tracks: Track[] = [];
  for (const rt of tl.tracks as Record<string, unknown>[]) {
    if (!rt || typeof rt !== "object") return null;
    const clips: Clip[] = [];
    for (const rc of (Array.isArray(rt.clips) ? rt.clips : []) as Record<string, unknown>[]) {
      if (!rc || typeof rc !== "object") continue;
      const props = defaultProps();
      const rp = (rc.props ?? {}) as Record<string, { value?: unknown; keys?: unknown }>;
      for (const def of PROP_DEFS) {
        const p = rp[def.name];
        if (p && typeof p === "object") {
          props[def.name] = P(num(p.value, props[def.name].value),
            (Array.isArray(p.keys) ? p.keys : [])
              .filter((k): k is Keyframe => !!k && typeof k === "object"
                && typeof (k as Keyframe).time === "number"
                && typeof (k as Keyframe).value === "number")
              .map(k => K(k.time, k.value,
                ["hold", "linear", "ease-in", "ease-out", "ease-in-out"].includes(k.easing)
                  ? k.easing : "linear")));
        }
      }
      clips.push(makeClip({
        id: typeof rc.id === "string" && rc.id ? rc.id : uid(),
        name: typeof rc.name === "string" && rc.name ? rc.name : "Clip",
        kind: (["media", "solid", "title", "adjustment", "compound"].includes(rc.kind as string)
          ? rc.kind : "media") as ClipKind,
        start: Math.max(0, num(rc.start, 0)), duration: Math.max(0.1, num(rc.duration, 3)),
        sourceIn: Math.max(0, num(rc.sourceIn, 0)), speed: clamp(num(rc.speed, 1), 0.1, 8),
        enabled: rc.enabled !== false,
        color: typeof rc.color === "string" ? rc.color : "#525252",
        text: typeof rc.text === "string" ? rc.text : "",
        blend: typeof rc.blend === "string" ? rc.blend : "normal",
        props,
        effects: (Array.isArray(rc.effects) ? rc.effects : [])
          .filter((e): e is ClipEffect => !!e && typeof e === "object"
            && typeof (e as ClipEffect).kind === "string" && !!(e as ClipEffect).kind)
          .map(e => fx(e.kind, clamp(num(e.amount, 50), 0, 100), clamp(num(e.amount2, 0), 0, 100))),
        ...(typeof rc.linkedId === "string" ? { linkedId: rc.linkedId } : {}),
        ...(Array.isArray(rc.children) ? { children: rc.children as Clip[] } : {}),
      }));
      const last = clips[clips.length - 1]!;
      last.effects.forEach((e, i) => {
        const src = (rc.effects as ClipEffect[])[i];
        if (src) {
          e.enabled = src.enabled !== false;
          if (src.render === "rust" || src.render === "preview") e.render = src.render;
        }
      });
    }
    tracks.push({
      id: typeof rt.id === "string" && rt.id ? rt.id : uid(),
      name: typeof rt.name === "string" && rt.name ? rt.name : "Traccia",
      kind: (["video", "audio", "adjustment", "title"].includes(rt.kind as string)
        ? rt.kind : "video") as TrackKind,
      clips,
      transitions: (Array.isArray(rt.transitions) ? rt.transitions : [])
        .filter((t): t is Transition => !!t && typeof t === "object"
          && typeof (t as Transition).at === "number")
        .map(t => ({
          id: typeof t.id === "string" && t.id ? t.id : uid(),
          kind: (TRANSITION_DEFS.some(d => d.kind === t.kind) ? t.kind : "dissolve") as TransitionKind,
          at: Math.max(0, t.at), duration: clamp(num(t.duration, 0.5), 0.1, 4),
        })),
      muted: rt.muted === true, solo: rt.solo === true, locked: rt.locked === true,
      gainDb: clamp(num(rt.gainDb, 0), -60, 12), pan: clamp(num(rt.pan, 0), -100, 100),
    });
  }
  return {
    name: typeof tl.name === "string" && tl.name ? tl.name
      : typeof root.name === "string" && root.name ? root.name : "Progetto VTool",
    fps: clamp(Math.round(num(tl.fps, 25)), 1, 120),
    width: clamp(Math.round(num(tl.width, 1920)), 16, 7680),
    height: clamp(Math.round(num(tl.height, 1080)), 16, 4320),
    tracks,
    markers: (Array.isArray(tl.markers) ? tl.markers : [])
      .filter((m): m is Marker => !!m && typeof m === "object"
        && typeof (m as Marker).time === "number")
      .map(m => ({ time: Math.max(0, m.time), name: typeof m.name === "string" ? m.name : "Marker" }))
      .sort((a, b) => a.time - b.time),
  };
}
function loadInitial(): Project {
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) {
      const parsed = normalizeProject(JSON.parse(saved));
      if (parsed) return parsed;
    }
  } catch { /* autosave illeggibile: si parte dalla demo */ }
  return demoProject();
}

/* ------------------------------------------------------------------ stato */
const project = ref<Project>(loadInitial());
const playhead = ref(1.2);
const playing = ref(false);
const pxPerSec = ref(72);
const snapOn = ref(true);
const selectedIds = ref<string[]>([]);
const selectedTransition = ref<{ trackId: string; transitionId: string } | null>(null);
const selectedKey = ref<{ prop: PropName; time: number } | null>(null);
const snapLine = ref<number | null>(null);
const canvas = ref<HTMLCanvasElement | null>(null);
const fileInput = ref<HTMLInputElement | null>(null);
const tlInner = ref<HTMLElement | null>(null);
const undoStack = ref<string[]>([JSON.stringify(project.value)]);
const redoStack = ref<string[]>([]);

const duration = computed(() => Math.max(1,
  ...project.value.tracks.flatMap(t => t.clips.map(c => c.start + c.duration)), 0));
const viewDuration = computed(() => duration.value + 2);
const contentW = computed(() => Math.ceil(viewDuration.value * pxPerSec.value) + 40);
const audioTracks = computed(() => project.value.tracks.filter(t => t.kind === "audio"));
const clipCount = computed(() =>
  project.value.tracks.reduce((n, t) => n + t.clips.length, 0));
const playheadTC = computed(() => formatTC(playhead.value, project.value.fps));
const durationTC = computed(() => formatTC(duration.value, project.value.fps));

function findEntry(id: string | undefined): ClipEntry | null {
  if (!id) return null;
  for (const track of project.value.tracks) {
    const clip = track.clips.find(c => c.id === id);
    if (clip) return { track, clip };
  }
  return null;
}
const sel = computed<ClipEntry | null>(() =>
  findEntry(selectedIds.value[selectedIds.value.length - 1]));
const selTrans = computed(() => {
  if (!selectedTransition.value) return null;
  const track = project.value.tracks.find(t => t.id === selectedTransition.value!.trackId);
  const transition = track?.transitions.find(t => t.id === selectedTransition.value!.transitionId);
  return track && transition ? { track, transition } : null;
});
const canSplit = computed(() => !!sel.value && !sel.value.track.locked
  && playhead.value > sel.value.clip.start + 0.05
  && playhead.value < sel.value.clip.start + sel.value.clip.duration - 0.05);
const localTime = computed(() => sel.value
  ? clamp(playhead.value - sel.value.clip.start, 0, sel.value.clip.duration) : 0);
const playheadInSel = computed(() => !!sel.value
  && playhead.value >= sel.value.clip.start
  && playhead.value <= sel.value.clip.start + sel.value.clip.duration);
const rulerTicks = computed(() => {
  const step = pxPerSec.value >= 110 ? 0.5 : pxPerSec.value >= 48 ? 1
    : pxPerSec.value >= 28 ? 2 : 5;
  const ticks: { t: number; label: string }[] = [];
  for (let t = 0; t <= viewDuration.value + 0.001; t += step) {
    const m = Math.floor(t / 60), s = Math.floor(t % 60);
    const frac = t % 1 ? ".5" : "";
    ticks.push({ t: r3(t), label: `${m}:${String(s).padStart(2, "0")}${frac}` });
  }
  return ticks;
});

/* ------------------------------------------------------- history / autosave */
/** Snapshot DOPO la mutazione; undo torna allo snapshot precedente. Cap 100. */
function commit() {
  const snap = JSON.stringify(project.value);
  if (undoStack.value[undoStack.value.length - 1] === snap) return;
  undoStack.value.push(snap);
  if (undoStack.value.length > HISTORY_CAP) undoStack.value.shift();
  redoStack.value = [];
}
function restore(snap: string) {
  const parsed = normalizeProject(JSON.parse(snap));
  if (!parsed) return;
  project.value = parsed;
  selectedIds.value = selectedIds.value.filter(id => findEntry(id));
  selectedTransition.value = null;
  selectedKey.value = null;
  playhead.value = clamp(playhead.value, 0, Math.max(0, duration.value - 0.001));
}
function undo() {
  if (undoStack.value.length < 2) return;
  redoStack.value.push(undoStack.value.pop()!);
  restore(undoStack.value[undoStack.value.length - 1]!);
  emit("toast", "Undo");
}
function redo() {
  const snap = redoStack.value.pop();
  if (!snap) return;
  undoStack.value.push(snap);
  restore(snap);
  emit("toast", "Redo");
}
watch(project, () => {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({
      version: 1, name: project.value.name, timeline: project.value,
    }));
  } catch { /* storage non disponibile: l'editor resta usabile */ }
}, { deep: true });
watch(duration, d => {
  if (playhead.value > d) playhead.value = Math.max(0, d - 1 / project.value.fps);
});

/* -------------------------------------------------------------- trasporto */
let raf = 0;
let lastTs = 0;
function tick(ts: number) {
  if (!playing.value) return;
  if (lastTs) {
    playhead.value += (ts - lastTs) / 1000;
    if (playhead.value >= duration.value) playhead.value %= duration.value;
  }
  lastTs = ts;
  raf = requestAnimationFrame(tick);
}
function togglePlay() {
  playing.value = !playing.value;
  lastTs = 0;
  if (playing.value) raf = requestAnimationFrame(tick);
  else cancelAnimationFrame(raf);
}
function seek(t: number) {
  playhead.value = clamp(t, 0, Math.max(0, duration.value - 0.001));
}
function frameStep(frames: number) {
  const fps = project.value.fps;
  seek(Math.round((playhead.value + frames / fps) * fps) / fps);
}
function onScrubInput(e: Event) {
  seek(Number((e.target as HTMLInputElement).value));
}
function setZoom(v: number) { pxPerSec.value = clamp(Math.round(v), 18, 260); }

/* -------------------------------------------------------------- selezione */
function selectClip(id: string, additive: boolean) {
  if (additive) {
    selectedIds.value = selectedIds.value.includes(id)
      ? selectedIds.value.filter(x => x !== id) : [...selectedIds.value, id];
  } else selectedIds.value = [id];
  selectedTransition.value = null;
  selectedKey.value = null;
}
function isSelected(id: string) { return selectedIds.value.includes(id); }
function linkedEntry(clip: Clip): ClipEntry | null { return findEntry(clip.linkedId); }

/* ------------------------------------------------------------------ snap */
function snapTargets(excludeId?: string): number[] {
  const targets = [0, playhead.value, ...project.value.markers.map(m => m.time)];
  for (const track of project.value.tracks)
    for (const clip of track.clips) {
      if (clip.id === excludeId) continue;
      targets.push(clip.start, clip.start + clip.duration);
    }
  return targets;
}
function snapTime(t: number, excludeId?: string): number {
  snapLine.value = null;
  if (!snapOn.value) return t;
  const threshold = 9 / pxPerSec.value;
  let best = t, bestDist = threshold;
  for (const target of snapTargets(excludeId)) {
    const dist = Math.abs(target - t);
    if (dist < bestDist) { bestDist = dist; best = target; }
  }
  if (best !== t) snapLine.value = best;
  return best;
}

/* -------------------------------------------------------- drag timeline */
type Drag =
  | { mode: "scrub" }
  | { mode: "move" | "trim-l" | "trim-r"; clipId: string; startX: number;
      origStart: number; origDuration: number; origSourceIn: number; moved: boolean }
  | { mode: "key"; prop: PropName; laneLeft: number; laneWidth: number; moved: boolean };
let drag: Drag | null = null;

function timeFromClientX(clientX: number): number {
  const rect = tlInner.value?.getBoundingClientRect();
  if (!rect) return playhead.value;
  return (clientX - rect.left - HEADER_W) / pxPerSec.value;
}
function trackFromClientY(clientY: number): Track | null {
  const rect = tlInner.value?.getBoundingClientRect();
  if (!rect) return null;
  const idx = Math.floor((clientY - rect.top - RULER_H) / ROW_H);
  return project.value.tracks[clamp(idx, 0, project.value.tracks.length - 1)] ?? null;
}
function compatible(clip: Clip, track: Track): boolean {
  const clipAudio = findEntry(clip.id)?.track.kind === "audio";
  return clipAudio === (track.kind === "audio");
}
function onRulerPointerDown(e: PointerEvent) {
  if ((e.target as HTMLElement).closest(".marker")) return;
  drag = { mode: "scrub" };
  seek(snapTime(clamp(timeFromClientX(e.clientX), 0, duration.value)));
}
function onLanePointerDown(e: PointerEvent, track: Track) {
  if (e.target !== e.currentTarget) return;
  selectedIds.value = [];
  selectedTransition.value = null;
  seek(snapTime(clamp(timeFromClientX(e.clientX), 0, duration.value)));
  void track;
}
function onClipPointerDown(e: PointerEvent, track: Track, clip: Clip) {
  e.stopPropagation();
  selectClip(clip.id, e.shiftKey);
  if (e.shiftKey) return;
  if (track.locked) { emit("toast", `Traccia "${track.name}" bloccata (Lock attivo)`); return; }
  const handle = (e.target as HTMLElement).closest<HTMLElement>("[data-handle]")?.dataset.handle;
  drag = {
    mode: handle === "l" ? "trim-l" : handle === "r" ? "trim-r" : "move",
    clipId: clip.id, startX: e.clientX, origStart: clip.start,
    origDuration: clip.duration, origSourceIn: clip.sourceIn, moved: false,
  };
}
function onWindowPointerMove(e: PointerEvent) {
  if (!drag) return;
  if (drag.mode === "scrub") {
    seek(snapTime(clamp(timeFromClientX(e.clientX), 0, duration.value)));
    return;
  }
  if (drag.mode === "key") {
    const entry = sel.value;
    if (!entry) return;
    const key = entry.clip.props[drag.prop].keys
      .find(k => Math.abs(k.time - (selectedKey.value?.time ?? -99)) < 0.0001);
    if (!key) return;
    const fps = project.value.fps;
    const t = clamp((e.clientX - drag.laneLeft) / drag.laneWidth, 0, 1) * entry.clip.duration;
    key.time = r3(clamp(Math.round(t * fps) / fps, 0, entry.clip.duration));
    selectedKey.value = { prop: drag.prop, time: key.time };
    drag.moved = true;
    return;
  }
  const entry = findEntry(drag.clipId);
  if (!entry) return;
  const { clip } = entry;
  const dt = (e.clientX - drag.startX) / pxPerSec.value;
  if (Math.abs(e.clientX - drag.startX) > 2) drag.moved = true;
  if (drag.mode === "move") {
    let start = Math.max(0, drag.origStart + dt);
    const snappedStart = snapTime(start, clip.id);
    const snappedEnd = snapTime(start + clip.duration, clip.id) - clip.duration;
    start = Math.abs(snappedStart - start) <= Math.abs(snappedEnd - start)
      ? snappedStart : Math.max(0, snappedEnd);
    clip.start = r3(Math.max(0, start));
    const target = trackFromClientY(e.clientY);
    if (target && target.id !== entry.track.id && !target.locked && compatible(clip, target)) {
      entry.track.clips = entry.track.clips.filter(c => c.id !== clip.id);
      target.clips.push(clip);
      target.clips.sort((a, b) => a.start - b.start);
    }
  } else if (drag.mode === "trim-l") {
    const end = drag.origStart + drag.origDuration;
    const minStart = Math.max(0, drag.origStart - drag.origSourceIn / Math.max(0.1, clip.speed));
    const start = clamp(snapTime(drag.origStart + dt, clip.id), minStart, end - 0.1);
    clip.start = r3(start);
    clip.duration = r3(end - start);
    clip.sourceIn = r3(Math.max(0, drag.origSourceIn + (start - drag.origStart) * clip.speed));
  } else {
    const end = Math.max(drag.origStart + 0.1,
      snapTime(drag.origStart + drag.origDuration + dt, clip.id));
    clip.duration = r3(end - drag.origStart);
  }
}
function onWindowPointerUp() {
  if (drag && drag.mode !== "scrub" && drag.moved) commit();
  drag = null;
  snapLine.value = null;
}

/* ------------------------------------------------------------- operazioni */
function entriesWithLinked(ids: string[]): ClipEntry[] {
  const out: ClipEntry[] = [];
  const seen = new Set<string>();
  for (const id of ids) {
    const entry = findEntry(id);
    if (!entry || seen.has(entry.clip.id)) continue;
    seen.add(entry.clip.id); out.push(entry);
    const linked = linkedEntry(entry.clip);
    if (linked && !seen.has(linked.clip.id)) { seen.add(linked.clip.id); out.push(linked); }
  }
  return out;
}
function guardUnlocked(entries: ClipEntry[]): boolean {
  const locked = entries.find(e => e.track.locked);
  if (locked) {
    emit("toast", `Traccia "${locked.track.name}" bloccata: sbloccala per modificare`);
    return false;
  }
  return true;
}
function removeClip(entry: ClipEntry, cleanTransitions = true) {
  entry.track.clips = entry.track.clips.filter(c => c.id !== entry.clip.id);
  if (cleanTransitions) {
    const { start, duration: dur } = entry.clip;
    entry.track.transitions = entry.track.transitions.filter(t =>
      Math.abs(t.at - start) > 0.01 && Math.abs(t.at - (start + dur)) > 0.01);
  }
}
function deleteSelected(ripple: boolean) {
  if (!selectedIds.value.length) return;
  const entries = entriesWithLinked(selectedIds.value);
  if (!guardUnlocked(entries)) return;
  const names = entries.map(e => e.clip.name).join(", ");
  if (ripple) {
    // dal fondo: rimuovi e chiudi il buco spostando clip/transizioni/marker
    const sorted = [...entries].sort((a, b) => b.clip.start - a.clip.start);
    for (const entry of sorted) {
      const { start, duration: dur } = entry.clip;
      const end = start + dur;
      removeClip(entry, false);
      for (const c of entry.track.clips) if (c.start >= end - 0.001) c.start = r3(c.start - dur);
      entry.track.transitions = entry.track.transitions
        .filter(t => t.at < start - 0.001 || t.at >= end - 0.001)
        .map(t => t.at >= end - 0.001 ? { ...t, at: r3(t.at - dur) } : t);
      // marker globali: fermi, il ripple chiude il buco solo sulla traccia
    }
  } else entries.forEach(e => removeClip(e));
  selectedIds.value = [];
  selectedTransition.value = null;
  commit();
  emit("toast", ripple ? `Ripple delete: ${names} (buco chiuso)` : `Eliminata: ${names}`);
}
function splitOne(entry: ClipEntry, at: number): Clip | null {
  const { track, clip } = entry;
  const offset = at - clip.start;
  if (offset <= 0.05 || offset >= clip.duration - 0.05) return null;
  const right = clone(clip);
  right.id = uid();
  right.start = r3(at);
  right.duration = r3(clip.duration - offset);
  right.sourceIn = r3(clip.sourceIn + offset * clip.speed);
  delete right.linkedId;
  for (const def of PROP_DEFS) {
    const prop = clip.props[def.name];
    if (!prop.keys.length) continue;
    const cutValue = evalProp(prop, offset);
    right.props[def.name].keys = [
      K(0, r3(cutValue)),
      ...prop.keys.filter(k => k.time > offset + 0.0001)
        .map(k => K(r3(k.time - offset), k.value, k.easing)),
    ];
    prop.keys = [...prop.keys.filter(k => k.time < offset - 0.0001), K(r3(offset), r3(cutValue))];
  }
  clip.duration = r3(offset);
  track.clips.push(right);
  track.clips.sort((a, b) => a.start - b.start);
  return right;
}
function splitAtPlayhead() {
  if (!sel.value) { emit("toast", "Seleziona una clip da dividere"); return; }
  if (!canSplit.value) {
    emit("toast", "Il playhead deve stare dentro la clip selezionata per lo split");
    return;
  }
  const entries = entriesWithLinked([sel.value.clip.id])
    .filter(e => playhead.value > e.clip.start + 0.05
      && playhead.value < e.clip.start + e.clip.duration - 0.05);
  if (!guardUnlocked(entries)) return;
  const rights = entries.map(e => splitOne(e, playhead.value)).filter((c): c is Clip => !!c);
  if (rights.length === 2) { // la coppia linkata resta linkata anche a destra
    rights[0]!.linkedId = rights[1]!.id;
    rights[1]!.linkedId = rights[0]!.id;
  }
  if (rights[0]) selectedIds.value = [rights[0].id];
  commit();
  emit("toast", `Split a ${playheadTC.value}${rights.length > 1 ? " (anche clip linkata)" : ""}`);
}
function findSlot(track: Track, from: number, dur: number): number {
  let start = Math.max(0, from);
  for (let guard = 0; guard < 200; guard++) {
    const hit = track.clips.find(c => start < c.start + c.duration - 0.001
      && start + dur > c.start + 0.001);
    if (!hit) return r3(start);
    start = hit.start + hit.duration;
  }
  return r3(start);
}
function duplicateSelected() {
  if (!selectedIds.value.length) return;
  const single = selectedIds.value.length === 1;
  const entries = single ? entriesWithLinked(selectedIds.value)
    : selectedIds.value.map(id => findEntry(id)).filter((e): e is ClipEntry => !!e);
  if (!guardUnlocked(entries)) return;
  const clones: Clip[] = [];
  for (const entry of entries) {
    const copy = clone(entry.clip);
    copy.id = uid();
    delete copy.linkedId;
    copy.name = `${entry.clip.name} copia`;
    copy.start = findSlot(entry.track, entry.clip.start + entry.clip.duration, copy.duration);
    entry.track.clips.push(copy);
    entry.track.clips.sort((a, b) => a.start - b.start);
    clones.push(copy);
  }
  if (single && clones.length === 2) {
    clones[0]!.linkedId = clones[1]!.id;
    clones[1]!.linkedId = clones[0]!.id;
  }
  selectedIds.value = clones.map(c => c.id);
  commit();
  emit("toast", `Duplicata: ${clones.map(c => c.name).join(", ")}`);
}
function addClip(kind: "title" | "solid" | "adjustment") {
  const wanted: TrackKind = kind === "title" ? "title" : "adjustment";
  const track = project.value.tracks.find(t => t.kind === wanted && !t.locked)
    ?? project.value.tracks.find(t => t.kind === "video" && !t.locked);
  if (!track) { emit("toast", "Nessuna traccia libera compatibile (controlla i Lock)"); return; }
  const n = project.value.tracks.flatMap(t => t.clips).filter(c => c.kind === kind).length + 1;
  const dur = kind === "adjustment" ? 4 : 3;
  const clip = makeClip({
    kind, duration: dur, start: findSlot(track, playhead.value, dur),
    name: kind === "title" ? `Titolo ${n}` : kind === "solid" ? `Solido ${n}` : `Adjustment ${n}`,
    color: kind === "title" ? "#f5f5f5" : kind === "solid" ? "#a3a3a3" : "#262626",
    text: kind === "title" ? "Nuovo titolo" : "",
    blend: kind === "solid" ? "screen" : "normal",
    effects: kind === "adjustment" ? [fx("vignette", 35), fx("grain", 15)]
      : kind === "title" ? [fx("shadow", 50, 40)] : [fx("blur", 40)],
  });
  if (kind === "solid") clip.props.opacity = P(35);
  track.clips.push(clip);
  track.clips.sort((a, b) => a.start - b.start);
  selectedIds.value = [clip.id];
  commit();
  emit("toast", `${clip.name} aggiunta su ${track.name} a ${formatTC(clip.start, project.value.fps)}`);
}
function addMarker() {
  const name = `Marker ${project.value.markers.length + 1}`;
  project.value.markers.push({ time: r3(playhead.value), name });
  project.value.markers.sort((a, b) => a.time - b.time);
  commit();
  emit("toast", `${name} a ${playheadTC.value}`);
}
function deleteMarker(marker: Marker) {
  project.value.markers = project.value.markers.filter(m => m !== marker);
  commit();
  emit("toast", `Marker "${marker.name}" eliminato`);
}
function adjacentPairAt(track: Track, at: number): boolean {
  const prev = track.clips.some(c => Math.abs(c.start + c.duration - at) < 0.05);
  const next = track.clips.some(c => Math.abs(c.start - at) < 0.05);
  return prev && next;
}
function addTransition() {
  const track = sel.value?.track
    ?? project.value.tracks.find(t => t.kind === "video");
  if (!track) return;
  if (track.locked) { emit("toast", `Traccia "${track.name}" bloccata`); return; }
  const cuts = track.clips.map(c => c.start + c.duration)
    .filter(at => adjacentPairAt(track, at))
    .sort((a, b) => Math.abs(a - playhead.value) - Math.abs(b - playhead.value));
  const at = sel.value && adjacentPairAt(track, sel.value.clip.start + sel.value.clip.duration)
    ? sel.value.clip.start + sel.value.clip.duration : cuts[0];
  if (at === undefined) {
    emit("toast", "Nessun taglio tra clip adiacenti su questa traccia: avvicina due clip");
    return;
  }
  const existing = track.transitions.find(t => Math.abs(t.at - at) < 0.05);
  if (existing) {
    selectedTransition.value = { trackId: track.id, transitionId: existing.id };
    emit("toast", "Transizione già presente a questo taglio: modificala nel pannello");
    return;
  }
  const transition: Transition = { id: uid(), kind: "dissolve", at: r3(at), duration: 0.6 };
  track.transitions.push(transition);
  selectedTransition.value = { trackId: track.id, transitionId: transition.id };
  commit();
  emit("toast", `Transizione aggiunta a ${formatTC(at, project.value.fps)} su ${track.name}`);
}
function deleteTransition() {
  if (!selTrans.value) return;
  const { track, transition } = selTrans.value;
  track.transitions = track.transitions.filter(t => t.id !== transition.id);
  selectedTransition.value = null;
  commit();
  emit("toast", "Transizione eliminata");
}
function precomp() {
  const entries = selectedIds.value.map(id => findEntry(id))
    .filter((e): e is ClipEntry => !!e);
  if (!entries.length) { emit("toast", "Seleziona una o più clip (Shift+click) da precomporre"); return; }
  if (!guardUnlocked(entries)) return;
  if (entries.length === 1) {
    const { clip } = entries[0]!;
    if (clip.kind === "compound") { emit("toast", "È già una compound: usa Scomponi per aprirla"); return; }
    const child = clone(clip);
    child.start = 0;
    delete child.linkedId;
    clip.children = [child];
    clip.kind = "compound";
    if (!clip.name.startsWith("Precomp")) clip.name = `Precomp · ${clip.name}`;
    delete clip.linkedId;
    commit();
    emit("toast", `Precomp creata: ${clip.name} (children salvati nel progetto)`);
    return;
  }
  const track = entries[0]!.track;
  if (entries.some(e => e.track.id !== track.id)) {
    emit("toast", "Precomp multipla: seleziona clip della stessa traccia (Shift+click)");
    return;
  }
  const start = Math.min(...entries.map(e => e.clip.start));
  const end = Math.max(...entries.map(e => e.clip.start + e.clip.duration));
  const children = entries.map(e => {
    const child = clone(e.clip);
    child.start = r3(child.start - start);
    delete child.linkedId;
    return child;
  }).sort((a, b) => a.start - b.start);
  entries.forEach(e => removeClip(e, false));
  const compound = makeClip({
    kind: "compound", start: r3(start), duration: r3(end - start), color: "#737373",
    name: `Precomp · ${children[0]!.name} +${children.length - 1}`, children,
  });
  track.clips.push(compound);
  track.clips.sort((a, b) => a.start - b.start);
  selectedIds.value = [compound.id];
  commit();
  emit("toast", `Precomp creata da ${children.length} clip (base: niente timeline nidificata editabile)`);
}
function decompose() {
  const entry = sel.value;
  if (!entry || entry.clip.kind !== "compound" || !entry.clip.children?.length) {
    emit("toast", "Seleziona una clip compound da scomporre");
    return;
  }
  if (!guardUnlocked([entry])) return;
  const children = entry.clip.children.map(child => {
    const restored = clone(child);
    restored.start = r3(entry.clip.start + child.start);
    return restored;
  });
  removeClip(entry, false);
  entry.track.clips.push(...children);
  entry.track.clips.sort((a, b) => a.start - b.start);
  selectedIds.value = children.map(c => c.id);
  commit();
  emit("toast", `Scomposta in ${children.length} clip originali`);
}
function unlinkSelected() {
  const entry = sel.value;
  if (!entry?.clip.linkedId) return;
  const linked = linkedEntry(entry.clip);
  delete entry.clip.linkedId;
  if (linked) delete linked.clip.linkedId;
  commit();
  emit("toast", "Clip scollegate");
}
function toggleTrack(track: Track, field: "muted" | "solo" | "locked") {
  track[field] = !track[field];
  commit();
}
function resetDemo() {
  project.value = demoProject();
  selectedIds.value = ["demo-v1-b"];
  selectedTransition.value = null;
  seek(1.2);
  commit();
  emit("toast", "Progetto demo ripristinato (Undo per tornare indietro)");
}

/* ------------------------------------------- proprietà / keyframe / effetti */
function propValue(clip: Clip, name: PropName): number {
  return r3(evalProp(clip.props[name], clamp(playhead.value - clip.start, 0, clip.duration)));
}
function setProp(clip: Clip, name: PropName, value: number) {
  const def = PROP_DEFS.find(d => d.name === name)!;
  const v = clamp(value, def.min, def.max);
  const prop = clip.props[name];
  if (prop.keys.length) {
    const t = r3(clamp(playhead.value - clip.start, 0, clip.duration));
    const existing = prop.keys.find(k => Math.abs(k.time - t) < 0.5 / project.value.fps);
    if (existing) { existing.value = v; selectedKey.value = { prop: name, time: existing.time }; }
    else {
      prop.keys.push(K(t, v));
      prop.keys.sort((a, b) => a.time - b.time);
      selectedKey.value = { prop: name, time: t };
    }
  } else prop.value = v;
}
function onPropInput(e: Event, clip: Clip, name: PropName) {
  setProp(clip, name, Number((e.target as HTMLInputElement).value));
}
function hasKeyAtPlayhead(clip: Clip, name: PropName): boolean {
  const t = clamp(playhead.value - clip.start, 0, clip.duration);
  return clip.props[name].keys.some(k => Math.abs(k.time - t) < 0.5 / project.value.fps);
}
function toggleKey(clip: Clip, name: PropName) {
  const prop = clip.props[name];
  const t = r3(clamp(playhead.value - clip.start, 0, clip.duration));
  const idx = prop.keys.findIndex(k => Math.abs(k.time - t) < 0.5 / project.value.fps);
  if (idx >= 0) {
    prop.keys.splice(idx, 1);
    if (selectedKey.value?.prop === name) selectedKey.value = null;
    emit("toast", `Keyframe ${name} rimosso a ${fmtSec(t)} locale`);
  } else {
    prop.keys.push(K(t, r3(evalProp(prop, t))));
    prop.keys.sort((a, b) => a.time - b.time);
    selectedKey.value = { prop: name, time: t };
    emit("toast", `Keyframe ${name} aggiunto a ${fmtSec(t)} locale`);
  }
  commit();
}
const keyedProps = computed(() => sel.value
  ? PROP_DEFS.filter(d => sel.value!.clip.props[d.name].keys.length) : []);
const selKey = computed(() => {
  if (!sel.value || !selectedKey.value) return null;
  const key = sel.value.clip.props[selectedKey.value.prop].keys
    .find(k => Math.abs(k.time - selectedKey.value!.time) < 0.0001);
  return key ? { prop: selectedKey.value.prop, key } : null;
});
function onKeyPointerDown(e: PointerEvent, prop: PropName, key: Keyframe) {
  e.stopPropagation();
  selectedKey.value = { prop, time: key.time };
  const lane = (e.currentTarget as HTMLElement).closest(".kf-lane");
  const rect = lane?.getBoundingClientRect();
  if (rect) drag = { mode: "key", prop, laneLeft: rect.left, laneWidth: rect.width, moved: false };
}
function onKfLanePointerDown(e: PointerEvent) {
  if (!sel.value || e.target !== e.currentTarget) return;
  const rect = (e.currentTarget as HTMLElement).getBoundingClientRect();
  const ratio = clamp((e.clientX - rect.left) / rect.width, 0, 1);
  seek(sel.value.clip.start + ratio * sel.value.clip.duration);
}
function deleteSelKey() {
  if (!sel.value || !selKey.value) return;
  const prop = sel.value.clip.props[selKey.value.prop];
  prop.keys = prop.keys.filter(k => k !== selKey.value!.key);
  selectedKey.value = null;
  commit();
  emit("toast", "Keyframe eliminato");
}
function clampClipFields(clip: Clip) {
  clip.start = r3(Math.max(0, clip.start || 0));
  clip.duration = r3(clamp(clip.duration || 0.1, 0.1, 3600));
  clip.sourceIn = r3(Math.max(0, clip.sourceIn || 0));
  clip.speed = clamp(clip.speed || 1, 0.1, 8);
  commit();
}

/* catalogo effetti ricercabile + preset one-click */
const effectSearch = ref("");
const effectCategory = ref("Tutte");
const filteredCatalog = computed(() => {
  const q = effectSearch.value.trim().toLowerCase();
  return EFFECT_DEFS.filter(d =>
    (effectCategory.value === "Tutte" || d.category === effectCategory.value)
    && (!q || `${d.label} ${d.labelEn} ${d.kind} ${d.category}`.toLowerCase().includes(q)));
});
function addEffectFromCatalog(def: EffectDef) {
  if (!sel.value) { emit("toast", "Seleziona prima una clip a cui aggiungere l'effetto"); return; }
  if (sel.value.track.locked) { emit("toast", "Traccia bloccata: sbloccala per aggiungere effetti"); return; }
  sel.value.clip.effects.push(fx(def.kind, def.def, def.def2));
  commit();
  emit("toast", def.preview
    ? `Effetto "${def.label}" aggiunto (preview canvas)`
    : `Effetto "${def.label}" aggiunto come EffectSpec render Rust: la preview lo salta`);
}
function moveEffect(clip: Clip, index: number, dir: -1 | 1) {
  const target = index + dir;
  if (target < 0 || target >= clip.effects.length) return;
  const [item] = clip.effects.splice(index, 1);
  clip.effects.splice(target, 0, item!);
  commit();
}
function removeEffect(clip: Clip, index: number) {
  const [removed] = clip.effects.splice(index, 1);
  commit();
  emit("toast", `Effetto "${effectDef(removed!.kind)?.label ?? removed!.kind}" rimosso`);
}
interface Preset { name: string; note: string; effects: [string, number, number][] }
const PRESETS: Preset[] = [
  { name: "Glow cinema", note: "bloom + glow + vignette + grade",
    effects: [["bloom", 48, 0], ["glow", 42, 35], ["vignette", 36, 0], ["grade", 54, 58]] },
  { name: "Anime cel B/N", note: "posterize + bordi + contrasto",
    effects: [["grayscale", 100, 0], ["posterize", 72, 0], ["find-edges", 38, 0], ["sharpen", 55, 0], ["grade", 48, 72]] },
  { name: "VHS", note: "scanline + tracking + rumore",
    effects: [["vhs", 65, 50], ["chromatic", 45, 0], ["noise", 32, 0], ["grade", 46, 44]] },
  { name: "Glitch", note: "RGB shift + fette + mosaico",
    effects: [["glitch", 72, 60], ["chromatic", 60, 0], ["mosaic", 28, 0]] },
  { name: "Film grain 35mm", note: "grana + polvere + vignette",
    effects: [["grain", 58, 0], ["dust-scratches", 38, 0], ["vignette", 32, 0], ["grade", 50, 54]] },
  { name: "Noir contrasto", note: "neri profondi + vignette forte",
    effects: [["grayscale", 100, 0], ["grade", 40, 80], ["curves", 72, 0], ["vignette", 58, 0], ["sharpen", 35, 0]] },
  { name: "Dream blur", note: "sfocatura morbida + alone",
    effects: [["blur", 34, 0], ["bloom", 58, 0], ["glow", 45, 30], ["grade", 58, 42]] },
];
function applyPreset(preset: Preset) {
  if (!sel.value) { emit("toast", "Seleziona una clip per applicare il preset"); return; }
  if (sel.value.track.locked) { emit("toast", "Traccia bloccata: sbloccala per applicare preset"); return; }
  sel.value.clip.effects = preset.effects.map(([kind, a, a2]) => fx(kind, a, a2));
  commit();
  emit("toast", `Preset "${preset.name}" applicato a "${sel.value.clip.name}" (${preset.effects.length} effetti, sostituisce gli attuali)`);
}

/* ------------------------------------------------------------------ mixer */
/** Livello meter DEMO: dalla waveform deterministica + gain, nessun audio reale. */
function meterLevel(track: Track): number {
  if (!playing.value || track.muted) return 0;
  const anySolo = audioTracks.value.some(t => t.solo);
  if (anySolo && !track.solo) return 0;
  const clip = track.clips.find(c => c.enabled
    && playhead.value >= c.start && playhead.value < c.start + c.duration);
  if (!clip) return 0;
  const bars = waveBars(clip, 96);
  const idx = Math.floor(((playhead.value - clip.start) / clip.duration) * bars.length);
  const local = clamp(playhead.value - clip.start, 0, clip.duration);
  const gainDb = track.gainDb + evalProp(clip.props.gainDb, local);
  return clamp((bars[clamp(idx, 0, bars.length - 1)] ?? 0) * Math.pow(10, gainDb / 20), 0, 1);
}
function meterDb(track: Track): string {
  const level = meterLevel(track);
  return level > 0.001 ? `${Math.round(20 * Math.log10(level))} dB` : "-∞ dB";
}
function panLabel(pan: number): string {
  return pan === 0 ? "C" : pan < 0 ? `L${Math.abs(pan)}` : `R${pan}`;
}

/* ---------------------------------------------------------- preview canvas */
const BLEND_MAP: Record<string, GlobalCompositeOperation> = {
  normal: "source-over", screen: "screen", multiply: "multiply", overlay: "overlay",
  "soft-light": "soft-light", lighten: "lighten", darken: "darken", difference: "difference",
};
const gray = (v: number) => {
  const n = clamp(Math.round(v), 0, 255);
  return `rgb(${n},${n},${n})`;
};
function activeEffects(clip: Clip): ClipEffect[] {
  return clip.effects.filter(e => e.enabled && e.render !== "rust"
    && effectDef(e.kind)?.preview !== false);
}
function fxOf(clip: Clip, kind: string): ClipEffect | undefined {
  return activeEffects(clip).find(e => e.kind === kind);
}
function buildFilter(clip: Clip): string {
  const parts: string[] = [];
  const blurPx = Math.max(
    (fxOf(clip, "blur")?.amount ?? 0) / 100 * 14,
    (fxOf(clip, "directional-blur")?.amount ?? 0) / 100 * 10,
    (fxOf(clip, "motion-blur")?.amount ?? 0) / 100 * 8);
  if (blurPx > 0.1) parts.push(`blur(${blurPx.toFixed(1)}px)`);
  const grade = fxOf(clip, "grade");
  if (grade) parts.push(`brightness(${(grade.amount / 50).toFixed(2)})`,
    `contrast(${(grade.amount2 / 50).toFixed(2)})`, "saturate(0)");
  const curves = fxOf(clip, "curves");
  if (curves) parts.push(`contrast(${(1 + (curves.amount - 50) / 90).toFixed(2)})`);
  const levels = fxOf(clip, "levels");
  if (levels) parts.push(`brightness(${(0.7 + levels.amount / 100 * 0.6).toFixed(2)})`,
    `contrast(${(1 + levels.amount2 / 250).toFixed(2)})`);
  const sharpen = Math.max(fxOf(clip, "sharpen")?.amount ?? 0, fxOf(clip, "unsharp")?.amount ?? 0);
  if (sharpen) parts.push(`contrast(${(1 + sharpen / 220).toFixed(2)})`);
  const posterize = fxOf(clip, "posterize");
  if (posterize) parts.push(`contrast(${(1 + posterize.amount / 110).toFixed(2)})`, "saturate(0)");
  const edges = fxOf(clip, "find-edges");
  if (edges) parts.push("grayscale(1)", `invert(${(edges.amount / 160).toFixed(2)})`,
    `contrast(${(1 + edges.amount / 90).toFixed(2)})`);
  const glowAmt = Math.max(fxOf(clip, "bloom")?.amount ?? 0, fxOf(clip, "glow")?.amount ?? 0);
  if (glowAmt) parts.push(`brightness(${(1 + glowAmt / 320).toFixed(2)})`);
  const gs = fxOf(clip, "grayscale");
  if (gs) parts.push(`grayscale(${(gs.amount / 100).toFixed(2)})`);
  const sepia = fxOf(clip, "sepia");
  if (sepia) parts.push(`sepia(${(sepia.amount / 100).toFixed(2)})`);
  const invert = fxOf(clip, "invert");
  if (invert && clip.kind !== "adjustment") parts.push(`invert(${(invert.amount / 100).toFixed(2)})`);
  if (fxOf(clip, "vhs")) parts.push("contrast(0.96)", "brightness(1.04)", "saturate(0.25)");
  return parts.length ? parts.join(" ") : "none";
}

/** Contenuto clip in coordinate locali centrate. I media sono pattern B/N
 *  deterministici dal nome (nessun file collegato), animati dal source time. */
function paintClip(ctx: CanvasRenderingContext2D, clip: Clip, W: number, H: number,
                   sourceTime: number, selected: boolean) {
  const rand = rng(hash(clip.name));
  if (clip.kind === "solid") {
    ctx.fillStyle = clip.color;
    ctx.fillRect(-W / 2, -H / 2, W, H);
    ctx.strokeStyle = "rgba(0,0,0,.18)";
    ctx.lineWidth = 1;
    for (let x = -W / 2 - H; x < W / 2; x += 46) {
      ctx.beginPath(); ctx.moveTo(x, H / 2); ctx.lineTo(x + H, -H / 2); ctx.stroke();
    }
    return;
  }
  if (clip.kind === "title") {
    // Gerarchia vera: prima riga grande, sottotitolo piccolo, regola tra
    // le due, piastra scura dietro: leggibile sopra skyline/sole, mai
    // righe sovrapposte o stesso peso che si accavallano.
    const lines = (clip.text || clip.name).split("\n").filter(l => l.trim());
    const ink = clip.color === "#171717" ? "#f5f5f5" : clip.color;
    const head = lines[0] || clip.name;
    const sub = lines.slice(1).join(" · ");
    const headSize = clamp(820 / Math.max(4, head.length * 0.62), 30, 58);
    const subSize = clamp(headSize * 0.52, 17, 30);
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = `800 ${headSize}px Inter, system-ui, sans-serif`;
    const headW = ctx.measureText(head).width;
    ctx.font = `600 ${subSize}px Inter, system-ui, sans-serif`;
    const subW = sub ? ctx.measureText(sub).width : 0;
    const plateW = Math.min(W - 64, Math.max(headW, subW) + 72);
    const plateH = sub ? headSize + subSize + 58 : headSize + 44;
    ctx.fillStyle = "rgba(0,0,0,.58)";
    ctx.beginPath();
    ctx.roundRect(-plateW / 2, -plateH / 2, plateW, plateH, 10);
    ctx.fill();
    ctx.strokeStyle = "rgba(255,255,255,.28)";
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.fillStyle = ink;
    ctx.font = `800 ${headSize}px Inter, system-ui, sans-serif`;
    ctx.fillText(head, 0, sub ? -plateH / 2 + 26 + headSize / 2 : 0);
    if (sub) {
      const ruleY = -plateH / 2 + 26 + headSize + 13;
      ctx.fillRect(-44, ruleY, 88, 3);
      ctx.font = `600 ${subSize}px Inter, system-ui, sans-serif`;
      ctx.fillText(sub, 0, ruleY + 16 + subSize / 2);
    }
    return;
  }
  if (clip.kind === "adjustment") {
    if (selected) {
      ctx.strokeStyle = "rgba(255,255,255,.65)";
      ctx.setLineDash([8, 6]);
      ctx.lineWidth = 1.5;
      ctx.strokeRect(-W / 2 + 8, -H / 2 + 8, W - 16, H - 16);
      ctx.setLineDash([]);
      ctx.fillStyle = "rgba(255,255,255,.8)";
      ctx.font = "600 13px ui-monospace, monospace";
      ctx.textAlign = "left";
      ctx.fillText(`ADJUSTMENT · ${clip.name}`, -W / 2 + 18, -H / 2 + 30);
    }
    return;
  }
  // media / compound: scena demo B/N deterministica
  const base = 26 + rand() * 42;
  const sky = ctx.createLinearGradient(0, -H / 2, 0, H / 2);
  sky.addColorStop(0, gray(base + 74));
  sky.addColorStop(0.55, gray(base + 26));
  sky.addColorStop(1, gray(base - 12));
  ctx.fillStyle = sky;
  ctx.fillRect(-W / 2, -H / 2, W, H);
  const sunX = -W / 2 + 150 + rand() * (W - 300) + Math.sin(sourceTime * 0.35) * 18;
  const sunY = -H / 2 + 74 + rand() * 56;
  const sunR = 20 + rand() * 14;
  ctx.fillStyle = gray(238);
  ctx.beginPath(); ctx.arc(sunX, sunY, sunR, 0, 7); ctx.fill();
  // skyline / forme dal seed del nome, deriva lenta col source time
  const drift = (sourceTime * 14) % 90;
  let x = -W / 2 - 90 + drift * 0; // drift usato nelle finestre, skyline stabile
  void drift;
  while (x < W / 2) {
    const bw = 46 + rand() * 92;
    const bh = 90 + rand() * 230;
    ctx.fillStyle = gray(base - 6 + rand() * 30);
    ctx.fillRect(x, H / 2 - bh, bw, bh);
    ctx.fillStyle = "rgba(255,255,255,.5)";
    for (let wy = H / 2 - bh + 16; wy < H / 2 - 18; wy += 26)
      for (let wx = x + 10; wx < x + bw - 12; wx += 22)
        if (rand() > 0.72) ctx.fillRect(wx, wy, 6, 9);
    x += bw + 6 + rand() * 22;
  }
  ctx.fillStyle = "rgba(0,0,0,.55)";
  ctx.fillRect(-W / 2, H / 2 - 44, W, 44);
  ctx.fillStyle = "rgba(255,255,255,.92)";
  ctx.font = "600 15px ui-monospace, monospace";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(clip.name, -W / 2 + 18, H / 2 - 22);
  ctx.textAlign = "right";
  ctx.fillText(`SRC ${formatTC(sourceTime, project.value.fps)}`, W / 2 - 18, H / 2 - 22);
  if (clip.kind === "compound") {
    ctx.strokeStyle = "rgba(255,255,255,.8)";
    ctx.setLineDash([10, 7]);
    ctx.lineWidth = 2;
    ctx.strokeRect(-W / 2 + 10, -H / 2 + 10, W - 20, H - 20);
    ctx.setLineDash([]);
    ctx.fillStyle = "rgba(0,0,0,.65)";
    ctx.fillRect(-W / 2 + 18, -H / 2 + 18, 118, 26);
    ctx.fillStyle = "#fff";
    ctx.font = "700 14px ui-monospace, monospace";
    ctx.textAlign = "center";
    ctx.fillText("PRECOMP", -W / 2 + 77, -H / 2 + 32);
    ctx.font = "500 14px Inter, system-ui, sans-serif";
    (clip.children ?? []).slice(0, 5).forEach((child, i) =>
      ctx.fillText(`· ${child.name}`, 0, -44 + i * 24));
  }
}

/** Overlay effetti (coordinate locali centrate): vignette, grain, VHS, ecc. */
function overlayEffects(ctx: CanvasRenderingContext2D, clip: Clip, W: number, H: number,
                        t: number, frame: number) {
  for (const effect of activeEffects(clip)) {
    const a = effect.amount / 100;
    const rand = rng(hash(clip.name + effect.kind) + frame * 7919);
    switch (effect.kind) {
      case "vignette": {
        const vg = ctx.createRadialGradient(0, 0, H * 0.34, 0, 0, W * 0.72);
        vg.addColorStop(0, "rgba(0,0,0,0)");
        vg.addColorStop(1, `rgba(0,0,0,${(a * 0.88).toFixed(2)})`);
        ctx.fillStyle = vg;
        ctx.fillRect(-W / 2, -H / 2, W, H);
        break;
      }
      case "grain": case "noise": {
        const count = Math.round(a * (effect.kind === "noise" ? 1500 : 800));
        for (let i = 0; i < count; i++) {
          const v = rand() > 0.5 ? 255 : 0;
          ctx.fillStyle = `rgba(${v},${v},${v},${(0.05 + rand() * 0.22).toFixed(2)})`;
          ctx.fillRect(-W / 2 + rand() * W, -H / 2 + rand() * H, 1.6, 1.6);
        }
        break;
      }
      case "dust-scratches": {
        ctx.fillStyle = `rgba(255,255,255,${(a * 0.5).toFixed(2)})`;
        for (let i = 0; i < a * 26; i++)
          ctx.fillRect(-W / 2 + rand() * W, -H / 2 + rand() * H, 2, 2);
        ctx.strokeStyle = `rgba(255,255,255,${(a * 0.35).toFixed(2)})`;
        for (let i = 0; i < a * 7; i++) {
          const sx = -W / 2 + rand() * W;
          ctx.beginPath(); ctx.moveTo(sx, -H / 2 + rand() * 90);
          ctx.lineTo(sx + (rand() - 0.5) * 8, H / 2 - rand() * 90); ctx.stroke();
        }
        break;
      }
      case "fractal-noise": {
        for (let i = 0; i < 26; i++) {
          const bx = -W / 2 + rand() * W, by = -H / 2 + rand() * H;
          const br = 40 + rand() * (60 + effect.amount2 * 2.2);
          const g = ctx.createRadialGradient(bx, by, 0, bx, by, br);
          const v = rand() > 0.5 ? 255 : 0;
          g.addColorStop(0, `rgba(${v},${v},${v},${(a * 0.16).toFixed(2)})`);
          g.addColorStop(1, `rgba(${v},${v},${v},0)`);
          ctx.fillStyle = g;
          ctx.beginPath(); ctx.arc(bx, by, br, 0, 7); ctx.fill();
        }
        break;
      }
      case "lens-flare": {
        const fxX = -W / 2 + (effect.amount2 / 100) * W;
        const fxY = -H / 2 + H * 0.3;
        const core = ctx.createRadialGradient(fxX, fxY, 0, fxX, fxY, 130);
        core.addColorStop(0, `rgba(255,255,255,${(a * 0.9).toFixed(2)})`);
        core.addColorStop(1, "rgba(255,255,255,0)");
        ctx.fillStyle = core;
        ctx.beginPath(); ctx.arc(fxX, fxY, 130, 0, 7); ctx.fill();
        ctx.strokeStyle = `rgba(255,255,255,${(a * 0.4).toFixed(2)})`;
        for (let i = 1; i <= 4; i++) {
          const cx = fxX + (0 - fxX) * i * 0.34, cy = fxY + (0 - fxY) * i * 0.34;
          ctx.beginPath(); ctx.arc(cx, cy, 16 + i * 15, 0, 7); ctx.stroke();
        }
        break;
      }
      case "grid": {
        const step = 24 + effect.amount2 * 1.1;
        ctx.strokeStyle = `rgba(255,255,255,${(a * 0.55).toFixed(2)})`;
        ctx.lineWidth = 1;
        for (let gx = -W / 2; gx <= W / 2; gx += step) {
          ctx.beginPath(); ctx.moveTo(gx, -H / 2); ctx.lineTo(gx, H / 2); ctx.stroke();
        }
        for (let gy = -H / 2; gy <= H / 2; gy += step) {
          ctx.beginPath(); ctx.moveTo(-W / 2, gy); ctx.lineTo(W / 2, gy); ctx.stroke();
        }
        break;
      }
      case "ramp": {
        const ang = (effect.amount2 / 100) * Math.PI;
        const g = ctx.createLinearGradient(
          -Math.cos(ang) * W / 2, -Math.sin(ang) * H / 2,
          Math.cos(ang) * W / 2, Math.sin(ang) * H / 2);
        g.addColorStop(0, `rgba(255,255,255,${(a * 0.5).toFixed(2)})`);
        g.addColorStop(1, `rgba(0,0,0,${(a * 0.5).toFixed(2)})`);
        ctx.fillStyle = g;
        ctx.fillRect(-W / 2, -H / 2, W, H);
        break;
      }
      case "rain-snow": {
        ctx.strokeStyle = `rgba(255,255,255,${(0.25 + a * 0.55).toFixed(2)})`;
        ctx.lineWidth = 1.4;
        const speed = 60 + effect.amount2 * 2.4;
        for (let i = 0; i < a * 220; i++) {
          const px = -W / 2 + rand() * W;
          const py = -H / 2 + ((rand() * H + t * speed) % H);
          ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px - 3, py + 11); ctx.stroke();
        }
        break;
      }
      case "pixelate": case "mosaic": {
        const cell = 5 + a * 30;
        for (let py = -H / 2; py < H / 2; py += cell)
          for (let px = -W / 2; px < W / 2; px += cell) {
            const v = Math.floor(rand() * 200) + 30;
            ctx.fillStyle = `rgba(${v},${v},${v},0.20)`;
            ctx.fillRect(px, py, cell - 1, cell - 1);
          }
        break;
      }
      case "block-dissolve": {
        const cell = 18 + effect.amount2 * 0.9;
        ctx.fillStyle = "rgba(0,0,0,.94)";
        for (let py = -H / 2; py < H / 2; py += cell)
          for (let px = -W / 2; px < W / 2; px += cell)
            if (rand() < a) ctx.fillRect(px, py, cell, cell);
        break;
      }
      case "linear-wipe": {
        const soft = Math.max(2, effect.amount2 * 2.4);
        const edge = -W / 2 + a * (W + soft);
        const g = ctx.createLinearGradient(edge - soft, 0, edge, 0);
        g.addColorStop(0, "rgba(0,0,0,.96)");
        g.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = g;
        ctx.fillRect(-W / 2, -H / 2, Math.max(0, edge + W / 2), H);
        break;
      }
      case "iris-wipe": {
        const radius = Math.max(24, (1 - a) * W * 0.78);
        ctx.beginPath();
        ctx.rect(-W / 2, -H / 2, W, H);
        ctx.arc(0, 0, radius, 0, 7, true);
        ctx.fillStyle = "rgba(0,0,0,.96)";
        ctx.fill("evenodd");
        break;
      }
      case "venetian-blinds": {
        const band = 16 + effect.amount2 * 0.8;
        ctx.fillStyle = "rgba(0,0,0,.94)";
        for (let py = -H / 2; py < H / 2; py += band)
          ctx.fillRect(-W / 2, py, W, band * a);
        break;
      }
      case "vhs": {
        ctx.fillStyle = `rgba(0,0,0,${(a * 0.34).toFixed(2)})`;
        for (let py = -H / 2; py < H / 2; py += 4) ctx.fillRect(-W / 2, py, W, 1.6);
        const barY = -H / 2 + ((t * (40 + effect.amount2)) % (H + 90)) - 45;
        const g = ctx.createLinearGradient(0, barY - 34, 0, barY + 34);
        g.addColorStop(0, "rgba(255,255,255,0)");
        g.addColorStop(0.5, `rgba(255,255,255,${(a * 0.30).toFixed(2)})`);
        g.addColorStop(1, "rgba(255,255,255,0)");
        ctx.fillStyle = g;
        ctx.fillRect(-W / 2, barY - 34, W, 68);
        break;
      }
      case "solid-composite": {
        ctx.fillStyle = `rgba(128,128,128,${(a * 0.65).toFixed(2)})`;
        ctx.fillRect(-W / 2, -H / 2, W, H);
        break;
      }
      case "grade": {
        if (clip.kind === "adjustment") {
          const wash = (effect.amount - 50) / 50;
          ctx.fillStyle = wash >= 0
            ? `rgba(255,255,255,${(wash * 0.22).toFixed(2)})`
            : `rgba(0,0,0,${(-wash * 0.30).toFixed(2)})`;
          ctx.fillRect(-W / 2, -H / 2, W, H);
        }
        break;
      }
      case "invert": {
        if (clip.kind === "adjustment") {
          ctx.save();
          ctx.globalCompositeOperation = "difference";
          ctx.fillStyle = `rgba(255,255,255,${a.toFixed(2)})`;
          ctx.fillRect(-W / 2, -H / 2, W, H);
          ctx.restore();
        }
        break;
      }
      case "glitch": {
        // fette orizzontali spostate copiando il frame corrente (approx.)
        const c = ctx.canvas;
        ctx.save();
        ctx.setTransform(1, 0, 0, 1, 0, 0);
        ctx.globalAlpha = 1;
        ctx.globalCompositeOperation = "source-over";
        ctx.filter = "none";
        const slices = Math.round(2 + (effect.amount2 / 100) * 9);
        for (let i = 0; i < slices; i++) {
          if (rand() > a + 0.25) continue;
          const sy = Math.floor(rand() * c.height);
          const sh = 4 + Math.floor(rand() * 26);
          const dx = Math.round((rand() - 0.5) * a * 130);
          ctx.drawImage(c, 0, sy, c.width, sh, dx, sy, c.width, sh);
        }
        ctx.restore();
        break;
      }
      default: break; // effetti solo-filtro o ghost: gestiti in drawClip
    }
  }
}

interface DrawOpts { alphaMul?: number; offsetX?: number; scaleMul?: number }
function drawClip(ctx: CanvasRenderingContext2D, clip: Clip, t: number, opts: DrawOpts = {}) {
  const W = ctx.canvas.width, H = ctx.canvas.height;
  const local = clamp(t - clip.start, 0, clip.duration);
  let sourceTime = clip.sourceIn + (t - clip.start) * clip.speed;
  const posterizeTime = fxOf(clip, "posterize-time");
  if (posterizeTime) {
    const reducedFps = Math.max(2, 25 - (posterizeTime.amount / 100) * 20);
    sourceTime = Math.floor(sourceTime * reducedFps) / reducedFps;
  }
  const opacity = evalProp(clip.props.opacity, local) / 100;
  const posX = evalProp(clip.props.positionX, local);
  const posY = evalProp(clip.props.positionY, local);
  const scale = evalProp(clip.props.scale, local) / 100;
  const rotation = evalProp(clip.props.rotation, local) * Math.PI / 180;
  const selected = isSelected(clip.id);
  const transformFx = fxOf(clip, "transform");
  const extraScale = transformFx ? 0.5 + transformFx.amount / 100 : 1;
  const extraX = transformFx ? (transformFx.amount2 - 50) * 4 : 0;
  const mirror = fxOf(clip, "mirror");

  ctx.save();
  ctx.globalAlpha = clamp(opacity * (opts.alphaMul ?? 1), 0, 1);
  ctx.globalCompositeOperation = BLEND_MAP[clip.blend] ?? "source-over";
  ctx.filter = buildFilter(clip);
  ctx.translate(W / 2 + posX + extraX + (opts.offsetX ?? 0), H / 2 + posY);
  ctx.rotate(rotation);
  ctx.scale(scale * extraScale * (opts.scaleMul ?? 1) * (mirror && mirror.amount > 50 ? -1 : 1),
    scale * extraScale * (opts.scaleMul ?? 1));
  const shadow = fxOf(clip, "shadow");
  const glowAmt = Math.max(fxOf(clip, "bloom")?.amount ?? 0, fxOf(clip, "glow")?.amount ?? 0);
  if (shadow) {
    ctx.shadowColor = `rgba(0,0,0,${(shadow.amount / 100 * 0.85).toFixed(2)})`;
    ctx.shadowBlur = shadow.amount / 100 * 26;
    ctx.shadowOffsetY = shadow.amount2 / 100 * 16;
  } else if (glowAmt) {
    ctx.shadowColor = "rgba(255,255,255,.85)";
    ctx.shadowBlur = glowAmt / 100 * 42;
  }
  // ghost: echo (scia) e offset cromatico/glitch (canali approssimati B/N
  // con frange rosse/ciano molto desaturate solo se l'effetto è attivo)
  const echo = fxOf(clip, "echo");
  if (echo && clip.kind !== "adjustment") {
    for (let i = 3; i >= 1; i--) {
      ctx.save();
      ctx.globalAlpha *= (echo.amount / 100) * 0.30 / i;
      ctx.translate(-i * (6 + echo.amount2 * 0.5), i * 3);
      paintClip(ctx, clip, W, H, Math.max(0, sourceTime - i * 0.12), false);
      ctx.restore();
    }
  }
  const chromaAmt = Math.max(fxOf(clip, "chromatic")?.amount ?? 0,
    (fxOf(clip, "glitch")?.amount ?? 0) * 0.8);
  if (chromaAmt && clip.kind !== "adjustment") {
    const off = chromaAmt / 100 * 13;
    for (const [dx, tint] of [[-off, "rgba(255,255,255,.20)"], [off, "rgba(0,0,0,.20)"]] as const) {
      ctx.save();
      ctx.globalAlpha *= 0.55;
      ctx.translate(dx, 0);
      paintClip(ctx, clip, W, H, sourceTime, false);
      ctx.globalCompositeOperation = "source-atop";
      ctx.fillStyle = tint;
      ctx.fillRect(-W / 2, -H / 2, W, H);
      ctx.restore();
    }
  }
  paintClip(ctx, clip, W, H, sourceTime, selected);
  if (glowAmt && clip.kind !== "adjustment") {
    ctx.save();
    ctx.globalAlpha *= glowAmt / 100 * 0.45;
    ctx.filter = `blur(${(glowAmt / 100 * 9).toFixed(1)}px) brightness(1.25)`;
    paintClip(ctx, clip, W, H, sourceTime, false);
    ctx.restore();
  }
  ctx.filter = "none";
  ctx.shadowBlur = 0;
  ctx.shadowOffsetY = 0;
  overlayEffects(ctx, clip, W, H, t, Math.floor(t * project.value.fps));
  ctx.restore();
}

function draw() {
  const c = canvas.value;
  const ctx = c?.getContext("2d");
  if (!c || !ctx) return;
  const W = c.width, H = c.height, t = playhead.value;
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
  ctx.filter = "none";
  ctx.fillStyle = "#050505";
  ctx.fillRect(0, 0, W, H);
  const anySoloVideo = project.value.tracks.some(tr => tr.kind !== "audio" && tr.solo);
  let drewVideo = false;
  // dal basso verso l'alto: l'ultima traccia in lista è il fondo (V1/Audio)
  for (const track of [...project.value.tracks].reverse()) {
    if (track.kind === "audio" || track.muted) continue;
    if (anySoloVideo && !track.solo) continue;
    const handled = new Set<string>();
    for (const tr of track.transitions) {
      if (Math.abs(t - tr.at) >= tr.duration / 2) continue;
      const prev = track.clips.find(cl => cl.enabled
        && Math.abs(cl.start + cl.duration - tr.at) < 0.05);
      const next = track.clips.find(cl => cl.enabled && Math.abs(cl.start - tr.at) < 0.05);
      if (!prev || !next) continue;
      const p = clamp((t - (tr.at - tr.duration / 2)) / tr.duration, 0, 1);
      handled.add(prev.id); handled.add(next.id);
      drewVideo = true;
      if (tr.kind === "dissolve") {
        drawClip(ctx, prev, t);
        drawClip(ctx, next, t, { alphaMul: p });
      } else if (tr.kind === "dip") {
        if (p < 0.5) drawClip(ctx, prev, t, { alphaMul: 1 - p * 2 });
        else drawClip(ctx, next, t, { alphaMul: p * 2 - 1 });
      } else if (tr.kind === "wipe") {
        drawClip(ctx, prev, t);
        ctx.save();
        ctx.beginPath(); ctx.rect(0, 0, W * p, H); ctx.clip();
        drawClip(ctx, next, t);
        ctx.restore();
      } else if (tr.kind === "slide") {
        drawClip(ctx, prev, t, { offsetX: -p * W * 0.35 });
        drawClip(ctx, next, t, { offsetX: (1 - p) * W });
      } else { // zoom
        drawClip(ctx, prev, t, { alphaMul: 1 - p, scaleMul: 1 + p * 0.25 });
        drawClip(ctx, next, t, { alphaMul: p, scaleMul: 0.55 + p * 0.45 });
      }
    }
    for (const clip of track.clips) {
      if (!clip.enabled || handled.has(clip.id)) continue;
      if (t >= clip.start && t < clip.start + clip.duration) {
        drawClip(ctx, clip, t);
        if (clip.kind !== "adjustment") drewVideo = true;
      }
    }
  }
  if (!drewVideo) {
    ctx.fillStyle = "rgba(255,255,255,.55)";
    ctx.font = "500 20px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Nessuna clip video al playhead", W / 2, H / 2);
  }
  // safe frame + burn-in timecode (overlay di preview)
  ctx.strokeStyle = "rgba(255,255,255,.16)";
  ctx.lineWidth = 1;
  ctx.strokeRect(18.5, 18.5, W - 37, H - 37);
  ctx.fillStyle = "rgba(0,0,0,.55)";
  ctx.fillRect(W - 178, H - 42, 160, 26);
  ctx.fillStyle = "rgba(255,255,255,.92)";
  ctx.font = "600 15px ui-monospace, monospace";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(formatTC(t, project.value.fps), W - 98, H - 28);
}
watch(playhead, draw);
watch(project, draw, { deep: true });

/* ------------------------------------------------------- export / import */
function download(filename: string, content: string | Blob, type = "application/json") {
  const blob = content instanceof Blob ? content : new Blob([content], { type });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}
const slug = (name: string) => name.toLowerCase().normalize("NFD")
  .replace(/[\u0300-\u036f]/g, "").replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "") || "clip";
const fileBase = () => slug(project.value.name) || "vtool-progetto";

function exportProject() {
  download(`${fileBase()}.vtoolproj`, JSON.stringify({
    version: 1, name: project.value.name, exportedAt: new Date().toISOString(),
    timeline: project.value,
  }, null, 2));
  emit("toast", "Progetto .vtoolproj esportato (JSON, modello completo)");
}

/* OTIO: tempi in frame a fps progetto, gap espliciti, transizioni tra clip */
function otioTime(seconds: number) {
  return {
    OTIO_SCHEMA: "RationalTime.1", rate: project.value.fps,
    value: Math.round(seconds * project.value.fps),
  };
}
function otioRange(start: number, dur: number) {
  return { OTIO_SCHEMA: "TimeRange.1", start_time: otioTime(start), duration: otioTime(dur) };
}
function buildOtio() {
  const tracks = project.value.tracks.map(track => {
    const children: unknown[] = [];
    const clips = [...track.clips].sort((a, b) => a.start - b.start);
    let cursor = 0;
    let prev: Clip | null = null;
    for (const clip of clips) {
      if (clip.start > cursor + 0.001) {
        children.push({
          OTIO_SCHEMA: "Gap.1", name: "Gap",
          source_range: otioRange(0, clip.start - cursor),
        });
      }
      const transition = track.transitions.find(tr => Math.abs(tr.at - clip.start) < 0.05);
      if (transition && prev && Math.abs(prev.start + prev.duration - clip.start) < 0.05) {
        children.push({
          OTIO_SCHEMA: "Transition.1", name: transition.kind,
          transition_type: transition.kind === "dissolve" || transition.kind === "dip"
            ? "SMPTE_Dissolve" : "Custom",
          in_offset: otioTime(transition.duration / 2),
          out_offset: otioTime(transition.duration / 2),
          metadata: { vtool: { kind: transition.kind, at: transition.at } },
        });
      }
      children.push({
        OTIO_SCHEMA: "Clip.1", name: clip.name,
        media_reference: {
          OTIO_SCHEMA: "ExternalReference.1",
          target_url: clip.kind === "media" || clip.kind === "compound"
            ? `media/${slug(clip.name)}.mov` : `vtool://${clip.kind}/${slug(clip.name)}`,
          metadata: { vtool: { note: "riferimento segnaposto: nessun file media collegato in VTool" } },
        },
        source_range: otioRange(clip.sourceIn, clip.duration * clip.speed),
        metadata: {
          vtool: {
            kind: clip.kind, color: clip.color, text: clip.text, blend: clip.blend,
            enabled: clip.enabled, speed: clip.speed, linkedId: clip.linkedId ?? null,
            props: clip.props, effects: clip.effects,
            children: clip.children ?? null,
          },
        },
      });
      cursor = Math.max(cursor, clip.start + clip.duration);
      prev = clip;
    }
    return {
      OTIO_SCHEMA: "Track.1", name: track.name,
      kind: track.kind === "audio" ? "Audio" : "Video",
      children,
      metadata: {
        vtool: {
          kind: track.kind, muted: track.muted, solo: track.solo,
          locked: track.locked, gainDb: track.gainDb, pan: track.pan,
        },
      },
    };
  });
  return {
    OTIO_SCHEMA: "Timeline.1", name: project.value.name,
    global_start_time: otioTime(0),
    metadata: { vtool: { width: project.value.width, height: project.value.height } },
    tracks: {
      OTIO_SCHEMA: "Stack.1", name: "tracks", children: tracks,
      markers: project.value.markers.map(m => ({
        OTIO_SCHEMA: "Marker.2", name: m.name, color: "WHITE",
        marked_range: otioRange(m.time, 0),
      })),
    },
  };
}
function exportOtio() {
  download(`${fileBase()}.otio`, JSON.stringify(buildOtio(), null, 2));
  emit("toast", "OTIO esportato (Timeline/Stack/Track/Clip/Gap/Transition/Marker, tempi in frame)");
}

/** Import OTIO base: tracce/clip/gap/transizioni/marker da RationalTime.
 *  Se il file viene da VTool, metadata.vtool ripristina kind/effetti/props. */
function otioToProject(raw: Record<string, unknown>): Project | null {
  const stack = raw.tracks as Record<string, unknown> | undefined;
  const rawTracks = (stack?.children ?? []) as Record<string, unknown>[];
  if (!Array.isArray(rawTracks) || !rawTracks.length) return null;
  const gst = raw.global_start_time as { rate?: number } | undefined;
  const fps = clamp(Math.round(gst?.rate ?? 25), 1, 120);
  const sec = (rt: unknown): number => {
    const r = rt as { value?: number; rate?: number } | undefined;
    return r && typeof r.value === "number" ? r.value / (r.rate || fps) : 0;
  };
  const grays = ["#404040", "#525252", "#333333", "#737373", "#2e2e2e"];
  const tracks: Track[] = rawTracks.map((rt, ti) => {
    const meta = ((rt.metadata as Record<string, unknown>)?.vtool ?? {}) as Record<string, unknown>;
    const name = typeof rt.name === "string" ? rt.name : `Traccia ${ti + 1}`;
    const kind: TrackKind = (["video", "audio", "adjustment", "title"].includes(meta.kind as string)
      ? meta.kind
      : rt.kind === "Audio" ? "audio"
      : /titol|title/i.test(name) ? "title"
      : /adjust/i.test(name) ? "adjustment" : "video") as TrackKind;
    const clips: Clip[] = [];
    const transitions: Transition[] = [];
    let cursor = 0;
    for (const item of (Array.isArray(rt.children) ? rt.children : []) as Record<string, unknown>[]) {
      const schema = String(item.OTIO_SCHEMA ?? "");
      const range = item.source_range as { start_time?: unknown; duration?: unknown } | undefined;
      if (schema.startsWith("Gap")) {
        cursor += sec(range?.duration);
      } else if (schema.startsWith("Transition")) {
        const inOff = sec(item.in_offset), outOff = sec(item.out_offset);
        const tMeta = ((item.metadata as Record<string, unknown>)?.vtool ?? {}) as Record<string, unknown>;
        transitions.push({
          id: uid(),
          kind: (TRANSITION_DEFS.some(d => d.kind === tMeta.kind) ? tMeta.kind : "dissolve") as TransitionKind,
          at: r3(cursor), duration: clamp(inOff + outOff || 0.5, 0.1, 4),
        });
      } else if (schema.startsWith("Clip")) {
        const cMeta = ((item.metadata as Record<string, unknown>)?.vtool ?? {}) as Record<string, unknown>;
        const speed = clamp(typeof cMeta.speed === "number" ? cMeta.speed : 1, 0.1, 8);
        const dur = Math.max(0.1, sec(range?.duration) / speed || 3);
        const clip = makeClip({
          name: typeof item.name === "string" && item.name ? item.name : "Clip OTIO",
          kind: (["media", "solid", "title", "adjustment", "compound"].includes(cMeta.kind as string)
            ? cMeta.kind : kind === "title" ? "title" : kind === "adjustment" ? "adjustment" : "media") as ClipKind,
          start: r3(cursor), duration: r3(dur),
          sourceIn: r3(sec(range?.start_time)), speed,
          color: typeof cMeta.color === "string" ? cMeta.color : grays[clips.length % grays.length],
          text: typeof cMeta.text === "string" ? cMeta.text : "",
          blend: typeof cMeta.blend === "string" ? cMeta.blend : "normal",
          enabled: cMeta.enabled !== false,
          ...(Array.isArray(cMeta.effects) ? { effects: cMeta.effects as ClipEffect[] } : {}),
          ...(Array.isArray(cMeta.children) ? { children: cMeta.children as Clip[] } : {}),
        });
        if (cMeta.props && typeof cMeta.props === "object") {
          const normalized = normalizeProject({
            name: "x", timeline: {
              fps, width: 1920, height: 1080, markers: [],
              tracks: [{ name: "t", kind: "video", clips: [{ ...clip, props: cMeta.props }] }],
            },
          });
          const restored = normalized?.tracks[0]?.clips[0];
          if (restored) clip.props = restored.props;
        }
        clips.push(clip);
        cursor += dur;
      }
    }
    return {
      id: uid(), name, kind, clips, transitions,
      muted: meta.muted === true, solo: meta.solo === true, locked: meta.locked === true,
      gainDb: clamp(typeof meta.gainDb === "number" ? meta.gainDb : 0, -60, 12),
      pan: clamp(typeof meta.pan === "number" ? meta.pan : 0, -100, 100),
    };
  });
  const meta = ((raw.metadata as Record<string, unknown>)?.vtool ?? {}) as Record<string, unknown>;
  const markersRaw = (stack?.markers ?? []) as Record<string, unknown>[];
  return {
    name: typeof raw.name === "string" && raw.name ? raw.name : "Timeline OTIO importata",
    fps,
    width: clamp(Math.round(typeof meta.width === "number" ? meta.width : 1920), 16, 7680),
    height: clamp(Math.round(typeof meta.height === "number" ? meta.height : 1080), 16, 4320),
    tracks,
    markers: markersRaw.map(m => ({
      name: typeof m.name === "string" ? m.name : "Marker",
      time: r3(sec((m.marked_range as { start_time?: unknown })?.start_time)),
    })).sort((a, b) => a.time - b.time),
  };
}

function exportEdl() {
  const fps = project.value.fps;
  const videoTracks = project.value.tracks.filter(t => t.kind === "video");
  const source = (videoTracks.length ? videoTracks
    : project.value.tracks.filter(t => t.kind !== "audio"))
    .flatMap(track => track.clips.map(clip => ({ track, clip })))
    .sort((a, b) => a.clip.start - b.clip.start);
  const ascii = (text: string) => text.normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "").replace(/·/g, "-").replace(/[^\x20-\x7E]/g, " ");
  const lines = [
    `TITLE: ${ascii(project.value.name)}`,
    "FCM: NON-DROP FRAME",
    "",
  ];
  source.forEach(({ track, clip }, i) => {
    const reel = (slug(clip.name).replace(/-/g, "").toUpperCase().slice(0, 8) || "VTOOL")
      .padEnd(8, " ");
    const transition = track.transitions.find(tr => Math.abs(tr.at - clip.start) < 0.05);
    const isDissolve = transition && (transition.kind === "dissolve" || transition.kind === "dip");
    const edit = isDissolve
      ? `D ${String(Math.round(transition.duration * fps)).padStart(3, "0")}` : "C       ";
    lines.push(
      `${String(i + 1).padStart(3, "0")}  ${reel} V     ${edit} `
      + `${formatTC(clip.sourceIn, fps)} ${formatTC(clip.sourceIn + clip.duration * clip.speed, fps)} `
      + `${formatTC(clip.start, fps)} ${formatTC(clip.start + clip.duration, fps)}`,
      `* CLIP NAME: ${ascii(clip.name)} (${ascii(track.name)})`,
    );
  });
  download(`${fileBase()}.edl`, lines.join("\n") + "\n", "text/plain");
  emit("toast", `EDL CMX3600 esportato (${source.length} eventi video, NON-DROP)`);
}

const xmlEscape = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;")
  .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
function exportFcpxml() {
  const fps = project.value.fps;
  const rt = (sec: number) => `${Math.round(sec * fps)}/${fps}s`;
  const mainTrack = project.value.tracks.find(t => t.kind === "video")
    ?? project.value.tracks.find(t => t.kind !== "audio");
  const clips = [...(mainTrack?.clips ?? [])].sort((a, b) => a.start - b.start);
  const assets = clips.map((clip, i) =>
    `    <asset id="a${i + 1}" name="${xmlEscape(clip.name)}" start="0s" `
    + `duration="${rt(clip.sourceIn + clip.duration * clip.speed)}" hasVideo="1" format="r1">\n`
    + `      <media-rep kind="original-media" src="file:///media/${slug(clip.name)}.mov"/>\n`
    + "    </asset>").join("\n");
  let cursor = 0;
  const spine: string[] = [];
  clips.forEach((clip, i) => {
    if (clip.start > cursor + 0.001)
      spine.push(`          <gap name="Gap" offset="${rt(cursor)}" duration="${rt(clip.start - cursor)}"/>`);
    spine.push(
      `          <asset-clip ref="a${i + 1}" name="${xmlEscape(clip.name)}" `
      + `offset="${rt(clip.start)}" duration="${rt(clip.duration)}" `
      + `start="${rt(clip.sourceIn)}"${clip.enabled ? "" : ' enabled="0"'}/>`);
    cursor = Math.max(cursor, clip.start + clip.duration);
  });
  const xml = `<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE fcpxml>
<!-- FCPXML base generato da VTool: spine = traccia video principale.
     Titoli/adjustment/audio/effetti completi sono in OTIO e .vtoolproj. -->
<fcpxml version="1.10">
  <resources>
    <format id="r1" name="VToolFormat${project.value.width}x${project.value.height}p${fps}" frameDuration="1/${fps}s" width="${project.value.width}" height="${project.value.height}"/>
${assets}
  </resources>
  <library>
    <event name="VTool">
      <project name="${xmlEscape(project.value.name)}">
        <sequence format="r1" duration="${rt(duration.value)}" tcStart="0s" tcFormat="NDF">
          <spine>
${spine.join("\n")}
          </spine>
        </sequence>
      </project>
    </event>
  </library>
</fcpxml>
`;
  download(`${fileBase()}.fcpxml`, xml, "application/xml");
  emit("toast", `FCPXML base esportato (spine ${mainTrack?.name ?? "video"}, ${clips.length} clip)`);
}

function exportPng() {
  draw();
  canvas.value?.toBlob(blob => {
    if (!blob) { emit("toast", "Export PNG non riuscito"); return; }
    download(`vtool-frame-${playheadTC.value.replace(/:/g, "-")}.png`, blob, "image/png");
    emit("toast", `Frame PNG esportato a ${playheadTC.value} (preview 960×540)`);
  }, "image/png");
}

async function onImportFile(e: Event) {
  const input = e.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = "";
  if (!file) return;
  try {
    const parsed = JSON.parse(await file.text()) as Record<string, unknown>;
    const isOtio = String(parsed.OTIO_SCHEMA ?? "").startsWith("Timeline")
      || String((parsed.tracks as Record<string, unknown>)?.OTIO_SCHEMA ?? "").startsWith("Stack");
    const imported = isOtio ? otioToProject(parsed) : normalizeProject(parsed);
    if (!imported) throw new Error("formato non riconosciuto");
    project.value = imported;
    undoStack.value = [JSON.stringify(imported)];
    redoStack.value = [];
    selectedIds.value = imported.tracks.flatMap(t => t.clips)[0]?.id
      ? [imported.tracks.flatMap(t => t.clips)[0]!.id] : [];
    selectedTransition.value = null;
    seek(0);
    emit("toast", isOtio
      ? `OTIO importato: ${imported.tracks.length} tracce, ${clipCount.value} clip (import base: gap/transizioni/marker inclusi)`
      : `Progetto "${imported.name}" importato (${imported.tracks.length} tracce, ${clipCount.value} clip)`);
  } catch {
    emit("toast", `Import fallito: "${file.name}" non è un .vtoolproj/.otio valido`);
  }
}

/* ------------------------------------------------------------- import PSD */
interface PsdLayer { name: string; left: number; top: number; right: number; bottom: number }
interface PsdInfo {
  fileName: string; width: number; height: number; channels: number;
  depth: number; colorMode: string; layers: PsdLayer[]; note: string;
}
const psdInfo = ref<PsdInfo | null>(null);
const psdInput = ref<HTMLInputElement | null>(null);
const PSD_COLOR_MODES: Record<number, string> = {
  0: "Bitmap", 1: "Scala di grigi", 2: "Indicizzato", 3: "RGB", 4: "CMYK",
  7: "Multicanale", 8: "Duotone", 9: "Lab",
};
/** Parse REALE e minimale PSD: header 8BPS + nomi/bounds layer dalla
 *  sezione Layer and Mask Information, con bounds-check a ogni lettura.
 *  Non decodifica pixel né maschere: per i layer completi serve la CLI. */
function parsePsd(buffer: ArrayBuffer, fileName: string): PsdInfo {
  const view = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  const need = (offset: number, length: number) => {
    if (offset < 0 || offset + length > buffer.byteLength)
      throw new Error("file troncato");
  };
  const ascii = (offset: number, length: number) => {
    need(offset, length);
    return String.fromCharCode(...bytes.slice(offset, offset + length));
  };
  if (buffer.byteLength < 26 || ascii(0, 4) !== "8BPS")
    throw new Error("magic 8BPS assente: non è un PSD");
  const channels = view.getUint16(12);
  const height = view.getUint32(14);
  const width = view.getUint32(18);
  const depth = view.getUint16(22);
  const colorMode = PSD_COLOR_MODES[view.getUint16(24)] ?? `modo ${view.getUint16(24)}`;
  const layers: PsdLayer[] = [];
  let note = "";
  try {
    let offset = 26;
    need(offset, 4);
    offset += 4 + view.getUint32(offset); // color mode data
    need(offset, 4);
    offset += 4 + view.getUint32(offset); // image resources
    need(offset, 4);
    const layerMaskLength = view.getUint32(offset);
    offset += 4;
    if (layerMaskLength === 0) throw new Error("nessuna sezione layer (PSD piatto?)");
    const sectionEnd = Math.min(buffer.byteLength, offset + layerMaskLength);
    need(offset, 4);
    let layerInfoLength = view.getInt32(offset);
    offset += 4;
    if (layerInfoLength < 0) layerInfoLength = -layerInfoLength;
    const layerInfoEnd = Math.min(sectionEnd, offset + layerInfoLength);
    need(offset, 2);
    let count = view.getInt16(offset);
    offset += 2;
    if (count < 0) count = -count; // negativo = canale alpha extra
    if (count > 512) throw new Error(`conteggio layer implausibile (${count})`);
    for (let i = 0; i < count && offset < layerInfoEnd; i++) {
      need(offset, 16);
      const top = view.getInt32(offset), left = view.getInt32(offset + 4);
      const bottom = view.getInt32(offset + 8), right = view.getInt32(offset + 12);
      offset += 16;
      need(offset, 2);
      const channelCount = view.getUint16(offset);
      offset += 2 + channelCount * 6; // id canale (i16) + lunghezza dati (u32)
      need(offset, 12);
      offset += 12; // blend signature+key, opacity, clipping, flags, filler
      need(offset, 4);
      const extraLength = view.getUint32(offset);
      offset += 4;
      const extraEnd = Math.min(layerInfoEnd, offset + extraLength);
      // extra: maschera layer, blending ranges, nome Pascal, blocchi addizionali
      need(offset, 4);
      offset += 4 + view.getUint32(offset);
      need(offset, 4);
      offset += 4 + view.getUint32(offset);
      need(offset, 1);
      const nameLength = bytes[offset]!;
      const namePadded = nameLength % 2 === 0 ? nameLength + 2 : nameLength + 1; // Pascal string, size pari
      let name = ascii(offset + 1, Math.min(nameLength, Math.max(0, extraEnd - offset - 1)))
        .replace(/[^\x20-\x7E]/g, "").trim();
      offset += namePadded;
      // blocco 'luni' = nome Unicode UTF-16BE, se presente negli extra
      while (offset + 12 <= extraEnd) {
        const signature = ascii(offset, 4);
        if (signature !== "8BIM" && signature !== "8B64") break;
        const key = ascii(offset + 4, 4);
        let blockLength = view.getUint32(offset + 8);
        const dataStart = offset + 12;
        if (key === "luni" && blockLength >= 4 && dataStart + 4 <= extraEnd) {
          const chars = view.getUint32(dataStart);
          let unicode = "";
          for (let c = 0; c < chars && dataStart + 4 + c * 2 + 2 <= extraEnd; c++)
            unicode += String.fromCharCode(view.getUint16(dataStart + 4 + c * 2));
          if (unicode.trim()) name = unicode.trim();
        }
        if (blockLength % 2) blockLength += 1;
        offset = dataStart + blockLength;
      }
      layers.push({ name: name || `Layer ${i + 1}`, left, top, right, bottom });
      offset = extraEnd;
      // i dati pixel dei canali seguono tutti i record: qui leggiamo solo i
      // record, quindi ci fermiamo se il prossimo record non è plausibile
      if (i + 1 < count) {
        // i record layer sono consecutivi prima dei dati immagine canale
        continue;
      }
    }
    if (!layers.length) note = "header letto, nessun record layer trovato";
  } catch (err) {
    note = `parse layer interrotto (${err instanceof Error ? err.message : "errore"}): `
      + (layers.length ? `recuperati ${layers.length} layer` : "importate solo info header");
  }
  return { fileName, width, height, channels, depth, colorMode, layers, note };
}
async function onImportPsd(e: Event) {
  const input = e.target as HTMLInputElement;
  const file = input.files?.[0];
  input.value = "";
  if (!file) return;
  let info: PsdInfo;
  try {
    info = parsePsd(await file.arrayBuffer(), file.name);
  } catch (err) {
    emit("toast", `Import PSD fallito: ${err instanceof Error ? err.message : "file non valido"}`);
    return;
  }
  psdInfo.value = info;
  const start = r3(playhead.value);
  if (info.layers.length) {
    const capped = info.layers.slice(0, 10);
    const newTracks: Track[] = capped.map((layer, i) => ({
      id: uid(), name: `PSD · ${layer.name}`, kind: "title",
      muted: false, solo: false, locked: false, gainDb: 0, pan: 0, transitions: [],
      clips: [makeClip({
        kind: "title", name: `PSD layer · ${layer.name}`, start, duration: 4,
        color: i % 2 ? "#d4d4d4" : "#f5f5f5",
        text: `${layer.name}\n${Math.max(0, layer.right - layer.left)}×${Math.max(0, layer.bottom - layer.top)} px · (${layer.left},${layer.top})`,
        effects: [fx("shadow", 45, 35)],
      })],
    }));
    project.value.tracks.unshift(...newTracks);
    selectedIds.value = [newTracks[0]!.clips[0]!.id];
    commit();
    emit("toast",
      `PSD "${file.name}": ${info.width}×${info.height}, ${info.channels} canali, ${info.depth} bit, ${info.colorMode}. `
      + `${capped.length} layer placeholder creati${info.layers.length > capped.length ? ` (primi 10 di ${info.layers.length})` : ""}. `
      + "Pixel/maschere non decodificati: layer completi via CLI: vtool-cli psd-layers file.psd");
  } else {
    const track = project.value.tracks.find(t => t.kind === "title" && !t.locked)
      ?? project.value.tracks.find(t => t.kind === "video" && !t.locked);
    if (track) {
      const clip = makeClip({
        kind: "title", name: `PSD importato · ${file.name}`,
        start: findSlot(track, start, 4), duration: 4, color: "#f5f5f5",
        text: `PSD ${info.width}×${info.height}\n${info.channels} canali · ${info.depth} bit · ${info.colorMode}`,
        effects: [fx("shadow", 45, 35)],
      });
      track.clips.push(clip);
      track.clips.sort((a, b) => a.start - b.start);
      selectedIds.value = [clip.id];
      commit();
    }
    emit("toast",
      `PSD "${file.name}": header ${info.width}×${info.height}, ${info.channels} canali, ${info.depth} bit, ${info.colorMode}. `
      + `${info.note || "Nessun layer leggibile"}: creata clip placeholder. `
      + "Layer completi via CLI: vtool-cli psd-layers file.psd");
  }
}
function onResolution(e: Event) {
  const [w, h] = (e.target as HTMLSelectElement).value.split("x").map(Number);
  if (w && h) { project.value.width = w; project.value.height = h; commit(); }
}

/* -------------------------------------------------------------- scorciatoie */
function onKeyDown(e: KeyboardEvent) {
  const target = e.target as HTMLElement;
  if (target.closest("input, textarea, select") || target.isContentEditable) return;
  if (activeTab.value !== "timeline") {
    if (activeTab.value === "nodi" && (e.key === "Delete" || e.key === "Backspace")) {
      e.preventDefault();
      deleteSelectedNodeOrEdge();
    }
    return;
  }
  const mod = e.ctrlKey || e.metaKey;
  const key = e.key.toLowerCase();
  if (mod && key === "z" && !e.shiftKey) { e.preventDefault(); undo(); }
  else if (mod && (key === "y" || (key === "z" && e.shiftKey))) { e.preventDefault(); redo(); }
  else if (mod && key === "d") { e.preventDefault(); duplicateSelected(); }
  else if (mod) return;
  else if (e.key === " ") {
    e.preventDefault();
    if (target instanceof HTMLButtonElement) target.blur();
    togglePlay();
  }
  else if (key === "s") splitAtPlayhead();
  else if (key === "m") addMarker();
  else if (e.key === "Delete" || e.key === "Backspace") deleteSelected(false);
  else if (e.key === "+" || e.key === "=") setZoom(pxPerSec.value * 1.25);
  else if (e.key === "-") setZoom(pxPerSec.value / 1.25);
  else if (e.key === "ArrowLeft") { e.preventDefault(); frameStep(e.shiftKey ? -project.value.fps : -1); }
  else if (e.key === "ArrowRight") { e.preventDefault(); frameStep(e.shiftKey ? project.value.fps : 1); }
  else if (e.key === "Home") seek(0);
  else if (e.key === "End") seek(duration.value - 1 / project.value.fps);
}

onMounted(() => {
  const initial = findEntry("demo-v1-b") ?? findEntry(project.value.tracks.flatMap(t => t.clips)[0]?.id);
  if (initial) selectedIds.value = [initial.clip.id];
  seek(clamp(playhead.value, 0, Math.max(0, duration.value - 0.001)));
  draw();
  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("pointermove", onWindowPointerMove);
  window.addEventListener("pointerup", onWindowPointerUp);
});
onBeforeUnmount(() => {
  cancelAnimationFrame(raf);
  window.removeEventListener("keydown", onKeyDown);
  window.removeEventListener("pointermove", onWindowPointerMove);
  window.removeEventListener("pointerup", onWindowPointerUp);
});

/* ------------------------------------------------------------- tab viste */
const activeTab = ref<"timeline" | "nodi" | "3d" | "pacchetti" | "modelli">("timeline");
function setTab(tab: "timeline" | "nodi" | "3d" | "pacchetti" | "modelli") {
  activeTab.value = tab;
  void nextTick(() => { draw(); drawNodesPreview(); draw3d(); });
}
// Deep-link: /app/?view=composite&ctab=nodi|3d|pacchetti|modelli
onMounted(() => {
  const ctab = new URLSearchParams(location.search).get("ctab");
  if (ctab === "nodi" || ctab === "3d" || ctab === "pacchetti"
      || ctab === "modelli") setTab(ctab);
});

/* ==================================================== WORKSPACE / GUIDA /
 * MODELLI AI / PRODUZIONE (aggiunte: stato locale, comandi CLI veri da
 * copiare, nessun download/render finto nella UI). */
type WorkspaceId = "principiante" | "studio" | "nodi" | "3d" | "colore" | "audio";
const WORKSPACES: { id: WorkspaceId; label: string; desc: string }[] = [
  { id: "principiante", label: "Principiante", desc: "Timeline + preset in evidenza + demo guidata" },
  { id: "studio", label: "Studio", desc: "Timeline completa, catalogo effetti senza filtro" },
  { id: "nodi", label: "Nodi", desc: "Node graph — grafo nodi compositing" },
  { id: "3d", label: "3D", desc: "Scena 3D con camera e luci" },
  { id: "colore", label: "Colore", desc: "Timeline con catalogo filtrato su Color/grade e preset in evidenza" },
  { id: "audio", label: "Audio", desc: "Timeline con mixer evidenziato e portato in vista" },
];
const workspace = ref<WorkspaceId>("studio");
const GUIDE_KEY = "vtool-composite-guide-dismissed-v1";
// Editor pulito all'apertura: la guida demo si apre dal workspace
// Principiante (o con ?guide=1), non copre l'inspector di default.
const guideOpen = ref((() => {
  try {
    return new URLSearchParams(location.search).get("guide") === "1"
      || localStorage.getItem(GUIDE_KEY) === "show";
  } catch { return false; }
})());
function closeGuide() {
  guideOpen.value = false;
  try { localStorage.setItem(GUIDE_KEY, "1"); } catch { /* storage non disponibile */ }
}
function scrollToId(id: string) {
  void nextTick(() => document.getElementById(id)
    ?.scrollIntoView({ behavior: "smooth", block: "center" }));
}
function setWorkspace(id: WorkspaceId) {
  workspace.value = id;
  if (id === "principiante") {
    setTab("timeline");
    effectCategory.value = "Tutte";
    guideOpen.value = true; // in Principiante la demo guidata resta visibile finché non la chiudi
    scrollToId("composite-presets");
  } else if (id === "studio") {
    setTab("timeline");
    effectCategory.value = "Tutte";
    effectSearch.value = "";
  } else if (id === "nodi") setTab("nodi");
  else if (id === "3d") setTab("3d");
  else if (id === "colore") {
    setTab("timeline");
    effectCategory.value = "Color"; // filtro categoria esistente del catalogo
    effectSearch.value = "";
    scrollToId("composite-presets");
  } else if (id === "audio") {
    setTab("timeline");
    scrollToId("composite-mixer");
  }
  emit("toast", `Workspace ${WORKSPACES.find(w => w.id === id)?.label}: `
    + `${WORKSPACES.find(w => w.id === id)?.desc}`);
}
/* Demo guidata: ogni passo esegue l'azione vera possibile in UI. */
function ensureSelection(): ClipEntry | null {
  const entry = sel.value ?? findEntry("demo-v1-b")
    ?? findEntry(project.value.tracks.flatMap(t => t.clips).find(c => c.kind === "media")?.id)
    ?? findEntry(project.value.tracks.flatMap(t => t.clips)[0]?.id);
  if (entry) selectedIds.value = [entry.clip.id];
  return entry;
}
function guidePlay() {
  setTab("timeline");
  if (!playing.value) togglePlay();
  else emit("toast", "Preview già in riproduzione: guardala nel Programma");
}
function guideSplit() {
  setTab("timeline");
  if (canSplit.value) { splitAtPlayhead(); return; }
  const entry = ensureSelection();
  if (!entry) { emit("toast", "Nessuna clip da dividere in timeline"); return; }
  seek(entry.clip.start + entry.clip.duration / 2);
  emit("toast", `Playhead al centro di "${entry.clip.name}": premi S o il pulsante Split per dividerla`);
}
function guidePreset() {
  setTab("timeline");
  if (!ensureSelection()) { emit("toast", "Nessuna clip a cui applicare il preset"); return; }
  applyPreset(PRESETS.find(pr => pr.name === "Noir contrasto") ?? PRESETS[0]!);
  scrollToId("composite-presets");
}
function guideExport(kind: "otio" | "png") {
  const run = () => (kind === "otio" ? exportOtio() : exportPng());
  if (activeTab.value !== "timeline") { setTab("timeline"); void nextTick(run); }
  else run();
}

/* ---------------------------------------------------------- modelli AI
 * Verità dichiarata: il "classe 35B" concreto è Qwen2.5-32B Q4_K_M
 * (~19,85 GB): richiede RAM >= 32 GB o VRAM >= 24 GB, arriva come model
 * pack multi-parte separato (parti < 1,9 GiB), NON sta nel bundle Full
 * da 2 GiB e NON gira su profili 8/16 GB senza VRAM da 24 GB. Nel Full:
 * Qwen2.5-1.5B (~1,12 GB), Whisper small-q5_1 (~190 MB), U2-Net (~168 MB). */
interface AiModel {
  id: string; name: string; kind: "LLM" | "Trascrizione" | "Scontorno";
  sizeGb: number; minRamGb: number; minVramGb: number | null;
  license: string; status: "full" | "pack"; note: string;
}
const AI_MODELS: AiModel[] = [
  { id: "qwen2.5-1.5b-q4_k_m", name: "Qwen2.5-1.5B-Instruct Q4_K_M", kind: "LLM",
    sizeGb: 1.12, minRamGb: 8, minVramGb: 6, license: "Apache-2.0", status: "full",
    note: "Assistente locale del bundle Full: profilo 8 GB RAM." },
  { id: "qwen2.5-7b-q4_k_m", name: "Qwen2.5-7B-Instruct Q4_K_M", kind: "LLM",
    sizeGb: 4.68, minRamGb: 16, minVramGb: 8, license: "Apache-2.0", status: "pack",
    note: "Salto di qualità per profilo 16 GB RAM." },
  { id: "qwen2.5-14b-q4_k_m", name: "Qwen2.5-14B-Instruct Q4_K_M", kind: "LLM",
    sizeGb: 8.99, minRamGb: 18, minVramGb: 12, license: "Apache-2.0", status: "pack",
    note: "Per RAM da 18 GB in su oppure GPU con 12 GB VRAM." },
  { id: "qwen2.5-32b-q4_k_m", name: "Qwen2.5-32B-Instruct Q4_K_M (classe 35B)", kind: "LLM",
    sizeGb: 19.85, minRamGb: 32, minVramGb: 24, license: "Apache-2.0", status: "pack",
    note: "Il modello grande: solo RAM >= 32 GB o VRAM >= 24 GB, pack multi-parte separato." },
  { id: "whisper-small-q5_1", name: "Whisper small q5_1 (ggml)", kind: "Trascrizione",
    sizeGb: 0.19, minRamGb: 0, minVramGb: null, license: "MIT", status: "full",
    note: "Trascrizione e sottotitoli multilingue, anche italiano, su CPU." },
  { id: "u2net", name: "U2-Net ONNX", kind: "Scontorno",
    sizeGb: 0.168, minRamGb: 0, minVramGb: null, license: "Apache-2.0", status: "full",
    note: "Scontorno e maschere automatiche su CPU, senza cloud." },
];
const ramGb = ref(16);
const vramGb = ref(8); // RTX 4060 Laptop di Francy: profilo di partenza
function modelRuns(model: AiModel): boolean {
  if (model.kind !== "LLM") return true; // Whisper/U2-Net girano su CPU
  return ramGb.value >= model.minRamGb
    || (model.minVramGb !== null && vramGb.value >= model.minVramGb);
}
/** LLM più grande che gira davvero sul profilo scelto. Esempi:
 *  8 GB/6 GB -> 1.5B · 16 GB/6 GB -> 7B · 16 GB/12 GB -> 14B · 32 GB/24 GB -> 32B. */
const recommendedModel = computed<AiModel>(() =>
  [...AI_MODELS].filter(m => m.kind === "LLM" && modelRuns(m))
    .sort((a, b) => b.sizeGb - a.sizeGb)[0] ?? AI_MODELS[0]!);
const modelParts = (model: AiModel) => Math.max(1, Math.ceil(model.sizeGb / 1.9));
const fmtModelSize = (gb: number) => gb < 1
  ? `~${Math.round(gb * 1000)} MB` : `~${gb.toFixed(2).replace(".", ",")} GB`;
const modelReq = (model: AiModel) => model.kind === "LLM"
  ? `RAM ≥ ${model.minRamGb} GB oppure VRAM ≥ ${model.minVramGb} GB`
  : "CPU · nessuna VRAM richiesta";
const modelPlanCommand = computed(() =>
  `vtool-cli models plan --ram-gb ${ramGb.value} --vram-gb ${vramGb.value}`);
const modelDownloadCommand = (model: AiModel) =>
  `vtool-cli models download ${model.id} --out-dir models`;
async function copyCommand(text: string) {
  try {
    await navigator.clipboard.writeText(text);
    emit("toast", `Comando copiato: ${text}`);
  } catch {
    emit("toast", "Copia automatica non riuscita: seleziona il comando e copialo a mano");
  }
}

/* ------------------------------------------- inferenza stratificata MoE
 * Tecnica stile Strata (Niko1221/Strata, MIT) / flag MoE llama.cpp (MIT):
 * motori ESTERNI opzionali, download separato, NON inclusi in VTool e di
 * cui non copiamo codice. Attention/router/shared expert/KV + expert
 * caldi in VRAM, expert freddi in RAM calcolati da CPU, pesi freddissimi
 * su SSD via mmap/paging. Stime dichiarate, nessuna velocità promessa:
 * Qwen3.6-35B-A3B (35B totali, ~3B attivi) secondo le review Strata
 * vuole 32-52 GB RAM in Q4_K_M; sull'hardware CONFERMATO di Francy
 * (RTX 4060 Laptop 8 GB VRAM Ada, 16 GB RAM, i7 13a gen AVX2 senza
 * AVX-512, SSD NVMe assunto e modificabile) solo quant estremi
 * IQ2_XXS/Q2_K, sperimentale e lento. Le card modalità qui sotto
 * calcolano budget NETTI: 16+8 lordi meno le riserve di compositing,
 * sistema e app, mai i lordi come budget modello. Quotidiano
 * consigliato lì: Qwen2.5-7B Q4 dedicato, 3B mentre si compone.
 * Riusa lo stato ramGb/vramGb dei selettori profilo qui sopra. */
interface StratQuant {
  id: string; sizeGb: number; quality: string; extreme?: boolean;
  minRamGb: number; minVramAltGb: number;
}
interface StratModel {
  id: string; name: string; moe: boolean; license: string; fileBase: string;
  /** KV q8_0 ctx 8192 stimata (GB). Nel MoE è già dentro fixedGb. */
  kvGb: number;
  /** MoE: attention+router+shared+KV stimati in VRAM (GB, dichiarati). */
  fixedGb: number;
  /** MoE: parte dei fissi che è peso nel GGUF (il resto è KV). */
  fixedWeightsGb: number;
  layers: number; minRamRealisticGb: number; quants: StratQuant[];
}
const STRAT_MODELS: StratModel[] = [
  { id: "qwen3.6-35b-a3b", name: "Qwen3.6-35B-A3B MoE (35B totali, ~3B attivi)",
    moe: true, license: "licenza da verificare sul repo del modello",
    fileBase: "qwen3.6-35b-a3b", kvGb: 0.9, fixedGb: 3.3, fixedWeightsGb: 2.4,
    layers: 40, minRamRealisticGb: 32,
    quants: [
      { id: "Q4_K_M", sizeGb: 20, quality: "qualità piena del quant", minRamGb: 32, minVramAltGb: 20 },
      { id: "Q3_K_M", sizeGb: 16.5, quality: "compromesso (dimensione stimata)", minRamGb: 24, minVramAltGb: 16 },
      { id: "Q2_K", sizeGb: 12.5, quality: "qualità ridotta, quant estremo", extreme: true, minRamGb: 16, minVramAltGb: 12 },
      { id: "IQ2_XXS", sizeGb: 10.6, quality: "qualità molto ridotta, quant estremo", extreme: true, minRamGb: 16, minVramAltGb: 10 },
    ] },
  { id: "qwen2.5-32b", name: "Qwen2.5-32B-Instruct denso · Q4_K_M ~19,85 GB",
    moe: false, license: "Apache-2.0", fileBase: "qwen2.5-32b-instruct",
    kvGb: 1.0, fixedGb: 0, fixedWeightsGb: 0, layers: 64, minRamRealisticGb: 32,
    quants: [{ id: "Q4_K_M", sizeGb: 19.85, quality: "qualità piena del quant", minRamGb: 32, minVramAltGb: 24 }] },
  { id: "qwen2.5-14b", name: "Qwen2.5-14B-Instruct denso · Q4_K_M ~8,99 GB",
    moe: false, license: "Apache-2.0", fileBase: "qwen2.5-14b-instruct",
    kvGb: 0.75, fixedGb: 0, fixedWeightsGb: 0, layers: 48, minRamRealisticGb: 18,
    quants: [{ id: "Q4_K_M", sizeGb: 8.99, quality: "qualità piena del quant", minRamGb: 18, minVramAltGb: 12 }] },
  { id: "qwen2.5-7b", name: "Qwen2.5-7B-Instruct denso · Q4_K_M ~4,68 GB",
    moe: false, license: "Apache-2.0", fileBase: "qwen2.5-7b-instruct",
    kvGb: 0.26, fixedGb: 0, fixedWeightsGb: 0, layers: 28, minRamRealisticGb: 16,
    quants: [{ id: "Q4_K_M", sizeGb: 4.68, quality: "qualità piena del quant", minRamGb: 16, minVramAltGb: 8 }] },
  { id: "qwen2.5-3b", name: "Qwen2.5-3B-Instruct denso · Q4_K_M ~2,0 GB (stima)",
    moe: false, license: "Apache-2.0", fileBase: "qwen2.5-3b-instruct",
    kvGb: 0.15, fixedGb: 0, fixedWeightsGb: 0, layers: 36, minRamRealisticGb: 8,
    quants: [{ id: "Q4_K_M", sizeGb: 2.0, quality: "qualità piena del quant, dimensione stimata", minRamGb: 8, minVramAltGb: 4 }] },
  { id: "qwen2.5-1.5b", name: "Qwen2.5-1.5B-Instruct denso · Q4_K_M ~1,12 GB",
    moe: false, license: "Apache-2.0", fileBase: "qwen2.5-1.5b-instruct",
    kvGb: 0.13, fixedGb: 0, fixedWeightsGb: 0, layers: 28, minRamRealisticGb: 8,
    quants: [{ id: "Q4_K_M", sizeGb: 1.12, quality: "qualità piena del quant", minRamGb: 8, minVramAltGb: 6 }] },
];
const STRAT_PRESETS: { label: string; ram: number; vram: number;
  ssd?: "nvme" | "sata" | "hdd" | "unknown" }[] = [
  { label: "Francy — RTX 4060 Laptop / i7-13 / 16GB", ram: 16, vram: 8, ssd: "nvme" },
  { label: "8GB senza GPU", ram: 8, vram: 0 },
  { label: "32GB + 12GB", ram: 32, vram: 12 },
  { label: "64GB + 24GB", ram: 64, vram: 24 },
];
const stratModelId = ref("qwen3.6-35b-a3b");
const stratSsd = ref<"nvme" | "sata" | "hdd" | "unknown">("nvme");
const fmt1 = (gb: number) => gb.toFixed(1).replace(".", ",");
const clampStrat = () => {
  ramGb.value = Math.min(128, Math.max(4, Math.round(ramGb.value) || 4));
  vramGb.value = Math.min(48, Math.max(0, Math.round(vramGb.value) || 0));
};
/** Piano tier vero: quant per budget (RAM-2 GB OS + VRAM, gate RAM
 *  realistica per quant), VRAM=fissi+expert caldi (MoE) o layer (densi),
 *  RAM=expert freddi pinnati fino a RAM-2, SSD=resto in mmap. La
 *  "pressione RAM sistema" aggiunge OS, editor/buffer, overhead runtime
 *  e la copia sorgente degli expert caldi che in stile Strata resta in
 *  RAM: è una stima dichiarata, serve a segnalare il paging probabile. */
const stratPlan = computed(() => {
  const model = STRAT_MODELS.find(m => m.id === stratModelId.value) ?? STRAT_MODELS[0]!;
  const ram = ramGb.value, vram = vramGb.value;
  const usableRam = Math.max(0, ram - 2);
  const spillAllowance = stratSsd.value === "nvme" ? 4 : stratSsd.value === "sata" ? 2
    : stratSsd.value === "unknown" ? 1 : 0;
  const footprintOf = (q: StratQuant) => q.sizeGb + model.kvGb;
  const quant = model.quants.find(q =>
    (ram >= q.minRamGb || vram >= q.minVramAltGb)
    && footprintOf(q) <= usableRam + vram + spillAllowance)
    ?? model.quants[model.quants.length - 1]!;
  const footprint = footprintOf(quant);
  const gpuGb = Math.min(vram, footprint);
  const restGb = footprint - gpuGb;
  const ramAllocGb = Math.min(restGb, usableRam);
  const ssdGb = Math.max(0, restGb - ramAllocGb);
  const expertsGb = model.moe ? Math.max(0, quant.sizeGb - model.fixedWeightsGb) : 0;
  const hotGb = model.moe ? Math.max(0, Math.min(expertsGb, vram - model.fixedGb)) : 0;
  const coldGb = Math.max(0, expertsGb - hotGb);
  const overheadGb = 0.6;
  const pressureGb = 2 + 3.5 + restGb + hotGb + overheadGb;
  const pagingGb = Math.max(0, pressureGb - ram);
  const gpuShare = footprint > 0 ? gpuGb / footprint : 0;
  const ssdLabel = { nvme: "NVMe", sata: "SATA", hdd: "HDD", unknown: "sconosciuto" }[stratSsd.value];

  let verdict: { icon: string; label: string };
  if (ssdGb > footprint * 0.25
      || (ssdGb > 0.05 && stratSsd.value === "hdd")
      || (pagingGb > 0.05 && stratSsd.value === "hdd" && gpuShare < 0.95)
      || (model.moe && ram < 12 && vram < 20)
      || (!model.moe && quant.sizeGb > usableRam + vram + 2)) {
    verdict = { icon: "✕", label: "Non consigliato" };
  } else if (quant.extreme
      || (model.moe && ram < quant.minRamGb && vram < quant.minVramAltGb)
      || ssdGb > 0.05
      || (pagingGb > 0.05 && gpuShare < 0.95)) {
    verdict = { icon: "○", label: "Sperimentale lento" };
  } else if (quant.id === "Q3_K_M" || gpuShare < 0.85 || vram === 0
      || (model.moe && ram < 64)) {
    verdict = { icon: "◐", label: "Usabile" };
  } else {
    verdict = { icon: "●", label: "Ottimo" };
  }

  const reasons: string[] = [];
  if (model.moe && ram < 32) {
    reasons.push(`RAM ${ram} GB sotto la fascia realistica del 35B: le review Strata `
      + `indicano 32–52 GB RAM per Q4_K_M. Con ${ram} GB + ${vram} GB VRAM si scende `
      + `a quant estremi: avvio possibile, fluidità non promessa.`);
  }
  if (quant.extreme) {
    reasons.push(`Quant ${quant.id} estremo (${quant.quality}): risposte più deboli `
      + `del modello pieno, è il prezzo per farlo stare in memoria.`);
  } else if (quant.id === "Q3_K_M") {
    reasons.push("Quant Q3_K_M di compromesso: qualità sotto Q4_K_M, dimensione stimata.");
  }
  if (model.moe && vram > 0 && vram < model.fixedGb) {
    reasons.push(`VRAM ${vram} GB sotto i fissi stimati ~${fmt1(model.fixedGb)} GB `
      + `(attention/router/shared expert/KV): parte calda finisce in RAM, più lenta.`);
  }
  if (vram === 0) {
    reasons.push("Nessuna GPU: tutto calcolato da CPU (AVX2/AVX-512 aiutano), "
      + "generazione lenta anche quando il modello sta in RAM.");
  } else if (!model.moe && gpuShare < 0.85 && ssdGb <= 0.05) {
    reasons.push(`Offload parziale: ~${fmt1(gpuGb)} GB in VRAM, resto dei layer in RAM `
      + `calcolati da CPU, più lenti dei layer GPU.`);
  }
  if (model.moe && coldGb > 0.05 && vram > 0) {
    reasons.push(`Expert caldi ~${fmt1(hotGb)} GB in VRAM, expert freddi ~${fmt1(coldGb)} GB `
      + `in RAM da CPU: il ritmo dipende da quanto spesso servono i freddi.`);
  }
  if (ssdGb > 0.05) {
    reasons.push(`~${fmt1(ssdGb)} GB restano su SSD (${ssdLabel}) via mmap/paging: ogni `
      + `miss è latenza disco e letture continue usurano l'SSD`
      + (stratSsd.value === "hdd" ? "; su HDD è praticamente inutilizzabile per chat fluida."
        : stratSsd.value === "sata" ? "; SATA è molto più lento di NVMe per questo uso."
        : stratSsd.value === "unknown" ? "; verifica che sia NVMe, SATA/HDD peggiorano molto."
        : "; NVMe è il caso migliore, resta comunque il tier lento."));
  } else if (pagingGb > 0.05 && gpuShare < 0.95) {
    reasons.push(`Niente spill diretto su SSD nel piano, ma la RAM di sistema stimata `
      + `(~${fmt1(pressureGb)} GB su ${ram}: OS + editor/buffer + expert freddi + copia `
      + `sorgente dei caldi, stima dichiarata) supera la RAM: paging SSD probabile `
      + `se VTool e altre app restano aperti, con lentezza e usura disco.`);
  }
  if (verdict.label === "Ottimo" || verdict.label === "Usabile") {
    reasons.push(ssdGb <= 0.05
      ? "Il footprint stimato sta in VRAM+RAM senza toccare l'SSD: è la fascia per cui la tecnica è pensata."
      : "Spill SSD contenuto nel piano, ma resta il tier da evitare per uso quotidiano.");
  }
  if (verdict.label === "Sperimentale lento" || verdict.label === "Non consigliato") {
    reasons.push(ram >= 16
      ? "Alternativa quotidiana su questo profilo: Qwen2.5-7B Q4_K_M (~4,68 GB, "
        + "Apache-2.0) gira bene con offload GPU; Qwen2.5-14B Q4 (~8,99 GB) con "
        + "offload parziale CPU/GPU. Il 35B resta l'esperimento."
      : "Alternativa quotidiana su questo profilo: Qwen2.5-1.5B Q4_K_M (~1,12 GB, "
        + "Apache-2.0, già nel bundle Full). Modelli più grandi vogliono più RAM/VRAM.");
  }

  const nCpuMoe = model.moe && expertsGb > 0
    ? Math.round((coldGb / expertsGb) * model.layers) : 0;
  const ngl = vram === 0 ? 0
    : model.moe || gpuGb >= footprint - 0.01 ? 99
    : Math.max(1, Math.round(((vram - model.kvGb) / quant.sizeGb) * model.layers));
  const file = `${model.fileBase}-${quant.id.toLowerCase()}.gguf`;
  const llamaCommand = `llama-cli -m models/${file}`
    + (model.moe ? ` --n-cpu-moe ${nCpuMoe}` : "")
    + ` -ngl ${ngl} --ctx-size 8192 --flash-attn on --cache-type-k q8_0`
    + ` --cache-type-v q8_0 -t 8 -b 512 --mmap`;
  const vtoolCommand = `vtool-cli models plan --ram-gb ${ram} --vram-gb ${vram}`
    + ` --ssd ${stratSsd.value} --model ${model.id}`;
  return { model, quant, footprint, usableRam, gpuGb, ramAllocGb, ssdGb,
    hotGb, coldGb, pressureGb, pagingGb, gpuShare, verdict, reasons,
    nCpuMoe, ngl, llamaCommand, vtoolCommand, ssdLabel };
});

/* Modalità d'uso sull'hardware confermato di Francy: RTX 4060 Laptop
 * 8 GB VRAM, 16 GB RAM, i7 13a gen (AVX2, niente AVX-512: expert freddi
 * e layer CPU senza AVX-512, -t da tarare sui core fisici), SSD NVMe
 * assunto e modificabile nel planner. Budget NETTI calcolati qui:
 * lordi meno riserve (preview/effetti/3D, sistema/app), coerenti col
 * planner Rust: fissi MoE ~3,3 GB, KV q8_0, expert caldi in VRAM e
 * freddi in RAM+mmap. KV/buffer e riserve sono stime prudenti
 * dichiarate, nessuna velocità promessa. Click su una card sincronizza
 * ramGb/vramGb/stratSsd e il modello del planner qui sotto. */
const FRANCY_RAM_GB = 16;
const FRANCY_VRAM_GB = 8;
interface StratModeDef {
  id: "compositing" | "assistente" | "35b-sperimentale";
  title: string; tagline: string;
  reserveVramGb: number; reserveVramNote: string;
  reserveRamGb: number; reserveRamNote: string;
  modelLabel: string; ctx: number;
  /** GB modello allocati in VRAM (pesi+KV/buffer, o fissi+expert caldi). */
  modelVramGb: number; modelVramNote: string;
  /** GB modello allocati in RAM (overhead, o expert freddi+cache mmap). */
  modelRamGb: number; modelRamNote: string;
  stratModelId: string; sharedGpu?: boolean; extreme?: boolean;
  notes: string[]; llamaCommand: string; vtoolCommand: string;
}
const STRAT_MODE_DEFS: StratModeDef[] = [
  { id: "compositing", title: "Compositing · default",
    tagline: "Profilo default all'apertura: componi e chiedi all'AI insieme, la preview ha la precedenza.",
    reserveVramGb: 3.0, reserveVramNote: "preview/effetti/3D (range dichiarato 2,5–3,0 GB, qui il tetto)",
    reserveRamGb: 6.0, reserveRamNote: "sistema + VTool/editor/buffer",
    modelLabel: "Qwen2.5-3B-Instruct Q4_K_M ~2,0 GB (stima, Apache-2.0)",
    ctx: 8192, modelVramGb: 2.45,
    modelVramNote: "pesi ~2,0 + KV q8_0 ctx 8192/buffer ~0,45 GB, tutto nella VRAM residua",
    modelRamGb: 0.5, modelRamNote: "overhead runtime/mmap (stima), pesi in GPU",
    stratModelId: "qwen2.5-3b", sharedGpu: true,
    notes: [
      "Compositing prioritario: se la preview chiede VRAM, è il modello a stringersi, non il render.",
      "Preview 4K o 3D pesante, o OOM VRAM: scendi a Qwen2.5-1.5B Q4_K_M (~1,12 GB, già nel Full) o sposta il modello su CPU.",
      "GPU condivisa col preview: la memoria sta comoda nel budget netto, il calcolo si divide."],
    llamaCommand: "llama-cli -m models/qwen2.5-3b-instruct-q4_k_m.gguf -ngl 99"
      + " --ctx-size 8192 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0"
      + " -t 8 -b 512 --mmap",
    vtoolCommand: "vtool-cli models plan --preset francy --mode compositing" },
  { id: "assistente", title: "Assistente",
    tagline: "Chat AI dedicata, compositing chiuso o leggero: quasi tutta la GPU al modello.",
    reserveVramGb: 0.7, reserveVramNote: "desktop/compositore + preview leggera",
    reserveRamGb: 4.0, reserveRamNote: "sistema + app leggere",
    modelLabel: "Qwen2.5-7B-Instruct Q4_K_M 4,68 GB (Apache-2.0)",
    ctx: 16384, modelVramGb: 5.88,
    modelVramNote: "pesi 4,68 + KV q8_0 ctx 16384/buffer ~1,2 GB (stima prudente) = ~5,9 GB, sotto il budget netto",
    modelRamGb: 0.5, modelRamNote: "overhead runtime/mmap (stima), pesi in GPU",
    stratModelId: "qwen2.5-7b",
    notes: [
      "Quando chiudi o alleggerisci il compositing: modello quasi tutto in VRAM, contesto lungo.",
      "Alternativa Q5_K_M ~5,4 GB (stima): totale ~6,6 GB, sta nel budget ma con margine stretto; Q4 resta il consiglio.",
      "Se riapri preview pesante o effetti 3D, torna alla modalità Compositing (3B): il 7B non lascia riserva."],
    llamaCommand: "llama-cli -m models/qwen2.5-7b-instruct-q4_k_m.gguf -ngl 99"
      + " --ctx-size 16384 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0"
      + " -t 8 -b 512 --mmap",
    vtoolCommand: "vtool-cli models plan --preset francy --mode assistente" },
  { id: "35b-sperimentale", title: "35B Sperimentale",
    tagline: "Solo a chiamata esplicita, mai default: Qwen3.6-35B-A3B stratificato GPU/RAM/SSD, esperimento non quotidiano.",
    reserveVramGb: 0.5, reserveVramNote: "solo desktop, preview pesante chiusa",
    reserveRamGb: 2.5, reserveRamNote: "sistema + app leggere, tutto il resto chiuso",
    modelLabel: "Qwen3.6-35B-A3B MoE Q2_K ~12,5 GB (alt. IQ2_XXS ~10,6 GB: più margine, qualità peggiore)",
    ctx: 8192, modelVramGb: 7.5,
    modelVramNote: "attention/KV/expert caldi allocati su tutto il budget netto: margine ~0, tara --n-cpu-moe",
    modelRamGb: 10.1,
    modelRamNote: "expert freddi ~5,9 GB in RAM (calcolo CPU AVX2) + cache mmap/copia sorgente dei caldi ~4,2 GB (stima); resto su SSD NVMe via mmap",
    stratModelId: "qwen3.6-35b-a3b", extreme: true,
    notes: [
      "Lentezza obbligata: expert freddi su CPU e miss su SSD NVMe via mmap; nessuna fluidità promessa, nessun tok/s dichiarato.",
      "Qualità da quant estremo (Q2_K/IQ2_XXS): risposte sensibilmente più deboli del 35B pieno, è il prezzo per farlo stare in 16+8.",
      "Termica laptop: RTX 4060 + i7 insieme scaldano e possono andare in throttling; dipende dal raffreddamento del tuo modello, sessioni brevi e base ventilata aiutano.",
      "Caricatore collegato obbligatorio: a batteria potenza GPU/CPU cala e l'esperimento diventa inutilizzabile.",
      "Chiudi preview pesante e app RAMivore prima di avviarlo: la riserva RAM è solo 2,5 GB, oltre parte il paging su SSD con lentezza e usura disco."],
    llamaCommand: "llama-cli -m models/qwen3.6-35b-a3b-q2_k.gguf --n-cpu-moe 22 -ngl 99"
      + " --ctx-size 8192 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0"
      + " -t 8 -b 512 --mmap",
    vtoolCommand: "vtool-cli models plan --preset francy --mode 35b-sperimentale" },
];
const stratModes = computed(() => STRAT_MODE_DEFS.map(mode => {
  const budgetVramGb = Math.max(0, FRANCY_VRAM_GB - mode.reserveVramGb);
  const budgetRamGb = Math.max(0, FRANCY_RAM_GB - mode.reserveRamGb);
  const freeVramGb = Math.max(0, FRANCY_VRAM_GB - mode.reserveVramGb - mode.modelVramGb);
  const freeRamGb = Math.max(0, FRANCY_RAM_GB - mode.reserveRamGb - mode.modelRamGb);
  const verdict = mode.extreme
    ? { icon: "○", label: "Sperimentale lento obbligato" }
    : mode.modelVramGb > budgetVramGb
      ? { icon: "✕", label: "Non sta nel budget netto" }
      : mode.sharedGpu
        ? { icon: "◐", label: "Usabile — GPU condivisa col compositing" }
        : { icon: "●", label: "Ottimo per questo hardware" };
  return { ...mode, budgetVramGb, budgetRamGb, freeVramGb, freeRamGb, verdict };
}));
// Default scelto da Francy (2026-12-25): Compositing all'apertura,
// assistente piccolo nella VRAM residua; il 35B parte solo se lo
// seleziona esplicitamente ("35B a chiamata"), mai da solo.
const stratModeId = ref<StratModeDef["id"]>("compositing");
const selectedStratMode = computed(() =>
  stratModes.value.find(m => m.id === stratModeId.value) ?? stratModes.value[0]!);
function selectStratMode(mode: (typeof stratModes.value)[number]) {
  stratModeId.value = mode.id;
  ramGb.value = FRANCY_RAM_GB;
  vramGb.value = FRANCY_VRAM_GB;
  stratSsd.value = "nvme";
  stratModelId.value = mode.stratModelId;
  emit("toast", `Modalità ${mode.title}: profilo Francy 16 GB + 8 GB VRAM, SSD NVMe`
    + ` e modello sincronizzati nel planner qui sotto`);
}

/* ------------------------------------------ ottimizzazioni VTool (nostre)
 * Strato originale VTool SOPRA la stratificazione: motore esterno
 * llama.cpp/Strata (MIT), qui solo politiche nostre (profili potenza,
 * governatore, cache expert predittiva, precisione mista, contesto
 * adattivo, speculative con fallback, autotune misurato). Onestà:
 * riducono gli sprechi, NON creano RAM: il 35B su 16+8 resta
 * ○ sperimentale lento. Nessuna tok/s o accuratezza promessa.
 * L'hit-rate qui sotto è una simulazione JS su trace router SINTETICO
 * deterministico dichiarato (seed fisso): confronto relativo tra
 * politiche a parità di slot, non una misura sul modello vero.
 * Agganciato alla modalità selezionata (stratModeId/selectedStratMode):
 * budget netto VRAM e titolo vengono da lì; profilo potenza e slider
 * sono stato locale di questa sezione. Default Studio 35B, coerente
 * con la card 35B Sperimentale selezionata di default. */
type OptProfileId = "silenzioso" | "bilanciato" | "studio-35b";
interface OptProfile {
  id: OptProfileId; title: string; tagline: string;
  /** Cap thread compute sui P-core: dichiarato, da tarare sull'i7 vero. */
  pThreads: number;
  /** Thread E-core per IO/prefetch (mmap, readahead, copia expert). */
  eThreads: number;
  ctxCap: number;
  /** Target governatore utilizzo max CPU/GPU %: target, non garanzia. */
  utilTargetPct: number;
  pauseBackgroundRender: boolean;
  /** Frazione della VRAM residua (budget netto) per la expert cache. */
  expertCacheVramFrac: number;
}
const OPT_PROFILES: OptProfile[] = [
  { id: "silenzioso", title: "Silenzioso",
    tagline: "Ventole e termica prima di tutto: inferenza lenta ma sostenibile a lungo.",
    pThreads: 4, eThreads: 2, ctxCap: 8192, utilTargetPct: 60,
    pauseBackgroundRender: true, expertCacheVramFrac: 0.35 },
  { id: "bilanciato", title: "Bilanciato",
    tagline: "Uso quotidiano (7B Assistente): contesto lungo, render di fondo non fermato.",
    pThreads: 6, eThreads: 2, ctxCap: 16384, utilTargetPct: 80,
    pauseBackgroundRender: false, expertCacheVramFrac: 0.5 },
  { id: "studio-35b", title: "Studio 35B",
    tagline: "Sessione dedicata all'esperimento 35B: tutto il budget netto al modello, contesto corto.",
    pThreads: 8, eThreads: 4, ctxCap: 8192, utilTargetPct: 95,
    pauseBackgroundRender: true, expertCacheVramFrac: 0.65 },
];
const optProfileId = ref<OptProfileId>("studio-35b");
const optProfile = computed(() =>
  OPT_PROFILES.find(p => p.id === optProfileId.value) ?? OPT_PROFILES[2]!);
/** Contesto richiesto dallo slider: l'effettivo è min(richiesto, cap). */
const optCtx = ref(8192);
const optCtxEffective = computed(() => Math.min(optCtx.value, optProfile.value.ctxCap));
const optCtxOverCap = computed(() => optCtx.value > optProfile.value.ctxCap);
/** KV: q8_0 fino a ctx 16384, q4_0 oltre (sul contesto richiesto:
 *  se alzi il cap del profilo, la nota segue già lo slider). */
const optKvQuant = computed(() => (optCtx.value > 16384 ? "q4_0" : "q8_0"));
const optThermalTargetC = ref(83);
function selectOptProfile(id: OptProfileId) {
  optProfileId.value = id;
  optCtx.value = optProfile.value.ctxCap;
  optSlotsOverride.value = null;
}
/* Expert cache: slot derivati dalla VRAM residua = budget netto della
 * modalità selezionata × frazione del profilo. Slot astratto da
 * 160 MB dichiarati (expert aggregato per slot di cache, stima per il
 * confronto relativo, non la dimensione di un singolo expert/layer). */
const OPT_EXPERT_SLOT_MB = 160;
const optResidualVramGb = computed(() =>
  selectedStratMode.value.budgetVramGb * optProfile.value.expertCacheVramFrac);
const optSlotsDerived = computed(() => Math.min(64, Math.max(8,
  Math.round((optResidualVramGb.value * 1024) / OPT_EXPERT_SLOT_MB))));
const optSlotsOverride = ref<number | null>(null);
const optSlots = computed(() => optSlotsOverride.value ?? optSlotsDerived.value);
function onOptSlotsInput(ev: Event) {
  optSlotsOverride.value = Number((ev.target as HTMLInputElement).value);
}
watch(stratModeId, () => { optSlotsOverride.value = null; });

/* Trace router sintetico deterministico: 600 step, 128 expert, top-k 4.
 * Hot set di dominio (52 expert, scelta skewed verso la testa),
 * co-occorrenza (compagni +1/+7 dell'ancora), drift di dominio ogni
 * 150 step (hot set spostato di 18, overlap parziale), ~8% expert
 * freddi casuali. Seed fisso: stesso trace a ogni apertura. */
const OPT_TRACE_STEPS = 600, OPT_EXPERTS = 128, OPT_TOPK = 4;
function buildOptTrace(): number[][] {
  let a = 20261225 >>> 0;
  const rand = () => {
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  const steps: number[][] = [];
  for (let s = 0; s < OPT_TRACE_STEPS; s++) {
    const base = (Math.floor(s / 150) * 18) % OPT_EXPERTS;
    const set = new Set<number>();
    while (set.size < OPT_TOPK) {
      const anchor = (base + Math.floor(52 * Math.pow(rand(), 1.9))) % OPT_EXPERTS;
      set.add(anchor);
      if (set.size < OPT_TOPK) set.add((anchor + 1) % OPT_EXPERTS);
      if (set.size < OPT_TOPK && rand() < 0.75) set.add((anchor + 7) % OPT_EXPERTS);
      if (set.size < OPT_TOPK && rand() < 0.08)
        set.add(Math.floor(rand() * OPT_EXPERTS));
    }
    steps.push([...set].slice(0, OPT_TOPK));
  }
  return steps;
}
const OPT_TRACE = buildOptTrace();
/** LRU classica vs predittiva VTool a parità di slot, stesso trace.
 *  Predittiva: vittima = punteggio minimo tra frequenza con decay
 *  (×0,96/step), prior di dominio (frequenza finestra recente 48 step),
 *  co-occorrenza col passo precedente e freschezza ultimo uso.
 *  Decisioni SOLO da storia passata: statistiche aggiornate dopo lo
 *  step, expert dello step corrente mai sfrattati nello step stesso.
 *  Trace piccolo (2400 accessi): gira in pochi ms, computed memoizzato
 *  sugli slot. Byte = miss × 160 MB/slot dichiarati: relativo. */
const optSim = computed(() => {
  const slots = optSlots.value;
  let total = 0;
  const lruCache = new Map<number, true>();
  let lruHits = 0;
  for (const step of OPT_TRACE) for (const e of step) {
    total++;
    if (lruCache.has(e)) { lruHits++; lruCache.delete(e); lruCache.set(e, true); }
    else {
      if (lruCache.size >= slots) {
        const victim = lruCache.keys().next().value;
        if (victim !== undefined) lruCache.delete(victim);
      }
      lruCache.set(e, true);
    }
  }
  const cache = new Set<number>();
  const freq = new Float64Array(OPT_EXPERTS);
  const win = new Float64Array(OPT_EXPERTS);
  const last = new Int32Array(OPT_EXPERTS).fill(-999);
  const co = Array.from({ length: OPT_EXPERTS }, () => new Float64Array(OPT_EXPERTS));
  const queue: number[][] = [];
  let predHits = 0, prev: number[] = [], t = 0;
  const score = (e: number) => 0.25 * freq[e]! + 3 * (win[e]! / 48)
    + 1.5 * prev.reduce((acc, p) => acc + co[p]![e]!, 0) / Math.max(1, prev.length)
    + 1.2 * Math.exp(-(t - last[e]!) / 24);
  for (const step of OPT_TRACE) {
    const cur = new Set(step);
    for (const e of step) {
      if (cache.has(e)) predHits++;
      else {
        if (cache.size >= slots) {
          let victim = -1, best = Infinity;
          for (const c of cache) {
            if (cur.has(c)) continue;
            const sc = score(c);
            if (sc < best) { best = sc; victim = c; }
          }
          if (victim >= 0) cache.delete(victim);
        }
        cache.add(e);
      }
    }
    for (let i = 0; i < OPT_EXPERTS; i++) freq[i] = freq[i]! * 0.96;
    for (const e of step) { freq[e] = freq[e]! + 1; win[e] = win[e]! + 1; last[e] = t; }
    queue.push(step);
    if (queue.length > 48) for (const e of queue.shift()!) win[e] = win[e]! - 1;
    for (const x of step) for (const y of step)
      if (x !== y) co[x]![y] = co[x]![y]! * 0.95 + 0.05;
    prev = step; t++;
  }
  const lruMiss = total - lruHits, predMiss = total - predHits;
  return {
    slots, total,
    lruHitPct: (lruHits / total) * 100, predHitPct: (predHits / total) * 100,
    lruMiss, predMiss,
    lruGb: (lruMiss * OPT_EXPERT_SLOT_MB) / 1024,
    predGb: (predMiss * OPT_EXPERT_SLOT_MB) / 1024,
    savedPct: lruMiss > 0 ? ((lruMiss - predMiss) / lruMiss) * 100 : 0,
  };
});
const fmtPct1 = (x: number) => `${x.toFixed(1).replace(".", ",")}%`;
/** Tecniche applicate per profilo potenza × modalità selezionata. */
const optTechniques = computed(() => {
  const p = optProfile.value, mode = selectedStratMode.value;
  const moe = mode.id === "35b-sperimentale";
  return [
    { name: "Precisione mista",
      status: moe ? "Attiva (MoE)" : "Parziale (modello denso)",
      detail: moe
        ? `attention/router/shared expert protetti a quant più alta, expert caldi `
          + `quant alta, freddi IQ2_XXS/Q2_K; KV ${optKvQuant.value} a contesto `
          + `richiesto ${optCtx.value} (effettivo ${optCtxEffective.value}).`
        : `niente expert hot/cold in ${mode.title}: pesi Q4_K_M, KV ${optKvQuant.value} `
          + `a contesto richiesto ${optCtx.value} (effettivo ${optCtxEffective.value}); `
          + `la precisione mista per-expert vale solo sul 35B MoE.` },
    { name: "Expert cache predittiva",
      status: moe ? "Attiva (simulazione qui sotto)" : "Solo MoE: qui è scenario",
      detail: `${optSlots.value} slot da VRAM residua ~${fmt1(optResidualVramGb.value)} GB `
        + `(budget netto ${fmt1(mode.budgetVramGb)} GB × ${fmtPct1(p.expertCacheVramFrac * 100)} `
        + `del profilo ${p.title}); punteggio da storia passata, mai dal futuro del router.` },
    { name: "Contesto adattivo",
      status: p.id === "silenzioso" ? "Aggressivo" : "Attivo",
      detail: `sliding window + prompt-cache del prefisso stabile + compattazione `
        + `${p.id === "silenzioso" ? "aggressiva" : "a soglia"} + RAG a chunk: il contesto `
        + `effettivo resta ≤ ${optCtxEffective.value} anche con cronologia lunga; `
        + `compattare può perdere dettagli, è un compromesso dichiarato.` },
    { name: "Speculative decoding",
      status: p.id === "silenzioso" ? "Limitato (termica)" : "Se supportato, con fallback",
      detail: p.id === "silenzioso"
        ? "solo n-gram leggero: un draft model acceso scalda e annulla il profilo silenzioso."
        : "MTP se il modello/motore lo supporta, altrimenti draft piccolo o n-gram; "
          + "verifica sempre del modello target, fallback automatico se il draft "
          + "rallenta o il motore non lo espone. Nessun guadagno promesso." },
    { name: "CPU ibrida P/E-core + flash-attention + mmap",
      status: "Attiva",
      detail: `compute su ${p.pThreads} thread P-core (cap dichiarato, da tarare), `
        + `IO/prefetch su ${p.eThreads} thread E-core; flash-attention on; mmap con `
        + `readahead ${p.id === "studio-35b" ? "aggressivo ma limitato (prefetch expert probabili)"
          : p.id === "silenzioso" ? "minimo (meno letture SSD, più attesa sui miss)"
          : "moderato"}; expert freddi AVX2 senza AVX-512 sull'i7-13.` },
    { name: "Governatore termico/utilizzo",
      status: "Attivo (target dichiarati)",
      detail: `target GPU ${optThermalTargetC.value}°C e utilizzo max ${p.utilTargetPct}% `
        + `CPU/GPU: sopra target riduce in ordine thread, contesto e cache; render `
        + `background ${p.pauseBackgroundRender ? "in pausa durante l'inferenza" : "non fermato (priorità bassa)"}; `
        + `a batteria avvisa di collegare il caricatore. Target del governatore, `
        + `non garanzia: dipende da raffreddamento e firmware del laptop.` },
  ];
});
const OPT_AUTOTUNE_CMD = "vtool-cli models autotune-plan --ram-gb 16 --vram-gb 8";
const OPT_SCORE_CMD = "vtool-cli models score risultati.json";

/* ---------------------------------------------------------- produzione
 * La UI prepara coda e manifest veri (download JSON reali); il render
 * vero lo fanno vtool-cli timeline-render e l'FFmpeg del bundle Full.
 * Nessuna barra di progresso finta. */
type RenderFormat = "png-sequence" | "mp4-h264" | "prores-like" | "gif";
const RENDER_FORMATS: { id: RenderFormat; label: string; ext: string; note: string }[] = [
  { id: "png-sequence", label: "Sequenza PNG", ext: "png", note: "Frame singoli, massima qualità" },
  { id: "mp4-h264", label: "MP4 H.264 (via FFmpeg pack)", ext: "mp4",
    note: "Richiede il pack FFmpeg con encoder H.264 disponibile: se manca, la CLI lo segnala" },
  { id: "prores-like", label: "ProRes-like (MOV)", ext: "mov", note: "Intermedio di montaggio pesante" },
  { id: "gif", label: "GIF animata", ext: "gif", note: "Anteprime leggere e loop" },
];
interface RenderJob {
  id: string; name: string; format: RenderFormat; width: number; height: number;
  fps: number; inSec: number; outSec: number; frames: number;
  status: "pronto-cli"; cli: string; createdAt: string;
}
const renderJobs = ref<RenderJob[]>([]);
const jobName = ref("");
const jobFormat = ref<RenderFormat>("mp4-h264");
const jobResolution = ref(`${project.value.width}x${project.value.height}`);
const jobFps = ref(project.value.fps);
const jobRange = ref<"intera" | "playhead-fine" | "selezione">("intera");
function jobRangeSeconds(): { inSec: number; outSec: number } {
  if (jobRange.value === "playhead-fine")
    return { inSec: r3(playhead.value), outSec: r3(duration.value) };
  if (jobRange.value === "selezione" && sel.value)
    return { inSec: r3(sel.value.clip.start), outSec: r3(sel.value.clip.start + sel.value.clip.duration) };
  return { inSec: 0, outSec: r3(duration.value) };
}
function addRenderJob() {
  const [width, height] = jobResolution.value.split("x").map(Number);
  const { inSec, outSec } = jobRangeSeconds();
  const format = RENDER_FORMATS.find(f => f.id === jobFormat.value) ?? RENDER_FORMATS[0]!;
  const name = jobName.value.trim() || `${project.value.name} · render ${renderJobs.value.length + 1}`;
  const outFile = format.id === "png-sequence"
    ? `render/${slug(name)}/frame-%05d.png` : `render/${slug(name)}.${format.ext}`;
  const cli = `vtool-cli timeline-render ${fileBase()}.vtoolproj --format ${format.id}`
    + ` --width ${width} --height ${height} --fps ${jobFps.value}`
    + ` --in ${inSec} --out ${outSec} --out-file ${outFile}`;
  renderJobs.value.push({
    id: uid(), name, format: format.id, width: width!, height: height!,
    fps: jobFps.value, inSec, outSec,
    frames: Math.max(1, Math.round((outSec - inSec) * jobFps.value)),
    status: "pronto-cli", cli, createdAt: new Date().toISOString(),
  });
  jobName.value = "";
  emit("toast", `Job "${name}" in coda: pronto da renderizzare con la CLI (la UI non renderizza)`);
}
function removeRenderJob(id: string) {
  renderJobs.value = renderJobs.value.filter(j => j.id !== id);
}
function exportRenderQueue() {
  download("render-queue.json", JSON.stringify({
    version: 1, generatedAt: new Date().toISOString(),
    project: { name: project.value.name, file: `${fileBase()}.vtoolproj`,
      width: project.value.width, height: project.value.height, fps: project.value.fps },
    note: "Coda preparata dalla UI: il render vero lo esegue vtool-cli timeline-render "
      + "con l'FFmpeg del bundle Full. Esporta prima il progetto .vtoolproj accanto a questo file.",
    jobs: renderJobs.value,
  }, null, 2));
  emit("toast", `render-queue.json scaricato (${renderJobs.value.length} job)`);
}
/* Proxy e cache: impostazioni locali oneste, lavoro vero a FFmpeg/Rust. */
const proxyOn = ref(false);
const proxyResolution = ref("960x540");
const cacheMb = ref(512);
const previewCacheClears = ref(0);
const lastCacheClear = ref("");
/** Stima capacità: frame preview 960x540 RGBA che entrano nella cache scelta. */
const cacheFramesEstimate = computed(() =>
  Math.floor((cacheMb.value * 1024 * 1024) / (960 * 540 * 4)));
function clearPreviewCache() {
  previewCacheClears.value += 1;
  lastCacheClear.value = new Date().toLocaleTimeString("it-IT");
  draw(); // ridisegna davvero la preview dal progetto corrente
  emit("toast", "Cache preview UI svuotata e frame ridisegnato "
    + "(la cache LRU del motore Rust render.rs non è esposta al browser)");
}
/* Collect files: manifest portabile scaricabile con media/effetti/font. */
function allClipsRecursive(clips: Clip[]): Clip[] {
  return clips.flatMap(c => [c, ...allClipsRecursive(c.children ?? [])]);
}
function exportCollectManifest() {
  const clips = project.value.tracks.flatMap(t =>
    allClipsRecursive(t.clips).map(clip => ({ track: t.name, trackKind: t.kind, clip })));
  const effectCounts = new Map<string, number>();
  for (const { clip } of clips)
    for (const fxItem of clip.effects)
      effectCounts.set(fxItem.kind, (effectCounts.get(fxItem.kind) ?? 0) + 1);
  download(`${fileBase()}-collect.json`, JSON.stringify({
    version: 1, generatedAt: new Date().toISOString(),
    note: "Manifest portabile: copia i file media veri accanto al .vtoolproj "
      + "(cartella media/). Qui le clip demo non hanno file collegati: i percorsi "
      + "sono gli stessi segnaposto dell'export OTIO.",
    projectFile: `${fileBase()}.vtoolproj`,
    project: project.value,
    media: clips.map(({ track, trackKind, clip }) => ({
      name: clip.name, kind: clip.kind, track, trackKind,
      start: clip.start, duration: clip.duration, sourceIn: clip.sourceIn,
      path: clip.kind === "media" || clip.kind === "compound"
        ? `media/${slug(clip.name)}.mov` : `vtool://${clip.kind}/${slug(clip.name)}`,
      effects: clip.effects.map(e => e.kind),
    })),
    effectsUsed: [...effectCounts.entries()].map(([kind, count]) => ({
      kind, label: effectDef(kind)?.label ?? kind, count,
    })),
    suggestedFonts: ["Inter", "Montserrat", "JetBrains Mono", "Playfair Display",
      "Oswald", "Bebas Neue"],
    fontsNote: "Font liberi SIL OFL del pack LUT + font: suggeriti, non incorporati nel manifest.",
  }, null, 2));
  emit("toast", `Manifest collect scaricato (${clips.length} clip, ${effectCounts.size} tipi di effetto)`);
}
/* Versioni autosave locali: snapshot progetto in localStorage, max 10,
 * chiave separata dall'autosave esistente (che resta intatto). */
const VERSIONS_KEY = "vtool-composite-versions-v1";
interface ProjectVersion { id: string; createdAt: string; name: string; snapshot: string }
function loadVersions(): ProjectVersion[] {
  try {
    const parsed = JSON.parse(localStorage.getItem(VERSIONS_KEY) ?? "[]") as ProjectVersion[];
    return Array.isArray(parsed)
      ? parsed.filter(v => v && typeof v.snapshot === "string").slice(0, 10) : [];
  } catch { return []; }
}
const projectVersions = ref<ProjectVersion[]>(loadVersions());
function persistVersions(): boolean {
  try {
    localStorage.setItem(VERSIONS_KEY, JSON.stringify(projectVersions.value));
    return true;
  } catch { return false; }
}
function saveVersion(manual: boolean) {
  const snapshot = JSON.stringify(project.value);
  if (projectVersions.value[0]?.snapshot === snapshot) {
    if (manual) emit("toast", "Nessuna modifica dall'ultima versione salvata");
    return;
  }
  projectVersions.value = [{
    id: uid(), createdAt: new Date().toISOString(),
    name: project.value.name, snapshot,
  }, ...projectVersions.value].slice(0, 10);
  const ok = persistVersions();
  if (manual) emit("toast", ok
    ? `Versione salvata (${projectVersions.value.length}/10 in localStorage)`
    : "Versione non salvata: localStorage pieno o non disponibile");
}
let versionTimer: ReturnType<typeof setTimeout> | undefined;
watch(project, () => {
  // Snapshot automatico dopo 60 s senza modifiche (solo se cambiato).
  clearTimeout(versionTimer);
  versionTimer = setTimeout(() => saveVersion(false), 60_000);
}, { deep: true });
function restoreVersion(version: ProjectVersion) {
  commit(); // lo stato attuale resta raggiungibile con Undo
  restore(version.snapshot);
  commit();
  void nextTick(draw);
  emit("toast", `Versione del ${fmtDateTime(version.createdAt)} ripristinata (Undo per tornare indietro)`);
}
function deleteVersion(id: string) {
  projectVersions.value = projectVersions.value.filter(v => v.id !== id);
  persistVersions();
}
const fmtDateTime = (iso: string) => new Date(iso).toLocaleString("it-IT", {
  day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit", second: "2-digit",
});
const versionSizeKb = (version: ProjectVersion) =>
  Math.max(1, Math.round(version.snapshot.length / 1024));


/* ==================================================== PACCHETTI OPZIONALI
 * Modello Godot: core leggero installabile da solo, pacchetti grandi come
 * asset di release separati (fuori dal repo), download solo se servono.
 * Voci e stime allineate al manifest Rust embedded del pack manager
 * (vtool-cli packs list/plan/verify). Stato onesto: tutto "pianificato",
 * nessun asset pubblicato, nessun URL/download finto in questa UI. */
interface OptionalPack {
  id: string; name: string; category: string; sizeMb: number;
  /** Ordine greedy del piano automatico (1 = si prende per primo). */
  priority: number; desc: string;
}
const OPTIONAL_PACKS: OptionalPack[] = [
  { id: "ffmpeg-windows-x64", name: "FFmpeg BtbN LGPL Windows x64", category: "Motore media",
    sizeMb: 180, priority: 1,
    desc: "Build statica BtbN variante LGPL-3.0 (senza libx264) per export e proxy su Windows x64." },
  { id: "ffmpeg-linux-x64", name: "FFmpeg BtbN LGPL Linux x64", category: "Motore media",
    sizeMb: 170, priority: 2,
    desc: "Build statica BtbN variante LGPL-3.0 (senza libx264) per export e proxy su Linux x64." },
  { id: "template-preset", name: "Template titoli e preset", category: "Contenuti",
    sizeMb: 120, priority: 3,
    desc: "Titoli animati, preset effetti e transizioni pronti da personalizzare." },
  { id: "lut-font", name: "LUT + font liberi", category: "Colore e tipografia",
    sizeMb: 60, priority: 4,
    desc: "LUT originali per la color e font SIL OFL (Montserrat, Inter, JetBrains Mono, Playfair, Oswald, Bebas Neue)." },
  { id: "progetti-esempio", name: "Progetti esempio", category: "Contenuti",
    sizeMb: 80, priority: 5,
    desc: "Progetti di esempio completi per studiare timeline, nodi e scena 3D." },
  { id: "documentazione-offline", name: "Documentazione offline", category: "Documentazione",
    sizeMb: 40, priority: 6,
    desc: "Manuale e riferimento consultabili senza connessione." },
  { id: "ai-matting", name: "AI scontorno U2-Net ONNX", category: "AI locale",
    sizeMb: 168, priority: 7,
    desc: "U2-Net Apache-2.0 per scontorno e maschere automatiche, senza cloud (niente bria-rmbg CC BY-NC)." },
  { id: "ai-trascrizione-whisper", name: "AI trascrizione Whisper small q5_1", category: "AI locale",
    sizeMb: 190, priority: 8,
    desc: "ggml-small-q5_1 MIT multilingue per trascrizione e sottotitoli automatici, anche in italiano." },
  { id: "ai-upscale", name: "AI upscale Real-ESRGAN", category: "AI locale",
    sizeMb: 45, priority: 9,
    desc: "Real-ESRGAN ncnn-vulkan BSD-3 con modelli x4plus per clip a bassa risoluzione." },
  { id: "ai-chat-qwen-gguf", name: "AI chat Qwen2.5-1.5B GGUF Q4_K_M", category: "AI locale",
    sizeMb: 1120, priority: 10,
    desc: "Qwen2.5-1.5B-Instruct GGUF Q4_K_M Apache-2.0 per assistente locale: il più pesante del catalogo, nel bundle Full." },
];
const PACK_BUDGETS_MB = [512, 999, 1536, 2147];
/** Scala fissa della barra: massimo selezionabile (stime, entrambe le
 *  build FFmpeg incluse) 2.173 MB. Tacca bundle = limite asset GitHub
 *  Release 2 GiB = 2.147 MB decimali: il bundle Full per singola
 *  piattaforma sta sotto quel limite. */
const PACK_BAR_MAX_MB = 2400;
const PACK_BUNDLE_MB = 2147;
const packBudgetMb = ref(999);
/** Greedy per priorità: prende un pacchetto se ci sta nel budget, altrimenti
 *  lo salta e prova i successivi (ffmpeg > template > LUT/font > esempi >
 *  docs > AI matting > trascrizione > upscale > chat). */
function autoPlanPackIds(budgetMb: number): string[] {
  let total = 0;
  const ids: string[] = [];
  for (const pack of [...OPTIONAL_PACKS].sort((a, b) => a.priority - b.priority)) {
    if (total + pack.sizeMb <= budgetMb) { ids.push(pack.id); total += pack.sizeMb; }
  }
  return ids;
}
/** Selezione iniziale = piano automatico a 999 MB, liberamente modificabile. */
const selectedPackIds = ref<string[]>(autoPlanPackIds(999));
const selectedPacks = computed(() =>
  OPTIONAL_PACKS.filter(p => selectedPackIds.value.includes(p.id)));
const packTotalMb = computed(() =>
  selectedPacks.value.reduce((sum, p) => sum + p.sizeMb, 0));
const packRemainingMb = computed(() => packBudgetMb.value - packTotalMb.value);
const packBudgetPct = computed(() =>
  Math.round((packTotalMb.value / packBudgetMb.value) * 100));
const packFillPct = computed(() =>
  (Math.min(packTotalMb.value, packBudgetMb.value) / PACK_BAR_MAX_MB) * 100);
const packOverPct = computed(() =>
  (Math.max(0, packTotalMb.value - packBudgetMb.value) / PACK_BAR_MAX_MB) * 100);
const packBudgetMarkerPct = computed(() => (packBudgetMb.value / PACK_BAR_MAX_MB) * 100);
const packBundleMarkerPct = (PACK_BUNDLE_MB / PACK_BAR_MAX_MB) * 100;
const packCategorySummary = computed(() =>
  [...new Set(OPTIONAL_PACKS.map(p => p.category))].map(category => {
    const inCategory = OPTIONAL_PACKS.filter(p => p.category === category);
    const chosen = inCategory.filter(p => selectedPackIds.value.includes(p.id));
    return {
      category,
      selectedCount: chosen.length,
      totalCount: inCategory.length,
      sizeMb: chosen.reduce((sum, p) => sum + p.sizeMb, 0),
    };
  }));
function fmtPackMb(mb: number): string {
  return mb >= 1000 ? `${(mb / 1000).toFixed(2).replace(".", ",")} GB` : `${mb} MB`;
}
function applyAutoPackPlan() {
  selectedPackIds.value = autoPlanPackIds(packBudgetMb.value);
  emit("toast", `Piano automatico: ${selectedPackIds.value.length} pacchetti, `
    + `~${packTotalMb.value} MB stimati su budget ${packBudgetMb.value} MB `
    + `(asset pianificati, nessun download attivo)`);
}
function clearPackSelection() { selectedPackIds.value = []; }

/* ============================================================ VISTA NODI */
type PortType = "image" | "matte" | "value";
interface NodePort { id: string; label: string; type: PortType }
interface NodeDef {
  label: string; inputs: NodePort[]; outputs: NodePort[];
  amountLabel?: string; amountMin?: number; amountMax?: number; amountDef?: number;
  amount2Label?: string; amount2Min?: number; amount2Max?: number; amount2Def?: number;
}
const img = (id: string, label: string): NodePort => ({ id, label, type: "image" });
const NODE_W = 150;
const NODE_DEFS: Record<string, NodeDef> = {
  media: { label: "Source · Media", inputs: [], outputs: [img("image", "Image")],
    amountLabel: "Opacità", amountMin: 0, amountMax: 100, amountDef: 100 },
  solid: { label: "Source · Solido/Gradiente", inputs: [], outputs: [img("image", "Image")],
    amountLabel: "Opacità", amountMin: 0, amountMax: 100, amountDef: 85 },
  title: { label: "Source · Titolo", inputs: [], outputs: [img("image", "Image")],
    amountLabel: "Dimensione testo", amountMin: 40, amountMax: 170, amountDef: 100 },
  effect: { label: "Effect · Glow", inputs: [img("image", "Image")], outputs: [img("image", "Image")],
    amountLabel: "Intensità", amountMin: 0, amountMax: 100, amountDef: 50,
    amount2Label: "Raggio", amount2Min: 0, amount2Max: 100, amount2Def: 45 },
  grade: { label: "Grade B/N", inputs: [img("image", "Image")], outputs: [img("image", "Image")],
    amountLabel: "Luminosità (50 = neutro)", amountMin: 0, amountMax: 100, amountDef: 54,
    amount2Label: "Contrasto (50 = neutro)", amount2Min: 0, amount2Max: 100, amount2Def: 58 },
  keyer: { label: "Keyer luma", inputs: [img("image", "Image")],
    outputs: [img("image", "Image"), { id: "matte", label: "Matte", type: "matte" }],
    amountLabel: "Soglia luma", amountMin: 0, amountMax: 100, amountDef: 45,
    amount2Label: "Morbidezza", amount2Min: 0, amount2Max: 100, amount2Def: 30 },
  blur: { label: "Blur", inputs: [img("image", "Image")], outputs: [img("image", "Image")],
    amountLabel: "Raggio", amountMin: 0, amountMax: 100, amountDef: 40 },
  transform: { label: "Transform", inputs: [img("image", "Image")], outputs: [img("image", "Image")],
    amountLabel: "Scala %", amountMin: 20, amountMax: 220, amountDef: 100,
    amount2Label: "Rotazione °", amount2Min: -180, amount2Max: 180, amount2Def: 0 },
  mask: { label: "Mask", inputs: [img("image", "Image"), { id: "matte", label: "Matte", type: "matte" }],
    outputs: [img("image", "Image")],
    amountLabel: "Opacità maschera", amountMin: 0, amountMax: 100, amountDef: 100 },
  merge: { label: "Merge A/B", inputs: [img("a", "A · fondo"), img("b", "B · sopra")],
    outputs: [img("image", "Image")],
    amountLabel: "Opacità B", amountMin: 0, amountMax: 100, amountDef: 100 },
  output: { label: "Output", inputs: [img("image", "Image")], outputs: [] },
};
interface GraphNode {
  id: string; kind: string; label: string; x: number; y: number;
  amount: number; amount2: number; color: string; text: string; blend: string;
}
interface GraphEdge { id: string; from: string; fromPort: string; to: string; toPort: string }
function makeNode(kind: string, label: string, x: number, y: number,
                  extra: Partial<GraphNode> = {}): GraphNode {
  const def = NODE_DEFS[kind]!;
  return {
    id: extra.id ?? uid(), kind, label, x, y,
    amount: extra.amount ?? def.amountDef ?? 50,
    amount2: extra.amount2 ?? def.amount2Def ?? 0,
    color: extra.color ?? "#a3a3a3", text: extra.text ?? "", blend: extra.blend ?? "normal",
  };
}
function demoGraph(): { nodes: GraphNode[]; edges: GraphEdge[] } {
  const nodes = [
    makeNode("media", "Media · Città", 20, 46, { id: "node-media" }),
    makeNode("keyer", "Keyer luma", 205, 46, { id: "node-keyer" }),
    makeNode("grade", "Grade B/N", 390, 46, { id: "node-grade" }),
    makeNode("effect", "Glow", 575, 46, { id: "node-glow" }),
    makeNode("solid", "Solido · gradiente", 205, 300, { id: "node-solid", color: "#737373" }),
    makeNode("merge", "Merge A/B", 575, 215, { id: "node-merge" }),
    makeNode("title", "Titolo matte", 390, 400,
      { id: "node-title", color: "#f5f5f5", text: "VTOOL\nNODI" }),
    makeNode("mask", "Mask", 760, 215, { id: "node-mask" }),
    makeNode("output", "Output", 760, 400, { id: "node-output" }),
  ];
  const edge = (from: string, fromPort: string, to: string, toPort: string): GraphEdge =>
    ({ id: uid(), from, fromPort, to, toPort });
  return {
    nodes,
    edges: [
      edge("node-media", "image", "node-keyer", "image"),
      edge("node-keyer", "image", "node-grade", "image"),
      edge("node-grade", "image", "node-glow", "image"),
      edge("node-glow", "image", "node-merge", "b"),
      edge("node-solid", "image", "node-merge", "a"),
      edge("node-merge", "image", "node-mask", "image"),
      edge("node-title", "image", "node-mask", "matte"),
      edge("node-mask", "image", "node-output", "image"),
    ],
  };
}
function loadGraph(): { nodes: GraphNode[]; edges: GraphEdge[] } {
  try {
    const saved = localStorage.getItem("vtool-nodes-v1");
    if (saved) {
      const parsed = JSON.parse(saved) as { nodes: GraphNode[]; edges: GraphEdge[] };
      if (Array.isArray(parsed.nodes) && parsed.nodes.length && Array.isArray(parsed.edges))
        return parsed;
    }
  } catch { /* grafo salvato illeggibile: demo */ }
  return demoGraph();
}
const initialGraph = loadGraph();
const graphNodes = ref<GraphNode[]>(initialGraph.nodes);
const graphEdges = ref<GraphEdge[]>(initialGraph.edges);
const selectedNodeId = ref<string | null>("node-merge");
const selectedEdgeId = ref<string | null>(null);
const newNodeKind = ref("blur");
const nodesCanvas = ref<HTMLCanvasElement | null>(null);
const pendingPort = ref<{ nodeId: string; portId: string; dir: "in" | "out"; type: PortType } | null>(null);
const nodeMouse = ref({ x: 0, y: 0 });
const selNode = computed(() => graphNodes.value.find(n => n.id === selectedNodeId.value) ?? null);
const selEdge = computed(() => graphEdges.value.find(e => e.id === selectedEdgeId.value) ?? null);
watch([graphNodes, graphEdges], () => {
  try {
    localStorage.setItem("vtool-nodes-v1",
      JSON.stringify({ nodes: graphNodes.value, edges: graphEdges.value }));
  } catch { /* storage non disponibile */ }
  drawNodesPreview();
}, { deep: true });

function nodeHeight(node: GraphNode): number {
  const def = NODE_DEFS[node.kind]!;
  return 46 + Math.max(def.inputs.length, def.outputs.length, 1) * 22;
}
function portPos(node: GraphNode, dir: "in" | "out", portId: string) {
  const def = NODE_DEFS[node.kind]!;
  const list = dir === "in" ? def.inputs : def.outputs;
  const idx = Math.max(0, list.findIndex(p => p.id === portId));
  return { x: dir === "in" ? node.x : node.x + NODE_W, y: node.y + 52 + idx * 22 };
}
function bezier(x1: number, y1: number, x2: number, y2: number): string {
  const dx = Math.max(42, Math.abs(x2 - x1) * 0.45);
  return `M ${x1} ${y1} C ${x1 + dx} ${y1}, ${x2 - dx} ${y2}, ${x2} ${y2}`;
}
function edgePath(edge: GraphEdge): string {
  const from = graphNodes.value.find(n => n.id === edge.from);
  const to = graphNodes.value.find(n => n.id === edge.to);
  if (!from || !to) return "";
  const a = portPos(from, "out", edge.fromPort);
  const b = portPos(to, "in", edge.toPort);
  return bezier(a.x, a.y, b.x, b.y);
}
function edgeIsMatte(edge: GraphEdge): boolean {
  const from = graphNodes.value.find(n => n.id === edge.from);
  return NODE_DEFS[from?.kind ?? ""]?.outputs
    .find(p => p.id === edge.fromPort)?.type === "matte";
}
function svgPoint(e: PointerEvent) {
  const svg = (e.currentTarget as Element).closest("svg");
  const rect = svg?.getBoundingClientRect();
  if (!rect) return { x: 0, y: 0 };
  return {
    x: (e.clientX - rect.left) / rect.width * 980,
    y: (e.clientY - rect.top) / rect.height * 560,
  };
}
let nodeDrag: { id: string; dx: number; dy: number } | null = null;
function onNodePointerDown(e: PointerEvent, node: GraphNode) {
  selectedNodeId.value = node.id;
  selectedEdgeId.value = null;
  const p = svgPoint(e);
  nodeDrag = { id: node.id, dx: p.x - node.x, dy: p.y - node.y };
  (e.currentTarget as Element).setPointerCapture?.(e.pointerId);
}
function onGraphPointerMove(e: PointerEvent) {
  const p = svgPoint(e);
  nodeMouse.value = p;
  if (!nodeDrag) return;
  const node = graphNodes.value.find(n => n.id === nodeDrag!.id);
  if (!node) return;
  node.x = Math.round(clamp(p.x - nodeDrag.dx, 0, 980 - NODE_W));
  node.y = Math.round(clamp(p.y - nodeDrag.dy, 0, 560 - nodeHeight(node)));
}
function createsCycle(fromId: string, toId: string): boolean {
  const stack = [toId];
  const seen = new Set<string>();
  while (stack.length) {
    const current = stack.pop()!;
    if (current === fromId) return true;
    if (seen.has(current)) continue;
    seen.add(current);
    for (const e of graphEdges.value) if (e.from === current) stack.push(e.to);
  }
  return false;
}
function onPortPointerDown(e: PointerEvent, node: GraphNode, dir: "in" | "out", port: NodePort) {
  e.stopPropagation();
  selectedNodeId.value = node.id;
  const pending = pendingPort.value;
  if (!pending) {
    pendingPort.value = { nodeId: node.id, portId: port.id, dir, type: port.type };
    emit("toast", dir === "out"
      ? `Porta output "${port.label}" selezionata: ora click su una porta input ${port.type}`
      : `Porta input "${port.label}" selezionata: ora click su una porta output ${port.type}`);
    return;
  }
  if (pending.nodeId === node.id && pending.portId === port.id && pending.dir === dir) {
    pendingPort.value = null;
    return;
  }
  if (pending.dir === dir) {
    pendingPort.value = { nodeId: node.id, portId: port.id, dir, type: port.type };
    return;
  }
  const out = dir === "out"
    ? { nodeId: node.id, portId: port.id, type: port.type }
    : { nodeId: pending.nodeId, portId: pending.portId, type: pending.type };
  const into = dir === "in"
    ? { nodeId: node.id, portId: port.id, type: port.type }
    : { nodeId: pending.nodeId, portId: pending.portId, type: pending.type };
  pendingPort.value = null;
  if (out.type !== into.type) {
    emit("toast", `Connessione rifiutata: tipo ${out.type} non compatibile con input ${into.type}`);
    return;
  }
  if (out.nodeId === into.nodeId) {
    emit("toast", "Connessione rifiutata: un nodo non può collegarsi a se stesso");
    return;
  }
  if (graphEdges.value.some(ed => ed.to === into.nodeId && ed.toPort === into.portId)) {
    emit("toast", "Connessione rifiutata: porta input già collegata (elimina prima il filo)");
    return;
  }
  if (createsCycle(out.nodeId, into.nodeId)) {
    emit("toast", "Connessione rifiutata: creerebbe un ciclo nel grafo");
    return;
  }
  graphEdges.value.push({
    id: uid(), from: out.nodeId, fromPort: out.portId, to: into.nodeId, toPort: into.portId,
  });
  emit("toast", "Nodi collegati");
}
function addNode() {
  const kind = newNodeKind.value;
  const count = graphNodes.value.filter(n => n.kind === kind).length + 1;
  const offset = (graphNodes.value.length % 6) * 26;
  const node = makeNode(kind, `${NODE_DEFS[kind]!.label.split("·").pop()!.trim()} ${count}`,
    60 + offset, 60 + offset,
    kind === "title" ? { text: "Nuovo titolo", color: "#f5f5f5" } : {});
  graphNodes.value.push(node);
  selectedNodeId.value = node.id;
  selectedEdgeId.value = null;
  emit("toast", `Nodo "${node.label}" aggiunto: trascinalo e collega le porte`);
}
function deleteSelectedNodeOrEdge() {
  if (selectedEdgeId.value) {
    graphEdges.value = graphEdges.value.filter(e => e.id !== selectedEdgeId.value);
    selectedEdgeId.value = null;
    emit("toast", "Connessione eliminata");
    return;
  }
  const node = selNode.value;
  if (!node) { emit("toast", "Seleziona un nodo o un filo da eliminare"); return; }
  if (node.kind === "output") { emit("toast", "Il nodo Output non è eliminabile"); return; }
  graphNodes.value = graphNodes.value.filter(n => n.id !== node.id);
  graphEdges.value = graphEdges.value.filter(e => e.from !== node.id && e.to !== node.id);
  selectedNodeId.value = null;
  pendingPort.value = null;
  emit("toast", `Nodo "${node.label}" eliminato con le sue connessioni`);
}
function resetGraph() {
  const demo = demoGraph();
  graphNodes.value = demo.nodes;
  graphEdges.value = demo.edges;
  selectedNodeId.value = "node-merge";
  selectedEdgeId.value = null;
  pendingPort.value = null;
  emit("toast", "Grafo demo ripristinato");
}

/* Valutazione grafo SEMPLIFICATA lato JS per la preview piccola.
 * Il render autorevole è il motore Rust (nodes.rs): qui niente pixel-perfect. */
function nodeCanvas(): [HTMLCanvasElement, CanvasRenderingContext2D] {
  const c = document.createElement("canvas");
  c.width = 480; c.height = 270;
  return [c, c.getContext("2d")!];
}
function checker(ctx: CanvasRenderingContext2D, W: number, H: number) {
  for (let y = 0; y < H; y += 18)
    for (let x = 0; x < W; x += 18) {
      ctx.fillStyle = (x / 18 + y / 18) % 2 ? "#2b2b2b" : "#1c1c1c";
      ctx.fillRect(x, y, 18, 18);
    }
}
function luminanceToAlpha(source: HTMLCanvasElement): HTMLCanvasElement {
  const [c, ctx] = nodeCanvas();
  ctx.drawImage(source, 0, 0);
  const data = ctx.getImageData(0, 0, c.width, c.height);
  for (let i = 0; i < data.data.length; i += 4) {
    const lum = 0.2126 * data.data[i]! + 0.7152 * data.data[i + 1]! + 0.0722 * data.data[i + 2]!;
    data.data[i + 3] = Math.round(clamp(lum, 0, 255)
      * (data.data[i + 3]! / 255));
  }
  ctx.putImageData(data, 0, 0);
  return c;
}
function evalNode(nodeId: string, port: string, seen: Set<string>): HTMLCanvasElement {
  const [out, ctx] = nodeCanvas();
  const W = out.width, H = out.height;
  const node = graphNodes.value.find(n => n.id === nodeId);
  if (!node || seen.has(nodeId)) { checker(ctx, W, H); return out; }
  seen.add(nodeId);
  const input = (portId: string): HTMLCanvasElement | null => {
    const edge = graphEdges.value.find(e => e.to === nodeId && e.toPort === portId);
    return edge ? evalNode(edge.from, edge.fromPort, new Set(seen)) : null;
  };
  const missing = (label: string) => {
    checker(ctx, W, H);
    ctx.fillStyle = "rgba(255,255,255,.75)";
    ctx.font = "600 15px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(label, W / 2, H / 2);
  };
  switch (node.kind) {
    case "media": {
      const rand = rng(hash(node.label));
      const g = ctx.createLinearGradient(0, 0, 0, H);
      g.addColorStop(0, "#8a8a8a"); g.addColorStop(0.6, "#4a4a4a"); g.addColorStop(1, "#181818");
      ctx.globalAlpha = node.amount / 100;
      ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
      ctx.fillStyle = "#ededed";
      ctx.beginPath(); ctx.arc(90 + rand() * 300, 55 + rand() * 60, 30, 0, 7); ctx.fill();
      let x = 0;
      while (x < W) {
        const bw = 30 + rand() * 60, bh = 60 + rand() * 130;
        ctx.fillStyle = gray(24 + rand() * 34);
        ctx.fillRect(x, H - bh, bw, bh);
        x += bw + 5;
      }
      ctx.globalAlpha = 1;
      ctx.fillStyle = "rgba(255,255,255,.9)";
      ctx.font = "600 13px ui-monospace, monospace"; ctx.textAlign = "left";
      ctx.fillText(node.label, 14, H - 14);
      break;
    }
    case "solid": {
      const g = ctx.createLinearGradient(0, 0, W, H);
      g.addColorStop(0, node.color); g.addColorStop(1, "#101010");
      ctx.globalAlpha = node.amount / 100;
      ctx.fillStyle = g; ctx.fillRect(0, 0, W, H);
      break;
    }
    case "title": {
      const lines = (node.text || node.label).split("\n");
      const size = clamp(30 * node.amount / 100, 14, 58);
      ctx.fillStyle = node.color;
      ctx.font = `800 ${size}px Inter, system-ui, sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      lines.forEach((line, i) =>
        ctx.fillText(line, W / 2, H / 2 + (i - (lines.length - 1) / 2) * size * 1.15));
      break;
    }
    case "merge": {
      const a = input("a"), b = input("b");
      if (!a && !b) { missing("Merge: input A/B non collegati"); break; }
      if (a) ctx.drawImage(a, 0, 0);
      if (b) {
        ctx.globalAlpha = node.amount / 100;
        ctx.globalCompositeOperation = BLEND_MAP[node.blend] ?? "source-over";
        ctx.drawImage(b, 0, 0);
      }
      break;
    }
    case "mask": {
      const image = input("image"), matte = input("matte");
      if (!image) { missing("Mask: input Image non collegato"); break; }
      ctx.drawImage(image, 0, 0);
      if (matte) {
        ctx.globalAlpha = node.amount / 100;
        ctx.globalCompositeOperation = "destination-in";
        ctx.drawImage(luminanceToAlpha(matte), 0, 0);
      }
      break;
    }
    case "keyer": {
      const image = input("image");
      if (!image) { missing("Keyer: input non collegato"); break; }
      if (port === "matte") {
        ctx.filter = `grayscale(1) contrast(${(1 + node.amount / 45).toFixed(2)})`;
        ctx.drawImage(image, 0, 0);
        break;
      }
      ctx.drawImage(image, 0, 0);
      const data = ctx.getImageData(0, 0, W, H);
      const threshold = node.amount / 100 * 255;
      const soft = Math.max(8, node.amount2 / 100 * 140);
      for (let i = 0; i < data.data.length; i += 4) {
        const lum = 0.2126 * data.data[i]! + 0.7152 * data.data[i + 1]!
          + 0.0722 * data.data[i + 2]!;
        const keep = clamp((lum - threshold + soft) / (2 * soft), 0, 1);
        data.data[i + 3] = Math.round(data.data[i + 3]! * keep);
      }
      ctx.putImageData(data, 0, 0);
      break;
    }
    default: {
      const image = input("image");
      if (!image) { missing(`${node.label}: input non collegato`); break; }
      if (node.kind === "grade")
        ctx.filter = `brightness(${(node.amount / 50).toFixed(2)}) `
          + `contrast(${(node.amount2 / 50).toFixed(2)}) saturate(0)`;
      else if (node.kind === "blur")
        ctx.filter = `blur(${(node.amount / 100 * 12).toFixed(1)}px)`;
      else if (node.kind === "effect")
        ctx.filter = `brightness(${(1 + node.amount / 260).toFixed(2)}) saturate(0)`;
      if (node.kind === "transform") {
        ctx.translate(W / 2, H / 2);
        ctx.rotate(node.amount2 * Math.PI / 180);
        const s = node.amount / 100;
        ctx.scale(s, s);
        ctx.drawImage(image, -W / 2, -H / 2);
      } else {
        ctx.drawImage(image, 0, 0);
        if (node.kind === "effect") {
          ctx.globalAlpha = node.amount / 100 * 0.75;
          ctx.filter = `blur(${(node.amount2 / 100 * 14).toFixed(1)}px) brightness(1.5)`;
          ctx.globalCompositeOperation = "screen";
          ctx.drawImage(image, 0, 0);
        }
      }
      break;
    }
  }
  return out;
}
function drawNodesPreview() {
  const c = nodesCanvas.value;
  const ctx = c?.getContext("2d");
  if (!c || !ctx) return;
  const output = graphNodes.value.find(n => n.kind === "output");
  ctx.globalCompositeOperation = "source-over";
  ctx.globalAlpha = 1;
  ctx.filter = "none";
  checker(ctx, c.width, c.height);
  if (!output) {
    ctx.fillStyle = "rgba(255,255,255,.8)";
    ctx.font = "600 16px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Nessun nodo Output nel grafo", c.width / 2, c.height / 2);
    return;
  }
  ctx.drawImage(evalNode(output.id, "image", new Set()), 0, 0);
}

/* ============================================================== VISTA 3D */
interface Layer3D {
  id: string; name: string; kind: "plane" | "title" | "null" | "solid";
  parentId?: string; visible: boolean;
  x: number; y: number; z: number; rx: number; ry: number; rz: number;
  scale: number; color: string; text: string;
}
interface Camera3D {
  focal: number; aperture: number; focus: number;
  x: number; y: number; z: number; tx: number; ty: number; tz: number;
}
interface Lights3D { ambient: number; point: number; spot: number }
function demoScene(): { layers: Layer3D[]; camera: Camera3D; lights: Lights3D } {
  return {
    camera: { focal: 35, aperture: 4, focus: 7, x: 0, y: 0.7, z: 7.5, tx: 0, ty: 0.1, tz: 0 },
    lights: { ambient: 42, point: 65, spot: 45 },
    layers: [
      { id: "layer-bg", name: "Sfondo città", kind: "plane", visible: true,
        x: 0, y: 0.2, z: -2.4, rx: 0, ry: 0, rz: 0, scale: 2.5, color: "#6e6e6e", text: "" },
      { id: "layer-null", name: "Null · regia", kind: "null", visible: true,
        x: -0.4, y: 0.75, z: 0.2, rx: 0, ry: 18, rz: 0, scale: 1, color: "#f5f5f5", text: "" },
      { id: "layer-child", name: "Pannello figlio del Null", kind: "plane", parentId: "layer-null",
        visible: true, x: 1.9, y: -0.35, z: 0.5, rx: 0, ry: -12, rz: 4, scale: 0.95,
        color: "#b5b5b5", text: "" },
      { id: "layer-title", name: "Titolo estruso", kind: "title", visible: true,
        x: -1.35, y: -1.0, z: 0.9, rx: -6, ry: 14, rz: 0, scale: 1.05,
        color: "#f2f2f2", text: "VTOOL 3D" },
      { id: "layer-block", name: "Blocco solido", kind: "solid", visible: true,
        x: 2.0, y: 1.15, z: -0.9, rx: 10, ry: -24, rz: 0, scale: 0.8,
        color: "#8c8c8c", text: "" },
    ],
  };
}
function loadScene(): { layers: Layer3D[]; camera: Camera3D; lights: Lights3D } {
  try {
    const saved = localStorage.getItem("vtool-3d-v1");
    if (saved) {
      const parsed = JSON.parse(saved) as ReturnType<typeof demoScene>;
      if (Array.isArray(parsed.layers) && parsed.layers.length && parsed.camera && parsed.lights)
        return parsed;
    }
  } catch { /* scena salvata illeggibile: demo */ }
  return demoScene();
}
const initialScene = loadScene();
const layers3d = ref<Layer3D[]>(initialScene.layers);
const camera3d = ref<Camera3D>(initialScene.camera);
const lights3d = ref<Lights3D>(initialScene.lights);
const selectedLayerId = ref<string | null>("layer-null");
const canvas3d = ref<HTMLCanvasElement | null>(null);
const selLayer3d = computed(() =>
  layers3d.value.find(l => l.id === selectedLayerId.value) ?? null);
const CAMERA_FIELDS: { key: keyof Camera3D; label: string; min: number; max: number; step: number; unit: string }[] = [
  { key: "focal", label: "Focale", min: 14, max: 135, step: 1, unit: "mm" },
  { key: "aperture", label: "Aperture", min: 1.4, max: 16, step: 0.1, unit: "f/" },
  { key: "focus", label: "Focus distance", min: 0.5, max: 16, step: 0.1, unit: "m" },
  { key: "x", label: "Camera X", min: -8, max: 8, step: 0.1, unit: "" },
  { key: "y", label: "Camera Y", min: -4, max: 6, step: 0.1, unit: "" },
  { key: "z", label: "Camera Z", min: 2, max: 15, step: 0.1, unit: "" },
  { key: "tx", label: "Target X", min: -4, max: 4, step: 0.1, unit: "" },
  { key: "ty", label: "Target Y", min: -3, max: 3, step: 0.1, unit: "" },
  { key: "tz", label: "Target Z", min: -4, max: 4, step: 0.1, unit: "" },
];
const LIGHT_FIELDS: { key: keyof Lights3D; label: string }[] = [
  { key: "ambient", label: "Ambient" }, { key: "point", label: "Point (3, 3, 4)" },
  { key: "spot", label: "Spot (−2, 4, 5)" },
];
watch([layers3d, camera3d, lights3d], () => {
  try {
    localStorage.setItem("vtool-3d-v1", JSON.stringify({
      layers: layers3d.value, camera: camera3d.value, lights: lights3d.value,
    }));
  } catch { /* storage non disponibile */ }
  draw3d();
}, { deep: true });
function resetScene() {
  const demo = demoScene();
  layers3d.value = demo.layers;
  camera3d.value = demo.camera;
  lights3d.value = demo.lights;
  selectedLayerId.value = "layer-null";
  emit("toast", "Scena 3D demo ripristinata: muovi il Null e il pannello figlio lo segue");
}
function setParent3d(e: Event) {
  const layer = selLayer3d.value;
  if (!layer) return;
  const parentId = (e.target as HTMLSelectElement).value;
  if (!parentId) { delete layer.parentId; return; }
  let cursor: Layer3D | undefined = layers3d.value.find(l => l.id === parentId);
  while (cursor) {
    if (cursor.id === layer.id) {
      emit("toast", "Parent rifiutato: creerebbe un ciclo nella gerarchia");
      (e.target as HTMLSelectElement).value = layer.parentId ?? "";
      return;
    }
    cursor = layers3d.value.find(l => l.id === cursor!.parentId);
  }
  layer.parentId = parentId;
  emit("toast", `"${layer.name}" ora è figlio di "${layers3d.value.find(l => l.id === parentId)?.name}"`);
}

/* matrici 4x4 row-major, vettori [x,y,z] */
type Vec3 = [number, number, number];
type Mat4 = number[];
const matIdentity = (): Mat4 => [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
function matMul(a: Mat4, b: Mat4): Mat4 {
  const out = new Array(16).fill(0) as number[];
  for (let r = 0; r < 4; r++)
    for (let c = 0; c < 4; c++)
      for (let k = 0; k < 4; k++) out[r * 4 + c]! += a[r * 4 + k]! * b[k * 4 + c]!;
  return out;
}
const matT = (x: number, y: number, z: number): Mat4 =>
  [1,0,0,x, 0,1,0,y, 0,0,1,z, 0,0,0,1];
const matS = (s: number): Mat4 => [s,0,0,0, 0,s,0,0, 0,0,s,0, 0,0,0,1];
function matRx(deg: number): Mat4 {
  const a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  return [1,0,0,0, 0,c,-s,0, 0,s,c,0, 0,0,0,1];
}
function matRy(deg: number): Mat4 {
  const a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  return [c,0,s,0, 0,1,0,0, -s,0,c,0, 0,0,0,1];
}
function matRz(deg: number): Mat4 {
  const a = deg * Math.PI / 180, c = Math.cos(a), s = Math.sin(a);
  return [c,-s,0,0, s,c,0,0, 0,0,1,0, 0,0,0,1];
}
const xformPoint = (m: Mat4, p: Vec3): Vec3 => [
  m[0]! * p[0] + m[1]! * p[1] + m[2]! * p[2] + m[3]!,
  m[4]! * p[0] + m[5]! * p[1] + m[6]! * p[2] + m[7]!,
  m[8]! * p[0] + m[9]! * p[1] + m[10]! * p[2] + m[11]!,
];
const xformDir = (m: Mat4, p: Vec3): Vec3 => [
  m[0]! * p[0] + m[1]! * p[1] + m[2]! * p[2],
  m[4]! * p[0] + m[5]! * p[1] + m[6]! * p[2],
  m[8]! * p[0] + m[9]! * p[1] + m[10]! * p[2],
];
const vSub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const vDot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const vCross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const vNorm = (a: Vec3): Vec3 => {
  const len = Math.hypot(a[0], a[1], a[2]) || 1;
  return [a[0] / len, a[1] / len, a[2] / len];
};
function layerWorldMatrix(layer: Layer3D, seen = new Set<string>()): Mat4 {
  const local = matMul(matT(layer.x, layer.y, layer.z),
    matMul(matRz(layer.rz), matMul(matRy(layer.ry),
      matMul(matRx(layer.rx), matS(layer.scale)))));
  if (!layer.parentId || seen.has(layer.id)) return local;
  seen.add(layer.id);
  const parent = layers3d.value.find(l => l.id === layer.parentId);
  return parent ? matMul(layerWorldMatrix(parent, seen), local) : local;
}
function hexToGrayValue(hex: string): number {
  const n = parseInt(hex.replace("#", ""), 16);
  if (Number.isNaN(n)) return 160;
  return Math.round(0.2126 * (n >> 16 & 255) + 0.7152 * (n >> 8 & 255)
    + 0.0722 * (n & 255));
}

/** Preview 3D: proiezione prospettica vera (view lookAt + perspective da
 *  focale mm), quad trasformati con matrici mondo (parent inclusi),
 *  depth-sort, estrusione semplice, ombra offset. Shading/DOF approssimati. */
function draw3d() {
  const c = canvas3d.value;
  const ctx = c?.getContext("2d");
  if (!c || !ctx) return;
  const W = c.width, H = c.height;
  const cam = camera3d.value;
  const camPos: Vec3 = [cam.x, cam.y, cam.z];
  const forward = vNorm(vSub([cam.tx, cam.ty, cam.tz], camPos));
  const right = vNorm(vCross(forward, [0, 1, 0]));
  const up = vCross(right, forward);
  const focalPx = cam.focal / 36 * W; // sensore 36mm
  const project = (p: Vec3) => {
    const d = vSub(p, camPos);
    const vx = vDot(d, right), vy = vDot(d, up), vz = vDot(d, forward);
    if (vz < 0.12) return null;
    return { x: W / 2 + vx / vz * focalPx, y: H / 2 - vy / vz * focalPx, z: vz };
  };
  const bg = ctx.createLinearGradient(0, 0, 0, H);
  bg.addColorStop(0, "#2e2e2e"); bg.addColorStop(0.62, "#141414"); bg.addColorStop(1, "#070707");
  ctx.filter = "none";
  ctx.globalAlpha = 1;
  ctx.fillStyle = bg;
  ctx.fillRect(0, 0, W, H);
  // griglia pavimento y=-1.6
  ctx.lineWidth = 1;
  for (let i = -8; i <= 8; i++) {
    for (const [a, b] of [
      [[i, -1.6, -8], [i, -1.6, 4]], [[-8, -1.6, i - 2], [8, -1.6, i - 2]],
    ] as [Vec3, Vec3][]) {
      const pa = project(a), pb = project(b);
      if (!pa || !pb) continue;
      ctx.strokeStyle = "rgba(255,255,255,.13)";
      ctx.beginPath(); ctx.moveTo(pa.x, pa.y); ctx.lineTo(pb.x, pb.y); ctx.stroke();
    }
  }
  interface Face {
    pts: { x: number; y: number }[]; depth: number; fill: string;
    layer: Layer3D; blur: number; front: boolean;
  }
  const faces: Face[] = [];
  const shadows: { pts: { x: number; y: number }[] }[] = [];
  const labels: { x: number; y: number; text: string; selected: boolean }[] = [];
  const titleDraws: (() => void)[] = []; // testo DOPO le facce depth-sort
  const pointLight: Vec3 = [3, 3, 4];
  const spotLight: Vec3 = [-2, 4, 5];
  const shade = (layer: Layer3D, world: Mat4, center: Vec3, darkening: number) => {
    const normal = vNorm(xformDir(world, [0, 0, 1]));
    const toPoint = vNorm(vSub(pointLight, center));
    const toSpot = vNorm(vSub(spotLight, center));
    const level = lights3d.value.ambient / 100 * 0.55
      + lights3d.value.point / 100 * Math.abs(vDot(normal, toPoint)) * 0.75
      + lights3d.value.spot / 100 * Math.abs(vDot(normal, toSpot)) * 0.55;
    return gray(hexToGrayValue(layer.color) * clamp(level, 0.06, 1.25) * darkening);
  };
  for (const layer of layers3d.value) {
    if (!layer.visible) continue;
    const world = layerWorldMatrix(layer);
    const center = xformPoint(world, [0, 0, 0]);
    const centerProj = project(center);
    if (layer.kind === "null") {
      if (centerProj) labels.push({
        x: centerProj.x, y: centerProj.y - 14,
        text: layer.name, selected: layer.id === selectedLayerId.value,
      });
      continue;
    }
    const hw = 1, hh = 0.5625;
    const depthExtrude = layer.kind === "title" ? 0.22 : layer.kind === "solid" ? 0.38 : 0;
    const frontLocal: Vec3[] = [
      [-hw, -hh, depthExtrude / 2], [hw, -hh, depthExtrude / 2],
      [hw, hh, depthExtrude / 2], [-hw, hh, depthExtrude / 2]];
    const backLocal = frontLocal.map(p => [p[0], p[1], -depthExtrude / 2] as Vec3);
    const frontWorld = frontLocal.map(p => xformPoint(world, p));
    const backWorld = backLocal.map(p => xformPoint(world, p));
    const frontProj = frontWorld.map(project);
    const backProj = backWorld.map(project);
    if (frontProj.some(p => !p)) continue;
    const depth = frontProj.reduce((n, p) => n + p!.z, 0) / 4;
    const blur = clamp(Math.abs(depth - cam.focus) * (7 / cam.aperture) * 0.32, 0, 6);
    shadows.push({ pts: frontProj.map(p => ({ x: p!.x + 20, y: p!.y + 24 })) });
    faces.push({
      pts: frontProj.map(p => ({ x: p!.x, y: p!.y })), depth,
      fill: shade(layer, world, center, 1), layer, blur, front: true,
    });
    if (depthExtrude > 0 && backProj.every(p => p)) {
      faces.push({
        pts: backProj.map(p => ({ x: p!.x, y: p!.y })), depth: depth + depthExtrude,
        fill: shade(layer, world, center, 0.42), layer, blur, front: false,
      });
      for (let i = 0; i < 4; i++) {
        const j = (i + 1) % 4;
        faces.push({
          pts: [frontProj[i]!, frontProj[j]!, backProj[j]!, backProj[i]!]
            .map(p => ({ x: p.x, y: p.y })),
          depth: depth + depthExtrude / 2,
          fill: shade(layer, world, center, i % 2 ? 0.55 : 0.72),
          layer, blur, front: false,
        });
      }
    }
    if (centerProj) labels.push({
      x: centerProj.x, y: centerProj.y + (layer.kind === "title" ? 34 : 8),
      text: layer.name, selected: layer.id === selectedLayerId.value,
    });
    // testo titolo estruso sulla faccia frontale
    if (layer.kind === "title" && centerProj) {
      const axisA = project(xformPoint(world, [-hw, 0, depthExtrude / 2]));
      const axisB = project(xformPoint(world, [hw, 0, depthExtrude / 2]));
      const angle = axisA && axisB
        ? Math.atan2(axisB.y - axisA.y, axisB.x - axisA.x) : 0;
      const size = clamp(46 * (focalPx / 930) * (6.5 / Math.max(1, depth)) * layer.scale, 13, 74);
      titleDraws.push(() => {
      ctx.save();
      ctx.translate(centerProj.x, centerProj.y);
      ctx.rotate(angle);
      ctx.font = `800 ${size}px Inter, system-ui, sans-serif`;
      ctx.textAlign = "center"; ctx.textBaseline = "middle";
      ctx.fillStyle = "rgba(0,0,0,.75)";
      ctx.fillText(layer.text || layer.name, 3, 4);
      ctx.fillStyle = layer.color;
      ctx.fillText(layer.text || layer.name, 0, 0);
      ctx.restore();
      });
    }
  }
  // ombre offset sotto tutto, poi facce depth-sort dal fondo
  ctx.fillStyle = "rgba(0,0,0,.38)";
  for (const shadow of shadows) {
    ctx.beginPath();
    shadow.pts.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y));
    ctx.closePath(); ctx.fill();
  }
  faces.sort((a, b) => b.depth - a.depth);
  for (const face of faces) {
    ctx.filter = face.blur > 0.4 ? `blur(${face.blur.toFixed(1)}px)` : "none";
    ctx.beginPath();
    face.pts.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y));
    ctx.closePath();
    ctx.fillStyle = face.fill;
    ctx.fill();
    ctx.filter = "none";
    ctx.strokeStyle = face.layer.id === selectedLayerId.value && face.front
      ? "#ffffff" : "rgba(0,0,0,.55)";
    ctx.lineWidth = face.layer.id === selectedLayerId.value && face.front ? 2 : 1;
    if (face.layer.id === selectedLayerId.value && face.front) ctx.setLineDash([7, 5]);
    ctx.stroke();
    ctx.setLineDash([]);
    // righe pattern sui piani (profondità visibile)
    if (face.front && face.layer.kind === "plane") {
      ctx.strokeStyle = "rgba(255,255,255,.20)";
      ctx.lineWidth = 1;
      for (let i = 1; i < 4; i++) {
        const t = i / 4;
        const lerp = (a: { x: number; y: number }, b: { x: number; y: number }) =>
          ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
        const top = lerp(face.pts[3]!, face.pts[2]!);
        const bottom = lerp(face.pts[0]!, face.pts[1]!);
        ctx.beginPath(); ctx.moveTo(top.x, top.y); ctx.lineTo(bottom.x, bottom.y); ctx.stroke();
      }
    }
  }
  titleDraws.forEach(fn => fn());
  // assi Null + etichette layer
  for (const layer of layers3d.value) {
    if (!layer.visible || layer.kind !== "null") continue;
    const world = layerWorldMatrix(layer);
    const origin = project(xformPoint(world, [0, 0, 0]));
    if (!origin) continue;
    const axes: [Vec3, string][] = [[[0.65, 0, 0], "X"], [[0, 0.65, 0], "Y"], [[0, 0, 0.65], "Z"]];
    ctx.font = "700 12px ui-monospace, monospace";
    for (const [dir, label] of axes) {
      const end = project(xformPoint(world, dir));
      if (!end) continue;
      ctx.strokeStyle = "rgba(255,255,255,.9)";
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(origin.x, origin.y); ctx.lineTo(end.x, end.y); ctx.stroke();
      ctx.fillStyle = "#fff";
      ctx.textAlign = "center";
      ctx.fillText(label, end.x, end.y - 5);
    }
    ctx.fillStyle = "#fff";
    ctx.beginPath(); ctx.arc(origin.x, origin.y, 4, 0, 7); ctx.fill();
  }
  ctx.font = "600 12px Inter, system-ui, sans-serif";
  ctx.textAlign = "center";
  for (const label of labels) {
    ctx.fillStyle = "rgba(0,0,0,.55)";
    const w = ctx.measureText(label.text).width + 14;
    ctx.fillRect(label.x - w / 2, label.y - 10, w, 19);
    ctx.fillStyle = label.selected ? "#ffffff" : "rgba(255,255,255,.82)";
    ctx.fillText(label.text, label.x, label.y + 3);
  }
  // gizmo assi XYZ in angolo (base camera)
  const gx = 58, gy = H - 58;
  ctx.fillStyle = "rgba(0,0,0,.5)";
  ctx.beginPath(); ctx.arc(gx, gy, 44, 0, 7); ctx.fill();
  ctx.strokeStyle = "rgba(255,255,255,.25)";
  ctx.lineWidth = 1;
  ctx.stroke();
  const gizmoAxes: [Vec3, string][] = [[[1, 0, 0], "X"], [[0, 1, 0], "Y"], [[0, 0, 1], "Z"]];
  ctx.font = "700 12px ui-monospace, monospace";
  for (const [axis, label] of gizmoAxes) {
    const dx = vDot(axis, right) * 32, dy = -vDot(axis, up) * 32;
    ctx.strokeStyle = "#f0f0f0";
    ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(gx, gy); ctx.lineTo(gx + dx, gy + dy); ctx.stroke();
    ctx.fillStyle = "#fff";
    ctx.textAlign = "center";
    ctx.fillText(label, gx + dx * 1.22, gy + dy * 1.22 + 4);
  }
  ctx.fillStyle = "rgba(255,255,255,.75)";
  ctx.font = "600 12px ui-monospace, monospace";
  ctx.textAlign = "right";
  ctx.fillText(`${cam.focal}mm · f/${cam.aperture} · focus ${cam.focus}m`, W - 16, 24);
}
function endNodeDrag() { nodeDrag = null; }
</script>

<template>
  <section class="editor" aria-label="Editor timeline VTool">
    <header class="top">
      <div class="title-block">
        <h2>Compositing <span class="tag">Editor timeline</span></h2>
        <p>Multi-traccia · keyframe · effetti · transizioni · mixer · preview canvas reale</p>
      </div>
      <div class="project-controls">
        <label>Progetto
          <input v-model="project.name" type="text" @change="commit" aria-label="Nome progetto" />
        </label>
        <label>FPS
          <select v-model.number="project.fps" @change="commit" aria-label="Frame rate progetto">
            <option v-for="f in [24, 25, 30, 50, 60]" :key="f" :value="f">{{ f }}</option>
          </select>
        </label>
        <label>Risoluzione
          <select :value="`${project.width}x${project.height}`" @change="onResolution"
                  aria-label="Risoluzione progetto">
            <option value="1920x1080">1920×1080</option>
            <option value="1280x720">1280×720</option>
            <option value="960x540">960×540</option>
            <option value="3840x2160">3840×2160</option>
          </select>
        </label>
        <button type="button" class="btn" title="Ripristina il progetto demo (annullabile con Undo)"
                @click="resetDemo">Reset demo</button>
        <span class="autosave" title="Il progetto viene salvato in localStorage a ogni modifica">
          ● Autosave locale attivo</span>
      </div>
    </header>

    <div class="tabs" role="tablist" aria-label="Viste compositing">
      <button type="button" role="tab" class="tab-btn" :class="{ active: activeTab === 'timeline' }"
              :aria-selected="activeTab === 'timeline'" title="Editor timeline multi-traccia"
              @click="setTab('timeline')">Timeline</button>
      <button type="button" role="tab" class="tab-btn" :class="{ active: activeTab === 'nodi' }"
              :aria-selected="activeTab === 'nodi'" title="Grafo nodi: source, keyer, grade, merge, mask, output"
              @click="setTab('nodi')">Nodi</button>
      <button type="button" role="tab" class="tab-btn" :class="{ active: activeTab === '3d' }"
              :aria-selected="activeTab === '3d'" title="Scena 3D: camera prospettica, luci, layer con parent"
              @click="setTab('3d')">3D</button>
      <button type="button" role="tab" class="tab-btn" :class="{ active: activeTab === 'pacchetti' }"
              :aria-selected="activeTab === 'pacchetti'"
              title="Pacchetti opzionali: core leggero, asset grandi separati e scaricabili solo se servono (pianificati)"
              @click="setTab('pacchetti')">Pacchetti</button>
      <button type="button" role="tab" class="tab-btn" :class="{ active: activeTab === 'modelli' }"
              :aria-selected="activeTab === 'modelli'"
              title="Modelli AI locali: profilo hardware, modello consigliato, dimensioni e requisiti veri"
              @click="setTab('modelli')">Modelli AI</button>
      <span class="tabs-spacer" aria-hidden="true"></span>
      <div class="workspace-bar" role="group" aria-label="Workspace editor">
        <span class="workspace-label">Workspace</span>
        <button v-for="ws in WORKSPACES" :key="ws.id" type="button" class="btn small ws-btn"
                :class="{ active: workspace === ws.id }" :aria-pressed="workspace === ws.id"
                :title="ws.desc" @click="setWorkspace(ws.id)">{{ ws.label }}</button>
      </div>
    </div>

    <section v-if="guideOpen" class="guide-banner" aria-label="Progetto demo guidato">
      <div class="guide-head">
        <h3>Progetto demo guidato <span class="badge">4 passi</span></h3>
        <button type="button" class="btn small" title="Chiudi la guida (resta chiusa; la riapre il workspace Principiante)"
                @click="closeGuide">Chiudi guida</button>
      </div>
      <ol class="guide-steps">
        <li>
          <span class="step-num" aria-hidden="true">1</span>
          <div><strong>Guarda la preview e premi Play</strong>
            <p>Il Programma disegna davvero la timeline al playhead, in loop.</p>
            <button type="button" class="btn small primary" @click="guidePlay">
              {{ playing ? "In riproduzione" : "Play" }}</button></div>
        </li>
        <li>
          <span class="step-num" aria-hidden="true">2</span>
          <div><strong>Trascina una clip, poi split con S</strong>
            <p>Muovi le clip in timeline; con il playhead dentro una clip premi S per dividerla.</p>
            <button type="button" class="btn small" @click="guideSplit">
              {{ canSplit ? "Split al playhead (S)" : "Porta il playhead nella clip" }}</button></div>
        </li>
        <li>
          <span class="step-num" aria-hidden="true">3</span>
          <div><strong>Prova un preset one-click</strong>
            <p>Applica «Noir contrasto» alla clip selezionata (sostituisce i suoi effetti, Undo annulla).</p>
            <button type="button" class="btn small" @click="guidePreset">Applica preset Noir</button></div>
        </li>
        <li>
          <span class="step-num" aria-hidden="true">4</span>
          <div><strong>Esporta OTIO o frame PNG</strong>
            <p>OTIO per altri editor, PNG del frame corrente a 960×540: download veri.</p>
            <span class="row-gap">
              <button type="button" class="btn small" @click="guideExport('otio')">Export OTIO</button>
              <button type="button" class="btn small" @click="guideExport('png')">Frame PNG</button>
            </span></div>
        </li>
      </ol>
    </section>

    <template v-if="activeTab === 'timeline'">

    <nav class="toolbar" aria-label="Strumenti timeline">
      <span class="tool-group" role="group" aria-label="Editing">
      <button type="button" class="btn primary" :title="playing ? 'Pausa (Spazio)' : 'Play (Spazio)'"
              @click="togglePlay">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="playing ? ICONS.pause : ICONS.play" /></svg>
        {{ playing ? "Pausa" : "Play" }}
      </button>
      <button type="button" class="btn" :disabled="!canSplit" title="Dividi clip al playhead (S)"
              @click="splitAtPlayhead">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.split" /></svg>Split
      </button>
      <button type="button" class="btn" :disabled="!selectedIds.length"
              title="Ripple delete: elimina e chiude il buco" @click="deleteSelected(true)">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.ripple" /></svg>Ripple
      </button>
      <button type="button" class="btn" :disabled="!selectedIds.length"
              title="Duplica selezione (Ctrl/Cmd+D)" @click="duplicateSelected">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.duplicate" /></svg>Duplica
      </button>
      <button type="button" class="btn" :disabled="!selectedIds.length"
              title="Elimina selezione e clip linkata (Delete)" @click="deleteSelected(false)">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.trash" /></svg>Elimina
      </button>
      </span>
      <span class="sep" aria-hidden="true"></span>
      <span class="tool-group" role="group" aria-label="Aggiungi">
      <button type="button" class="btn" title="Aggiungi clip titolo al playhead" @click="addClip('title')">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.plus" /></svg>Titolo
      </button>
      <button type="button" class="btn" title="Aggiungi solido overlay al playhead" @click="addClip('solid')">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.plus" /></svg>Solido
      </button>
      <button type="button" class="btn" title="Aggiungi adjustment layer al playhead"
              @click="addClip('adjustment')">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.plus" /></svg>Adjustment
      </button>
      <button type="button" class="btn" title="Aggiungi marker al playhead (M)" @click="addMarker">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.marker" /></svg>Marker
      </button>
      <button type="button" class="btn" title="Aggiungi transizione al taglio della clip selezionata o più vicino al playhead"
              @click="addTransition">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.transition" /></svg>Transizione
      </button>
      <button type="button" class="btn" :disabled="!selectedIds.length"
              title="Precomp: raggruppa la selezione (Shift+click, stessa traccia) in una compound"
              @click="precomp">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.precomp" /></svg>Precomp
      </button>
      <button type="button" class="btn" :disabled="sel?.clip.kind !== 'compound'"
              title="Scomponi la compound selezionata nelle clip originali" @click="decompose">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.decompose" /></svg>Scomponi
      </button>
      </span>
      <span class="sep" aria-hidden="true"></span>
      <span class="tool-group" role="group" aria-label="Snap e history">
      <button type="button" class="btn" :class="{ active: snapOn }" :aria-pressed="snapOn"
              title="Snap magnetico a bordi clip, marker e playhead" @click="snapOn = !snapOn">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.magnet" /></svg>
        Snap {{ snapOn ? "on" : "off" }}
      </button>
      <button type="button" class="btn" :disabled="undoStack.length < 2" title="Undo (Ctrl+Z)" @click="undo">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.undo" /></svg>Undo
      </button>
      <button type="button" class="btn" :disabled="!redoStack.length" title="Redo (Ctrl+Y)" @click="redo">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.redo" /></svg>Redo
      </button>
      </span>
      <details class="tool-menu">
        <summary class="btn" title="Export progetto/OTIO/EDL/FCPXML/PNG e import progetto/OTIO/PSD">Export / Import <span class="chev" aria-hidden="true">▾</span></summary>
        <div class="tool-menu-pop" role="group" aria-label="Export e import">
      <button type="button" class="btn" title="Scarica il progetto completo (.vtoolproj JSON)"
              @click="exportProject">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.download" /></svg>Export progetto
      </button>
      <button type="button" class="btn" title="Importa .vtoolproj oppure .otio (sostituisce la timeline)"
              @click="fileInput?.click()">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.upload" /></svg>Import progetto/OTIO
      </button>
      <button type="button" class="btn" title="Importa PSD: header reale + nomi/bounds layer come placeholder"
              @click="psdInput?.click()">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.image" /></svg>Import PSD
      </button>
      <button type="button" class="btn" title="Esporta OpenTimelineIO (.otio)" @click="exportOtio">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.film" /></svg>Export OTIO
      </button>
      <button type="button" class="btn" title="Esporta EDL CMX3600 (.edl, eventi video)" @click="exportEdl">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.film" /></svg>Export EDL
      </button>
      <button type="button" class="btn" title="Esporta FCPXML base per Final Cut (.fcpxml)" @click="exportFcpxml">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.film" /></svg>Export FCPXML
      </button>
      <button type="button" class="btn" title="Scarica il frame corrente come PNG 960×540" @click="exportPng">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.image" /></svg>Frame PNG
      </button>
        </div>
      </details>
      <input ref="fileInput" type="file" accept=".vtoolproj,.otio,.json,application/json"
             class="hidden-input" aria-label="File progetto o OTIO da importare" @change="onImportFile" />
      <input ref="psdInput" type="file" accept=".psd,image/vnd.adobe.photoshop"
             class="hidden-input" aria-label="File PSD da importare" @change="onImportPsd" />
    </nav>

    <div class="statusbar" aria-live="polite">
      <span>Playhead <strong class="mono">{{ playheadTC }}</strong> / {{ durationTC }}
        · {{ project.fps }} fps · {{ project.width }}×{{ project.height }}</span>
      <span v-if="sel">Selezione: <strong>{{ sel.clip.name }}</strong> su {{ sel.track.name }}
        · {{ formatTC(sel.clip.start, project.fps) }} → {{ formatTC(sel.clip.start + sel.clip.duration, project.fps) }}
        <template v-if="selectedIds.length > 1">· {{ selectedIds.length }} clip (Shift+click)</template>
        <template v-if="sel.clip.linkedId">· linkata</template>
      </span>
      <span v-else>Nessuna clip selezionata — click su una clip in timeline</span>
      <span>{{ project.tracks.length }} tracce · {{ clipCount }} clip · Undo {{ undoStack.length - 1 }} / Redo {{ redoStack.length }} (cap {{ HISTORY_CAP }})</span>
      <span class="dim">AAF non supportato: usa OTIO</span>
    </div>

    <div class="main-grid">
      <aside id="composite-left-panel" class="left-panel card"
             :class="{ 'panel-highlight': workspace === 'principiante' || workspace === 'colore' }"
             aria-label="Libreria effetti: preset e catalogo">
        <h3>Libreria effetti</h3>
        <p v-if="sel" class="dim small target-clip">Preset ed effetti si applicano a
          <strong>{{ sel.clip.name }}</strong> ({{ sel.track.name }}).</p>
        <p v-else class="dim small target-clip">Seleziona una clip in timeline:
          preset ed effetti si applicano a lei.</p>
            <h4 id="composite-presets">Preset one-click</h4>
            <div class="preset-row">
              <button v-for="preset in PRESETS" :key="preset.name" type="button" class="btn small"
                      :title="`${preset.note} — sostituisce gli effetti della clip selezionata`"
                      @click="applyPreset(preset)">{{ preset.name }}</button>
            </div>

            <h4>Catalogo effetti</h4>
            <p class="dim small">{{ filteredCatalog.length }}/{{ EFFECT_DEFS.length }} effetti ·
              {{ PREVIEW_EFFECT_COUNT }} con preview canvas ·
              {{ EFFECT_DEFS.length - PREVIEW_EFFECT_COUNT }} come EffectSpec “render Rust”
              (aggiunti alla clip, saltati dalla preview).</p>
            <div class="catalog-tools">
              <input v-model="effectSearch" type="search" placeholder="Cerca effetto… (es. glow, grain, key)"
                     aria-label="Cerca nel catalogo effetti" />
              <select v-model="effectCategory" aria-label="Categoria effetti">
                <option>Tutte</option>
                <option v-for="cat in EFFECT_CATEGORIES" :key="cat">{{ cat }}</option>
              </select>
            </div>
            <div class="catalog" role="listbox" aria-label="Catalogo effetti">
              <button v-for="def in filteredCatalog" :key="def.kind" type="button" class="catalog-item"
                      :title="def.preview
                        ? `Aggiungi ${def.label} alla clip selezionata (preview canvas approssimata)`
                        : `Aggiungi ${def.label} come EffectSpec render Rust (preview lo salta)`"
                      @click="addEffectFromCatalog(def)">
                <span class="catalog-names">
                  <strong>{{ def.label }}</strong>
                  <small>{{ def.labelEn }} · {{ def.category }}</small>
                </span>
                <span class="badge" :class="{ rust: !def.preview }">
                  {{ def.preview ? "Preview" : "Render Rust" }}</span>
              </button>
              <p v-if="!filteredCatalog.length" class="dim small catalog-empty">
                Nessun effetto per questa ricerca/categoria.</p>
            </div>

      </aside>

      <div class="preview-col">
        <div class="preview-head">
          <h3>Programma</h3>
          <span>Preview 960×540 · render canvas della timeline al playhead · loop attivo</span>
        </div>
        <div class="preview-wrap">
          <canvas ref="canvas" width="960" height="540"
                  aria-label="Anteprima video della timeline al playhead"></canvas>
        </div>
        <div class="transport">
          <button type="button" class="btn primary" :title="playing ? 'Pausa (Spazio)' : 'Play (Spazio)'"
                  @click="togglePlay">
            <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="playing ? ICONS.pause : ICONS.play" /></svg>
            {{ playing ? "Pausa" : "Play" }}
          </button>
          <button type="button" class="btn" title="Frame precedente (←, Shift = 1s)"
                  @click="frameStep(-1)">−1f</button>
          <button type="button" class="btn" title="Frame successivo (→, Shift = 1s)"
                  @click="frameStep(1)">+1f</button>
          <span class="tc mono">{{ playheadTC }}</span>
          <span class="dim mono">/ {{ durationTC }}</span>
          <input type="range" class="scrub" min="0" :max="duration" :step="1 / project.fps"
                 :value="playhead" aria-label="Scrub playhead" @input="onScrubInput" />
        </div>
        <p class="note">La preview disegna davvero clip attive, transform, keyframe interpolati,
          blend, transizioni ed effetti con badge “Preview”. Gli effetti “Render Rust” sono
          EffectSpec salvati nel progetto e qui saltati. Audio non riprodotto:
          waveform e meter sono demo deterministici dal nome clip.</p>
      </div>

      <div class="right-col">
      <aside class="props" aria-label="Proprietà e keyframe">
        <div v-if="selTrans" class="card transition-card">
          <h3>Transizione · {{ selTrans.track.name }}</h3>
          <p class="dim small">Taglio a {{ formatTC(selTrans.transition.at, project.fps) }} —
            la finestra è centrata sul taglio.</p>
          <label>Tipo
            <select v-model="selTrans.transition.kind" @change="commit">
              <option v-for="d in TRANSITION_DEFS" :key="d.kind" :value="d.kind">{{ d.label }}</option>
            </select>
          </label>
          <label>Durata {{ selTrans.transition.duration.toFixed(2) }}s
            <span class="inline-fields">
              <input v-model.number="selTrans.transition.duration" type="range"
                     min="0.1" max="2" step="0.05" @change="commit" aria-label="Durata transizione" />
              <input v-model.number="selTrans.transition.duration" type="number"
                     min="0.1" max="2" step="0.05" @change="commit" aria-label="Durata transizione in secondi" />
            </span>
          </label>
          <button type="button" class="btn" title="Rimuovi questa transizione dal taglio" @click="deleteTransition">Elimina transizione</button>
        </div>

        <div v-if="sel" class="card">
          <h3>Proprietà clip
            <span class="badge">{{ sel.clip.kind }}</span>
            <span v-if="sel.clip.linkedId" class="badge" title="Clip linkata a un'altra traccia">LINK</span>
            <span v-if="sel.clip.kind === 'compound'" class="badge">
              {{ sel.clip.children?.length ?? 0 }} children</span>
          </h3>
          <p v-if="sel.track.locked" class="warn">Traccia bloccata (Lock): proprietà in sola lettura.</p>
          <fieldset :disabled="sel.track.locked" class="fieldset">
            <label>Nome
              <input v-model="sel.clip.name" type="text" @change="commit" />
            </label>
            <div class="grid2">
              <label>Inizio (s)
                <input v-model.number="sel.clip.start" type="number" min="0" step="0.04"
                       @change="clampClipFields(sel.clip)" />
              </label>
              <label>Durata (s)
                <input v-model.number="sel.clip.duration" type="number" min="0.1" step="0.04"
                       @change="clampClipFields(sel.clip)" />
              </label>
              <label>Source in (s)
                <input v-model.number="sel.clip.sourceIn" type="number" min="0" step="0.04"
                       @change="clampClipFields(sel.clip)" />
              </label>
              <label>Velocità (×)
                <input v-model.number="sel.clip.speed" type="number" min="0.1" max="8" step="0.05"
                       @change="clampClipFields(sel.clip)" />
              </label>
              <label>Blend mode
                <select v-model="sel.clip.blend" @change="commit">
                  <option v-for="b in BLENDS" :key="b" :value="b">{{ b }}</option>
                </select>
              </label>
              <label>Colore clip (grigi)
                <select v-model="sel.clip.color" @change="commit">
                  <option v-for="g in GRAYS" :key="g" :value="g">{{ g }}</option>
                </select>
              </label>
            </div>
            <div class="row-between">
              <label class="check">
                <input v-model="sel.clip.enabled" type="checkbox" @change="commit" /> Abilitata
              </label>
              <button v-if="sel.clip.linkedId" type="button" class="btn small" title="Scollega questa clip dalla sua coppia linkata" @click="unlinkSelected">
                <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.unlink" /></svg>Scollega
              </button>
            </div>
            <label v-if="sel.clip.kind === 'title'">Testo titolo (una riga per riga)
              <textarea v-model="sel.clip.text" rows="3" @change="commit"
                        placeholder="Testo del titolo"></textarea>
            </label>

            <h4>Trasformazione e audio</h4>
            <p class="dim small">Valori al playhead (tempo locale {{ localTime.toFixed(2) }}s).
              ◆ aggiunge/rimuove un keyframe qui; con keyframe presenti, slider e numero
              scrivono il key al playhead.<template v-if="!playheadInSel">
              Playhead fuori dalla clip: il key va al bordo più vicino.</template></p>
            <div v-for="def in PROP_DEFS" :key="def.name" class="prop-row">
              <label :for="`prop-${def.name}`">{{ def.label }}</label>
              <input :id="`prop-${def.name}`" type="range" :min="def.min" :max="def.max" :step="def.step"
                     :value="propValue(sel.clip, def.name)"
                     @input="onPropInput($event, sel.clip, def.name)" @change="commit" />
              <span class="prop-num">
                <input type="number" :min="def.min" :max="def.max" :step="def.step"
                       :value="propValue(sel.clip, def.name)"
                       :aria-label="`${def.label} valore`"
                       @input="onPropInput($event, sel.clip, def.name)" @change="commit" />
                <small>{{ def.unit }}</small>
              </span>
              <button type="button" class="key-btn" :class="{ active: hasKeyAtPlayhead(sel.clip, def.name) }"
                      :title="`Keyframe ${def.label} al playhead (locale ${localTime.toFixed(2)}s)`"
                      :aria-pressed="hasKeyAtPlayhead(sel.clip, def.name)"
                      @click="toggleKey(sel.clip, def.name)">◆</button>
            </div>

            <h4>Lane keyframe</h4>
            <p v-if="!keyedProps.length" class="dim small">Nessun keyframe su questa clip:
              usa ◆ accanto a un parametro.</p>
            <div v-for="def in keyedProps" :key="`lane-${def.name}`" class="kf-row">
              <span class="kf-label">{{ def.label }}</span>
              <div class="kf-lane" title="Click: sposta il playhead · trascina un ◆ per spostare il key"
                   @pointerdown="onKfLanePointerDown">
                <span class="kf-playhead"
                      :style="{ left: `${(localTime / sel.clip.duration) * 100}%` }"></span>
                <button v-for="key in sel.clip.props[def.name].keys" :key="`${def.name}-${key.time}`"
                        type="button" class="kf-point"
                        :class="{ selected: selectedKey?.prop === def.name && Math.abs(selectedKey.time - key.time) < 0.0001 }"
                        :style="{ left: `${(key.time / sel.clip.duration) * 100}%` }"
                        :title="`${def.label} · ${key.time.toFixed(2)}s locale · ${key.value}${def.unit} · ${key.easing} — trascina per spostare`"
                        :aria-label="`Keyframe ${def.label} a ${key.time.toFixed(2)} secondi`"
                        @pointerdown="onKeyPointerDown($event, def.name, key)"></button>
              </div>
            </div>
            <div v-if="selKey" class="key-editor">
              <span>Key <strong>{{ selKey.prop }}</strong> a {{ selKey.key.time.toFixed(2) }}s locale</span>
              <label>Easing verso il prossimo
                <select v-model="selKey.key.easing" @change="commit">
                  <option value="hold">Hold</option>
                  <option value="linear">Lineare</option>
                  <option value="ease-in">Ease in</option>
                  <option value="ease-out">Ease out</option>
                  <option value="ease-in-out">Ease in-out</option>
                </select>
              </label>
              <label>Valore
                <input v-model.number="selKey.key.value" type="number" step="0.5" @change="commit" />
              </label>
              <button type="button" class="btn small" title="Elimina il keyframe selezionato" @click="deleteSelKey">Elimina key</button>
            </div>

            <p class="dim small">Preset e catalogo effetti: pannello a sinistra.</p>

            <h4>Effetti clip ({{ sel.clip.effects.length }})</h4>
            <p v-if="!sel.clip.effects.length" class="dim small">
              Nessun effetto: aggiungine dal catalogo o applica un preset.</p>
            <div v-for="(effect, i) in sel.clip.effects" :key="`${effect.kind}-${i}`" class="effect-row">
              <div class="effect-head">
                <strong>{{ effectDef(effect.kind)?.label ?? effect.kind }}</strong>
                <span class="badge" :class="{ rust: effect.render === 'rust' || effectDef(effect.kind)?.preview === false }">
                  {{ effect.render === "rust" || effectDef(effect.kind)?.preview === false
                    ? "Render Rust · preview lo salta" : "Preview" }}</span>
                <span class="effect-actions">
                  <button type="button" class="btn tiny" :disabled="i === 0" title="Sposta su"
                          @click="moveEffect(sel.clip, i, -1)">↑</button>
                  <button type="button" class="btn tiny" :disabled="i === sel.clip.effects.length - 1"
                          title="Sposta giù" @click="moveEffect(sel.clip, i, 1)">↓</button>
                  <button type="button" class="btn tiny" title="Rimuovi effetto"
                          @click="removeEffect(sel.clip, i)">✕</button>
                </span>
              </div>
              <small class="dim">{{ effectDef(effect.kind)?.labelEn ?? effect.kind }}
                · {{ effectDef(effect.kind)?.category ?? "Importato" }}</small>
              <label class="check">
                <input v-model="effect.enabled" type="checkbox" @change="commit" /> Attivo
              </label>
              <label>{{ effectDef(effect.kind)?.amountLabel ?? "Quantità" }} · {{ effect.amount }}
                <input v-model.number="effect.amount" type="range" min="0" max="100" step="1"
                       @change="commit" :aria-label="`${effect.kind} quantità`" />
              </label>
              <label v-if="effectDef(effect.kind)?.amount2Label">
                {{ effectDef(effect.kind)?.amount2Label }} · {{ effect.amount2 }}
                <input v-model.number="effect.amount2" type="range" min="0" max="100" step="1"
                       @change="commit" :aria-label="`${effect.kind} parametro secondario`" />
              </label>
            </div>

            <h4>Azioni clip</h4>
            <div class="preset-row">
              <button type="button" class="btn small" title="Aggiungi transizione al taglio destro di questa clip" @click="addTransition">+ Transizione al taglio</button>
              <button type="button" class="btn small" title="Trasforma la selezione in compound (children salvati)" @click="precomp">Precomp</button>
              <button v-if="sel.clip.kind === 'compound'" type="button" class="btn small"
                      title="Ripristina le clip originali della compound" @click="decompose">Scomponi</button>
              <button type="button" class="btn small" title="Duplica la selezione dopo l'originale" @click="duplicateSelected">Duplica</button>
              <button type="button" class="btn small" title="Elimina e chiude il buco sulla traccia" @click="deleteSelected(true)">Ripple delete</button>
              <button type="button" class="btn small" title="Elimina selezione e clip linkata" @click="deleteSelected(false)">Elimina</button>
            </div>
          </fieldset>
        </div>

        <div v-else class="card">
          <h3>Nessuna clip selezionata</h3>
          <ul class="hint-list">
            <li>Click su una clip per proprietà, keyframe ed effetti.</li>
            <li>Trascina le clip per spostarle (anche tra tracce compatibili),
              i bordi per il trim.</li>
            <li>Shift+click per selezione multipla e Precomp.</li>
            <li>Click/drag sul ruler per scrub; click su un marker per saltare,
              doppio click per eliminarlo.</li>
            <li>Rombo su un taglio = transizione: click per tipo e durata.</li>
          </ul>
          <h4>Marker ({{ project.markers.length }})</h4>
          <div class="marker-list">
            <button v-for="marker in project.markers" :key="`${marker.time}-${marker.name}`"
                    type="button" class="btn small" :title="`Salta a ${marker.name}`"
                    @click="seek(marker.time)">
              ◆ {{ marker.name }} · {{ formatTC(marker.time, project.fps) }}
            </button>
            <span v-if="!project.markers.length" class="dim small">Nessun marker: tasto M.</span>
          </div>
        </div>

        <div v-if="psdInfo" class="card psd-card">
          <h3>PSD importato</h3>
          <p class="small"><strong>{{ psdInfo.fileName }}</strong><br />
            {{ psdInfo.width }}×{{ psdInfo.height }} px · {{ psdInfo.channels }} canali ·
            {{ psdInfo.depth }} bit · {{ psdInfo.colorMode }}</p>
          <p v-if="psdInfo.note" class="warn small">{{ psdInfo.note }}</p>
          <ul v-if="psdInfo.layers.length" class="psd-layers">
            <li v-for="layer in psdInfo.layers" :key="`${layer.name}-${layer.left}-${layer.top}`">
              {{ layer.name }} — {{ Math.max(0, layer.right - layer.left) }}×{{ Math.max(0, layer.bottom - layer.top) }}
              a ({{ layer.left }}, {{ layer.top }})
            </li>
          </ul>
          <p class="dim small">Qui leggiamo header e nomi/bounds layer reali e creiamo
            placeholder titolo: pixel, maschere e blend dei layer non sono decodificati
            nel browser. Layer completi via CLI: <code>vtool-cli psd-layers file.psd</code></p>
        </div>
      </aside>
      <section id="composite-mixer" class="card"
               :class="{ 'panel-highlight': workspace === 'audio' }" aria-label="Mixer audio">
        <h3>Mixer audio</h3>
        <p class="dim small">Meter demo deterministico da waveform + gain durante il play;
          nessun audio reale viene riprodotto in preview.</p>
        <div v-if="audioTracks.length" class="mixer">
          <div v-for="track in audioTracks" :key="track.id" class="mixer-card">
            <strong :title="track.name">{{ track.name }}</strong>
            <div class="mixer-body">
              <div class="meter" :title="`Livello demo ${meterDb(track)}`"
                   role="meter" :aria-label="`Meter demo ${track.name}`"
                   :aria-valuenow="Math.round(meterLevel(track) * 100)" aria-valuemin="0" aria-valuemax="100">
                <div class="meter-fill" :style="{ height: `${meterLevel(track) * 100}%` }"></div>
                <div class="meter-ticks" aria-hidden="true"></div>
              </div>
              <div class="mixer-controls">
                <span class="mono small">{{ meterDb(track) }}</span>
                <label>Gain {{ track.gainDb }} dB
                  <input v-model.number="track.gainDb" type="range" min="-60" max="12" step="0.5"
                         @change="commit" :aria-label="`Gain ${track.name}`" />
                </label>
                <label>Pan {{ panLabel(track.pan) }}
                  <input v-model.number="track.pan" type="range" min="-100" max="100" step="1"
                         @change="commit" :aria-label="`Pan ${track.name}`" />
                </label>
                <div class="row-gap">
                  <button type="button" class="mini" :class="{ active: track.muted }"
                          :aria-pressed="track.muted" title="Mute" @click="toggleTrack(track, 'muted')">M</button>
                  <button type="button" class="mini" :class="{ active: track.solo }"
                          :aria-pressed="track.solo" title="Solo" @click="toggleTrack(track, 'solo')">S</button>
                </div>
              </div>
            </div>
          </div>
        </div>
        <p v-else class="dim small">Nessuna traccia audio nel progetto.</p>
      </section>

      </div>
    </div>

    <section class="timeline-card" aria-label="Timeline">
      <div class="timeline-head">
        <h3>Timeline</h3>
        <p class="dim small">Trascina clip e bordi (trim) · Shift+click selezione multipla ·
          click su lane/ruler per spostare il playhead · rombo = transizione ·
          waveform audio demo deterministica dal nome clip</p>
        <div class="zoom" aria-label="Zoom timeline">
          <button type="button" class="btn small" title="Zoom out (−)" @click="setZoom(pxPerSec / 1.25)">−</button>
          <input v-model.number="pxPerSec" type="range" min="18" max="260" step="2"
                 aria-label="Zoom orizzontale timeline" />
          <button type="button" class="btn small" title="Zoom in (+)" @click="setZoom(pxPerSec * 1.25)">+</button>
          <span class="mono small">{{ pxPerSec }} px/s</span>
        </div>
      </div>
      <div class="tl-scroll">
        <div ref="tlInner" class="tl-inner"
             :style="{ width: `${HEADER_W + contentW}px`, '--pps': `${pxPerSec}px` }">
          <div class="playhead" :style="{ left: `${HEADER_W + playhead * pxPerSec}px` }"
               aria-hidden="true"></div>
          <div v-if="snapLine !== null" class="snap-line"
               :style="{ left: `${HEADER_W + snapLine * pxPerSec}px` }" aria-hidden="true"></div>

          <div class="ruler-row">
            <div class="ruler-corner mono">{{ playheadTC }}</div>
            <div class="ruler" :style="{ width: `${contentW}px` }"
                 title="Click o trascina per scrub del playhead"
                 @pointerdown="onRulerPointerDown">
              <span v-for="tick in rulerTicks" :key="tick.t" class="tick"
                    :style="{ left: `${tick.t * pxPerSec}px` }">
                <small class="mono">{{ tick.label }}</small>
              </span>
              <button v-for="marker in project.markers" :key="`m-${marker.time}-${marker.name}`"
                      type="button" class="marker"
                      :style="{ left: `${marker.time * pxPerSec}px` }"
                      :title="`${marker.name} · ${formatTC(marker.time, project.fps)} — click salta, doppio click elimina`"
                      @click="seek(marker.time)" @dblclick="deleteMarker(marker)">
                <i aria-hidden="true"></i><span>{{ marker.name }}</span>
              </button>
            </div>
          </div>

          <div v-for="track in project.tracks" :key="track.id" class="track-row"
               :class="{ locked: track.locked }">
            <div class="track-head">
              <div class="track-name" :title="track.name">
                <strong>{{ track.name }}</strong>
              </div>
              <div class="track-controls">
                <button type="button" class="mini" :class="{ active: track.muted }"
                        :aria-pressed="track.muted"
                        :title="track.kind === 'audio' ? 'Mute audio' : 'Nascondi traccia in preview'"
                        @click="toggleTrack(track, 'muted')">M</button>
                <button type="button" class="mini" :class="{ active: track.solo }"
                        :aria-pressed="track.solo" title="Solo" @click="toggleTrack(track, 'solo')">S</button>
                <button type="button" class="mini" :class="{ active: track.locked }"
                        :aria-pressed="track.locked" title="Lock: blocca modifiche alle clip"
                        @click="toggleTrack(track, 'locked')">Lock</button>
                <input v-if="track.kind === 'audio'" v-model.number="track.gainDb" type="range"
                       min="-60" max="12" step="0.5" class="head-gain"
                       :title="`Gain traccia ${track.gainDb} dB`" aria-label="Gain traccia audio"
                       @change="commit" />
                <span class="track-kind">{{ track.kind }}</span>
              </div>
            </div>
            <div class="lane" :data-track-id="track.id" :style="{ width: `${contentW}px` }"
                 @pointerdown="onLanePointerDown($event, track)">
              <div v-for="clip in track.clips" :key="clip.id" class="clip"
                   :class="{
                     selected: isSelected(clip.id),
                     disabled: !clip.enabled,
                     light: ['#f5f5f5', '#d4d4d4', '#a3a3a3'].includes(clip.color),
                     adjustment: clip.kind === 'adjustment',
                     audio: track.kind === 'audio',
                     compound: clip.kind === 'compound',
                   }"
                   :style="{
                     left: `${clip.start * pxPerSec}px`,
                     width: `${Math.max(6, clip.duration * pxPerSec)}px`,
                     backgroundColor: clip.color,
                   }"
                   :title="`${clip.name} · ${formatTC(clip.start, project.fps)} → ${formatTC(clip.start + clip.duration, project.fps)} · trascina per spostare, bordi per trim${track.kind === 'audio' ? ' · waveform demo deterministica dal nome' : ''}${clip.linkedId ? ' · clip linkata' : ''}`"
                   @pointerdown="onClipPointerDown($event, track, clip)">
                <span class="trim left" data-handle="l" title="Trim inizio (aggiorna source in)"></span>
                <span class="trim right" data-handle="r" title="Trim fine"></span>
                <div class="clip-main">
                  <strong>{{ clip.kind === "title" && clip.text ? clip.text.split("\n")[0] : clip.name }}</strong>
                  <small>
                    {{ clip.duration.toFixed(2) }}s · {{ clip.kind }}
                    <template v-if="clip.linkedId">· LINK</template>
                    <template v-if="clip.kind === 'compound'">· PRECOMP</template>
                    <template v-if="clip.effects.length">· {{ clip.effects.length }} fx</template>
                    <template v-if="clip.speed !== 1">· {{ clip.speed }}×</template>
                  </small>
                </div>
                <div v-if="track.kind === 'audio'" class="wave" aria-hidden="true"
                     title="Waveform demo deterministica dal nome clip (nessun audio reale)">
                  <span v-for="(bar, i) in waveBars(clip)" :key="i"
                        :style="{ height: `${Math.round(bar * 100)}%` }"></span>
                </div>
              </div>
              <button v-for="tr in track.transitions" :key="tr.id" type="button" class="transition"
                      :class="{ selected: selectedTransition?.transitionId === tr.id }"
                      :style="{
                        left: `${tr.at * pxPerSec}px`,
                        width: `${Math.max(38, tr.duration * pxPerSec)}px`,
                      }"
                      :title="`Transizione ${tr.kind} a ${formatTC(tr.at, project.fps)} · ${tr.duration.toFixed(2)}s — click per modificare`"
                      @pointerdown.stop="selectedTransition = { trackId: track.id, transitionId: tr.id }">
                {{ { dissolve: "DISS", wipe: "WIPE", slide: "SLIDE", zoom: "ZOOM", dip: "DIP" }[tr.kind] }}
              </button>
            </div>
          </div>
        </div>
      </div>
    </section>

    <details class="more-drawer">
      <summary><strong>Produzione · Scorciatoie · Limiti e formati</strong>
        <span class="dim small">render queue, proxy, cache, collect, versioni — si apre sopra la timeline, senza spostarla</span>
        <span class="chev" aria-hidden="true">▴</span></summary>
      <div class="more-body">
    <details id="composite-produzione" class="card production-card" open>
      <summary>
        <span class="production-title">Produzione</span>
        <span class="badge">Render queue · Proxy · Cache · Collect · Versioni</span>
        <span class="dim small">La UI prepara coda e manifest: render e proxy veri via
          vtool-cli timeline-render / FFmpeg del bundle Full</span>
      </summary>
      <div class="production-grid">
        <section class="production-block production-wide" aria-label="Render queue">
          <h4>Render queue</h4>
          <div class="production-form">
            <label>Nome job
              <input v-model="jobName" type="text" :placeholder="`${project.name} · render`"
                     aria-label="Nome job di render" /></label>
            <label>Formato
              <select v-model="jobFormat" aria-label="Formato di render">
                <option v-for="f in RENDER_FORMATS" :key="f.id" :value="f.id">{{ f.label }}</option>
              </select></label>
            <label>Risoluzione
              <select v-model="jobResolution" aria-label="Risoluzione di render">
                <option value="3840x2160">3840×2160</option>
                <option value="1920x1080">1920×1080</option>
                <option value="1280x720">1280×720</option>
                <option value="960x540">960×540</option>
              </select></label>
            <label>FPS
              <select v-model.number="jobFps" aria-label="FPS di render">
                <option v-for="f in [24, 25, 30, 50, 60]" :key="f" :value="f">{{ f }}</option>
              </select></label>
            <label>Range
              <select v-model="jobRange" aria-label="Range di render">
                <option value="intera">Tutta la timeline (0 → {{ durationTC }})</option>
                <option value="playhead-fine">Dal playhead ({{ playheadTC }}) a fine</option>
                <option value="selezione" :disabled="!sel">Clip selezionata{{ sel ? ` (${sel.clip.name})` : "" }}</option>
              </select></label>
            <button type="button" class="btn primary" @click="addRenderJob">Aggiungi job</button>
            <button type="button" class="btn" :disabled="!renderJobs.length"
                    title="Scarica render-queue.json con job e comandi CLI"
                    @click="exportRenderQueue">Export render-queue.json</button>
          </div>
          <p class="dim small">{{ RENDER_FORMATS.find(f => f.id === jobFormat)?.note }}.
            Stato onesto: ogni job è «pronto da renderizzare con CLI», nessun progresso finto qui.
            Esporta anche il .vtoolproj (toolbar) accanto al manifest.</p>
          <div v-if="renderJobs.length" class="job-list">
            <article v-for="job in renderJobs" :key="job.id" class="job-row">
              <div class="job-main">
                <strong>{{ job.name }}</strong>
                <span class="badge">In coda · pronto da renderizzare con CLI</span>
                <small class="dim">{{ RENDER_FORMATS.find(f => f.id === job.format)?.label }} ·
                  {{ job.width }}×{{ job.height }} · {{ job.fps }} fps ·
                  in {{ job.inSec }}s → out {{ job.outSec }}s · ~{{ job.frames }} frame</small>
                <button type="button" class="cli-chip mono" :title="`Copia: ${job.cli}`"
                        @click="copyCommand(job.cli)">{{ job.cli }}</button>
              </div>
              <button type="button" class="btn small" :title="`Rimuovi job ${job.name}`"
                      @click="removeRenderJob(job.id)">Rimuovi</button>
            </article>
          </div>
          <p v-else class="dim small">Coda vuota: imposta formato/range e premi «Aggiungi job».</p>
        </section>

        <section class="production-block" aria-label="Proxy">
          <h4>Proxy</h4>
          <label class="check">
            <input v-model="proxyOn" type="checkbox" />
            Usa proxy in preview (impostazione locale)
          </label>
          <label>Risoluzione proxy
            <select v-model="proxyResolution" :disabled="!proxyOn" aria-label="Risoluzione proxy">
              <option value="960x540">960×540</option>
              <option value="640x360">640×360</option>
            </select></label>
          <p class="dim small">Stato: <strong>{{ proxyOn ? `proxy ${proxyResolution.replace("x", "×")} attivo in UI` : "proxy spento, preview piena" }}</strong>.
            I file proxy veri li genera l'FFmpeg del bundle Full dai media collegati;
            qui le clip demo non hanno media, quindi nessun proxy viene creato nel browser.</p>
          <button type="button" class="cli-chip mono"
                  :title="`Copia: vtool-cli proxy ${fileBase()}.vtoolproj --width ${proxyResolution.split('x')[0]} --height ${proxyResolution.split('x')[1]}`"
                  @click="copyCommand(`vtool-cli proxy ${fileBase()}.vtoolproj --width ${proxyResolution.split('x')[0]} --height ${proxyResolution.split('x')[1]}`)">
            vtool-cli proxy {{ fileBase() }}.vtoolproj --width {{ proxyResolution.split("x")[0] }} --height {{ proxyResolution.split("x")[1] }}</button>
        </section>

        <section class="production-block" aria-label="Cache frame">
          <h4>Cache frame</h4>
          <label>Dimensione cache
            <select v-model.number="cacheMb" aria-label="Dimensione cache frame">
              <option v-for="mb in [256, 512, 1024, 2048]" :key="mb" :value="mb">{{ mb }} MB</option>
            </select></label>
          <p class="dim small">Capacità stimata: ~<strong>{{ cacheFramesEstimate }}</strong> frame
            preview 960×540 RGBA in {{ cacheMb }} MB. La cache LRU vera vive nel motore
            Rust (render.rs) e non è esposta al browser: qui è un'impostazione locale.
            <template v-if="previewCacheClears">Svuotamenti UI: {{ previewCacheClears }}
              (ultimo alle {{ lastCacheClear }}).</template></p>
          <button type="button" class="btn small"
                  title="Svuota lo stato cache lato UI e ridisegna la preview dal progetto"
                  @click="clearPreviewCache">Svuota cache preview</button>
        </section>

        <section class="production-block" aria-label="Collect files">
          <h4>Collect files</h4>
          <p class="dim small">Manifest portabile JSON con progetto completo, media
            referenziati dalle clip ({{ clipCount }} clip), effetti usati e font suggeriti.
            I file media veri vanno copiati a mano accanto al .vtoolproj, in cartella
            <code>media/</code>: le clip demo non hanno file collegati.</p>
          <button type="button" class="btn small" @click="exportCollectManifest">
            Export manifest collect JSON</button>
        </section>

        <section class="production-block" aria-label="Versioni autosave">
          <h4>Autosave con versioni</h4>
          <p class="dim small">Snapshot locali in localStorage (chiave
            <code>{{ VERSIONS_KEY }}</code>, max 10), separati dall'autosave esistente.
            Nuova versione automatica dopo 60 s senza modifiche, se il progetto è cambiato.</p>
          <button type="button" class="btn small primary" @click="saveVersion(true)">
            Salva versione ora</button>
          <div v-if="projectVersions.length" class="version-list">
            <div v-for="version in projectVersions" :key="version.id" class="version-row">
              <span><strong>{{ fmtDateTime(version.createdAt) }}</strong>
                <small class="dim"> · {{ version.name }} · ~{{ versionSizeKb(version) }} KB</small></span>
              <span class="row-gap">
                <button type="button" class="btn small"
                        :title="`Ripristina la versione del ${fmtDateTime(version.createdAt)} (Undo annulla)`"
                        @click="restoreVersion(version)">Ripristina</button>
                <button type="button" class="btn small"
                        :title="`Elimina la versione del ${fmtDateTime(version.createdAt)}`"
                        @click="deleteVersion(version.id)">Elimina</button>
              </span>
            </div>
          </div>
          <p v-else class="dim small">Nessuna versione ancora: premi «Salva versione ora».</p>
        </section>
      </div>
    </details>

    <div class="bottom-grid">
      <section class="card" aria-label="Scorciatoie da tastiera">
        <h3>Scorciatoie</h3>
        <dl class="shortcuts">
          <div><dt><kbd>Spazio</kbd></dt><dd>Play / pausa</dd></div>
          <div><dt><kbd>S</kbd></dt><dd>Split al playhead</dd></div>
          <div><dt><kbd>M</kbd></dt><dd>Marker al playhead</dd></div>
          <div><dt><kbd>Delete</kbd></dt><dd>Elimina selezione (+ linkata)</dd></div>
          <div><dt><kbd>Ctrl/Cmd+D</kbd></dt><dd>Duplica</dd></div>
          <div><dt><kbd>Ctrl+Z</kbd> / <kbd>Ctrl+Y</kbd></dt><dd>Undo / redo</dd></div>
          <div><dt><kbd>+</kbd> / <kbd>−</kbd></dt><dd>Zoom timeline</dd></div>
          <div><dt><kbd>←</kbd> <kbd>→</kbd></dt><dd>Frame step (Shift = 1s)</dd></div>
          <div><dt><kbd>Home</kbd> / <kbd>End</kbd></dt><dd>Inizio / fine timeline</dd></div>
          <div><dt><kbd>Shift+click</kbd></dt><dd>Selezione multipla (Precomp)</dd></div>
        </dl>
        <p class="dim small">Le scorciatoie non scattano mentre scrivi in campi di testo o select.</p>
      </section>

      <section class="card" aria-label="Limiti onesti e formati">
        <h3>Limiti onesti · formati</h3>
        <ul class="hint-list">
          <li>Media demo: pattern B/N deterministico dal nome clip, nessun file video
            collegato; waveform e meter audio demo, audio non riprodotto.</li>
          <li>Effetti “Preview”: approssimazioni canvas in tempo reale. Effetti
            “Render Rust”: EffectSpec salvati in progetto/OTIO, saltati dalla preview.</li>
          <li>Compound base: children salvati nel progetto e Scomponi li ripristina;
            niente timeline nidificata editabile.</li>
          <li>PSD: header + nomi/bounds layer reali, placeholder titolo; pixel e
            maschere via CLI: <code>vtool-cli psd-layers file.psd</code>.</li>
          <li>Export: .vtoolproj completo, OTIO con gap/transizioni/marker,
            EDL CMX3600 eventi video, FCPXML base (spine traccia video principale).
            Import: .vtoolproj e OTIO base. AAF non supportato: usa OTIO.</li>
          <li>Autosave in localStorage (chiave {{ STORAGE_KEY }}); history snapshot
            JSON con cap {{ HISTORY_CAP }}.</li>
        </ul>
      </section>
    </div>
      </div>
    </details>

    </template>

    <div v-if="activeTab === 'nodi'" class="nodes-view">
      <div class="view-toolbar">
        <label class="inline-label">Nuovo nodo
          <select v-model="newNodeKind" aria-label="Tipo di nodo da aggiungere">
            <option v-for="(def, kind) in NODE_DEFS" :key="kind" :value="kind">{{ def.label }}</option>
          </select>
        </label>
        <button type="button" class="btn" title="Aggiungi il nodo scelto al grafo" @click="addNode">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.plus" /></svg>Aggiungi nodo</button>
        <button type="button" class="btn" :disabled="!selectedNodeId && !selectedEdgeId"
                title="Elimina nodo o connessione selezionata (Canc)"
                @click="deleteSelectedNodeOrEdge">
          <svg viewBox="0 0 24 24" aria-hidden="true"><path :d="ICONS.trash" /></svg>
          Elimina {{ selectedEdgeId ? "connessione" : "nodo" }}</button>
        <button type="button" class="btn" title="Ripristina il grafo demo" @click="resetGraph">
          Reset grafo demo</button>
        <span class="dim small">
          <template v-if="pendingPort">Collegamento in corso: click su una porta
            {{ pendingPort.dir === "out" ? "input" : "output" }} di tipo {{ pendingPort.type }}
            (stessa porta per annullare).</template>
          <template v-else>Trascina i nodi · click porta output poi porta input per collegare ·
            click su un filo per selezionarlo, Canc per eliminarlo.
            Porte: ● image · ■ matte · ◆ value.</template>
        </span>
      </div>
      <div class="nodes-grid">
        <div class="graph-wrap">
          <svg class="graph" viewBox="0 0 980 560" role="img"
               aria-label="Grafo nodi di compositing"
               @pointermove="onGraphPointerMove" @pointerup="endNodeDrag">
            <defs>
              <pattern id="graph-grid" width="28" height="28" patternUnits="userSpaceOnUse">
                <path d="M 28 0 L 0 0 0 28" fill="none" stroke="#1e1e1e" stroke-width="1" />
              </pattern>
            </defs>
            <rect width="980" height="560" fill="url(#graph-grid)"
                  @pointerdown="selectedNodeId = null; selectedEdgeId = null; pendingPort = null" />
            <g v-for="edge in graphEdges" :key="edge.id">
              <path :d="edgePath(edge)" class="edge-hit"
                    @pointerdown.stop="selectedEdgeId = edge.id; selectedNodeId = null">
                <title>Connessione — click per selezionare, Canc per eliminare</title>
              </path>
              <path :d="edgePath(edge)" class="edge"
                    :class="{ selected: selectedEdgeId === edge.id, matte: edgeIsMatte(edge) }" />
            </g>
            <path v-if="pendingPort" class="edge pending"
                  :d="(() => {
                    const n = graphNodes.find(x => x.id === pendingPort.nodeId);
                    if (!n) return '';
                    const p = portPos(n, pendingPort.dir, pendingPort.portId);
                    return pendingPort.dir === 'out'
                      ? bezier(p.x, p.y, nodeMouse.x, nodeMouse.y)
                      : bezier(nodeMouse.x, nodeMouse.y, p.x, p.y);
                  })()" />
            <g v-for="node in graphNodes" :key="node.id" class="graph-node"
               :class="{ selected: selectedNodeId === node.id }"
               :transform="`translate(${node.x} ${node.y})`"
               @pointerdown="onNodePointerDown($event, node)">
              <rect class="node-box" :width="NODE_W" :height="nodeHeight(node)" rx="9" />
              <rect class="node-head" :width="NODE_W" height="34" rx="9" />
              <text class="node-kind" x="10" y="15">{{ NODE_DEFS[node.kind]?.label }}</text>
              <text class="node-label" x="10" y="29">{{ node.label.slice(0, 22) }}</text>
              <g v-for="port in NODE_DEFS[node.kind]?.inputs ?? []" :key="`in-${port.id}`"
                 class="port" :class="{ pending: pendingPort?.nodeId === node.id
                   && pendingPort?.portId === port.id && pendingPort?.dir === 'in' }"
                 :transform="`translate(0 ${52 + (NODE_DEFS[node.kind]?.inputs.indexOf(port) ?? 0) * 22})`"
                 @pointerdown="onPortPointerDown($event, node, 'in', port)">
                <title>Input {{ port.label }} ({{ port.type }}) — click per collegare</title>
                <circle v-if="port.type === 'image'" r="6" class="port-shape image" />
                <rect v-else-if="port.type === 'matte'" x="-6" y="-6" width="12" height="12"
                      class="port-shape matte" />
                <rect v-else x="-5" y="-5" width="10" height="10" transform="rotate(45)"
                      class="port-shape value" />
                <text class="port-label" x="11" y="4">{{ port.label }}</text>
              </g>
              <g v-for="port in NODE_DEFS[node.kind]?.outputs ?? []" :key="`out-${port.id}`"
                 class="port" :class="{ pending: pendingPort?.nodeId === node.id
                   && pendingPort?.portId === port.id && pendingPort?.dir === 'out' }"
                 :transform="`translate(${NODE_W} ${52 + (NODE_DEFS[node.kind]?.outputs.indexOf(port) ?? 0) * 22})`"
                 @pointerdown="onPortPointerDown($event, node, 'out', port)">
                <title>Output {{ port.label }} ({{ port.type }}) — click poi click su un input</title>
                <circle v-if="port.type === 'image'" r="6" class="port-shape image" />
                <rect v-else-if="port.type === 'matte'" x="-6" y="-6" width="12" height="12"
                      class="port-shape matte" />
                <rect v-else x="-5" y="-5" width="10" height="10" transform="rotate(45)"
                      class="port-shape value" />
                <text class="port-label out" :x="-11" y="4">{{ port.label }}</text>
              </g>
            </g>
          </svg>
        </div>
        <div class="nodes-side">
          <div class="card">
            <h3>Preview nodi</h3>
            <div class="preview-wrap small-preview">
              <canvas ref="nodesCanvas" width="480" height="270"
                      aria-label="Anteprima semplificata del grafo nodi"></canvas>
            </div>
            <p class="dim small">Preview nodi semplificata valutata in JS dal grafo
              (merge/mask/keyer approssimati): il render autorevole è Rust
              (<code>nodes.rs</code>). Grafo salvato in locale.</p>
          </div>
          <div class="card">
            <h3>Parametri nodo</h3>
            <div v-if="selEdge" class="node-params">
              <p class="small">Connessione selezionata:
                <strong>{{ graphNodes.find(n => n.id === selEdge.from)?.label }}</strong>
                → <strong>{{ graphNodes.find(n => n.id === selEdge.to)?.label }}</strong>
                ({{ selEdge.fromPort }} → {{ selEdge.toPort }})</p>
              <button type="button" class="btn" title="Elimina questa connessione (Canc)"
                      @click="deleteSelectedNodeOrEdge">Elimina connessione</button>
            </div>
            <div v-else-if="selNode" class="node-params">
              <p class="dim small">{{ NODE_DEFS[selNode.kind]?.label }} · posizione
                {{ selNode.x }}, {{ selNode.y }}</p>
              <label>Nome nodo
                <input v-model="selNode.label" type="text" aria-label="Nome nodo" />
              </label>
              <label v-if="NODE_DEFS[selNode.kind]?.amountLabel">
                {{ NODE_DEFS[selNode.kind]?.amountLabel }} · {{ selNode.amount }}
                <input v-model.number="selNode.amount" type="range"
                       :min="NODE_DEFS[selNode.kind]?.amountMin ?? 0"
                       :max="NODE_DEFS[selNode.kind]?.amountMax ?? 100" step="1"
                       :aria-label="NODE_DEFS[selNode.kind]?.amountLabel" />
              </label>
              <label v-if="NODE_DEFS[selNode.kind]?.amount2Label">
                {{ NODE_DEFS[selNode.kind]?.amount2Label }} · {{ selNode.amount2 }}
                <input v-model.number="selNode.amount2" type="range"
                       :min="NODE_DEFS[selNode.kind]?.amount2Min ?? 0"
                       :max="NODE_DEFS[selNode.kind]?.amount2Max ?? 100" step="1"
                       :aria-label="NODE_DEFS[selNode.kind]?.amount2Label" />
              </label>
              <label v-if="['solid', 'title', 'media'].includes(selNode.kind)">Colore (grigi)
                <select v-model="selNode.color" aria-label="Colore nodo in scala di grigi">
                  <option v-for="g in GRAYS" :key="g" :value="g">{{ g }}</option>
                </select>
              </label>
              <label v-if="selNode.kind === 'title'">Testo titolo
                <textarea v-model="selNode.text" rows="2" aria-label="Testo nodo titolo"></textarea>
              </label>
              <label v-if="selNode.kind === 'merge'">Blend merge (B sopra A)
                <select v-model="selNode.blend" aria-label="Blend mode merge">
                  <option v-for="b in BLENDS" :key="b" :value="b">{{ b }}</option>
                </select>
              </label>
              <button type="button" class="btn" :disabled="selNode.kind === 'output'"
                      title="Elimina questo nodo e le sue connessioni (Canc)"
                      @click="deleteSelectedNodeOrEdge">Elimina nodo</button>
            </div>
            <p v-else class="dim small">Seleziona un nodo per i parametri,
              o un filo per eliminarlo.</p>
          </div>
        </div>
      </div>
    </div>

    <div v-if="activeTab === '3d'" class="view-3d">
      <div class="nodes-grid">
        <div class="preview-col">
          <div class="preview-head">
            <h3>Preview 3D</h3>
            <span>Proiezione prospettica vera · lookAt + focale mm · depth-sort</span>
          </div>
          <div class="preview-wrap">
            <canvas ref="canvas3d" width="960" height="540"
                    aria-label="Anteprima 3D con camera prospettica"></canvas>
          </div>
          <p class="note">Quad layer trasformati con matrici mondo (parent inclusi: muovi il
            <strong>Null · regia</strong> e il pannello figlio lo segue), estrusione semplice
            per titolo/blocco, ombra offset, gizmo XYZ in angolo. Shading luci e
            profondità di campo (aperture/focus) sono approssimazioni canvas;
            render autorevole Rust. Scena salvata in locale.</p>
          <button type="button" class="btn" title="Ripristina camera, luci e layer demo"
                  @click="resetScene">Reset scena demo</button>
        </div>
        <div class="right-col static-col">
          <div class="card">
            <h3>Camera</h3>
            <div v-for="field in CAMERA_FIELDS" :key="field.key" class="prop-row cam-row">
              <label :for="`cam-${field.key}`">{{ field.label }}</label>
              <input :id="`cam-${field.key}`" v-model.number="camera3d[field.key]" type="range"
                     :min="field.min" :max="field.max" :step="field.step" />
              <span class="mono small">{{ field.unit === "f/" ? "f/" : "" }}{{ camera3d[field.key] }}{{ field.unit === "f/" ? "" : field.unit }}</span>
            </div>
            <h4>Luci</h4>
            <div v-for="field in LIGHT_FIELDS" :key="field.key" class="prop-row cam-row">
              <label :for="`light-${field.key}`">{{ field.label }}</label>
              <input :id="`light-${field.key}`" v-model.number="lights3d[field.key]" type="range"
                     min="0" max="100" step="1" />
              <span class="mono small">{{ lights3d[field.key] }}%</span>
            </div>
          </div>
          <div class="card">
            <h3>Layer 3D</h3>
            <div class="layer-list">
              <div v-for="layer in layers3d" :key="layer.id" class="layer-row"
                   :class="{ selected: selectedLayerId === layer.id }">
                <button type="button" class="layer-name" :title="`Seleziona ${layer.name}`"
                        @click="selectedLayerId = layer.id">
                  <strong>{{ layer.name }}</strong>
                  <small>{{ layer.kind }}<template v-if="layer.parentId">
                    · figlio di {{ layers3d.find(l => l.id === layer.parentId)?.name }}</template></small>
                </button>
                <button type="button" class="mini" :class="{ active: layer.visible }"
                        :aria-pressed="layer.visible"
                        :title="layer.visible ? `Nascondi ${layer.name}` : `Mostra ${layer.name}`"
                        @click="layer.visible = !layer.visible">{{ layer.visible ? "◉" : "○" }}</button>
              </div>
            </div>
            <div v-if="selLayer3d" class="node-params">
              <h4>{{ selLayer3d.name }}</h4>
              <label>Nome
                <input v-model="selLayer3d.name" type="text" aria-label="Nome layer 3D" />
              </label>
              <label>Parent
                <select :value="selLayer3d.parentId ?? ''" aria-label="Layer padre"
                        @change="setParent3d">
                  <option value="">Nessuno</option>
                  <option v-for="layer in layers3d.filter(l => l.id !== selLayer3d.id)"
                          :key="layer.id" :value="layer.id">{{ layer.name }}</option>
                </select>
              </label>
              <div class="grid3">
                <label>Pos X<input v-model.number="selLayer3d.x" type="number" step="0.1" /></label>
                <label>Pos Y<input v-model.number="selLayer3d.y" type="number" step="0.1" /></label>
                <label>Pos Z<input v-model.number="selLayer3d.z" type="number" step="0.1" /></label>
                <label>Rot X°<input v-model.number="selLayer3d.rx" type="number" step="1" /></label>
                <label>Rot Y°<input v-model.number="selLayer3d.ry" type="number" step="1" /></label>
                <label>Rot Z°<input v-model.number="selLayer3d.rz" type="number" step="1" /></label>
              </div>
              <label>Scala {{ selLayer3d.scale.toFixed(2) }}
                <input v-model.number="selLayer3d.scale" type="range" min="0.1" max="3.5" step="0.05"
                       aria-label="Scala layer 3D" />
              </label>
              <label v-if="selLayer3d.kind !== 'null'">Colore (grigi)
                <select v-model="selLayer3d.color" aria-label="Colore layer in scala di grigi">
                  <option v-for="g in GRAYS" :key="g" :value="g">{{ g }}</option>
                </select>
              </label>
              <label v-if="selLayer3d.kind === 'title'">Testo estruso
                <input v-model="selLayer3d.text" type="text" aria-label="Testo titolo estruso" />
              </label>
              <p v-if="selLayer3d.kind === 'null'" class="dim small">
                Null selezionato: cambia Pos/Rot qui sopra e guarda il pannello figlio
                seguirlo in preview (gerarchia parent reale nelle matrici mondo).</p>
            </div>
          </div>
        </div>
      </div>
    </div>

    <div v-if="activeTab === 'pacchetti'" class="packs-view">
      <div class="packs-grid">
        <section class="card packs-main" aria-label="Pacchetti opzionali">
          <h3>Pacchetti opzionali <span class="badge rust">Pianificati</span></h3>
          <p class="note">Modello Godot: il <strong>core resta leggero</strong> e installabile
            da solo; i pacchetti grandi vivono come <strong>asset di release separati, fuori dal
            repository</strong>, e si scaricano solo se servono. Qui componi il piano:
            dimensioni <strong>stimate</strong>, nessun asset è ancora pubblicato.</p>

          <div class="packs-controls">
            <span class="packs-controls-label" id="pack-budget-label">Budget</span>
            <div class="packs-budgets" role="group" aria-labelledby="pack-budget-label">
              <button v-for="budget in PACK_BUDGETS_MB" :key="budget" type="button"
                      class="btn small" :class="{ active: packBudgetMb === budget }"
                      :aria-pressed="packBudgetMb === budget"
                      :title="`Imposta il budget a ${budget} MB (la selezione non cambia finché non premi Piano automatico)`"
                      @click="packBudgetMb = budget">{{ budget }} MB</button>
            </div>
            <button type="button" class="btn small primary"
                    title="Seleziona in ordine di priorità (ffmpeg, template, LUT/font, esempi, docs, AI matting, trascrizione, upscale, chat) finché il budget lo permette"
                    @click="applyAutoPackPlan">Piano automatico</button>
            <button type="button" class="btn small" :disabled="!selectedPackIds.length"
                    title="Deseleziona tutti i pacchetti" @click="clearPackSelection">Azzera</button>
          </div>

          <div class="packs-progress" aria-live="polite">
            <div class="row-between packs-progress-head">
              <span>Selezionato <strong class="mono">~{{ fmtPackMb(packTotalMb) }}</strong>
                <span v-if="packTotalMb >= 1000" class="dim">({{ packTotalMb }} MB stimati)</span>
                <span class="dim">· {{ selectedPackIds.length }}/{{ OPTIONAL_PACKS.length }} pacchetti</span></span>
              <span class="mono small" :title="`Budget corrente: ${packBudgetMb} MB`">
                {{ packBudgetPct }}% di {{ packBudgetMb }} MB ·
                <template v-if="packRemainingMb >= 0">restano ~{{ packRemainingMb }} MB</template>
                <template v-else><strong>oltre budget di ~{{ -packRemainingMb }} MB</strong></template>
              </span>
            </div>
            <div class="packs-bar" role="progressbar" :aria-valuenow="packTotalMb"
                 aria-valuemin="0" :aria-valuemax="PACK_BAR_MAX_MB"
                 :aria-label="`Totale selezionato stimato ${packTotalMb} MB su budget ${packBudgetMb} MB, scala barra ${PACK_BAR_MAX_MB} MB`"
                 title="Barra in scala 0–2,4 GB: tratto pieno entro il budget, tratteggio oltre; tacche = budget e limite asset Release 2 GiB">
              <span class="packs-bar-fill" :style="{ width: `${packFillPct}%` }"></span>
              <span v-if="packOverPct > 0" class="packs-bar-over"
                    :style="{ left: `${packBudgetMarkerPct}%`, width: `${packOverPct}%` }"></span>
              <span class="packs-bar-marker budget" :style="{ left: `${packBudgetMarkerPct}%` }"
                    :title="`Budget: ${packBudgetMb} MB`"></span>
              <span class="packs-bar-marker bundle" :style="{ left: `${packBundleMarkerPct}%` }"
                    title="Limite singolo asset GitHub Release: 2 GiB (2.147 MB)"></span>
            </div>
            <div class="packs-bar-legend small dim">
              <span>0</span>
              <span title="Tacca piena: budget selezionato">▏Budget {{ packBudgetMb }} MB</span>
              <span title="Tacca tratteggiata: riferimento bundle completo">┆Limite asset Release 2 GiB</span>
              <span>scala 1,6 GB</span>
            </div>
          </div>

          <div class="packs-list">
            <label v-for="pack in OPTIONAL_PACKS" :key="pack.id" class="pack-row"
                   :class="{ selected: selectedPackIds.includes(pack.id) }"
                   :title="`${pack.name} · priorità piano automatico ${pack.priority} · dimensione stimata ~${pack.sizeMb} MB · stato: pianificato, asset non ancora pubblicato`">
              <input v-model="selectedPackIds" type="checkbox" :value="pack.id"
                     :aria-label="`Seleziona ${pack.name}, circa ${pack.sizeMb} MB stimati`" />
              <span class="pack-info">
                <strong>{{ pack.name }}</strong>
                <small>{{ pack.desc }}</small>
              </span>
              <span class="pack-meta">
                <span class="badge">{{ pack.category }}</span>
                <span class="mono pack-size">~{{ pack.sizeMb }} MB <small>stima</small></span>
                <span class="badge rust" title="Asset non ancora pubblicato: nessun download disponibile">Pianificato</span>
              </span>
            </label>
          </div>
          <p class="dim small">Il piano automatico è un piano universale: include entrambe le
            varianti FFmpeg (Windows + Linux). Per una sola piattaforma deseleziona l'altra.
            Selezionando tutto si arriva a ~2,17 GB stimati, oltre il riferimento bundle
            completo: pesa soprattutto Qwen2.5-1.5B GGUF da ~1.120 MB; il bundle Full per singola piattaforma (una sola build FFmpeg) sta sotto il limite 2 GiB del singolo asset Release.</p>
        </section>

        <aside class="packs-side" aria-label="Riepilogo pacchetti selezionati">
          <section class="card">
            <h3>Riepilogo per categoria</h3>
            <div class="packs-summary">
              <div v-for="row in packCategorySummary" :key="row.category" class="packs-summary-row"
                   :class="{ empty: !row.selectedCount }"
                   :title="`${row.category}: ${row.selectedCount} di ${row.totalCount} pacchetti selezionati, circa ${row.sizeMb} MB stimati`">
                <span>{{ row.category }}
                  <small class="dim">{{ row.selectedCount }}/{{ row.totalCount }}</small></span>
                <strong class="mono">~{{ fmtPackMb(row.sizeMb) }}</strong>
              </div>
              <div class="packs-summary-row total">
                <span>Totale selezionato</span>
                <strong class="mono">~{{ fmtPackMb(packTotalMb) }}</strong>
              </div>
            </div>
            <p class="dim small">Budget {{ packBudgetMb }} MB ·
              <template v-if="packRemainingMb >= 0">margine ~{{ packRemainingMb }} MB</template>
              <template v-else>eccedenza ~{{ -packRemainingMb }} MB: deseleziona qualcosa
                o alza il budget</template>.
              Cambiare budget non tocca la selezione: premi «Piano automatico» per ricalcolarla.</p>
          </section>
          <section class="card">
            <h3>Download e verifica</h3>
            <p class="note">Oggi è solo un piano: <strong>nessun asset è ancora pubblicato</strong>,
              quindi da qui non parte nessun download. Le dimensioni sono stime e possono
              cambiare alla pubblicazione.</p>
            <p class="note">Quando gli asset saranno pubblicati, il pack manager Rust
              verificherà il checksum <strong>SHA-256</strong> di ogni pacchetto prima
              dell'installazione:</p>
            <p class="packs-cli">
              <code title="Elenca i pacchetti del manifest">vtool-cli packs list</code>
              <code title="Calcola il piano entro un budget">vtool-cli packs plan</code>
              <code title="Verifica i checksum SHA-256 dei pacchetti scaricati">vtool-cli packs verify</code>
            </p>
            <button type="button" class="btn" disabled
                    title="Asset non ancora pubblicati: il download si attiverà con la release dei pacchetti">
              Download non disponibile — asset non ancora pubblicati</button>
          </section>
        </aside>
      </div>
    </div>

    <div v-if="activeTab === 'modelli'" class="models-view">
      <section class="card" aria-label="Modelli AI locali">
        <h3>Modelli AI locali <span class="badge">Profilo hardware → modello consigliato</span></h3>
        <p class="note">Il bundle <strong>Full (2 GiB)</strong> include già
          <strong>Qwen2.5-1.5B</strong> (~1,12 GB), <strong>Whisper small-q5_1</strong>
          (~190 MB, MIT) e <strong>U2-Net</strong> (~168 MB, Apache-2.0): gira tutto
          anche su 8 GB di RAM. I modelli LLM più grandi sono
          <strong>model pack separati pianificati</strong>, divisi in parti da meno di
          1,9 GiB come asset di release a parte: da qui non parte nessun download finto,
          trovi i comandi CLI da copiare.</p>
        <p class="warn small"><strong>Classe 35B, verità chiara:</strong> il modello concreto è
          <strong>Qwen2.5-32B Q4_K_M, ~19,85 GB</strong>. Richiede
          <strong>RAM ≥ 32 GB oppure VRAM ≥ 24 GB</strong>, si scarica come model pack
          multi-parte separato ({{ modelParts(AI_MODELS[3]!) }} parti &lt; 1,9 GiB),
          <strong>non sta nel bundle Full da 2 GiB</strong> e
          <strong>non gira su profili 8/16 GB</strong> senza una GPU da 24 GB VRAM.</p>

        <div class="models-profile" role="group" aria-label="Profilo hardware">
          <span class="workspace-label">RAM</span>
          <button v-for="gb in [8, 16, 32, 64]" :key="`ram-${gb}`" type="button" class="btn small"
                  :class="{ active: ramGb === gb }" :aria-pressed="ramGb === gb"
                  @click="ramGb = gb">{{ gb }} GB</button>
          <span class="workspace-label">VRAM GPU</span>
          <button v-for="gb in [0, 6, 8, 12, 24]" :key="`vram-${gb}`" type="button" class="btn small"
                  :class="{ active: vramGb === gb }" :aria-pressed="vramGb === gb"
                  @click="vramGb = gb">{{ gb === 0 ? "Nessuna" : `${gb} GB` }}</button>
        </div>
        <p class="models-recommended" aria-live="polite">
          Con <strong>{{ ramGb }} GB RAM</strong> e
          <strong>{{ vramGb ? `${vramGb} GB VRAM` : "nessuna GPU dedicata" }}</strong>
          il modello LLM consigliato è
          <strong>{{ recommendedModel.name }}</strong>
          ({{ fmtModelSize(recommendedModel.sizeGb) }},
          {{ recommendedModel.status === "full" ? "già incluso nel Full" : "model pack separato pianificato" }}).
        </p>

        <div class="model-list">
          <article v-for="model in AI_MODELS" :key="model.id" class="model-card"
                   :class="{ recommended: model.id === recommendedModel.id,
                             'not-runnable': !modelRuns(model) }">
            <header class="model-card-head">
              <strong>{{ model.name }}</strong>
              <span class="badge">{{ model.kind }}</span>
              <span class="badge" :class="{ rust: model.status === 'pack' }">
                {{ model.status === "full" ? "Incluso nel Full" : "Model pack separato pianificato" }}</span>
            </header>
            <p class="model-note">{{ model.note }}</p>
            <dl class="model-meta">
              <div><dt>Dimensione</dt><dd class="mono nowrap">{{ fmtModelSize(model.sizeGb) }}</dd></div>
              <div><dt>Parti &lt; 1,9 GiB</dt>
                <dd class="mono nowrap">{{ model.status === "full" ? "1 · nel Full" : modelParts(model) }}</dd></div>
              <div><dt>Requisiti</dt><dd>{{ modelReq(model) }}</dd></div>
              <div><dt>Licenza</dt><dd class="nowrap">{{ model.license }}</dd></div>
            </dl>
            <footer class="model-card-foot">
              <span v-if="model.id === recommendedModel.id" class="badge solid">Consigliato sul tuo profilo</span>
              <span v-else-if="!modelRuns(model)" class="badge rust">Non gira sul tuo profilo</span>
              <span v-else class="badge">Gira sul tuo profilo</span>
              <button v-if="model.status === 'pack'" type="button" class="btn small model-copy"
                      :title="`Copia: ${modelDownloadCommand(model)}`"
                      @click="copyCommand(modelDownloadCommand(model))">Copia comando</button>
            </footer>
          </article>
        </div>

        <div class="strat" aria-label="Inferenza stratificata MoE GPU RAM SSD">
          <h4>Inferenza stratificata (MoE GPU/RAM/SSD)</h4>
          <p class="note">I MoE come <strong>Qwen3.6-35B-A3B</strong> hanno ~35B parametri
            totali ma ne attivano ~3B per token: il peso su disco è quello dei 35B.
            La tecnica stile <strong>Strata</strong> distribuisce i tier: attention, router,
            shared expert, KV ed expert <strong>caldi in VRAM</strong>, expert
            <strong>freddi in RAM</strong> calcolati da CPU, pesi freddissimi su
            <strong>SSD via mmap/paging</strong>. Verità chiara: le review Strata indicano
            <strong>32–52 GB RAM</strong> per questo modello in Q4_K_M (~20 GB).
            Hardware <strong>confermato di Francy: RTX 4060 Laptop 8 GB VRAM (Ada),
            16 GB RAM, Intel i7 13a generazione (AVX2, niente AVX-512</strong>: expert
            freddi e layer su CPU vanno senza AVX-512), <strong>SSD NVMe assunto</strong>
            e modificabile nel planner qui sotto. Su 16+8 stanno solo quant estremi
            <strong>IQ2_XXS (~10,6 GB) / Q2_K (~12,5 GB)</strong>: sperimentale, lento,
            qualità ridotta, paging e usura SSD possibili, nessuna fluidità promessa.
            E 16+8 sono i <strong>lordi</strong>: le tre modalità qui sotto sottraggono
            prima le riserve di preview/sistema/app e ragionano sul
            <strong>budget netto</strong> che resta al modello.</p>

          <div class="models-profile strat-presets" role="group" aria-label="Preset profilo inferenza">
            <button v-for="preset in STRAT_PRESETS" :key="preset.label" type="button"
                    class="btn small" :class="{ active: ramGb === preset.ram && vramGb === preset.vram }"
                    :aria-pressed="ramGb === preset.ram && vramGb === preset.vram"
                    @click="ramGb = preset.ram; vramGb = preset.vram;
                            if (preset.ssd) stratSsd = preset.ssd">{{ preset.label }}</button>
          </div>

          <h4>Modalità d'uso sul laptop di Francy (budget netti, click per applicare)</h4>
          <div class="mode-grid" role="group" aria-label="Modalità d'uso inferenza locale">
            <article v-for="mode in stratModes" :key="mode.id" class="mode-card"
                     :class="{ selected: stratModeId === mode.id }"
                     @click="selectStratMode(mode)">
              <button type="button" class="mode-head"
                      :aria-pressed="stratModeId === mode.id"
                      :title="`Applica modalità ${mode.title}: profilo 16 GB + 8 GB VRAM, SSD NVMe e modello nel planner sotto`"
                      @click.stop="selectStratMode(mode)">
                <span class="mode-title">{{ mode.title }}</span>
                <span v-if="stratModeId === mode.id" class="badge solid">Selezionata</span>
                <span class="mode-verdict"><span aria-hidden="true">{{ mode.verdict.icon }}</span>
                  {{ mode.verdict.label }}</span>
              </button>
              <p class="mode-tagline">{{ mode.tagline }}</p>
              <dl class="mode-numbers">
                <div><dt>Riserva VRAM</dt>
                  <dd><strong>{{ fmt1(mode.reserveVramGb) }} GB</strong> — {{ mode.reserveVramNote }}</dd></div>
                <div><dt>Budget netto modello VRAM</dt>
                  <dd><strong>{{ fmt1(mode.budgetVramGb) }} GB</strong> (8,0 lordi − riserva)</dd></div>
                <div><dt>Riserva RAM</dt>
                  <dd><strong>{{ fmt1(mode.reserveRamGb) }} GB</strong> — {{ mode.reserveRamNote }};
                    budget RAM modello <strong>{{ fmt1(mode.budgetRamGb) }} GB</strong> (16,0 lordi − riserva)</dd></div>
                <div><dt>Modello</dt>
                  <dd><strong>{{ mode.modelLabel }}</strong> · contesto {{ mode.ctx }}</dd></div>
                <div><dt>Allocazione stimata</dt>
                  <dd>VRAM ~{{ fmt1(mode.modelVramGb) }} GB ({{ mode.modelVramNote }});
                    RAM ~{{ fmt1(mode.modelRamGb) }} GB ({{ mode.modelRamNote }});
                    libero ~{{ fmt1(mode.freeVramGb) }} GB VRAM / ~{{ fmt1(mode.freeRamGb) }} GB RAM</dd></div>
              </dl>
              <ul class="mode-notes">
                <li v-for="note in mode.notes" :key="note">{{ note }}</li>
              </ul>
              <div class="cli-row mode-cmds">
                <button type="button" class="cli-chip mono"
                        :title="`Copia comando llama.cpp modalità ${mode.title}: ${mode.llamaCommand}`"
                        @click.stop="copyCommand(mode.llamaCommand)">{{ mode.llamaCommand }}</button>
                <button type="button" class="cli-chip mono"
                        :title="`Copia comando VTool modalità ${mode.title}: ${mode.vtoolCommand}`"
                        @click.stop="copyCommand(mode.vtoolCommand)">{{ mode.vtoolCommand }}</button>
              </div>
            </article>
          </div>
          <p class="dim small">Click su una card: imposta RAM 16 GB, VRAM 8 GB, SSD NVMe e il
            modello coerente nel planner qui sotto (Compositing → 3B, Assistente → 7B,
            35B → Qwen3.6-35B-A3B). -t 8 va adattato ai core fisici dell'i7; nel 35B
            --n-cpu-moe 22 è il punto di partenza con riserva 0,5 GB (il planner senza
            riserva dà ~21): alzalo se la VRAM va in OOM, abbassalo se RAM/SSD soffrono.
            I comandi --preset francy --mode … sono il piano dichiarato per questo
            hardware; llama.cpp resta motore esterno, non incluso in VTool.</p>

          <div class="budget-net" aria-live="polite">
            <h4>Budget netto — {{ selectedStratMode.title }}
              ({{ selectedStratMode.verdict.icon }} {{ selectedStratMode.verdict.label }})</h4>
            <div class="budget-row">
              <span class="budget-label">VRAM 8,0 GB</span>
              <div class="strat-bar budget-bar" role="img"
                   :aria-label="`VRAM: riserva ${fmt1(selectedStratMode.reserveVramGb)} GB, modello ${fmt1(selectedStratMode.modelVramGb)} GB, libero ${fmt1(selectedStratMode.freeVramGb)} GB su 8 GB`">
                <span class="budget-seg reserve"
                      :style="{ width: `${(selectedStratMode.reserveVramGb / 8) * 100}%` }"
                      :title="`Riserva ${fmt1(selectedStratMode.reserveVramGb)} GB: ${selectedStratMode.reserveVramNote}`"></span>
                <span class="budget-seg model"
                      :style="{ width: `${(selectedStratMode.modelVramGb / 8) * 100}%` }"
                      :title="`Modello ~${fmt1(selectedStratMode.modelVramGb)} GB in VRAM`"></span>
                <span v-if="selectedStratMode.freeVramGb > 0.01" class="budget-seg free"
                      :style="{ width: `${(selectedStratMode.freeVramGb / 8) * 100}%` }"
                      :title="`Libero ~${fmt1(selectedStratMode.freeVramGb)} GB`"></span>
              </div>
              <span class="budget-legend">
                <span><i class="strat-swatch budget-swatch reserve"></i>Riserva
                  {{ fmt1(selectedStratMode.reserveVramGb) }} GB</span>
                <span><i class="strat-swatch budget-swatch model"></i>Modello
                  ~{{ fmt1(selectedStratMode.modelVramGb) }} GB
                  (budget netto {{ fmt1(selectedStratMode.budgetVramGb) }} GB)</span>
                <span><i class="strat-swatch budget-swatch free"></i>Libero
                  ~{{ fmt1(selectedStratMode.freeVramGb) }} GB</span>
              </span>
            </div>
            <div class="budget-row">
              <span class="budget-label">RAM 16,0 GB</span>
              <div class="strat-bar budget-bar" role="img"
                   :aria-label="`RAM: sistema e app ${fmt1(selectedStratMode.reserveRamGb)} GB, modello ${fmt1(selectedStratMode.modelRamGb)} GB, libero ${fmt1(selectedStratMode.freeRamGb)} GB su 16 GB`">
                <span class="budget-seg reserve"
                      :style="{ width: `${(selectedStratMode.reserveRamGb / 16) * 100}%` }"
                      :title="`Sistema/app ${fmt1(selectedStratMode.reserveRamGb)} GB: ${selectedStratMode.reserveRamNote}`"></span>
                <span class="budget-seg model"
                      :style="{ width: `${(selectedStratMode.modelRamGb / 16) * 100}%` }"
                      :title="`Modello ~${fmt1(selectedStratMode.modelRamGb)} GB in RAM`"></span>
                <span v-if="selectedStratMode.freeRamGb > 0.01" class="budget-seg free"
                      :style="{ width: `${(selectedStratMode.freeRamGb / 16) * 100}%` }"
                      :title="`Libero ~${fmt1(selectedStratMode.freeRamGb)} GB`"></span>
              </div>
              <span class="budget-legend">
                <span><i class="strat-swatch budget-swatch reserve"></i>Sistema/app
                  {{ fmt1(selectedStratMode.reserveRamGb) }} GB</span>
                <span><i class="strat-swatch budget-swatch model"></i>Modello
                  ~{{ fmt1(selectedStratMode.modelRamGb) }} GB
                  (budget netto {{ fmt1(selectedStratMode.budgetRamGb) }} GB)</span>
                <span><i class="strat-swatch budget-swatch free"></i>Libero
                  ~{{ fmt1(selectedStratMode.freeRamGb) }} GB</span>
              </span>
            </div>
            <p class="dim small">Segmenti proporzionali ai lordi (8 GB VRAM / 16 GB RAM):
              riserva e sistema/app si sottraggono prima, il modello vive nel netto.
              Riserve, KV/buffer e cache mmap sono stime prudenti dichiarate: verifica
              l'occupazione reale (OOM, paging, throttling) sul laptop, nessuna velocità
              promessa. SSD NVMe assunto: se il disco è SATA/HDD cambialo nel planner
              qui sotto, il 35B peggiora molto.</p>
          </div>

          <div class="opt" data-testid="ottimizzazioni-vtool"
               aria-label="Ottimizzazioni VTool sopra la stratificazione">
            <h4>Ottimizzazioni VTool <span class="badge">nostre, sopra llama.cpp/Strata (MIT)</span></h4>
            <p class="note">Politiche originali VTool sopra il motore esterno: profili di
              potenza, governatore, cache expert predittiva, precisione mista, contesto
              adattivo, speculative con fallback. Onestà: <strong>riducono gli sprechi,
              non creano RAM</strong> — il 35B su 16+8 resta
              <strong>○ sperimentale lento</strong>, nessuna tok/s o accuratezza promessa.
              Modalità agganciata: <strong>{{ selectedStratMode.title }}</strong>
              (budget netto VRAM {{ fmt1(selectedStratMode.budgetVramGb) }} GB dalle card
              qui sopra); profilo e slider qui sotto sono stato locale di questa sezione.</p>

            <div class="opt-profiles" role="group" aria-label="Profilo di potenza ottimizzazioni">
              <button v-for="p in OPT_PROFILES" :key="p.id" type="button" class="btn small"
                      :class="{ active: optProfileId === p.id }"
                      :aria-pressed="optProfileId === p.id"
                      :data-opt-profile="p.id"
                      :title="`${p.title}: ${p.tagline}`"
                      @click="selectOptProfile(p.id)">{{ p.title }}</button>
              <span class="dim small">{{ optProfile.tagline }}</span>
            </div>
            <dl class="opt-values" aria-live="polite">
              <div><dt>Thread compute P-core (cap)</dt>
                <dd><strong data-opt-pthreads>{{ optProfile.pThreads }}</strong>
                  <span class="dim">dichiarati, da tarare sui core fisici dell'i7</span></dd></div>
              <div><dt>Thread E-core IO/prefetch</dt>
                <dd><strong data-opt-ethreads>{{ optProfile.eThreads }}</strong>
                  <span class="dim">mmap, readahead, copia expert</span></dd></div>
              <div><dt>Cap contesto profilo</dt>
                <dd><strong data-opt-ctxcap>{{ optProfile.ctxCap }}</strong>
                  <span class="dim">token{{ optProfile.id === "studio-35b"
                    ? " (corto apposta per il 35B)" : "" }}</span></dd></div>
              <div><dt>Target utilizzo max CPU/GPU</dt>
                <dd><strong data-opt-util>{{ optProfile.utilTargetPct }}%</strong>
                  <span class="dim">target del governatore, non garanzia</span></dd></div>
              <div><dt>Pausa render background in inferenza</dt>
                <dd><strong data-opt-pauserender>{{ optProfile.pauseBackgroundRender ? "Sì" : "No" }}</strong></dd></div>
              <div><dt>VRAM residua a expert cache</dt>
                <dd><strong data-opt-cachefrac>{{ fmtPct1(optProfile.expertCacheVramFrac * 100) }}</strong>
                  <span class="dim">del budget netto = ~{{ fmt1(optResidualVramGb) }} GB
                    su {{ fmt1(selectedStratMode.budgetVramGb) }} GB ({{ selectedStratMode.title }})</span></dd></div>
            </dl>

            <div class="opt-sliders">
              <label>Contesto richiesto: <strong data-opt-ctx>{{ optCtx }}</strong> token
                <span class="dim">(effettivo <strong data-opt-ctxeff>{{ optCtxEffective }}</strong>,
                  cap profilo {{ optProfile.ctxCap }})</span>
                <input type="range" min="4096" max="32768" step="1024" v-model.number="optCtx"
                       data-opt-ctx-slider aria-label="Contesto richiesto in token, slider">
                <span v-if="optCtxOverCap" class="opt-warn" data-opt-ctxwarn>⚠ Richiesto
                  {{ optCtx }} oltre il cap {{ optProfile.ctxCap }} del profilo
                  {{ optProfile.title }}: effettivo limitato a {{ optCtxEffective }}.
                  Per usarlo davvero serve alzare il cap (più KV in VRAM, meno expert caldi).</span>
                <span class="dim small" data-opt-kv>Nota KV: contesto richiesto {{ optCtx }}
                  → KV <strong>{{ optKvQuant }}</strong>{{ optCtx > 16384
                    ? " (oltre 16384 la KV passa a q4_0: metà memoria, qualità KV ridotta)"
                    : " (q8_0 fino a 16384; oltre, la nota passa a q4_0)" }}.</span>
              </label>
              <label>Target termico GPU: <strong data-opt-temp>{{ optThermalTargetC }}°C</strong>
                <input type="range" min="70" max="90" step="1" v-model.number="optThermalTargetC"
                       data-opt-temp-slider aria-label="Target termico GPU in gradi Celsius, slider">
                <span class="dim small">Governatore: sopra {{ optThermalTargetC }}°C riduce in
                  ordine thread compute, contesto effettivo e slot cache finché la GPU non
                  rientra; a batteria avvisa di collegare il caricatore (a batteria potenza
                  CPU/GPU cala e il 35B diventa inutilizzabile). Target dichiarato, il
                  throttling vero dipende da raffreddamento e firmware.</span>
              </label>
            </div>

            <h4>Simulazione expert cache — LRU vs predittiva VTool (trace sintetico)</h4>
            <p class="dim small">Trace router <strong>sintetico deterministico</strong> dichiarato:
              {{ OPT_TRACE_STEPS }} step, {{ OPT_EXPERTS }} expert, top-k {{ OPT_TOPK }}, hot set di
              dominio (52 expert, scelta skewed) + co-occorrenza (+1/+7) + drift di dominio
              ogni 150 step + ~8% freddi casuali, seed fisso. La predittiva sfratta per
              punteggio da <strong>sola storia passata</strong> (frequenza con decay, prior di
              dominio su finestra recente, co-occorrenza col passo precedente, freschezza).
              Hit-rate = confronto relativo tra politiche a parità di slot su questo trace,
              <strong>non</strong> una misura sul modello vero né una velocità promessa.
              A cache molto grande LRU pareggia o supera di poco la predittiva: anche quello
              è nel grafico, muovi lo slider.</p>
            <div class="opt-sliders">
              <label>Slot expert cache: <strong data-opt-slots>{{ optSlots }}</strong>
                <span class="dim">(derivati: {{ optSlotsDerived }} da VRAM residua
                  ~{{ fmt1(optResidualVramGb) }} GB ÷ {{ OPT_EXPERT_SLOT_MB }} MB/slot stimati,
                  clamp 8–64{{ optSlotsOverride !== null ? "; override manuale attivo" : "" }})</span>
                <input type="range" min="8" max="64" step="1" :value="optSlots"
                       data-opt-slots-slider aria-label="Slot expert cache, slider"
                       @input="onOptSlotsInput">
                <span v-if="optSlotsOverride !== null">
                  <button type="button" class="btn small" data-opt-slots-auto
                          @click="optSlotsOverride = null">Torna agli slot automatici da VRAM residua ({{ optSlotsDerived }})</button>
                </span>
              </label>
            </div>
            <div class="opt-sim" aria-live="polite">
              <div class="opt-sim-row">
                <span class="opt-sim-label">LRU</span>
                <div class="opt-bar" role="img"
                     :aria-label="`Hit-rate LRU ${fmtPct1(optSim.lruHitPct)} su trace sintetico, ${optSim.slots} slot`">
                  <span class="opt-bar-fill lru" :style="{ width: `${optSim.lruHitPct}%` }"></span>
                </div>
                <span class="opt-sim-value" data-opt-lru>{{ fmtPct1(optSim.lruHitPct) }}</span>
              </div>
              <div class="opt-sim-row">
                <span class="opt-sim-label">Predittiva VTool</span>
                <div class="opt-bar" role="img"
                     :aria-label="`Hit-rate predittiva VTool ${fmtPct1(optSim.predHitPct)} su trace sintetico, ${optSim.slots} slot`">
                  <span class="opt-bar-fill pred" :style="{ width: `${optSim.predHitPct}%` }"></span>
                </div>
                <span class="opt-sim-value" data-opt-pred>{{ fmtPct1(optSim.predHitPct) }}</span>
              </div>
              <p class="dim small" data-opt-sim-note>{{ optSim.slots }} slot su
                {{ optSim.total }} accessi sintetici: miss LRU {{ optSim.lruMiss }} vs
                predittiva {{ optSim.predMiss }}; byte trasferiti stimati relativi
                (miss × {{ OPT_EXPERT_SLOT_MB }} MB/slot, stima dichiarata):
                LRU ~{{ fmt1(optSim.lruGb) }} GB vs predittiva ~{{ fmt1(optSim.predGb) }} GB
                ({{ optSim.savedPct >= 0
                  ? `−${fmtPct1(optSim.savedPct)} di traffico stimato sul trace`
                  : `+${fmtPct1(-optSim.savedPct)} di traffico stimato sul trace: a questi slot LRU vince` }}).
                Serve il confronto, non è traffico reale misurato: sul modello vero contano
                router, layer e quant reali, da misurare con l'autotune qui sotto.</p>
            </div>

            <h4>Tecniche applicate — profilo {{ optProfile.title }} × modalità {{ selectedStratMode.title }}</h4>
            <ul class="opt-tech">
              <li v-for="tech in optTechniques" :key="tech.name">
                <span class="opt-tech-head"><strong>{{ tech.name }}</strong>
                  <span class="badge">{{ tech.status }}</span></span>
                <span class="dim">{{ tech.detail }}</span>
              </li>
            </ul>

            <h4>Autotune misurato sulla tua macchina (click per copiare)</h4>
            <div class="cli-row">
              <button type="button" class="cli-chip mono" data-opt-cmd-autotune
                      :title="`Copia: ${OPT_AUTOTUNE_CMD}`"
                      @click="copyCommand(OPT_AUTOTUNE_CMD)">{{ OPT_AUTOTUNE_CMD }}</button>
              <button type="button" class="cli-chip mono" data-opt-cmd-score
                      :title="`Copia: ${OPT_SCORE_CMD}`"
                      @click="copyCommand(OPT_SCORE_CMD)">{{ OPT_SCORE_CMD }}</button>
            </div>
            <p class="dim small">I numeri veri li dà l'autotune <strong>misurato sul laptop</strong>,
              non questa pagina: griglia su quant, --n-cpu-moe, contesto, ubatch, thread P/E e
              tipo KV, con scoring su tok/s + TTFT + picchi RAM/VRAM + termica (sessioni brevi,
              caricatore collegato, base ventilata). Il piano qui sopra è il punto di partenza
              dichiarato da verificare: se la misura dice altro, vince la misura.</p>
          </div>

          <div class="strat-controls">
            <label>RAM di sistema: <strong>{{ ramGb }} GB</strong>
              <span class="strat-slider-row">
                <input type="range" min="4" max="128" step="1" v-model.number="ramGb"
                       aria-label="RAM in GB, slider">
                <input type="number" min="4" max="128" step="1" v-model.number="ramGb"
                       aria-label="RAM in GB, numero" @change="clampStrat">
              </span>
            </label>
            <label>VRAM GPU: <strong>{{ vramGb ? `${vramGb} GB` : "nessuna GPU" }}</strong>
              <span class="strat-slider-row">
                <input type="range" min="0" max="48" step="1" v-model.number="vramGb"
                       aria-label="VRAM in GB, slider">
                <input type="number" min="0" max="48" step="1" v-model.number="vramGb"
                       aria-label="VRAM in GB, numero" @change="clampStrat">
              </span>
            </label>
            <label>Modello
              <select v-model="stratModelId" aria-label="Modello per il piano stratificato">
                <option v-for="m in STRAT_MODELS" :key="m.id" :value="m.id">
                  {{ m.moe ? `${m.name} · Q4 ~20 / Q3 ~16,5 / Q2 ~12,5 / IQ2 ~10,6 GB` : m.name }}
                </option>
              </select>
            </label>
            <label>Disco per mmap/paging
              <select v-model="stratSsd" aria-label="Tipo di disco SSD">
                <option value="nvme">SSD NVMe</option>
                <option value="sata">SSD SATA</option>
                <option value="hdd">HDD meccanico</option>
                <option value="unknown">Sconosciuto</option>
              </select>
            </label>
          </div>
          <p class="dim small">Slider e preset scrivono sullo stesso profilo RAM/VRAM dei
            selettori qui sopra. Licenza modello scelto: {{ stratPlan.model.license }}.
            Quant scelta in automatico per budget (RAM − 2 GB sistema + VRAM, con gate di
            RAM realistica per quant) e KV q8_0 a contesto 8192 stimata
            ~{{ fmt1(stratPlan.model.kvGb) }} GB<template v-if="stratPlan.model.moe">,
            dentro i fissi VRAM stimati ~{{ fmt1(stratPlan.model.fixedGb) }} GB
            (attention/router/shared expert/KV)</template>.</p>

          <div class="strat-result" aria-live="polite">
            <p class="strat-verdict">
              <span class="strat-verdict-icon" aria-hidden="true">{{ stratPlan.verdict.icon }}</span>
              <strong>{{ stratPlan.verdict.label }}</strong>
              <span>· {{ stratPlan.model.name }} in <strong>{{ stratPlan.quant.id }}</strong>
                (~{{ fmt1(stratPlan.quant.sizeGb) }} GB, {{ stratPlan.quant.quality }})
                su {{ ramGb }} GB RAM + {{ vramGb }} GB VRAM, disco {{ stratPlan.ssdLabel }}</span>
            </p>
            <div class="strat-bar" role="img"
                 :aria-label="`Allocazione stimata: GPU ${fmt1(stratPlan.gpuGb)} GB, RAM ${fmt1(stratPlan.ramAllocGb)} GB, SSD ${fmt1(stratPlan.ssdGb)} GB su footprint ${fmt1(stratPlan.footprint)} GB`">
              <span v-if="stratPlan.gpuGb > 0.01" class="strat-seg gpu"
                    :style="{ width: `${(stratPlan.gpuGb / stratPlan.footprint) * 100}%` }"
                    :title="`GPU/VRAM ~${fmt1(stratPlan.gpuGb)} GB${stratPlan.model.moe ? ` (fissi ~${fmt1(Math.min(stratPlan.model.fixedGb, vramGb))} + expert caldi ~${fmt1(stratPlan.hotGb)})` : ' (layer offload + KV)'}`"></span>
              <span v-if="stratPlan.ramAllocGb > 0.01" class="strat-seg ram"
                    :style="{ width: `${(stratPlan.ramAllocGb / stratPlan.footprint) * 100}%` }"
                    :title="`RAM ~${fmt1(stratPlan.ramAllocGb)} GB${stratPlan.model.moe ? ' (expert freddi pinnati, calcolo CPU)' : ' (layer restanti, calcolo CPU)'} su budget RAM − 2 GB = ${stratPlan.usableRam} GB`"></span>
              <span v-if="stratPlan.ssdGb > 0.01" class="strat-seg ssd"
                    :style="{ width: `${(stratPlan.ssdGb / stratPlan.footprint) * 100}%` }"
                    :title="`SSD ~${fmt1(stratPlan.ssdGb)} GB in mmap/paging (${stratPlan.ssdLabel}): tier lento, usura disco`"></span>
            </div>
            <div class="strat-legend">
              <span><i class="strat-swatch gpu"></i>GPU/VRAM ~{{ fmt1(stratPlan.gpuGb) }} GB</span>
              <span><i class="strat-swatch ram"></i>RAM ~{{ fmt1(stratPlan.ramAllocGb) }} GB
                (budget {{ stratPlan.usableRam }} GB)</span>
              <span><i class="strat-swatch ssd"></i>SSD mmap ~{{ fmt1(stratPlan.ssdGb) }} GB</span>
              <span class="dim">Scala barra = footprint stimato ~{{ fmt1(stratPlan.footprint) }} GB
                (quant ~{{ fmt1(stratPlan.quant.sizeGb) }} GB + KV q8_0 ctx 8192
                ~{{ fmt1(stratPlan.model.kvGb) }} GB) · pressione RAM sistema stimata
                ~{{ fmt1(stratPlan.pressureGb) }}/{{ ramGb }} GB</span>
            </div>
            <ul class="strat-reasons">
              <li v-for="reason in stratPlan.reasons" :key="reason">{{ reason }}</li>
            </ul>
          </div>

          <h4>Comandi generati dai numeri (click per copiare)</h4>
          <div class="cli-row">
            <button type="button" class="cli-chip mono"
                    :title="`Copia comando llama.cpp: ${stratPlan.llamaCommand}`"
                    @click="copyCommand(stratPlan.llamaCommand)">{{ stratPlan.llamaCommand }}</button>
            <button type="button" class="cli-chip mono"
                    :title="`Copia comando VTool: ${stratPlan.vtoolCommand}`"
                    @click="copyCommand(stratPlan.vtoolCommand)">{{ stratPlan.vtoolCommand }}</button>
          </div>
          <p class="dim small">
            <template v-if="stratPlan.model.moe">--n-cpu-moe {{ stratPlan.nCpuMoe }} è stimato
              dalla quota di expert freddi su {{ stratPlan.model.layers }} layer MoE assunti:
              verifica il numero di layer sul GGUF reale prima di usarlo.</template>
            <template v-else>-ngl {{ stratPlan.ngl }} è stimato dai layer che stanno in VRAM
              ({{ stratPlan.model.layers }} layer assunti): verifica sul GGUF reale.</template>
            -t 8 va adattato ai core fisici della CPU. Motori esterni, download separato,
            <strong>non inclusi in VTool</strong>: llama.cpp (MIT) e Strata (MIT,
            <a href="https://github.com/Niko1221/Strata" target="_blank"
               rel="noopener noreferrer">github.com/Niko1221/Strata</a>); i flag Strata vanno
            verificati sulla versione installata. Stime tier dichiarate, nessuna velocità
            (tok/s) promessa: dipende da CPU/AVX, banda RAM, SSD e motore.</p>
        </div>

        <h4>Comandi CLI (click per copiare)</h4>
        <div class="cli-row">
          <button type="button" class="cli-chip mono" :title="`Copia: ${modelPlanCommand}`"
                  @click="copyCommand(modelPlanCommand)">{{ modelPlanCommand }}</button>
          <button type="button" class="cli-chip mono"
                  :title="`Copia: ${modelDownloadCommand(recommendedModel)}`"
                  @click="copyCommand(modelDownloadCommand(recommendedModel))">
            {{ modelDownloadCommand(recommendedModel) }}</button>
        </div>
        <p class="dim small">Le parti dei model pack saranno asset di release separati
          (ognuna sotto 1,9 GiB, con verifica SHA-256): finché non sono pubblicate, il
          comando download è il piano dichiarato, non un download attivo da questa pagina.
          Regole del consiglio: 8 GB → 1.5B · 16 GB → 7B · RAM ≥ 18 GB o VRAM 12 GB → 14B ·
          RAM ≥ 32 GB o VRAM 24 GB → 32B.</p>
      </section>
    </div>

    <footer class="view-footer">
      <span>Compositing open source gratuito, niente abbonamento.</span>
      <span>Progetto indipendente, non affiliato ad Adobe; After Effects è un marchio Adobe.</span>
    </footer>
  </section>
</template>

<style scoped>
.editor {
  /* Tema globale ereditato (Noir/Paper/Graphite/Silver/Pure/Newsprint):
     --bg/--fg/--mut/--line/--panel/--panel2 arrivano da themes.ts. */
  --panel3: color-mix(in srgb, var(--fg) 13%, var(--panel2));
  --line2: color-mix(in srgb, var(--fg) 34%, var(--bg));
  --dim: color-mix(in srgb, var(--fg) 54%, var(--bg));
  margin-top: 24px; padding: 18px; border: 1px solid var(--line); border-radius: 14px;
  background: var(--bg); color: var(--fg);
  font: 14px/1.45 Inter, system-ui, -apple-system, "Segoe UI", sans-serif;
}
.editor *, .editor *::before, .editor *::after { box-sizing: border-box; }
.editor h2 { margin: 0; font-size: 20px; font-weight: 700; letter-spacing: -.02em; }
.editor h3 { margin: 0 0 8px; font-size: 13px; font-weight: 700;
  letter-spacing: .06em; text-transform: uppercase; }
.editor h4 { margin: 18px 0 8px; font-size: 12px; font-weight: 700;
  letter-spacing: .06em; text-transform: uppercase; color: var(--mut); }
.editor p { margin: 6px 0; }
.mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
.dim { color: var(--dim); } .small { font-size: 12px; }
.warn { color: #e5e5e5; border: 1px dashed var(--line2); border-radius: 8px; padding: 7px 9px; }
.tag { display: inline-block; vertical-align: 2px; margin-left: 6px; padding: 2px 8px;
  border: 1px solid var(--line2); border-radius: 999px; font-size: 11px;
  font-weight: 600; letter-spacing: .04em; color: var(--mut); text-transform: uppercase; }
.badge { display: inline-block; padding: 1px 7px; border: 1px solid var(--line2);
  border-radius: 999px; font-size: 10px; font-weight: 700; letter-spacing: .05em;
  text-transform: uppercase; color: var(--fg); background: var(--panel3); white-space: nowrap; }
.badge.rust { background: transparent; color: var(--mut); border-style: dashed; }
code { font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11.5px;
  background: var(--panel3); border: 1px solid var(--line); border-radius: 5px; padding: 1px 5px; }

/* header + toolbar */
.top { display: flex; flex-wrap: wrap; gap: 14px 22px; align-items: flex-end;
  justify-content: space-between; }
.title-block { max-width: 560px; }
.title-block p { color: var(--mut); font-size: 13px; }
.project-controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end; }
.project-controls label, .card label { display: grid; gap: 5px; font-size: 12px; color: var(--mut); }
.autosave { font-size: 12px; color: var(--mut); padding-bottom: 9px; }
.toolbar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
  margin: 16px 0 10px; padding: 10px; border: 1px solid var(--line);
  border-radius: 12px; background: var(--panel); }
.sep { width: 1px; height: 24px; background: var(--line2); margin: 0 3px; }
.hidden-input { display: none; }
.statusbar { display: flex; flex-wrap: wrap; gap: 6px 22px; padding: 8px 2px 14px;
  font-size: 12.5px; color: var(--mut); border-bottom: 1px solid var(--line); }
.statusbar strong { color: var(--fg); }

/* bottoni e campi */
.btn { display: inline-flex; align-items: center; gap: 6px; min-height: 34px;
  transition: background .12s ease, border-color .12s ease, color .12s ease;
  padding: 6px 11px; border: 1px solid var(--line2); border-radius: 8px;
  background: var(--panel2); color: var(--fg); font: inherit; font-size: 12.5px;
  font-weight: 600; cursor: pointer; white-space: nowrap; }
.btn:hover:not(:disabled) { background: var(--panel3); border-color: #555; }
.btn.primary, .btn.active { background: var(--fg); color: #0c0c0c; border-color: var(--fg); }
.btn.primary:hover:not(:disabled), .btn.active:hover:not(:disabled) { background: #d9d9d9; }
.btn:disabled { opacity: .34; cursor: not-allowed; }
.btn.small { min-height: 29px; padding: 4px 9px; font-size: 12px; }
.btn.tiny { min-height: 24px; min-width: 26px; padding: 2px 6px; font-size: 12px;
  justify-content: center; }
.btn svg { width: 15px; height: 15px; flex: none; fill: none; stroke: currentColor;
  stroke-width: 1.8; stroke-linecap: round; stroke-linejoin: round; }
.mini { min-height: 24px; min-width: 27px; padding: 2px 7px; border: 1px solid var(--line2);
  border-radius: 6px; background: var(--panel2); color: var(--mut);
  font: inherit; font-size: 11px; font-weight: 700; cursor: pointer; }
.mini:hover { color: var(--fg); border-color: #555; }
.mini.active { background: var(--fg); color: #0c0c0c; border-color: var(--fg); }
.editor input[type="text"], .editor input[type="number"], .editor input[type="search"],
.editor select, .editor textarea {
  width: 100%; min-height: 34px; padding: 6px 9px; border: 1px solid var(--line2);
  border-radius: 8px; background: #0a0a0a; color: var(--fg); font: inherit; font-size: 13px; }
.editor textarea { resize: vertical; }
.editor input[type="range"] { accent-color: var(--fg); width: 100%; min-width: 0; cursor: pointer; }
.editor input[type="checkbox"] { accent-color: var(--fg); width: 15px; height: 15px; }
.editor button:focus-visible, .editor input:focus-visible,
.editor select:focus-visible, .editor textarea:focus-visible {
  outline: 2px solid var(--fg); outline-offset: 1px; }
.check { display: flex !important; align-items: center; gap: 7px; color: var(--fg) !important;
  font-size: 12.5px !important; cursor: pointer; }
.fieldset { border: 0; margin: 0; padding: 0; min-width: 0; display: grid; gap: 10px; }
.fieldset:disabled { opacity: .55; }

/* preview + proprietà */
.main-grid { display: grid; gap: 14px; align-items: start; margin-top: 16px;
  grid-template-columns: 268px minmax(0, 1fr) 348px;
  grid-template-areas: "left center right"; }
.left-panel { grid-area: left; position: sticky; top: 14px;
  max-height: min(960px, calc(100vh - 28px)); overflow: auto;
  scrollbar-width: thin; scrollbar-color: #3d3d3d transparent; }
.left-panel h4:first-of-type { margin-top: 16px; }
.tools-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; }
.tools-grid .btn { justify-content: flex-start; }
.target-clip { margin: 10px 0 2px; }
.target-clip strong { color: var(--fg); }
.preview-col { grid-area: center; min-width: 0; }
.right-col { grid-area: right; display: grid; gap: 14px; align-content: start;
  position: sticky; top: 14px; max-height: min(960px, calc(100vh - 28px));
  overflow: auto; padding-right: 2px;
  scrollbar-width: thin; scrollbar-color: #3d3d3d transparent; }
.right-col .mixer-card { flex-basis: 100%; }
.preview-head { display: flex; flex-wrap: wrap; gap: 4px 14px; align-items: baseline;
  justify-content: space-between; margin-bottom: 8px; }
.preview-head span { font-size: 12px; color: var(--dim); }
.preview-wrap { border: 1px solid var(--line2); border-radius: 12px; overflow: hidden;
  background: #000; }
.preview-wrap canvas { display: block; width: 100%; height: auto; aspect-ratio: 16 / 9; }
.transport { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-top: 10px;
  padding: 10px; border: 1px solid var(--line); border-radius: 12px; background: var(--panel); }
.transport .tc { font-size: 19px; font-weight: 700; letter-spacing: .03em; }
.transport .scrub { flex: 1 1 180px; }
.note { color: var(--dim); font-size: 12.5px; max-width: 78ch; }
.props { display: grid; gap: 14px; }
.card { border: 1px solid var(--line); border-radius: 12px; background: var(--panel);
  padding: 14px; }
.card h3 .badge { vertical-align: 1px; margin-left: 4px; }
.transition-card { border-color: var(--line2); background: var(--panel2);
  display: grid; gap: 10px; }
.grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
.inline-fields { display: grid; grid-template-columns: 1fr 84px; gap: 8px; align-items: center; }
.row-between { display: flex; justify-content: space-between; align-items: center; gap: 10px; }
.row-gap { display: flex; gap: 6px; }
.prop-row { display: grid; grid-template-columns: 88px minmax(0, 1fr) 86px 30px;
  gap: 8px; align-items: center; }
.prop-row > label { font-size: 12px; color: var(--mut); }
.prop-num { display: grid; grid-template-columns: 62px 20px; gap: 3px; align-items: center; }
.prop-num input { min-height: 30px; padding: 4px 6px; }
.prop-num small { color: var(--dim); font-size: 11px; }
.key-btn { width: 30px; height: 30px; border: 1px solid var(--line2); border-radius: 7px;
  background: var(--panel2); color: var(--dim); cursor: pointer; font-size: 13px; }
.key-btn:hover { color: var(--fg); border-color: #555; }
.key-btn.active { background: var(--fg); color: #0c0c0c; border-color: var(--fg); }
.kf-row { display: grid; grid-template-columns: 88px minmax(0, 1fr); gap: 8px;
  align-items: center; margin: 5px 0; }
.kf-label { font-size: 12px; color: var(--mut); overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; }
.kf-lane { position: relative; height: 20px; border: 1px solid var(--line);
  border-radius: 6px; background: #0a0a0a; cursor: crosshair; }
.kf-playhead { position: absolute; top: 0; bottom: 0; width: 1px;
  background: rgba(255,255,255,.55); pointer-events: none; }
.kf-point { position: absolute; top: 50%; width: 11px; height: 11px; padding: 0;
  border: 1px solid #000; border-radius: 2px; background: #bdbdbd; cursor: ew-resize;
  transform: translate(-50%, -50%) rotate(45deg); }
.kf-point:hover { background: #fff; }
.kf-point.selected { background: #fff; box-shadow: 0 0 0 2px #0c0c0c, 0 0 0 3.5px #fff; }
.key-editor { display: grid; gap: 9px; margin-top: 10px; padding: 10px;
  border: 1px solid var(--line2); border-radius: 10px; background: var(--panel2);
  font-size: 12.5px; }
.preset-row { display: flex; flex-wrap: wrap; gap: 6px; }
.catalog-tools { display: grid; grid-template-columns: minmax(0, 1fr) 132px; gap: 8px;
  margin-bottom: 8px; }
.catalog { display: grid; gap: 4px; max-height: 440px; overflow: auto; padding: 4px;
  border: 1px solid var(--line); border-radius: 10px; background: #0a0a0a;
  scrollbar-width: thin; scrollbar-color: #3d3d3d transparent; }
.catalog-item { display: flex; justify-content: space-between; align-items: center; gap: 10px;
  width: 100%; padding: 7px 9px; border: 1px solid transparent; border-radius: 8px;
  background: transparent; color: var(--fg); font: inherit; text-align: left; cursor: pointer; }
.catalog-item:hover { background: var(--panel2); border-color: var(--line); }
.catalog-names { display: grid; min-width: 0; }
.catalog-names strong { font-size: 12.5px; font-weight: 650; }
.catalog-names small { color: var(--dim); font-size: 11px; }
.catalog-empty { padding: 8px; }
.effect-row { display: grid; gap: 7px; padding: 10px; margin: 8px 0;
  border: 1px solid var(--line); border-radius: 10px; background: var(--panel2); }
.effect-head { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.effect-head strong { font-size: 13px; margin-right: auto; }
.effect-actions { display: flex; gap: 4px; }
.hint-list { margin: 6px 0; padding-left: 18px; color: var(--mut); font-size: 12.5px;
  display: grid; gap: 5px; }
.marker-list { display: flex; flex-wrap: wrap; gap: 6px; }
.psd-layers { margin: 8px 0; padding-left: 18px; color: var(--mut); font-size: 12.5px;
  display: grid; gap: 3px; max-height: 180px; overflow: auto; }

/* timeline */
.timeline-card { margin-top: 18px; border: 1px solid var(--line); border-radius: 12px;
  background: var(--panel); padding: 14px; }
.timeline-head { display: flex; flex-wrap: wrap; gap: 8px 18px; align-items: center;
  margin-bottom: 10px; }
.timeline-head h3 { margin: 0; }
.timeline-head p { flex: 1 1 320px; margin: 0; }
.zoom { display: flex; align-items: center; gap: 7px; }
.zoom input[type="range"] { width: 150px; }
.tl-scroll { overflow: auto; max-height: 460px; border: 1px solid var(--line);
  border-radius: 10px; background: #0a0a0a;
  scrollbar-width: thin; scrollbar-color: #3d3d3d transparent; }
.tl-inner { position: relative; min-width: 100%; }
.ruler-row, .track-row { display: flex; }
.ruler-row { position: sticky; top: 0; z-index: 20; height: 36px;
  background: #101010; border-bottom: 1px solid var(--line2); }
.ruler-corner { position: sticky; left: 0; z-index: 30; flex: 0 0 168px; width: 168px;
  display: flex; align-items: center; padding: 0 10px; font-size: 12px; font-weight: 700;
  background: #161616; border-right: 1px solid var(--line2); }
.ruler { position: relative; flex: none; cursor: ew-resize; touch-action: none; }
.tick { position: absolute; bottom: 0; height: 9px; border-left: 1px solid #3a3a3a;
  pointer-events: none; }
.tick small { position: absolute; top: -24px; left: 4px; font-size: 10px; color: var(--dim);
  white-space: nowrap; }
.marker { position: absolute; top: 3px; transform: translateX(-6px); display: flex;
  align-items: center; gap: 5px; padding: 1px 4px 1px 1px; border: 0; border-radius: 5px;
  background: transparent; color: var(--mut); font: inherit; font-size: 10.5px;
  font-weight: 650; cursor: pointer; white-space: nowrap; z-index: 3; }
.marker:hover { color: #fff; background: rgba(255,255,255,.08); }
.marker i { width: 10px; height: 10px; flex: none; background: #f5f5f5;
  border: 1px solid #000; transform: rotate(45deg); }
.track-row { height: 64px; border-bottom: 1px solid var(--line); }
.track-row.locked .lane { background-color: #0d0d0d; }
.track-head { position: sticky; left: 0; z-index: 25; flex: 0 0 168px; width: 168px;
  display: grid; align-content: center; gap: 6px; padding: 7px 10px;
  background: #161616; border-right: 1px solid var(--line2); }
.track-name { display: flex; align-items: baseline; gap: 7px; min-width: 0; }
.track-name strong { font-size: 12.5px; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; }
.track-kind { font-size: 9.5px; font-weight: 700; letter-spacing: .07em;
  text-transform: uppercase; color: var(--dim); }
.track-controls { display: flex; align-items: center; gap: 5px; }
.head-gain { flex: 1; min-width: 34px; }
.lane { position: relative; flex: none; height: 64px; cursor: pointer;
  background-color: #0e0e0e;
  background-image: linear-gradient(to right, #1d1d1d 1px, transparent 1px);
  background-size: var(--pps, 72px) 100%; }
.track-row:nth-child(even) .lane { background-color: #111; }
.playhead { position: absolute; top: 0; bottom: 0; width: 2px; margin-left: -1px;
  background: #fff; z-index: 22; pointer-events: none;
  box-shadow: 0 0 0 1px rgba(0,0,0,.65); }
.playhead::before { content: ""; position: absolute; top: 0; left: 50%;
  transform: translateX(-50%); border: 7px solid transparent;
  border-top: 9px solid #fff; border-bottom: 0; }
.snap-line { position: absolute; top: 0; bottom: 0; width: 0; z-index: 21;
  border-left: 1px dashed rgba(255,255,255,.8); pointer-events: none; }
.clip { position: absolute; top: 7px; bottom: 7px; min-width: 6px; overflow: hidden;
  border: 1px solid rgba(255,255,255,.38); border-radius: 7px; color: #f5f5f5;
  cursor: grab; user-select: none; touch-action: none; z-index: 2; }
.clip:active { cursor: grabbing; }
.clip.light { color: #111; border-color: rgba(0,0,0,.45); }
.clip.adjustment { border-style: dashed; }
.clip.compound { box-shadow: inset 0 0 0 1px rgba(0,0,0,.55),
  inset 0 0 0 3px rgba(255,255,255,.35); }
.clip.selected { box-shadow: inset 0 0 0 2px #fff, 0 0 0 1px #000; z-index: 4; }
.clip.disabled { opacity: .42;
  background-image: repeating-linear-gradient(45deg,
    rgba(255,255,255,.10) 0 6px, transparent 6px 12px); }
.clip-main { position: relative; z-index: 2; display: grid; gap: 1px;
  padding: 5px 13px 3px; pointer-events: none; }
.clip-main strong { font-size: 11.5px; font-weight: 700; line-height: 1.2;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.clip-main small { font-size: 10px; opacity: .78; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; }
.trim { position: absolute; top: 0; bottom: 0; width: 11px; z-index: 5; cursor: ew-resize; }
.trim.left { left: 0; border-radius: 7px 0 0 7px; }
.trim.right { right: 0; border-radius: 0 7px 7px 0; }
.trim:hover { background: rgba(255,255,255,.30); }
.trim::after { content: ""; position: absolute; top: 50%; left: 50%; width: 2px; height: 18px;
  transform: translate(-50%, -50%); border-left: 1px solid rgba(255,255,255,.75);
  border-right: 1px solid rgba(255,255,255,.45); }
.clip.light .trim::after { border-left-color: rgba(0,0,0,.65);
  border-right-color: rgba(0,0,0,.4); }
.wave { position: absolute; left: 12px; right: 12px; bottom: 4px; height: 19px;
  display: flex; align-items: flex-end; gap: 1px; pointer-events: none; opacity: .85; }
.wave span { flex: 1 1 0; min-width: 1px; background: rgba(255,255,255,.72);
  border-radius: 1px 1px 0 0; }
.transition { position: absolute; top: 50%; height: 27px; z-index: 6; padding: 0 4px;
  transform: translate(-50%, -50%); border: 0; background: #a8a8a8; color: #0c0c0c;
  font: inherit; font-size: 8.5px; font-weight: 800; letter-spacing: .06em; cursor: pointer;
  clip-path: polygon(13px 0, calc(100% - 13px) 0, 100% 50%,
    calc(100% - 13px) 100%, 13px 100%, 0 50%); }
.transition:hover { background: #d9d9d9; }
.transition.selected { background: #fff; }

/* mixer + scorciatoie + limiti */
.bottom-grid { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.25fr);
  gap: 14px; margin-top: 14px; align-items: start; }
.mixer { display: flex; flex-wrap: wrap; gap: 12px; margin-top: 10px; }
.mixer-card { flex: 1 1 190px; border: 1px solid var(--line); border-radius: 10px;
  background: var(--panel2); padding: 11px; }
.mixer-card > strong { display: block; font-size: 12.5px; margin-bottom: 9px;
  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.mixer-body { display: flex; gap: 12px; }
.meter { position: relative; flex: none; width: 26px; height: 118px; overflow: hidden;
  border: 1px solid var(--line2); border-radius: 6px; background: #080808; }
.meter-fill { position: absolute; left: 0; right: 0; bottom: 0; background: #e8e8e8;
  transition: height .05s linear; }
.meter-ticks { position: absolute; inset: 0;
  background: repeating-linear-gradient(to top,
    transparent 0 9px, rgba(0,0,0,.6) 9px 10px); }
.mixer-controls { flex: 1; min-width: 0; display: grid; gap: 9px; align-content: start; }
.shortcuts { display: grid; gap: 7px; margin: 8px 0; }
.shortcuts div { display: grid; grid-template-columns: 128px minmax(0, 1fr); gap: 10px;
  align-items: center; }
.shortcuts dt, .shortcuts dd { margin: 0; font-size: 12.5px; }
.shortcuts dd { color: var(--mut); }
kbd { display: inline-block; padding: 1px 6px; border: 1px solid var(--line2);
  border-bottom-width: 2px; border-radius: 5px; background: var(--panel3);
  font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 11px; color: var(--fg); }

@media (max-width: 1320px) {
  .main-grid { grid-template-columns: 238px minmax(0, 1fr) 318px; }
}
@media (max-width: 1100px) {
  .main-grid { grid-template-columns: minmax(0, 1fr);
    grid-template-areas: "center" "left" "right"; }
  .left-panel, .right-col { position: static; max-height: none; overflow: visible; }
  .catalog { max-height: 300px; }
  .bottom-grid { grid-template-columns: 1fr; }
}
@media (max-width: 760px) {
  .editor { padding: 12px; }
  .bottom-grid { grid-template-columns: 1fr; }
  .grid2, .catalog-tools { grid-template-columns: 1fr; }
  .prop-row { grid-template-columns: 76px minmax(0, 1fr) 80px 30px; }
  .zoom input[type="range"] { width: 96px; }
  .shortcuts div { grid-template-columns: 108px minmax(0, 1fr); }
}

/* tab viste + posizionamento */
.tabs { display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  margin: 16px 0 4px; padding: 8px; border: 1px solid var(--line);
  border-radius: 12px; background: var(--panel); }
.tab-btn { min-height: 36px; padding: 7px 18px; border: 1px solid var(--line2);
  border-radius: 9px; background: var(--panel2); color: var(--mut);
  font: inherit; font-size: 13.5px; font-weight: 700; cursor: pointer;
  transition: background .12s ease, color .12s ease, border-color .12s ease; }
.tab-btn:hover { color: var(--fg); border-color: #555; background: var(--panel3); }
.tab-btn.active { background: var(--fg); color: #0c0c0c; border-color: var(--fg); }
.tabs .tagline { margin-left: auto; font-size: 12.5px; color: var(--mut); padding-right: 6px; }
.view-footer { margin-top: 16px; padding-top: 12px; border-top: 1px solid var(--line);
  font-size: 12px; color: var(--dim); display: flex; flex-wrap: wrap; gap: 4px 18px; }

/* vista nodi */
.view-toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  margin: 12px 0; padding: 10px; border: 1px solid var(--line);
  border-radius: 12px; background: var(--panel); }
.view-toolbar .dim { flex: 1 1 280px; }
.inline-label { display: flex; align-items: center; gap: 8px; font-size: 12.5px; color: var(--mut); }
.inline-label select { width: auto; }
.nodes-grid { display: grid; grid-template-columns: minmax(0, 1fr) 336px; gap: 14px;
  align-items: start; }
.graph-wrap { border: 1px solid var(--line); border-radius: 12px; overflow: hidden;
  background: #0a0a0a; }
.graph { display: block; width: 100%; height: auto; touch-action: none; }
.edge { fill: none; stroke: #8f8f8f; stroke-width: 2; pointer-events: none; }
.edge.matte { stroke-dasharray: 6 5; stroke: #bdbdbd; }
.edge.selected { stroke: #fff; stroke-width: 3.2; }
.edge.pending { stroke: #fff; stroke-dasharray: 5 5; opacity: .85; }
.edge-hit { fill: none; stroke: transparent; stroke-width: 14; cursor: pointer; }
.graph-node { cursor: grab; }
.graph-node:active { cursor: grabbing; }
.node-box { fill: #1b1b1b; stroke: #3d3d3d; stroke-width: 1.2; }
.graph-node:hover .node-box { stroke: #6a6a6a; }
.graph-node.selected .node-box { stroke: #fff; stroke-width: 2.2; }
.node-head { fill: #262626; }
.node-kind { fill: #8f8f8f; font: 700 9.5px Inter, system-ui, sans-serif;
  letter-spacing: .07em; text-transform: uppercase; pointer-events: none; }
.node-label { fill: #f5f5f5; font: 650 12.5px Inter, system-ui, sans-serif;
  pointer-events: none; }
.port { cursor: crosshair; }
.port-shape { stroke: #000; stroke-width: 1.2; }
.port-shape.image { fill: #f5f5f5; }
.port-shape.matte { fill: #a3a3a3; }
.port-shape.value { fill: #737373; }
.port:hover .port-shape { stroke: #fff; stroke-width: 2; }
.port.pending .port-shape { stroke: #fff; stroke-width: 2.6; }
.port-label { fill: #a8a8a8; font: 600 10.5px Inter, system-ui, sans-serif;
  pointer-events: none; }
.port-label.out { text-anchor: end; }
.nodes-side { display: grid; gap: 14px; align-content: start; }
.small-preview canvas { aspect-ratio: 16 / 9; }
.node-params { display: grid; gap: 10px; }
.node-params label { display: grid; gap: 5px; font-size: 12px; color: var(--mut); }

/* vista 3D */
.view-3d { margin-top: 12px; }
.static-col { position: static; max-height: none; overflow: visible; }
.cam-row { grid-template-columns: 104px minmax(0, 1fr) 64px; margin: 5px 0; }
.layer-list { display: grid; gap: 5px; margin-bottom: 6px; }
.layer-row { display: flex; gap: 7px; align-items: stretch; }
.layer-name { flex: 1; min-width: 0; display: grid; gap: 1px; text-align: left;
  padding: 7px 10px; border: 1px solid var(--line); border-radius: 8px;
  background: var(--panel2); color: var(--fg); font: inherit; cursor: pointer;
  transition: background .12s ease, border-color .12s ease; }
.layer-name:hover { background: var(--panel3); border-color: #555; }
.layer-row.selected .layer-name { border-color: #fff; background: var(--panel3);
  box-shadow: inset 2px 0 0 #fff; }
.layer-name strong { font-size: 12.5px; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; }
.layer-name small { color: var(--dim); font-size: 11px; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; }
.grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 8px; }

/* vista pacchetti opzionali */
.packs-view { margin-top: 12px; }
.packs-grid { display: grid; grid-template-columns: minmax(0, 1fr) 336px; gap: 14px;
  align-items: start; }
.packs-side { display: grid; gap: 14px; align-content: start; }
.packs-main .note strong, .packs-side .note strong { color: var(--fg); }
.packs-controls { display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
  margin: 12px 0; padding: 10px; border: 1px solid var(--line);
  border-radius: 12px; background: var(--panel2); }
.packs-controls-label { font-size: 12px; font-weight: 700; letter-spacing: .06em;
  text-transform: uppercase; color: var(--mut); margin-right: 2px; }
.packs-budgets { display: flex; flex-wrap: wrap; gap: 6px; margin-right: 8px; }
.packs-progress { margin: 4px 0 14px; }
.packs-progress-head { flex-wrap: wrap; font-size: 13px; color: var(--mut); }
.packs-progress-head strong { color: var(--fg); }
.packs-bar { position: relative; height: 16px; margin-top: 8px; overflow: hidden;
  border: 1px solid var(--line2); border-radius: 8px; background: #0a0a0a; }
.packs-bar-fill { position: absolute; top: 0; bottom: 0; left: 0; background: #f5f5f5;
  transition: width .18s ease; }
.packs-bar-over { position: absolute; top: 0; bottom: 0;
  background: repeating-linear-gradient(45deg, #f5f5f5 0 6px, #4a4a4a 6px 12px);
  transition: left .18s ease, width .18s ease; }
.packs-bar-marker { position: absolute; top: 0; bottom: 0; width: 0; pointer-events: none; }
.packs-bar-marker.budget { border-left: 2px solid #fff;
  box-shadow: 0 0 0 1px rgba(0,0,0,.65); }
.packs-bar-marker.bundle { border-left: 2px dashed #a8a8a8; }
.packs-bar-legend { display: flex; flex-wrap: wrap; gap: 4px 16px; margin-top: 6px; }
.packs-bar-legend span:last-child { margin-left: auto; }
.packs-list { display: grid; gap: 6px; }
.packs-view .pack-row { display: grid; grid-template-columns: auto minmax(0, 1fr) auto;
  gap: 12px; align-items: center; padding: 10px 12px; border: 1px solid var(--line);
  border-radius: 10px; background: var(--panel2); color: var(--fg); cursor: pointer;
  transition: background .12s ease, border-color .12s ease; }
.packs-view .pack-row:hover { background: var(--panel3); border-color: #555; }
.packs-view .pack-row.selected { border-color: #fff; background: var(--panel3);
  box-shadow: inset 2px 0 0 #fff; }
.pack-info { display: grid; gap: 1px; min-width: 0; }
.pack-info strong { font-size: 13.5px; }
.pack-info small { color: var(--mut); font-size: 12px; }
.pack-meta { display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
  justify-content: flex-end; }
.pack-size { font-size: 13px; font-weight: 700; white-space: nowrap; }
.pack-size small { color: var(--dim); font-weight: 400; font-size: 11px; }
.packs-summary { display: grid; gap: 2px; margin: 8px 0; }
.packs-summary-row { display: flex; justify-content: space-between; align-items: baseline;
  gap: 12px; padding: 7px 2px; border-bottom: 1px solid var(--line); font-size: 13px; }
.packs-summary-row.empty { color: var(--dim); }
.packs-summary-row.total { border-bottom: 0; border-top: 1px solid var(--line2);
  margin-top: 4px; padding-top: 10px; font-weight: 700; }
.packs-cli { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 12px; }
@media (max-width: 1100px) {
  .packs-grid { grid-template-columns: minmax(0, 1fr); }
}
@media (max-width: 760px) {
  .packs-view .pack-row { grid-template-columns: auto minmax(0, 1fr); }
  .pack-meta { grid-column: 2; justify-content: flex-start; }
}

@media (max-width: 1100px) {
  .nodes-grid { grid-template-columns: minmax(0, 1fr); }
  .tabs .tagline { margin-left: 0; flex-basis: 100%; }
}

/* workspace / guida / modelli / produzione */
.workspace-bar { display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
  margin-top: 16px; padding: 10px; border: 1px solid var(--line);
  border-radius: 12px; background: var(--panel); }
.workspace-label { font-size: 12px; font-weight: 700; letter-spacing: .06em;
  text-transform: uppercase; color: var(--mut); margin-right: 2px; }
.guide-banner { margin-top: 14px; padding: 14px; border: 1px solid var(--line2);
  border-radius: 12px; background: var(--panel2); }
.guide-head { display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  justify-content: space-between; }
.guide-head h3 { margin: 0; }
.guide-steps { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 12px; margin: 12px 0 0; padding: 0; list-style: none; }
.guide-steps li { display: flex; gap: 10px; padding: 12px; border: 1px solid var(--line);
  border-radius: 10px; background: var(--panel); }
.guide-steps p { color: var(--mut); font-size: 12.5px; }
.step-num { flex: none; width: 26px; height: 26px; display: grid; place-items: center;
  border-radius: 50%; background: var(--fg); color: #0c0c0c; font-weight: 800; }
.panel-highlight { border-color: #f5f5f5 !important;
  box-shadow: 0 0 0 1px #f5f5f5, inset 2px 0 0 #f5f5f5; }
.cli-chip { display: inline-block; max-width: 100%; padding: 6px 9px; text-align: left;
  border: 1px dashed var(--line2); border-radius: 8px; background: #0a0a0a;
  color: var(--fg); font-size: 12px; overflow-wrap: anywhere; cursor: pointer; }
.cli-chip:hover { border-color: #f5f5f5; border-style: solid; }
.cli-row { display: flex; flex-wrap: wrap; gap: 8px; margin: 8px 0; }
.models-view { margin-top: 16px; }
.models-view .note strong { color: var(--fg); }
.models-profile { display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
  margin: 14px 0 10px; padding: 10px; border: 1px solid var(--line);
  border-radius: 12px; background: var(--panel2); }
.models-profile .workspace-label:not(:first-child) { margin-left: 14px; }
.models-recommended { padding: 11px 13px; border: 1px solid #f5f5f5;
  border-radius: 10px; background: var(--panel3); }
.models-table-wrap { overflow-x: auto; margin-top: 12px; border: 1px solid var(--line);
  border-radius: 12px; }
.models-table { width: 100%; min-width: 920px; border-collapse: collapse; font-size: 13px; }
.models-table th { text-align: left; padding: 10px 12px; color: var(--mut);
  font-size: 11.5px; letter-spacing: .05em; text-transform: uppercase;
  border-bottom: 1px solid var(--line2); background: var(--panel2); }
.models-table td { padding: 11px 12px; vertical-align: top;
  border-bottom: 1px solid var(--line); }
.models-table tbody tr:last-child td { border-bottom: 0; }
.models-table tr.recommended td { background: var(--panel3);
  box-shadow: inset 0 1px 0 #f5f5f5, inset 0 -1px 0 #f5f5f5; }
.models-table tr.recommended td:first-child { box-shadow: inset 3px 0 0 #f5f5f5,
  inset 0 1px 0 #f5f5f5, inset 0 -1px 0 #f5f5f5; }
.models-table tr.not-runnable td { opacity: .55; }
.model-note { display: block; margin-top: 3px; max-width: 34ch; }
.model-copy { display: block; margin-top: 7px; }
.badge.solid { background: var(--fg); color: #0c0c0c; border-color: var(--fg); font-weight: 700; }
.strat { margin-top: 22px; padding-top: 16px; border-top: 1px solid var(--line2); }
.strat h4:first-child { margin-top: 0; }
.strat .note strong, .strat-verdict strong { color: var(--fg); }
.strat-presets { margin: 12px 0; }
.strat-controls { display: grid; gap: 12px 16px; align-items: end;
  grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); }
.strat-controls label { display: grid; gap: 6px; font-size: 12px; color: var(--mut); }
.strat-controls label strong { color: var(--fg); }
.strat-slider-row { display: grid; grid-template-columns: minmax(0, 1fr) 84px;
  gap: 10px; align-items: center; }
.strat-result { margin-top: 14px; padding: 13px; border: 1px solid var(--line2);
  border-radius: 12px; background: var(--panel2); }
.strat-verdict { display: flex; flex-wrap: wrap; gap: 6px 9px; align-items: baseline;
  margin: 0 0 11px; font-size: 14px; color: var(--mut); }
.strat-verdict-icon { font-size: 17px; line-height: 1; color: var(--fg); }
.strat-bar { display: flex; height: 28px; overflow: hidden; border: 1px solid var(--line2);
  border-radius: 8px; background: #0a0a0a; }
.strat-seg { display: block; min-width: 2px; height: 100%; }
.strat-seg.gpu, .strat-swatch.gpu { background: #f5f5f5; }
.strat-seg.ram, .strat-swatch.ram { background: #8a8a8a; }
.strat-seg.ssd, .strat-swatch.ssd { background: repeating-linear-gradient(45deg,
  #d9d9d9 0 4px, #2b2b2b 4px 8px); }
.strat-legend { display: flex; flex-wrap: wrap; gap: 6px 18px; margin-top: 9px;
  font-size: 12.5px; color: var(--mut); }
.strat-swatch { display: inline-block; width: 14px; height: 10px; margin-right: 6px;
  border: 1px solid var(--line2); border-radius: 3px; vertical-align: -1px; }
.strat-reasons { margin: 11px 0 0; padding-left: 19px; display: grid; gap: 6px;
  color: var(--mut); font-size: 13px; }
.strat a { color: var(--fg); text-decoration: underline; text-underline-offset: 2px; }
.mode-grid { display: grid; gap: 12px; margin-top: 10px;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); }
.mode-card { display: grid; gap: 9px; align-content: start; padding: 13px;
  border: 1px solid var(--line); border-radius: 12px; background: var(--panel2);
  cursor: pointer; }
.mode-card:hover { border-color: #555; }
.mode-card.selected { border-color: #f5f5f5; background: var(--panel3);
  box-shadow: 0 0 0 1px #f5f5f5, inset 3px 0 0 #f5f5f5; }
.mode-head { display: flex; flex-wrap: wrap; gap: 6px 9px; align-items: center;
  width: 100%; padding: 0; border: 0; background: transparent; color: var(--fg);
  font: inherit; text-align: left; cursor: pointer; }
.mode-head:focus-visible { outline: 2px solid #f5f5f5; outline-offset: 3px; }
.mode-title { font-size: 15px; font-weight: 800; letter-spacing: -.01em; }
.mode-verdict { flex-basis: 100%; font-size: 12.5px; font-weight: 700; color: var(--fg); }
.mode-tagline { margin: 0; color: var(--mut); font-size: 12.5px; }
.mode-numbers { display: grid; gap: 7px; margin: 0; font-size: 12.5px; }
.mode-numbers dt { font-size: 11px; font-weight: 700; letter-spacing: .05em;
  text-transform: uppercase; color: var(--dim); }
.mode-numbers dd { margin: 1px 0 0; color: var(--mut); }
.mode-numbers dd strong { color: var(--fg); }
.mode-notes { margin: 0; padding-left: 17px; display: grid; gap: 5px;
  color: var(--mut); font-size: 12.5px; }
.mode-cmds { margin: 2px 0 0; }
.mode-cmds .cli-chip { font-size: 11px; }
.budget-net { margin-top: 16px; padding: 13px; border: 1px solid var(--line2);
  border-radius: 12px; background: var(--panel2); }
.budget-net h4 { margin-top: 0; }
.budget-row { display: grid; gap: 6px; margin-top: 12px; }
.budget-label { font-size: 12px; font-weight: 700; letter-spacing: .05em;
  text-transform: uppercase; color: var(--mut); }
.budget-bar { height: 24px; }
.budget-seg { display: block; min-width: 2px; height: 100%; }
.budget-seg.reserve, .budget-swatch.reserve { background: repeating-linear-gradient(45deg,
  #4a4a4a 0 4px, #141414 4px 8px); }
.budget-seg.model, .budget-swatch.model { background: #f5f5f5; }
.budget-seg.free, .budget-swatch.free { background: #262626; }
.budget-legend { display: flex; flex-wrap: wrap; gap: 5px 18px;
  font-size: 12.5px; color: var(--mut); }
.opt { margin-top: 16px; padding: 13px; border: 1px solid var(--line2);
  border-radius: 12px; background: var(--panel2); }
.opt h4 { margin: 16px 0 8px; }
.opt h4:first-child { margin-top: 0; }
.opt-profiles { display: flex; flex-wrap: wrap; gap: 6px; align-items: center;
  margin: 12px 0 10px; }
.opt-values { display: grid; gap: 10px 16px; margin: 0;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); font-size: 12.5px; }
.opt-values dt { font-size: 11px; font-weight: 700; letter-spacing: .05em;
  text-transform: uppercase; color: var(--dim); }
.opt-values dd { margin: 1px 0 0; color: var(--mut); }
.opt-values dd strong { color: var(--fg); font-size: 14px; margin-right: 6px; }
.opt-sliders { display: grid; gap: 12px 16px; margin-top: 14px;
  grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); }
.opt-sliders label { display: grid; gap: 6px; align-content: start;
  font-size: 12.5px; color: var(--mut); }
.opt-sliders label strong { color: var(--fg); }
.opt-warn { padding: 7px 9px; border: 1px solid #f5f5f5; border-radius: 8px;
  background: #0a0a0a; color: var(--fg); font-size: 12px; }
.opt-sim { display: grid; gap: 8px; margin-top: 10px; }
.opt-sim-row { display: grid; gap: 10px; align-items: center;
  grid-template-columns: 118px minmax(0, 1fr) 64px; font-size: 12.5px; }
.opt-sim-label { font-weight: 700; color: var(--mut); }
.opt-bar { height: 18px; overflow: hidden; border: 1px solid var(--line2);
  border-radius: 6px; background: #0a0a0a; }
.opt-bar-fill { display: block; height: 100%; min-width: 2px; }
.opt-bar-fill.lru { background: repeating-linear-gradient(45deg,
  #8a8a8a 0 5px, #4a4a4a 5px 10px); }
.opt-bar-fill.pred { background: #f5f5f5; }
.opt-sim-value { font-weight: 800; color: var(--fg); text-align: right;
  font-variant-numeric: tabular-nums; }
.opt-tech { margin: 0; padding: 0; list-style: none; display: grid; gap: 9px;
  font-size: 12.5px; }
.opt-tech li { display: grid; gap: 2px; padding: 9px 11px;
  border: 1px solid var(--line); border-radius: 10px; background: var(--panel); }
.opt-tech-head { display: flex; flex-wrap: wrap; gap: 6px 9px; align-items: center; }
@media (max-width: 560px) {
  .opt-sim-row { grid-template-columns: 92px minmax(0, 1fr) 56px; }
}
.production-card { margin-top: 18px; }
.production-card summary { display: flex; flex-wrap: wrap; gap: 8px 12px;
  align-items: center; cursor: pointer; list-style-position: outside; }
.production-title { font-size: 13px; font-weight: 700; letter-spacing: .06em;
  text-transform: uppercase; }
.production-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 14px; margin-top: 14px; }
.production-block { padding: 13px; border: 1px solid var(--line); border-radius: 12px;
  background: var(--panel2); display: grid; gap: 9px; align-content: start; }
.production-block h4 { margin: 0; }
.production-wide { grid-column: 1 / -1; }
.production-form { display: flex; flex-wrap: wrap; gap: 10px; align-items: flex-end; }
.production-form label { min-width: 150px; }
.job-list, .version-list { display: grid; gap: 8px; }
.job-row, .version-row { display: flex; flex-wrap: wrap; gap: 10px;
  align-items: flex-start; justify-content: space-between; padding: 10px 12px;
  border: 1px solid var(--line); border-radius: 10px; background: var(--panel); }
.job-main { display: grid; gap: 5px; justify-items: start; min-width: 0; }
.version-row { align-items: center; }

/* =====================================================================
   UI2 — editor a viewport pieno + motion design (2026-12-25)
   Sovrascrive il layout "pagina lunga": header/tabs/toolbar compatti,
   preview centrale limitata in altezza, timeline ancorata in basso
   sempre visibile, scroll SOLO dentro i pannelli. B/N via variabili
   tema globali (funziona anche Paper/Silver/Newsprint chiari).
   ===================================================================== */
.editor {
  --ease: cubic-bezier(.22, .8, .3, 1);
  position: relative; height: 100%; min-height: 0;
  display: flex; flex-direction: column; gap: 8px;
  margin: 0; padding: 10px 14px 8px; border: 0; border-radius: 0;
  background: var(--bg); overflow: hidden;
  font-size: 13.5px;
  animation: ed-in .24s var(--ease) both;
}
@keyframes ed-in { from { transform: translateY(5px); } }
.editor ::-webkit-scrollbar { width: 10px; height: 10px; }
.editor ::-webkit-scrollbar-thumb {
  background: color-mix(in srgb, var(--fg) 26%, transparent);
  border-radius: 6px; border: 2px solid var(--bg); }
.editor ::-webkit-scrollbar-track { background: transparent; }
.editor h3 { font-size: 12px; letter-spacing: .09em; }
.badge { font-size: 10.5px; padding: 2px 8px; }
.small { font-size: 12.5px; }

/* header progetto: una riga */
.top { flex: none; flex-wrap: nowrap; align-items: center; gap: 18px; }
.title-block { display: flex; align-items: baseline; gap: 14px; max-width: none; min-width: 0; }
.editor h2 { font-size: 19px; white-space: nowrap; }
.title-block p { margin: 0; font-size: 12.5px; color: var(--dim);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.project-controls { flex-wrap: nowrap; align-items: center; margin-left: auto; }
.project-controls label { display: flex; align-items: center; gap: 7px;
  font-size: 12px; white-space: nowrap; }
.project-controls input[type="text"] { width: 230px; }
.project-controls select { width: auto; }
.autosave { padding: 0; white-space: nowrap; }
@media (max-width: 1500px) { .title-block p { display: none; } }
@media (max-width: 1180px) { .autosave { display: none; }
  .project-controls input[type="text"] { width: 170px; } }

/* tabs: TUTTE e 5 visibili + workspace a destra, indicatore animato */
.tabs { flex: none; flex-wrap: nowrap; gap: 4px; margin: 0; padding: 5px;
  border-radius: 11px; overflow-x: auto; scrollbar-width: none; }
.tabs::-webkit-scrollbar { display: none; }
.tab-btn { position: relative; flex: none; min-height: 34px; padding: 6px 16px;
  border-color: transparent; background: transparent; font-size: 13.5px;
  transition: background .18s var(--ease), color .18s var(--ease),
    transform .12s var(--ease); }
.tab-btn::after { content: ""; position: absolute; left: 14px; right: 14px;
  bottom: 4px; height: 2px; border-radius: 2px; background: currentColor;
  transform: scaleX(0); transform-origin: left;
  transition: transform .22s var(--ease); }
.tab-btn:hover { background: var(--panel3); border-color: transparent; }
.tab-btn.active { background: var(--fg); color: var(--bg); border-color: var(--fg); }
.tab-btn.active::after { transform: scaleX(1); }
.tab-btn:active, .btn:active:not(:disabled), .mini:active { transform: scale(.97); }
.tabs-spacer { flex: 1 1 12px; min-width: 8px; }
.workspace-bar { display: flex; align-items: center; gap: 4px; flex: none;
  padding-left: 12px; border-left: 1px solid var(--line); }
.workspace-label { font-size: 11px; font-weight: 700; letter-spacing: .08em;
  text-transform: uppercase; color: var(--dim); margin-right: 4px; }
.ws-btn { border-color: transparent; background: transparent; color: var(--mut); }
.ws-btn:hover:not(:disabled) { background: var(--panel3); color: var(--fg); }
.ws-btn.active { background: var(--panel3); color: var(--fg);
  border-color: var(--line2); box-shadow: inset 0 -2px 0 var(--fg); }
@media (max-width: 1240px) { .workspace-label { display: none; }
  .ws-btn { padding: 4px 7px; } .tab-btn { padding: 6px 11px; } }

/* guida demo: overlay, non ruba layout alla timeline */
.guide-banner { position: absolute; z-index: 55; top: 104px; right: 14px;
  width: min(560px, calc(100% - 28px)); max-height: calc(100% - 130px);
  overflow: auto; background: var(--panel); border: 1px solid var(--line2);
  border-radius: 14px; padding: 16px 18px;
  box-shadow: 0 24px 60px rgba(0,0,0,.45);
  animation: pop-in .22s var(--ease) both; }
@keyframes pop-in { from { opacity: 0; transform: translateY(-6px) scale(.99); } }

/* toolbar UNICA raggruppata, una riga */
.toolbar { flex: none; flex-wrap: nowrap; gap: 8px; margin: 0; padding: 6px 8px;
  border-radius: 11px; }
.tool-group { display: inline-flex; align-items: center; gap: 4px; flex: none; }
.toolbar .btn { min-height: 32px; padding: 5px 9px; font-size: 12.5px;
  border-color: transparent; background: transparent; }
.toolbar .btn:hover:not(:disabled) { background: var(--panel3); border-color: var(--line); }
.toolbar .btn.primary { background: var(--fg); color: var(--bg); border-color: var(--fg); }
.toolbar .btn.active { background: var(--panel3); color: var(--fg);
  border-color: var(--line2); box-shadow: inset 0 -2px 0 var(--fg); }
.sep { height: 22px; margin: 0 2px; flex: none; }
.tool-menu { position: relative; flex: none; margin-left: auto; }
.tool-menu summary { list-style: none; cursor: pointer; }
.tool-menu summary::-webkit-details-marker { display: none; }
.tool-menu .chev { transition: transform .18s var(--ease); display: inline-block; }
.tool-menu[open ] .chev { transform: rotate(180deg); }
.tool-menu-pop { position: absolute; z-index: 60; right: 0; top: calc(100% + 8px);
  display: grid; gap: 2px; min-width: 248px; padding: 6px;
  background: var(--panel); border: 1px solid var(--line2); border-radius: 12px;
  box-shadow: 0 24px 60px rgba(0,0,0,.45);
  animation: pop-in .18s var(--ease) both; }
.tool-menu-pop .btn { justify-content: flex-start; width: 100%; min-height: 34px;
  font-size: 13px; }
@media (max-width: 1320px) {
  .toolbar { flex-wrap: wrap; }
  .tool-menu { margin-left: 0; }
}

/* statusbar: una riga, ellipsis */
.statusbar { flex: none; flex-wrap: nowrap; gap: 8px 20px; padding: 0 2px;
  border: 0; font-size: 12.5px; overflow: hidden; white-space: nowrap; }
.statusbar > span { overflow: hidden; text-overflow: ellipsis; }
@media (max-width: 1100px) { .statusbar .dim { display: none; } }

/* griglia principale: riempie lo spazio, pannelli con scroll interno */
.main-grid { flex: 1 1 auto; min-height: 0; margin: 0; gap: 10px;
  grid-template-columns: 254px minmax(0, 1fr) 334px; align-items: stretch; }
.left-panel, .right-col { position: static; max-height: none; min-height: 0;
  overflow-y: auto; overflow-x: hidden; }
.left-panel { padding: 14px; }
.left-panel h4 { margin-top: 18px; }
.catalog { max-height: none; }
.preview-col { display: flex; flex-direction: column; min-height: 0; min-width: 0;
  background: var(--panel); border: 1px solid var(--line);
  border-radius: 12px; padding: 10px 12px; }
.preview-head { flex: none; margin-bottom: 8px; }
.preview-head h3 { margin: 0; }
.preview-wrap { flex: 1 1 auto; min-height: 0; display: grid; place-items: center;
  background: #050505; border-color: var(--line); border-radius: 9px; }
.preview-wrap canvas { width: auto; height: auto; max-width: 100%;
  max-height: 100%; aspect-ratio: 16 / 9; }
.transport { flex: none; flex-wrap: nowrap; margin-top: 9px; padding: 7px 10px;
  border: 0; background: transparent; }
.transport .tc { font-size: 18px; font-variant-numeric: tabular-nums; }
.preview-col .note { display: none; }
.right-col { display: block; padding-right: 0; }
.right-col > * + * { margin-top: 10px; }
.card { border-radius: 12px; padding: 14px; }
.btn { transition: background .16s var(--ease), border-color .16s var(--ease),
  color .16s var(--ease), transform .12s var(--ease); }
.btn.primary, .btn.active, .mini.active, .key-btn.active {
  background: var(--fg); color: var(--bg); border-color: var(--fg); }
.btn.primary:hover:not(:disabled), .btn.active:hover:not(:disabled) {
  background: color-mix(in srgb, var(--fg) 84%, var(--bg)); }
.editor input[type="text"], .editor input[type="number"],
.editor input[type="search"], .editor select, .editor textarea {
  background: var(--bg); border-color: var(--line2); min-height: 33px; }
.catalog, .kf-lane { background: var(--bg); }
.catalog-item { transition: background .15s var(--ease), transform .12s var(--ease); }
.catalog-item:hover { transform: translateX(2px); }
.prop-row { grid-template-columns: 92px minmax(0, 1fr) 88px 30px; }
.prop-row > label, .kf-label { font-size: 12.5px; }

/* timeline ancorata in basso */
.timeline-card { flex: none; margin: 0; padding: 8px 10px 10px; }
.timeline-head { flex-wrap: nowrap; gap: 14px; margin-bottom: 7px; }
.timeline-head p { flex: 1 1 auto; min-width: 0; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis; font-size: 12px; }
.zoom { flex: none; }
.tl-scroll { height: 306px; max-height: 38vh; background: var(--bg); }
.ruler-row { height: 38px; background: var(--panel); }
.ruler-corner { flex-basis: 188px; width: 188px; background: var(--panel2);
  font-size: 12.5px; font-variant-numeric: tabular-nums; }
.tick { height: 8px; border-left-color: var(--line2); }
.tick small { top: -35px; left: 5px; font-size: 11px; color: var(--mut); }
.marker { top: auto; bottom: 3px; font-size: 11px; padding: 1px 7px 1px 3px;
  background: var(--panel2); border: 1px solid var(--line2); border-radius: 999px;
  color: var(--fg); transition: background .15s var(--ease); }
.marker:hover { background: var(--panel3); color: var(--fg); }
.marker i { width: 8px; height: 8px; background: var(--fg); border-color: var(--bg); }
.track-row { height: 54px; }
.track-head { flex-basis: 188px; width: 188px; padding: 6px 10px; gap: 5px;
  background: var(--panel2); }
.track-name strong { font-size: 13px; }
.track-kind { margin-left: auto; font-size: 10px; color: var(--dim); }
.lane { height: 54px; background-color: var(--bg);
  background-image: linear-gradient(to right,
    color-mix(in srgb, var(--fg) 9%, transparent) 1px, transparent 1px); }
.track-row:nth-child(even) .lane {
  background-color: color-mix(in srgb, var(--fg) 3.5%, var(--bg)); }
.track-row.locked .lane { background-color: color-mix(in srgb, var(--fg) 2%, var(--bg)); }
.playhead { background: var(--fg); transition: none; will-change: left; }
.playhead::before { border-top-color: var(--fg); }
.clip { top: 5px; bottom: 5px; border-radius: 8px;
  transition: box-shadow .15s var(--ease), filter .15s var(--ease); }
.clip:hover { filter: brightness(1.14); }
.clip.selected { box-shadow: inset 0 0 0 2px var(--fg), 0 0 0 1px var(--bg); }
.clip-main { padding: 6px 14px 3px; gap: 2px; }
.clip-main strong { font-size: 12.5px; }
.clip-main small { font-size: 11px; opacity: .85; }
.wave { height: 15px; bottom: 3px; }
/* badge transizione: chip in basso al taglio, NON copre il nome clip */
.transition { top: auto; bottom: 3px; height: 17px; padding: 0 9px;
  transform: translateX(-50%); clip-path: none; border-radius: 999px;
  border: 1px solid rgba(0,0,0,.55); background: #e8e8e8; color: #111;
  font-size: 9.5px; letter-spacing: .05em;
  transition: background .15s var(--ease), transform .12s var(--ease); }
.transition:hover { background: #fff; }
.transition.selected { background: #fff; box-shadow: 0 0 0 2px var(--fg); }
@media (max-width: 1300px) { .timeline-head p { display: none; } }

/* drawer produzione/scorciatoie: barra slim + pannello overlay */
.more-drawer { flex: none; position: relative; }
.more-drawer > summary { display: flex; align-items: center; gap: 12px;
  padding: 7px 12px; border: 1px solid var(--line); border-radius: 10px;
  background: var(--panel); cursor: pointer; list-style: none; font-size: 13px;
  transition: background .16s var(--ease), border-color .16s var(--ease); }
.more-drawer > summary::-webkit-details-marker { display: none; }
.more-drawer > summary:hover { background: var(--panel2); border-color: var(--line2); }
.more-drawer > summary .chev { margin-left: auto; transition: transform .2s var(--ease); }
.more-drawer[open ] > summary .chev { transform: rotate(180deg); }
.more-body { position: absolute; z-index: 50; left: 0; right: 0;
  bottom: calc(100% + 8px); max-height: min(66vh, 640px); overflow: auto;
  display: grid; gap: 10px; padding: 10px;
  background: var(--panel); border: 1px solid var(--line2); border-radius: 14px;
  box-shadow: 0 28px 70px rgba(0,0,0,.5);
  animation: drawer-in .22s var(--ease) both; }
@keyframes drawer-in { from { opacity: 0; transform: translateY(10px); } }
.more-body .bottom-grid { margin-top: 0; }
.view-footer { flex: none; margin: 0; padding: 2px 2px 0; border: 0; font-size: 11.5px; }

/* viste Nodi / 3D / Pacchetti / Modelli: scroll interno, niente pagina lunga */
.nodes-view, .view-3d, .packs-view, .models-view {
  flex: 1 1 auto; min-height: 0; overflow-y: auto; overflow-x: hidden;
  margin: 0; padding-right: 2px; animation: ed-in .22s var(--ease) both; }
.nodes-view { display: flex; flex-direction: column; overflow: hidden; }
.view-toolbar { flex: none; margin: 0 0 10px; padding: 8px 10px; }
.nodes-grid { flex: 1 1 auto; min-height: 0; align-items: stretch; }
.graph-wrap { min-height: 0; background: var(--bg); display: grid; }
.graph { width: 100%; height: 100%; min-height: 320px; }
.node-box { fill: var(--panel2); stroke: var(--line2); }
.node-head { fill: var(--panel3); }
.node-label { fill: var(--fg); font-size: 13px; }
.node-kind { fill: var(--dim); font-size: 10px; }
.port-label { fill: var(--mut); font-size: 11px; }
.edge { stroke: var(--dim); }
.edge.selected, .edge.pending { stroke: var(--fg); }
.graph-node.selected .node-box { stroke: var(--fg); }
.nodes-side { min-height: 0; overflow-y: auto; align-content: start; }
.view-3d { display: flex; flex-direction: column; overflow: hidden; }
.view-3d .preview-col { min-height: 0; }
.view-3d .right-col { overflow-y: auto; }
.layer-row.selected .layer-name { border-color: var(--fg);
  box-shadow: inset 3px 0 0 var(--fg); }
.packs-grid { align-items: start; }
.packs-bar-fill { background: var(--fg); }
.packs-bar-marker.budget { border-left-color: var(--fg); }
.packs-view .pack-row.selected { border-color: var(--fg); }
.packs-view .pack-row { transition: background .15s var(--ease),
  border-color .15s var(--ease); }

/* modelli AI: card moderne, niente colonne strette/wrap a metà parola */
.models-view .card { padding: 18px; }
.models-view h3 { font-size: 15px; text-transform: none; letter-spacing: -.01em; }
.model-list { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px; margin-top: 14px; }
.model-card { display: grid; gap: 10px; align-content: start; padding: 16px;
  border: 1px solid var(--line); border-radius: 13px; background: var(--panel2);
  transition: border-color .16s var(--ease), transform .16s var(--ease),
    background .16s var(--ease); }
.model-card:hover { border-color: var(--line2); transform: translateY(-2px); }
.model-card.recommended { border-color: var(--fg);
  box-shadow: inset 3px 0 0 var(--fg); background: var(--panel3); }
.model-card.not-runnable { opacity: .62; }
.model-card-head { display: flex; flex-wrap: wrap; align-items: center; gap: 7px; }
.model-card-head strong { font-size: 15px; letter-spacing: -.01em; margin-right: auto;
  overflow-wrap: anywhere; }
.model-note { margin: 0; color: var(--mut); font-size: 13px; line-height: 1.5; }
.model-meta { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px; margin: 0; padding-top: 10px; border-top: 1px solid var(--line); }
.model-meta dt { font-size: 10.5px; font-weight: 700; letter-spacing: .07em;
  text-transform: uppercase; color: var(--dim); margin-bottom: 3px; }
.model-meta dd { margin: 0; font-size: 13px; font-weight: 600; line-height: 1.4; }
.nowrap { white-space: nowrap; }
.badge.solid { background: var(--fg); color: var(--bg); border-color: var(--fg); }
.model-card-foot { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }
.model-card-foot .model-copy { margin-left: auto; }
@media (max-width: 1180px) { .model-list { grid-template-columns: 1fr; } }
@media (max-width: 640px) { .model-meta { grid-template-columns: 1fr 1fr; } }

/* responsive: 1280 e 900 senza sovrapposizioni */
@media (max-width: 1380px) {
  .main-grid { grid-template-columns: 226px minmax(0, 1fr) 304px; }
}
@media (max-width: 1120px) {
  /* ~900px: tre colonne strette ma TUTTE visibili, preview si adatta */
  .main-grid { grid-template-columns: 196px minmax(0, 1fr) 282px; gap: 8px; }
  .left-panel { padding: 10px; }
  .catalog-tools { grid-template-columns: 1fr; }
  .nodes-grid, .packs-grid { grid-template-columns: minmax(0, 1fr) 282px; }
  .prop-row { grid-template-columns: 78px minmax(0, 1fr) 80px 28px; }
}
@media (max-width: 860px) {
  .editor { overflow-y: auto; }
  .main-grid { grid-template-columns: minmax(0, 1fr);
    grid-template-areas: "center" "right"; flex: none; }
  .preview-col { min-height: 340px; }
  .right-col { overflow: visible; }
  .tl-scroll { height: 280px; }
  .nodes-grid, .packs-grid { grid-template-columns: minmax(0, 1fr); }
  .top { flex-wrap: wrap; }
  .project-controls { margin-left: 0; flex-wrap: wrap; }
}

/* motion: rispetto totale di prefers-reduced-motion */
@media (prefers-reduced-motion: reduce) {
  .editor, .editor *, .editor *::before, .editor *::after {
    animation: none !important; transition: none !important; }
  .tab-btn:active, .btn:active:not(:disabled), .catalog-item:hover,
  .model-card:hover { transform: none; }
}

/* UI2 fix giro 2 (dagli screenshot): canvas mai deformato, header
   tracce senza overflow, 3D senza grid-area ereditate, footer globale
   che non inquina le card modello. */
.preview-wrap canvas { width: 100%; height: 100%; max-width: none;
  max-height: none; object-fit: contain; }
.small-preview canvas { width: 100%; height: auto; object-fit: contain; }
.tl-scroll { height: 300px; }
.ruler-row { height: 42px; }
.ruler-corner { flex-basis: 200px; width: 200px; }
.tick small { top: -34px; line-height: 1.25; }
.track-row { height: 50px; }
.track-head { flex-basis: 200px; width: 200px; }
.track-kind { font-size: 9.5px; letter-spacing: .05em; white-space: nowrap; }
.head-gain { min-width: 26px; }
.lane { height: 50px; }
.clip.audio .clip-main small { display: none; }
.clip.audio .clip-main { padding-top: 5px; }
.wave { height: 13px; opacity: .6; }
.view-3d .preview-col, .view-3d .right-col { grid-area: auto; min-width: 0; }
.view-3d .right-col { display: block; overflow-y: auto; min-height: 0;
  padding-right: 2px; }
.view-3d .right-col > * + * { margin-top: 10px; }
.editor .card:hover { transform: none; box-shadow: none; }
.model-card-foot { margin: 0; padding: 0; max-width: none; border: 0;
  text-align: left; }
.models-view .note { max-width: 118ch; }
.left-panel h4 { margin: 15px 0 7px; }
.props .card { padding: 12px 14px; }
.props .grid2 { gap: 8px; }

/* UI2 fix giro 3: canvas ancorato al monitor (mai croppato/deformato),
   chrome più compatta -> preview e pannelli più alti. */
.editor { gap: 7px; padding: 8px 14px 6px; animation: none; }
.tabs { padding: 4px; }
.tab-btn { min-height: 32px; }
.toolbar { padding: 5px 8px; }
.toolbar .btn { min-height: 30px; }
.preview-col { padding: 9px 11px; }
.preview-head { margin-bottom: 6px; }
.preview-wrap { position: relative; }
.preview-wrap canvas { position: absolute; inset: 0; width: 100%;
  height: 100%; object-fit: contain; }
.small-preview canvas { position: static; }
.transport { margin-top: 7px; padding: 5px 8px; }
.timeline-card { padding: 7px 10px 8px; }
.timeline-head { margin-bottom: 6px; }
.tl-scroll { height: 278px; }
.ruler-row { height: 40px; }
.tick small { top: -32px; }
.track-row, .lane { height: 46px; }
.clip { top: 4px; bottom: 4px; }
.clip-main { padding: 4px 14px 2px; }
.wave { height: 11px; }
.more-drawer > summary { padding: 6px 12px; }
.view-footer { font-size: 11px; padding: 0; }

/* UI2 fix giro 4: controlli traccia compatti, slider gain non sborda */
.track-head .mini { min-width: 24px; padding: 2px 5px; }
.head-gain { flex: none; width: 38px; height: 14px; }
.track-controls { gap: 4px; }

/* UI2 fix giro 5: slider gain (specificità), piccole altezze senza
   sovrapposizioni: l'editor scorre, i pannelli non collassano. */
.editor input[type="range"].head-gain { width: 38px; flex: none; height: 14px; }
@media (max-width: 1120px), (max-height: 820px) {
  .editor { overflow-y: auto; }
  .main-grid { flex: none; height: 348px; }
  .nodes-view, .view-3d { flex: none; height: 560px; }
  .packs-view, .models-view { flex: none; overflow: visible; }
  .toolbar { flex-wrap: wrap; }
}
@media (max-width: 860px) {
  .main-grid { height: auto; }
  .preview-col { min-height: 320px; }
}

/* UI2 fix giro 6: aree griglia coerenti a ~900px */
@media (max-width: 1120px) {
  .main-grid { grid-template-areas: "left center right"; }
  .preview-head span { display: none; }
  .transport { flex-wrap: wrap; }
  .transport .scrub { flex: 1 1 110px; }
  .statusbar > span:last-child { display: none; }
}
@media (max-width: 860px) {
  .main-grid { grid-template-columns: minmax(0, 1fr);
    grid-template-areas: "center" "left" "right"; }
  .left-panel { max-height: 300px; }
}

/* UI2 fix giro 7: niente fade/slide d'ingresso sulle view scrollabili
   (layer compositor + cattura a metà animazione); il motion resta su
   tab, toolbar, menu, drawer, toast, hover/press. */
.nodes-view, .view-3d, .packs-view, .models-view { animation: none; }
</style>
