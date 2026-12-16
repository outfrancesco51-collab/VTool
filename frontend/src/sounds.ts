// Sound pack generati a codice con WebAudio: nessun file audio,
// nessun campione copyrighted. 8+ suoni sintetizzati (oscillatori,
// rumore filtrato, inviluppi) usati dai temi stagionali.
export type SoundName = string;
let ctx: AudioContext | null = null;
function audio(): AudioContext {
  if (!ctx) ctx = new AudioContext();
  if (ctx.state === "suspended") void ctx.resume();
  return ctx;
}
function tone(freq: number, dur: number, type: OscillatorType = "sine",
              gain = 0.15, slideTo?: number, delay = 0): void {
  const ac = audio(); const t0 = ac.currentTime + delay;
  const osc = ac.createOscillator(); const g = ac.createGain();
  osc.type = type; osc.frequency.setValueAtTime(freq, t0);
  if (slideTo) osc.frequency.exponentialRampToValueAtTime(slideTo, t0 + dur);
  g.gain.setValueAtTime(gain, t0);
  g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
  osc.connect(g).connect(ac.destination); osc.start(t0); osc.stop(t0 + dur);
}
function noise(dur: number, filterFreq: number, gain = 0.12,
               type: BiquadFilterType = "lowpass", delay = 0): void {
  const ac = audio(); const t0 = ac.currentTime + delay;
  const len = Math.floor(ac.sampleRate * dur);
  const buf = ac.createBuffer(1, len, ac.sampleRate);
  const data = buf.getChannelData(0);
  for (let i = 0; i < len; i++) data[i] = Math.random() * 2 - 1;
  const src = ac.createBufferSource(); src.buffer = buf;
  const filter = ac.createBiquadFilter(); filter.type = type;
  filter.frequency.value = filterFreq;
  const g = ac.createGain();
  g.gain.setValueAtTime(gain, t0);
  g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
  src.connect(filter).connect(g).connect(ac.destination);
  src.start(t0);
}
export const SOUNDS: Record<string, () => void> = {
  "jingle": () => [1318, 1568, 2093, 1568].forEach((f, i) => tone(f, .35, "triangle", .12, undefined, i * .12)),
  "bell": () => { tone(1046, 1.2, "sine", .18); tone(1568, .9, "sine", .08); },
  "bone-rattle": () => { for (let i = 0; i < 7; i++) noise(.05, 3200, .16, "highpass", i * .07); },
  "ghost-wail": () => tone(620, 1.4, "sine", .14, 310),
  "owl": () => { tone(340, .3, "sine", .14); tone(300, .45, "sine", .14, undefined, .4); },
  "thunder": () => noise(1.6, 140, .3),
  "creak": () => tone(180, .7, "sawtooth", .05, 90),
  "firework": () => { noise(.25, 900, .25); tone(90, .8, "sine", .2, 45, .05); },
  "champagne-pop": () => { noise(.08, 2400, .2, "bandpass"); tone(700, .2, "sine", .1, 1200, .06); },
  "countdown-beep": () => { [0, .5, 1].forEach((d) => tone(880, .18, "square", .07, undefined, d)); tone(1320, .5, "square", .09, undefined, 1.5); },
  "waves": () => noise(2.2, 500, .14),
  "wind": () => noise(2.0, 700, .1, "bandpass"),
  "rain": () => noise(2.0, 1800, .07, "highpass"),
  "sparkle": () => [1568, 2093, 2637].forEach((f, i) => tone(f, .3, "sine", .08, undefined, i * .09)),
  "click": () => tone(1200, .06, "square", .06),
  "pop": () => tone(500, .12, "sine", .12, 900),
  "chime": () => { tone(1318, .8, "sine", .1); tone(1760, .7, "sine", .07, undefined, .15); },
  "ice-chime": () => [2093, 2637, 3136].forEach((f, i) => tone(f, .5, "sine", .07, undefined, i * .1)),
};
export function playSound(name: SoundName): boolean {
  const fn = SOUNDS[name];
  if (!fn) return false;
  fn(); return true;
}
export function playThemeSounds(sounds: string[]): void {
  sounds.slice(0, 3).forEach((s, i) => setTimeout(() => playSound(s), i * 350));
}
