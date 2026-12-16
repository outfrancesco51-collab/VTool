// VTool themes (TypeScript, shared by web UI and Electron shell).
// 8 temi stagionali con palette, decorazioni e sound pack WebAudio.
export interface VToolTheme {
  id: string; name: string; emoji: string;
  vars: Record<string, string>;
  decoration: string; sounds: string[];
}
export const THEMES: VToolTheme[] = [
  { id: "natale", name: "Natale", emoji: "🎄", decoration: "snow+lights",
    sounds: ["jingle", "bell", "choir-pad", "sleigh", "sparkle"],
    vars: { "--bg": "#07130c", "--fg": "#fff8ec", "--mut": "#b9cdbd",
            "--line": "rgba(255,215,130,.35)", "--acc1": "#e63946",
            "--acc2": "#ffd166", "--acc3": "#2a9d5c" } },
  { id: "halloween", name: "Halloween scheletrico", emoji: "💀",
    decoration: "skeletons+fog",
    sounds: ["bone-rattle", "ghost-wail", "owl", "thunder", "creak"],
    vars: { "--bg": "#0d0714", "--fg": "#f3e9ff", "--mut": "#b7a6cc",
            "--line": "rgba(255,140,0,.4)", "--acc1": "#ff8c00",
            "--acc2": "#e8e3d9", "--acc3": "#7b2cbf" } },
  { id: "inverno", name: "Inverno", emoji: "❄️", decoration: "snowfall",
    sounds: ["wind", "ice-chime", "fireplace", "steps-snow", "aurora-pad"],
    vars: { "--bg": "#08121e", "--fg": "#eef7ff", "--mut": "#a9c2d8",
            "--line": "rgba(160,210,255,.35)", "--acc1": "#7fd4ff",
            "--acc2": "#ffffff", "--acc3": "#3a7bd5" } },
  { id: "capodanno", name: "Capodanno", emoji: "🎆",
    decoration: "fireworks+gold",
    sounds: ["firework", "countdown-beep", "champagne-pop", "cheer",
             "sparkle"],
    vars: { "--bg": "#0a0a14", "--fg": "#fffbe8", "--mut": "#cfc7a3",
            "--line": "rgba(255,209,102,.45)", "--acc1": "#ffd166",
            "--acc2": "#ff5d8f", "--acc3": "#4cc9f0" } },
  { id: "primavera", name: "Primavera", emoji: "🌸",
    decoration: "petals",
    sounds: ["birds", "breeze", "stream", "chime", "sparkle"],
    vars: { "--bg": "#101a12", "--fg": "#f4fff4", "--mut": "#b5ccb5",
            "--line": "rgba(255,183,213,.4)", "--acc1": "#ff8fab",
            "--acc2": "#b7e4c7", "--acc3": "#ffd166" } },
  { id: "estate", name: "Estate", emoji: "☀️", decoration: "sun+waves",
    sounds: ["waves", "seagull", "cicadas", "splash", "breeze"],
    vars: { "--bg": "#0b1620", "--fg": "#fffdf2", "--mut": "#b8cdd6",
            "--line": "rgba(255,209,102,.4)", "--acc1": "#ffb703",
            "--acc2": "#00b4d8", "--acc3": "#ff7b54" } },
  { id: "autunno", name: "Autunno", emoji: "🍂", decoration: "leaves",
    sounds: ["leaves", "rain", "wind", "fireplace", "owl"],
    vars: { "--bg": "#171008", "--fg": "#fff4e6", "--mut": "#cbb59b",
            "--line": "rgba(255,140,66,.4)", "--acc1": "#e76f51",
            "--acc2": "#f4a261", "--acc3": "#e9c46a" } },
  { id: "mono", name: "Mono B/N", emoji: "◐", decoration: "none",
    sounds: ["click", "bell", "sparkle", "pop", "chime"],
    vars: { "--bg": "#0a0a0a", "--fg": "#fafafa", "--mut": "#a3a3a3",
            "--line": "rgba(255,255,255,.16)", "--acc1": "#fafafa",
            "--acc2": "#d4d4d4", "--acc3": "#737373" } },
];
export function themeById(id: string): VToolTheme {
  return THEMES.find((t) => t.id === id) ?? THEMES[THEMES.length - 1]!;
}
export function applyTheme(id: string, root: HTMLElement): VToolTheme {
  const theme = themeById(id);
  for (const [k, v] of Object.entries(theme.vars)) root.style.setProperty(k, v);
  root.dataset.vtoolTheme = theme.id;
  return theme;
}
