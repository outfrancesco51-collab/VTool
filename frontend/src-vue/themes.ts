// Customizable themes: presets + user colors persisted in localStorage
// and mirrored to backend extended settings (theme_* keys).
export interface Theme { name: string; label: string; acc: string;
  acc2: string; acc3: string; bg: string; surface: string;
  text: string; muted: string; radius: number }

export const THEMES: Theme[] = [
  { name: "nebula", label: "Nebula viola", acc: "#7c5cff", acc2: "#00d4ff",
    acc3: "#ff4d8d", bg: "#07080d", surface: "#14172a", text: "#f4f6fb",
    muted: "#9aa3b8", radius: 20 },
  { name: "mono", label: "Mono B/N editoriale", acc: "#fafafa",
    acc2: "#d4d4d4", acc3: "#737373", bg: "#0a0a0a", surface: "#171717",
    text: "#fafafa", muted: "#a3a3a3", radius: 16 },
  { name: "sunset", label: "Sunset", acc: "#ff6b35", acc2: "#ffb35c",
    acc3: "#ff4d8d", bg: "#140a10", surface: "#2a1420", text: "#fff4ec",
    muted: "#c9a3a3", radius: 22 },
  { name: "ocean", label: "Ocean", acc: "#0077b6", acc2: "#00d4ff",
    acc3: "#2ee6a8", bg: "#04121e", surface: "#0a2438", text: "#ecf8ff",
    muted: "#93b8cc", radius: 18 },
  { name: "forest", label: "Forest", acc: "#2e9e5b", acc2: "#a7e08b",
    acc3: "#ffd166", bg: "#07130c", surface: "#12261a", text: "#eefbf2",
    muted: "#9db8a6", radius: 18 },
  { name: "rose", label: "Rose noir", acc: "#ff4d8d", acc2: "#ff9ec4",
    acc3: "#b388ff", bg: "#150710", surface: "#2a1220", text: "#fff0f6",
    muted: "#c4a0b2", radius: 24 },
  { name: "gold", label: "Gold cinema", acc: "#d4a017", acc2: "#ffd166",
    acc3: "#ff8c42", bg: "#12100a", surface: "#26200f", text: "#fff8e6",
    muted: "#b8ab8d", radius: 14 },
  { name: "chatgpt-black", label: "Chat nero", acc: "#10a37f",
    acc2: "#19c37d", acc3: "#8e8ea0", bg: "#0d0d0d", surface: "#1a1a1a",
    text: "#ececec", muted: "#9b9b9b", radius: 16 },
];

const KEY = "vtool-theme";

export function loadTheme(): Theme {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || "null");
    if (saved?.name) {
      const preset = THEMES.find(t => t.name === saved.name);
      return { ...(preset || THEMES[0]), ...saved };
    }
  } catch { /* fall through */ }
  return THEMES[0];
}

export function applyTheme(theme: Theme) {
  const root = document.documentElement.style;
  root.setProperty("--acc", theme.acc);
  root.setProperty("--acc2", theme.acc2);
  root.setProperty("--acc3", theme.acc3);
  root.setProperty("--bg", theme.bg);
  root.setProperty("--fg", theme.text);
  root.setProperty("--mut", theme.muted);
  root.setProperty("--radius", `${theme.radius}px`);
  localStorage.setItem(KEY, JSON.stringify(theme));
}

export function themeToSettings(theme: Theme): Record<string, unknown> {
  return { theme_preset: theme.name, theme_accent: theme.acc,
           theme_accent2: theme.acc2, theme_accent3: theme.acc3,
           theme_bg: theme.bg, theme_surface: theme.surface,
           theme_text: theme.text, theme_muted: theme.muted,
           ui_radius: theme.radius };
}
