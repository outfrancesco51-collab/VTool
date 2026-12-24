// VTool design system — monochrome only.
// Reference grammar (Linear / Vercel / Raycast): near-black or paper
// canvas, neutral gray ramp, hairline borders, flat surfaces, one
// inverted accent (white-on-black or black-on-white), no hue anywhere.
// Custom colors picked by the user are desaturated to gray on apply,
// so the UI can never drift back into colored gradients/neon.
export interface Theme { name: string; label: string; acc: string;
  acc2: string; acc3: string; bg: string; surface: string;
  surface2: string; line: string; text: string; muted: string;
  radius: number }

export const THEMES: Theme[] = [
  { name: "noir", label: "Noir (nero professionale)", acc: "#fafafa",
    acc2: "#d4d4d4", acc3: "#737373", bg: "#0a0a0a", surface: "#111111",
    surface2: "#1a1a1a", line: "#262626", text: "#fafafa",
    muted: "#a3a3a3", radius: 10 },
  { name: "paper", label: "Paper (bianco professionale)", acc: "#171717",
    acc2: "#404040", acc3: "#a3a3a3", bg: "#fafafa", surface: "#ffffff",
    surface2: "#f5f5f5", line: "#e5e5e5", text: "#171717",
    muted: "#737373", radius: 10 },
  { name: "graphite", label: "Graphite", acc: "#f5f5f5",
    acc2: "#c9c9c9", acc3: "#8a8a8a", bg: "#141414", surface: "#1c1c1c",
    surface2: "#242424", line: "#2e2e2e", text: "#f5f5f5",
    muted: "#a8a8a8", radius: 8 },
  { name: "silver", label: "Silver (grigio chiaro)", acc: "#262626",
    acc2: "#525252", acc3: "#bdbdbd", bg: "#f0f0f0", surface: "#fafafa",
    surface2: "#e8e8e8", line: "#d9d9d9", text: "#262626",
    muted: "#6b6b6b", radius: 8 },
  { name: "pure", label: "Pure B/N (contrasto massimo)", acc: "#ffffff",
    acc2: "#e5e5e5", acc3: "#8c8c8c", bg: "#000000", surface: "#0d0d0d",
    surface2: "#171717", line: "#2b2b2b", text: "#ffffff",
    muted: "#b3b3b3", radius: 6 },
  { name: "newsprint", label: "Newsprint (editoriale)", acc: "#1a1a1a",
    acc2: "#3d3d3d", acc3: "#b8b8b8", bg: "#f7f7f7", surface: "#ffffff",
    surface2: "#f0f0f0", line: "#dedede", text: "#1a1a1a",
    muted: "#6f6f6f", radius: 4 },
];

const KEY = "vtool-theme";

/** Force any hex color to its neutral gray (Rec. 709 luminance). */
export function toGray(hex: string): string {
  const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
  if (!m) return hex;
  const n = parseInt(m[1], 16);
  const r = (n >> 16) & 255, g = (n >> 8) & 255, b = n & 255;
  const y = Math.round(0.2126 * r + 0.7152 * g + 0.0722 * b);
  const h = y.toString(16).padStart(2, "0");
  return `#${h}${h}${h}`;
}

function grayTheme(theme: Theme): Theme {
  return { ...theme, acc: toGray(theme.acc), acc2: toGray(theme.acc2),
           acc3: toGray(theme.acc3), bg: toGray(theme.bg),
           surface: toGray(theme.surface), surface2: toGray(theme.surface2),
           line: toGray(theme.line), text: toGray(theme.text),
           muted: toGray(theme.muted) };
}

export function loadTheme(): Theme {
  try {
    const saved = JSON.parse(localStorage.getItem(KEY) || "null");
    if (saved?.name) {
      const preset = THEMES.find(t => t.name === saved.name);
      // Old colored presets (nebula/sunset/…) migrate to Noir; a saved
      // custom theme is kept but desaturated to pure gray.
      if (!preset && saved.name !== "custom") return THEMES[0];
      return grayTheme({ ...(preset || THEMES[0]), ...saved });
    }
  } catch { /* fall through */ }
  return THEMES[0];
}

export function applyTheme(input: Theme) {
  const theme = grayTheme(input);
  const root = document.documentElement.style;
  root.setProperty("--acc", theme.acc);
  root.setProperty("--acc2", theme.acc2);
  root.setProperty("--acc3", theme.acc3);
  root.setProperty("--bg", theme.bg);
  root.setProperty("--surface", theme.surface);
  root.setProperty("--panel", theme.surface);
  root.setProperty("--panel2", theme.surface2);
  root.setProperty("--line", theme.line);
  root.setProperty("--fg", theme.text);
  root.setProperty("--mut", theme.muted);
  // Inverted foreground for primary buttons: dark text on a light
  // accent, light text on a dark accent.
  const lum = parseInt(theme.acc.slice(1, 3), 16);
  root.setProperty("--on-acc", lum > 140 ? "#0a0a0a" : "#fafafa");
  root.setProperty("--radius", `${theme.radius}px`);
  document.documentElement.style.colorScheme =
    parseInt(theme.bg.slice(1, 3), 16) > 140 ? "light" : "dark";
  localStorage.setItem(KEY, JSON.stringify(theme));
}

export function themeToSettings(theme: Theme): Record<string, unknown> {
  const t = grayTheme(theme);
  return { theme_preset: t.name, theme_accent: t.acc,
           theme_accent2: t.acc2, theme_accent3: t.acc3,
           theme_bg: t.bg, theme_surface: t.surface,
           theme_text: t.text, theme_muted: t.muted,
           ui_radius: t.radius };
}
