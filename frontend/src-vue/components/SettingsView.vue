<script setup lang="ts">
import { computed, onMounted, ref } from "vue";
import { api2, type ExtSetting } from "../api";
import { THEMES, applyTheme, loadTheme, themeToSettings,
         type Theme } from "../themes";

const emit = defineEmits<{ (e: "toast", text: string): void }>();
const groups = ref<{ name: string; settings: ExtSetting[] }[]>([]);
const values = ref<Record<string, unknown>>({});
const total = ref(0);
const query = ref("");
const activeGroup = ref("Tutti");
const loading = ref(true);
const error = ref("");
const theme = ref<Theme>(loadTheme());
let saveTimer: number | undefined;

const groupNames = computed(() => ["Tutti", ...groups.value.map(g => g.name)]);
const visibleGroups = computed(() => {
  const q = query.value.trim().toLowerCase();
  return groups.value
    .filter(g => activeGroup.value === "Tutti" || g.name === activeGroup.value)
    .map(g => ({ ...g, settings: g.settings.filter(s => !q
      || s.label.toLowerCase().includes(q)
      || s.key.toLowerCase().includes(q)
      || g.name.toLowerCase().includes(q)) }))
    .filter(g => g.settings.length);
});
const visibleCount = computed(() =>
  visibleGroups.value.reduce((n, g) => n + g.settings.length, 0));

async function load() {
  loading.value = true; error.value = "";
  try {
    const data = await api2.settingsExtended();
    groups.value = data.groups; values.value = data.values;
    total.value = data.count;
  } catch (e) {
    error.value = `Impostazioni non raggiungibili: ${(e as Error).message}`;
  } finally { loading.value = false; }
}

function persist(patch: Record<string, unknown>) {
  window.clearTimeout(saveTimer);
  saveTimer = window.setTimeout(async () => {
    try {
      const out = await api2.saveSettingsExtended(patch);
      Object.assign(values.value, out.applied);
      emit("toast", "Impostazione salvata ");
    } catch (e) {
      emit("toast", `Salvataggio fallito: ${(e as Error).message}`);
    }
  }, 350);
}
function changed(setting: ExtSetting, value: unknown) {
  values.value[setting.key] = value;
  persist({ [setting.key]: value });
  // Theme keys apply live.
  if (setting.key.startsWith("theme_") || setting.key === "ui_radius") {
    const t = { ...theme.value };
    if (setting.key === "theme_accent") t.acc = String(value);
    if (setting.key === "theme_accent2") t.acc2 = String(value);
    if (setting.key === "theme_accent3") t.acc3 = String(value);
    if (setting.key === "theme_bg") t.bg = String(value);
    if (setting.key === "theme_text") t.text = String(value);
    if (setting.key === "theme_muted") t.muted = String(value);
    if (setting.key === "ui_radius") t.radius = Number(value);
    theme.value = t; applyTheme(t);
  }
}
function pickTheme(preset: Theme) {
  theme.value = { ...preset };
  applyTheme(theme.value);
  Object.assign(values.value, themeToSettings(theme.value));
  persist(themeToSettings(theme.value));
  emit("toast", `Tema «${preset.label}» applicato `);
}
function customColor(field: keyof Theme, value: string) {
  theme.value = { ...theme.value, name: "custom", [field]: value };
  applyTheme(theme.value);
  persist(themeToSettings(theme.value));
}
onMounted(load);
</script>

<template>
  <section class="panel settings-shell">
    <div class="panel-head">
      <h2> Impostazioni <span class="tag">{{ total }} opzioni</span></h2>
      <span class="muted">Persistenti in ~/.vtool/settings_extended.json ·
        validate e clampate dal backend</span>
    </div>

    <h3> Temi bianco e nero</h3>
    <div class="theme-grid">
      <button v-for="t in THEMES" :key="t.name" class="theme-card"
              :class="{ on: theme.name === t.name }"
              @click="pickTheme(t)">
        <span class="swatches">
          <i :style="{ background: t.acc }"></i>
          <i :style="{ background: t.acc2 }"></i>
          <i :style="{ background: t.acc3 }"></i>
          <i :style="{ background: t.bg }"></i>
        </span>
        {{ t.label }}
      </button>
    </div>
    <div class="custom-colors">
      <label>Accento (grigio)<input type="color" :value="theme.acc"
        @input="customColor('acc', ($event.target as HTMLInputElement).value)" /></label>
      <label>Grigio medio<input type="color" :value="theme.acc2"
        @input="customColor('acc2', ($event.target as HTMLInputElement).value)" /></label>
      <label>Grigio scuro<input type="color" :value="theme.acc3"
        @input="customColor('acc3', ($event.target as HTMLInputElement).value)" /></label>
      <label>Sfondo<input type="color" :value="theme.bg"
        @input="customColor('bg', ($event.target as HTMLInputElement).value)" /></label>
      <label>Testo<input type="color" :value="theme.text"
        @input="customColor('text', ($event.target as HTMLInputElement).value)" /></label>
      <label>Raggio angoli {{ theme.radius }}px
        <input type="range" min="0" max="40" step="1" :value="theme.radius"
          @input="theme = { ...theme, radius: Number(($event.target as HTMLInputElement).value) };
                  applyTheme(theme); persist(themeToSettings(theme))" /></label>
    </div>

    <div class="settings-tools">
      <input v-model="query" type="search"
             placeholder="Cerca tra 400+ impostazioni… (es. riverbero, VRAM, provider, party)" />
      <span class="muted">{{ visibleCount }} mostrate</span>
    </div>
    <div class="group-tabs">
      <button v-for="name in groupNames" :key="name"
              :class="{ on: activeGroup === name }"
              @click="activeGroup = name">{{ name }}</button>
    </div>

    <div v-if="loading" class="loading-line"><span class="spinner"></span>
      Carico le impostazioni…</div>
    <p v-else-if="error" class="alert err">{{ error }}
      <button class="ghost" @click="load">Riprova</button></p>
    <div v-else-if="!visibleCount" class="empty">
      <strong>Nessuna impostazione per «{{ query }}».</strong>
      <p>Prova «EQ», «cache», «Qwen», «party» o svuota la ricerca.</p>
      <button class="ghost" @click="query = ''">Mostra tutte</button>
    </div>

    <div v-for="group in visibleGroups" :key="group.name" class="setting-group">
      <h3>{{ group.name }} <small class="muted">{{ group.settings.length }}</small></h3>
      <div class="setting-grid">
        <label v-for="s in group.settings" :key="s.key" class="setting">
          <span class="setting-label">{{ s.label }}
            <small v-if="s.description">{{ s.description }}</small>
            <code>{{ s.key }}</code></span>
          <span v-if="s.type === 'toggle'" class="switch">
            <input type="checkbox" :checked="Boolean(values[s.key])"
              @change="changed(s, ($event.target as HTMLInputElement).checked)" />
            <i></i></span>
          <span v-else-if="s.type === 'slider'" class="slider-wrap">
            <input type="range" :min="s.min" :max="s.max" :step="s.step"
              :value="Number(values[s.key])"
              @input="changed(s, Number(($event.target as HTMLInputElement).value))" />
            <b>{{ values[s.key] }}{{ s.unit || "" }}</b></span>
          <select v-else-if="s.type === 'select'" :value="String(values[s.key])"
            @change="changed(s, ($event.target as HTMLSelectElement).value)">
            <option v-for="o in s.options" :key="o" :value="o">{{ o }}</option>
          </select>
          <input v-else-if="s.type === 'color'" type="color"
            :value="String(values[s.key])"
            @input="changed(s, ($event.target as HTMLInputElement).value)" />
          <input v-else type="text" :value="String(values[s.key] ?? '')"
            @change="changed(s, ($event.target as HTMLInputElement).value)" />
        </label>
      </div>
    </div>
  </section>
</template>
