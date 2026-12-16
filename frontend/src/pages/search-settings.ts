/**
 * Pagina "Impostazioni ricerca ML": diversificazione MMR, dedup,
 * espansione, consenso multi-provider, provider preferito, explain.
 * Persistite localmente via SearchMlStore (clampate e validate).
 */
import {
  AI_PROVIDERS,
  SearchMlClient,
  type AiProvider,
  type SearchMlSettings,
} from "../search-ml-client.js";
import { el, shell } from "./search-dashboard.js";

function labelled(label: string, control: HTMLElement): HTMLElement {
  const row = el("label", "", "ml-setting");
  row.append(el("span", label), control);
  return row;
}

function checkbox(checked: boolean): HTMLInputElement {
  const input = document.createElement("input");
  input.type = "checkbox";
  input.checked = checked;
  return input;
}

function range(
  value: number, min: number, max: number, step: number,
): HTMLInputElement {
  const input = document.createElement("input");
  input.type = "range";
  input.min = String(min);
  input.max = String(max);
  input.step = String(step);
  input.value = String(value);
  return input;
}

function numberInput(value: number, min: number, max: number): HTMLInputElement {
  const input = document.createElement("input");
  input.type = "number";
  input.min = String(min);
  input.max = String(max);
  input.value = String(value);
  return input;
}

export function renderSearchSettings(
  root: HTMLElement,
  client: SearchMlClient = new SearchMlClient(),
): void {
  const body = shell(root, "Impostazioni ricerca ML");
  const settings = client.store.settings;
  body.append(
    el(
      "p",
      "Queste impostazioni guidano il riordino locale dei risultati; " +
        "le chiavi dei provider restano solo sul server.",
    ),
  );

  const diversify = range(settings.diversify, 0, 1, 0.05);
  const diversifyValue = el("span", settings.diversify.toFixed(2));
  diversify.oninput = () => {
    diversifyValue.textContent = Number(diversify.value).toFixed(2);
  };
  const dedupe = checkbox(settings.dedupe);
  const expansion = checkbox(settings.expansion);
  const explain = checkbox(settings.explain);
  const maxSources = numberInput(settings.maxSources, 1, 50);
  const consensus = range(settings.consensusBonus, 0, 0.2, 0.01);
  const consensusValue = el("span", settings.consensusBonus.toFixed(2));
  consensus.oninput = () => {
    consensusValue.textContent = Number(consensus.value).toFixed(2);
  };

  const providerSelect = document.createElement("select");
  for (const provider of ["auto", ...AI_PROVIDERS]) {
    const option = document.createElement("option");
    option.value = provider;
    option.textContent = provider === "auto" ? "Automatico (routing ML)" : provider;
    option.selected = settings.preferredProvider === provider;
    providerSelect.append(option);
  }

  const form = el("section", "", "ml-settings-form");
  const diversifyRow = labelled(
    "Diversificazione MMR (0 = pura rilevanza, 1 = massima rilevanza)",
    diversify,
  );
  diversifyRow.append(diversifyValue);
  const consensusRow = labelled(
    "Bonus consenso multi-provider per fonte aggiuntiva",
    consensus,
  );
  consensusRow.append(consensusValue);
  form.append(
    diversifyRow,
    labelled("Fondi duplicati (URL canonica / titoli simili)", dedupe),
    labelled("Espansione query (sinonimi, stem, correzioni)", expansion),
    labelled("Mostra spiegazione del ranking", explain),
    labelled("Fonti massime mostrate", maxSources),
    consensusRow,
    labelled("Provider preferito", providerSelect),
  );

  const status = el("p", "", "ml-meta");
  const save = el("button", "Salva impostazioni");
  save.onclick = () => {
    const patch: Partial<SearchMlSettings> = {
      diversify: Number(diversify.value),
      dedupe: dedupe.checked,
      expansion: expansion.checked,
      explain: explain.checked,
      maxSources: Number(maxSources.value),
      consensusBonus: Number(consensus.value),
      preferredProvider: providerSelect.value as AiProvider | "auto",
    };
    const saved = client.store.saveSettings(patch);
    status.textContent =
      `Salvate: diversify=${saved.diversify.toFixed(2)}, ` +
      `fonti=${saved.maxSources}, provider=${saved.preferredProvider}.`;
  };
  const reset = el("button", "Ripristina default");
  reset.onclick = () => {
    client.store.saveSettings({
      diversify: 0, dedupe: true, expansion: true, explain: true,
      maxSources: 10, consensusBonus: 0.02, preferredProvider: "auto",
    });
    renderSearchSettings(root, client);
  };
  body.append(form, save, reset, status);
}
