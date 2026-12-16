/**
 * Pagina "Search ML": dashboard del ranking — espansione query,
 * risultati riordinati dal motore locale con score/explain, feedback
 * click/skip che alimenta il bandit dei provider.
 */
import {
  SearchMlClient,
  type SearchMlResult,
} from "../search-ml-client.js";
import type { SearchDocument } from "../search-ml.js";

export const el = (tag: string, text = "", cls = ""): HTMLElement => {
  const node = document.createElement(tag);
  node.textContent = text;
  if (cls) node.className = cls;
  return node;
};

export function shell(root: HTMLElement, title: string): HTMLElement {
  root.replaceChildren(el("h1", title));
  const body = el("section", "", "page-body");
  root.append(body);
  return body;
}

export function bar(label: string, value: number): HTMLElement {
  const row = el("div", "", "ml-bar-row");
  const track = el("div", "", "ml-bar-track");
  const fill = el("div", "", "ml-bar-fill");
  fill.style.width = `${Math.round(Math.min(1, Math.max(0, value)) * 100)}%`;
  track.append(fill);
  row.append(
    el("span", label, "ml-bar-label"),
    track,
    el("span", value.toFixed(3), "ml-bar-value"),
  );
  return row;
}

interface ServerSearchShape {
  results?: SearchDocument[];
  sources?: SearchDocument[];
}

async function fetchProviderResults(
  query: string,
): Promise<Record<string, SearchDocument[]>> {
  // Riusa l'endpoint di ricerca esistente: i risultati diventano il
  // corpus locale da riordinare/spiegare con il motore ML.
  try {
    const response = await fetch(
      `/api/search?q=${encodeURIComponent(query)}&deep=true`,
    );
    if (!response.ok) return {};
    const data = (await response.json()) as ServerSearchShape;
    const results = data.results ?? data.sources ?? [];
    const byProvider: Record<string, SearchDocument[]> = {};
    for (const result of results) {
      const provider = result.platform ?? result.provider ?? "local_rag";
      byProvider[provider] = [...(byProvider[provider] ?? []), result];
    }
    return byProvider;
  } catch {
    return {};
  }
}

export function renderExpansion(
  container: HTMLElement,
  result: SearchMlResult,
): void {
  const box = el("section", "", "ml-expansion");
  box.append(el("h2", "Espansione query"));
  const intent = Object.entries(result.expansion.intent)
    .filter(([, active]) => active)
    .map(([name]) => name);
  box.append(
    el("p", intent.length ? `Intento: ${intent.join(", ")}` : "Intento: generico"),
  );
  const terms = el("ul", "", "ml-terms");
  for (const term of result.expansion.terms.slice(0, 12)) {
    terms.append(
      el("li", `${term.term} · peso ${term.weight.toFixed(2)} · ${term.source}`),
    );
  }
  box.append(terms);
  const variants = el("ul", "", "ml-variants");
  for (const variant of result.expansion.variants) {
    variants.append(el("li", `[${variant.kind}] ${variant.text}`));
  }
  box.append(el("h3", "Varianti per provider"), variants);
  container.append(box);
}

export function renderRankedSources(
  container: HTMLElement,
  result: SearchMlResult,
  client: SearchMlClient,
): void {
  const list = el("ol", "", "ml-results");
  result.sources.forEach((item, position) => {
    const li = el("li", "", "ml-result");
    const link = el(
      "a",
      `[${position + 1}] ${item.doc.title || item.doc.url}`,
    ) as HTMLAnchorElement;
    link.href = item.doc.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.onclick = () => {
      void client.sendFeedback(
        item.doc.providers[0] ?? item.doc.provider ?? "local_rag",
        "click",
      );
    };
    li.append(link);
    li.append(
      el(
        "p",
        `score ${item.score.toFixed(3)} · provider ${item.doc.providers.join(", ")}` +
          (item.doc.foundIn > 1 ? ` · consenso x${item.doc.foundIn}` : "") +
          (item.duplicateCount ? ` · ${item.duplicateCount} duplicati fusi` : ""),
        "ml-meta",
      ),
    );
    if (item.doc.snippet) li.append(el("p", item.doc.snippet, "ml-snippet"));
    if (client.store.settings.explain) {
      li.append(el("p", `Perché qui: ${item.explain}`, "ml-explain"));
      for (const reason of item.reasons.slice(0, 4)) {
        li.append(bar(reason.label, Math.abs(reason.contribution)));
      }
    }
    const skip = el("button", "Non pertinente", "ml-skip");
    skip.onclick = () => {
      void client.sendFeedback(
        item.doc.providers[0] ?? item.doc.provider ?? "local_rag",
        "skip",
      );
      li.classList.add("ml-skipped");
      skip.textContent = "Feedback registrato";
      skip.setAttribute("disabled", "true");
    };
    li.append(skip);
    list.append(li);
  });
  container.append(list);
  if (result.citations) {
    const citations = el("section", "", "ml-citations");
    citations.append(el("h2", "Citazioni"), el("pre", result.citations));
    container.append(citations);
  }
}

export function renderSearchMlDashboard(
  root: HTMLElement,
  client: SearchMlClient = new SearchMlClient(),
): void {
  const body = shell(root, "Search ML — ranking spiegato");
  body.append(
    el(
      "p",
      "Espansione query, BM25F/TF-IDF/embedding, fusione RRF, dedup e " +
        "provider weighting da feedback: tutto locale e deterministico.",
    ),
  );
  const input = document.createElement("input");
  input.placeholder = "Query (es. canzone live hd)";
  input.className = "ml-query";
  const button = el("button", "Cerca e riordina");
  const out = el("div", "", "ml-output");
  const run = async (): Promise<void> => {
    const query = input.value.trim();
    if (!query) return;
    out.replaceChildren(el("p", "Ricerca…"));
    const byProvider = await fetchProviderResults(query);
    if (!Object.keys(byProvider).length) {
      out.replaceChildren(
        el("p", "Nessun risultato dal server: avvia una ricerca VTool e riprova."),
      );
      return;
    }
    const result = client.searchLocal(query, byProvider);
    out.replaceChildren();
    renderExpansion(out, result);
    renderRankedSources(out, result, client);
  };
  button.onclick = () => void run();
  input.onkeydown = (event) => {
    if (event.key === "Enter") void run();
  };
  body.append(input, button, out);
}
