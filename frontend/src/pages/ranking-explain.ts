/**
 * Pagina "Explain ranking": laboratorio offline — incolla risultati
 * (titolo | url | provider per riga) o usa l'esempio, e vedi feature,
 * contributi, fusione RRF, cluster duplicati e metriche a confronto
 * tra pura rilevanza e diversificazione MMR.
 */
import {
  advancedRank,
  clusterDocuments,
  expandQuery,
  ndcg,
  type SearchDocument,
} from "../search-ml.js";
import { bar, el, shell } from "./search-dashboard.js";

const EXAMPLE: SearchDocument[] = [
  { title: "Gatto video divertente", url: "https://youtu.be/abc",
    channel: "Pets", platform: "youtube", views: 120000, duration: 240,
    description: "Video di gatti divertenti in alta definizione" },
  { title: "Gatto video divertente HD", url: "https://www.youtube.com/watch?v=abc&utm_source=x",
    channel: "Pets", platform: "youtube", views: 900, duration: 240,
    description: "Stesso video, altra copia" },
  { title: "Canzone live concerto", url: "https://example.com/live",
    channel: "MusicLive", platform: "dailymotion", views: 50000,
    duration: 3600, description: "Concerto live completo" },
  { title: "Ricetta pasta pomodoro", url: "https://example.com/pasta",
    channel: "Cucina", platform: "other", views: 3000, duration: 600,
    description: "Pasta fresca con pomodoro e basilico" },
];

export function parsePastedResults(text: string): SearchDocument[] {
  return text
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const [title = "", url = "", platform = "other", description = ""] =
        line.split("|").map((part) => part.trim());
      return { title, url, platform, description };
    })
    .filter((doc) => doc.title || doc.url);
}

export function renderRankingExplain(root: HTMLElement): void {
  const body = shell(root, "Explain ranking — laboratorio");
  body.append(
    el(
      "p",
      "Ogni score e la somma di contributi nominati: niente scatola " +
        "nera. Confronta rilevanza pura e MMR (diversita) sullo stesso set.",
    ),
  );
  const queryInput = document.createElement("input");
  queryInput.value = "gatto video divertente";
  queryInput.className = "ml-query";
  const area = document.createElement("textarea");
  area.rows = 6;
  area.placeholder = "Titolo | URL | provider | descrizione (una riga per risultato)";
  area.className = "ml-paste";
  const lambdaInput = document.createElement("input");
  lambdaInput.type = "range";
  lambdaInput.min = "0";
  lambdaInput.max = "1";
  lambdaInput.step = "0.05";
  lambdaInput.value = "0.7";
  const lambdaLabel = el("label", `Lambda MMR: ${lambdaInput.value}`);
  lambdaInput.oninput = () => {
    lambdaLabel.textContent = `Lambda MMR: ${lambdaInput.value}`;
  };
  const button = el("button", "Analizza ranking");
  const out = el("div", "", "ml-output");

  button.onclick = () => {
    const query = queryInput.value.trim() || "video";
    const docs = area.value.trim()
      ? parsePastedResults(area.value)
      : EXAMPLE;
    const expansion = expandQuery(query);
    const relevance = advancedRank(query, docs, { dedupe: false });
    const diversified = advancedRank(query, docs, {
      diversify: Number(lambdaInput.value),
    });
    const clusters = clusterDocuments(docs);
    out.replaceChildren();

    const expBox = el("section");
    expBox.append(el("h2", "Termini espansi"));
    for (const term of expansion.terms.slice(0, 10)) {
      expBox.append(bar(`${term.term} (${term.source})`, term.weight));
    }
    out.append(expBox);

    const table = el("section");
    table.append(el("h2", "Contributi per risultato (rilevanza pura)"));
    for (const item of relevance) {
      const card = el("article", "", "ml-card");
      card.append(
        el("h3", `${item.doc.title} — score ${item.score.toFixed(3)}`),
        el("p", item.explain, "ml-explain"),
      );
      for (const [feature, value] of Object.entries(item.features)) {
        if (feature === "bias") continue;
        card.append(bar(feature, value));
      }
      table.append(card);
    }
    out.append(table);

    const compare = el("section");
    compare.append(el("h2", "Rilevanza vs diversificazione MMR"));
    compare.append(
      el("p", `Rilevanza: ${relevance.map((r) => r.doc.title).join(" → ")}`),
      el(
        "p",
        `MMR (lambda ${lambdaInput.value}): ` +
          diversified.map((r) => r.doc.title).join(" → "),
      ),
      el(
        "p",
        `Cluster duplicati: ${clusters
          .filter((c) => c.members.length > 1)
          .map((c) => `[${c.members.join(", ")}]`)
          .join(" ") || "nessuno"}`,
      ),
      el(
        "p",
        "NDCG@10 dell'ordine MMR rispetto agli score di rilevanza: " +
          ndcg(diversified.map((r) => r.score), 10).toFixed(4),
        "ml-meta",
      ),
    );
    out.append(compare);
  };
  body.append(
    el("label", "Query"), queryInput,
    el("label", "Risultati (vuoto = esempio)"), area,
    lambdaLabel, lambdaInput, button, out,
  );
  button.click();
}
