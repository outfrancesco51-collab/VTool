/**
 * Pagina "Provider": stato dei provider di ricerca AI, pesi appresi
 * dal bandit (Beta+UCB), routing consigliato per una query e reset
 * del feedback locale. Le chiavi API restano solo sul server.
 */
import {
  AI_PROVIDERS,
  SearchMlClient,
} from "../search-ml-client.js";
import { expandQuery } from "../search-ml.js";
import { bar, el, shell } from "./search-dashboard.js";

export function renderProviders(
  root: HTMLElement,
  client: SearchMlClient = new SearchMlClient(),
): void {
  const body = shell(root, "Provider di ricerca");
  body.append(
    el(
      "p",
      "I pesi derivano dai tuoi click/skip (posterior Beta + bonus di " +
        "esplorazione UCB): i provider mai provati vengono esplorati, " +
        "quelli lenti o in errore vengono penalizzati.",
    ),
  );

  const statusBox = el("section", "", "ml-provider-status");
  statusBox.append(el("h2", "Stato sul server"), el("p", "Verifica…"));
  body.append(statusBox);
  void client.providerStatus().then((status) => {
    statusBox.replaceChildren(el("h2", "Stato sul server"));
    if (!status) {
      statusBox.append(
        el("p", "Endpoint non disponibile: vale il fallback locale (RAG)."),
      );
      return;
    }
    const list = el("ul");
    for (const provider of AI_PROVIDERS) {
      const configured = status[provider];
      list.append(
        el(
          "li",
          `${provider}: ${configured ? "configurato" : "non configurato"}`,
        ),
      );
    }
    statusBox.append(list);
  });

  const weightsBox = el("section", "", "ml-provider-weights");
  const drawWeights = (): void => {
    weightsBox.replaceChildren(el("h2", "Pesi appresi (feedback locale)"));
    const weights = client.store.providerWeights();
    for (const provider of client.store.providerRanking()) {
      weightsBox.append(bar(provider, weights[provider] ?? 0));
      const stats = client.store.weighter.stats.get(provider);
      if (stats && stats.pulls) {
        weightsBox.append(
          el(
            "p",
            `${provider}: ${stats.pulls} feedback, reward medio ` +
              `${(stats.rewardSum / stats.pulls).toFixed(2)}, ` +
              `${stats.errors} errori`,
            "ml-meta",
          ),
        );
      }
    }
  };
  drawWeights();
  body.append(weightsBox);

  const routingBox = el("section", "", "ml-routing");
  routingBox.append(el("h2", "Routing per query"));
  const input = document.createElement("input");
  input.placeholder = "Prova una query (es. notizie calcio oggi)";
  const out = el("div");
  const button = el("button", "Calcola routing");
  button.onclick = () => {
    const query = input.value.trim();
    if (!query) return;
    const expansion = expandQuery(query);
    const intent = Object.entries(expansion.intent)
      .filter(([, active]) => active)
      .map(([name]) => name);
    out.replaceChildren(
      el("p", `Intento: ${intent.join(", ") || "generico"}`),
      el(
        "p",
        `Ordine consigliato: ${client.store.providerRanking().join(" → ")}`,
      ),
      el(
        "p",
        `Varianti: ${expansion.variants.map((v) => `[${v.kind}] ${v.text}`).join(" · ")}`,
      ),
    );
  };
  routingBox.append(input, button, out);
  body.append(routingBox);

  const reset = el("button", "Azzera feedback provider");
  reset.onclick = () => {
    for (const provider of AI_PROVIDERS) {
      client.store.weighter.stats.delete(provider);
    }
    client.store.weighter.totalPulls = 0;
    client.store.recordFeedback("local_rag", "impression");
    drawWeights();
    reset.textContent = "Feedback azzerato";
  };
  body.append(reset);
}
