/**
 * Dual-stack ranking client: ensemble RL + ML ranker + Deep RL.
 * Both stacks remain active — ML does not replace RL.
 */

export interface DualStackScores {
  rl_ensemble: number;
  ml_ranker: number;
  deep_rl: number;
  fused: number;
}

export interface RankedItem {
  [key: string]: unknown;
  score?: number;
  dual_stack?: DualStackScores;
}

export class DualStackClient {
  constructor(private baseUrl = "http://127.0.0.1:8765") {
    this.baseUrl = baseUrl.replace(/\/$/, "");
  }

  async rank(items: RankedItem[], maxResults = 200): Promise<RankedItem[]> {
    const res = await fetch(`${this.baseUrl}/api/v2/rank/dual-stack`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ items, max_results: maxResults }),
    });
    if (!res.ok) throw new Error(`dual-stack rank failed: ${res.status}`);
    const data = await res.json();
    return (data.items ?? data) as RankedItem[];
  }
}

export default DualStackClient;
