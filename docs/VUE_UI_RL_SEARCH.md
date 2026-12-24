# Vue UI · Extended Search · Advanced RL (6.5.1.0 wave 2)

## Vue 3 + Vite UI
- Source: `frontend/src-vue/` (`App.vue`, `api.ts`, `style.css`), config
  `frontend/vite.config.ts` (base `/app/`, output `frontend/dist-app/`,
  dev proxy `/api -> 127.0.0.1:8765`).
- The production build is committed in `frontend/dist-app/` so the UI works
  from a plain clone/zip; the Python server serves it at **`/app`**
  (path-traversal guarded, CSP allows same-origin scripts/styles).
  The classic inline UI remains at `/` for compatibility.
- Views: **Ricerca** (hero search, history, deep toggle, live search-plan
  panel with weighted variants + provider fan-out, result cards with score
  breakdown bars, platform/sort filters, 👍👎★ feedback, download with a
  rights confirmation), **Immagini**, **AI · RL** dashboard (Hedge weights,
  disagreement, UCB, replay size, learned events), **Impostazioni**
  (real `/api/settings` round-trip).
- Deep links: `/app/?q=<query>` pre-fills + loads the plan,
  `&run=1` also searches, `&view=ai|images|settings` opens a tab.
- Rebuild: `npm --prefix frontend install && npm --prefix frontend run build:vue`.
  The typed TypeScript client in `frontend/src/` is unchanged (`dist/`).

## Extended search (`vtool/advanced_search.py`)
- `expand_query_variants(query)` — exact/phrase/intitle + synonym &
  IT↔EN translation expansions from `query.analyze_query` + intent suffix,
  each weighted and deduplicated.
- `provider_fanout(query, providers, budget=96)` — intent-filtered provider
  weights → per-provider result limits (largest-remainder rounding).
- `extended_search_plan(...)` — the full explainable plan returned by
  `GET /api/search/plan`, embedded in `GET /api/search` as `search_plan`,
  and printed by `vtool search-plan "..."`.
- `rerank_results(results, query)` — canonical-URL + fuzzy-title dedup,
  relevance = 0.78·engine score + 0.22·query/title overlap, **MMR**
  (λ=0.72) diversity over title similarity + same-channel penalty, soft
  provider cap (demote, never hide). Each item gains a `rerank` explain
  block; `/api/search` returns aggregate `rerank` metadata.

## Advanced RL ensemble (`vtool/rl_orchestrator.py`)
Members: contextual bandit (`rl.py`), DQN and PPO (`drl.py`, tabular
fallback without NumPy — labelled as such). Combination:
- **Hedge / multiplicative weights**: `wᵢ ← wᵢ·exp(−η·(voteᵢ−r)²)` per feedback.
- **Disagreement shrink**: bonus divided by `sqrt(1+π·var/8)` (probit approx).
- **UCB exploration**: `c·sqrt(ln(t+2)/(visits+1))` per feature bucket.
- **Prioritised replay**: capacity-bounded, priority ∝ |reward|,
  sampling ∝ priority^0.6 with importance-sampling weights.
- Reward shaping reuses `rl.shaped_reward`; feedback propagates to every
  member that learns. Meta-state (weights/counts) serialises via
  `to_dict`/`from_dict`; member state stays in the members' profile files.
- API: `GET /api/rl/advanced` (weights, effective members, disagreement,
  UCB, replay, per-member stats), `POST /api/rl/feedback`
  `{features, event, state?}` → reward + updated weights.
  The Vue UI's 👍👎★ buttons use this endpoint; legacy `/api/feedback`
  is unchanged.

## Honest limits
Ranking-feedback learning over result features — not a general AI and not
person identification. Vision stays generic objects/scene/face-presence.
Download only content you have rights to; no DRM/paywall bypass.
