"""A/B logging for stable-vs-beta ranking (6.5.1.0).

Until now ``scoring.compare_engines`` could compare the two engines on
one result, but nothing was recorded, so the beta weights could never
be calibrated on real feedback. This module appends one JSON object
per comparison to a JSONL file (local only, no network, no personal
data: query text is stored only as a short hash unless the caller
explicitly opts in) and aggregates win rates / mean deltas, optionally
joined with a user reward (click/download = 1, skip = 0).

Stdlib only, deterministic aggregation, tolerant reader: corrupt or
partial lines are skipped, never fatal.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from vtool.scoring import compare_engines

DEFAULT_LOG = Path(os.environ.get(
    "VTOOL_AB_LOG", Path.home() / ".vtool" / "ab_ranking.jsonl"))


def _query_hash(query: str) -> str:
    return hashlib.blake2b((query or "").encode("utf-8"),
                           digest_size=8).hexdigest()


def log_ab_comparison(stable_breakdown: dict, beta_breakdown: dict,
                      query: str = "", result_id: str = "",
                      reward: float | None = None,
                      path: str | Path | None = None,
                      store_query: bool = False,
                      timestamp: float | None = None) -> dict:
    """Append one A/B record and return it.

    ``reward`` is the observed user feedback for the shown result in
    [0, 1] when known; it can also be attached later by logging the
    same ``result_id`` again with a reward (aggregation keeps the
    latest reward per record line, it does not merge lines).
    """
    comparison = compare_engines(stable_breakdown, beta_breakdown)
    record = {
        "ts": float(timestamp if timestamp is not None else time.time()),
        "query_hash": _query_hash(query),
        "result_id": str(result_id or ""),
        "finale_stable": comparison["finale_stable"],
        "finale_beta": comparison["finale_beta"],
        "delta": comparison["delta"],
        "vincitore": comparison["vincitore"],
        "delta_componenti": comparison["delta_componenti"],
        "reward": (None if reward is None
                   else max(0.0, min(1.0, float(reward)))),
    }
    if store_query:
        record["query"] = query
    target = Path(path) if path else DEFAULT_LOG
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False,
                            sort_keys=True) + "\n")
    return record


def read_ab_log(path: str | Path | None = None) -> list[dict]:
    """Read all valid records; missing file -> [], bad lines skipped."""
    target = Path(path) if path else DEFAULT_LOG
    if not target.exists():
        return []
    records = []
    for line in target.read_text(encoding="utf-8",
                                 errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict) and "delta" in rec:
            records.append(rec)
    return records


def aggregate_ab(records: list[dict] | None = None,
                 path: str | Path | None = None) -> dict:
    """Win rates, mean delta and reward split by winner.

    This is the calibration signal for the beta weights: if beta wins
    on score but rewarded results are mostly stable-wins, the weights
    (not the user) are wrong. Empty log -> zeros with ``n=0``.
    """
    if records is None:
        records = read_ab_log(path)
    n = len(records)
    wins = {"beta": 0, "stable": 0, "pari": 0}
    rewarded = {"beta": [], "stable": [], "pari": []}
    deltas = []
    for rec in records:
        winner = rec.get("vincitore")
        if winner not in wins:
            d = float(rec.get("delta") or 0.0)
            winner = "beta" if d > 0.005 else "stable" if d < -0.005 \
                else "pari"
        wins[winner] += 1
        deltas.append(float(rec.get("delta") or 0.0))
        if rec.get("reward") is not None:
            rewarded[winner].append(float(rec["reward"]))

    def mean(xs):
        return round(sum(xs) / len(xs), 4) if xs else None

    return {
        "n": n,
        "vittorie": wins,
        "win_rate_beta": round(wins["beta"] / n, 4) if n else 0.0,
        "win_rate_stable": round(wins["stable"] / n, 4) if n else 0.0,
        "delta_medio": mean(deltas),
        "reward_medio_per_vincitore": {k: mean(v)
                                       for k, v in rewarded.items()},
        "n_con_reward": sum(len(v) for v in rewarded.values()),
        "interpretazione": (
            "nessun dato A/B registrato" if n == 0 else
            f"beta vince {wins['beta']}/{n}, stabile {wins['stable']}/{n}, "
            f"pari {wins['pari']}/{n}; usa reward_medio_per_vincitore "
            "per tarare i pesi beta sui feedback reali"),
    }


__all__ = ["DEFAULT_LOG", "log_ab_comparison", "read_ab_log",
           "aggregate_ab"]
