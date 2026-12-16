"""Agent loop (v6.5): plan -> act -> observe -> reflect, with budgets.

The "looping" technique modern local agents use, made safe and honest:
only allow-listed deterministic VTool tools run automatically; anything
else (downloads, code execution, file writes) is returned as a proposed
step for the user. Every iteration is logged, token/time budgets stop
runaway loops, and repeated identical actions break the loop.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field

SAFE_TOOLS = {"keywords", "hardware", "tools", "perf", "palette",
              "manifest", "mod_scan", "codegen_prompt"}


@dataclass
class LoopBudget:
    max_steps: int = 8
    max_seconds: float = 120.0
    max_tokens_est: int = 32000


@dataclass
class LoopState:
    goal: str
    steps: list = field(default_factory=list)
    tokens_est: int = 0
    seen: set = field(default_factory=set)


def _est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def plan_steps(goal: str) -> list[dict]:
    """Deterministic planner: route the goal to safe tools first."""
    g = goal.lower()
    steps = []
    if any(w in g for w in ("video", "cerca", "find", "search", "frame")):
        steps.append({"tool": "keywords", "why": "understand the query"})
    if any(w in g for w in ("modello", "model", "vram", "gpu", "qwen",
                            "token")):
        steps.append({"tool": "hardware", "why": "fit model to hardware"})
    if any(w in g for w in ("codice", "code", "script", "programma")):
        steps.append({"tool": "codegen_prompt",
                      "why": "prepare local code generation"})
    if any(w in g for w in ("gioco", "game", "mod", "asset", "fps")):
        steps.append({"tool": "tools", "why": "game toolkit available"})
    if not steps:
        steps.append({"tool": "keywords", "why": "default: analyze goal"})
    steps.append({"tool": "reflect", "why": "summarize + propose next"})
    return steps


def _run_safe(tool: str, goal: str) -> dict:
    if tool == "keywords":
        from .query import analyze_query
        return {"summary": analyze_query(goal).summary()}
    if tool == "hardware":
        from .hardware import HardwareProfile, catalog_for
        return {"catalog": catalog_for(HardwareProfile())}
    if tool == "tools":
        from .all_in_one import list_tools
        return list_tools()
    if tool == "codegen_prompt":
        from .all_in_one import codegen
        return codegen(goal)
    return {"error": f"tool not allow-listed: {tool}"}


def run_loop(goal: str, budget: LoopBudget | None = None,
             runner=None) -> dict:
    budget = budget or LoopBudget()
    state = LoopState(goal=goal)
    started = time.monotonic()
    stopped = "completed"
    for step in plan_steps(goal):
        if len(state.steps) >= budget.max_steps:
            stopped = "step budget"
            break
        if time.monotonic() - started > budget.max_seconds:
            stopped = "time budget"
            break
        if state.tokens_est > budget.max_tokens_est:
            stopped = "token budget"
            break
        tool = step["tool"]
        fingerprint = hashlib.sha256(
            f"{tool}:{goal}".encode()).hexdigest()[:12]
        if fingerprint in state.seen:
            stopped = "repeat detected"
            break
        state.seen.add(fingerprint)
        if tool == "reflect":
            observation = {"proposed_next": [
                "Run the search/download step yourself or approve it",
                "Load a local model for codegen/chat if wanted"]}
        elif tool in SAFE_TOOLS:
            observation = (runner or _run_safe)(tool, goal)
        else:
            observation = {"proposed": tool, "needs_approval": True}
        state.tokens_est += _est_tokens(json.dumps(
            observation, default=str))
        state.steps.append({"tool": tool, "why": step["why"],
                            "observation": observation})
    return {"goal": goal, "steps": state.steps,
            "steps_run": len(state.steps),
            "tokens_est": state.tokens_est, "stopped": stopped,
            "is_measurement": False}
