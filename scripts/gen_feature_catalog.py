#!/usr/bin/env python3
"""Genera docs/FEATURE_CATALOG.md dal catalogo reale (stati onesti)."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vtool.feature_catalog import catalog  # noqa: E402


def main() -> None:
    data = catalog()
    lines = [
        "# VTool 6.5.1.0 — Catalogo funzionalità e impostazioni",
        "",
        f"Totale voci: **{data['total']}** "
        f"({data['feature_count']} funzionalità + "
        f"{data['setting_count']} impostazioni).",
        "",
        "Stati: `implemented` = collegato e testato · `config` = "
        "persistente validato, effetto nel modulo che lo legge · "
        "`planned` = dichiarato, non ancora fatto.",
        "",
        f"Conteggi per stato: {data['by_status']}",
        "",
        f"> {data['honest_note']}",
        "",
        "## Funzionalità",
        "",
    ]
    group = None
    for f in data["features"]:
        if f["group"] != group:
            group = f["group"]
            lines += [f"### {group}", ""]
        lines.append(f"- `{f['status']}` {f['name']}")
    lines += ["", "## Impostazioni (406, cercabili in UI)", ""]
    group = None
    for s in data["settings"]:
        if s["group"] != group:
            group = s["group"]
            lines += [f"### {group}", ""]
        lines.append(f"- `{s['status']}` {s['name']} (`{s['key']}`, {s['type']})")
    out = Path(__file__).resolve().parents[1] / "docs" / "FEATURE_CATALOG.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"{out}: {data['total']} voci {data['by_status']}")


if __name__ == "__main__":
    main()
