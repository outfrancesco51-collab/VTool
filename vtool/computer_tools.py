"""Strumenti computer/giochi di VTool (stdlib, sola lettura di default).

Info sistema, dischi, processi top (psutil se presente, altrimenti
/proc su Linux), libreria giochi Steam/Epic/GOG (scan cartelle note),
piano backup salvataggi, benchmark CPU/memoria rapido e onesto.
Nessuna cancellazione, nessun processo terminato.
"""
from __future__ import annotations

import hashlib
import os
import platform
import shutil
import time
from pathlib import Path


def system_info() -> dict:
    info = {"os": platform.system(), "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "home": str(Path.home())}
    try:
        info["loadavg"] = list(os.getloadavg())
    except (OSError, AttributeError):
        pass
    mem = Path("/proc/meminfo")
    if mem.exists():
        vals = {}
        for line in mem.read_text().splitlines()[:3]:
            k, _, v = line.partition(":")
            vals[k] = int(v.split()[0]) * 1024
        info["ram_total_bytes"] = vals.get("MemTotal")
        info["ram_available_bytes"] = vals.get("MemAvailable")
    for name in ("nvidia-smi", "ffmpeg", "ffprobe", "yt-dlp", "git",
                 "strata", "opencode", "ollama", "piper"):
        info.setdefault("tools", {})[name] = shutil.which(name)
    return info


def disk_info(paths=None) -> list[dict]:
    out = []
    for p in paths or [str(Path.home()), "."]:
        try:
            u = shutil.disk_usage(p)
            out.append({"path": p, "total": u.total, "used": u.used,
                        "free": u.free,
                        "used_pct": round(100 * u.used / max(1, u.total), 1)})
        except OSError as exc:
            out.append({"path": p, "error": str(exc)})
    return out


def top_processes(limit: int = 10) -> dict:
    try:
        import psutil
        procs = sorted(
            ({"pid": p.pid, "name": p.info.get("name"),
              "cpu_pct": p.info.get("cpu_percent"),
              "mem_pct": round(p.info.get("memory_percent") or 0, 2)}
             for p in psutil.process_iter(
                 ["name", "cpu_percent", "memory_percent"])),
            key=lambda x: x["mem_pct"], reverse=True)[:limit]
        return {"ok": True, "source": "psutil", "processes": procs}
    except Exception:
        pass
    procs = []
    for d in Path("/proc").glob("[0-9]*"):
        try:
            name = (d / "comm").read_text().strip()
            status = (d / "status").read_text()
            rss = next((int(l.split()[1]) * 1024 for l in
                        status.splitlines() if l.startswith("VmRSS")), 0)
            procs.append({"pid": int(d.name), "name": name, "rss": rss})
        except (OSError, ValueError, StopIteration):
            continue
    procs.sort(key=lambda x: x["rss"], reverse=True)
    return {"ok": bool(procs), "source": "/proc",
            "processes": procs[:limit]}


_GAME_DIRS = [
    "~/.steam/steam/steamapps/common",
    "~/.local/share/Steam/steamapps/common",
    "~/Library/Application Support/Steam/steamapps/common",
    "C:/Program Files (x86)/Steam/steamapps/common",
    "C:/Program Files/Epic Games", "~/Games", "~/GOG Games"]


def scan_game_library(extra_dirs=None) -> dict:
    games = []
    for raw in list(_GAME_DIRS) + list(extra_dirs or []):
        base = Path(raw).expanduser()
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if child.is_dir():
                    games.append({"name": child.name, "path": str(child),
                                  "library": str(base)})
    return {"ok": True, "games": games, "count": len(games),
            "note": "scan sola lettura delle librerie note"}


def save_backup_plan(paths, dest: str = "~/vtool-backups") -> dict:
    """Piano backup (hash+dimensione) senza copiare nulla."""
    items, total = [], 0
    for raw in paths:
        p = Path(raw).expanduser()
        if p.is_file():
            data = p.read_bytes(); total += len(data)
            items.append({"path": str(p), "bytes": len(data),
                          "sha256": hashlib.sha256(data).hexdigest()})
        elif p.is_dir():
            size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            total += size
            items.append({"path": str(p), "bytes": size, "dir": True})
        else:
            items.append({"path": str(p), "error": "non trovato"})
    return {"dest": str(Path(dest).expanduser()), "items": items,
            "total_bytes": total, "dry_run": True}


def quick_benchmark(rounds: int = 3) -> dict:
    """Micro-benchmark CPU/hash onesto (non e' un benchmark GPU)."""
    data = b"vtool" * 65536
    times = []
    for _ in range(max(1, rounds)):
        t0 = time.perf_counter()
        for _ in range(50):
            hashlib.sha256(data).hexdigest()
        times.append(time.perf_counter() - t0)
    best = min(times)
    return {"sha256_mb_s": round(50 * len(data) / best / 1e6, 1),
            "rounds": rounds, "note": "solo CPU/hash, niente GPU"}


__all__ = ["system_info", "disk_info", "top_processes",
           "scan_game_library", "save_backup_plan", "quick_benchmark"]
