"""CLI di VTool: search, channel, download, web, doctor, stats.

Esempi:
  python -m vtool search "video ep 3"
  python -m vtool search "nome persona" --vision --pick
  python -m vtool channel "nome canale"
  python -m vtool download <url> --quality 720 --subtitles
  python -m vtool web
  python -m vtool doctor
"""
from __future__ import annotations

import argparse
import sys

from . import __version__
from .core import search, rank, find_channel, download, record_feedback
from .rl import ContextualBandit


def _fmt_duration(seconds) -> str:
    if not seconds:
        return "--:--"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _fmt_views(views) -> str:
    if not views:
        return ""
    if views >= 1_000_000:
        return f"{views / 1e6:.1f}M views"
    if views >= 1_000:
        return f"{views / 1e3:.1f}K views"
    return f"{views} views"


def _print_results(results) -> None:
    for i, r in enumerate(results, 1):
        det = ""
        if r.detections:
            labels = sorted({d["label"] for d in r.detections})
            det = f"  👁 {', '.join(labels)}"
        print(f"{i:>2}. [{r.score * 100:5.1f}%] {r.title}")
        print(f"     {r.channel} · {_fmt_duration(r.duration)} · "
              f"{_fmt_views(r.views)} · {r.platform}{det}")
        print(f"     {r.url}")


def cmd_search(args) -> int:
    bandit = ContextualBandit()
    query = " ".join(args.query)
    print(f"🔎 Cerco “{query}” su più siti…")
    results = rank(search(query, limit=args.limit), query, bandit)
    if args.vision:
        from .vision import enrich_results
        print("👁  Analisi visiva OpenCV/YOLOv5 sulle thumbnail…")
        enrich_results(results, max_items=args.vision_items, query=query)
        results = rank(results, query, bandit)
    if args.sort == "views":
        results.sort(key=lambda r: r.views or 0, reverse=True)
    elif args.sort == "recent":
        results.sort(key=lambda r: r.upload_date, reverse=True)
    elif args.sort == "duration":
        results.sort(key=lambda r: r.duration or 0)
    if not results:
        print("Nessun risultato trovato.")
        return 1
    _print_results(results)
    if args.pick:
        choice = input("\nNumero da scaricare (invio per uscire): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(results):
            r = results[int(choice) - 1]
            print(f"⬇  Scarico: {r.title}")
            res = download(r.url, out_dir=args.out, quality=args.quality,
                           subtitles=args.subtitles)
            record_feedback(bandit, r, "download")
            print(f"✅ Salvato in {res['out_dir']}")
    return 0


def cmd_channel(args) -> int:
    name = " ".join(args.name)
    print(f"🔎 Cerco il canale di “{name}”…")
    found = find_channel(name, limit=args.limit)
    best = found["best"]
    if not best:
        print("Canale non trovato.")
        return 1
    print(f"\n📺 Canale più probabile: {best['channel']} "
          f"(match {best['match'] * 100:.0f}%)")
    if best["channel_url"]:
        print(f"   {best['channel_url']}")
    print("\nVideo recenti:")
    _print_results(best["videos"])
    if len(found["channels"]) > 1:
        print("\nAltri canali candidati: "
              + ", ".join(c["channel"] for c in found["channels"][1:6]))
    return 0


def cmd_download(args) -> int:
    bandit = ContextualBandit()

    def hook(d):
        if d.get("status") == "downloading":
            pct = d.get("_percent_str", "").strip()
            print(f"\r⬇  {pct}  {d.get('_speed_str', '')}", end="")
        elif d.get("status") == "finished":
            print("\r✅ Download completato, elaborazione…      ")

    res = download(args.url, out_dir=args.out, quality=args.quality,
                   audio_only=args.audio, subtitles=args.subtitles,
                   playlist_limit=args.playlist_limit, progress_hook=hook)
    print(f"✅ {res['title'] or args.url} → {res['out_dir']}")
    return 0


def cmd_web(args) -> int:
    from .web import serve
    serve(port=args.port, out_dir=args.out, use_vision=args.vision)
    return 0


def cmd_doctor(args) -> int:
    print(f"VTool {__version__} — diagnostica")
    try:
        import yt_dlp
        print(f"  yt-dlp      ✅ {yt_dlp.version.__version__}")
    except ImportError:
        print("  yt-dlp      ❌ manca: pip install yt-dlp")
    from .vision import available
    vis = available()
    print(f"  OpenCV      {'✅' if vis['opencv'] else '— opzionale: pip install opencv-python'}")
    print(f"  torch/YOLOv5{'✅' if vis['yolov5'] else ' — opzionale: pip install torch'}")
    stats = ContextualBandit().stats()
    print(f"  Agente RL   {stats['stati_appresi']} contesti, "
          f"{stats['feedback_totali']} feedback, "
          f"reward media {stats['reward_media']}, "
          f"epsilon {stats['epsilon']}, replay {stats['replay_buffer']}")
    for item in stats["contesti_preferiti"]:
        print(f"              ♥ {item['contesto']} (Q={item['q']})")
    print("\nNota: scarica solo contenuti di cui hai i diritti o con "
          "licenza libera.")
    return 0


def cmd_stats(args) -> int:
    import json
    stats = ContextualBandit().stats()
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0
    print("🧠 Agente RL VTool")
    print(f"  Contesti appresi : {stats['stati_appresi']}")
    print(f"  Feedback totali  : {stats['feedback_totali']} "
          f"(reward media {stats['reward_media']})")
    print(f"  Esplorazione ε   : {stats['epsilon']}")
    print(f"  Experience replay: {stats['replay_buffer']} esperienze")
    print(f"  Eventi           : {stats['eventi'] or 'nessuno'}")
    print("  Pesi feature     : " + ", ".join(
        f"{k}={v:+.3f}" for k, v in stats["pesi_feature"].items()))
    if stats["preferenze_piattaforma"]:
        print("  Piattaforme      : " + ", ".join(
            f"{k} {v:+.3f}" for k, v in
            stats["preferenze_piattaforma"].items()))
    for item in stats["contesti_preferiti"]:
        print(f"  ♥ {item['contesto']} (Q={item['q']})")
    for item in stats["contesti_evitati"]:
        print(f"  ✖ {item['contesto']} (Q={item['q']})")
    return 0


def main(argv=None) -> int:
    # Console Windows (cp1252) non gestisce emoji/simboli: forza UTF-8.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    parser = argparse.ArgumentParser(
        prog="vtool",
        description="Ricerca e download video intelligente: nome di una "
                    "persona/canale o parole chiave, ranking AI con RL, "
                    "visione OpenCV/YOLOv5 opzionale.")
    parser.add_argument("--version", action="version",
                        version=f"VTool {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("search", help="cerca persona/canale/parole chiave")
    p.add_argument("query", nargs="+")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--vision", action="store_true",
                   help="analisi thumbnail OpenCV/YOLOv5")
    p.add_argument("--vision-items", type=int, default=10,
                   help="quanti risultati analizzare visivamente")
    p.add_argument("--sort", default="ai",
                   choices=["ai", "views", "recent", "duration"],
                   help="ordinamento risultati")
    p.add_argument("--pick", action="store_true",
                   help="scegli interattivamente cosa scaricare")
    p.add_argument("--quality", default="best",
                   choices=["best", "1080", "720", "480", "360"])
    p.add_argument("--subtitles", action="store_true")
    p.add_argument("--out", default="downloads")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("channel", help="trova canale e video di una persona")
    p.add_argument("name", nargs="+")
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(func=cmd_channel)

    p = sub.add_parser("download", help="scarica da URL (qualsiasi sito yt-dlp)")
    p.add_argument("url")
    p.add_argument("--quality", default="best",
                   choices=["best", "1080", "720", "480", "360"])
    p.add_argument("--audio", action="store_true", help="solo audio MP3")
    p.add_argument("--subtitles", action="store_true")
    p.add_argument("--playlist-limit", type=int, default=None,
                   help="scarica fino a N video di playlist/canale")
    p.add_argument("--out", default="downloads")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("web", help="interfaccia web locale")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--vision", action="store_true")
    p.add_argument("--out", default="downloads")
    p.set_defaults(func=cmd_web)

    p = sub.add_parser("doctor", help="diagnostica dipendenze e agente RL")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser("stats", help="statistiche agente RL")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_stats)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except RuntimeError as exc:
        print(f"Errore: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
