"""CLI di VTool: search, channel, download, web, doctor, stats,
profiles, export-rl, import-rl, train, scene, preview.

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
from .core import (search, rank, find_channel, download, record_feedback,
                   explain_score)
from .rl import (ContextualBandit, list_profiles, create_profile,
                 delete_profile, set_active_profile, get_active_profile)


def _settings(args=None):
    from .settings import load_settings
    return load_settings()


def _bandit(args):
    """Agente secondo settings/CLI: rl tabulare, drl (DQN) o ppo."""
    profile = getattr(args, "profile", None)
    engine = getattr(args, "engine", None) or _settings().rl_engine
    if engine in ("drl", "ppo"):
        from .drl import make_agent
        return make_agent(engine, profile=profile or "default")
    return ContextualBandit(profile=profile) if profile else ContextualBandit()


def _sites(args):
    raw = getattr(args, "sites", None)
    if raw:
        return [s.strip() for s in raw.split(",") if s.strip()]
    return _settings().providers


def _scoring(args):
    return getattr(args, "scoring", None) or _settings().scoring_engine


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


def cmd_keywords(args) -> int:
    """Solo analisi parole chiave: entita, intenti, varianti, piano."""
    from .query import analyze_query, build_search_plan
    query = " ".join(args.query)
    analysis = analyze_query(query, max_variants=args.max_variants)
    print("🔑 Analisi parole chiave avanzata")
    print(analysis.summary())
    print("Piano di ricerca approfondita:")
    for search_pass in build_search_plan(analysis,
                                         max_variants=args.max_variants):
        queries = ", ".join(v.text for v in search_pass.queries)
        print(f"  pass {search_pass.number} {search_pass.name} "
              f"(peso {search_pass.weight}): "
              f"{queries or 'query correlate dai risultati'}")
    return 0


def cmd_search(args) -> int:
    bandit = _bandit(args)
    query = " ".join(args.query)
    from .query import analyze_query
    settings = _settings()
    deep = settings.deep_search if args.deep is None else args.deep
    analysis = analyze_query(query, max_variants=settings.max_variants)
    if args.explain_query:
        print("🔑 Analisi parole chiave:")
        print(analysis.summary())
        print()
    print(f"🔎 Cerco “{query}” su più siti"
          f"{' (ricerca approfondita multi-pass)' if deep else ''}…")
    results = rank(search(query, limit=args.limit, sites=_sites(args),
                          deep=deep, max_variants=settings.max_variants,
                          analysis=analysis),
                   query, bandit, engine=_scoring(args))
    if args.vision:
        from .vision import enrich_results
        print("👁  Analisi visiva OpenCV/YOLOv5 sulle thumbnail…")
        enrich_results(results, max_items=args.vision_items, query=query)
        results = rank(results, query, bandit, engine=_scoring(args))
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
    if args.explain:
        print("\n🧮 Scomposizione matematica dello score:")
        for i, r in enumerate(results, 1):
            print(f"{i:>2}. {explain_score(r)}")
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
    bandit = _bandit(args)

    def hook(d):
        if d.get("status") == "downloading":
            pct = d.get("_percent_str", "").strip()
            print(f"\r⬇  {pct}  {d.get('_speed_str', '')}", end="")
        elif d.get("status") == "finished":
            print("\r✅ Download completato, elaborazione…      ")

    settings = _settings()
    allow_8k = settings.beta_8k or getattr(args, "beta_8k", False)
    try:
        res = download(args.url, out_dir=args.out, quality=args.quality,
                       audio_only=args.audio, subtitles=args.subtitles,
                       playlist_limit=args.playlist_limit,
                       progress_hook=hook, allow_8k=allow_8k,
                       verify=allow_8k)
    except ValueError as exc:
        print(f"❌ {exc}")
        return 2
    print(f"✅ {res['title'] or args.url} → {res['out_dir']}")
    ver = res.get("verification")
    if ver:
        print(f"🔎 Verifica OpenCV: {ver.get('badge', '')} "
              f"{ver.get('width', '?')}x{ver.get('height', '?')} "
              f"{ver.get('note', '')}")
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
    agent = _bandit(args)
    stats = agent.stats()
    print(f"  Motore AI   {type(agent).__name__} "
          f"({getattr(agent, 'engine', 'rl')})")
    if getattr(agent, "fallback_reason", ""):
        print(f"              ⚠ fallback: {agent.fallback_reason}")
    print(f"  Statistiche {stats}")
    settings = _settings()
    print(f"  Settings    scoring={settings.scoring_engine} "
          f"engine={settings.rl_engine} beta_8k={settings.beta_8k} "
          f"preview={settings.inline_preview}")
    print(f"  Provider    {', '.join(settings.providers)}")
    print("\nNota: scarica solo contenuti di cui hai i diritti o con "
          "licenza libera.")
    return 0


def cmd_stats(args) -> int:
    import json
    stats = _bandit(args).stats()
    if args.json:
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return 0
    print("🧠 Agente AI VTool")
    if "stati_appresi" not in stats:
        import json as _j
        print(_j.dumps(stats, ensure_ascii=False, indent=2))
        return 0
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


def cmd_profiles(args) -> int:
    if args.action == "list":
        for prof in list_profiles():
            mark = "▶" if prof["active"] else " "
            print(f"{mark} {prof['name']:<20} feedback {prof['feedback']}")
    elif args.action == "create":
        name = create_profile(args.name)
        print(f"✅ Profilo '{name}' creato e attivo")
    elif args.action == "use":
        name = set_active_profile(args.name)
        ContextualBandit(profile=name).save()
        print(f"▶ Profilo attivo: {name}")
    elif args.action == "delete":
        ok = delete_profile(args.name)
        print("🗑 Profilo eliminato" if ok else
              "Impossibile eliminare (default o inesistente)")
        return 0 if ok else 1
    return 0


def cmd_export_rl(args) -> int:
    bandit = _bandit(args)
    dest = args.path or f"vtool-rl-{bandit.profile}.json"
    info = bandit.export_state(dest)
    print(f"⬇ Stato RL esportato: {info['path']}")
    print(f"   profilo {info['profile']} · {info['states']} contesti · "
          f"{info['feedback']} feedback · replay {info['replay']}")
    print(f"   checksum SHA-256 {info['checksum'][:16]}…")
    return 0


def cmd_import_rl(args) -> int:
    bandit = _bandit(args)
    try:
        info = bandit.import_state(args.path, merge=args.merge)
    except (OSError, ValueError) as exc:
        print(f"❌ Import fallito: {exc}")
        return 1
    print(f"⬆ Stato RL importato nel profilo {info['profile']} "
          f"({'fusione' if info['merged'] else 'sostituzione'}): "
          f"{info['states']} contesti, {info['feedback']} feedback")
    return 0


_TRAIN_KEYS = {
    "l": "like", "d": "dislike", "f": "favorite", "p": "perfect",
    "m": "more_like_this", "t": "too_long", "b": "block_channel",
    "s": "skip", "o": "open",
}


def cmd_train(args) -> int:
    """Sessione di addestramento interattiva in tempo reale."""
    bandit = _bandit(args)
    if args.intensity:
        bandit.set_intensity(args.intensity)
    query = " ".join(args.query)
    print(f"🎓 Training RL profilo '{bandit.profile}' "
          f"(intensità {bandit.intensity}x) su “{query}”")
    print("Tasti: [l]👍 [d]👎 [f]⭐ [p]🎯 [m]⚡ più così "
          "[t]🐌 troppo lungo [b]🚫 blocca canale [s] salta [q] esci")
    results = rank(search(query, limit=args.limit, sites=_sites(args)),
                   query, bandit, engine=_scoring(args))
    if args.vision:
        from .vision import enrich_results
        enrich_results(results, query=query)
        results = rank(results, query, bandit)
    trained = 0
    for i, r in enumerate(results, 1):
        print(f"\n{i}/{len(results)} [{r.score * 100:.0f}%] {r.title}")
        print(f"   {r.channel} · {_fmt_duration(r.duration)} · {r.url}")
        if r.scene.get("description"):
            print(f"   🎬 {r.scene['description']}")
        try:
            key = input("   feedback> ").strip().lower()[:1]
        except EOFError:
            break
        if key == "q":
            break
        event = _TRAIN_KEYS.get(key)
        if event:
            q = record_feedback(bandit, r, event)
            trained += 1
            print(f"   → {event}: Q contesto ora {q:+.2f} "
                  f"(feedback totali {bandit.total_feedback})")
    print(f"\n🎓 Sessione finita: {trained} feedback, "
          f"reward media {bandit.stats()['reward_media']}")
    return 0


def cmd_scene(args) -> int:
    import json
    from .vision import analyze_scene_source
    out = analyze_scene_source(args.source, query=args.query or "",
                               privacy_blur=args.blur_faces)
    if args.json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0 if not out.get("error") else 1
    if out.get("error"):
        print(f"❌ {out['error']}")
        return 1
    print(f"🎬 Scena: {out.get('description', '')}")
    print(f"   volti presenti: {out.get('face_count', 0)} "
          f"(solo presenza, nessuna identificazione)")
    for d in out.get("context_objects", [])[:8]:
        print(f"   · {d['label']} {d['confidence']:.0%}")
    print(f"   segnale scena: {out.get('signal', 0)}")
    return 0


def cmd_preview(args) -> int:
    """Apre l'anteprima: URL diretto o primo risultato della query."""
    import webbrowser
    target = args.target
    if not target.startswith(("http://", "https://")):
        results = rank(search(target, limit=5), target, _bandit(args))
        if not results:
            print("Nessun risultato da anteprimere.")
            return 1
        r = results[0]
        print(f"▶ {r.title}\n   {r.url}")
        target = r.embed_url or r.preview_url or r.url
    webbrowser.open(target)
    print(f"Anteprima aperta nel browser: {target}")
    return 0


def cmd_images(args) -> int:
    """Ricerca immagini per persona/soggetto con RL + pixel OpenCV."""
    from .images import search_images, rank_images, download_image
    query = " ".join(args.query)
    from .query import analyze_query
    analysis = analyze_query(query)
    print(f"🖼  Cerco immagini di “{query}” su Wikimedia Commons/Openverse…")
    if analysis.entities or analysis.synonyms:
        print("🔑 " + analysis.summary().replace("\n", "\n   "))
    sources = ([s.strip() for s in args.sources.split(",")]
               if args.sources else None)
    images, errors = search_images(query, sources=sources,
                                   limit=args.limit)
    for site, err in errors.items():
        print(f"   ⚠ {site}: {err}")
    if not images:
        print("Nessuna immagine trovata.")
        return 1
    bandit = _bandit(args)
    predict = (bandit.predict_features
               if hasattr(bandit, "predict_features") else None)
    images = rank_images(images, query, agent_predict=predict)
    for i, img in enumerate(images, 1):
        px = img.pixel or {}
        extra = ""
        if px.get("faces"):
            extra += f" · 👤 {px['faces']} volto/i (presenza)"
        if px.get("sharpness") is not None:
            extra += f" · nitidezza {px['sharpness']:.0f}"
        print(f"{i:>2}. [{img.score * 100:5.1f}%] {img.title}")
        print(f"     {img.source} · {img.width or '?'}x{img.height or '?'}"
              f" · {img.license}{extra}")
        print(f"     {img.url}")
    if args.pick:
        choice = input("\nNumero da scaricare (invio per uscire): ").strip()
        if choice.isdigit() and 1 <= int(choice) <= len(images):
            path = download_image(images[int(choice) - 1], args.out)
            print(f"✅ Salvata in {path}")
    return 0


def cmd_settings(args) -> int:
    import json as _json
    from .settings import load_settings, update_settings
    if args.action == "show":
        print(_json.dumps(load_settings().to_dict(),
                          ensure_ascii=False, indent=2))
        return 0
    patch = {}
    for item in args.pairs:
        if "=" not in item:
            print(f"❌ Formato atteso chiave=valore: {item}")
            return 2
        key, value = item.split("=", 1)
        low = value.lower()
        if low in ("true", "on", "si", "sì"):
            value = True
        elif low in ("false", "off", "no"):
            value = False
        elif key == "providers":
            value = [s.strip() for s in value.split(",") if s.strip()]
        else:
            try:
                value = float(value) if "." in value else int(value)
            except ValueError:
                pass
        patch[key] = value
    updated = update_settings(patch)
    print("⚙ Impostazioni aggiornate:")
    print(_json.dumps(updated.to_dict(), ensure_ascii=False, indent=2))
    return 0


def cmd_llm(args) -> int:
    import json as _json
    from .settings import load_settings
    from .unsloth_module_service import (QwenServiceConfig,
                                         UnslothQwenService)
    cfg = QwenServiceConfig.from_settings(load_settings().to_dict())
    svc = UnslothQwenService(cfg)
    if args.action == "plan":
        print(_json.dumps(svc.plan().to_dict(), ensure_ascii=False, indent=2))
    elif args.action == "status":
        print(_json.dumps(svc.status(), ensure_ascii=False, indent=2))
    else:
        result = svc.generate(" ".join(args.prompt))
        print(result["text"] if isinstance(result, dict) else result)
    return 0


def cmd_qwen(args) -> int:
    import json as _json
    from .qwen_multimodal import QwenMultimodalService, catalog
    if args.action == "catalog":
        print(_json.dumps(catalog(), ensure_ascii=False, indent=2))
        return 0
    svc = QwenMultimodalService()
    if args.action == "status":
        print(_json.dumps(svc.status(), ensure_ascii=False, indent=2))
    else:
        print(_json.dumps(svc.plan(args.kind).to_dict(),
                          ensure_ascii=False, indent=2))
    return 0


def cmd_lens(args) -> int:
    import json as _json
    from .lens import analyze_image, search_by_image
    if args.action == "search":
        print(_json.dumps(search_by_image(args.path), ensure_ascii=False,
                          indent=2, default=str))
    else:
        print(_json.dumps(analyze_image(args.path, ocr=True),
                          ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_frame(args) -> int:
    import json as _json
    from .frame_search import search_from_frame
    print(_json.dumps(search_from_frame(args.path), ensure_ascii=False,
                      indent=2, default=str))
    return 0


def cmd_vision_model(args) -> int:
    import json as _json
    from .vision_models import catalog_dict
    print(_json.dumps(catalog_dict(args.vram), ensure_ascii=False, indent=2))
    return 0


def cmd_ml(args) -> int:
    import json as _json
    from .ml_ranker import train_ranker, torch_available
    if args.action=="status":
        print(_json.dumps({"torch":torch_available(),"model":"~/.vtool/ranker.pt"})); return 0
    examples=[_json.loads(l) for l in open(args.path,encoding="utf-8") if l.strip()]
    print(_json.dumps(train_ranker(examples,args.out),ensure_ascii=False,indent=2)); return 0


def cmd_allinone(args) -> int:
    import json as _json
    from .all_in_one import list_tools, asset_manifest, mod_scan, perf_math
    if args.action == "tools":
        out = list_tools()
    elif args.action == "manifest":
        out = asset_manifest(args.path)
    elif args.action == "mod-scan":
        out = mod_scan(args.path)
    else:
        out = perf_math(args.fps)
    print(_json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_codegen(args) -> int:
    import json as _json
    from .all_in_one import codegen
    print(_json.dumps(codegen(" ".join(args.task), args.language),
                      ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_agent_loop(args) -> int:
    import json as _json
    from .agent_loop import LoopBudget, run_loop
    print(_json.dumps(run_loop(" ".join(args.goal),
                                LoopBudget(max_steps=args.max_steps)),
                      ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_hardware(args) -> int:
    import json as _json
    from .hardware import HardwareProfile, catalog_for, plan_model
    hw = HardwareProfile(vram_gb=args.vram, ram_gb=args.ram)
    out = plan_model(args.params, hw, context=args.context) \
        if args.params else {"catalog": catalog_for(hw)}
    print(_json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0


def cmd_search_plan(args) -> int:
    import json as _json
    from .advanced_search import extended_search_plan
    print(_json.dumps(extended_search_plan(" ".join(args.query)),
                      ensure_ascii=False, indent=2))
    return 0


def cmd_anim(args) -> int:
    import json as _json
    from .animation import (APPS, PaletteRL, export_palette, find_color,
                            hex_to_rgb, import_palette, palette_from_image,
                            parse_color_request, project_bundle,
                            timing_plan)
    if args.action == "apps":
        out = {"apps": APPS}
    elif args.action == "palette-frame":
        out = palette_from_image(args.path, colors=args.colors)
        if out.get("ok") and args.out:
            out["export"] = export_palette(out["palette"], args.out)
    elif args.action == "palette-import":
        out = import_palette(args.path)
    elif args.action == "color":
        out = find_color(" ".join(args.request), base_hex=args.base or None)
    elif args.action == "color-feedback":
        rl = PaletteRL()
        target = parse_color_request(" ".join(args.request))
        base = hex_to_rgb(args.base)
        proposal = rl.propose(base, target, explore=False)
        out = rl.feedback(base, proposal, args.answer, target)
    elif args.action == "bundle":
        colors = import_palette(args.path).get("colors", []) if args.path else []
        out = project_bundle(args.app, args.out or "vtool-anim-bundle.zip",
                             colors, frames=args.frames, fps=args.fps)
    else:  # timing
        out = timing_plan(args.frames, fps=args.fps)
    print(_json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if out.get("ok", True) else 1

def cmd_tts(args) -> int:
    import json as _json
    from .tts import TTSConfig, backend_status, speech_plan, synthesize
    cfg = TTSConfig.from_settings(_settings())
    if args.backend:
        cfg.backend = args.backend
    if args.action == "status":
        out = backend_status(cfg)
    elif args.action == "plan":
        out = speech_plan(" ".join(args.text), cfg)
    else:
        out = synthesize(" ".join(args.text), args.out or None, cfg)
    print(_json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if out.get("ok", True) else 1


def cmd_tools(args) -> int:
    import json as _json
    from pathlib import Path as _P
    from . import tools_extra as tx
    if args.action == "subtitles":
        text = _P(args.path).read_text(encoding="utf-8", errors="replace")
        out = tx.convert_subtitles(text, args.format, args.shift_ms)
        if args.out and out["ok"]:
            _P(args.out).write_text(out["content"], encoding="utf-8")
            out = {k: v for k, v in out.items() if k != "content"}
            out["path"] = args.out
    elif args.action == "transcript":
        out = {"text": tx.clean_transcript(
            _P(args.path).read_text(encoding="utf-8", errors="replace"))}
    elif args.action == "chapters":
        out = {"chapters": tx.chapters_from_description(
            _P(args.path).read_text(encoding="utf-8", errors="replace"))}
    elif args.action == "dedupe":
        out = {"urls": tx.dedupe_urls(args.text)}
    elif args.action == "duplicates":
        out = tx.find_duplicates(args.path or ".")
    elif args.action == "probe":
        out = tx.media_probe(args.path)
    elif args.action == "playlist":
        items = [{"title": u, "url": u} for u in tx.dedupe_urls(args.text)]
        out = {"m3u": tx.playlist_m3u(items)}
        if args.out:
            _P(args.out).write_text(out["m3u"], encoding="utf-8")
            out = {"ok": True, "path": args.out, "items": len(items)}
    else:  # safe-name
        out = {"filename": tx.safe_filename(" ".join(args.text))}
    print(_json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if out.get("ok", True) else 1


def cmd_qa(args) -> int:
    import json as _json
    from .qa import run_qa
    report = run_qa(quick=args.quick)
    print(_json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1

def cmd_ai(args) -> int:
    import json as _json
    from . import integrations as ig
    if args.action == "detect":
        out = ig.detect_integrations()
    elif args.action == "probe":
        out = ig.probe_server()
    elif args.action == "opencode-config":
        out = ig.opencode_config(args.model or "qwen3-coder")
    elif args.action == "strata-guide":
        out = ig.strata_connect_guide()
    else:
        out = ig.chat_completion(
            [{"role": "user", "content": " ".join(args.text)}],
            model=args.model)
    print(_json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if out.get("ok", True) else 1


def cmd_computer(args) -> int:
    import json as _json
    from . import computer_tools as ct
    out = {"system": ct.system_info, "disks": ct.disk_info,
           "processes": ct.top_processes, "games": ct.scan_game_library,
           "benchmark": ct.quick_benchmark}[args.action]()
    print(_json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0

def cmd_vision_pro(args) -> int:
    import json as _json
    from . import vision_pro as vp
    if args.action == "status":
        out = vp.vision_status()
    elif args.action == "catalog":
        out = {"yolo": vp.YOLO_CATALOG}
    elif args.action == "detect":
        cfg = vp.YoloConfig(model=args.model or "yolo11l",
                            weights=args.weights, conf=args.conf)
        out = vp.detect_yolo(args.path, cfg)
    elif args.action == "opencv":
        out = vp.opencv_pipeline(args.path)
    elif args.action == "motion":
        out = vp.motion_between(args.path, args.path2)
    else:  # track-demo: tracking su detection sintetiche deterministiche
        frames = [[{"class": "car", "conf": 0.9,
                    "bbox": [10 + i * 8, 20, 60 + i * 8, 60]},
                   {"class": "person", "conf": 0.4,
                    "bbox": [100, 30 + i * 3, 130, 90 + i * 3]}]
                  for i in range(12)]
        out = vp.track_detections(frames)
    print(_json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if out.get("ok", True) else 1


def cmd_imagegen(args) -> int:
    import json as _json
    from . import image_gen as ig
    if args.action == "catalog":
        out = {"models": ig.IMAGE_CATALOG}
    elif args.action == "status":
        out = ig.image_gen_status(ig.ImageGenConfig(
            model=args.model or ig.DEFAULT_MODEL))
    elif args.action == "generate":
        out = ig.generate_image(" ".join(args.prompt),
                                ig.ImageGenConfig(
                                    model=args.model or ig.DEFAULT_MODEL,
                                    seed=args.seed))
    elif args.action == "dataset":
        out = ig.scan_dataset(args.path or "dataset")
    else:  # finetune-plan
        cfg = ig.FinetuneConfig(
            base_model=args.model or ig.DEFAULT_MODEL,
            dataset_dir=args.path or "dataset", rank=args.rank,
            epochs=args.epochs)
        out = ig.write_finetune_config(args.out, cfg) if args.out \
            else ig.finetune_plan(cfg)
    print(_json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if out.get("ok", True) else 1

def cmd_stream(args) -> int:
    import json as _json
    from . import streaming as st
    if args.action == "check":
        out = st.classify_source(args.source)
    elif args.action == "party-create":
        out = st.PARTY.create(args.name, args.host, args.source)
    else:
        out = {"note": "player/watch-party/WebRTC via web UI e API v2",
               "routes": ["/api/v2/player/source",
                          "/api/v2/party/create", "/api/v2/party/chat",
                          "/api/v2/webrtc/register"]}
    print(_json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if out.get("ok", True) else 1


def cmd_search_ai(args) -> int:
    import json as _json
    from .search_ai import ai_search, provider_status
    out = provider_status() if args.action == "status" else \
        ai_search(" ".join(args.query), args.provider)
    print(_json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if out.get("ok", True) else 1

def cmd_music(args) -> int:
    import json as _json
    from .music_player import LIBRARY, download_audio_plan, scan_library
    if args.action == "scan":
        out = scan_library(args.dirs)
    elif args.action == "import":
        out = LIBRARY.import_dirs(args.dirs)
    elif args.action == "search":
        out = {"tracks": LIBRARY.search(" ".join(args.dirs))}
    elif args.action == "download-plan":
        out = download_audio_plan(args.dirs[0] if args.dirs else "",
                                  rights_confirmed=args.rights)
    else:
        out = LIBRARY.state()
    print(_json.dumps(out, ensure_ascii=False, indent=2, default=str))
    return 0 if out.get("ok", True) else 1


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
                   choices=["best", "4320", "8k", "2160", "1440",
                            "1080", "720", "480", "360"])
    p.add_argument("--subtitles", action="store_true")
    p.add_argument("--out", default="downloads")
    p.add_argument("--sites", default=None,
                   help="provider separati da virgola: youtube,"
                        "dailymotion,archive,commons,soundcloud")
    p.add_argument("--scoring", default=None, choices=["stable", "beta"],
                   help="motore di scoring (beta = BM25+embedding)")
    p.add_argument("--engine", default=None, choices=["rl", "drl", "ppo", "ensemble", "hybrid"],
                   help="motore di apprendimento")
    p.add_argument("--deep", action=argparse.BooleanOptionalAction,
                   default=None,
                   help="ricerca approfondita multi-pass (default: "
                        "impostazioni; --no-deep per disattivarla)")
    p.add_argument("--explain-query", action="store_true",
                   help="mostra analisi parole chiave/entita/varianti")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("keywords",
                       help="analizza parole chiave/entita/intenti query")
    p.add_argument("query", nargs="+")
    p.add_argument("--max-variants", type=int, default=8)
    p.set_defaults(func=cmd_keywords)

    p = sub.add_parser("channel", help="trova canale e video di una persona")
    p.add_argument("name", nargs="+")
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(func=cmd_channel)

    p = sub.add_parser("download", help="scarica da URL (qualsiasi sito yt-dlp)")
    p.add_argument("url")
    p.add_argument("--quality", default="best",
                   choices=["best", "4320", "8k", "2160", "1440",
                            "1080", "720", "480", "360"])
    p.add_argument("--beta-8k", action="store_true",
                   help="abilita download 8K beta + verifica OpenCV")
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

    # --profile/--explain sulle ricerche
    for sub_parser in list(sub.choices.values()):
        sub_parser.add_argument("--profile", default=None,
                                help="profilo RL da usare")
    sub.choices["search"].add_argument(
        "--explain", action="store_true",
        help="mostra la scomposizione matematica dello score")

    p = sub.add_parser("profiles", help="profili RL multipli")
    p.add_argument("action", choices=["list", "create", "use", "delete"])
    p.add_argument("name", nargs="?", default="")
    p.set_defaults(func=cmd_profiles)

    p = sub.add_parser("export-rl", help="esporta stato RL con checksum")
    p.add_argument("path", nargs="?", default=None)
    p.set_defaults(func=cmd_export_rl)

    p = sub.add_parser("import-rl", help="importa stato RL esportato")
    p.add_argument("path")
    p.add_argument("--merge", action="store_true",
                   help="fondi con lo stato attuale invece di sostituire")
    p.set_defaults(func=cmd_import_rl)

    p = sub.add_parser("train", help="addestramento RL interattivo")
    p.add_argument("query", nargs="+")
    p.add_argument("--limit", type=int, default=15)
    p.add_argument("--vision", action="store_true")
    p.add_argument("--intensity", type=float, default=None,
                   help="intensita training 0.1..5.0")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("scene", help="analizza scena/volti OpenCV+YOLOv5")
    p.add_argument("source", help="URL thumbnail, immagine o video locale")
    p.add_argument("--query", default="")
    p.add_argument("--blur-faces", action="store_true",
                   help="privacy: segnala sfocatura volti")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_scene)

    p = sub.add_parser("preview", help="apri anteprima video")
    p.add_argument("target", help="URL oppure parole chiave")
    p.set_defaults(func=cmd_preview)

    p = sub.add_parser("images",
                       help="cerca immagini persona/soggetto (RL+pixel)")
    p.add_argument("query", nargs="+")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--sources", default=None,
                   help="commons,openverse separati da virgola")
    p.add_argument("--pick", action="store_true")
    p.add_argument("--out", default="downloads/images")
    p.add_argument("--engine", default=None, choices=["rl", "drl", "ppo", "ensemble", "hybrid"])
    p.set_defaults(func=cmd_images)

    p = sub.add_parser("settings", help="mostra/modifica impostazioni")
    p.add_argument("action", choices=["show", "set"])
    p.add_argument("pairs", nargs="*",
                   help="chiave=valore, es. scoring_engine=beta beta_8k=true")
    p.set_defaults(func=cmd_settings)

    # --profile anche sui nuovi comandi (dopo la loro creazione)
    for name in ("export-rl", "import-rl", "train", "scene", "preview",
                 "images", "settings"):
        sub.choices[name].add_argument("--profile", default=None,
                                       help="profilo RL da usare")
    for name in ("train", "stats", "doctor"):
        sub.choices[name].add_argument("--engine", default=None,
                                       choices=["rl", "drl", "ppo", "ensemble", "hybrid"],
                                       help="motore di apprendimento")
    sub.choices["train"].add_argument("--sites", default=None)
    sub.choices["train"].add_argument("--scoring", default=None,
                                      choices=["stable", "beta"])

    p = sub.add_parser("llm", help="Qwen locale via Unsloth (opzionale)")
    p.add_argument("action", choices=["plan", "status", "ask"])
    p.add_argument("prompt", nargs="*")
    p.set_defaults(func=cmd_llm)
    p = sub.add_parser("qwen", help="Qwen Image/Audio: catalogo e piani")
    p.add_argument("action", choices=["catalog", "status", "plan"])
    p.add_argument("--kind", default="image", choices=["image", "audio"])
    p.set_defaults(func=cmd_qwen)
    p = sub.add_parser("lens", help="analisi immagine stile Lens")
    p.add_argument("action", choices=["analyze", "search"])
    p.add_argument("path")
    p.set_defaults(func=cmd_lens)
    p = sub.add_parser("frame", help="cerca il video da un frame")
    p.add_argument("path")
    p.set_defaults(func=cmd_frame)
    p = sub.add_parser("vision-model", help="catalogo vision abliterated/Qwen3-VL e piano 8GB")
    p.add_argument("--vram", type=float, default=8.0)
    p.set_defaults(func=cmd_vision_model)
    p = sub.add_parser("ml", help="ranker ML PyTorch .pt / fallback numpy")
    p.add_argument("action", choices=["status","train"]); p.add_argument("path", nargs="?", default="")
    p.add_argument("--out", default="~/.vtool/ranker.pt"); p.set_defaults(func=cmd_ml)
    p = sub.add_parser("allinone", help="all-in-one: tool gioco e hub")
    p.add_argument("action", choices=["tools", "manifest", "mod-scan", "perf"])
    p.add_argument("path", nargs="?", default=".")
    p.add_argument("--fps", type=float, default=60.0)
    p.set_defaults(func=cmd_allinone)
    p = sub.add_parser("codegen", help="genera codice con modello locale Unsloth/Qwen")
    p.add_argument("task", nargs="+")
    p.add_argument("--language", default="python")
    p.set_defaults(func=cmd_codegen)
    p = sub.add_parser("agent-loop", help="agent loop plan/act/observe/reflect")
    p.add_argument("goal", nargs="+")
    p.add_argument("--max-steps", type=int, default=8)
    p.set_defaults(func=cmd_agent_loop)
    p = sub.add_parser("hardware", help="piano SSD/CPU/GPU/RAM per modelli locali")
    p.add_argument("--vram", type=float, default=6.0)
    p.add_argument("--ram", type=float, default=16.0)
    p.add_argument("--params", type=float, default=0.0)
    p.add_argument("--context", type=int, default=8192)
    p.set_defaults(func=cmd_hardware)
    p = sub.add_parser("search-plan", help="piano ricerca avanzata federata")
    p.add_argument("query", nargs="+")
    p.set_defaults(func=cmd_search_plan)
    p = sub.add_parser("anim", help="animazione: palette RL, OpenToonz/CSP/Procreate/Photoshop")
    p.add_argument("action", choices=["apps", "palette-frame",
                                      "palette-import", "color",
                                      "color-feedback", "bundle", "timing"])
    p.add_argument("request", nargs="*", default=[])
    p.add_argument("--path", default="")
    p.add_argument("--out", default="")
    p.add_argument("--base", default="")
    p.add_argument("--answer", default="almost",
                   choices=["yes", "no", "almost", "quasi"])
    p.add_argument("--app", default="opentoonz")
    p.add_argument("--colors", type=int, default=8)
    p.add_argument("--frames", type=int, default=24)
    p.add_argument("--fps", type=int, default=12)
    p.set_defaults(func=cmd_anim)
    p = sub.add_parser("tts", help="text-to-speech voce navigatore italiano")
    p.add_argument("action", choices=["status", "plan", "speak"])
    p.add_argument("text", nargs="*", default=[])
    p.add_argument("--backend", default=None,
                   choices=["webspeech", "piper", "gtts", "auto"])
    p.add_argument("--out", default="")
    p.set_defaults(func=cmd_tts)
    p = sub.add_parser("tools", help="tool extra: sottotitoli, dedup, probe")
    p.add_argument("action", choices=["subtitles", "transcript",
                                      "chapters", "dedupe", "duplicates",
                                      "probe", "playlist", "safe-name"])
    p.add_argument("text", nargs="*", default=[])
    p.add_argument("--path", default="")
    p.add_argument("--out", default="")
    p.add_argument("--format", default="vtt", choices=["srt", "vtt"])
    p.add_argument("--shift-ms", type=int, default=0)
    p.set_defaults(func=cmd_tools)
    p = sub.add_parser("qa", help="quality assurance completo offline")
    p.add_argument("--quick", action="store_true",
                   help="salta la suite unit test completa")
    p.set_defaults(func=cmd_qa)
    p = sub.add_parser("ai", help="AI locale Strata/OpenCode/Ollama")
    p.add_argument("action", choices=["detect", "probe", "chat",
                                      "opencode-config", "strata-guide"])
    p.add_argument("text", nargs="*", default=[])
    p.add_argument("--model", default="")
    p.set_defaults(func=cmd_ai)
    p = sub.add_parser("computer", help="tool computer/giochi")
    p.add_argument("action", choices=["system", "disks", "processes",
                                      "games", "benchmark"])
    p.set_defaults(func=cmd_computer)
    p = sub.add_parser("vision-pro",
                       help="YOLO large, OpenCV max, tracking oggetti")
    p.add_argument("action", choices=["status", "catalog", "detect",
                                      "opencv", "motion", "track-demo"])
    p.add_argument("--path", default="")
    p.add_argument("--path2", default="")
    p.add_argument("--model", default="")
    p.add_argument("--weights", default="")
    p.add_argument("--conf", type=float, default=0.35)
    p.set_defaults(func=cmd_vision_pro)
    p = sub.add_parser("imagegen",
                       help="generatore immagini locale Qwen Image 2.1+")
    p.add_argument("action", choices=["catalog", "status", "generate",
                                      "dataset", "finetune-plan"])
    p.add_argument("prompt", nargs="*", default=[])
    p.add_argument("--model", default="")
    p.add_argument("--path", default="")
    p.add_argument("--out", default="")
    p.add_argument("--seed", type=int, default=-1)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.set_defaults(func=cmd_imagegen)
    p = sub.add_parser("stream", help="player/watch-party/WebRTC")
    p.add_argument("action", choices=["check", "party-create", "info"])
    p.add_argument("--source", default="")
    p.add_argument("--name", default="Watch party")
    p.add_argument("--host", default="host")
    p.set_defaults(func=cmd_stream)
    p = sub.add_parser("search-ai",
                       help="ricerca AI tipo Perplexity con citazioni")
    p.add_argument("action", choices=["status", "ask"])
    p.add_argument("query", nargs="*", default=[])
    p.add_argument("--provider", default="",
                   choices=["", "auto", "perplexity", "tavily", "brave",
                            "searxng", "local"])
    p.set_defaults(func=cmd_search_ai)
    p = sub.add_parser("music", help="player musicale offline locale")
    p.add_argument("action", choices=["scan", "import", "search",
                                      "state", "download-plan"])
    p.add_argument("dirs", nargs="*", default=[])
    p.add_argument("--rights", action="store_true",
                   help="confermo di avere i diritti sul contenuto")
    p.set_defaults(func=cmd_music)
    for _name in ("llm", "qwen", "lens", "frame", "vision-model", "ml",
                  "allinone", "codegen", "agent-loop", "hardware",
                  "search-plan", "anim", "tts", "tools", "qa", "ai",
                  "computer", "vision-pro", "imagegen", "stream",
                  "search-ai", "music"):
        sub.choices[_name].add_argument("--profile", default=None)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except RuntimeError as exc:
        print(f"Errore: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
