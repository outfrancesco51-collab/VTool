"""Interfaccia web locale di VTool (solo stdlib, zero dipendenze).

UI moderna bianco e nero editoriale: griglia monocromatica, ricerca
con suggerimenti e cronologia, filtri piattaforma/durata, ordinamento,
card con thumbnail, badge AI score / bonus RL / detection YOLOv5,
download e feedback che alimentano l'agente RL, pannello statistiche
dell'agente. Server su 127.0.0.1, pensato per uso locale.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

from .core import search, rank, download, record_feedback, VideoResult
from .rl import (ContextualBandit, list_profiles, create_profile,
                 set_active_profile, get_active_profile)
from .settings import load_settings, update_settings

ICON_SVG = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 512 512" role="img" aria-label="VTool">
  <title>VTool — hand-drawn wrench V</title>
  <!-- Drawn by hand in code: two open-ended wrenches leaning into a V.
       Slightly uneven paths, double ink strokes and speckles on purpose. -->
  <defs>
    <filter id="ink" x="-5%" y="-5%" width="110%" height="110%">
      <feTurbulence type="fractalNoise" baseFrequency="0.035" numOctaves="2" seed="7" result="n"/>
      <feDisplacementMap in="SourceGraphic" in2="n" scale="5"/>
    </filter>
  </defs>
  <rect x="18" y="21" width="474" height="470" rx="96" fill="#0a0a0a"/>
  <rect x="29" y="30" width="452" height="449" rx="88" fill="none" stroke="#fafafa" stroke-width="5" opacity=".28" transform="rotate(-.35 256 256)"/>
  <g filter="url(#ink)" fill="none" stroke="#fafafa" stroke-linecap="round" stroke-linejoin="round">
    <!-- left wrench: jaw at top-left, handle down to the V point -->
    <path d="M151 82 L196 126 L170 151 L205 187 L262 401 L219 414 L139 202 L108 171 L137 142 L103 108 Z"
          fill="#fafafa" stroke="#0a0a0a" stroke-width="7"/>
    <path d="M151 82 L196 126 L170 151" stroke="#0a0a0a" stroke-width="13"/>
    <!-- right wrench, mirrored but not perfectly -->
    <path d="M364 79 L318 125 L345 149 L309 188 L254 402 L298 413 L376 200 L407 168 L377 140 L411 105 Z"
          fill="#e8e8e8" stroke="#0a0a0a" stroke-width="7"/>
    <path d="M364 79 L318 125 L345 149" stroke="#0a0a0a" stroke-width="13"/>
    <!-- bolt where the handles meet -->
    <circle cx="257" cy="397" r="34" fill="#0a0a0a" stroke="#fafafa" stroke-width="9"/>
    <path d="M241 382 L274 381 L283 398 L272 414 L242 413 L233 397 Z" fill="#fafafa" stroke="none"/>
    <!-- second, lighter ink pass: the hand went over it twice -->
    <path d="M139 202 L219 414 M376 200 L298 413" stroke="#0a0a0a" stroke-width="4" opacity=".45"/>
    <path d="M108 171 L137 142 M407 168 L377 140" stroke="#0a0a0a" stroke-width="4" opacity=".4"/>
  </g>
  <!-- ink speckles -->
  <g fill="#fafafa" opacity=".55">
    <circle cx="84" cy="300" r="3.2"/><circle cx="96" cy="342" r="2.1"/>
    <circle cx="430" cy="286" r="2.8"/><circle cx="418" cy="356" r="1.9"/>
    <circle cx="256" cy="462" r="2.4"/><circle cx="70" cy="120" r="2"/>
    <circle cx="446" cy="130" r="2.3"/>
  </g>
</svg>
'
                                 f'{info["profile"]}.json"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers(); self.wfile.write(body)
            else:
                self._json({"error": "not found"}, 404)

        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            try:
                data = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                data = {}
            if self.path == "/api/settings":
                self._json(update_settings(data).to_dict())
                refresh_agent()
            elif self.path == "/api/images/download":
                try:
                    from .images import ImageResult, download_image
                    img = ImageResult(**{k: v for k, v in data.items()
                                         if k in ImageResult.__dataclass_fields__})
                    path = download_image(img, out_dir + "/images")
                    self._json({"ok": True, "path": str(path)})
                except Exception as exc:
                    self._json({"ok": False, "error": str(exc)}, 500)
            elif self.path == "/api/download":
                try:
                    s = load_settings()
                    res = download(data.get("url", ""), out_dir=out_dir,
                                   quality=data.get("quality", "best"),
                                   allow_8k=s.beta_8k, verify=s.beta_8k)
                    if data.get("state"):
                        ag = refresh_agent()
                        if hasattr(ag, "update_features"):
                            ag.update_features(data.get("features") or [],
                                               event="download")
                        else:
                            ag.update(data["state"], event="download",
                                      features=data.get("features"),
                                      duration=data.get("duration"))
                    self._json({"ok": True, **res})
                except Exception as exc:
                    self._json({"ok": False, "error": str(exc)}, 500)
            elif self.path == "/api/feedback":
                state = data.get("state") or "web"
                event = data.get("event") or (
                    "like" if float(data.get("reward", 0)) > 0 else "dislike")
                channel = data.get("channel") or ""
                ag = refresh_agent()
                if event == "block_channel" and hasattr(ag, "block_channel"):
                    ag.block_channel(channel)
                elif event == "favorite" and hasattr(ag, "favorite_channel"):
                    ag.favorite_channel(channel)
                if hasattr(ag, "update_features"):
                    q = ag.update_features(data.get("features") or [],
                                           event=event)
                else:
                    q = ag.update(state, event=event,
                                  features=data.get("features"),
                                  watch_seconds=data.get("watch_seconds"),
                                  duration=data.get("duration"))
                self._json({"ok": True, "q": q, "event": event})
            elif self.path == "/api/profiles":
                action = data.get("action", "use")
                name = data.get("name", "default")
                if action == "create":
                    create_profile(name)
                else:
                    set_active_profile(name)
                state["agent"] = ContextualBandit(profile=get_active_profile())
                refresh_agent()
                self._json({"ok": True, "active": get_active_profile(),
                            "profiles": list_profiles()})
            elif self.path == "/api/intensity":
                ag = refresh_agent()
                value = float(data.get("value", 1.0))
                update_settings({"training_intensity": value})
                self._json({"ok": True, "intensity":
                            ag.set_intensity(value)
                            if hasattr(ag, "set_intensity") else value})
            elif self.path in ("/api/lens", "/api/chat", "/api/video"):
                try:
                    from .lens import analyze_image, chat_about_image
                    if self.path == "/api/video":
                        import base64
                        raw = base64.b64decode(data.get("video_b64", ""))
                        if len(raw) > 80_000_000:
                            raise ValueError("video troppo grande (max 80 MB)")
                        from .video_analysis import analyze_video
                        result = analyze_video(raw, filename=data.get(
                            "filename", "video.mp4"))
                        queries = result.get("search_queries") or []
                        if queries:
                            first = queries[0]
                            result["search_query"] = (
                                first.get("query") if isinstance(first, dict)
                                else str(first))
                        self._json(result)
                    elif self.path == "/api/lens":
                        import base64
                        raw = base64.b64decode(data.get("image_b64", ""))
                        if len(raw) > 12_000_000:
                            raise ValueError("immagine troppo grande (max 12 MB)")
                        try:
                            from .enhance import prepare_for_analysis
                            enhanced = prepare_for_analysis(raw)
                            raw = enhanced.png_bytes
                        except Exception:
                            enhanced = None
                        result = analyze_image(raw, ocr=True)
                        if enhanced:
                            result["enhance"] = enhanced.report
                        queries = result.get("search_queries") or []
                        if queries:
                            first = queries[0]
                            result["search_query"] = (
                                first.get("query") if isinstance(first, dict)
                                else str(first))
                        self._json(result)
                    else:
                        lens = data.get("lens") or {}
                        if data.get("rag") or LAST_RESULTS:
                            from .rag_chat import rag_answer
                            self._json(rag_answer(data.get("question",""),LAST_RESULTS,lens)); return
                        if lens.get("kind") == "video" or "frames" in lens:
                            from .video_analysis import chat_about_video
                            self._json(chat_about_video(
                                lens, data.get("question", "")))
                        else:
                            self._json(chat_about_image(
                                lens, data.get("question", "")))
                except Exception as exc:
                    self._json({"error": str(exc)}, 500)
            elif self.path == "/api/reset":
                (agent().reset_learning() if hasattr(agent(), 'reset_learning')
                 else ContextualBandit().reset_learning())
                self._json({"ok": True})
            else:
                self._json({"error": "not found"}, 404)

    return Handler


def serve(port: int = 8765, out_dir: str = "downloads",
          use_vision: bool = False) -> None:
    bandit = ContextualBandit()
    server = ThreadingHTTPServer(("127.0.0.1", port),
                                 make_handler(bandit, out_dir, use_vision))
    print(f"VTool web su http://127.0.0.1:{port}  (Ctrl+C per uscire)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
