"""
VTool HTTP API v3 — expanded endpoints (6.5.1.0)

Mounted alongside existing web.py routes. Local-only by default.
No facial recognition endpoints.
"""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, Optional

VERSION = "6.5.1.0"


def _json_response(handler, code: int, payload: Dict[str, Any]) -> None:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(code)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Access-Control-Allow-Origin", "*")
    handler.end_headers()
    handler.wfile.write(body)


def _read_json(handler) -> Dict[str, Any]:
    length = int(handler.headers.get("Content-Length") or 0)
    raw = handler.rfile.read(length) if length else b"{}"
    try:
        return json.loads(raw.decode("utf-8") or "{}")
    except Exception:
        return {}


def handle_v3(handler, method: str, path: str) -> bool:
    """Return True if the request was handled."""
    if not path.startswith("/api/v3"):
        return False

    if method == "OPTIONS":
        handler.send_response(204)
        handler.send_header("Access-Control-Allow-Origin", "*")
        handler.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        handler.send_header("Access-Control-Allow-Headers", "Content-Type")
        handler.end_headers()
        return True

    try:
        if path in ("/api/v3/health", "/api/v3/health/"):
            _json_response(
                handler,
                200,
                {
                    "ok": True,
                    "version": VERSION,
                    "service": "vtool",
                    "api": "v3",
                },
            )
            return True

        if path in ("/api/v3/catalog", "/api/v3/catalog/"):
            from vtool.search_engine import SearchEngine

            eng = SearchEngine()
            _json_response(handler, 200, eng.catalog())
            return True

        if path in ("/api/v3/models/vl", "/api/v3/models/vl/"):
            from vtool.models import list_vl_variants

            _json_response(handler, 200, {"variants": list_vl_variants()})
            return True

        if method == "POST" and path.rstrip("/") == "/api/v3/search/name":
            data = _read_json(handler)
            q = str(data.get("query") or data.get("name") or "").strip()
            limit = int(data.get("max_results") or data.get("limit") or 50)
            vl = str(data.get("vl_variant") or data.get("vl") or "M")
            from vtool.search_engine import SearchEngine

            eng = SearchEngine(vl_variant=vl, max_results=min(500, max(1, limit)))
            _json_response(handler, 200, eng.by_name(q))
            return True

        if method == "POST" and path.rstrip("/") == "/api/v3/search/photo":
            # Multipart would be wired in web.py; JSON base64 optional
            data = _read_json(handler)
            seed = data.get("seed_name")
            b64 = data.get("image_base64")
            import base64

            raw = base64.b64decode(b64) if b64 else b""
            from vtool.search_engine import SearchEngine

            eng = SearchEngine(max_results=int(data.get("max_results") or 50))
            _json_response(handler, 200, eng.by_photo(raw, seed_name=seed))
            return True

        if method == "POST" and path.rstrip("/") == "/api/v3/rank/dual-stack":
            data = _read_json(handler)
            items = data.get("items") or []
            from vtool.ml.dual_stack import DualStackRanker, DualStackConfig

            ranker = DualStackRanker(
                DualStackConfig(max_results=int(data.get("max_results") or 200))
            )
            _json_response(handler, 200, {"items": ranker.rank(items)})
            return True

        if path.rstrip("/") == "/api/v3/openapi":
            _json_response(handler, 200, openapi_spec())
            return True

        _json_response(handler, 404, {"error": "not_found", "path": path})
        return True
    except Exception as exc:
        _json_response(handler, 500, {"error": str(exc), "api": "v3"})
        return True


def openapi_spec() -> Dict[str, Any]:
    return {
        "openapi": "3.0.3",
        "info": {"title": "VTool API", "version": VERSION},
        "paths": {
            "/api/v3/health": {"get": {"summary": "Health"}},
            "/api/v3/catalog": {"get": {"summary": "VL + providers catalog"}},
            "/api/v3/models/vl": {"get": {"summary": "VL-S/M/XL list"}},
            "/api/v3/search/name": {
                "post": {
                    "summary": "Search by name / subject",
                    "requestBody": {
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": {
                                        "query": {"type": "string"},
                                        "max_results": {"type": "integer"},
                                        "vl_variant": {"type": "string"},
                                    },
                                }
                            }
                        }
                    },
                }
            },
            "/api/v3/search/photo": {"post": {"summary": "Search by photo (subject/scene)"}},
            "/api/v3/rank/dual-stack": {"post": {"summary": "Dual-stack rank items"}},
        },
        "x-privacy": {
            "facial_recognition": False,
            "person_identification": False,
        },
    }
