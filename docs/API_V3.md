# HTTP API v3

| Method | Path | Role |
|--------|------|------|
| GET | `/api/v3/health` | Liveness |
| GET | `/api/v3/catalog` | VL variants + providers |
| GET | `/api/v3/models/vl` | VL-S/M/XL |
| POST | `/api/v3/search/name` | Text/name mega search |
| POST | `/api/v3/search/photo` | Photo subject/scene search |
| POST | `/api/v3/rank/dual-stack` | Rank arbitrary items |
| GET | `/api/v3/openapi` | Spec sketch |

Wire `handle_v3` from `vtool.api_v3` into `web.py` request dispatch.

Privacy: no facial recognition endpoints.
