# Mega Search — name, subject, photo

## Text vs Vision (separate models)

| Tower | Module | Role |
|-------|--------|------|
| Text | `vtool/models/text_model.py` | Name / entity / intent → multi-pass queries |
| Vision | `vtool/models/vision_model.py` + `vtool-vision-1` | Photo/frame subject-scene ranking |
| Fusion | `vtool/ml/dual_stack.py` | RL + ML + Deep RL |
| Orchestrator | `vtool/search_mega.py` / `search_engine.py` | Fan-out + rank |

## Name search

```python
from vtool.search_engine import SearchEngine
eng = SearchEngine(vl_variant="M", max_results=200)
print(eng.by_name("Lyon among us"))
print(eng.catalog())
```

## Photo / hybrid

```python
with open("frame.jpg", "rb") as f:
    data = f.read()
print(eng.by_photo(data, seed_name="optional subject label"))
```

## Provider mesh

Built-in providers cover major public video/audio/image/archive sources.
`ProviderRegistry` is designed so plugins can scale toward **5000+ site adapters** without changing the orchestrator.

## Privacy

No facial recognition. No person identification. Subject/scene/object and public metadata only.
