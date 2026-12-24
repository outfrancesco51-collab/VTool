# vtool-VL family (S / M / XL)

Three **Machine Learning + Vision** catalog variants. Weights are **never** auto-downloaded; set paths via env if you have local files.

| ID | Scale | VRAM (min → recommend) | Best for |
|----|-------|------------------------|----------|
| **vtool-VL-S** | ~3B class | 3.5 → 6 GB | Raspberry Pi / edge |
| **vtool-VL-M** | ~8B class | 7 → 12 GB | Desktop default |
| **vtool-VL-XL** | ~32B class | 18 → 24 GB+ | Workstation / long video |

```bash
export VTOOL_VL_VARIANT=M          # or S / XL
export VTOOL_VL_M_WEIGHTS=/path/to/weights   # optional local
python -c "from vtool.models import list_vl_variants; print(list_vl_variants())"
```

Each variant exposes:

- **vision tower** — subject / scene / object (no face ID)
- **text tower** — entities, intents, multi-pass query expand

They plug into dual-stack ranking (ensemble RL + ML + Deep RL).
