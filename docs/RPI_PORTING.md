# Raspberry Pi porting (6.5.1.0)

## Recommended profile

- Variant: **vtool-VL-S**
- Python 3.11+
- 8 GB RAM Pi 5 preferred (4 GB works with lower concurrency)

```bash
export VTOOL_VL_VARIANT=S
export VTOOL_MAX_WORKERS=2
pip install -r requirements.txt
python -m vtool doctor
```

## CI artifacts

Workflow job `build-rpi` publishes `VTool-rpi-arm64-src.zip` (source + launcher bundle).
Native aarch64 wheels / binaries land when arm64 runners are enabled.

## Tips

- Prefer Q4_K_M quant for any local LLM/VL weights
- Disable heavy optional extras (`torch` CUDA) on Pi
- Use `SearchEngine(..., max_results=50)` for interactive use
