# Models
Vision (confirmed on Hugging Face): mradermacher/Qwen3-VL-8B-Instruct-
abliterated-v2-GGUF, Q4_K_M ~5.0GB (~6.7GB @8K), plus mmproj-Q8_0
~0.9GB projector required by llama.cpp. Q5_K_M ~7.6GB is tight on
8GB VRAM. Base: prithivMLmods/Qwen3-VL-8B-Instruct-abliterated-v2,
Apache-2.0. Qwen3-VL beats Qwen2.5-VL on OCR/video timestamps/
grounding; 2.5-VL abliterated remains a fallback. VTool never
auto-downloads models.
