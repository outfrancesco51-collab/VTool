# VTool all-in-one (v6.5)

Commands: `allinone tools|manifest|mod-scan|perf`, `codegen`,
`agent-loop`, `hardware`, `search-plan`.

Local models stay optional and user-configured (Unsloth/Qwen/GGUF via
llama.cpp or Ollama). On 6 GB VRAM prefer dense 4-8B Q4/IQ4 models;
30B-A3B MoE coders need CPU-MoE offload + RAM/SSD mmap and run slower.
Estimates are not measurements; no automatic downloads; generated code
is never executed automatically; vision never identifies people.
