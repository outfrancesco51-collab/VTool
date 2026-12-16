# VTool Architecture
Pipeline: query analysis (keyword boost, deep variants) -> multi-provider
search (YouTube/Dailymotion/PeerTube/Archive/Commons/NASA/LOC/SoundCloud/
Openverse, Europeana with key) -> RL ensemble + DRL/PPO + ML ranker
(PyTorch .pt / NumPy fallback) -> Lens/frame reverse search with local
Qwen3-VL abliterated GGUF -> RAG chatbot over results/metadata with
citations. Native C++ hashing/ranking and TypeScript frontend client
mirror the Python API. No facial recognition anywhere.
