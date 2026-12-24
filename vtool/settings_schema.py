"""Extended settings: ~400 grouped, searchable, persistent options.

Schema is generated from compact group definitions (providers, EQ
bands, languages, qualities...) plus explicit core options, so every
entry is a real typed setting with default/range/options — not filler:
the Vue settings UI renders search + categories + sliders/toggles
from this schema and persists values to ``~/.vtool/settings_extended.json``
with validation/clamping on save. Client-wired groups (theme, audio
FX, player, search, party) take effect immediately in the UI; backend
groups (cache, network, AI, download, privacy) are read by the API
layer where applicable and always round-trip safely.
"""
from __future__ import annotations

import json
from pathlib import Path

__all__ = ["build_schema", "load_extended", "save_extended",
           "search_schema", "DEFAULT_PATH"]

DEFAULT_PATH = Path.home() / ".vtool" / "settings_extended.json"


def _s(key, label, type_, default, group, desc="", min_=None, max_=None,
       step=None, options=None, unit=""):
    item = {"key": key, "label": label, "type": type_,
            "default": default, "group": group, "description": desc,
            "unit": unit}
    if min_ is not None:
        item["min"] = min_
    if max_ is not None:
        item["max"] = max_
    if step is not None:
        item["step"] = step
    if options:
        item["options"] = options
    return item


def build_schema() -> list[dict]:
    items: list[dict] = []
    add = items.append
    # ---- UI & themes -------------------------------------------------
    g = "UI & Temi"
    # Monochrome design system only (Noir/Paper/Graphite/Silver/Pure/
    # Newsprint). Legacy colored presets migrate to "noir" because
    # select validation falls back to the default, and color values
    # are desaturated to neutral gray in _validate().
    for key, label, default in [
            ("theme_preset", "Tema bianco e nero", "noir"),
            ("theme_accent", "Accento (grigio)", "#fafafa"),
            ("theme_accent2", "Grigio medio", "#d4d4d4"),
            ("theme_accent3", "Grigio scuro", "#737373"),
            ("theme_bg", "Sfondo", "#0a0a0a"),
            ("theme_surface", "Superfici", "#111111"),
            ("theme_text", "Testo", "#fafafa"),
            ("theme_muted", "Testo secondario", "#a3a3a3")]:
        add(_s(key, label, "select" if key == "theme_preset" else "color",
               default, g,
               options=["noir", "paper", "graphite", "silver", "pure",
                        "newsprint", "custom"]
               if key == "theme_preset" else None))
    for key, label, default, lo, hi, step, unit in [
            ("ui_radius", "Raggio angoli card", 10, 0, 40, 1, "px"),
            ("ui_glass_blur", "Blur superfici (legacy, flat di default)", 0, 0, 40, 1, "px"),
            ("ui_glass_opacity", "Opacità superfici (legacy)", 0, 0, 0.4, 0.01, ""),
            ("ui_font_scale", "Scala font", 1.0, 0.8, 1.4, 0.05, "x"),
            ("ui_card_min_width", "Larghezza minima card", 282, 200, 420, 2, "px"),
            ("ui_animation_speed", "Velocità animazioni", 1.0, 0, 2, 0.1, "x"),
            ("ui_orb_intensity", "Glow sfondo (legacy, spento)", 0, 0, 1, 0.05, ""),
            ("ui_grid_opacity", "Griglia sfondo (legacy, spenta)", 0, 0, 1, 0.05, ""),
            ("ui_shadow_depth", "Profondità ombre", 0.15, 0, 1, 0.05, ""),
            ("ui_sidebar_width", "Larghezza sidebar chat", 280, 200, 420, 4, "px")]:
        add(_s(key, label, "slider", default, g, min_=lo, max_=hi,
               step=step, unit=unit))
    for key, label, default in [
            ("ui_animations", "Animazioni UI", True),
            ("ui_reduce_motion", "Riduci movimento", False),
            ("ui_compact", "Modalità compatta", False),
            ("ui_show_breakdown", "Mostra breakdown score", True),
            ("ui_show_plan", "Mostra piano di ricerca", True),
            ("ui_show_history", "Cronologia ricerche", True),
            ("ui_confirm_download", "Conferma prima download", True),
            ("ui_toasts", "Notifiche toast", True),
            ("ui_sounds", "Suoni interfaccia", False),
            ("ui_keyboard_shortcuts", "Scorciatoie tastiera", True)]:
        add(_s(key, label, "toggle", default, g))
    add(_s("ui_language", "Lingua interfaccia", "select", "it", g,
           options=["it", "en", "de", "fr", "es", "ar", "hi", "pt",
                    "ja", "zh", "ru", "uk"]))
    add(_s("ui_density", "Densità layout", "select", "compact", g,
           options=["compact", "comfortable", "spacious"]))

    # ---- Search -------------------------------------------------------
    g = "Ricerca"
    for key, label, default, lo, hi, step in [
            ("search_limit", "Risultati per ricerca", 24, 6, 96, 2),
            ("search_budget", "Budget fan-out provider", 96, 24, 320, 8),
            ("search_max_variants", "Varianti query massime", 12, 1, 32, 1),
            ("search_mmr_lambda", "MMR lambda (rilevanza↔diversità)",
             0.72, 0.3, 1.0, 0.01),
            ("search_provider_cap", "Cap morbido per provider", 0.55,
             0.2, 1.0, 0.05),
            ("search_timeout_s", "Timeout provider", 20, 3, 90, 1),
            ("search_retry_attempts", "Retry provider", 3, 0, 6, 1),
            ("search_cache_ttl_h", "TTL cache ricerca", 6, 0, 72, 1),
            ("search_min_score", "Score minimo mostrato", 0.0, 0, 0.9, 0.01),
            ("search_vision_weight_max", "Peso visione massimo", 0.12,
             0, 0.3, 0.01)]:
        add(_s(key, label, "slider", default, g, min_=lo, max_=hi,
               step=step))
    for key, label, default in [
            ("search_deep_default", "Deep search di default", True),
            ("search_synonyms", "Espansione sinonimi IT↔EN", True),
            ("search_intitle", "Variante intitle:", True),
            ("search_phrase", "Variante frase esatta", True),
            ("search_negatives", "Esclusioni automatiche (game)", True),
            ("search_dedup_fuzzy", "Dedup fuzzy titoli", True),
            ("search_vision_enrich", "Analisi thumbnail (vision)", False),
            ("search_safe", "Filtro contenuti sensibili", True),
            ("search_cache_enabled", "Cache risultati su disco", True),
            ("search_explain", "Spiegazioni score dettagliate", True)]:
        add(_s(key, label, "toggle", default, g))
    add(_s("search_engine", "Motore scoring", "select", "beta", g,
           options=["stable", "beta", "hybrid"]))
    add(_s("search_sort_default", "Ordinamento default", "select",
           "score", g, options=["score", "views", "recent", "duration"]))
    providers = ["youtube", "dailymotion", "archive", "commons",
                 "soundcloud", "peertube", "vimeo", "twitch", "tiktok",
                 "nasa", "loc", "openverse", "europeana", "bilibili"]
    for p in providers:
        add(_s(f"provider_{p}_enabled", f"Provider {p}", "toggle",
               p in ("youtube", "dailymotion", "archive", "commons",
                     "soundcloud", "peertube"), g))
        add(_s(f"provider_{p}_weight", f"Peso {p}", "slider", 0.75, g,
               min_=0, max_=1.5, step=0.05))
        add(_s(f"provider_{p}_limit", f"Limite risultati {p}", "slider",
               16, g, min_=0, max_=64, step=2))
        add(_s(f"provider_{p}_timeout_s", f"Timeout {p}", "slider", 20,
               g, min_=3, max_=90, step=1, unit="s"))

    # ---- Ranking & RL --------------------------------------------------
    g = "Ranking & RL"
    for key, label, default, lo, hi, step in [
            ("rl_eta", "Hedge eta (adattamento pesi)", 0.35, 0.01, 1.5, 0.01),
            ("rl_ucb_c", "Coefficiente esplorazione UCB", 0.08, 0, 0.5, 0.01),
            ("rl_epsilon", "Epsilon DQN iniziale", 0.30, 0, 1, 0.01),
            ("rl_epsilon_min", "Epsilon minimo", 0.02, 0, 0.5, 0.01),
            ("rl_epsilon_decay", "Decay epsilon", 0.995, 0.9, 1.0, 0.001),
            ("rl_gamma", "Gamma sconto RL", 0.9, 0.5, 0.999, 0.005),
            ("rl_lr", "Learning rate DQN/PPO", 0.005, 0.0001, 0.05, 0.0005),
            ("rl_replay_capacity", "Capacità replay buffer", 2000, 100,
             20000, 100),
            ("rl_replay_alpha", "Priorità replay alpha", 0.6, 0, 1, 0.05),
            ("rl_replay_beta", "Importance sampling beta", 0.4, 0, 1, 0.05),
            ("rl_training_intensity", "Intensità training", 1.0, 0.1, 5, 0.1),
            ("rl_reward_download", "Reward download", 1.4, -2, 3, 0.1),
            ("rl_reward_like", "Reward like", 1.0, -2, 3, 0.1),
            ("rl_reward_dislike", "Reward dislike", -1.0, -3, 2, 0.1),
            ("rl_reward_skip", "Reward skip", -0.3, -2, 1, 0.05),
            ("rl_bonus_clip", "Clip bonus ensemble", 0.35, 0.05, 1, 0.01),
            ("scoring_bm25_k1", "BM25 k1", 1.5, 0.5, 3, 0.05),
            ("scoring_bm25_b", "BM25 b", 0.75, 0, 1, 0.01),
            ("scoring_sigmoid_center", "Centro calibrazione sigmoide",
             0.45, 0.1, 0.9, 0.01),
            ("ab_log_max_mb", "Dimensione max log A/B", 32, 1, 512, 1)]:
        add(_s(key, label, "slider", default, g, min_=lo, max_=hi,
               step=step))
    for key, label, default in [
            ("rl_ensemble_enabled", "Ensemble Bandit+DQN+PPO", True),
            ("rl_propagate_feedback", "Propaga feedback ai membri", True),
            ("rl_ab_logging", "A/B logging stable vs beta", True),
            ("rl_ab_store_query", "Salva query in chiaro nel log A/B",
             False),
            ("rl_auto_train", "Training automatico dai feedback", True),
            ("rl_explain_votes", "Mostra voti membri ensemble", True)]:
        add(_s(key, label, "toggle", default, g))
    add(_s("rl_engine", "Motore RL principale", "select", "ensemble", g,
           options=["rl", "drl", "ppo", "ensemble", "hybrid"]))
    add(_s("rl_profile", "Profilo RL attivo", "text", "default", g))

    # ---- AI locale / LLM ------------------------------------------------
    g = "AI Locale"
    for key, label, default in [
            ("llm_endpoint", "Endpoint Ollama/llama.cpp",
             "http://127.0.0.1:11434"),
            ("llm_model", "Modello chat (id locale)", "qwen3:8b"),
            ("llm_vision_model", "Modello vision (id locale)",
             "qwen2.5vl:7b"),
            ("llm_system_prompt", "System prompt chatbot",
             "Sei VTool AI, assistente locale conciso e onesto."),
            ("llm_cache_dir", "Cartella cache modelli SSD", "")]:
        add(_s(key, label, "text", default, g))
    add(_s("llm_kind", "Tipo endpoint", "select", "ollama", g,
           options=["ollama", "openai", "llama.cpp", "unsloth"]))
    add(_s("llm_profile", "Profilo hardware", "select", "12gb-vram", g,
           options=["8gb-ram-6gb-vram", "12gb-vram", "16gb-ram",
                    "cpu-only", "workstation", "custom"]))
    add(_s("llm_format", "Formato quantizzazione", "select", "gguf", g,
           options=["gguf", "awq", "gptq", "bnb-4bit"]))
    add(_s("llm_quant", "Quantizzazione preferita", "select", "Q4_K_M",
           g, options=["Q2_K", "IQ3_M", "Q3_K_M", "IQ4_XS", "Q4_K_M",
                       "Q5_K_M", "Q6_K", "Q8_0", "FP16", "auto"]))
    for key, label, default, lo, hi, step in [
            ("llm_context", "Contesto (token)", 8192, 1024, 131072, 1024),
            ("llm_temperature", "Temperatura", 0.7, 0, 2, 0.05),
            ("llm_top_p", "Top-p", 0.9, 0, 1, 0.01),
            ("llm_top_k", "Top-k", 40, 0, 200, 1),
            ("llm_repeat_penalty", "Repeat penalty", 1.1, 0.8, 1.6, 0.01),
            ("llm_max_tokens", "Token massimi risposta", 1024, 64, 8192, 64),
            ("llm_timeout_s", "Timeout modello", 120, 5, 600, 5),
            ("llm_gpu_layers", "Layer GPU (-1 auto)", -1, -1, 999, 1),
            ("llm_threads", "Thread CPU (0 auto core-1)", 0, 0, 64, 1),
            ("llm_batch", "Batch", 256, 32, 2048, 32),
            ("llm_ubatch", "Micro-batch", 128, 16, 1024, 16),
            ("llm_vram_gb", "Budget VRAM", 12, 0, 80, 0.5),
            ("llm_ram_gb", "Budget RAM", 16, 2, 256, 1),
            ("llm_video_chunk_s", "Chunk video vision", 75, 20, 300, 5),
            ("llm_video_overlap_s", "Overlap chunk video", 10, 0, 60, 1),
            ("llm_video_frames_per_chunk", "Frame per chunk (0 auto)",
             0, 0, 16, 1),
            ("llm_rag_top_k", "Documenti RAG per risposta", 5, 1, 20, 1),
            ("llm_cache_max_mb", "Cache AI su SSD", 2048, 64, 65536, 64)]:
        add(_s(key, label, "slider", default, g, min_=lo, max_=hi,
               step=step))
    for key, label, default in [
            ("llm_enabled", "Modello locale abilitato", True),
            ("llm_flash_attention", "Flash attention", True),
            ("llm_mmap", "mmap pesi da SSD/NVMe", True),
            ("llm_mlock", "mlock (blocca in RAM)", False),
            ("llm_prompt_cache", "Prompt cache", True),
            ("llm_kv_quant", "KV cache quantizzata q8_0", True),
            ("llm_rag_enabled", "RAG su risultati ricerca", True),
            ("llm_rag_fallback", "Fallback RAG se modello offline", True),
            ("llm_streaming", "Streaming risposte", True),
            ("llm_vision_enabled", "Vision immagini/frame", True),
            ("llm_never_download", "Mai download automatico pesi", True)]:
        add(_s(key, label, "toggle", default, g))

    # ---- Vision training -------------------------------------------------
    g = "Vision & Training"
    for key, label, default, lo, hi, step in [
            ("vision_confidence_min", "Confidenza minima detection",
             0.35, 0.05, 0.95, 0.01),
            ("vision_thumbnail_size", "Dimensione thumbnail analisi",
             320, 96, 1024, 32),
            ("vision_train_epochs", "Epoche training vision", 12, 1, 100, 1),
            ("vision_train_lr", "Learning rate vision", 0.001,
             0.00001, 0.01, 0.0001),
            ("vision_batch_size", "Batch training vision", 32, 4, 256, 4),
            ("vision_val_ratio", "Quota validazione dataset", 0.2,
             0.05, 0.5, 0.01),
            ("vision_dataset_target", "Target immagini dataset", 500,
             50, 5000, 50),
            ("vision_augment_flip", "Probabilità flip augmentation",
             0.5, 0, 1, 0.05),
            ("vision_dropout", "Dropout CNN", 0.25, 0, 0.8, 0.01),
            ("vision_frame_sample_fps", "FPS campionamento frame", 1.0,
             0.1, 10, 0.1)]:
        add(_s(key, label, "slider", default, g, min_=lo, max_=hi,
               step=step))
    for key, label, default in [
            ("vision_enabled", "Analisi vision abilitata", False),
            ("vision_blur_faces", "Offusca volti anteprime", False),
            ("vision_presence_only", "Solo presenza/scena (no identità)",
             True),
            ("vision_ocr_enabled", "OCR su immagini/cover", True),
            ("vision_synthetic_augment", "Augmentation sintetica", False),
            ("vision_export_pt", "Esporta modello .pt (torch)", True)]:
        add(_s(key, label, "toggle", default, g))
    add(_s("vision_dataset_dir", "Cartella dataset (classi generiche)",
           "text", "", g))
    add(_s("vision_model_path", "Modello presence/scene", "text", "", g))
    add(_s("vision_backend", "Backend vision", "select", "auto", g,
           options=["auto", "pytorch", "numpy", "opencv-yolo"]))

    # ---- Audio FX & Music --------------------------------------------------
    g = "Audio FX & Musica"
    bands = [31, 62, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    for hz in bands:
        add(_s(f"eq_{hz}hz_gain", f"EQ {hz} Hz", "slider", 0, g,
               min_=-12, max_=12, step=0.5, unit="dB"))
        add(_s(f"eq_{hz}hz_q", f"EQ {hz} Hz Q", "slider", 1.0, g,
               min_=0.3, max_=8, step=0.1))
        add(_s(f"eq_{hz}hz_enabled", f"EQ {hz} Hz attiva", "toggle",
               True, g))
    for key, label, default, lo, hi, step, unit in [
            ("fx_bass_gain", "Bass boost", 0, 0, 15, 0.5, "dB"),
            ("fx_bass_freq", "Frequenza bass shelf", 120, 40, 400, 5, "Hz"),
            ("fx_treble_gain", "Treble", 0, -12, 12, 0.5, "dB"),
            ("fx_reverb_mix", "Riverbero mix", 0.0, 0, 0.9, 0.01, ""),
            ("fx_reverb_decay", "Riverbero decay", 2.2, 0.3, 8, 0.1, "s"),
            ("fx_reverb_predelay", "Riverbero pre-delay", 20, 0, 200, 1, "ms"),
            ("fx_8d_speed", "8D rotazione velocità", 0.12, 0.01, 1, 0.01, "Hz"),
            ("fx_8d_depth", "8D profondità pan", 0.85, 0, 1, 0.01, ""),
            ("fx_stereo_width", "Larghezza stereo", 1.0, 0, 2, 0.05, "x"),
            ("fx_compressor_threshold", "Compressore soglia", -18,
             -48, 0, 1, "dB"),
            ("fx_compressor_ratio", "Compressore ratio", 3, 1, 20, 0.5, ":1"),
            ("fx_limiter_ceiling", "Limiter ceiling", -1, -12, 0, 0.5, "dB"),
            ("fx_normalize_target", "Normalizzazione target", -14,
             -30, -6, 0.5, "LUFS"),
            ("music_volume", "Volume player", 0.85, 0, 1, 0.01, ""),
            ("music_crossfade_s", "Crossfade brani", 2.0, 0, 12, 0.5, "s"),
            ("music_playback_rate", "Velocità riproduzione", 1.0,
             0.5, 2, 0.05, "x"),
            ("music_cache_max_gb", "Cache musica offline max", 8,
             0.5, 200, 0.5, "GB"),
            ("music_reco_diversity", "Diversità raccomandazioni", 0.3,
             0, 1, 0.01, ""),
            ("music_reco_limit", "Brani consigliati", 20, 5, 100, 5, "")]:
        add(_s(key, label, "slider", default, g, min_=lo, max_=hi,
               step=step, unit=unit))
    for key, label, default in [
            ("fx_eq_enabled", "Equalizzatore attivo", True),
            ("fx_bass_enabled", "Bass boost attivo", False),
            ("fx_reverb_enabled", "Riverbero attivo", False),
            ("fx_8d_enabled", "Effetto 8D attivo", False),
            ("fx_compressor_enabled", "Compressore attivo", True),
            ("fx_limiter_enabled", "Limiter attivo", True),
            ("music_shuffle", "Shuffle", False),
            ("music_autoplay_reco", "Autoplay raccomandati a fine coda",
             True),
            ("music_offline_only", "Solo libreria offline/utente", True),
            ("music_lyrics_lookup", "Cerca testi (se licenziati)", False),
            ("music_cover_lookup", "Cover da metadati utente", True),
            ("music_scrobble_local", "Cronologia ascolti locale", True)]:
        add(_s(key, label, "toggle", default, g))
    add(_s("music_cache_dir", "Cartella cache/media offline", "text",
           "~/Documents/VTool/media", g,
           desc="Default Documenti/VTool/media; solo contenuti con "
                "diritti/utente per ascolto offline."))
    add(_s("music_library_dirs", "Cartelle libreria (separate da ;)",
           "text", "~/Documents/VTool/media;~/Music", g))
    add(_s("music_repeat", "Ripetizione", "select", "off", g,
           options=["off", "all", "one"]))
    add(_s("fx_preset", "Preset FX", "select", "flat", g,
           options=["flat", "bass+", "vocal", "lofi", "concert",
                    "8d-party", "night", "custom"]))
    languages = ["it", "fr", "es", "ar", "ru", "uk", "en", "de", "pt",
                 "ja", "ko"]
    for lang in languages:
        add(_s(f"music_lang_{lang}_boost", f"Boost lingua {lang.upper()}",
               "slider", 0.0, g, min_=-1, max_=1, step=0.05))
        add(_s(f"music_lang_{lang}_enabled",
               f"Consiglia brani {lang.upper()}", "toggle", True, g))

    # ---- Party / WebRTC -----------------------------------------------------
    g = "Party & WebRTC"
    for key, label, default, lo, hi, step in [
            ("party_max_members", "Membri massimi party", 12, 2, 64, 1),
            ("party_voice_bitrate_kbps", "Bitrate voce", 48, 8, 128, 4),
            ("party_video_bitrate_kbps", "Bitrate video party", 1500,
             100, 8000, 100),
            ("party_sync_tolerance_s", "Tolleranza sync playback", 1.5,
             0.2, 10, 0.1),
            ("party_chat_history", "Messaggi chat mantenuti", 200,
             20, 2000, 20),
            ("party_code_ttl_h", "Scadenza codice party", 6, 1, 72, 1),
            ("party_jitter_buffer_ms", "Jitter buffer voce", 80, 0, 500, 10),
            ("party_echo_cancellation", "Cancellazione eco (forza)",
             1.0, 0, 1, 0.1)]:
        add(_s(key, label, "slider", default, g, min_=lo, max_=hi,
               step=step))
    for key, label, default in [
            ("party_voice_enabled", "Voce party (WebRTC)", True),
            ("party_video_enabled", "Video party", False),
            ("party_push_to_talk", "Push-to-talk", False),
            ("party_noise_suppression", "Soppressione rumore microfono",
             True),
            ("party_auto_gain", "Auto gain microfono", True),
            ("party_host_relay_chat", "Host relay chat mesh", True),
            ("party_lan_fallback", "Fallback LAN PeerServer", True),
            ("party_public_signaling", "Signaling pubblico PeerJS", True)]:
        add(_s(key, label, "toggle", default, g))
    add(_s("party_nickname", "Nickname party", "text", "Francy", g))
    add(_s("party_signaling_host", "Host signaling PeerJS", "text",
           "0.peerjs.com", g))
    add(_s("party_signaling_port", "Porta signaling", "slider", 443, g,
           min_=1, max_=65535, step=1))
    add(_s("party_stun_server", "Server STUN", "text",
           "stun:stun.l.google.com:19302", g))
    add(_s("party_turn_server", "Server TURN (opzionale)", "text", "", g))

    # ---- Download ------------------------------------------------------------
    g = "Download"
    qualities = ["144", "240", "360", "480", "720", "1080", "1440",
                 "2160", "4320", "audio"]
    for q in qualities:
        add(_s(f"download_quality_{q}_enabled", f"Qualità {q} abilitata",
               "toggle", q not in ("4320",), g))
        add(_s(f"download_quality_{q}_prefer_codec",
               f"Codec preferito {q}", "select", "auto", g,
               options=["auto", "av01", "vp9", "h264", "h265"]))
    for key, label, default, lo, hi, step in [
            ("download_concurrent", "Download simultanei", 2, 1, 8, 1),
            ("download_fragments", "Frammenti paralleli", 4, 1, 16, 1),
            ("download_retries", "Retry download", 5, 0, 20, 1),
            ("download_rate_limit_mbps", "Limite banda (0 illimitato)",
             0, 0, 1000, 5),
            ("download_max_filesize_gb", "Dimensione max file", 0,
             0, 100, 1),
            ("download_subtitle_langs_max", "Lingue sottotitoli max",
             2, 0, 10, 1)]:
        add(_s(key, label, "slider", default, g, min_=lo, max_=hi,
               step=step))
    for key, label, default in [
            ("download_archive", "Archivio anti-duplicati", True),
            ("download_thumbnail", "Salva thumbnail", True),
            ("download_info_json", "Salva info JSON", False),
            ("download_subtitles", "Scarica sottotitoli", False),
            ("download_chapters", "Capitoli come metadati", True),
            ("download_sponsorblock", "SponsorBlock (segmenti)", False),
            ("download_verify_8k", "Verifica 8K reale", True),
            ("download_rights_confirm", "Conferma diritti obbligatoria",
             True)]:
        add(_s(key, label, "toggle", default, g))
    add(_s("download_dir", "Cartella download", "text", "downloads", g))
    add(_s("download_template", "Template nome file", "text",
           "%(title).120s [%(id)s].%(ext)s", g))
    add(_s("download_quality_default", "Qualità default", "select",
           "best", g, options=["best"] + qualities))
    add(_s("download_audio_format", "Formato audio", "select", "mp3", g,
           options=["mp3", "m4a", "opus", "flac", "wav"]))
    add(_s("download_audio_bitrate", "Bitrate audio", "select", "192",
           g, options=["96", "128", "192", "256", "320"]))

    # ---- Cache / Network / Hardware -----------------------------------------
    g = "Cache, Rete & Hardware"
    for key, label, default, lo, hi, step, unit in [
            ("cache_total_max_gb", "Cache totale massima", 16, 1, 500, 1, "GB"),
            ("cache_thumbnail_max_mb", "Cache thumbnail", 512, 16, 8192, 16, "MB"),
            ("cache_search_max_mb", "Cache ricerca", 256, 16, 4096, 16, "MB"),
            ("cache_model_max_gb", "Cache modelli AI", 32, 1, 500, 1, "GB"),
            ("cache_ttl_days", "TTL cache generale", 30, 1, 365, 1, "giorni"),
            ("net_timeout_s", "Timeout rete", 20, 3, 120, 1, "s"),
            ("net_max_connections", "Connessioni simultanee", 8, 1, 64, 1, ""),
            ("net_retry_backoff_s", "Backoff retry base", 0.6, 0.1, 10, 0.1, "s"),
            ("hw_cpu_threads", "Thread CPU (0 auto)", 0, 0, 128, 1, ""),
            ("hw_gpu_index", "Indice GPU", 0, 0, 8, 1, ""),
            ("hw_vram_reserve_gb", "Riserva VRAM sistema", 0.7, 0, 4, 0.1, "GB"),
            ("hw_ram_reserve_gb", "Riserva RAM sistema", 2.0, 0.5, 16, 0.5, "GB"),
            ("hw_ssd_min_free_gb", "Spazio SSD minimo libero", 10, 1, 200, 1, "GB"),
            ("hw_power_limit_w", "Limite potenza GPU (0 off)", 0, 0, 600, 5, "W")]:
        add(_s(key, label, "slider", default, g, min_=lo, max_=hi,
               step=step, unit=unit))
    for key, label, default in [
            ("cache_enabled", "Cache su disco attiva", True),
            ("cache_compress", "Comprimi cache JSON", True),
            ("net_ipv6", "IPv6 preferito", True),
            ("net_proxy_enabled", "Proxy HTTP/SOCKS", False),
            ("hw_gpu_accel", "Accelerazione GPU", True),
            ("hw_cuda_graphs", "CUDA graphs (se supportati)", False),
            ("hw_tensor_cores", "Tensor cores / FP16", True),
            ("hw_nvme_mmap", "mmap pesi da NVMe", True),
            ("hw_all_cores", "Usa tutti i core meno uno", True),
            ("hw_thermal_guard", "Guardia termica (rallenta se caldo)",
             True)]:
        add(_s(key, label, "toggle", default, g))
    add(_s("cache_dir", "Cartella cache", "text", "~/.vtool/cache", g))
    add(_s("net_proxy_url", "URL proxy", "text", "", g))
    add(_s("net_user_agent", "User-Agent personalizzato", "text", "", g))
    add(_s("hw_profile", "Profilo hardware", "select", "12gb-vram", g,
           options=["8gb-ram-6gb-vram", "12gb-vram", "16gb-ram",
                    "cpu-only", "workstation", "custom"]))
    add(_s("hw_storage_tier", "Tier storage modelli", "select", "nvme",
           g, options=["nvme", "ssd", "hdd", "ramdisk"]))

    # ---- Privacy & Security ---------------------------------------------------
    g = "Privacy & Sicurezza"
    for key, label, default in [
            ("privacy_local_only", "Solo locale (niente cloud VTool)",
             True),
            ("privacy_hash_queries", "Hash query nei log", True),
            ("privacy_no_telemetry", "Nessuna telemetria", True),
            ("privacy_clear_history_exit", "Cancella cronologia all'uscita",
             False),
            ("privacy_blur_faces", "Offusca volti nelle anteprime", False),
            ("privacy_strip_exif", "Rimuovi EXIF da upload Lens", True),
            ("privacy_party_e2e_note", "Avviso chat party P2P", True),
            ("security_confirm_external", "Conferma link esterni", True),
            ("security_block_trackers", "Blocca tracker noti", True),
            ("security_sandbox_plugins", "Sandbox plugin", True)]:
        add(_s(key, label, "toggle", default, g))
    for key, label, default, lo, hi, step in [
            ("privacy_history_max", "Cronologia massima voci", 200,
             0, 5000, 50),
            ("privacy_log_retention_days", "Retention log locali", 30,
             1, 365, 1),
            ("security_session_timeout_min", "Timeout sessione UI", 0,
             0, 1440, 5)]:
        add(_s(key, label, "slider", default, g, min_=lo, max_=hi,
               step=step))
    add(_s("privacy_data_dir", "Cartella dati VTool", "text",
           "~/.vtool", g))

    # ---- Chatbot ----------------------------------------------------------------
    g = "Chatbot"
    for key, label, default, lo, hi, step in [
            ("chat_history_max", "Messaggi mantenuti in contesto", 24,
             2, 200, 2),
            ("chat_attachment_max_mb", "Allegato massimo", 80, 1, 500, 1),
            ("chat_image_max_px", "Lato max immagine allegata", 1568,
             256, 4096, 64),
            ("chat_typing_speed", "Velocità indicatore typing", 1.0,
             0.2, 3, 0.1),
            ("chat_suggestion_count", "Suggerimenti rapidi", 4, 0, 12, 1)]:
        add(_s(key, label, "slider", default, g, min_=lo, max_=hi,
               step=step))
    for key, label, default in [
            ("chat_enter_to_send", "Invio con Enter", True),
            ("chat_show_citations", "Mostra citazioni RAG", True),
            ("chat_music_help", "Aiuto brani (foto/OCR/reverse)", True),
            ("chat_voice_input", "Input vocale (browser)", False),
            ("chat_tts_answers", "Leggi risposte (TTS)", False),
            ("chat_dark_theme", "Tema nero chatbot", True),
            ("chat_no_login", "Nessun login richiesto", True)]:
        add(_s(key, label, "toggle", default, g))
    add(_s("chat_persona", "Personalità chatbot", "select", "amichevole",
           g, options=["amichevole", "tecnico", "conciso", "dj",
                       "detective-musicale"]))

    g = "Scorciatoie"
    for key, label, default in [
            ("shortcut_search", "Focus ricerca", "/"),
            ("shortcut_chat", "Apri chatbot", "c"),
            ("shortcut_music", "Apri musica", "m"),
            ("shortcut_party", "Apri party", "p"),
            ("shortcut_settings", "Apri impostazioni", ","),
            ("shortcut_play_pause", "Play/pausa musica", "Space"),
            ("shortcut_next_track", "Brano successivo", "n"),
            ("shortcut_mute_party", "Muta microfono party", "v"),
            ("shortcut_theme_cycle", "Cambia tema", "t"),
            ("shortcut_help", "Aiuto scorciatoie", "?")]:
        add(_s(key, label, "text", default, g))

    # Deduplicate defensively, keep first definition.
    seen, unique = set(), []
    for item in items:
        if item["key"] not in seen:
            seen.add(item["key"])
            unique.append(item)
    return unique


def _validate(item: dict, value):
    type_ = item["type"]
    if type_ == "toggle":
        return bool(value)
    if type_ == "slider":
        try:
            number = float(value)
        except (TypeError, ValueError):
            return item["default"]
        number = max(item.get("min", number),
                     min(item.get("max", number), number))
        return int(number) if float(item["default"]).is_integer() \
            and float(item.get("step", 1)).is_integer() else round(number, 6)
    if type_ == "select":
        return value if value in item.get("options", []) \
            else item["default"]
    if type_ == "color":
        text = str(value or "")
        if len(text) != 7 or not text.startswith("#"):
            return item["default"]
        try:
            r, g, b = (int(text[i:i + 2], 16) for i in (1, 3, 5))
        except ValueError:
            return item["default"]
        # Monochrome UI: any stored/picked color becomes neutral gray.
        y = round(0.2126 * r + 0.7152 * g + 0.0722 * b)
        return f"#{y:02x}{y:02x}{y:02x}"
    return str(value)[:500]


def load_extended(path: str | Path | None = None) -> dict:
    schema = build_schema()
    stored = {}
    target = Path(path).expanduser() if path else DEFAULT_PATH
    try:
        stored = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stored = {}
    values = {item["key"]: _validate(item, stored.get(
        item["key"], item["default"])) for item in schema}
    groups: dict[str, list[dict]] = {}
    for item in schema:
        groups.setdefault(item["group"], []).append(
            {**item, "value": values[item["key"]]})
    return {"count": len(schema), "values": values,
            "groups": [{"name": name, "settings": settings}
                       for name, settings in groups.items()],
            "path": str(target)}


def save_extended(patch: dict, path: str | Path | None = None) -> dict:
    schema = {item["key"]: item for item in build_schema()}
    current = load_extended(path)["values"]
    applied, ignored = {}, []
    for key, value in (patch or {}).items():
        if key in schema:
            current[key] = _validate(schema[key], value)
            applied[key] = current[key]
        else:
            ignored.append(key)
    target = Path(path).expanduser() if path else DEFAULT_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(current, indent=1, ensure_ascii=False),
                   encoding="utf-8")
    tmp.replace(target)
    return {"ok": True, "applied": applied, "ignored": ignored,
            "count": len(schema), "path": str(target)}


def search_schema(query: str) -> dict:
    q = (query or "").strip().lower()
    schema = build_schema()
    hits = [item for item in schema
            if not q or q in item["key"].lower()
            or q in item["label"].lower()
            or q in item["group"].lower()
            or q in item.get("description", "").lower()]
    return {"query": query, "count": len(hits), "settings": hits}
