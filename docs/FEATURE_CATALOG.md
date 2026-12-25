# VTool 6.5.1.0 — Catalogo funzionalità e impostazioni

Totale voci: **481** (75 funzionalità + 406 impostazioni).

Stati: `implemented` = collegato e testato · `config` = persistente validato, effetto nel modulo che lo legge · `planned` = dichiarato, non ancora fatto.

Conteggi per stato: {'implemented': 127, 'planned': 9, 'config': 345}

> implemented=collegato/testato, config=persistente validato, planned=dichiarato non fatto. 'Migliaia siti' e GPU wgpu reale sono planned, non promessi come presenti.

## Funzionalità

### Ricerca

- `implemented` Ricerca multi-provider API pubbliche
- `implemented` Query expansion IT/EN sinonimi/frase/intitle
- `implemented` Fan-out provider pesato con budget
- `implemented` Rerank MMR anti-duplicati + explain
- `implemented` Ricerca espansa paginata parallela
- `implemented` Match % spiegato per risultato
- `implemented` Anteprima thumbnail/preview/embed
- `implemented` Registro provider + extractor yt-dlp installati
- `implemented` core/vtool_dlp wrapper cache/retry/format scoring
- `implemented` Vector search embedding metadati (heyvector-style, originale)
- `implemented` Ricerca immagini multi-sorgente
- `implemented` Lens OCR/oggetti generici (no identità)
- `planned` Migliaia di siti garantiti
### AI

- `implemented` RL ensemble bandit+DQN+PPO Hedge/UCB/replay
- `implemented` Feedback utente che aggiorna pesi RL
- `implemented` A/B logging query hashata
- `implemented` Chatbot locale Qwen via Ollama/Unsloth/llama.cpp
- `implemented` Router intenti PyTorch/NumPy locale
- `implemented` Vision presenza persona/scena, training 400-600 img
- `implemented` Chunking video 10-15min+ per vision locale
- `implemented` Auto-tune GGUF/AWQ profili RAM/VRAM
- `planned` Riconoscimento facciale / identificazione persone
- `config` Modelli locali catalogo tipo Strata (config utente)
### Musica

- `implemented` Player offline libreria utente + cache configurabile
- `implemented` Playlist/coda/like persistenti UI
- `implemented` FX WebAudio EQ10/bass/reverb/8D
- `implemented` Raccomandazione embedding metadati + feedback
- `implemented` Catalogo schema 440 brani 11 lingue (metadati)
- `implemented` Identifica brano da foto/OCR/testo
- `planned` Audio copyrighted nel catalogo
### Party

- `implemented` Party codice invito + chat relay
- `implemented` WebRTC PeerJS data/voce + fallback LAN
### Integrazioni

- `implemented` MCP server stdio 10 tool
- `implemented` Config Claude/Claude Code/Codex/Gemini
### Compositing

- `implemented` Crate Rust vtool-composite node graph
- `implemented` Layer/timeline/keyframe/easing
- `implemented` Maschere feather + blend modes
- `implemented` Blur/bloom/glow/chromatic/vignette/grade
- `implemented` Transform 3D camera prospettica
- `implemented` Render frame PPM/PNG CPU
- `planned` Backend wgpu GPU reale
- `implemented` Timeline multi-traccia vera: split/trim/ripple/roll/slip/slide, snap magnetico, compound/precomp, marker, link A/V, speed ramp/freeze, history undo (Rust timeline.rs)
- `implemented` Keyframe ogni parametro bezier/easing + derivata graph editor (Rust keyframe.rs)
- `implemented` OpenTimelineIO export/import round-trip, EDL CMX3600 in/out, FCPXML export, SVG shape import (Rust otio.rs/formats.rs)
- `implemented` Progetto .vtoolproj JSON completo + demo multi-traccia + preset proprietà (Rust project.rs)
- `implemented` Audio DSP: mixer, EQ 6 bande biquad, compressore/multibanda, fade, metering, silence/VAD energia (Rust audio.rs)
- `implemented` Colore: lift/gamma/gain, curve RGB, qualifier HSL, LUT .cube, scopes waveform/parade/vectorscope (Rust color.rs)
- `implemented` Effetti AE-like Rust: fractal noise, cell, flare, displacement, echo, block dissolve, gradient wipe, cartoon, caustics, shatter base, liquify, chroma key, titoli bitmap (Rust effects.rs)
- `implemented` Node compositing DAG tipizzato con cache e serializzazione (Rust nodes.rs)
- `implemented` Scene 3D: matrici 4x4, parenting/null, camera focale/DOF, luci/ombre approssimate, estrusione, motion blur shutter (Rust scene3d.rs)
- `implemented` PSD lettura reale layer raw/RLE + export PNG layer CLI (Rust psd.rs)
- `implemented` Espressioni wiggle/loopOut/linear/ease parser proprio (Rust expressions.rs)
- `implemented` Media probe PNG/JPEG/PPM/WAV + waveform WAV + thumbnail (Rust media.rs)
- `implemented` Render multi-traccia timeline con transizioni/cache LRU/proxy/preset export (Rust render.rs)
- `implemented` Core FX C++20: particelle, fractal noise, warp/liquify/puppet, keyer/spill, luci/DOF, estrusione (native/vtool_fx.hpp)
- `implemented` FFI C ABI vtool_ffi + bridge Python ctypes con fallback + wrapper Rust feature ffi (native/vtool_ffi.h, vtool/native_bridge.py)
- `implemented` Pack manager pacchetti opzionali: manifest, SHA-256 proprio, piano budget, stato installato (Rust packs.rs)
- `planned` Pacchetti grandi pubblicati (FFmpeg/modelli AI/template come asset release separati, manifest planned)
- `planned` Rotoscopio AI matting e tracking planare professionale
- `planned` Decode/encode video reale nel motore (FFmpeg opzionale), export MP4 dal compositor
### Immagine

- `implemented` Strumenti immagine brush/eraser/clone/fill/selection
### Compositing

- `implemented` UI Vue timeline/nodi compositing
- `implemented` UI editor timeline completo: preview canvas, drag/trim/split/ripple, keyframe lane, catalogo effetti 62 voci ricercabile, preset one-click, mixer, import PSD/OTIO/progetto, export OTIO/EDL/FCPXML/progetto/PNG, tab Nodi e 3D, pannello Pacchetti
- `planned` Export video MP4 dal compositor Rust
### CLI

- `implemented` CLI Rust search/download/music/party/composite/ai/settings
- `implemented` CLI timeline-demo/info/render, otio-export/import, psd-info/psd-layers, formats, packs list/plan/verify
### Piattaforme

- `implemented` Profilo Windows CMD/PowerShell
- `implemented` Profilo Linux
- `config` Profilo Raspberry aarch64 (docs+lite)
- `config` Profilo VM senza GPU
- `config` Profilo mini 854x480
- `planned` Profilo PSP lite no_std-friendly (non testato PSP)
### Brand

- `implemented` Logo ufficiale SVG/PNG/ICO generabile
### UI

- `implemented` Temi personalizzabili UI
- `implemented` 406 impostazioni cercabili persistenti

## Impostazioni (406, cercabili in UI)

### UI & Temi

- `implemented` Tema preset (`theme_preset`, select)
- `implemented` Colore accento (`theme_accent`, color)
- `implemented` Colore accento 2 (`theme_accent2`, color)
- `implemented` Colore accento 3 (`theme_accent3`, color)
- `implemented` Colore sfondo (`theme_bg`, color)
- `implemented` Colore superfici (`theme_surface`, color)
- `implemented` Colore testo (`theme_text`, color)
- `implemented` Colore testo secondario (`theme_muted`, color)
- `implemented` Raggio angoli card (`ui_radius`, slider)
- `config` Blur vetro (glass) (`ui_glass_blur`, slider)
- `config` Opacità superfici (`ui_glass_opacity`, slider)
- `config` Scala font (`ui_font_scale`, slider)
- `config` Larghezza minima card (`ui_card_min_width`, slider)
- `config` Velocità animazioni (`ui_animation_speed`, slider)
- `config` Intensità glow sfondo (`ui_orb_intensity`, slider)
- `config` Opacità griglia sfondo (`ui_grid_opacity`, slider)
- `config` Profondità ombre (`ui_shadow_depth`, slider)
- `config` Larghezza sidebar chat (`ui_sidebar_width`, slider)
- `config` Animazioni UI (`ui_animations`, toggle)
- `config` Riduci movimento (`ui_reduce_motion`, toggle)
- `config` Modalità compatta (`ui_compact`, toggle)
- `config` Mostra breakdown score (`ui_show_breakdown`, toggle)
- `config` Mostra piano di ricerca (`ui_show_plan`, toggle)
- `config` Cronologia ricerche (`ui_show_history`, toggle)
- `config` Conferma prima download (`ui_confirm_download`, toggle)
- `config` Notifiche toast (`ui_toasts`, toggle)
- `config` Suoni interfaccia (`ui_sounds`, toggle)
- `config` Scorciatoie tastiera (`ui_keyboard_shortcuts`, toggle)
- `config` Lingua interfaccia (`ui_language`, select)
- `config` Densità layout (`ui_density`, select)
### Ricerca

- `config` Risultati per ricerca (`search_limit`, slider)
- `config` Budget fan-out provider (`search_budget`, slider)
- `config` Varianti query massime (`search_max_variants`, slider)
- `config` MMR lambda (rilevanza↔diversità) (`search_mmr_lambda`, slider)
- `config` Cap morbido per provider (`search_provider_cap`, slider)
- `config` Timeout provider (`search_timeout_s`, slider)
- `config` Retry provider (`search_retry_attempts`, slider)
- `config` TTL cache ricerca (`search_cache_ttl_h`, slider)
- `config` Score minimo mostrato (`search_min_score`, slider)
- `config` Peso visione massimo (`search_vision_weight_max`, slider)
- `config` Deep search di default (`search_deep_default`, toggle)
- `config` Espansione sinonimi IT↔EN (`search_synonyms`, toggle)
- `config` Variante intitle: (`search_intitle`, toggle)
- `config` Variante frase esatta (`search_phrase`, toggle)
- `config` Esclusioni automatiche (game) (`search_negatives`, toggle)
- `config` Dedup fuzzy titoli (`search_dedup_fuzzy`, toggle)
- `config` Analisi thumbnail (vision) (`search_vision_enrich`, toggle)
- `config` Filtro contenuti sensibili (`search_safe`, toggle)
- `config` Cache risultati su disco (`search_cache_enabled`, toggle)
- `config` Spiegazioni score dettagliate (`search_explain`, toggle)
- `config` Motore scoring (`search_engine`, select)
- `config` Ordinamento default (`search_sort_default`, select)
- `config` Provider youtube (`provider_youtube_enabled`, toggle)
- `config` Peso youtube (`provider_youtube_weight`, slider)
- `config` Limite risultati youtube (`provider_youtube_limit`, slider)
- `config` Timeout youtube (`provider_youtube_timeout_s`, slider)
- `config` Provider dailymotion (`provider_dailymotion_enabled`, toggle)
- `config` Peso dailymotion (`provider_dailymotion_weight`, slider)
- `config` Limite risultati dailymotion (`provider_dailymotion_limit`, slider)
- `config` Timeout dailymotion (`provider_dailymotion_timeout_s`, slider)
- `config` Provider archive (`provider_archive_enabled`, toggle)
- `config` Peso archive (`provider_archive_weight`, slider)
- `config` Limite risultati archive (`provider_archive_limit`, slider)
- `config` Timeout archive (`provider_archive_timeout_s`, slider)
- `config` Provider commons (`provider_commons_enabled`, toggle)
- `config` Peso commons (`provider_commons_weight`, slider)
- `config` Limite risultati commons (`provider_commons_limit`, slider)
- `config` Timeout commons (`provider_commons_timeout_s`, slider)
- `config` Provider soundcloud (`provider_soundcloud_enabled`, toggle)
- `config` Peso soundcloud (`provider_soundcloud_weight`, slider)
- `config` Limite risultati soundcloud (`provider_soundcloud_limit`, slider)
- `config` Timeout soundcloud (`provider_soundcloud_timeout_s`, slider)
- `config` Provider peertube (`provider_peertube_enabled`, toggle)
- `config` Peso peertube (`provider_peertube_weight`, slider)
- `config` Limite risultati peertube (`provider_peertube_limit`, slider)
- `config` Timeout peertube (`provider_peertube_timeout_s`, slider)
- `config` Provider vimeo (`provider_vimeo_enabled`, toggle)
- `config` Peso vimeo (`provider_vimeo_weight`, slider)
- `config` Limite risultati vimeo (`provider_vimeo_limit`, slider)
- `config` Timeout vimeo (`provider_vimeo_timeout_s`, slider)
- `config` Provider twitch (`provider_twitch_enabled`, toggle)
- `config` Peso twitch (`provider_twitch_weight`, slider)
- `config` Limite risultati twitch (`provider_twitch_limit`, slider)
- `config` Timeout twitch (`provider_twitch_timeout_s`, slider)
- `config` Provider tiktok (`provider_tiktok_enabled`, toggle)
- `config` Peso tiktok (`provider_tiktok_weight`, slider)
- `config` Limite risultati tiktok (`provider_tiktok_limit`, slider)
- `config` Timeout tiktok (`provider_tiktok_timeout_s`, slider)
- `config` Provider nasa (`provider_nasa_enabled`, toggle)
- `config` Peso nasa (`provider_nasa_weight`, slider)
- `config` Limite risultati nasa (`provider_nasa_limit`, slider)
- `config` Timeout nasa (`provider_nasa_timeout_s`, slider)
- `config` Provider loc (`provider_loc_enabled`, toggle)
- `config` Peso loc (`provider_loc_weight`, slider)
- `config` Limite risultati loc (`provider_loc_limit`, slider)
- `config` Timeout loc (`provider_loc_timeout_s`, slider)
- `config` Provider openverse (`provider_openverse_enabled`, toggle)
- `config` Peso openverse (`provider_openverse_weight`, slider)
- `config` Limite risultati openverse (`provider_openverse_limit`, slider)
- `config` Timeout openverse (`provider_openverse_timeout_s`, slider)
- `config` Provider europeana (`provider_europeana_enabled`, toggle)
- `config` Peso europeana (`provider_europeana_weight`, slider)
- `config` Limite risultati europeana (`provider_europeana_limit`, slider)
- `config` Timeout europeana (`provider_europeana_timeout_s`, slider)
- `config` Provider bilibili (`provider_bilibili_enabled`, toggle)
- `config` Peso bilibili (`provider_bilibili_weight`, slider)
- `config` Limite risultati bilibili (`provider_bilibili_limit`, slider)
- `config` Timeout bilibili (`provider_bilibili_timeout_s`, slider)
### Ranking & RL

- `config` Hedge eta (adattamento pesi) (`rl_eta`, slider)
- `config` Coefficiente esplorazione UCB (`rl_ucb_c`, slider)
- `config` Epsilon DQN iniziale (`rl_epsilon`, slider)
- `config` Epsilon minimo (`rl_epsilon_min`, slider)
- `config` Decay epsilon (`rl_epsilon_decay`, slider)
- `config` Gamma sconto RL (`rl_gamma`, slider)
- `config` Learning rate DQN/PPO (`rl_lr`, slider)
- `config` Capacità replay buffer (`rl_replay_capacity`, slider)
- `config` Priorità replay alpha (`rl_replay_alpha`, slider)
- `config` Importance sampling beta (`rl_replay_beta`, slider)
- `config` Intensità training (`rl_training_intensity`, slider)
- `config` Reward download (`rl_reward_download`, slider)
- `config` Reward like (`rl_reward_like`, slider)
- `config` Reward dislike (`rl_reward_dislike`, slider)
- `config` Reward skip (`rl_reward_skip`, slider)
- `config` Clip bonus ensemble (`rl_bonus_clip`, slider)
- `config` BM25 k1 (`scoring_bm25_k1`, slider)
- `config` BM25 b (`scoring_bm25_b`, slider)
- `config` Centro calibrazione sigmoide (`scoring_sigmoid_center`, slider)
- `config` Dimensione max log A/B (`ab_log_max_mb`, slider)
- `config` Ensemble Bandit+DQN+PPO (`rl_ensemble_enabled`, toggle)
- `config` Propaga feedback ai membri (`rl_propagate_feedback`, toggle)
- `config` A/B logging stable vs beta (`rl_ab_logging`, toggle)
- `config` Salva query in chiaro nel log A/B (`rl_ab_store_query`, toggle)
- `config` Training automatico dai feedback (`rl_auto_train`, toggle)
- `config` Mostra voti membri ensemble (`rl_explain_votes`, toggle)
- `config` Motore RL principale (`rl_engine`, select)
- `config` Profilo RL attivo (`rl_profile`, text)
### AI Locale

- `config` Endpoint Ollama/llama.cpp (`llm_endpoint`, text)
- `config` Modello chat (id locale) (`llm_model`, text)
- `config` Modello vision (id locale) (`llm_vision_model`, text)
- `config` System prompt chatbot (`llm_system_prompt`, text)
- `config` Cartella cache modelli SSD (`llm_cache_dir`, text)
- `config` Tipo endpoint (`llm_kind`, select)
- `config` Profilo hardware (`llm_profile`, select)
- `config` Formato quantizzazione (`llm_format`, select)
- `config` Quantizzazione preferita (`llm_quant`, select)
- `config` Contesto (token) (`llm_context`, slider)
- `config` Temperatura (`llm_temperature`, slider)
- `config` Top-p (`llm_top_p`, slider)
- `config` Top-k (`llm_top_k`, slider)
- `config` Repeat penalty (`llm_repeat_penalty`, slider)
- `config` Token massimi risposta (`llm_max_tokens`, slider)
- `config` Timeout modello (`llm_timeout_s`, slider)
- `config` Layer GPU (-1 auto) (`llm_gpu_layers`, slider)
- `config` Thread CPU (0 auto core-1) (`llm_threads`, slider)
- `config` Batch (`llm_batch`, slider)
- `config` Micro-batch (`llm_ubatch`, slider)
- `config` Budget VRAM (`llm_vram_gb`, slider)
- `config` Budget RAM (`llm_ram_gb`, slider)
- `config` Chunk video vision (`llm_video_chunk_s`, slider)
- `config` Overlap chunk video (`llm_video_overlap_s`, slider)
- `config` Frame per chunk (0 auto) (`llm_video_frames_per_chunk`, slider)
- `config` Documenti RAG per risposta (`llm_rag_top_k`, slider)
- `config` Cache AI su SSD (`llm_cache_max_mb`, slider)
- `config` Modello locale abilitato (`llm_enabled`, toggle)
- `config` Flash attention (`llm_flash_attention`, toggle)
- `config` mmap pesi da SSD/NVMe (`llm_mmap`, toggle)
- `config` mlock (blocca in RAM) (`llm_mlock`, toggle)
- `config` Prompt cache (`llm_prompt_cache`, toggle)
- `config` KV cache quantizzata q8_0 (`llm_kv_quant`, toggle)
- `config` RAG su risultati ricerca (`llm_rag_enabled`, toggle)
- `config` Fallback RAG se modello offline (`llm_rag_fallback`, toggle)
- `config` Streaming risposte (`llm_streaming`, toggle)
- `config` Vision immagini/frame (`llm_vision_enabled`, toggle)
- `config` Mai download automatico pesi (`llm_never_download`, toggle)
### Vision & Training

- `config` Confidenza minima detection (`vision_confidence_min`, slider)
- `config` Dimensione thumbnail analisi (`vision_thumbnail_size`, slider)
- `config` Epoche training vision (`vision_train_epochs`, slider)
- `config` Learning rate vision (`vision_train_lr`, slider)
- `config` Batch training vision (`vision_batch_size`, slider)
- `config` Quota validazione dataset (`vision_val_ratio`, slider)
- `config` Target immagini dataset (`vision_dataset_target`, slider)
- `config` Probabilità flip augmentation (`vision_augment_flip`, slider)
- `config` Dropout CNN (`vision_dropout`, slider)
- `config` FPS campionamento frame (`vision_frame_sample_fps`, slider)
- `config` Analisi vision abilitata (`vision_enabled`, toggle)
- `config` Offusca volti anteprime (`vision_blur_faces`, toggle)
- `config` Solo presenza/scena (no identità) (`vision_presence_only`, toggle)
- `config` OCR su immagini/cover (`vision_ocr_enabled`, toggle)
- `config` Augmentation sintetica (`vision_synthetic_augment`, toggle)
- `config` Esporta modello .pt (torch) (`vision_export_pt`, toggle)
- `config` Cartella dataset (classi generiche) (`vision_dataset_dir`, text)
- `config` Modello presence/scene (`vision_model_path`, text)
- `config` Backend vision (`vision_backend`, select)
### Audio FX & Musica

- `config` EQ 31 Hz (`eq_31hz_gain`, slider)
- `config` EQ 31 Hz Q (`eq_31hz_q`, slider)
- `config` EQ 31 Hz attiva (`eq_31hz_enabled`, toggle)
- `config` EQ 62 Hz (`eq_62hz_gain`, slider)
- `config` EQ 62 Hz Q (`eq_62hz_q`, slider)
- `config` EQ 62 Hz attiva (`eq_62hz_enabled`, toggle)
- `config` EQ 125 Hz (`eq_125hz_gain`, slider)
- `config` EQ 125 Hz Q (`eq_125hz_q`, slider)
- `config` EQ 125 Hz attiva (`eq_125hz_enabled`, toggle)
- `config` EQ 250 Hz (`eq_250hz_gain`, slider)
- `config` EQ 250 Hz Q (`eq_250hz_q`, slider)
- `config` EQ 250 Hz attiva (`eq_250hz_enabled`, toggle)
- `config` EQ 500 Hz (`eq_500hz_gain`, slider)
- `config` EQ 500 Hz Q (`eq_500hz_q`, slider)
- `config` EQ 500 Hz attiva (`eq_500hz_enabled`, toggle)
- `config` EQ 1000 Hz (`eq_1000hz_gain`, slider)
- `config` EQ 1000 Hz Q (`eq_1000hz_q`, slider)
- `config` EQ 1000 Hz attiva (`eq_1000hz_enabled`, toggle)
- `config` EQ 2000 Hz (`eq_2000hz_gain`, slider)
- `config` EQ 2000 Hz Q (`eq_2000hz_q`, slider)
- `config` EQ 2000 Hz attiva (`eq_2000hz_enabled`, toggle)
- `config` EQ 4000 Hz (`eq_4000hz_gain`, slider)
- `config` EQ 4000 Hz Q (`eq_4000hz_q`, slider)
- `config` EQ 4000 Hz attiva (`eq_4000hz_enabled`, toggle)
- `config` EQ 8000 Hz (`eq_8000hz_gain`, slider)
- `config` EQ 8000 Hz Q (`eq_8000hz_q`, slider)
- `config` EQ 8000 Hz attiva (`eq_8000hz_enabled`, toggle)
- `config` EQ 16000 Hz (`eq_16000hz_gain`, slider)
- `config` EQ 16000 Hz Q (`eq_16000hz_q`, slider)
- `config` EQ 16000 Hz attiva (`eq_16000hz_enabled`, toggle)
- `implemented` Bass boost (`fx_bass_gain`, slider)
- `implemented` Frequenza bass shelf (`fx_bass_freq`, slider)
- `implemented` Treble (`fx_treble_gain`, slider)
- `implemented` Riverbero mix (`fx_reverb_mix`, slider)
- `implemented` Riverbero decay (`fx_reverb_decay`, slider)
- `implemented` Riverbero pre-delay (`fx_reverb_predelay`, slider)
- `implemented` 8D rotazione velocità (`fx_8d_speed`, slider)
- `implemented` 8D profondità pan (`fx_8d_depth`, slider)
- `implemented` Larghezza stereo (`fx_stereo_width`, slider)
- `implemented` Compressore soglia (`fx_compressor_threshold`, slider)
- `implemented` Compressore ratio (`fx_compressor_ratio`, slider)
- `implemented` Limiter ceiling (`fx_limiter_ceiling`, slider)
- `implemented` Normalizzazione target (`fx_normalize_target`, slider)
- `config` Volume player (`music_volume`, slider)
- `config` Crossfade brani (`music_crossfade_s`, slider)
- `config` Velocità riproduzione (`music_playback_rate`, slider)
- `implemented` Cache musica offline max (`music_cache_max_gb`, slider)
- `config` Diversità raccomandazioni (`music_reco_diversity`, slider)
- `config` Brani consigliati (`music_reco_limit`, slider)
- `implemented` Equalizzatore attivo (`fx_eq_enabled`, toggle)
- `implemented` Bass boost attivo (`fx_bass_enabled`, toggle)
- `implemented` Riverbero attivo (`fx_reverb_enabled`, toggle)
- `implemented` Effetto 8D attivo (`fx_8d_enabled`, toggle)
- `implemented` Compressore attivo (`fx_compressor_enabled`, toggle)
- `implemented` Limiter attivo (`fx_limiter_enabled`, toggle)
- `config` Shuffle (`music_shuffle`, toggle)
- `config` Autoplay raccomandati a fine coda (`music_autoplay_reco`, toggle)
- `config` Solo libreria offline/utente (`music_offline_only`, toggle)
- `config` Cerca testi (se licenziati) (`music_lyrics_lookup`, toggle)
- `config` Cover da metadati utente (`music_cover_lookup`, toggle)
- `config` Cronologia ascolti locale (`music_scrobble_local`, toggle)
- `implemented` Cartella cache/media offline (`music_cache_dir`, text)
- `config` Cartelle libreria (separate da ;) (`music_library_dirs`, text)
- `config` Ripetizione (`music_repeat`, select)
- `implemented` Preset FX (`fx_preset`, select)
- `config` Boost lingua IT (`music_lang_it_boost`, slider)
- `config` Consiglia brani IT (`music_lang_it_enabled`, toggle)
- `config` Boost lingua FR (`music_lang_fr_boost`, slider)
- `config` Consiglia brani FR (`music_lang_fr_enabled`, toggle)
- `config` Boost lingua ES (`music_lang_es_boost`, slider)
- `config` Consiglia brani ES (`music_lang_es_enabled`, toggle)
- `config` Boost lingua AR (`music_lang_ar_boost`, slider)
- `config` Consiglia brani AR (`music_lang_ar_enabled`, toggle)
- `config` Boost lingua RU (`music_lang_ru_boost`, slider)
- `config` Consiglia brani RU (`music_lang_ru_enabled`, toggle)
- `config` Boost lingua UK (`music_lang_uk_boost`, slider)
- `config` Consiglia brani UK (`music_lang_uk_enabled`, toggle)
- `config` Boost lingua EN (`music_lang_en_boost`, slider)
- `config` Consiglia brani EN (`music_lang_en_enabled`, toggle)
- `config` Boost lingua DE (`music_lang_de_boost`, slider)
- `config` Consiglia brani DE (`music_lang_de_enabled`, toggle)
- `config` Boost lingua PT (`music_lang_pt_boost`, slider)
- `config` Consiglia brani PT (`music_lang_pt_enabled`, toggle)
- `config` Boost lingua JA (`music_lang_ja_boost`, slider)
- `config` Consiglia brani JA (`music_lang_ja_enabled`, toggle)
- `config` Boost lingua KO (`music_lang_ko_boost`, slider)
- `config` Consiglia brani KO (`music_lang_ko_enabled`, toggle)
### Party & WebRTC

- `implemented` Membri massimi party (`party_max_members`, slider)
- `implemented` Bitrate voce (`party_voice_bitrate_kbps`, slider)
- `implemented` Bitrate video party (`party_video_bitrate_kbps`, slider)
- `implemented` Tolleranza sync playback (`party_sync_tolerance_s`, slider)
- `implemented` Messaggi chat mantenuti (`party_chat_history`, slider)
- `implemented` Scadenza codice party (`party_code_ttl_h`, slider)
- `implemented` Jitter buffer voce (`party_jitter_buffer_ms`, slider)
- `implemented` Cancellazione eco (forza) (`party_echo_cancellation`, slider)
- `implemented` Voce party (WebRTC) (`party_voice_enabled`, toggle)
- `implemented` Video party (`party_video_enabled`, toggle)
- `implemented` Push-to-talk (`party_push_to_talk`, toggle)
- `implemented` Soppressione rumore microfono (`party_noise_suppression`, toggle)
- `implemented` Auto gain microfono (`party_auto_gain`, toggle)
- `implemented` Host relay chat mesh (`party_host_relay_chat`, toggle)
- `implemented` Fallback LAN PeerServer (`party_lan_fallback`, toggle)
- `implemented` Signaling pubblico PeerJS (`party_public_signaling`, toggle)
- `implemented` Nickname party (`party_nickname`, text)
- `implemented` Host signaling PeerJS (`party_signaling_host`, text)
- `implemented` Porta signaling (`party_signaling_port`, slider)
- `implemented` Server STUN (`party_stun_server`, text)
- `implemented` Server TURN (opzionale) (`party_turn_server`, text)
### Download

- `config` Qualità 144 abilitata (`download_quality_144_enabled`, toggle)
- `config` Codec preferito 144 (`download_quality_144_prefer_codec`, select)
- `config` Qualità 240 abilitata (`download_quality_240_enabled`, toggle)
- `config` Codec preferito 240 (`download_quality_240_prefer_codec`, select)
- `config` Qualità 360 abilitata (`download_quality_360_enabled`, toggle)
- `config` Codec preferito 360 (`download_quality_360_prefer_codec`, select)
- `config` Qualità 480 abilitata (`download_quality_480_enabled`, toggle)
- `config` Codec preferito 480 (`download_quality_480_prefer_codec`, select)
- `config` Qualità 720 abilitata (`download_quality_720_enabled`, toggle)
- `config` Codec preferito 720 (`download_quality_720_prefer_codec`, select)
- `config` Qualità 1080 abilitata (`download_quality_1080_enabled`, toggle)
- `config` Codec preferito 1080 (`download_quality_1080_prefer_codec`, select)
- `config` Qualità 1440 abilitata (`download_quality_1440_enabled`, toggle)
- `config` Codec preferito 1440 (`download_quality_1440_prefer_codec`, select)
- `config` Qualità 2160 abilitata (`download_quality_2160_enabled`, toggle)
- `config` Codec preferito 2160 (`download_quality_2160_prefer_codec`, select)
- `config` Qualità 4320 abilitata (`download_quality_4320_enabled`, toggle)
- `config` Codec preferito 4320 (`download_quality_4320_prefer_codec`, select)
- `config` Qualità audio abilitata (`download_quality_audio_enabled`, toggle)
- `config` Codec preferito audio (`download_quality_audio_prefer_codec`, select)
- `config` Download simultanei (`download_concurrent`, slider)
- `config` Frammenti paralleli (`download_fragments`, slider)
- `config` Retry download (`download_retries`, slider)
- `config` Limite banda (0 illimitato) (`download_rate_limit_mbps`, slider)
- `config` Dimensione max file (`download_max_filesize_gb`, slider)
- `config` Lingue sottotitoli max (`download_subtitle_langs_max`, slider)
- `config` Archivio anti-duplicati (`download_archive`, toggle)
- `config` Salva thumbnail (`download_thumbnail`, toggle)
- `config` Salva info JSON (`download_info_json`, toggle)
- `config` Scarica sottotitoli (`download_subtitles`, toggle)
- `config` Capitoli come metadati (`download_chapters`, toggle)
- `config` SponsorBlock (segmenti) (`download_sponsorblock`, toggle)
- `config` Verifica 8K reale (`download_verify_8k`, toggle)
- `config` Conferma diritti obbligatoria (`download_rights_confirm`, toggle)
- `config` Cartella download (`download_dir`, text)
- `config` Template nome file (`download_template`, text)
- `config` Qualità default (`download_quality_default`, select)
- `config` Formato audio (`download_audio_format`, select)
- `config` Bitrate audio (`download_audio_bitrate`, select)
### Cache, Rete & Hardware

- `config` Cache totale massima (`cache_total_max_gb`, slider)
- `config` Cache thumbnail (`cache_thumbnail_max_mb`, slider)
- `config` Cache ricerca (`cache_search_max_mb`, slider)
- `config` Cache modelli AI (`cache_model_max_gb`, slider)
- `config` TTL cache generale (`cache_ttl_days`, slider)
- `config` Timeout rete (`net_timeout_s`, slider)
- `config` Connessioni simultanee (`net_max_connections`, slider)
- `config` Backoff retry base (`net_retry_backoff_s`, slider)
- `config` Thread CPU (0 auto) (`hw_cpu_threads`, slider)
- `config` Indice GPU (`hw_gpu_index`, slider)
- `config` Riserva VRAM sistema (`hw_vram_reserve_gb`, slider)
- `config` Riserva RAM sistema (`hw_ram_reserve_gb`, slider)
- `config` Spazio SSD minimo libero (`hw_ssd_min_free_gb`, slider)
- `config` Limite potenza GPU (0 off) (`hw_power_limit_w`, slider)
- `config` Cache su disco attiva (`cache_enabled`, toggle)
- `config` Comprimi cache JSON (`cache_compress`, toggle)
- `config` IPv6 preferito (`net_ipv6`, toggle)
- `config` Proxy HTTP/SOCKS (`net_proxy_enabled`, toggle)
- `config` Accelerazione GPU (`hw_gpu_accel`, toggle)
- `config` CUDA graphs (se supportati) (`hw_cuda_graphs`, toggle)
- `config` Tensor cores / FP16 (`hw_tensor_cores`, toggle)
- `config` mmap pesi da NVMe (`hw_nvme_mmap`, toggle)
- `config` Usa tutti i core meno uno (`hw_all_cores`, toggle)
- `config` Guardia termica (rallenta se caldo) (`hw_thermal_guard`, toggle)
- `config` Cartella cache (`cache_dir`, text)
- `config` URL proxy (`net_proxy_url`, text)
- `config` User-Agent personalizzato (`net_user_agent`, text)
- `config` Profilo hardware (`hw_profile`, select)
- `config` Tier storage modelli (`hw_storage_tier`, select)
### Privacy & Sicurezza

- `config` Solo locale (niente cloud VTool) (`privacy_local_only`, toggle)
- `config` Hash query nei log (`privacy_hash_queries`, toggle)
- `config` Nessuna telemetria (`privacy_no_telemetry`, toggle)
- `config` Cancella cronologia all'uscita (`privacy_clear_history_exit`, toggle)
- `config` Offusca volti nelle anteprime (`privacy_blur_faces`, toggle)
- `config` Rimuovi EXIF da upload Lens (`privacy_strip_exif`, toggle)
- `config` Avviso chat party P2P (`privacy_party_e2e_note`, toggle)
- `config` Conferma link esterni (`security_confirm_external`, toggle)
- `config` Blocca tracker noti (`security_block_trackers`, toggle)
- `config` Sandbox plugin (`security_sandbox_plugins`, toggle)
- `config` Cronologia massima voci (`privacy_history_max`, slider)
- `config` Retention log locali (`privacy_log_retention_days`, slider)
- `config` Timeout sessione UI (`security_session_timeout_min`, slider)
- `config` Cartella dati VTool (`privacy_data_dir`, text)
### Chatbot

- `implemented` Messaggi mantenuti in contesto (`chat_history_max`, slider)
- `implemented` Allegato massimo (`chat_attachment_max_mb`, slider)
- `implemented` Lato max immagine allegata (`chat_image_max_px`, slider)
- `implemented` Velocità indicatore typing (`chat_typing_speed`, slider)
- `implemented` Suggerimenti rapidi (`chat_suggestion_count`, slider)
- `implemented` Invio con Enter (`chat_enter_to_send`, toggle)
- `implemented` Mostra citazioni RAG (`chat_show_citations`, toggle)
- `implemented` Aiuto brani (foto/OCR/reverse) (`chat_music_help`, toggle)
- `implemented` Input vocale (browser) (`chat_voice_input`, toggle)
- `implemented` Leggi risposte (TTS) (`chat_tts_answers`, toggle)
- `implemented` Tema nero chatbot (`chat_dark_theme`, toggle)
- `implemented` Nessun login richiesto (`chat_no_login`, toggle)
- `implemented` Personalità chatbot (`chat_persona`, select)
### Scorciatoie

- `config` Focus ricerca (`shortcut_search`, text)
- `config` Apri chatbot (`shortcut_chat`, text)
- `config` Apri musica (`shortcut_music`, text)
- `config` Apri party (`shortcut_party`, text)
- `config` Apri impostazioni (`shortcut_settings`, text)
- `config` Play/pausa musica (`shortcut_play_pause`, text)
- `config` Brano successivo (`shortcut_next_track`, text)
- `config` Muta microfono party (`shortcut_mute_party`, text)
- `config` Cambia tema (`shortcut_theme_cycle`, text)
- `config` Aiuto scorciatoie (`shortcut_help`, text)
