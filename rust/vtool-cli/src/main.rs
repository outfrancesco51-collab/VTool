//! VTool CLI — Rust + ratatui (https://ratatui.rs/)
//! Progress bars, search-by-name, vision hooks, doctor, API client.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};
use serde_json::Value;
use std::io::{self, Write};
use std::time::Duration;

#[derive(Parser, Debug)]
#[command(name = "vtool-cli", version = "6.5.1.0",
    about = "VTool CLI Rust — ricerca, musica, party, compositing e timeline (motore vtool-composite: timeline multi-traccia, keyframe, OTIO, render CPU). Esempi: vtool-cli timeline-demo · vtool-cli timeline-render vtool-demo.vtoolproj --out frame.png --time 1.2 · vtool-cli composite --out frame.png · vtool-cli models list · vtool-cli models plan --preset francy · vtool-cli models plan --preset francy --mode 35b-sperimentale · vtool-cli models plan --ram-gb 16 --vram-gb 6 · vtool-cli models download qwen2.5-1.5b --out-dir models")]
struct Cli {
    /// Base URL of local VTool HTTP API
    #[arg(long, env = "VTOOL_API", default_value = "http://127.0.0.1:8765")]
    api: String,

    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Show version / catalog
    Version,
    /// Health + module probe
    Doctor,
    /// Search by name / subject (text tower + dual-stack)
    Search {
        query: String,
        #[arg(long, default_value_t = 50)]
        limit: usize,
        #[arg(long, default_value = "M")]
        vl: String,
    },
    /// List VL variants and providers
    Catalog,
    /// Interactive TUI dashboard (ratatui)
    Tui,
    /// Call arbitrary GET path on local API
    Api {
        path: String,
    },
    /// Ricerca espansa paginata parallela con match % spiegato
    SearchExpanded {
        query: String,
        #[arg(long, default_value_t = 3)]
        pages: usize,
        #[arg(long, default_value_t = 20)]
        per_page: usize,
    },
    /// Registro provider API pubbliche + extractor yt-dlp installati
    Providers,
    /// Download SOLO contenuti con diritti: richiede --rights-confirmed
    Download {
        url: String,
        #[arg(long)]
        rights_confirmed: bool,
        #[arg(long, default_value = "best")]
        quality: String,
    },
    /// Cerca brani nel catalogo/libreria musica
    Music {
        query: String,
        #[arg(long, default_value = "")]
        language: String,
    },
    /// Crea party WebRTC/PeerJS, stampa codice invito
    PartyCreate {
        #[arg(long, default_value = "Host")]
        host: String,
        #[arg(long, default_value = "VTool Party")]
        title: String,
    },
    /// Render frame compositing Rust locale (niente backend)
    Composite {
        #[arg(long, default_value = "vtool-composite-frame.png")]
        out: String,
        #[arg(long, default_value_t = 1.2)]
        time: f32,
        #[arg(long, default_value_t = 960)]
        width: u32,
        #[arg(long, default_value_t = 540)]
        height: u32,
    },
    /// Profili piattaforma compositing (windows/linux/raspberry/vm/mini/psp-lite)
    CompositeProfiles,
    /// Crea progetto timeline demo multi-traccia A/V (.vtoolproj + export OTIO)
    TimelineDemo {
        /// File progetto da scrivere
        #[arg(long, default_value = "vtool-demo.vtoolproj")]
        out: String,
        /// File OpenTimelineIO da scrivere (vuoto = non esportare)
        #[arg(long, default_value = "vtool-demo.otio")]
        otio: String,
    },
    /// Mostra tracce/clip/durata/marker di un progetto .vtoolproj o .otio
    TimelineInfo {
        /// File .vtoolproj oppure .otio
        file: String,
    },
    /// Renderizza frame PNG/PPM dalla timeline di un progetto (CPU, Rust)
    TimelineRender {
        /// File .vtoolproj oppure .otio
        file: String,
        #[arg(long, default_value = "vtool-timeline-frame.png")]
        out: String,
        /// Istante di partenza in secondi
        #[arg(long, default_value_t = 1.2)]
        time: f32,
        #[arg(long, default_value_t = 960)]
        width: u32,
        #[arg(long, default_value_t = 540)]
        height: u32,
        /// Numero di frame consecutivi (sequenza frame-0000.png, ...)
        #[arg(long, default_value_t = 1)]
        frames: u32,
    },
    /// Esporta un progetto .vtoolproj in OpenTimelineIO (.otio, per DaVinci Resolve ecc.)
    OtioExport {
        /// File .vtoolproj di partenza
        file: String,
        #[arg(long, default_value = "timeline.otio")]
        out: String,
    },
    /// Importa un file OpenTimelineIO (.otio) in un progetto .vtoolproj
    OtioImport {
        /// File .otio di partenza
        file: String,
        #[arg(long, default_value = "importato.vtoolproj")]
        out: String,
    },
    /// Info documento PSD: dimensioni, canali, layer (nome/bounds/blend/opacity)
    PsdInfo {
        /// File .psd (Photoshop, sola lettura formato documentato)
        file: String,
    },
    /// Esporta i layer PSD come PNG separati, pronti da mettere in timeline
    PsdLayers {
        /// File .psd di partenza
        file: String,
        /// Cartella di destinazione dei PNG
        #[arg(long, default_value = "psd-layers")]
        out_dir: String,
    },
    /// Formati di interscambio supportati (OTIO/EDL/FCPXML/PSD/SVG/AAF)
    Formats,
    /// Pacchetti opzionali grandi (modello Godot: core leggero, pack separati)
    Packs {
        #[command(subcommand)]
        cmd: PacksCmd,
    },
    /// Model pack AI multi-parte (LLM Qwen 1.5B-32B, Whisper, U2-Net): catalogo, piano hardware, verifica/riassemblaggio parti
    Models {
        #[command(subcommand)]
        cmd: ModelsCmd,
    },
    /// Chat AI locale (Qwen via backend Ollama/Unsloth scelto dall'utente)
    Ai {
        message: String,
    },
    /// Cerca nelle 406 impostazioni
    Settings {
        #[arg(default_value = "")]
        query: String,
    },
    /// Catalogo funzionalita/settings con stato onesto
    Features,
    /// Info MCP server + config Claude/Codex/Gemini
    McpInfo,
}

#[derive(Subcommand, Debug)]
enum PacksCmd {
    /// Elenca i pacchetti opzionali del manifest (dimensioni stimate, stato)
    List,
    /// Piano di download entro un budget: seleziona pacchetti fino al totale
    Plan {
        /// Budget totale in MB decimali (es. 999 per il bundle ~1GB)
        #[arg(long, default_value_t = 999)]
        budget_mb: u64,
        /// Solo queste categorie (slug separati da virgola, es. ffmpeg-codec,templates)
        #[arg(long, default_value = "")]
        categories: String,
    },
    /// Verifica SHA-256 di un file scaricato contro il checksum atteso
    Verify {
        /// File da verificare
        file: String,
        /// SHA-256 atteso in esadecimale (64 caratteri)
        #[arg(long)]
        sha256: String,
    },
}

#[derive(Subcommand, Debug)]
enum ModelsCmd {
    /// Elenca i modelli del catalogo (dimensione stimata, parti, requisiti RAM/VRAM, licenza)
    List,
    /// Consiglia l'LLM più grande che gira sull'hardware dichiarato
    Plan {
        /// RAM di sistema in GB
        #[arg(long, default_value_t = 8)]
        ram_gb: u32,
        /// VRAM GPU in GB (0 = nessuna GPU utile / solo CPU)
        #[arg(long, default_value_t = 0)]
        vram_gb: u32,
        /// Tipo SSD per il paging/mmap dei pesi freddi: nvme, sata, hdd, sconosciuto
        #[arg(long, default_value = "nvme")]
        ssd: String,
        /// Modello specifico per il piano inferenza stratificata (es. qwen3.6-35b-a3b, qwen2.5-7b)
        #[arg(long)]
        model: Option<String>,
        /// Quantizzazione forzata (es. Q4_K_M, Q2_K, IQ2_XXS); default: scelta automatica per budget
        #[arg(long)]
        quant: Option<String>,
        /// Preset hardware: francy = RTX 4060 Laptop 8GB VRAM, i7-13 AVX2, 16GB RAM, SSD NVMe assunto (imposta ram/vram/ssd, stampa le tre modalità se manca --mode). Esempio: vtool-cli models plan --preset francy
        #[arg(long)]
        preset: Option<String>,
        /// Modalità a budget netti dopo le riserve: compositing, assistente, 35b-sperimentale, tutte (es. --preset francy --mode assistente). Senza --preset usa --ram-gb/--vram-gb/--ssd
        #[arg(long)]
        mode: Option<String>,
    },
    /// Elenca i motori di inferenza esterni opzionali (llama.cpp, Strata: MIT, non inclusi)
    Engines,
    /// Griglia autotune misurata: configurazioni e comandi llama.cpp da provare sulla tua macchina
    AutotunePlan {
        /// RAM di sistema in GB
        #[arg(long, default_value_t = 16)]
        ram_gb: u32,
        /// VRAM GPU in GB
        #[arg(long, default_value_t = 8)]
        vram_gb: u32,
        /// Modello target (es. qwen3.6-35b-a3b, qwen2.5-7b)
        #[arg(long, default_value = "qwen3.6-35b-a3b")]
        model: String,
        /// File GGUF da mettere nei comandi generati
        #[arg(long, default_value = "models/modello.gguf")]
        model_file: String,
    },
    /// Valuta risultati benchmark (file JSON o righe chiave=valore) e indica il profilo migliore
    Score {
        /// File con i risultati (JSON piatto o righe config=.. tok_s=.. ttft_ms=.. ram_gb=.. vram_gb=.. temp_c=..)
        file: String,
        /// Budget RAM in GB (oltre = penalita forte)
        #[arg(long, default_value_t = 16)]
        ram_gb: u32,
        /// Budget VRAM in GB
        #[arg(long, default_value_t = 8)]
        vram_gb: u32,
        /// Salva il profilo migliore in questo file JSON locale
        #[arg(long)]
        save: Option<String>,
    },
    /// Verifica e riassembla le parti già scaricate in --out-dir; se mancano stampa le istruzioni curl esatte (resume), senza finti download
    Download {
        /// Id modello da `models list` (es. qwen2.5-1.5b, qwen2.5-32b, whisper-small-q5_1, u2net)
        id: String,
        /// Cartella con le parti <file>.part001... (e opzionalmente <id>.sha256.json), dove scrivere il file assemblato
        #[arg(long, default_value = "models")]
        out_dir: String,
    },
}

fn urlencode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn print_json(v: &Value) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(v)?);
    Ok(())
}

fn client() -> reqwest::blocking::Client {
    reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(60))
        .build()
        .expect("http client")
}

fn get_json(api: &str, path: &str) -> Result<Value> {
    let url = format!("{}{}", api.trim_end_matches('/'), path);
    let resp = client().get(&url).send().context("request failed")?;
    let status = resp.status();
    let body = resp.text().unwrap_or_default();
    if !status.is_success() {
        anyhow::bail!("HTTP {status}: {body}");
    }
    Ok(serde_json::from_str(&body).unwrap_or(Value::String(body)))
}

fn post_json(api: &str, path: &str, body: &Value) -> Result<Value> {
    let url = format!("{}{}", api.trim_end_matches('/'), path);
    let resp = client()
        .post(&url)
        .json(body)
        .send()
        .context("request failed")?;
    let status = resp.status();
    let text = resp.text().unwrap_or_default();
    if !status.is_success() {
        anyhow::bail!("HTTP {status}: {text}");
    }
    Ok(serde_json::from_str(&text).unwrap_or(Value::String(text)))
}

fn spinner(msg: &str) -> ProgressBar {
    let pb = ProgressBar::new_spinner();
    pb.set_style(
        ProgressStyle::with_template("{spinner:.green} {msg}")
            .unwrap()
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"]),
    );
    pb.set_message(msg.to_string());
    pb.enable_steady_tick(Duration::from_millis(80));
    pb
}

fn cmd_search(api: &str, query: &str, limit: usize, vl: &str) -> Result<()> {
    let pb = spinner(&format!("Searching «{query}» (vl={vl})…"));
    let body = serde_json::json!({
        "query": query,
        "max_results": limit,
        "vl_variant": vl,
    });
    // Prefer v3 mega search; fall back to v2
    let result = post_json(api, "/api/v3/search/name", &body)
        .or_else(|_| post_json(api, "/api/v2/search", &body));
    pb.finish_and_clear();
    match result {
        Ok(v) => {
            println!("{}", serde_json::to_string_pretty(&v)?);
        }
        Err(e) => {
            eprintln!("API error: {e}");
            eprintln!("Is the backend running?  python -m vtool web");
            // Offline demo rank so CLI still feels alive
            println!(
                "{{\"query\":\"{}\",\"note\":\"offline-demo\",\"items\":[]}}",
                query
            );
        }
    }
    Ok(())
}

fn cmd_doctor(api: &str) -> Result<()> {
    let pb = spinner("Probing local API…");
    let health = get_json(api, "/api/health")
        .or_else(|_| get_json(api, "/api/v3/health"));
    pb.finish_and_clear();
    match health {
        Ok(v) => println!("health: {}", v),
        Err(e) => println!("health: down ({e})"),
    }
    if let Ok(c) = get_json(api, "/api/v3/catalog") {
        println!("catalog: {}", serde_json::to_string_pretty(&c)?);
    }
    Ok(())
}

fn cmd_tui() -> Result<()> {
    use crossterm::event::{self, Event, KeyCode};
    use crossterm::terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen};
    use crossterm::execute;
    use ratatui::prelude::*;
    use ratatui::widgets::{Block, Borders, Gauge, List, ListItem, Paragraph};

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let mut terminal = Terminal::new(CrosstermBackend::new(stdout))?;

    let items = [
        "Search by name (text tower + dual-stack)",
        "Search by photo (vision tower)",
        "Catalog VL-S / M / XL",
        "Doctor / health",
        "Quit",
    ];
    let mut selected = 0usize;
    let mut progress = 0.0f64;

    loop {
        terminal.draw(|f| {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(3), Constraint::Min(5), Constraint::Length(3)])
                .split(f.area());

            let title = Paragraph::new(" VTool 6.5.1.0 — ratatui CLI ")
                .block(Block::default().borders(Borders::ALL).title("VTool"));
            f.render_widget(title, chunks[0]);

            let list_items: Vec<ListItem> = items
                .iter()
                .enumerate()
                .map(|(i, label)| {
                    let mark = if i == selected { "> " } else { "  " };
                    ListItem::new(format!("{mark}{label}"))
                })
                .collect();
            let list = List::new(list_items).block(
                Block::default()
                    .borders(Borders::ALL)
                    .title("Commands (↑↓ Enter, q quit)"),
            );
            f.render_widget(list, chunks[1]);

            let gauge = Gauge::default()
                .block(Block::default().borders(Borders::ALL).title("Activity"))
                .gauge_style(Style::default().fg(Color::Green))
                .ratio(progress.clamp(0.0, 1.0));
            f.render_widget(gauge, chunks[2]);
        })?;

        if event::poll(Duration::from_millis(100))? {
            if let Event::Key(key) = event::read()? {
                match key.code {
                    KeyCode::Char('q') | KeyCode::Esc => break,
                    KeyCode::Down => {
                        selected = (selected + 1) % items.len();
                        progress = (selected as f64 + 1.0) / items.len() as f64;
                    }
                    KeyCode::Up => {
                        selected = selected.checked_sub(1).unwrap_or(items.len() - 1);
                        progress = (selected as f64 + 1.0) / items.len() as f64;
                    }
                    KeyCode::Enter => {
                        progress = 1.0;
                        if selected == items.len() - 1 {
                            break;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    disable_raw_mode()?;
    execute!(io::stdout(), LeaveAlternateScreen)?;
    Ok(())
}

// ---------- timeline / compositing / OTIO (motore Rust vtool-composite) ----------

use vtool_composite::project::Project;
use vtool_composite::timeline::{Timeline, TrackKind};

/// Carica un progetto da .vtoolproj oppure da .otio (rilevato da estensione
/// o dal contenuto OTIO_SCHEMA). Per OTIO il media pool resta vuoto.
fn load_project(file: &str) -> Result<Project> {
    let text = std::fs::read_to_string(file)
        .with_context(|| format!("lettura {file}"))?;
    if file.to_lowercase().ends_with(".otio") || text.contains("OTIO_SCHEMA") {
        let timeline = vtool_composite::otio::timeline_from_otio(&text)
            .map_err(|e| anyhow::anyhow!("import OTIO {file}: {e}"))?;
        let mut project = Project::new(&timeline.name.clone());
        project.timeline = timeline;
        Ok(project)
    } else {
        Project::from_json_string(&text)
            .map_err(|e| anyhow::anyhow!("progetto {file}: {e}"))
    }
}

fn track_kind_label(kind: TrackKind) -> &'static str {
    match kind {
        TrackKind::Video => "video",
        TrackKind::Audio => "audio",
        TrackKind::Adjustment => "adjustment",
        TrackKind::Title => "titoli",
    }
}

fn print_timeline_info(tl: &Timeline) {
    let fps = tl.fps.fps_f32();
    let frames = tl.fps.seconds_to_frames(tl.duration());
    println!("🎬 Timeline \"{}\" — {}x{} @ {:.3} fps", tl.name, tl.width, tl.height, fps);
    println!("   durata {:.2}s ({} frame, timecode {})",
             tl.duration(), frames, tl.fps.timecode(frames, false));
    for track in &tl.tracks {
        println!("  [{}] {} — {} clip, {} transizioni{}{}",
                 track_kind_label(track.kind), track.name,
                 track.clips.len(), track.transitions.len(),
                 if track.muted { ", mute" } else { "" },
                 if track.solo { ", solo" } else { "" });
        for clip in &track.clips {
            println!("      {:>6.2}s → {:>6.2}s  {} ({:?}, speed {:.2}x{})",
                     clip.start, clip.end(), clip.name, clip.kind, clip.speed,
                     if clip.linked.is_some() { ", link A/V" } else { "" });
        }
        for tr in &track.transitions {
            println!("      transizione {:?} a {:.2}s (durata {:.2}s)",
                     tr.kind, tr.at, tr.duration);
        }
    }
    if !tl.markers.is_empty() {
        println!("  Marker:");
        for m in &tl.markers {
            println!("      {:>6.2}s  {}{}", m.time, m.name,
                     if m.note.is_empty() { String::new() }
                     else { format!(" — {}", m.note) });
        }
    }
    let problems = tl.validate();
    if problems.is_empty() {
        println!("  Validazione: OK");
    } else {
        println!("  Validazione: {} problemi", problems.len());
        for p in &problems {
            println!("    ! {p}");
        }
    }
}

fn frame_path(out: &str, index: u32, frames: u32) -> String {
    if frames <= 1 {
        return out.to_string();
    }
    match out.rfind('.') {
        Some(dot) => format!("{}-{:04}{}", &out[..dot], index, &out[dot..]),
        None => format!("{out}-{index:04}"),
    }
}

// ---------- model pack multi-parte (motore Rust vtool-composite::models) ----------
//
// Onestà: il modulo models è zero-dipendenze e NON ha un client HTTP,
// quindi `models download` non scarica nulla da solo e non finge di
// farlo. Se le parti (o il file singolo) sono già in --out-dir li
// verifica (SHA-256 per parte se c'è <id>.sha256.json) e riassembla;
// altrimenti stampa i comandi curl esatti con resume (-C -) per il file
// singolo upstream o per le parti della release VTool quando pubblicate,
// ed esce con errore chiaro finché le parti non ci sono.

use vtool_composite::models::{self, ModelKind, ModelPack};
use vtool_composite::packs::human_bytes;

fn parts_label(parts: u32) -> String {
    if parts == 1 { "1 parte".to_string() } else { format!("{parts} parti") }
}

fn cmd_models_list() -> Result<()> {
    let manifest = models::embedded_manifest();
    println!("🧠 Model pack VTool — modelli AI grandi come asset separati, core leggero");
    println!("   Parti da max {} (sotto il limite 2GiB per asset GitHub Release); dimensioni STIMATE, sha256 reali alla pubblicazione delle parti.", human_bytes(manifest.part_max_bytes));
    println!("  {:<20} {:<40} {:>10}  {:>7}  {:<26} {}", "id", "nome", "dim. stim.", "parti", "requisiti", "licenza");
    for model in &manifest.models {
        println!("  {:<20} {:<40} {:>10}  {:>7}  {:<26} {}",
                 model.id, model.name,
                 human_bytes(model.size_estimate_bytes),
                 model.parts_estimate,
                 model.requirements_label(),
                 model.license);
        println!("  {:<20} {} · profilo consigliato: {} · fonte: {}",
                 "", model.kind.label(), model.recommended_profile, model.source);
    }
    println!("Verità sul 32B (classe 35B): ~{} su disco in {} parti, richiede RAM>=32GB o VRAM>=24GB — scaricabile in parti anche su macchine piccole, ma su 8/16GB RAM senza GPU adeguata NON gira in modo usabile.",
             human_bytes(19_850_000_000), 11);
    println!("Piano per il tuo hardware: vtool-cli models plan --ram-gb 16 --vram-gb 6");
    println!("Scarica/assembla:         vtool-cli models download qwen2.5-1.5b --out-dir models");
    Ok(())
}

fn cmd_models_autotune_plan(ram_gb: u32, vram_gb: u32, model: &str, model_file: &str) -> Result<()> {
    use vtool_composite::optimize;
    let grid = optimize::autotune_grid(ram_gb as f64, vram_gb as f64, model);
    println!("🎛️  Autotune VTool per {model} su RAM {ram_gb}GB + VRAM {vram_gb}GB: {} configurazioni da MISURARE sulla tua macchina (nessuna tok/s promessa).", grid.len());
    println!("Esegui ogni comando con lo stesso prompt fisso, registra tok/s generazione, TTFT, picchi RAM/VRAM e temp max, poi: vtool-cli models score risultati.json --ram-gb {ram_gb} --vram-gb {vram_gb} --save profilo-migliore.json");
    for cfg in &grid {
        println!();
        println!("[{}] quant {} · n-cpu-moe {} · ctx {} · ubatch {} · thread {} · KV {}",
                 cfg.id, cfg.quant, cfg.n_cpu_moe, cfg.ctx, cfg.ubatch, cfg.threads, cfg.kv_quant);
        println!("  {}", optimize::tune_command(cfg, model_file));
        println!("  riga risultato da compilare: config={} tok_s=<misurati> ttft_ms=<misurati> ram_gb=<picco> vram_gb=<picco> temp_c=<max>", cfg.id);
    }
    let summary = optimize::optimization_summary_it(ram_gb as f64, vram_gb as f64, model);
    println!();
    for line in &summary.lines_it { println!("- {line}"); }
    for warning in &summary.warnings_it { println!("⚠️  {warning}"); }
    Ok(())
}

fn cmd_models_score(file: &str, ram_gb: u32, vram_gb: u32, save: Option<&str>) -> Result<()> {
    use vtool_composite::optimize;
    let text = std::fs::read_to_string(file)
        .map_err(|e| anyhow::anyhow!("impossibile leggere {file}: {e}"))?;
    let results = optimize::parse_llama_bench(&text);
    if results.is_empty() {
        anyhow::bail!("nessun risultato riconosciuto in {file}: usa JSON piatto con gen_tok_s/ttft_ms/peak_ram_gb/peak_vram_gb/max_temp_c oppure righe config=.. tok_s=.. ttft_ms=.. ram_gb=.. vram_gb=.. temp_c=..");
    }
    println!("🏁 Score autotune (budget RAM {ram_gb}GB, VRAM {vram_gb}GB; fuori budget = penalita forte):");
    let mut scored: Vec<(f64, &optimize::BenchResult)> = results.iter()
        .map(|r| (optimize::score_bench(r, ram_gb as f64, vram_gb as f64), r)).collect();
    scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    for (score, r) in &scored {
        println!("  {:>9.2}  {:<28} {:.2} tok/s · TTFT {:.0}ms · RAM picco {:.2}GB · VRAM picco {:.2}GB · temp max {:.0}C",
                 score, r.config_id, r.gen_tok_s, r.ttft_ms, r.peak_ram_gb, r.peak_vram_gb, r.max_temp_c);
    }
    let json = optimize::best_profile_json(&results, ram_gb as f64, vram_gb as f64);
    println!("Profilo migliore: {}", scored[0].1.config_id);
    if let Some(path) = save {
        std::fs::write(path, &json)?;
        println!("Salvato in {path}");
    } else {
        println!("{json}");
        println!("Salvalo con: vtool-cli models score {file} --ram-gb {ram_gb} --vram-gb {vram_gb} --save profilo-migliore.json");
    }
    Ok(())
}

fn cmd_models_engines() -> Result<()> {
    println!("⚙️  Motori di inferenza locali (esterni, opzionali, NON inclusi in VTool):");
    for e in vtool_composite::inference::engines() {
        println!("  {} — licenza {} — {}", e.name, e.license, e.url);
        println!("     stato: {}", e.status);
        println!("     {}", e.note);
    }
    println!("Il planner VTool genera i comandi pronti: vtool-cli models plan --ram-gb 16 --vram-gb 8 --ssd nvme --model qwen3.6-35b-a3b");
    Ok(())
}

/// Stampa una modalità a budget netti (riserve sottratte prima del modello).
fn print_mode_plan(hw: &vtool_composite::inference::HardwareProfile,
                   plan: &vtool_composite::inference::ModePlan) {
    println!("── Modalità {} ({}) — {}",
             plan.mode.label_it(), plan.mode.slug(), plan.mode.description_it());
    println!("   Verdetto: {} {}", plan.verdict.icon(), plan.verdict.label_it());
    println!("   Modello: {} ({}) · quant {} (~{:.1}GB) · ctx {} · KV q8_0 stimata ~{:.2}GB (pesi+KV ~{:.2}GB)",
             plan.model_name, plan.model_id, plan.quant, plan.quant_size_gb,
             plan.ctx_size, plan.kv_cache_estimate_gb,
             plan.quant_size_gb + plan.kv_cache_estimate_gb);
    println!("   VRAM: {:.1}GB lordi − riserva {:.1}GB ({}) = budget modello {:.1}GB",
             hw.vram_gb, plan.vram_reserve_gb, plan.vram_reserve_note,
             plan.vram_model_budget_gb);
    println!("   RAM:  {:.1}GB lordi − riserva {:.1}GB ({}) = budget modello {:.1}GB",
             hw.ram_gb, plan.ram_reserve_gb, plan.ram_reserve_note,
             plan.ram_model_budget_gb);
    if !plan.warnings.is_empty() {
        println!("   Avvisi:");
        for warning in &plan.warnings {
            println!("     ⚠ {warning}");
        }
    }
    if !plan.notes.is_empty() {
        println!("   Note (stime/assunzioni dichiarate):");
        for note in &plan.notes {
            println!("     - {note}");
        }
    }
    println!("   Comando llama.cpp (motore esterno MIT, non incluso in VTool):");
    println!("     {}", plan.llama_cpp_command);
}

/// Piano per modalità (`--preset` e/o `--mode`): budget netti dopo le
/// riserve, niente totali lordi. Con `--preset francy` senza `--mode`
/// stampa tutte e tre le modalità sul preset confermato.
fn cmd_models_plan_modes(ram_gb: u32, vram_gb: u32, ssd: &str,
                         preset: Option<&str>, mode: Option<&str>) -> Result<()> {
    use vtool_composite::inference::{mode_plan, HardwareProfile, SsdKind, UsageMode};
    let hw = match preset {
        Some(name) if matches!(name.trim().to_lowercase().as_str(),
                               "francy" | "francy-rtx4060" | "rtx4060") => {
            HardwareProfile::francy_rtx4060()
        }
        Some(other) => anyhow::bail!(
            "preset sconosciuto: '{other}'. Preset disponibili: francy (RTX 4060 Laptop / i7-13 / 16GB). Esempio: vtool-cli models plan --preset francy"),
        None => HardwareProfile {
            label: None,
            ram_gb: ram_gb as f64,
            vram_gb: vram_gb as f64,
            ssd: match ssd.to_lowercase().as_str() {
                "nvme" => SsdKind::Nvme,
                "sata" => SsdKind::Sata,
                "hdd" => SsdKind::Hdd,
                _ => SsdKind::Unknown,
            },
            cpu_avx512: false,
            cpu_threads: 8,
        },
    };
    let modes: Vec<UsageMode> = match mode {
        None => UsageMode::all().to_vec(),
        Some(m) if matches!(m.trim().to_lowercase().as_str(), "tutte" | "all") => {
            UsageMode::all().to_vec()
        }
        Some(m) => vec![UsageMode::from_slug(m).ok_or_else(|| anyhow::anyhow!(
            "modalità sconosciuta: '{m}'. Modalità: compositing, assistente, 35b-sperimentale, tutte. Esempio: vtool-cli models plan --preset francy --mode assistente"))?],
    };
    println!("🧠 Piano modalità a budget netti — {}", hw.display_label());
    println!("   Hardware: RAM {:.0}GB · VRAM {:.0}GB · {} · CPU {} · thread {} (stima da tarare)",
             hw.ram_gb, hw.vram_gb, hw.ssd.label_it(),
             if hw.cpu_avx512 { "AVX-512" } else { "AVX2 (niente AVX-512)" },
             hw.cpu_threads);
    if preset.is_some() {
        println!("   Preset francy: --ram-gb/--vram-gb/--ssd ignorati; SSD NVMe assunto da confermare (modificabile nel profilo).");
    }
    println!("   Ogni modalità sottrae prima le sue riserve (preview/sistema/desktop): il modello riceve solo il budget netto, mai i {:.0}+{:.0}GB lordi.",
             hw.ram_gb, hw.vram_gb);
    for mode in modes {
        println!();
        print_mode_plan(&hw, &mode_plan(&hw, mode));
    }
    println!();
    println!("Limiti onesti: riserve e KV sono stime dichiarate, non misure; thread da tarare sui core fisici; termica reale dipende dal laptop (caricatore collegato per il 35B). Motori esterni: vtool-cli models engines");
    Ok(())
}

fn cmd_models_plan(ram_gb: u32, vram_gb: u32, ssd: &str, model: Option<&str>,
                   quant: Option<&str>, preset: Option<&str>,
                   mode: Option<&str>) -> Result<()> {
    // --preset/--mode: piano per modalità a budget netti. Senza nessuno
    // dei due, comportamento storico invariato qui sotto.
    if preset.is_some() || mode.is_some() {
        return cmd_models_plan_modes(ram_gb, vram_gb, ssd, preset, mode);
    }
    let manifest = models::embedded_manifest();
    let rec = models::recommend(ram_gb, vram_gb);
    println!("🧠 Piano modelli per RAM {ram_gb}GB, VRAM {vram_gb}GB");
    println!("Consiglio LLM locale: {} ({})", rec.model.name, rec.model.id);
    println!("   ~{} stimati, {} da max {}, licenza {}, requisiti {}",
             human_bytes(rec.model.size_estimate_bytes), parts_label(rec.model.parts_estimate),
             human_bytes(manifest.part_max_bytes), rec.model.license,
             rec.model.requirements_label());
    println!("   {}", rec.reason);
    if let Some(warning) = &rec.warning {
        println!("   ⚠️ {warning}");
    }
    println!("Tutti gli LLM del catalogo su questo hardware:");
    for model in manifest.models.iter().filter(|m| m.kind == ModelKind::Llm) {
        println!("  {} {:<20} {:<34} {:>10}  {:>8}  {}",
                 if model.fits(ram_gb, vram_gb) { "✅ gira    " } else { "❌ non gira" },
                 model.id, model.name,
                 human_bytes(model.size_estimate_bytes), parts_label(model.parts_estimate),
                 model.requirements_label());
    }
    // Dichiarazione esplicita e sempre presente sul modello grande.
    if let Some(big) = manifest.get("qwen2.5-32b") {
        println!("Sul 32B (classe 35B), chiaro: {} richiede RAM>=32GB oppure VRAM>=24GB e ~{} di disco ({} parti da max {}; circa il doppio libero durante download parti + assemblaggio, poi le parti si possono cancellare). Il download multi-parte lo rende scaricabile ovunque, ma su 8/16GB RAM senza GPU adeguata non gira in modo usabile (swap lentissimo o memoria esaurita): per quelle macchine il consiglio qui sopra è quello giusto.",
                 big.name, human_bytes(big.size_estimate_bytes), big.parts_estimate,
                 human_bytes(manifest.part_max_bytes));
    }
    println!("Extra leggeri CPU: whisper-small-q5_1 (~190MB, trascrizione) e u2net (~168MB, scontorno) girano anche con 8GB RAM.");
    println!("Prossimo passo: vtool-cli models download {} --out-dir models", rec.model.id);
    // Piano inferenza stratificata per un modello specifico (MoE GPU/RAM/SSD).
    let model_id = model.unwrap_or("qwen3.6-35b-a3b");
    let ssd_kind = match ssd.to_lowercase().as_str() {
        "nvme" => vtool_composite::inference::SsdKind::Nvme,
        "sata" => vtool_composite::inference::SsdKind::Sata,
        "hdd" => vtool_composite::inference::SsdKind::Hdd,
        _ => vtool_composite::inference::SsdKind::Unknown,
    };
    let hw = vtool_composite::inference::HardwareProfile {
        label: None,
        ram_gb: ram_gb as f64, vram_gb: vram_gb as f64, ssd: ssd_kind,
        cpu_avx512: false, cpu_threads: 8,
    };
    match vtool_composite::inference::plan(&hw, model_id, quant) {
        Ok(plan) => {
            println!();
            println!("🧩 Inferenza stratificata {} su RAM {ram_gb}GB + VRAM {vram_gb}GB + SSD {}:",
                     plan.model_name, ssd_kind.label_it());
            println!("   Verdetto: {} {} · quant {} (~{:.1}GB)", plan.verdict.icon(),
                     plan.verdict.label_it(), plan.quant, plan.tiers.vram_gb + plan.tiers.ram_gb + plan.tiers.ssd_gb);
            println!("   Tier (stime dichiarate): VRAM {:.2}GB (fissi+KV {:.2} + expert/layer caldi {:.2}) · RAM {:.2}GB · SSD mmap {:.2}GB",
                     plan.tiers.vram_gb, plan.tiers.kv_cache_gb,
                     plan.tiers.hot_experts_gb, plan.tiers.ram_gb, plan.tiers.ssd_gb);
            for reason in &plan.reasons {
                println!("   - {reason}");
            }
            if let Some(alt) = &plan.recommended_alternative {
                println!("   Alternativa quotidiana consigliata: {alt}");
            }
            println!("   Comando llama.cpp (motore esterno MIT, non incluso):");
            println!("     {}", plan.llama_cpp_command);
            println!("   Comando Strata (motore esterno MIT, flag da verificare sulla versione installata):");
            println!("     {}", plan.strata_command);
            println!("   Motori: vtool-cli models engines");
        }
        Err(e) => println!("Piano inferenza non disponibile per '{model_id}': {e}"),
    }
    Ok(())
}

fn print_models_download_instructions(model: &ModelPack, out_dir: &str,
                                      found: &[u32], expected_parts: u32) {
    let manifest = models::embedded_manifest();
    let missing: Vec<u32> = (1..=expected_parts)
        .filter(|i| !found.contains(i))
        .collect();
    println!("🧠 {} ({}) — ~{} stimati, {} da max {}, licenza {}",
             model.name, model.id, human_bytes(model.size_estimate_bytes),
             parts_label(model.parts_estimate), human_bytes(manifest.part_max_bytes),
             model.license);
    println!("   Requisiti per eseguirlo: {} · profilo consigliato: {}",
             model.requirements_label(), model.recommended_profile);
    println!("   Disco: ~{} a regime; con le parti + file assemblato servono circa {} liberi durante l'assemblaggio (poi puoi cancellare le parti).",
             human_bytes(model.size_estimate_bytes),
             human_bytes(model.size_estimate_bytes.saturating_mul(2)));
    if found.is_empty() {
        println!("   In {out_dir} non ho trovato né {} né le sue parti ({} ... {}).",
                 model.file_name,
                 models::part_file_name(&model.file_name, 1),
                 models::part_file_name(&model.file_name, expected_parts));
    } else {
        println!("   Parti trovate in {out_dir}: {:?}; mancano: {:?} (attese {} parti contigue da .part001).",
                 found, missing, expected_parts);
    }
    println!("Questa CLI non scarica i modelli da sola: il modulo models è zero-dipendenze senza client HTTP, quindi niente finto download. Scarica con curl (resume incluso) in uno dei due modi, poi rilancia lo stesso comando: verifica gli SHA-256 e riassembla.");
    if model.url.is_empty() {
        println!("Opzione A — file singolo upstream: URL non ancora pinnata per questo modello ({}). Licenza/URL da verificare prima della pubblicazione: nessun URL inventato. Quando il repo GGUF sarà pinnato nel manifest, qui comparirà il comando curl -L -C - esatto.", model.source);
    } else {
        println!("Opzione A — file singolo upstream ({}), con resume:", model.source);
        println!("  curl -L -C - -o \"{out_dir}/{}\" \"{}\"", model.file_name, model.url);
    }
    println!("  (se si interrompe, rilancia lo stesso comando: -C - riprende da dove era arrivato; su Windows usa curl.exe, incluso in Windows 10+)");
    println!("  Poi: vtool-cli models download {} --out-dir {out_dir}   (rileva il file presente e ne stampa lo SHA-256)", model.id);
    println!("Opzione B — parti dalla release VTool (quando pubblicate; oggi non ancora pubblicate, quindi nessun URL di release inventato):");
    println!("  scarica in {out_dir}/ le parti {} ... {} e il manifest {}.sha256.json dagli asset della release, una per una con resume, es.:",
             models::part_file_name(&model.file_name, 1),
             models::part_file_name(&model.file_name, expected_parts),
             model.id);
    println!("  curl -L -C - -o \"{out_dir}/{}\" \"<URL-asset-release-VTool>/{}\"",
             models::part_file_name(&model.file_name, 1),
             models::part_file_name(&model.file_name, 1));
    println!("  (ripeti per ogni parte sostituendo il numero; <URL-asset-release-VTool> è un segnaposto finché le parti non sono pubblicate)");
    println!("  Poi: vtool-cli models download {} --out-dir {out_dir}   (verifica SHA-256 per parte da {}.sha256.json e riassembla in {})",
             model.id, model.id, model.file_name);
}

fn cmd_models_download(id: &str, out_dir: &str) -> Result<()> {
    let manifest = models::embedded_manifest();
    let model = manifest.get(id).cloned().ok_or_else(|| {
        let ids: Vec<&str> = manifest.models.iter().map(|m| m.id.as_str()).collect();
        anyhow::anyhow!("modello sconosciuto: '{id}'. Id disponibili: {} (dettagli: vtool-cli models list)", ids.join(", "))
    })?;
    let out = std::path::Path::new(out_dir);
    std::fs::create_dir_all(out)
        .with_context(|| format!("creazione cartella modelli {out_dir}"))?;
    let final_path = out.join(&model.file_name);

    // Manifest SHA-256 di release, se l'utente lo ha scaricato con le parti.
    let sha_manifest_path = out.join(format!("{}.sha256.json", model.id));
    let sha_manifest = if sha_manifest_path.is_file() {
        let text = std::fs::read_to_string(&sha_manifest_path)
            .with_context(|| format!("lettura {}", sha_manifest_path.display()))?;
        Some(models::parse_part_sha256_json(&text)
            .map_err(|e| anyhow::anyhow!("{}: {e}", sha_manifest_path.display()))?)
    } else {
        None
    };

    // File singolo già presente (opzione A): verifica e dichiara lo SHA-256.
    if final_path.is_file()
        && std::fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0) > 0
    {
        let size = std::fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
        let sha = models::sha256_file(&final_path)
            .map_err(|e| anyhow::anyhow!(e))?;
        if let Some(expected_total) =
            sha_manifest.as_ref().and_then(|s| s.total.as_ref())
        {
            if !sha.eq_ignore_ascii_case(expected_total) {
                anyhow::bail!(
                    "{} è presente ma il suo SHA-256 ({sha}) NON corrisponde al totale dichiarato in {} ({expected_total}): file corrotto o modello diverso. Rinominalo/cancellalo e riscarica (curl -L -C -), poi rilancia questo comando",
                    final_path.display(), sha_manifest_path.display());
            }
            println!("✅ {} già presente e SHA-256 totale verificato contro {}.",
                     final_path.display(), sha_manifest_path.display());
        } else {
            println!("✅ {} già presente ({}; stima catalogo ~{}).",
                     final_path.display(), human_bytes(size),
                     human_bytes(model.size_estimate_bytes));
            println!("   Nessun {}.sha256.json in {out_dir}: SHA-256 calcolato ma non confrontato con un riferimento pubblicato.", model.id);
        }
        println!("   SHA-256: {sha}");
        println!("   Requisiti per eseguirlo: {} · licenza {}", model.requirements_label(), model.license);
        return Ok(());
    }

    // Parti già scaricate: <file_name>.part001, .part002, ...
    let prefix = format!("{}.part", model.file_name);
    let mut found: Vec<(u32, std::path::PathBuf)> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(out) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(suffix) = name.strip_prefix(&prefix) {
                if suffix.len() == 3 && suffix.bytes().all(|b| b.is_ascii_digit()) {
                    if let Ok(index) = suffix.parse::<u32>() {
                        if index >= 1 {
                            found.push((index, entry.path()));
                        }
                    }
                }
            }
        }
    }
    found.sort_by_key(|(index, _)| *index);
    let found_indices: Vec<u32> = found.iter().map(|(index, _)| *index).collect();
    let contiguous = found_indices.iter().enumerate()
        .all(|(pos, index)| *index == pos as u32 + 1);

    // Quante parti servono: il manifest SHA di release fa fede; senza,
    // almeno la stima del catalogo (di più, se contigue, va bene: la
    // dimensione reale può differire dalla stima). Mai assemblare un
    // download parziale fingendo che sia completo.
    let expected_parts = match &sha_manifest {
        Some(sha) => sha.per_part.len() as u32,
        None => model.parts_estimate,
    };
    let complete = contiguous
        && match &sha_manifest {
            Some(_) => found.len() as u32 == expected_parts,
            None => found.len() as u32 >= expected_parts,
        };
    if !complete {
        print_models_download_instructions(&model, out_dir, &found_indices, expected_parts);
        anyhow::bail!(
            "modello {} non assemblato: in {out_dir} mancano parti (trovate {:?}, attese {} contigue da .part001). Segui le istruzioni curl qui sopra (resume con -C -) e rilancia: vtool-cli models download {} --out-dir {out_dir}",
            model.id, found_indices, expected_parts, model.id);
    }

    let part_paths: Vec<std::path::PathBuf> =
        found.iter().map(|(_, path)| path.clone()).collect();
    let expected_sha: Vec<Option<String>> = match &sha_manifest {
        Some(sha) => sha.per_part.clone(),
        None => {
            println!("⚠️ Nessun {}.sha256.json in {out_dir}: assemblo le {} parti senza verifica SHA-256 per parte (dimensione reale da confrontare con la stima ~{}); a fine assemblaggio stampo lo SHA-256 totale.",
                     model.id, part_paths.len(),
                     human_bytes(model.size_estimate_bytes));
            Vec::new()
        }
    };
    println!("🧠 Assemblo {} da {} parti in {} ...",
             model.file_name, part_paths.len(), out_dir);
    let total_sha = models::verify_and_assemble(&part_paths, &expected_sha, &final_path)
        .map_err(|e| anyhow::anyhow!(e))?;
    if let Some(expected_total) = sha_manifest.as_ref().and_then(|s| s.total.as_ref()) {
        if !total_sha.eq_ignore_ascii_case(expected_total) {
            let _ = std::fs::remove_file(&final_path);
            anyhow::bail!(
                "SHA-256 totale NON corrisponde per {}: atteso {expected_total}, reale {total_sha}. File assemblato rimosso: una o più parti sono corrotte o di un'altra versione; riscaricale con resume (curl -L -C -) e riprova",
                model.file_name);
        }
        println!("✅ SHA-256 totale verificato contro {}.", sha_manifest_path.display());
    }
    let size = std::fs::metadata(&final_path).map(|m| m.len()).unwrap_or(0);
    println!("✅ Modello assemblato: {} ({})", final_path.display(), human_bytes(size));
    println!("   SHA-256 totale: {total_sha}");
    println!("   Requisiti per eseguirlo: {} · licenza {} · fonte: {}",
             model.requirements_label(), model.license, model.source);
    println!("   Le parti ({}) restano in {out_dir} (circa altri {}): cancellale tu quando hai verificato che il modello si apre, per liberare spazio.",
             part_paths.len(), human_bytes(size));
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Version => {
            println!("vtool-cli 6.5.1.0 (ratatui)");
            println!("api {}", cli.api);
        }
        Commands::Doctor => cmd_doctor(&cli.api)?,
        Commands::Search { query, limit, vl } => cmd_search(&cli.api, &query, limit, &vl)?,
        Commands::Catalog => {
            let pb = spinner("Fetching catalog…");
            let v = get_json(&cli.api, "/api/v3/catalog")
                .or_else(|_| get_json(&cli.api, "/api/v2/catalog"));
            pb.finish_and_clear();
            match v {
                Ok(j) => println!("{}", serde_json::to_string_pretty(&j)?),
                Err(e) => eprintln!("catalog unavailable: {e}"),
            }
        }
        Commands::Tui => cmd_tui()?,
        Commands::Api { path } => {
            let p = if path.starts_with('/') {
                path
            } else {
                format!("/{path}")
            };
            let v = get_json(&cli.api, &p)?;
            println!("{}", serde_json::to_string_pretty(&v)?);
        }
        Commands::SearchExpanded { query, pages, per_page } => {
            let pb = spinner(&format!("Ricerca espansa «{query}» pagine parallele…"));
            let v = get_json(&cli.api, &format!(
                "/api/search/expanded?q={}&pages={pages}&per_page={per_page}",
                urlencode(&query)));
            pb.finish_and_clear();
            print_json(&v?)?;
        }
        Commands::Providers => {
            print_json(&get_json(&cli.api, "/api/providers/registry")?)?;
        }
        Commands::Download { url, rights_confirmed, quality } => {
            if !rights_confirmed {
                anyhow::bail!("download bloccato: aggiungi --rights-confirmed                                solo per contenuti tuoi o con diritti/licenza");
            }
            let body = serde_json::json!({"url": url, "quality": quality});
            print_json(&post_json(&cli.api, "/api/download", &body)?)?;
        }
        Commands::Music { query, language } => {
            print_json(&get_json(&cli.api, &format!(
                "/api/music/catalog?q={}&language={}",
                urlencode(&query), urlencode(&language)))?)?;
        }
        Commands::PartyCreate { host, title } => {
            let body = serde_json::json!({"host": host, "title": title});
            let v = post_json(&cli.api, "/api/party/create", &body)?;
            if let Some(code) = v.get("code").and_then(|c| c.as_str()) {
                println!("🎉 Party creato! Codice invito: {code}");
            }
            print_json(&v)?;
        }
        Commands::Composite { out, time, width, height } => {
            let scene = vtool_composite::demo_scene(width, height);
            let backend = vtool_composite::WgpuReadyBackend { gpu_available: false };
            use vtool_composite::RenderBackend;
            let frame = backend.render(&scene, time);
            let bytes = if out.ends_with(".ppm") { frame.to_ppm() }
                        else { frame.to_png() };
            std::fs::write(&out, &bytes)
                .with_context(|| format!("scrittura {out}"))?;
            println!("🎬 {out} {width}x{height} t={time:.2}s backend={} {} byte",
                     backend.name(), bytes.len());
        }
        Commands::CompositeProfiles => {
            for profile in vtool_composite::PlatformProfile::all() {
                let (name, w, h, note) = profile.describe();
                println!("{name:<10} {w}x{h}  {note}");
            }
        }
        Commands::TimelineDemo { out, otio } => {
            let project = vtool_composite::project::demo_project();
            std::fs::write(&out, project.to_json_string())
                .with_context(|| format!("scrittura {out}"))?;
            println!("🎬 Progetto demo scritto: {out}");
            if !otio.is_empty() {
                let text = vtool_composite::otio::timeline_to_otio(&project.timeline);
                std::fs::write(&otio, &text)
                    .with_context(|| format!("scrittura {otio}"))?;
                println!("🎬 Export OpenTimelineIO scritto: {otio} ({} byte)", text.len());
            }
            print_timeline_info(&project.timeline);
            println!("Prova: vtool-cli timeline-render {out} --out frame.png --time 1.2");
        }
        Commands::TimelineInfo { file } => {
            let project = load_project(&file)?;
            print_timeline_info(&project.timeline);
            if !project.media_pool.is_empty() {
                println!("  Media pool: {} elementi", project.media_pool.len());
                for m in &project.media_pool {
                    println!("      {} ({}, {:.2}s) {}", m.name, m.kind, m.duration, m.path);
                }
            }
        }
        Commands::TimelineRender { file, out, time, width, height, frames } => {
            let project = load_project(&file)?;
            let tl = &project.timeline;
            let fps = tl.fps.fps_f32().max(1.0);
            let frames = frames.max(1);
            for i in 0..frames {
                let t = time + i as f32 / fps;
                let frame = vtool_composite::render::render_timeline(tl, t, width, height);
                let path = frame_path(&out, i, frames);
                let bytes = if path.to_lowercase().ends_with(".ppm") {
                    frame.to_ppm()
                } else {
                    frame.to_png()
                };
                std::fs::write(&path, &bytes)
                    .with_context(|| format!("scrittura {path}"))?;
                println!("🎬 {path} {width}x{height} t={t:.2}s backend=cpu {} byte",
                         bytes.len());
            }
        }
        Commands::OtioExport { file, out } => {
            let project = load_project(&file)?;
            let text = vtool_composite::otio::timeline_to_otio(&project.timeline);
            std::fs::write(&out, &text)
                .with_context(|| format!("scrittura {out}"))?;
            println!("🎬 OTIO esportato: {out} ({} byte) — apribile in DaVinci Resolve e altri editor OTIO", text.len());
        }
        Commands::OtioImport { file, out } => {
            let project = load_project(&file)?;
            std::fs::write(&out, project.to_json_string())
                .with_context(|| format!("scrittura {out}"))?;
            println!("🎬 Progetto importato da OTIO: {out}");
            print_timeline_info(&project.timeline);
        }
        Commands::PsdInfo { file } => {
            let data = std::fs::read(&file)
                .with_context(|| format!("lettura {file}"))?;
            let doc = vtool_composite::psd::parse_psd(&data)
                .map_err(|e| anyhow::anyhow!("PSD {file}: {e}"))?;
            println!("🖼️ PSD {}x{} · {} canali · depth {} · color mode {}{}",
                     doc.width, doc.height, doc.channels, doc.depth,
                     doc.color_mode,
                     doc.resolution_dpi
                         .map(|d| format!(" · {d:.0} dpi"))
                         .unwrap_or_default());
            println!("   {} layer, composite finale: {}",
                     doc.layers.len(),
                     if doc.composite.is_some() { "sì" } else { "no" });
            for (i, layer) in doc.layers.iter().enumerate() {
                println!("   {:>2}. {:<28} bounds ({},{})-({},{}) {}x{} · blend {} · opacity {} · {}",
                         i + 1, layer.name,
                         layer.left, layer.top, layer.right, layer.bottom,
                         (layer.right - layer.left).max(0),
                         (layer.bottom - layer.top).max(0),
                         layer.blend_mode, layer.opacity,
                         if layer.visible { "visibile" } else { "nascosto" });
            }
            println!("Esporta i layer: vtool-cli psd-layers {file} --out-dir psd-layers");
        }
        Commands::PsdLayers { file, out_dir } => {
            let data = std::fs::read(&file)
                .with_context(|| format!("lettura {file}"))?;
            let doc = vtool_composite::psd::parse_psd(&data)
                .map_err(|e| anyhow::anyhow!("PSD {file}: {e}"))?;
            std::fs::create_dir_all(&out_dir)
                .with_context(|| format!("creazione {out_dir}"))?;
            let mut written = 0usize;
            for (i, layer) in doc.layers.iter().enumerate() {
                if let Some(img) = &layer.image {
                    let safe: String = layer.name.chars()
                        .map(|c| if c.is_alphanumeric() || c == '-' || c == '_'
                                 { c } else { '_' })
                        .collect();
                    let path = format!("{out_dir}/{:02}-{}.png", i + 1,
                                       if safe.is_empty() { "layer" } else { &safe });
                    let bytes = img.to_png();
                    std::fs::write(&path, &bytes)
                        .with_context(|| format!("scrittura {path}"))?;
                    println!("🖼️ {path} {}x{} ({} byte) bounds ({},{})",
                             img.width, img.height, bytes.len(),
                             layer.left, layer.top);
                    written += 1;
                } else {
                    println!("   layer \"{}\" senza pixel decodificati, saltato",
                             layer.name);
                }
            }
            if let Some(img) = &doc.composite {
                let path = format!("{out_dir}/00-composite.png");
                let bytes = img.to_png();
                std::fs::write(&path, &bytes)
                    .with_context(|| format!("scrittura {path}"))?;
                println!("🖼️ {path} {}x{} ({} byte)", img.width, img.height,
                         bytes.len());
                written += 1;
            }
            println!("Fatto: {written} PNG in {out_dir}/ — importali come layer separati nella vista Composite o in un progetto .vtoolproj");
        }
        Commands::Formats => {
            println!("Formati di interscambio VTool:");
            for (name, status) in vtool_composite::formats::format_support_matrix() {
                println!("  {name:<10} {status}");
            }
        }
        Commands::Packs { cmd } => {
            use vtool_composite::packs;
            let manifest = packs::embedded_manifest();
            match cmd {
                PacksCmd::List => {
                    println!("📦 Pacchetti opzionali VTool (core leggero, pack = asset release separati)");
                    println!("   Dimensioni stimate; stato planned = asset non ancora pubblicato, nessuna URL finta.");
                    for pack in &manifest.packs {
                        println!("  {:<26} {:<16} {:>10}  {:<10} {}",
                                 pack.id, pack.category.as_str(),
                                 packs::human_bytes(pack.size_bytes),
                                 pack.status.as_str(), pack.name);
                    }
                    println!("Totale catalogo: {} ({} pacchetti)",
                             packs::human_bytes(manifest.total_bytes()),
                             manifest.packs.len());
                    println!("Piano entro budget: vtool-cli packs plan --budget-mb 999");
                }
                PacksCmd::Plan { budget_mb, categories } => {
                    let cats: Vec<packs::PackCategory> = categories
                        .split(',')
                        .map(|c| c.trim())
                        .filter(|c| !c.is_empty())
                        .filter_map(packs::PackCategory::from_str)
                        .collect();
                    let plan = if cats.is_empty() {
                        packs::plan_for_budget_mb(&manifest, budget_mb)
                    } else {
                        packs::plan_download(
                            &manifest, budget_mb * 1_000_000, Some(&cats))
                    };
                    println!("📦 Piano pacchetti entro {} MB:", budget_mb);
                    for pack in &plan.selected {
                        println!("  + {:<26} {:<16} {:>10}  {}",
                                 pack.id, pack.category.as_str(),
                                 packs::human_bytes(pack.size_bytes),
                                 pack.name);
                    }
                    println!("Totale piano: {} / budget {} ({} pacchetti)",
                             packs::human_bytes(plan.total_bytes),
                             packs::human_bytes(plan.budget_bytes),
                             plan.selected.len());
                    println!("Nota: voci planned con dimensioni stimate; download e verifica SHA-256 attivi alla pubblicazione degli asset.");
                }
                PacksCmd::Verify { file, sha256 } => {
                    let data = std::fs::read(&file)
                        .with_context(|| format!("lettura {file}"))?;
                    let actual = packs::sha256_hex(&data);
                    if packs::verify_sha256(&data, &sha256) {
                        println!("✅ SHA-256 OK: {file} ({})",
                                 packs::human_bytes(data.len() as u64));
                        println!("   {actual}");
                    } else {
                        println!("❌ SHA-256 NON corrisponde: {file}");
                        println!("   atteso: {}", sha256.to_lowercase());
                        println!("   reale:  {actual}");
                        anyhow::bail!("verifica SHA-256 fallita per {file}");
                    }
                }
            }
        }
        Commands::Models { cmd } => match cmd {
            ModelsCmd::List => cmd_models_list()?,
            ModelsCmd::Plan { ram_gb, vram_gb, ssd, model, quant, preset, mode } =>
                cmd_models_plan(ram_gb, vram_gb, &ssd, model.as_deref(),
                                quant.as_deref(), preset.as_deref(), mode.as_deref())?,
            ModelsCmd::Engines => cmd_models_engines()?,
            ModelsCmd::AutotunePlan { ram_gb, vram_gb, model, model_file } =>
                cmd_models_autotune_plan(ram_gb, vram_gb, &model, &model_file)?,
            ModelsCmd::Score { file, ram_gb, vram_gb, save } =>
                cmd_models_score(&file, ram_gb, vram_gb, save.as_deref())?,
            ModelsCmd::Download { id, out_dir } => cmd_models_download(&id, &out_dir)?,
        },
        Commands::Ai { message } => {
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": message}]});
            let v = post_json(&cli.api, "/api/chatbot", &body)?;
            if let Some(answer) = v.get("answer").and_then(|a| a.as_str()) {
                println!("{answer}");
                if let Some(src) = v.get("source").and_then(|a| a.as_str()) {
                    println!("— fonte: {src}");
                }
            } else {
                print_json(&v)?;
            }
        }
        Commands::Settings { query } => {
            print_json(&get_json(&cli.api, &format!(
                "/api/settings/extended?q={}", urlencode(&query)))?)?;
        }
        Commands::Features => {
            print_json(&get_json(&cli.api, "/api/features/catalog")?)?;
        }
        Commands::McpInfo => {
            println!("MCP server: python -m vtool.mcp_server (stdio JSON-RPC)");
            println!("Config pronte: docs/mcp/claude-desktop.json,                       claude-code.mcp.json, codex-config.toml, gemini-settings.json");
            println!("Tool: vtool_search_expanded, vtool_providers, vtool_search_plan,");
            println!("      vtool_music_catalog, vtool_music_identify, vtool_settings_search,");
            println!("      vtool_party_create, vtool_hardware_profiles, vtool_chat_intent,");
            println!("      vtool_composite_info");
        }
    }
    let _ = io::stdout().flush();
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn urlencode_italiano() {
        assert_eq!(urlencode("gattini divertenti"), "gattini%20divertenti");
        assert_eq!(urlencode("città"), "citt%C3%A0");
    }
    #[test]
    fn frame_path_sequenza() {
        assert_eq!(frame_path("frame.png", 0, 1), "frame.png");
        assert_eq!(frame_path("frame.png", 3, 30), "frame-0003.png");
        assert_eq!(frame_path("out", 12, 30), "out-0012");
    }
    #[test]
    fn timeline_demo_otio_round_trip() {
        let project = vtool_composite::project::demo_project();
        assert!(project.timeline.tracks.len() >= 4);
        assert!(project.timeline.duration() > 5.0);
        let json = project.to_json_string();
        let back = Project::from_json_string(&json).expect("round-trip progetto");
        assert_eq!(back.timeline.tracks.len(), project.timeline.tracks.len());
        let otio = vtool_composite::otio::timeline_to_otio(&project.timeline);
        assert!(otio.contains("OTIO_SCHEMA"));
        let imported = vtool_composite::otio::timeline_from_otio(&otio)
            .expect("round-trip OTIO");
        assert_eq!(imported.tracks.len(), project.timeline.tracks.len());
        let frame = vtool_composite::render::render_timeline(
            &project.timeline, 1.2, 320, 180);
        assert_eq!((frame.width, frame.height), (320, 180));
        assert!(frame.to_png().starts_with(&[137, 80, 78, 71]));
    }
    #[test]
    fn composite_crate_collegata() {
        let scene = vtool_composite::demo_scene(160, 90);
        use vtool_composite::RenderBackend;
        let frame = vtool_composite::CpuBackend.render(&scene, 1.0);
        assert_eq!((frame.width, frame.height), (160, 90));
        assert!(frame.to_png().starts_with(&[137, 80, 78, 71]));
    }
    #[test]
    fn models_catalogo_piano_e_recommend() {
        // Nessuna rete: catalogo embedded, list/plan stampano e basta.
        let manifest = models::embedded_manifest();
        assert_eq!(manifest.models.len(), 10);
        assert!(manifest.validate().is_empty());
        assert_eq!(models::recommend(8, 0).model.id, "qwen2.5-1.5b");
        assert_eq!(models::recommend(16, 6).model.id, "qwen2.5-7b");
        assert_eq!(models::recommend(32, 24).model.id, "qwen3.6-35b-a3b-q4_k_m");
        cmd_models_list().expect("models list");
        cmd_models_plan(8, 6, "nvme", None, None, None, None).expect("models plan 8GB/6GB");
        cmd_models_plan(32, 24, "nvme", Some("qwen3.6-35b-a3b"), None, None, None).expect("models plan 32GB/24GB");
    }
    #[test]
    fn models_plan_preset_francy_e_modalita() {
        // Preset senza mode: tre modalità sul preset confermato.
        cmd_models_plan(8, 0, "sata", None, None, Some("francy"), None)
            .expect("preset francy, tre modalità");
        cmd_models_plan(16, 8, "nvme", None, None, Some("francy"),
                        Some("35b-sperimentale")).expect("preset francy 35B");
        cmd_models_plan(16, 8, "nvme", None, None, Some("francy"),
                        Some("tutte")).expect("preset francy tutte");
        // Mode senza preset: hardware dichiarato a mano.
        cmd_models_plan(16, 8, "nvme", None, None, None, Some("compositing"))
            .expect("mode compositing senza preset");
        // Errori chiari, niente fallback silenziosi.
        assert!(cmd_models_plan(16, 8, "nvme", None, None, Some("inesistente"), None).is_err());
        assert!(cmd_models_plan(16, 8, "nvme", None, None, Some("francy"),
                                Some("inesistente")).is_err());
    }
    #[test]
    fn models_download_assembla_parti_locali_senza_rete() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "vtool-cli-models-test-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dir_str = dir.to_string_lossy().into_owned();

        // Parti mancanti (32B): istruzioni + errore chiaro, niente download.
        let empty = dir.join("vuota");
        let error = cmd_models_download("qwen2.5-32b", &empty.to_string_lossy())
            .expect_err("senza parti deve dare istruzioni ed errore");
        assert!(error.to_string().contains("non assemblato"), "{error}");
        assert!(!empty.join("qwen2.5-32b-instruct-q4_k_m.gguf").exists());

        // Id sconosciuto: errore con elenco, nessuna rete.
        let error = cmd_models_download("modello-che-non-esiste", &dir_str)
            .expect_err("id sconosciuto");
        assert!(error.to_string().contains("sconosciuto"), "{error}");
        assert!(error.to_string().contains("qwen2.5-32b"), "{error}");

        // Parte locale + manifest sha: verifica e riassembla (whisper, 1 parte).
        let payload: Vec<u8> = (0..4096u32).map(|i| (i * 17 % 241) as u8).collect();
        std::fs::write(dir.join("ggml-small-q5_1.bin.part001"), &payload).unwrap();
        let part_sha = vtool_composite::packs::sha256_hex(&payload);
        std::fs::write(
            dir.join("whisper-small-q5_1.sha256.json"),
            format!("{{\"parts\":[{{\"file\":\"ggml-small-q5_1.bin.part001\",\"sha256\":\"{part_sha}\"}}],\"sha256_total\":\"{part_sha}\"}}"),
        ).unwrap();
        cmd_models_download("whisper-small-q5_1", &dir_str)
            .expect("assemble da parte locale verificata");
        assert_eq!(std::fs::read(dir.join("ggml-small-q5_1.bin")).unwrap(), payload);
        // Seconda chiamata: file già presente, sha totale verificato.
        cmd_models_download("whisper-small-q5_1", &dir_str)
            .expect("file già presente verificato");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
