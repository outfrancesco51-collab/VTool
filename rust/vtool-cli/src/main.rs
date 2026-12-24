//! VTool CLI — Rust + ratatui (https://ratatui.rs/)
//! Progress bars, search-by-name, vision hooks, doctor, API client.

use anyhow::{Context, Result};
use clap::{Parser, Subcommand};
use indicatif::{ProgressBar, ProgressStyle};
use serde_json::Value;
use std::io::{self, Write};
use std::time::Duration;

#[derive(Parser, Debug)]
#[command(name = "vtool-cli", version = "6.5.1.0", about = "VTool terminal UI (ratatui)")]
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
    fn composite_crate_collegata() {
        let scene = vtool_composite::demo_scene(160, 90);
        use vtool_composite::RenderBackend;
        let frame = vtool_composite::CpuBackend.render(&scene, 1.0);
        assert_eq!((frame.width, frame.height), (160, 90));
        assert!(frame.to_png().starts_with(&[137, 80, 78, 71]));
    }
}
