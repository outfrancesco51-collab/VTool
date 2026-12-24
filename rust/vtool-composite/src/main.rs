//! vtool-composite CLI: demo render, profili, info. Zero dipendenze.
use std::process::ExitCode;
use vtool_composite::{demo_scene, CpuBackend, PlatformProfile, RenderBackend,
                      WgpuReadyBackend};

fn arg(args: &[String], name: &str, default: &str) -> String {
    args.windows(2)
        .find(|w| w[0] == name)
        .map(|w| w[1].clone())
        .unwrap_or_else(|| default.to_string())
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(|s| s.as_str()) {
        Some("demo") => {
            let out = arg(&args, "--out", "vtool-composite-frame.png");
            let time: f32 = arg(&args, "--time", "1.0").parse().unwrap_or(1.0);
            let width: u32 = arg(&args, "--width", "960").parse().unwrap_or(960);
            let height: u32 = arg(&args, "--height", "540").parse().unwrap_or(540);
            let frames: u32 = arg(&args, "--frames", "1").parse().unwrap_or(1);
            let scene = demo_scene(width, height);
            let backend = WgpuReadyBackend { gpu_available: false };
            for i in 0..frames.max(1) {
                let t = time + i as f32 / scene.timeline.fps;
                let frame = backend.render(&scene, t);
                let path = if frames > 1 {
                    out.replace(".png", &format!("-{i:04}.png"))
                        .replace(".ppm", &format!("-{i:04}.ppm"))
                } else { out.clone() };
                let bytes = if path.ends_with(".ppm") { frame.to_ppm() }
                            else { frame.to_png() };
                match std::fs::write(&path, &bytes) {
                    Ok(()) => println!("frame {path} {}x{} t={t:.2}s backend={} {} byte",
                                       width, height, backend.name(), bytes.len()),
                    Err(e) => { eprintln!("scrittura {path} fallita: {e}");
                                return ExitCode::FAILURE; }
                }
            }
            ExitCode::SUCCESS
        }
        Some("profiles") => {
            for profile in PlatformProfile::all() {
                let (name, w, h, note) = profile.describe();
                println!("{name:<10} {w}x{h}  {note}");
            }
            ExitCode::SUCCESS
        }
        Some("info") | None => {
            println!("vtool-composite 6.5.1.0 — compositing Rust originale VTool (MIT)");
            println!("nodi: source/effect/transform3d/blend/mask/output");
            println!("timeline: keyframe + easing (linear/in/out/in-out/bezier/bounce/elastic/hold)");
            println!("effetti: blur bloom glow chromatic vignette grade sharpen pixelate");
            println!("         invert grayscale sepia posterize edge hue-rotate");
            println!("strumenti: brush eraser clone flood-fill selection crop resize");
            println!("backend: {} | {}", CpuBackend.name(),
                     WgpuReadyBackend { gpu_available: false }.name());
            println!("uso: vtool-composite demo --out frame.png --time 1.0 --frames 30");
            println!("     vtool-composite profiles");
            ExitCode::SUCCESS
        }
        Some(other) => {
            eprintln!("comando sconosciuto: {other} (demo|profiles|info)");
            ExitCode::FAILURE
        }
    }
}
