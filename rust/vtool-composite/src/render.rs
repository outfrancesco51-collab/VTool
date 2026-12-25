//! Renderer timeline originale VTool (MIT), zero dipendenze, core+alloc.
//!
//! Compone una `Timeline` (crate::timeline) in un frame RGBA CPU:
//! tracce dal basso (indice 0 = V1) verso l'alto, tracce audio non
//! disegnano, clip Solid/Title/Media/Compound/Adjustment/Gap,
//! keyframe AnimProp valutati al tempo LOCALE della clip
//! (t - clip.start, clampato in durata), transform
//! posizione/scala/rotazione/opacità, blend mode da stringa,
//! catena EffectSpec, transizioni tra clip adiacenti.
//!
//! Placeholder dichiarato: il motore Rust non decodifica video, quindi
//! le clip Media sono rese come pattern procedurale deterministico
//! B/N derivato da nome/media_ref (gradiente + barre animate +
//! titolo), NON come fotogramma reale del file. Compound senza figli
//! usa lo stesso placeholder; con figli li compone ricorsivamente
//! (tempi figli relativi all'inizio del compound).
//! Nessun codice copiato da Venturi (GPL-3.0) o altri progetti.

use alloc::{string::String, vec, vec::Vec};
use crate::effects;
use crate::timeline::{Clip, ClipKind, EffectSpec, Timeline, Track,
                      TrackKind, TransitionKind};
use crate::{apply_effect, blend_pixel, clamp01, lerp, BlendMode,
            Effect, RgbaImage};

// ---------- blend / effetti da EffectSpec ----------

pub fn parse_blend_mode(text: &str) -> BlendMode {
    match text.to_ascii_lowercase().as_str() {
        "screen" => BlendMode::Screen,
        "multiply" => BlendMode::Multiply,
        "overlay" => BlendMode::Overlay,
        "add" | "addition" | "linear_dodge" => BlendMode::Add,
        "softlight" | "soft_light" | "soft-light" => BlendMode::SoftLight,
        "difference" => BlendMode::Difference,
        _ => BlendMode::Normal,
    }
}

fn overlay_mix(base: &RgbaImage, gen: &RgbaImage, mix: f32,
               screen: bool) -> RgbaImage {
    let mut out = base.clone();
    for y in 0..base.height as i32 {
        for x in 0..base.width as i32 {
            let b = base.get(x, y);
            let g = gen.get(x, y);
            let i = out.idx(x as u32, y as u32);
            for c in 0..3 {
                let target = if screen {
                    1.0 - (1.0 - b[c]) * (1.0 - g[c])
                } else { g[c] };
                out.pixels[i][c] = clamp01(lerp(b[c], target, mix));
            }
        }
    }
    out
}

/// Applica un EffectSpec. Semantica amount/amount2 (0 = default
/// sensato dove 0 non è un valore utile, dichiarato per effetto):
/// blur σ=amount px · bloom soglia=amount(0→.6) intensità=amount2(0→1)
/// glow intensità=amount(0→.6) raggio=amount2(0→6) · vignette amount
/// grade esposizione×=amount(0→1) saturazione=amount2(0→1)
/// grain amount(0→.08, seed animato da local_time) · sharpen amount(0→1)
/// chromatic offset px=amount(0→3) · posterize livelli=amount(0→4)
/// pixelate/mosaic blocco=amount(0→8) · edge forza=amount(0→1.5)
/// hue gradi=amount · shadow dx=amount(0→8) dy=amount2(0→8)
/// chroma tolleranza=amount(0→.35) softness=amount2(0→.25), chiave verde
/// fractal/cell/caustics/ramp mix=amount(0→.5) scala=amount2
/// flare intensità=amount(0→.8) cx frazione=amount2(0→.5)
/// displacement px=amount(0→12), mappa = fractal noise interno
/// echo PARZIALE: senza storia frame è identità (decay=amount)
/// block-dissolve/gradient-wipe/shatter progresso=amount(0→.5)
/// verso trasparente (effetto su clip, non transizione timeline)
/// roughen px=amount(0→4) · cartoon livelli=amount(0→5) edge=amount2(0→.8)
/// bevel depth=amount(0→1) angolo luce=amount2 · liquify forza=amount
/// (0→10) amount2>=1 = twirl altrimenti push.
/// Kind sconosciuti: ignorati (immagine invariata).
pub fn apply_effect_spec(img: &RgbaImage, spec: &EffectSpec,
                         local_time: f32) -> RgbaImage {
    if !spec.enabled { return img.clone(); }
    let kind: String = spec.kind.to_ascii_lowercase()
        .chars().map(|c| if c == '-' || c == ' ' { '_' } else { c })
        .collect();
    let (a, a2) = (spec.amount, spec.amount2);
    let def = |v: f32, d: f32| if v == 0.0 { d } else { v };
    let (w, h) = (img.width, img.height);
    match kind.as_str() {
        "blur" | "gaussian_blur" => effects::gaussian_blur(img, a),
        "bloom" => apply_effect(img, Effect::Bloom {
            threshold: def(a, 0.6), intensity: def(a2, 1.0), radius: 6 }),
        "glow" => apply_effect(img, Effect::Glow {
            intensity: def(a, 0.6),
            radius: def(a2, 6.0).round().clamp(1.0, 64.0) as u32 }),
        "vignette" => apply_effect(img, Effect::Vignette { amount: a }),
        "grade" | "color_grade" => apply_effect(img, Effect::Grade {
            exposure: def(a, 1.0), contrast: 1.0,
            saturation: def(a2, 1.0) }),
        "grain" | "film_grain" => effects::film_grain(
            img, def(a, 0.08),
            7 + (local_time.max(0.0) * 24.0) as u64),
        "sharpen" => apply_effect(img, Effect::Sharpen {
            amount: def(a, 1.0) }),
        "chromatic" | "chromatic_aberration" => apply_effect(
            img, Effect::Chromatic {
                offset: def(a, 3.0).round() as i32 }),
        "posterize" => apply_effect(img, Effect::Posterize {
            levels: def(a, 4.0).round().clamp(2.0, 64.0) as u32 }),
        "invert" => apply_effect(img, Effect::Invert),
        "grayscale" | "greyscale" | "bw" => {
            apply_effect(img, Effect::Grayscale)
        }
        "sepia" => apply_effect(img, Effect::Sepia),
        "pixelate" | "mosaic" => effects::mosaic(
            img, def(a, 8.0).round().clamp(1.0, 256.0) as u32),
        "edge" | "edge_detect" => apply_effect(img, Effect::EdgeDetect {
            strength: def(a, 1.5) }),
        "hue" | "hue_rotate" => apply_effect(
            img, Effect::HueRotate { degrees: a }),
        "shadow" | "drop_shadow" => effects::drop_shadow(
            img, def(a, 8.0).round() as i32,
            def(a2, 8.0).round() as i32, 4.0, 0.55),
        "chroma" | "chroma_key" | "key" => effects::chroma_key(
            img, [0.0, 1.0, 0.0], def(a, 0.35), def(a2, 0.25), 0.9),
        // --- catalogo AE-like ---
        "fractal" | "fractal_noise" => {
            let gen = effects::fractal_noise(
                w, h, def(a2, 48.0), 4, 7, local_time * 0.5);
            overlay_mix(img, &gen, clamp01(def(a, 0.5)), true)
        }
        "cell" | "cell_pattern" => {
            let gen = effects::cell_pattern(w, h, def(a2, 24.0), 11);
            overlay_mix(img, &gen, clamp01(def(a, 0.5)), false)
        }
        "caustics" => {
            let gen = effects::caustics(w, h, local_time, def(a2, 28.0));
            overlay_mix(img, &gen, clamp01(def(a, 0.6)), true)
        }
        "ramp" | "gradient_ramp" | "gradient" => {
            let gen = effects::gradient_ramp(
                w, h, a2, &[(0.0, 0.0), (0.5, 0.55), (1.0, 1.0)]);
            overlay_mix(img, &gen, clamp01(def(a, 0.5)), false)
        }
        "flare" | "lens_flare" => effects::lens_flare(
            img, def(a2, 0.5) * w as f32, h as f32 * 0.4, def(a, 0.8)),
        "displacement" | "displacement_map" => {
            // nessuna mappa esterna nella clip: fractal noise interno
            // animato dal tempo locale come mappa di spostamento
            let map = effects::fractal_noise(
                w, h, 36.0, 3, 23, local_time * 0.3);
            let px = def(a, 12.0);
            effects::displacement_map(img, &map, px, px)
        }
        "echo" => {
            // PARZIALE dichiarato: l'echo vero richiede la storia dei
            // frame precedenti, che render_timeline (frame singolo)
            // non ha. Con il solo frame corrente è identità per
            // qualsiasi decay; effects::echo è completo per chi ha
            // la sequenza di frame.
            effects::echo(&[img.clone()], def(a, 0.5))
        }
        "block_dissolve" => {
            let empty = RgbaImage::new(w, h, [0.0; 4]);
            effects::block_dissolve(img, &empty, def(a, 0.5),
                                    def(a2, 16.0).round()
                                        .clamp(1.0, 256.0) as u32, 5)
        }
        "gradient_wipe" => {
            let empty = RgbaImage::new(w, h, [0.0; 4]);
            effects::gradient_wipe(img, &empty, def(a, 0.5), a2, 0.08)
        }
        "shatter" => effects::shatter_base(img, def(a, 0.5), 4),
        "roughen" | "roughen_edges" => {
            effects::roughen_edges(img, def(a, 4.0), 9)
        }
        "cartoon" => effects::cartoon(
            img, def(a, 5.0).round().clamp(2.0, 32.0) as u32,
            def(a2, 0.8)),
        "bevel" | "bevel_emboss" => {
            effects::bevel_emboss(img, def(a, 1.0), a2)
        }
        "liquify" => {
            let twirl = a2 >= 1.0;
            let strength = if twirl {
                def(a, 10.0) * 0.12
            } else { def(a, 10.0) };
            effects::liquify_base(
                img, w as f32 / 2.0, h as f32 / 2.0,
                (w.min(h) as f32 / 2.0).max(1.0), strength,
                if twirl { effects::LiquifyMode::Twirl }
                else { effects::LiquifyMode::Push })
        }
        _ => img.clone(),
    }
}

// ---------- sorgenti clip ----------

fn hash_str(text: &str) -> u64 {
    // FNV-1a: deterministico tra run/piattaforme
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for b in text.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Placeholder Media/Compound-vuoto: pattern B/N deterministico da
/// nome+media_ref (gradiente, barre con highlight animato dal tempo
/// sorgente, cornice, titolo). Dichiarato: NON è il fotogramma reale.
fn media_placeholder(clip: &Clip, t: f32, w: u32, h: u32) -> RgbaImage {
    let seed = hash_str(&clip.name) ^ hash_str(&clip.media_ref);
    let g = |shift: u64| ((seed >> shift) & 0xFF) as f32 / 255.0;
    let (g0, g1, g2) = (0.08 + g(0) * 0.25, 0.35 + g(8) * 0.4,
                        0.10 + g(16) * 0.3);
    let angle = (seed % 180) as f32;
    let mut img = effects::gradient_ramp(
        w, h, angle, &[(0.0, g0), (0.55, g1), (1.0, g2)]);
    // barre verticali + highlight che scorre col tempo sorgente
    let src_t = clip.source_time_at(t);
    let phase = (src_t * 0.15) % 1.0;
    for y in 0..h {
        for x in 0..w {
            let u = x as f32 / w.max(1) as f32;
            let stripe = ((u * 8.0) as i32) % 2 == 0;
            let hl = (1.0 - ((u - phase).abs() * 6.0).min(1.0)) * 0.25;
            let i = img.idx(x, y);
            let mul = if stripe { 1.0 } else { 0.72 };
            for c in 0..3 {
                img.pixels[i][c] = clamp01(img.pixels[i][c] * mul + hl);
            }
            // cornice
            if x < 2 || y < 2 || x + 2 >= w || y + 2 >= h {
                img.pixels[i] = [0.85, 0.85, 0.85, 1.0];
            }
        }
    }
    let label = if !clip.text.is_empty() { &clip.text }
                else { &clip.name };
    if !label.is_empty() && w >= 24 && h >= 16 {
        let scale = (h / 72).clamp(1, 8);
        let title = effects::title_image(
            w, h, label, scale, [1.0, 1.0, 1.0, 0.95], [0.0; 4]);
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let top = title.get(x, y);
                if top[3] > 0.01 {
                    let base = img.get(x, y);
                    img.set(x as u32, y as u32,
                            blend_pixel(base, top, BlendMode::Normal, 1.0));
                }
            }
        }
    }
    img
}

fn clip_source(clip: &Clip, t: f32, w: u32, h: u32,
               proj: (u32, u32)) -> RgbaImage {
    match clip.kind {
        ClipKind::Solid => effects::solid_image(w, h, clip.color),
        ClipKind::Title => {
            let text = if !clip.text.is_empty() { &clip.text }
                       else { &clip.name };
            let scale = (h / 64).clamp(1, 16);
            // Ombra + contorno scuri: titolo leggibile anche su fondi chiari.
            let style = effects::TitleStyle {
                fg: clip.color,
                bg: [0.0; 4],
                stroke: [0.0, 0.0, 0.0, 0.85],
                stroke_px: (scale / 4).max(1),
                shadow_dx: (scale / 2).max(1) as i32,
                shadow_dy: (scale / 2).max(1) as i32,
                shadow_color: [0.0, 0.0, 0.0, 0.65],
            };
            effects::title_image_styled(w, h, text, scale, &style)
        }
        ClipKind::Compound if !clip.children.is_empty() => {
            // figli con tempi relativi all'inizio del compound
            let local = clip.local_time(t);
            let mut canvas = RgbaImage::new(w, h, [0.0; 4]);
            for child in &clip.children {
                if !child.enabled || !child.contains(local) {
                    continue;
                }
                if matches!(child.kind, ClipKind::Adjustment
                            | ClipKind::Gap) {
                    if matches!(child.kind, ClipKind::Adjustment) {
                        canvas = apply_adjustment_clip(
                            &canvas, child, local);
                    }
                    continue;
                }
                let layer = clip_layer(child, local, w, h, proj);
                composite(&mut canvas, &layer,
                          parse_blend_mode(&child.blend));
            }
            canvas
        }
        ClipKind::Media | ClipKind::Compound => {
            media_placeholder(clip, t, w, h)
        }
        ClipKind::Adjustment | ClipKind::Gap => {
            RgbaImage::new(w, h, [0.0; 4])
        }
    }
}

fn apply_adjustment_clip(canvas: &RgbaImage, clip: &Clip,
                         t: f32) -> RgbaImage {
    let local = clip.local_time(t).clamp(0.0, clip.duration.max(0.0));
    let mut adjusted = canvas.clone();
    for spec in &clip.effects {
        adjusted = apply_effect_spec(&adjusted, spec, local);
    }
    let opacity = clamp01(clip.opacity.value_at(local));
    if opacity >= 0.999 { return adjusted; }
    let mut out = canvas.clone();
    for (o, (b, a)) in out.pixels.iter_mut()
        .zip(canvas.pixels.iter().zip(adjusted.pixels.iter())) {
        for c in 0..4 { o[c] = lerp(b[c], a[c], opacity); }
    }
    out
}

/// Layer completo di una clip a tempo timeline t (valutato anche
/// fuori dalla sua finestra per le transizioni: il tempo locale dei
/// keyframe è clampato in [0, durata]): sorgente -> effetti ->
/// transform (posizione in pixel a risoluzione progetto, scalata
/// alla risoluzione di render; centro canvas = posizione 0,0).
fn clip_layer(clip: &Clip, t: f32, w: u32, h: u32,
              proj: (u32, u32)) -> RgbaImage {
    let local = clip.local_time(t).clamp(0.0, clip.duration.max(0.0));
    let mut img = clip_source(clip, t, w, h, proj);
    for spec in &clip.effects {
        img = apply_effect_spec(&img, spec, local);
    }
    let sx = w as f32 / proj.0.max(1) as f32;
    let sy = h as f32 / proj.1.max(1) as f32;
    let pos = (w as f32 / 2.0 + clip.position_x.value_at(local) * sx,
               h as f32 / 2.0 + clip.position_y.value_at(local) * sy);
    effects::transform_clip_image(
        &img, pos, clip.scale.value_at(local),
        clip.rotation.value_at(local), w, h,
        clamp01(clip.opacity.value_at(local)))
}

fn composite(canvas: &mut RgbaImage, layer: &RgbaImage, mode: BlendMode) {
    for y in 0..canvas.height as i32 {
        for x in 0..canvas.width as i32 {
            let top = layer.get(x, y);
            if top[3] <= 0.001 { continue; }
            let base = canvas.get(x, y);
            canvas.set(x as u32, y as u32,
                       blend_pixel(base, top, mode, 1.0));
        }
    }
}

/// Miscela due layer secondo il tipo di transizione (progress 0..1).
pub fn blend_transition(a: &RgbaImage, b: &RgbaImage,
                        kind: TransitionKind, progress: f32)
    -> RgbaImage {
    let p = clamp01(progress);
    let (w, h) = (a.width, a.height);
    let mut out = RgbaImage::new(w, h, [0.0; 4]);
    for y in 0..h as i32 {
        for x in 0..w as i32 {
            let pa = a.get(x, y);
            let pb = b.get(x, y);
            let px = match kind {
                TransitionKind::CrossDissolve => {
                    let mut px = [0.0f32; 4];
                    for c in 0..4 { px[c] = lerp(pa[c], pb[c], p); }
                    px
                }
                TransitionKind::Wipe => {
                    // fronte con feather ~2% larghezza
                    let u = x as f32 / w.max(1) as f32;
                    let feather = 0.02;
                    let mix_b = clamp01(
                        (p * (1.0 + 2.0 * feather) - feather - u)
                        / (2.0 * feather) + 0.5);
                    let mut px = [0.0f32; 4];
                    for c in 0..4 { px[c] = lerp(pa[c], pb[c], mix_b); }
                    px
                }
                TransitionKind::Slide => {
                    // push: a esce a sinistra, b entra da destra
                    let boundary = (1.0 - p) * w as f32;
                    if (x as f32) < boundary {
                        a.get(x + (p * w as f32) as i32, y)
                    } else {
                        b.get(x - boundary as i32, y)
                    }
                }
                TransitionKind::Zoom => {
                    // b scala 0.5->1 dal centro sopra a, alpha = p
                    let scale = 0.5 + 0.5 * p;
                    let cx = w as f32 / 2.0;
                    let cy = h as f32 / 2.0;
                    let sx = cx + (x as f32 - cx) / scale;
                    let sy = cy + (y as f32 - cy) / scale;
                    if sx >= 0.0 && sy >= 0.0 && sx < w as f32
                        && sy < h as f32 {
                        let zb = b.sample_bilinear(sx, sy);
                        let mut px = [0.0f32; 4];
                        for c in 0..4 { px[c] = lerp(pa[c], zb[c], p); }
                        px
                    } else { pa }
                }
                TransitionKind::DipToBlack => {
                    let (src, k) = if p < 0.5 {
                        (pa, 1.0 - 2.0 * p)
                    } else {
                        (pb, 2.0 * p - 1.0)
                    };
                    [src[0] * k, src[1] * k, src[2] * k,
                     lerp(pa[3], pb[3], p)]
                }
            };
            out.set(x as u32, y as u32, px);
        }
    }
    out
}

// ---------- render principale ----------

fn render_track(canvas: &mut RgbaImage, track: &Track, tl: &Timeline,
                t: f32, w: u32, h: u32) {
    let proj = (tl.width, tl.height);
    // transizione attiva con clip prima/dopo il taglio?
    let mut handled: Vec<u64> = Vec::new();
    for trans in &track.transitions {
        let Some(progress) = trans.progress_at(t) else { continue };
        let before = track.clips.iter()
            .filter(|c| c.enabled && c.start < trans.at
                    && c.end() <= trans.at + 0.001
                    && !matches!(c.kind, ClipKind::Adjustment
                                 | ClipKind::Gap))
            .max_by(|a, b| a.end().partial_cmp(&b.end())
                    .unwrap_or(core::cmp::Ordering::Equal));
        let after = track.clips.iter()
            .filter(|c| c.enabled && c.start >= trans.at - 0.001
                    && !matches!(c.kind, ClipKind::Adjustment
                                 | ClipKind::Gap))
            .min_by(|a, b| a.start.partial_cmp(&b.start)
                    .unwrap_or(core::cmp::Ordering::Equal));
        if let (Some(a), Some(b)) = (before, after) {
            if a.id == b.id { continue; }
            let t_a = t.clamp(a.start, (a.end() - 0.0001).max(a.start));
            let t_b = t.clamp(b.start, (b.end() - 0.0001).max(b.start));
            let layer_a = clip_layer(a, t_a, w, h, proj);
            let layer_b = clip_layer(b, t_b, w, h, proj);
            let blended = blend_transition(&layer_a, &layer_b,
                                           trans.kind, progress);
            composite(canvas, &blended, BlendMode::Normal);
            handled.push(a.id);
            handled.push(b.id);
            break;
        }
    }
    for clip in &track.clips {
        if !clip.enabled || handled.contains(&clip.id)
            || !clip.contains(t) {
            continue;
        }
        let is_adjustment = matches!(clip.kind, ClipKind::Adjustment)
            || matches!(track.kind, TrackKind::Adjustment);
        if is_adjustment {
            *canvas = apply_adjustment_clip(canvas, clip, t);
        } else if matches!(clip.kind, ClipKind::Gap) {
            continue;
        } else {
            let layer = clip_layer(clip, t, w, h, proj);
            composite(canvas, &layer, parse_blend_mode(&clip.blend));
        }
    }
}

/// Renderizza il frame della timeline al tempo t (secondi) alla
/// risoluzione richiesta (può differire da quella progetto: proxy).
/// Fondo nero opaco; tracce in ordine crescente (0 = più in basso);
/// audio ignorate; muted saltate; se una traccia video è in solo,
/// solo quelle in solo disegnano.
pub fn render_timeline(tl: &Timeline, t: f32, width: u32,
                       height: u32) -> RgbaImage {
    let mut canvas = RgbaImage::new(width, height, [0.0, 0.0, 0.0, 1.0]);
    if width == 0 || height == 0 { return canvas; }
    let any_solo = tl.tracks.iter().any(|tr| {
        tr.solo && !tr.muted && !matches!(tr.kind, TrackKind::Audio)
    });
    for track in &tl.tracks {
        if matches!(track.kind, TrackKind::Audio) || track.muted {
            continue;
        }
        if any_solo && !track.solo { continue; }
        render_track(&mut canvas, track, tl, t, width, height);
    }
    canvas
}

/// Sequenza di frame da start_s, a fps dati (indipendenti dagli fps
/// progetto), `frames` immagini.
pub fn render_sequence(tl: &Timeline, start_s: f32, fps: f32,
                       frames: usize, width: u32, height: u32)
    -> Vec<RgbaImage> {
    let fps = fps.max(0.01);
    (0..frames).map(|i| {
        render_timeline(tl, start_s + i as f32 / fps, width, height)
    }).collect()
}

// ---------- cache LRU / proxy / export ----------

/// Cache frame LRU: chiave (indice frame quantizzato agli fps
/// progetto, larghezza, altezza). Una cache per timeline (la chiave
/// non include l'identità della timeline: usare `clear` se si cambia
/// progetto o si edita). Contatori hits/misses pubblici.
#[derive(Debug)]
pub struct FrameCache {
    pub capacity: usize,
    pub hits: u64,
    pub misses: u64,
    entries: Vec<((i64, u32, u32), RgbaImage)>, // [0] = meno recente
}
impl FrameCache {
    pub fn new(capacity: usize) -> Self {
        Self { capacity, hits: 0, misses: 0, entries: Vec::new() }
    }
    pub fn len(&self) -> usize { self.entries.len() }
    pub fn is_empty(&self) -> bool { self.entries.is_empty() }
    pub fn clear(&mut self) { self.entries.clear(); }
    pub fn get_or_render(&mut self, tl: &Timeline, t: f32,
                         width: u32, height: u32) -> RgbaImage {
        let fps = tl.fps.fps_f32().max(0.01);
        let key = ((t * fps).round() as i64, width, height);
        if let Some(pos) = self.entries.iter().position(|(k, _)| *k == key) {
            self.hits += 1;
            let entry = self.entries.remove(pos);
            let img = entry.1.clone();
            self.entries.push(entry); // diventa più recente
            return img;
        }
        self.misses += 1;
        // render al tempo quantizzato al frame: cache coerente
        let frame_t = key.0 as f32 / fps;
        let img = render_timeline(tl, frame_t, width, height);
        if self.capacity > 0 {
            self.entries.push((key, img.clone()));
            while self.entries.len() > self.capacity {
                self.entries.remove(0);
            }
        }
        img
    }
}
impl Default for FrameCache {
    fn default() -> Self { Self::new(64) }
}

#[derive(Clone, Debug)]
pub struct ProxyProfile {
    pub name: &'static str,
    pub scale: f32,
}
impl ProxyProfile {
    pub fn full() -> Self { Self { name: "full", scale: 1.0 } }
    pub fn half() -> Self { Self { name: "half", scale: 0.5 } }
    pub fn quarter() -> Self { Self { name: "quarter", scale: 0.25 } }
    pub fn eighth() -> Self { Self { name: "eighth", scale: 0.125 } }
    pub fn presets() -> Vec<ProxyProfile> {
        vec![Self::full(), Self::half(), Self::quarter(), Self::eighth()]
    }
    pub fn dims(&self, width: u32, height: u32) -> (u32, u32) {
        (((width as f32 * self.scale).round() as u32).max(1),
         ((height as f32 * self.scale).round() as u32).max(1))
    }
}

#[derive(Clone, Debug)]
pub struct ExportPreset {
    pub name: &'static str,
    pub width: u32,
    pub height: u32,
    pub fps: f32,
}
impl ExportPreset {
    pub fn presets() -> Vec<ExportPreset> {
        vec![
            ExportPreset { name: "2160p", width: 3840, height: 2160, fps: 30.0 },
            ExportPreset { name: "1080p", width: 1920, height: 1080, fps: 30.0 },
            ExportPreset { name: "720p", width: 1280, height: 720, fps: 30.0 },
            ExportPreset { name: "540p", width: 960, height: 540, fps: 30.0 },
            ExportPreset { name: "verticale", width: 1080, height: 1920, fps: 30.0 },
            ExportPreset { name: "quadrato", width: 1080, height: 1080, fps: 30.0 },
        ]
    }
    pub fn by_name(name: &str) -> Option<ExportPreset> {
        Self::presets().into_iter().find(|p| p.name == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keyframe::Interp;
    use crate::timeline::{Rational, Transition};
    fn solid_clip(id: u64, start: f32, dur: f32,
                  color: [f32; 4]) -> Clip {
        let mut c = Clip::new(id, "solido", ClipKind::Solid, start, dur);
        c.color = color;
        c
    }
    fn timeline_with(tracks: Vec<Track>) -> Timeline {
        let mut tl = Timeline::new("test", Rational::FPS_30, 64, 36);
        tl.tracks = tracks;
        tl
    }
    fn video_track(id: u64, clips: Vec<Clip>) -> Track {
        let mut tr = Track::new(id, "V", TrackKind::Video);
        tr.clips = clips;
        tr
    }
    #[test]
    fn solid_plus_title_two_tracks() {
        let bg = video_track(1, vec![
            solid_clip(1, 0.0, 4.0, [0.8, 0.1, 0.1, 1.0])]);
        let mut title = Clip::new(2, "titolo", ClipKind::Title, 0.0, 4.0);
        title.text = String::from("OK");
        title.color = [1.0, 1.0, 1.0, 1.0];
        let fg = video_track(2, vec![title]);
        // traccia audio con solido bianco: non deve disegnare
        let mut audio = Track::new(3, "A", TrackKind::Audio);
        audio.clips = vec![solid_clip(3, 0.0, 4.0, [1.0; 4])];
        let tl = timeline_with(vec![bg, fg, audio]);
        let frame = render_timeline(&tl, 1.0, 64, 36);
        assert!(frame.get(2, 2)[0] > 0.7 && frame.get(2, 2)[1] < 0.2,
                "sfondo rosso {:?}", frame.get(2, 2));
        let white = frame.pixels.iter()
            .filter(|p| p[0] > 0.9 && p[1] > 0.9).count();
        assert!(white > 10, "pixel titolo bianchi: {white}");
        // fuori dalle clip: nero
        let empty = render_timeline(&tl, 10.0, 64, 36);
        assert!(empty.pixels.iter().all(|p| p[0] < 0.01));
    }
    #[test]
    fn opacity_keyframe_local_time() {
        let mut clip = solid_clip(1, 1.0, 2.0, [1.0, 1.0, 1.0, 1.0]);
        clip.opacity.set_key(0.0, 0.0, Interp::Linear);
        clip.opacity.set_key(2.0, 1.0, Interp::Linear);
        let tl = timeline_with(vec![video_track(1, vec![clip])]);
        // t=1 -> locale 0 -> opacità 0 -> nero
        assert!(render_timeline(&tl, 1.0, 32, 18).get(16, 9)[0] < 0.02);
        // t=2 -> locale 1 -> opacità 0.5 -> grigio medio
        let mid = render_timeline(&tl, 2.0, 32, 18).get(16, 9)[0];
        assert!((mid - 0.5).abs() < 0.03, "metà fade {mid}");
        // t=2.9 -> locale 1.9 -> quasi bianco
        assert!(render_timeline(&tl, 2.9, 32, 18).get(16, 9)[0] > 0.9);
    }
    #[test]
    fn dissolve_transition_midpoint_is_mix() {
        let mut track = video_track(1, vec![
            solid_clip(1, 0.0, 2.0, [1.0, 0.0, 0.0, 1.0]),
            solid_clip(2, 2.0, 2.0, [0.0, 0.0, 1.0, 1.0]),
        ]);
        track.transitions = vec![Transition::new(
            1, TransitionKind::CrossDissolve, 2.0, 1.0)];
        let tl = timeline_with(vec![track]);
        let before = render_timeline(&tl, 1.4, 32, 18).get(16, 9);
        assert!(before[0] > 0.95 && before[2] < 0.05);
        let mid = render_timeline(&tl, 2.0, 32, 18).get(16, 9);
        assert!((mid[0] - 0.5).abs() < 0.03
                && (mid[2] - 0.5).abs() < 0.03,
                "dissolve a metà {mid:?}");
        let after = render_timeline(&tl, 2.6, 32, 18).get(16, 9);
        assert!(after[2] > 0.95 && after[0] < 0.05);
        // dip to black a metà = nero
        let a = effects::solid_image(8, 8, [1.0, 0.0, 0.0, 1.0]);
        let b = effects::solid_image(8, 8, [0.0, 0.0, 1.0, 1.0]);
        let dip = blend_transition(&a, &b,
                                   TransitionKind::DipToBlack, 0.5);
        assert!(dip.get(4, 4)[0] < 0.02 && dip.get(4, 4)[2] < 0.02);
        let wipe = blend_transition(&a, &b, TransitionKind::Wipe, 0.5);
        assert!(wipe.get(0, 4)[2] > 0.9 && wipe.get(7, 4)[0] > 0.9);
    }
    #[test]
    fn adjustment_grayscale_and_effect_chain() {
        let bg = video_track(1, vec![
            solid_clip(1, 0.0, 4.0, [0.9, 0.2, 0.2, 1.0])]);
        let mut adj = Clip::new(2, "adj", ClipKind::Adjustment, 0.0, 4.0);
        adj.effects = vec![EffectSpec::new("grayscale", 0.0)];
        let mut adj_track = Track::new(2, "ADJ", TrackKind::Adjustment);
        adj_track.clips = vec![adj];
        let tl = timeline_with(vec![bg, adj_track]);
        let p = render_timeline(&tl, 1.0, 32, 18).get(16, 9);
        assert!((p[0] - p[1]).abs() < 0.02 && (p[1] - p[2]).abs() < 0.02,
                "adjustment grayscale {p:?}");
        // catena effetti su clip: invert + kind sconosciuto ignorato
        let mut clip = solid_clip(1, 0.0, 4.0, [1.0, 1.0, 1.0, 1.0]);
        clip.effects = vec![EffectSpec::new("invert", 0.0),
                            EffectSpec::new("non_esiste", 3.0)];
        let tl2 = timeline_with(vec![video_track(1, vec![clip])]);
        assert!(render_timeline(&tl2, 1.0, 32, 18).get(16, 9)[0] < 0.02);
        // nuovi kind AE-like non devono esplodere e devono cambiare
        for kind in ["fractal", "cell", "flare", "displacement", "echo",
                     "block-dissolve", "gradient-wipe", "mosaic",
                     "roughen", "cartoon", "bevel", "liquify",
                     "caustics", "shatter", "ramp"] {
            // gradiente con alpha a rettangolo: anche mosaic/bevel
            // (identità su immagine piatta) devono agire
            let mut img = effects::gradient_ramp(
                48, 27, 20.0, &[(0.0, 0.1), (1.0, 0.9)]);
            for y in 0..27u32 {
                for x in 0..48u32 {
                    let inside = (10..38).contains(&x)
                        && (6..21).contains(&y);
                    let i = img.idx(x, y);
                    img.pixels[i][3] = if inside { 1.0 } else { 0.15 };
                }
            }
            // amount ha unità diverse per kind (px/livelli/progresso)
            let amount = match kind {
                "mosaic" => 8.0, "roughen" => 4.0, "cartoon" => 5.0,
                "liquify" => 10.0, "displacement" => 12.0,
                _ => 0.5,
            };
            let out = apply_effect_spec(
                &img, &EffectSpec::new(kind, amount), 0.5);
            assert_eq!((out.width, out.height), (48, 27), "{kind}");
            if kind != "echo" {
                assert_ne!(out.pixels, img.pixels, "{kind} deve agire");
            }
        }
    }
    #[test]
    fn transform_scale_position_and_blend_screen() {
        let mut clip = solid_clip(1, 0.0, 4.0, [1.0, 1.0, 1.0, 1.0]);
        clip.scale = crate::keyframe::AnimProp::new("scale", 0.5);
        let tl = timeline_with(vec![video_track(1, vec![clip])]);
        let frame = render_timeline(&tl, 1.0, 64, 36);
        assert!(frame.get(32, 18)[0] > 0.9);   // centro coperto
        assert!(frame.get(2, 2)[0] < 0.05);    // angolo fuori clip
        // blend screen: grigio su grigio schiarisce vs normal
        let bg = video_track(1, vec![
            solid_clip(1, 0.0, 4.0, [0.5, 0.5, 0.5, 1.0])]);
        let mut top = solid_clip(2, 0.0, 4.0, [0.5, 0.5, 0.5, 1.0]);
        top.blend = String::from("screen");
        let tl2 = timeline_with(vec![bg, video_track(2, vec![top])]);
        let p = render_timeline(&tl2, 1.0, 32, 18).get(16, 9)[0];
        assert!((p - 0.75).abs() < 0.03, "screen {p}");
    }
    #[test]
    fn media_placeholder_and_compound() {
        let mut media = Clip::new(1, "clip vacanze", ClipKind::Media,
                                  0.0, 4.0);
        media.media_ref = String::from("vacanze.mp4");
        let tl = timeline_with(vec![video_track(1, vec![media])]);
        let f1 = render_timeline(&tl, 1.0, 64, 36);
        let f2 = render_timeline(&tl, 1.0, 64, 36);
        assert_eq!(f1.pixels, f2.pixels); // deterministico
        let varied = f1.pixels.iter()
            .filter(|p| p[0] > 0.15).count();
        assert!(varied > 200, "placeholder non vuoto: {varied}");
        // compound con figlio solido verde ritardato di 1s locale
        let mut compound = Clip::new(1, "comp", ClipKind::Compound,
                                     0.0, 4.0);
        compound.children = vec![
            solid_clip(2, 1.0, 2.0, [0.0, 0.9, 0.0, 1.0])];
        let tl2 = timeline_with(vec![video_track(1, vec![compound])]);
        assert!(render_timeline(&tl2, 0.5, 32, 18).get(16, 9)[1] < 0.05);
        assert!(render_timeline(&tl2, 1.5, 32, 18).get(16, 9)[1] > 0.8);
    }
    #[test]
    fn frame_cache_hits_misses_eviction() {
        let tl = timeline_with(vec![video_track(1, vec![
            solid_clip(1, 0.0, 4.0, [0.2, 0.4, 0.6, 1.0])])]);
        let mut cache = FrameCache::new(2);
        let a = cache.get_or_render(&tl, 1.0, 32, 18);
        let b = cache.get_or_render(&tl, 1.001, 32, 18); // stesso frame
        assert_eq!(a.pixels, b.pixels);
        assert_eq!((cache.hits, cache.misses), (1, 1));
        cache.get_or_render(&tl, 2.0, 32, 18);
        cache.get_or_render(&tl, 3.0, 32, 18); // evince il più vecchio
        assert_eq!(cache.len(), 2);
        cache.get_or_render(&tl, 1.0, 32, 18); // era stato evinto: miss
        assert_eq!(cache.misses, 4);
        cache.clear();
        assert!(cache.is_empty());
    }
    #[test]
    fn proxy_export_presets_and_sequence() {
        assert_eq!(ProxyProfile::half().dims(1920, 1080), (960, 540));
        assert_eq!(ProxyProfile::quarter().dims(1920, 1080), (480, 270));
        assert_eq!(ProxyProfile::eighth().dims(1920, 1080), (240, 135));
        assert_eq!(ProxyProfile::presets().len(), 4);
        let presets = ExportPreset::presets();
        assert_eq!(presets.len(), 6);
        let vertical = ExportPreset::by_name("verticale").unwrap();
        assert_eq!((vertical.width, vertical.height), (1080, 1920));
        assert!(ExportPreset::by_name("inesistente").is_none());
        let tl = timeline_with(vec![video_track(1, vec![
            solid_clip(1, 0.0, 4.0, [0.3, 0.3, 0.3, 1.0])])]);
        let seq = render_sequence(&tl, 0.0, 10.0, 3, 32, 18);
        assert_eq!(seq.len(), 3);
        assert!(seq.iter().all(|f| f.width == 32 && f.height == 18));
    }
}
