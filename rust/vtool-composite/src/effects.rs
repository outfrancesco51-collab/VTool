//! Effetti immagine originali VTool (MIT), zero dipendenze, core+alloc.
//!
//! Blur gaussiano separabile vero, grana film deterministica, ombra,
//! chroma key con spill suppression, maschere poligonali con feather,
//! titoli con font bitmap 5×7 disegnato qui, solidi/gradienti B/N,
//! adjustment layer, tracking a template generico (SAD normalizzato:
//! nessun riconoscimento facciale/biometria), stima shift per
//! stabilizzazione, profondità di campo progressiva, transform clip.
//! Nessun codice copiato da Venturi (GPL-3.0) o altri progetti.

use alloc::{vec, vec::Vec};
use crate::audio::{cos_full, exp_full, sin_full};
use crate::{apply_effect, blend_pixel, clamp01, lerp, sqrt_approx,
            BlendMode, Effect, RgbaImage};

// ---------- blur gaussiano / grana / ombra / chroma ----------

/// Blur gaussiano separabile: kernel exp(-x²/2σ²) raggio ceil(3σ),
/// bordi clampati. σ <= 0.05 = copia invariata.
pub fn gaussian_blur(img: &RgbaImage, sigma: f32) -> RgbaImage {
    if sigma <= 0.05 || img.width == 0 || img.height == 0 {
        return img.clone();
    }
    let radius = (3.0 * sigma).ceil() as i32;
    let mut kernel = Vec::with_capacity((2 * radius + 1) as usize);
    let mut sum = 0.0f32;
    for i in -radius..=radius {
        let w = exp_full(-(i * i) as f32 / (2.0 * sigma * sigma));
        kernel.push(w);
        sum += w;
    }
    for w in kernel.iter_mut() { *w /= sum; }
    let pass = |src: &RgbaImage, horizontal: bool| -> RgbaImage {
        let mut out = RgbaImage::new(src.width, src.height, [0.0; 4]);
        for y in 0..src.height as i32 {
            for x in 0..src.width as i32 {
                let mut acc = [0.0f32; 4];
                for (ki, &w) in kernel.iter().enumerate() {
                    let d = ki as i32 - radius;
                    let (sx, sy) = if horizontal {
                        ((x + d).clamp(0, src.width as i32 - 1), y)
                    } else {
                        (x, (y + d).clamp(0, src.height as i32 - 1))
                    };
                    let p = src.get(sx, sy);
                    for c in 0..4 { acc[c] += p[c] * w; }
                }
                out.set(x as u32, y as u32, acc);
            }
        }
        out
    };
    pass(&pass(img, true), false)
}

fn hash_pixel(x: u32, y: u32, seed: u64) -> f32 {
    // splitmix64 su coordinate+seed: rumore deterministico -1..1
    let mut z = seed
        ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
}

/// Grana film monocromatica deterministica: stesso seed = stessa
/// grana (niente sfarfallio casuale tra render dello stesso frame;
/// variare seed per frame se si vuole grana animata).
pub fn film_grain(img: &RgbaImage, amount: f32, seed: u64) -> RgbaImage {
    let mut out = img.clone();
    for y in 0..img.height {
        for x in 0..img.width {
            let n = hash_pixel(x, y, seed) * amount;
            let i = out.idx(x, y);
            for c in 0..3 {
                out.pixels[i][c] = clamp01(out.pixels[i][c] + n);
            }
        }
    }
    out
}

/// Ombra portata: silhouette nera dall'alpha, sfocata (σ = blur),
/// spostata di (dx,dy), composita sotto l'immagine originale.
pub fn drop_shadow(img: &RgbaImage, dx: i32, dy: i32, blur: f32,
                   opacity: f32) -> RgbaImage {
    let mut silhouette = RgbaImage::new(img.width, img.height, [0.0; 4]);
    for (i, p) in img.pixels.iter().enumerate() {
        silhouette.pixels[i] = [0.0, 0.0, 0.0, p[3] * clamp01(opacity)];
    }
    let shadow = gaussian_blur(&silhouette, blur);
    let mut out = RgbaImage::new(img.width, img.height, [0.0; 4]);
    for y in 0..img.height as i32 {
        for x in 0..img.width as i32 {
            let sh = shadow.get(x - dx, y - dy);
            let base = blend_pixel([0.0; 4], sh, BlendMode::Normal, 1.0);
            let top = img.get(x, y);
            out.set(x as u32, y as u32,
                    blend_pixel(base, top, BlendMode::Normal, 1.0));
        }
    }
    out
}

/// Chroma key: distanza RGB dal colore chiave; alpha 0 entro
/// `tolerance`, 1 oltre tolerance+softness, raccordo smoothstep.
/// `spill` 0..1 riduce il canale dominante della chiave (es. verde)
/// verso gli altri canali sui pixel semi-trasparenti/bordo.
pub fn chroma_key(img: &RgbaImage, key: [f32; 3], tolerance: f32,
                  softness: f32, spill: f32) -> RgbaImage {
    // canale dominante della chiave
    let dom = if key[0] >= key[1] && key[0] >= key[2] { 0 }
              else if key[1] >= key[2] { 1 } else { 2 };
    let mut out = img.clone();
    for p in out.pixels.iter_mut() {
        let d = sqrt_approx((p[0] - key[0]).powi(2)
                            + (p[1] - key[1]).powi(2)
                            + (p[2] - key[2]).powi(2));
        let t = clamp01((d - tolerance) / softness.max(1e-4));
        let alpha = t * t * (3.0 - 2.0 * t);
        // spill suppression proporzionale a quanto il pixel è "chiave"
        let others = (0..3).filter(|&c| c != dom)
            .map(|c| p[c]).fold(0.0f32, f32::max);
        if p[dom] > others {
            let excess = p[dom] - others;
            p[dom] -= excess * clamp01(spill) * (1.0 - alpha * 0.5);
        }
        p[3] *= alpha;
    }
    out
}

// ---------- maschera poligonale ----------

/// Maschera a percorso poligonale (coordinate pixel immagine).
/// alpha: point-in-polygon (ray casting) + distanza dal bordo più
/// vicino per il feather: alpha = clamp01(0.5 + dist_con_segno/feather).
#[derive(Clone, Debug)]
pub struct MaskPath {
    pub points: Vec<(f32, f32)>,
    pub feather: f32,
    pub invert: bool,
}
impl MaskPath {
    pub fn new(points: Vec<(f32, f32)>, feather: f32) -> Self {
        Self { points, feather, invert: false }
    }
    fn inside(&self, x: f32, y: f32) -> bool {
        let pts = &self.points;
        if pts.len() < 3 { return false; }
        let mut inside = false;
        let mut j = pts.len() - 1;
        for i in 0..pts.len() {
            let (xi, yi) = pts[i];
            let (xj, yj) = pts[j];
            if (yi > y) != (yj > y) {
                let x_cross = xi + (y - yi) / (yj - yi) * (xj - xi);
                if x < x_cross { inside = !inside; }
            }
            j = i;
        }
        inside
    }
    fn edge_distance(&self, x: f32, y: f32) -> f32 {
        let pts = &self.points;
        let mut best = f32::MAX;
        for i in 0..pts.len() {
            let (ax, ay) = pts[i];
            let (bx, by) = pts[(i + 1) % pts.len()];
            let (dx, dy) = (bx - ax, by - ay);
            let len2 = dx * dx + dy * dy;
            let t = if len2 < 1e-9 { 0.0 }
                    else { clamp01(((x - ax) * dx + (y - ay) * dy) / len2) };
            let (px, py) = (ax + dx * t, ay + dy * t);
            let d = sqrt_approx((x - px).powi(2) + (y - py).powi(2));
            if d < best { best = d; }
        }
        best
    }
    pub fn alpha(&self, x: f32, y: f32) -> f32 {
        if self.points.len() < 3 {
            return if self.invert { 1.0 } else { 0.0 };
        }
        let inside = self.inside(x, y);
        let raw = if self.feather <= 0.0 {
            if inside { 1.0 } else { 0.0 }
        } else {
            let signed = if inside { self.edge_distance(x, y) }
                         else { -self.edge_distance(x, y) };
            clamp01(0.5 + signed / self.feather)
        };
        if self.invert { 1.0 - raw } else { raw }
    }
}
pub fn apply_mask(img: &RgbaImage, mask: &MaskPath) -> RgbaImage {
    let mut out = img.clone();
    for y in 0..img.height {
        for x in 0..img.width {
            let i = out.idx(x, y);
            out.pixels[i][3] *= mask.alpha(x as f32 + 0.5, y as f32 + 0.5);
        }
    }
    out
}

// ---------- font bitmap 5×7 originale + titoli ----------

/// Glifo 5×7: 7 righe, bit 4 = colonna sinistra. Disegnato a mano per
/// questo progetto (forme standard delle lettere, nessun font copiato).
/// Minuscole -> maiuscole; caratteri ignoti -> riquadro.
fn glyph(ch: char) -> [u8; 7] {
    match ch.to_ascii_uppercase() {
        'A' => [0b01110,0b10001,0b10001,0b11111,0b10001,0b10001,0b10001],
        'B' => [0b11110,0b10001,0b10001,0b11110,0b10001,0b10001,0b11110],
        'C' => [0b01110,0b10001,0b10000,0b10000,0b10000,0b10001,0b01110],
        'D' => [0b11100,0b10010,0b10001,0b10001,0b10001,0b10010,0b11100],
        'E' => [0b11111,0b10000,0b10000,0b11110,0b10000,0b10000,0b11111],
        'F' => [0b11111,0b10000,0b10000,0b11110,0b10000,0b10000,0b10000],
        'G' => [0b01110,0b10001,0b10000,0b10111,0b10001,0b10001,0b01111],
        'H' => [0b10001,0b10001,0b10001,0b11111,0b10001,0b10001,0b10001],
        'I' => [0b01110,0b00100,0b00100,0b00100,0b00100,0b00100,0b01110],
        'J' => [0b00111,0b00010,0b00010,0b00010,0b00010,0b10010,0b01100],
        'K' => [0b10001,0b10010,0b10100,0b11000,0b10100,0b10010,0b10001],
        'L' => [0b10000,0b10000,0b10000,0b10000,0b10000,0b10000,0b11111],
        'M' => [0b10001,0b11011,0b10101,0b10101,0b10001,0b10001,0b10001],
        'N' => [0b10001,0b11001,0b10101,0b10011,0b10001,0b10001,0b10001],
        'O' => [0b01110,0b10001,0b10001,0b10001,0b10001,0b10001,0b01110],
        'P' => [0b11110,0b10001,0b10001,0b11110,0b10000,0b10000,0b10000],
        'Q' => [0b01110,0b10001,0b10001,0b10001,0b10101,0b10010,0b01101],
        'R' => [0b11110,0b10001,0b10001,0b11110,0b10100,0b10010,0b10001],
        'S' => [0b01111,0b10000,0b10000,0b01110,0b00001,0b00001,0b11110],
        'T' => [0b11111,0b00100,0b00100,0b00100,0b00100,0b00100,0b00100],
        'U' => [0b10001,0b10001,0b10001,0b10001,0b10001,0b10001,0b01110],
        'V' => [0b10001,0b10001,0b10001,0b10001,0b10001,0b01010,0b00100],
        'W' => [0b10001,0b10001,0b10001,0b10101,0b10101,0b10101,0b01010],
        'X' => [0b10001,0b01010,0b00100,0b00100,0b00100,0b01010,0b10001],
        'Y' => [0b10001,0b10001,0b01010,0b00100,0b00100,0b00100,0b00100],
        'Z' => [0b11111,0b00001,0b00010,0b00100,0b01000,0b10000,0b11111],
        '0' => [0b01110,0b10001,0b10011,0b10101,0b11001,0b10001,0b01110],
        '1' => [0b00100,0b01100,0b00100,0b00100,0b00100,0b00100,0b01110],
        '2' => [0b01110,0b10001,0b00001,0b00110,0b01000,0b10000,0b11111],
        '3' => [0b11111,0b00010,0b00100,0b00010,0b00001,0b10001,0b01110],
        '4' => [0b00010,0b00110,0b01010,0b10010,0b11111,0b00010,0b00010],
        '5' => [0b11111,0b10000,0b11110,0b00001,0b00001,0b10001,0b01110],
        '6' => [0b00110,0b01000,0b10000,0b11110,0b10001,0b10001,0b01110],
        '7' => [0b11111,0b00001,0b00010,0b00100,0b01000,0b01000,0b01000],
        '8' => [0b01110,0b10001,0b10001,0b01110,0b10001,0b10001,0b01110],
        '9' => [0b01110,0b10001,0b10001,0b01111,0b00001,0b00010,0b01100],
        ' ' => [0; 7],
        '.' => [0,0,0,0,0,0b01100,0b01100],
        ',' => [0,0,0,0,0b01100,0b00100,0b01000],
        '!' => [0b00100,0b00100,0b00100,0b00100,0b00100,0,0b00100],
        '?' => [0b01110,0b10001,0b00001,0b00110,0b00100,0,0b00100],
        ':' => [0,0b01100,0b01100,0,0b01100,0b01100,0],
        ';' => [0,0b01100,0b01100,0,0b01100,0b00100,0b01000],
        '\'' => [0b00100,0b00100,0b01000,0,0,0,0],
        '"' => [0b01010,0b01010,0b01010,0,0,0,0],
        '-' => [0,0,0,0b11111,0,0,0],
        '+' => [0,0b00100,0b00100,0b01110,0b00100,0b00100,0],
        '/' => [0b00001,0b00010,0b00010,0b00100,0b01000,0b01000,0b10000],
        '(' => [0b00010,0b00100,0b01000,0b01000,0b01000,0b00100,0b00010],
        ')' => [0b01000,0b00100,0b00010,0b00010,0b00010,0b00100,0b01000],
        '&' => [0b01100,0b10010,0b10100,0b01000,0b10101,0b10010,0b01101],
        '%' => [0b11001,0b11010,0b00010,0b00100,0b01000,0b01011,0b10011],
        '_' => [0,0,0,0,0,0,0b11111],
        '=' => [0,0,0b11111,0,0b11111,0,0],
        '*' => [0,0b10101,0b01110,0b11111,0b01110,0b10101,0],
        _ => [0b11111,0b10001,0b10001,0b10001,0b10001,0b10001,0b11111],
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TitleStyle {
    pub fg: [f32; 4],
    pub bg: [f32; 4],
    pub stroke: [f32; 4],
    pub stroke_px: u32,
    pub shadow_dx: i32,
    pub shadow_dy: i32,
    pub shadow_color: [f32; 4],
}
impl Default for TitleStyle {
    fn default() -> Self {
        Self { fg: [1.0, 1.0, 1.0, 1.0], bg: [0.0, 0.0, 0.0, 0.0],
               stroke: [0.0, 0.0, 0.0, 1.0], stroke_px: 0,
               shadow_dx: 0, shadow_dy: 0,
               shadow_color: [0.0, 0.0, 0.0, 0.6] }
    }
}

/// Titolo centrato, multi-riga con '\n'. `scale` = pixel per cella del
/// glifo (glifo 5×7, avanzamento 6). Se il testo non entra, la scala
/// viene ridotta fino a 1 per farlo stare nella larghezza.
pub fn title_image_styled(width: u32, height: u32, text: &str,
                          scale: u32, style: &TitleStyle) -> RgbaImage {
    let mut out = RgbaImage::new(width, height, style.bg);
    let lines: Vec<Vec<char>> = text.split('\n')
        .map(|l| l.chars().collect()).collect();
    let max_chars = lines.iter().map(|l| l.len()).max().unwrap_or(0);
    if max_chars == 0 || width == 0 || height == 0 { return out; }
    let mut s = scale.max(1);
    while s > 1 && (max_chars as u32 * 6 - 1) * s > width { s -= 1; }
    while s > 1 && (lines.len() as u32 * 9 - 2) * s > height { s -= 1; }
    let text_w = (max_chars as i32 * 6 - 1) * s as i32;
    let text_h = (lines.len() as i32 * 9 - 2) * s as i32;
    let ox = (width as i32 - text_w) / 2;
    let oy = (height as i32 - text_h) / 2;
    // maschera testo: (x,y) pixel immagine -> dentro un glifo?
    let in_text = |x: i32, y: i32| -> bool {
        let lx = x - ox;
        let ly = y - oy;
        if lx < 0 || ly < 0 { return false; }
        let cell_x = lx / s as i32;
        let cell_y = ly / s as i32;
        let line = (cell_y / 9) as usize;
        let row = (cell_y % 9) as usize;
        if row >= 7 || line >= lines.len() { return false; }
        let chars = &lines[line];
        // centra ogni riga rispetto alla più lunga
        let line_offset = (max_chars as i32 - chars.len() as i32) * 3;
        let cx = cell_x - line_offset;
        if cx < 0 { return false; }
        let char_idx = (cx / 6) as usize;
        let col = (cx % 6) as usize;
        if col >= 5 || char_idx >= chars.len() { return false; }
        glyph(chars[char_idx])[row] >> (4 - col) & 1 == 1
    };
    let pad = style.stroke_px as i32
        + style.shadow_dx.abs().max(style.shadow_dy.abs()) + 1;
    for y in (oy - pad).max(0)..(oy + text_h + pad).min(height as i32) {
        for x in (ox - pad).max(0)..(ox + text_w + pad).min(width as i32) {
            let mut px = out.get(x, y);
            if (style.shadow_dx != 0 || style.shadow_dy != 0)
                && in_text(x - style.shadow_dx, y - style.shadow_dy) {
                px = blend_pixel(px, style.shadow_color,
                                 BlendMode::Normal, 1.0);
            }
            if style.stroke_px > 0 && !in_text(x, y) {
                let r = style.stroke_px as i32;
                let mut near = false;
                'outer: for dy in -r..=r {
                    for dx in -r..=r {
                        if in_text(x + dx, y + dy) { near = true; break 'outer; }
                    }
                }
                if near {
                    px = blend_pixel(px, style.stroke, BlendMode::Normal, 1.0);
                }
            }
            if in_text(x, y) {
                px = blend_pixel(px, style.fg, BlendMode::Normal, 1.0);
            }
            out.set(x as u32, y as u32, px);
        }
    }
    out
}
/// Titolo semplice fg su bg (bg può essere trasparente per overlay).
pub fn title_image(width: u32, height: u32, text: &str, scale: u32,
                   fg: [f32; 4], bg: [f32; 4]) -> RgbaImage {
    let style = TitleStyle { fg, bg, ..Default::default() };
    title_image_styled(width, height, text, scale, &style)
}

// ---------- solidi / gradienti / adjustment ----------

pub fn solid_image(width: u32, height: u32, color: [f32; 4]) -> RgbaImage {
    RgbaImage::new(width, height, color)
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradientKind { Linear, Radial }
/// Gradiente tra due colori (con from/to grigi è il classico B/N).
/// Linear: direzione angle_deg (0 = sinistra->destra).
/// Radial: centro -> bordi (angle ignorato).
pub fn gradient_image(width: u32, height: u32, from: [f32; 4],
                      to: [f32; 4], kind: GradientKind,
                      angle_deg: f32) -> RgbaImage {
    let mut out = RgbaImage::new(width, height, from);
    let a = angle_deg * core::f32::consts::PI / 180.0;
    let (dx, dy) = (cos_full(a), sin_full(a));
    let (cx, cy) = (width as f32 / 2.0, height as f32 / 2.0);
    let max_r = sqrt_approx(cx * cx + cy * cy).max(1.0);
    for y in 0..height {
        for x in 0..width {
            let t = match kind {
                GradientKind::Linear => clamp01(0.5
                    + ((x as f32 / width.max(1) as f32 - 0.5) * dx
                       + (y as f32 / height.max(1) as f32 - 0.5) * dy)),
                GradientKind::Radial => clamp01(
                    sqrt_approx((x as f32 - cx).powi(2)
                                + (y as f32 - cy).powi(2)) / max_r),
            };
            let mut px = [0.0f32; 4];
            for c in 0..4 { px[c] = lerp(from[c], to[c], t); }
            out.set(x, y, px);
        }
    }
    out
}
/// Adjustment layer: grade (exposure moltiplicatore, come Effect::Grade
/// di lib.rs) + blur gaussiano opzionale, applicato all'intera immagine.
pub fn apply_adjustment(img: &RgbaImage, exposure: f32, contrast: f32,
                        saturation: f32, blur_sigma: f32) -> RgbaImage {
    let graded = apply_effect(img, Effect::Grade {
        exposure, contrast, saturation });
    if blur_sigma > 0.05 { gaussian_blur(&graded, blur_sigma) }
    else { graded }
}

// ---------- tracking template / stabilizzazione ----------

fn sad_at(frame: &RgbaImage, template: &RgbaImage,
          top_left_x: i32, top_left_y: i32) -> f32 {
    // SAD medio per canale RGB, 0 = identico, ~1 = opposto
    let mut acc = 0.0f32;
    let mut n = 0usize;
    for ty in 0..template.height as i32 {
        for tx in 0..template.width as i32 {
            let f = frame.get(top_left_x + tx, top_left_y + ty);
            let t = template.get(tx, ty);
            acc += (f[0] - t[0]).abs() + (f[1] - t[1]).abs()
                + (f[2] - t[2]).abs();
            n += 1;
        }
    }
    if n == 0 { f32::MAX } else { acc / (n as f32 * 3.0) }
}

/// Tracking a template generico (qualsiasi patch: oggetto, logo,
/// punto di ancoraggio — nessuna analisi di volti/identità).
/// Cerca il centro del template entro ±radius da search_center e
/// ritorna (centro_x, centro_y, score SAD normalizzato 0..1,
/// più basso = meglio). None se il template non entra nel frame.
pub fn track_template(frame: &RgbaImage, template: &RgbaImage,
                      search_center: (i32, i32), radius: i32)
    -> Option<(i32, i32, f32)> {
    if template.width == 0 || template.height == 0
        || template.width > frame.width
        || template.height > frame.height {
        return None;
    }
    let (hw, hh) = (template.width as i32 / 2, template.height as i32 / 2);
    let mut best: Option<(i32, i32, f32)> = None;
    for cy in search_center.1 - radius..=search_center.1 + radius {
        for cx in search_center.0 - radius..=search_center.0 + radius {
            let (tlx, tly) = (cx - hw, cy - hh);
            if tlx < 0 || tly < 0
                || tlx + template.width as i32 > frame.width as i32
                || tly + template.height as i32 > frame.height as i32 {
                continue;
            }
            let score = sad_at(frame, template, tlx, tly);
            if best.map(|(_, _, s)| score < s).unwrap_or(true) {
                best = Some((cx, cy, score));
            }
        }
    }
    best
}

/// Stima lo shift intero (dx,dy) del contenuto da `a` a `b`:
/// b(x,y) ≈ a(x-dx, y-dy). Ricerca esaustiva ±max_shift sulla
/// luminanza, SAD normalizzato sull'area di sovrapposizione
/// (richiesta almeno metà frame). Per stabilizzazione base.
pub fn estimate_shift(a: &RgbaImage, b: &RgbaImage,
                      max_shift: i32) -> (i32, i32) {
    let lum = |p: [f32; 4]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
    let (w, h) = (a.width.min(b.width) as i32, a.height.min(b.height) as i32);
    if w == 0 || h == 0 { return (0, 0); }
    let mut best = (0i32, 0i32);
    let mut best_score = f32::MAX;
    for dy in -max_shift..=max_shift {
        for dx in -max_shift..=max_shift {
            let mut acc = 0.0f32;
            let mut n = 0usize;
            for y in 0..h {
                for x in 0..w {
                    let (ax, ay) = (x - dx, y - dy);
                    if ax < 0 || ay < 0 || ax >= w || ay >= h { continue; }
                    acc += (lum(b.get(x, y)) - lum(a.get(ax, ay))).abs();
                    n += 1;
                }
            }
            if n < (w * h) as usize / 2 { continue; }
            let score = acc / n as f32;
            if score < best_score {
                best_score = score;
                best = (dx, dy);
            }
        }
    }
    best
}

// ---------- profondità di campo / transform clip ----------

/// Profondità di campo approssimata: nitido alla riga focus_y,
/// blur crescente allontanandosi (4 livelli gaussiani interpolati).
/// Modello a bande orizzontali (tilt-shift), non depth-map reale.
pub fn depth_of_field(img: &RgbaImage, focus_y: f32,
                      max_blur: f32) -> RgbaImage {
    if max_blur <= 0.05 || img.height == 0 { return img.clone(); }
    let levels: Vec<RgbaImage> = vec![
        img.clone(),
        gaussian_blur(img, max_blur / 3.0),
        gaussian_blur(img, max_blur * 2.0 / 3.0),
        gaussian_blur(img, max_blur),
    ];
    let mut out = img.clone();
    let half = (img.height as f32 / 2.0).max(1.0);
    for y in 0..img.height {
        let t = clamp01((y as f32 - focus_y).abs() / half) * 3.0;
        let lo = (t.floor() as usize).min(2);
        let frac = t - lo as f32;
        for x in 0..img.width {
            let a = levels[lo].get(x as i32, y as i32);
            let b = levels[lo + 1].get(x as i32, y as i32);
            let mut px = [0.0f32; 4];
            for c in 0..4 { px[c] = lerp(a[c], b[c], frac); }
            out.set(x, y, px);
        }
    }
    out
}

/// Trasforma una clip su canvas trasparente: `position` è il CENTRO
/// della clip in coordinate canvas, scale uniforme, rotazione in
/// gradi (oraria, y verso il basso), opacity moltiplica l'alpha.
/// Mappatura inversa + campionamento bilineare; fuori sorgente =
/// trasparente.
pub fn transform_clip_image(src: &RgbaImage, position: (f32, f32),
                            scale: f32, rotation_deg: f32,
                            canvas_w: u32, canvas_h: u32,
                            opacity: f32) -> RgbaImage {
    let mut out = RgbaImage::new(canvas_w, canvas_h, [0.0; 4]);
    let scale = if scale.abs() < 1e-4 { 1e-4 } else { scale };
    let a = rotation_deg * core::f32::consts::PI / 180.0;
    let (cos_a, sin_a) = (cos_full(a), sin_full(a));
    let (scx, scy) = (src.width as f32 / 2.0, src.height as f32 / 2.0);
    for y in 0..canvas_h {
        for x in 0..canvas_w {
            let dx = x as f32 + 0.5 - position.0;
            let dy = y as f32 + 0.5 - position.1;
            // inversa: ruota di -a, descala, ricentra sulla sorgente
            let lx = (dx * cos_a + dy * sin_a) / scale + scx;
            let ly = (-dx * sin_a + dy * cos_a) / scale + scy;
            if lx >= 0.0 && ly >= 0.0
                && lx < src.width as f32 && ly < src.height as f32 {
                let mut px = src.sample_bilinear(lx - 0.5, ly - 0.5);
                px[3] *= clamp01(opacity);
                out.set(x, y, px);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gaussian_blur_spreads_point() {
        let mut img = RgbaImage::new(31, 31, [0.0, 0.0, 0.0, 1.0]);
        img.set(15, 15, [1.0, 1.0, 1.0, 1.0]);
        let blurred = gaussian_blur(&img, 2.0);
        assert!(blurred.get(15, 15)[0] < 0.2);
        assert!(blurred.get(17, 15)[0] > 0.005);
        assert!(blurred.get(15, 15)[0] > blurred.get(19, 15)[0]);
        // energia circa conservata lontano dai bordi
        let total: f32 = blurred.pixels.iter().map(|p| p[0]).sum();
        assert!((total - 1.0).abs() < 0.05, "totale {total}");
        assert_eq!(gaussian_blur(&img, 0.0).pixels, img.pixels);
    }
    #[test]
    fn grain_deterministic_and_shadow() {
        let img = RgbaImage::new(16, 16, [0.5, 0.5, 0.5, 1.0]);
        let g1 = film_grain(&img, 0.1, 42);
        let g2 = film_grain(&img, 0.1, 42);
        let g3 = film_grain(&img, 0.1, 43);
        assert_eq!(g1.pixels, g2.pixels);
        assert_ne!(g1.pixels, g3.pixels);
        assert!(g1.pixels.iter().any(|p| (p[0] - 0.5).abs() > 0.01));
        let mut sq = RgbaImage::new(40, 40, [0.0; 4]);
        for y in 10..25 { for x in 10..25 { sq.set(x, y, [1.0, 0.0, 0.0, 1.0]); } }
        let sh = drop_shadow(&sq, 6, 6, 2.0, 0.8);
        assert!(sh.get(17, 17)[0] > 0.9);          // originale sopra
        let shadow_px = sh.get(29, 29);            // solo ombra
        assert!(shadow_px[3] > 0.2 && shadow_px[0] < 0.2);
        assert!(sh.get(2, 2)[3] < 0.05);           // lontano: trasparente
    }
    #[test]
    fn chroma_key_removes_green_keeps_subject() {
        let mut img = RgbaImage::new(20, 20, [0.0, 1.0, 0.0, 1.0]);
        for y in 5..15 { for x in 5..15 { img.set(x, y, [0.8, 0.2, 0.2, 1.0]); } }
        let keyed = chroma_key(&img, [0.0, 1.0, 0.0], 0.25, 0.35, 0.9);
        assert!(keyed.get(0, 0)[3] < 0.05);
        assert!(keyed.get(10, 10)[3] > 0.95);
        assert!(keyed.get(10, 10)[0] > 0.7);
    }
    #[test]
    fn mask_path_inside_feather_invert() {
        let tri = MaskPath::new(
            vec![(0.0, 0.0), (40.0, 0.0), (20.0, 40.0)], 0.0);
        assert_eq!(tri.alpha(20.0, 10.0), 1.0);
        assert_eq!(tri.alpha(2.0, 38.0), 0.0);
        let soft = MaskPath::new(
            vec![(10.0, 10.0), (30.0, 10.0), (30.0, 30.0), (10.0, 30.0)],
            10.0);
        assert!(soft.alpha(20.0, 20.0) > 0.95);
        let edge = soft.alpha(10.0, 20.0);
        assert!(edge > 0.3 && edge < 0.7, "bordo {edge}");
        assert!(soft.alpha(0.0, 20.0) < 0.05);
        let mut inv = soft.clone();
        inv.invert = true;
        assert!(inv.alpha(20.0, 20.0) < 0.05);
        let img = RgbaImage::new(40, 40, [1.0, 1.0, 1.0, 1.0]);
        let masked = apply_mask(&img, &soft);
        assert!(masked.get(20, 20)[3] > 0.95);
        assert!(masked.get(0, 0)[3] < 0.05);
    }
    #[test]
    fn title_renders_text_stroke_shadow() {
        let img = title_image(120, 40, "CIAO 123", 3,
                              [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]);
        let white = img.pixels.iter().filter(|p| p[0] > 0.9).count();
        assert!(white > 100, "pixel testo {white}");
        assert!(img.get(0, 0)[0] < 0.1);
        // minuscole = maiuscole, testo lungo si riduce per entrare
        let lower = title_image(120, 40, "ciao 123", 3,
                                [1.0; 4], [0.0, 0.0, 0.0, 1.0]);
        assert_eq!(img.pixels, lower.pixels);
        let long = title_image(60, 20, "TESTO MOLTO LUNGO", 4,
                               [1.0; 4], [0.0, 0.0, 0.0, 1.0]);
        assert!(long.pixels.iter().any(|p| p[0] > 0.9));
        let styled = title_image_styled(120, 40, "OK", 3, &TitleStyle {
            fg: [1.0, 1.0, 1.0, 1.0], bg: [0.0, 0.0, 0.0, 0.0],
            stroke: [1.0, 0.0, 0.0, 1.0], stroke_px: 1,
            shadow_dx: 3, shadow_dy: 3,
            shadow_color: [0.0, 0.0, 1.0, 0.8] });
        assert!(styled.pixels.iter().any(|p| p[0] > 0.9 && p[1] < 0.1),
                "stroke rosso presente");
        assert!(styled.pixels.iter().any(|p| p[2] > 0.5 && p[0] < 0.2),
                "ombra blu presente");
    }
    #[test]
    fn solid_gradient_adjustment() {
        let grad = gradient_image(32, 8, [0.0, 0.0, 0.0, 1.0],
                                  [1.0, 1.0, 1.0, 1.0],
                                  GradientKind::Linear, 0.0);
        assert!(grad.get(0, 4)[0] < 0.1 && grad.get(31, 4)[0] > 0.9);
        let radial = gradient_image(32, 32, [0.0, 0.0, 0.0, 1.0],
                                    [1.0, 1.0, 1.0, 1.0],
                                    GradientKind::Radial, 0.0);
        assert!(radial.get(16, 16)[0] < 0.1);
        assert!(radial.get(0, 0)[0] > 0.9);
        assert_eq!(solid_image(4, 4, [0.5; 4]).get(2, 2), [0.5; 4]);
        let red = solid_image(8, 8, [0.8, 0.1, 0.1, 1.0]);
        let adj = apply_adjustment(&red, 1.0, 1.0, 0.0, 0.0);
        let p = adj.get(4, 4);
        assert!((p[0] - p[1]).abs() < 0.02, "desaturato {p:?}");
    }
    #[test]
    fn track_template_and_estimate_shift() {
        // frame con un quadrato chiaro spostato rispetto al template
        let mut frame = RgbaImage::new(64, 48, [0.1, 0.1, 0.1, 1.0]);
        for y in 20..32 { for x in 34..46 {
            frame.set(x, y, [0.9, 0.9, 0.9, 1.0]);
        } }
        let template = crate::crop(&frame, 34, 20, 12, 12);
        let (cx, cy, score) = track_template(&frame, &template,
                                             (30, 24), 16).unwrap();
        assert_eq!((cx, cy), (40, 26));
        assert!(score < 0.01);
        assert!(track_template(&frame,
            &RgbaImage::new(100, 10, [0.0; 4]), (0, 0), 4).is_none());
        // shift: b = a con contenuto spostato di (+3,-2)
        let mut a = RgbaImage::new(48, 48, [0.0, 0.0, 0.0, 1.0]);
        for y in 10..22 { for x in 10..22 {
            a.set(x, y, [1.0, 1.0, 1.0, 1.0]);
        } }
        let mut b = RgbaImage::new(48, 48, [0.0, 0.0, 0.0, 1.0]);
        for y in 8..20 { for x in 13..25 {
            b.set(x, y, [1.0, 1.0, 1.0, 1.0]);
        } }
        assert_eq!(estimate_shift(&a, &b, 8), (3, -2));
        assert_eq!(estimate_shift(&a, &a, 8), (0, 0));
    }
    #[test]
    fn depth_of_field_and_transform_clip() {
        let mut img = RgbaImage::new(40, 40, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..40 { img.set(20, y, [1.0, 1.0, 1.0, 1.0]); }
        let dof = depth_of_field(&img, 20.0, 4.0);
        // alla riga di fuoco la linea resta nitida, lontano si allarga
        assert!(dof.get(20, 20)[0] > 0.9);
        assert!(dof.get(20, 0)[0] < 0.6);
        assert!(dof.get(23, 0)[0] > dof.get(23, 20)[0]);
        let src = solid_image(20, 10, [1.0, 0.0, 0.0, 1.0]);
        let placed = transform_clip_image(&src, (50.0, 30.0), 1.0, 0.0,
                                          100, 60, 1.0);
        assert!(placed.get(50, 30)[0] > 0.9 && placed.get(50, 30)[3] > 0.9);
        assert!(placed.get(5, 5)[3] < 0.05);
        // rotazione 90°: la clip 20×10 diventa alta e stretta
        let rotated = transform_clip_image(&src, (50.0, 30.0), 1.0, 90.0,
                                           100, 60, 0.5);
        assert!(rotated.get(50, 38)[3] > 0.3);
        assert!(rotated.get(58, 30)[3] < 0.05);
        assert!((rotated.get(50, 30)[3] - 0.5).abs() < 0.05);
        // scala 2 raddoppia l'ingombro
        let big = transform_clip_image(&src, (50.0, 30.0), 2.0, 0.0,
                                       100, 60, 1.0);
        assert!(big.get(68, 30)[3] > 0.9);
        assert!(placed.get(68, 30)[3] < 0.05);
    }
}

// ---------- catalogo AE-like (generatori/distorsioni/stilizzazione) ----------
// Sottoinsieme originale ispirato a funzionalità pubbliche tipo After
// Effects (Fractal Noise, Cell Pattern, Gradient Ramp, Lens Flare,
// Displacement Map, Echo, Block Dissolve, Gradient Wipe, Mosaic,
// Roughen Edges, Cartoon, Caustics, Shatter, Audio Waveform/Spectrum,
// Bevel & Emboss, Liquify). Implementazioni proprie da zero, B/N dove
// il catalogo VTool è monocromatico. posterize_time è un concetto di
// timeline (frame hold), non un effetto immagine: volutamente assente.

fn hash2(ix: i32, iy: i32, seed: u64) -> f32 {
    let mut z = seed
        ^ (ix as i64 as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (iy as i64 as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32
}
/// Value noise 2D smooth in [0,1] (lattice hash + smoothstep).
fn value_noise2(x: f32, y: f32, seed: u64) -> f32 {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let (fx, fy) = (x - ix as f32, y - iy as f32);
    let (ux, uy) = (fx * fx * (3.0 - 2.0 * fx),
                    fy * fy * (3.0 - 2.0 * fy));
    lerp(lerp(hash2(ix, iy, seed), hash2(ix + 1, iy, seed), ux),
         lerp(hash2(ix, iy + 1, seed), hash2(ix + 1, iy + 1, seed), ux),
         uy)
}
fn fbm(x: f32, y: f32, octaves: u32, seed: u64, evolution: f32) -> f32 {
    let octaves = octaves.clamp(1, 8);
    let (mut amp, mut freq, mut sum, mut norm) = (0.5f32, 1.0f32, 0.0, 0.0);
    for o in 0..octaves {
        let e = evolution * (o + 1) as f32;
        sum += amp * value_noise2(x * freq + e, y * freq + e * 0.73,
                                  seed.wrapping_add(o as u64 * 101));
        norm += amp;
        amp *= 0.5;
        freq *= 2.0;
    }
    clamp01(sum / norm.max(1e-6))
}

/// Fractal Noise: fBm value-noise originale, scala di grigi.
/// `scale` = pixel per cella base, `octaves` 1..8, `evolution`
/// sposta il campo (animare evolution = rumore che evolve).
pub fn fractal_noise(width: u32, height: u32, scale: f32, octaves: u32,
                     seed: u64, evolution: f32) -> RgbaImage {
    let scale = scale.max(1.0);
    let mut out = RgbaImage::new(width, height, [0.0, 0.0, 0.0, 1.0]);
    for y in 0..height {
        for x in 0..width {
            let v = fbm(x as f32 / scale, y as f32 / scale,
                        octaves, seed, evolution);
            out.set(x, y, [v, v, v, 1.0]);
        }
    }
    out
}

/// Cell Pattern: Voronoi F2-F1 su punti jittered deterministici,
/// celle chiare con bordi scuri. `scale` = lato cella in pixel.
pub fn cell_pattern(width: u32, height: u32, scale: f32,
                    seed: u64) -> RgbaImage {
    let scale = scale.max(2.0);
    let point = |cx: i32, cy: i32| -> (f32, f32) {
        ((cx as f32 + hash2(cx, cy, seed)) * scale,
         (cy as f32 + hash2(cx, cy, seed ^ 0xABCD)) * scale)
    };
    let mut out = RgbaImage::new(width, height, [0.0, 0.0, 0.0, 1.0]);
    for y in 0..height {
        for x in 0..width {
            let (cx, cy) = ((x as f32 / scale).floor() as i32,
                            (y as f32 / scale).floor() as i32);
            let (mut f1, mut f2) = (f32::MAX, f32::MAX);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (px, py) = point(cx + dx, cy + dy);
                    let d = sqrt_approx((x as f32 - px).powi(2)
                                        + (y as f32 - py).powi(2));
                    if d < f1 { f2 = f1; f1 = d; }
                    else if d < f2 { f2 = d; }
                }
            }
            let v = clamp01((f2 - f1) / (scale * 0.35));
            out.set(x, y, [v, v, v, 1.0]);
        }
    }
    out
}

/// Gradient Ramp B/N multi-stop: stops (posizione 0..1, valore 0..1),
/// interpolazione lineare, direzione angle_deg. Stop vuoti = 0->1.
pub fn gradient_ramp(width: u32, height: u32, angle_deg: f32,
                     stops: &[(f32, f32)]) -> RgbaImage {
    let mut sorted: Vec<(f32, f32)> = stops.to_vec();
    sorted.sort_by(|a, b| a.0.partial_cmp(&b.0)
        .unwrap_or(core::cmp::Ordering::Equal));
    if sorted.is_empty() { sorted = vec![(0.0, 0.0), (1.0, 1.0)]; }
    let a = angle_deg * core::f32::consts::PI / 180.0;
    let (dx, dy) = (cos_full(a), sin_full(a));
    let mut out = RgbaImage::new(width, height, [0.0, 0.0, 0.0, 1.0]);
    for y in 0..height {
        for x in 0..width {
            let t = clamp01(0.5
                + ((x as f32 / width.max(1) as f32 - 0.5) * dx
                   + (y as f32 / height.max(1) as f32 - 0.5) * dy));
            let v = if t <= sorted[0].0 {
                sorted[0].1
            } else if t >= sorted[sorted.len() - 1].0 {
                sorted[sorted.len() - 1].1
            } else {
                let mut v = sorted[sorted.len() - 1].1;
                for w in sorted.windows(2) {
                    if t <= w[1].0 {
                        let span = (w[1].0 - w[0].0).max(1e-9);
                        v = lerp(w[0].1, w[1].1, (t - w[0].0) / span);
                        break;
                    }
                }
                v
            };
            let v = clamp01(v);
            out.set(x, y, [v, v, v, 1.0]);
        }
    }
    out
}

/// Lens Flare additivo B/N: nucleo con falloff esponenziale, alone ad
/// anello e ghost lungo l'asse flare->centro immagine.
/// (cx,cy) in pixel, intensity scala l'aggiunta (1 = forte).
pub fn lens_flare(img: &RgbaImage, cx: f32, cy: f32,
                  intensity: f32) -> RgbaImage {
    let mut out = img.clone();
    let (w, h) = (img.width as f32, img.height as f32);
    let (icx, icy) = (w / 2.0, h / 2.0);
    let base_r = w.min(h).max(1.0);
    // ghost: (posizione lungo asse da flare a centro, raggio relativo, peso)
    let ghosts = [(0.55f32, 0.10f32, 0.20f32), (0.85, 0.06, 0.28),
                  (1.25, 0.14, 0.16), (1.70, 0.08, 0.22)];
    for y in 0..img.height {
        for x in 0..img.width {
            let (fx, fy) = (x as f32 - cx, y as f32 - cy);
            let d = sqrt_approx(fx * fx + fy * fy);
            let core = exp_full(-d / (base_r * 0.08));
            let halo_d = (d - base_r * 0.32).abs();
            let halo = 0.35 * exp_full(-halo_d / (base_r * 0.03));
            let mut add = core + halo;
            for (t, r, weight) in ghosts {
                let gx = cx + (icx - cx) * t;
                let gy = cy + (icy - cy) * t;
                let gd = sqrt_approx((x as f32 - gx).powi(2)
                                     + (y as f32 - gy).powi(2));
                let gr = base_r * r;
                if gd < gr {
                    let k = 1.0 - gd / gr;
                    add += weight * k * k;
                }
            }
            let i = out.idx(x, y);
            for c in 0..3 {
                out.pixels[i][c] =
                    clamp01(out.pixels[i][c] + add * intensity);
            }
            out.pixels[i][3] = out.pixels[i][3]
                .max(clamp01(add * intensity));
        }
    }
    out
}

/// Displacement Map: sposta il campionamento di
/// ((map.r-0.5)*2*amount_x, (map.g-0.5)*2*amount_y) pixel.
/// La mappa viene campionata in coordinate proporzionali (può avere
/// dimensioni diverse dall'immagine).
pub fn displacement_map(img: &RgbaImage, map: &RgbaImage,
                        amount_x: f32, amount_y: f32) -> RgbaImage {
    let mut out = RgbaImage::new(img.width, img.height, [0.0; 4]);
    if map.width == 0 || map.height == 0 { return img.clone(); }
    for y in 0..img.height {
        for x in 0..img.width {
            let mx = x as f32 * map.width as f32 / img.width.max(1) as f32;
            let my = y as f32 * map.height as f32 / img.height.max(1) as f32;
            let m = map.sample_bilinear(mx, my);
            let sx = x as f32 + (m[0] - 0.5) * 2.0 * amount_x;
            let sy = y as f32 + (m[1] - 0.5) * 2.0 * amount_y;
            if sx >= 0.0 && sy >= 0.0 && sx < img.width as f32
                && sy < img.height as f32 {
                out.set(x, y, img.sample_bilinear(sx, sy));
            }
        }
    }
    out
}

/// Echo: media pesata dei frame, frames[0] = più recente, peso
/// decay^i normalizzato (decay 0..1; 0 = solo frame corrente).
/// Frame vuoti: immagine 1×1 trasparente. Dimensioni dal primo frame.
pub fn echo(frames: &[RgbaImage], decay: f32) -> RgbaImage {
    if frames.is_empty() {
        return RgbaImage::new(1, 1, [0.0; 4]);
    }
    let decay = decay.clamp(0.0, 1.0);
    let (w, h) = (frames[0].width, frames[0].height);
    let mut out = RgbaImage::new(w, h, [0.0; 4]);
    let mut weight_sum = 0.0f32;
    let mut weight = 1.0f32;
    for frame in frames {
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let p = frame.get(x, y);
                let i = out.idx(x as u32, y as u32);
                for c in 0..4 { out.pixels[i][c] += p[c] * weight; }
            }
        }
        weight_sum += weight;
        weight *= decay;
    }
    if weight_sum > 0.0 {
        for p in out.pixels.iter_mut() {
            for c in 0..4 { p[c] = clamp01(p[c] / weight_sum); }
        }
    }
    out
}

/// Block Dissolve: blocchi block×block passano da a a b quando
/// l'hash deterministico del blocco è < progress.
pub fn block_dissolve(a: &RgbaImage, b: &RgbaImage, progress: f32,
                      block: u32, seed: u64) -> RgbaImage {
    let block = block.max(1) as i32;
    let p = clamp01(progress);
    let mut out = RgbaImage::new(a.width, a.height, [0.0; 4]);
    for y in 0..a.height as i32 {
        for x in 0..a.width as i32 {
            let h = hash2(x / block, y / block, seed);
            out.set(x as u32, y as u32,
                    if h < p { b.get(x, y) } else { a.get(x, y) });
        }
    }
    out
}

/// Gradient Wipe: fronte lineare lungo angle_deg con bordo morbido
/// softness 0..0.5 (frazione della diagonale). progress 0 = a, 1 = b.
pub fn gradient_wipe(a: &RgbaImage, b: &RgbaImage, progress: f32,
                     angle_deg: f32, softness: f32) -> RgbaImage {
    let ang = angle_deg * core::f32::consts::PI / 180.0;
    let (dx, dy) = (cos_full(ang), sin_full(ang));
    let s = softness.clamp(0.001, 0.5);
    let center = -s + clamp01(progress) * (1.0 + 2.0 * s);
    let mut out = RgbaImage::new(a.width, a.height, [0.0; 4]);
    for y in 0..a.height {
        for x in 0..a.width {
            let u = clamp01(0.5
                + ((x as f32 / a.width.max(1) as f32 - 0.5) * dx
                   + (y as f32 / a.height.max(1) as f32 - 0.5) * dy));
            let mix_b = clamp01((center - u) / (2.0 * s) + 0.5);
            let pa = a.get(x as i32, y as i32);
            let pb = b.get(x as i32, y as i32);
            let mut px = [0.0f32; 4];
            for c in 0..4 { px[c] = lerp(pa[c], pb[c], mix_b); }
            out.set(x, y, px);
        }
    }
    out
}

/// Mosaic: alias documentato del Pixelate di lib.rs (blocchi quadrati).
pub fn mosaic(img: &RgbaImage, block: u32) -> RgbaImage {
    apply_effect(img, Effect::Pixelate { block: block.max(1) })
}

/// Roughen Edges: sposta il campionamento con campo di rumore fBm
/// (±amount pixel), così i bordi alpha diventano irregolari.
/// amount 0 = copia invariata.
pub fn roughen_edges(img: &RgbaImage, amount: f32, seed: u64) -> RgbaImage {
    if amount <= 0.0 { return img.clone(); }
    let mut out = RgbaImage::new(img.width, img.height, [0.0; 4]);
    let cell = 14.0f32;
    for y in 0..img.height {
        for x in 0..img.width {
            let nx = fbm(x as f32 / cell, y as f32 / cell, 3, seed, 0.0);
            let ny = fbm(x as f32 / cell, y as f32 / cell, 3,
                         seed ^ 0x77AA, 0.0);
            let sx = x as f32 + (nx - 0.5) * 2.0 * amount;
            let sy = y as f32 + (ny - 0.5) * 2.0 * amount;
            if sx >= 0.0 && sy >= 0.0 && sx < img.width as f32
                && sy < img.height as f32 {
                out.set(x, y, img.sample_bilinear(sx, sy));
            }
        }
    }
    out
}

/// Cartoon: posterize a `levels` livelli + contorni scuri da edge
/// detection sovrapposti (edge_strength 0..1+).
pub fn cartoon(img: &RgbaImage, levels: u32,
               edge_strength: f32) -> RgbaImage {
    let flat = apply_effect(img, Effect::Posterize {
        levels: levels.clamp(2, 32) });
    let edges = apply_effect(img, Effect::EdgeDetect { strength: 2.0 });
    let mut out = flat;
    for (p, e) in out.pixels.iter_mut().zip(edges.pixels.iter()) {
        let k = clamp01(1.0 - e[0] * edge_strength.max(0.0));
        for c in 0..3 { p[c] = clamp01(p[c] * k); }
    }
    out
}

/// Caustics: filamenti luminosi da interferenza di due campi di
/// rumore in controfase temporale. `scale` = pixel per cella,
/// `time` anima il pattern. Generatore B/N, approssimazione
/// dichiarata (non simulazione ottica dell'acqua).
pub fn caustics(width: u32, height: u32, time: f32,
                scale: f32) -> RgbaImage {
    let scale = scale.max(2.0);
    let mut out = RgbaImage::new(width, height, [0.0, 0.0, 0.0, 1.0]);
    for y in 0..height {
        for x in 0..width {
            let (u, v) = (x as f32 / scale, y as f32 / scale);
            let a = fbm(u, v, 3, 1234, time * 0.35);
            let b = fbm(u * 1.7 + 5.2, v * 1.7 + 1.3, 3, 987,
                        -time * 0.28);
            let ridge = clamp01(1.0 - (a - b).abs() * 2.4);
            let val = ridge * ridge * ridge * ridge;
            out.set(x, y, [val, val, val, 1.0]);
        }
    }
    out
}

/// Shatter (base onesta): celle di griglia jittered (voronoi-ish,
/// non frattura fisica) che si allontanano dal centro e cadono con
/// progress 0..1, lasciando vuoti. Mappatura forward con splat
/// nearest: a progress alti compaiono buchi tra le celle, dichiarato.
pub fn shatter_base(img: &RgbaImage, progress: f32,
                    seed: u64) -> RgbaImage {
    let p = clamp01(progress);
    if p <= 0.0 { return img.clone(); }
    let cell = ((img.width / 10).max(6)) as i32;
    let (cx, cy) = (img.width as f32 / 2.0, img.height as f32 / 2.0);
    let mut out = RgbaImage::new(img.width, img.height, [0.0; 4]);
    for y in 0..img.height as i32 {
        for x in 0..img.width as i32 {
            let (gx, gy) = (x / cell, y / cell);
            let h1 = hash2(gx, gy, seed);
            let h2 = hash2(gx, gy, seed ^ 0x51F7);
            // direzione radiale dal centro cella + jitter, caduta ~p²
            let cell_cx = (gx * cell + cell / 2) as f32;
            let cell_cy = (gy * cell + cell / 2) as f32;
            let (mut dx, mut dy) = (cell_cx - cx, cell_cy - cy);
            let len = sqrt_approx(dx * dx + dy * dy).max(1.0);
            dx = dx / len + (h1 - 0.5) * 0.8;
            dy = dy / len + (h2 - 0.5) * 0.8;
            let spread = p * img.width as f32 * 0.22 * (0.4 + h1);
            let fall = p * p * img.height as f32 * 0.55 * (0.3 + h2);
            let nx = (x as f32 + dx * spread).round() as i32;
            let ny = (y as f32 + dy * spread * 0.5 + fall).round() as i32;
            if nx >= 0 && ny >= 0 && nx < img.width as i32
                && ny < img.height as i32 {
                let mut px = img.get(x, y);
                px[3] *= 1.0 - p * 0.25;
                out.set(nx as u32, ny as u32, px);
            }
        }
    }
    out
}

/// Audio Waveform (immagine): colonne min/max B/N su fondo nero,
/// linea centrale grigia. samples mono in [-1,1].
pub fn audio_waveform_image(samples: &[f32], width: u32,
                            height: u32) -> RgbaImage {
    let mut out = RgbaImage::new(width, height, [0.0, 0.0, 0.0, 1.0]);
    if width == 0 || height == 0 { return out; }
    let peaks = crate::audio::peaks(samples, width as usize);
    let mid = height as f32 / 2.0;
    for x in 0..width {
        out.set(x, (mid as u32).min(height - 1),
                [0.35, 0.35, 0.35, 1.0]);
        let (mn, mx) = peaks[x as usize];
        let y_top = (mid - clamp01(mx) * mid).round() as i32;
        let y_bot = (mid - (-clamp01(-mn)) * mid).round() as i32;
        for y in y_top.min(y_bot)..=y_top.max(y_bot) {
            if y >= 0 && y < height as i32 {
                out.set(x, y as u32, [1.0, 1.0, 1.0, 1.0]);
            }
        }
    }
    out
}

/// Audio Spectrum (immagine): barre B/N dal basso, una colonna per
/// bin raggruppato (max nel gruppo), normalizzato sul massimo.
/// `magnitudes` = ampiezze FFT già calcolate dal chiamante.
pub fn audio_spectrum_image(magnitudes: &[f32], width: u32,
                            height: u32) -> RgbaImage {
    let mut out = RgbaImage::new(width, height, [0.0, 0.0, 0.0, 1.0]);
    if width == 0 || height == 0 || magnitudes.is_empty() { return out; }
    let max_mag = magnitudes.iter().fold(0.0f32, |m, v| m.max(v.abs()))
        .max(1e-9);
    for x in 0..width {
        let start = x as usize * magnitudes.len() / width as usize;
        let end = (((x + 1) as usize * magnitudes.len())
            / width as usize).max(start + 1).min(magnitudes.len());
        let mag = magnitudes[start..end].iter()
            .fold(0.0f32, |m, v| m.max(v.abs())) / max_mag;
        let bar_h = (clamp01(mag) * height as f32).round() as u32;
        for i in 0..bar_h.min(height) {
            out.set(x, height - 1 - i, [1.0, 1.0, 1.0, 1.0]);
        }
    }
    out
}

/// Bevel & Emboss: gradiente dell'alpha come campo di altezza,
/// luce direzionale angle_deg; i bordi verso la luce schiariscono,
/// quelli opposti scuriscono. depth scala l'effetto (1 = medio).
pub fn bevel_emboss(img: &RgbaImage, depth: f32,
                    angle_deg: f32) -> RgbaImage {
    let a = angle_deg * core::f32::consts::PI / 180.0;
    let (lx, ly) = (cos_full(a), sin_full(a));
    let height_at = |x: i32, y: i32| img.get(x, y)[3];
    let mut out = img.clone();
    for y in 0..img.height as i32 {
        for x in 0..img.width as i32 {
            let gx = height_at(x + 1, y) - height_at(x - 1, y);
            let gy = height_at(x, y + 1) - height_at(x, y - 1);
            let shade = 1.0 + depth * (gx * lx + gy * ly);
            let i = out.idx(x as u32, y as u32);
            for c in 0..3 {
                out.pixels[i][c] = clamp01(out.pixels[i][c] * shade);
            }
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiquifyMode { Push, Twirl }
/// Liquify base: Push spinge il contenuto verso l'esterno dal centro
/// (strength in pixel), Twirl lo ruota attorno al centro (strength in
/// radianti al centro). Falloff (1-d²)² entro radius, mappatura inversa.
pub fn liquify_base(img: &RgbaImage, cx: f32, cy: f32, radius: f32,
                    strength: f32, mode: LiquifyMode) -> RgbaImage {
    let radius = radius.max(1.0);
    let mut out = RgbaImage::new(img.width, img.height, [0.0; 4]);
    for y in 0..img.height {
        for x in 0..img.width {
            let (dx, dy) = (x as f32 - cx, y as f32 - cy);
            let d = sqrt_approx(dx * dx + dy * dy) / radius;
            let (mut sx, mut sy) = (x as f32, y as f32);
            if d < 1.0 {
                let fall = (1.0 - d * d) * (1.0 - d * d);
                match mode {
                    LiquifyMode::Push => {
                        let len = (d * radius).max(1e-4);
                        sx -= dx / len * strength * fall;
                        sy -= dy / len * strength * fall;
                    }
                    LiquifyMode::Twirl => {
                        let ang = strength * fall;
                        let (ca, sa) = (cos_full(ang), sin_full(ang));
                        sx = cx + dx * ca + dy * sa;
                        sy = cy - dx * sa + dy * ca;
                    }
                }
            }
            if sx >= 0.0 && sy >= 0.0 && sx < img.width as f32
                && sy < img.height as f32 {
                out.set(x, y, img.sample_bilinear(sx, sy));
            }
        }
    }
    out
}

#[cfg(test)]
mod ae_tests {
    use super::*;
    #[test]
    fn fractal_and_cell_and_ramp_generators() {
        let f1 = fractal_noise(64, 64, 24.0, 4, 7, 0.0);
        let f2 = fractal_noise(64, 64, 24.0, 4, 7, 0.0);
        let f3 = fractal_noise(64, 64, 24.0, 4, 7, 2.0);
        assert_eq!(f1.pixels, f2.pixels);       // deterministico
        assert_ne!(f1.pixels, f3.pixels);       // evolution cambia
        let vals: Vec<f32> = f1.pixels.iter().map(|p| p[0]).collect();
        let mean: f32 = vals.iter().sum::<f32>() / vals.len() as f32;
        assert!(mean > 0.3 && mean < 0.7, "media fbm {mean}");
        assert!(vals.iter().all(|v| (0.0..=1.0).contains(v)));
        // continuità: pixel adiacenti non saltano (noise smooth)
        assert!((f1.get(30, 30)[0] - f1.get(31, 30)[0]).abs() < 0.15);
        let cells = cell_pattern(64, 64, 16.0, 3);
        assert!(cells.pixels.iter().any(|p| p[0] > 0.8));  // interni
        assert!(cells.pixels.iter().any(|p| p[0] < 0.2));  // bordi
        let ramp = gradient_ramp(32, 4, 0.0,
                                 &[(0.0, 0.0), (0.5, 1.0), (1.0, 0.0)]);
        assert!(ramp.get(1, 2)[0] < 0.2);
        assert!(ramp.get(16, 2)[0] > 0.85);
        assert!(ramp.get(30, 2)[0] < 0.2);
    }
    #[test]
    fn flare_displacement_echo() {
        let black = RgbaImage::new(64, 64, [0.0, 0.0, 0.0, 1.0]);
        let flared = lens_flare(&black, 20.0, 20.0, 1.0);
        assert!(flared.get(20, 20)[0] > 0.9);
        assert!(flared.get(20, 20)[0] > flared.get(30, 20)[0]);
        assert!(flared.get(63, 63)[0] < flared.get(20, 20)[0]);
        // displacement: mappa costante 0.75 in R sposta di +amount/2
        let mut img = RgbaImage::new(32, 16, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..16 { img.set(10, y, [1.0, 1.0, 1.0, 1.0]); }
        let map = RgbaImage::new(32, 16, [0.75, 0.5, 0.0, 1.0]);
        let moved = displacement_map(&img, &map, 8.0, 0.0);
        // sx = x + 0.25*2*8 = x+4 -> la linea appare a x=6
        assert!(moved.get(6, 8)[0] > 0.9);
        assert!(moved.get(10, 8)[0] < 0.1);
        // echo: decay 0 = primo frame; decay 1 = media
        let white = RgbaImage::new(4, 4, [1.0, 1.0, 1.0, 1.0]);
        let dark = RgbaImage::new(4, 4, [0.0, 0.0, 0.0, 1.0]);
        assert!(echo(&[white.clone(), dark.clone()], 0.0)
                .get(0, 0)[0] > 0.99);
        let avg = echo(&[white, dark], 1.0);
        assert!((avg.get(0, 0)[0] - 0.5).abs() < 0.01);
        assert_eq!(echo(&[], 0.5).width, 1);
    }
    #[test]
    fn block_dissolve_and_gradient_wipe_endpoints() {
        let a = solid_image(64, 32, [0.0, 0.0, 0.0, 1.0]);
        let b = solid_image(64, 32, [1.0, 1.0, 1.0, 1.0]);
        assert_eq!(block_dissolve(&a, &b, 0.0, 8, 5).pixels, a.pixels);
        assert_eq!(block_dissolve(&a, &b, 1.0, 8, 5).pixels, b.pixels);
        let half = block_dissolve(&a, &b, 0.5, 8, 5);
        let frac = half.pixels.iter().filter(|p| p[0] > 0.5).count()
            as f32 / half.pixels.len() as f32;
        assert!(frac > 0.2 && frac < 0.8, "frazione blocchi {frac}");
        // deterministico
        assert_eq!(half.pixels,
                   block_dissolve(&a, &b, 0.5, 8, 5).pixels);
        let wipe0 = gradient_wipe(&a, &b, 0.0, 0.0, 0.1);
        let wipe1 = gradient_wipe(&a, &b, 1.0, 0.0, 0.1);
        assert!(wipe0.pixels.iter().all(|p| p[0] < 0.01));
        assert!(wipe1.pixels.iter().all(|p| p[0] > 0.99));
        let wipe_mid = gradient_wipe(&a, &b, 0.5, 0.0, 0.05);
        assert!(wipe_mid.get(4, 16)[0] > 0.9);   // sinistra già b
        assert!(wipe_mid.get(60, 16)[0] < 0.1);  // destra ancora a
    }
    #[test]
    fn mosaic_roughen_cartoon() {
        let mut img = RgbaImage::new(32, 32, [0.2, 0.2, 0.2, 1.0]);
        for y in 8..24 { for x in 8..24 {
            img.set(x, y, [0.9, 0.3, 0.3, 1.0]);
        } }
        let mos = mosaic(&img, 8);
        assert_eq!(mos.get(9, 9), mos.get(14, 14)); // blocco uniforme
        let rough = roughen_edges(&img, 4.0, 9);
        assert_ne!(rough.pixels, img.pixels);
        assert_eq!(roughen_edges(&img, 0.0, 9).pixels, img.pixels);
        // roughen deterministico
        assert_eq!(rough.pixels, roughen_edges(&img, 4.0, 9).pixels);
        let toon = cartoon(&img, 4, 1.0);
        // interno piatto posterizzato, bordo scurito dal contorno
        assert!(toon.get(16, 16)[0] > 0.7);
        let edge_min = (6..10).map(|x| toon.get(x, 16)[0])
            .fold(1.0f32, f32::min);
        assert!(edge_min < toon.get(16, 16)[0] - 0.2,
                "contorno {edge_min}");
    }
    #[test]
    fn caustics_and_shatter() {
        let c1 = caustics(64, 64, 0.0, 18.0);
        let c2 = caustics(64, 64, 3.0, 18.0);
        assert_ne!(c1.pixels, c2.pixels); // il tempo anima
        assert!(c1.pixels.iter().any(|p| p[0] > 0.5));  // filamenti
        let mean: f32 = c1.pixels.iter().map(|p| p[0]).sum::<f32>()
            / c1.pixels.len() as f32;
        assert!(mean < 0.45, "caustics troppo piena: {mean}");
        let img = solid_image(60, 60, [0.8, 0.8, 0.8, 1.0]);
        assert_eq!(shatter_base(&img, 0.0, 4).pixels, img.pixels);
        let shattered = shatter_base(&img, 0.8, 4);
        let filled = shattered.pixels.iter().filter(|p| p[3] > 0.1)
            .count();
        assert!(filled < img.pixels.len(),
                "devono aprirsi vuoti: {filled}");
        assert!(filled > img.pixels.len() / 4,
                "ma restano frammenti: {filled}");
        // caduta: più massa nella metà bassa che in alto a progress alto
        let top: usize = shattered.pixels[..30 * 60].iter()
            .filter(|p| p[3] > 0.1).count();
        let bottom: usize = shattered.pixels[30 * 60..].iter()
            .filter(|p| p[3] > 0.1).count();
        assert!(bottom > top, "caduta top={top} bottom={bottom}");
    }
    #[test]
    fn audio_images_bevel_liquify() {
        let mut samples = vec![0.0f32; 1000];
        for s in samples.iter_mut().take(750).skip(250) { *s = 0.9; }
        let wave = audio_waveform_image(&samples, 100, 40);
        assert!(wave.get(50, 4)[0] > 0.9);    // picco positivo in alto
        assert!(wave.get(5, 4)[0] < 0.1);     // silenzio: solo centro
        assert!(wave.get(5, 20)[0] > 0.2);    // linea centrale
        let spec = audio_spectrum_image(&[0.1, 1.0, 0.5, 0.0], 4, 20);
        assert!(spec.get(1, 1)[0] > 0.9);     // bin max: barra piena
        assert!(spec.get(3, 19)[0] < 0.1);    // bin zero: vuota
        assert!(spec.get(2, 15)[0] > 0.9 && spec.get(2, 5)[0] < 0.1);
        // bevel: quadrato grigio su trasparente, luce da sinistra
        let mut sq = RgbaImage::new(40, 40, [0.0; 4]);
        for y in 10..30 { for x in 10..30 {
            sq.set(x, y, [0.5, 0.5, 0.5, 1.0]);
        } }
        let bev = bevel_emboss(&sq, 1.0, 0.0);
        assert!(bev.get(10, 20)[0] > bev.get(20, 20)[0] + 0.1,
                "bordo verso luce più chiaro");
        assert!(bev.get(29, 20)[0] < bev.get(20, 20)[0] - 0.1,
                "bordo opposto più scuro");
        // liquify push: contenuto allontanato dal centro
        let mut dot = RgbaImage::new(60, 60, [0.0, 0.0, 0.0, 1.0]);
        for y in 28..32 { for x in 38..42 {
            dot.set(x, y, [1.0, 1.0, 1.0, 1.0]);
        } }
        let pushed = liquify_base(&dot, 30.0, 30.0, 25.0, 8.0,
                                  LiquifyMode::Push);
        assert_ne!(pushed.pixels, dot.pixels);
        let twirled = liquify_base(&dot, 30.0, 30.0, 25.0, 1.2,
                                   LiquifyMode::Twirl);
        assert_ne!(twirled.pixels, dot.pixels);
        // fuori dal raggio: invariato
        assert_eq!(pushed.get(2, 2), dot.get(2, 2));
        assert_eq!(twirled.get(2, 2), dot.get(2, 2));
    }
}
