//! Color grading originale VTool (MIT), zero dipendenze, core+alloc.
//!
//! Lift/Gamma/Gain/Offset, grade primario (esposizione in stop,
//! contrasto, saturazione, temperatura, tinta), curve RGB, qualifier
//! HSL con maschera morbida, scope (istogramma, waveform, parade,
//! vectorscope) e LUT 3D formato .cube con interpolazione trilineare.
//! Funzionalità pubbliche standard degli editor NLE; nessun codice
//! copiato da Venturi (GPL-3.0) o altri progetti.

use alloc::{format, string::String, vec, vec::Vec};
use crate::audio::powf_approx;
use crate::{clamp01, lerp, RgbaImage};

fn luminance(p: [f32; 4]) -> f32 {
    0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
}
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-9 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = clamp01((x - edge0) / (edge1 - edge0));
    t * t * (3.0 - 2.0 * t)
}

// ---------- Lift / Gamma / Gain / Offset ----------

/// Ruote colore primarie. Formula per canale (stile ASC CDL):
/// `out = clamp01( (in*(gain-lift) + lift) ^ (1/gamma) + offset )`
/// lift agisce sulle ombre, gain sulle alte luci, gamma sui mezzitoni.
/// Identità: lift 0, gamma 1, gain 1, offset 0.
#[derive(Clone, Copy, Debug)]
pub struct LiftGammaGain {
    pub lift: [f32; 3],
    pub gamma: [f32; 3],
    pub gain: [f32; 3],
    pub offset: [f32; 3],
}
impl Default for LiftGammaGain {
    fn default() -> Self {
        Self { lift: [0.0; 3], gamma: [1.0; 3],
               gain: [1.0; 3], offset: [0.0; 3] }
    }
}
impl LiftGammaGain {
    pub fn apply_pixel(&self, px: [f32; 4]) -> [f32; 4] {
        let mut out = px;
        for c in 0..3 {
            let v = px[c] * (self.gain[c] - self.lift[c]) + self.lift[c];
            let g = if self.gamma[c].abs() < 1e-4 { 1.0 } else { self.gamma[c] };
            out[c] = clamp01(powf_approx(v.max(0.0), 1.0 / g) + self.offset[c]);
        }
        out
    }
    pub fn apply_image(&self, img: &RgbaImage) -> RgbaImage {
        crate::map_pixels(img, |p| self.apply_pixel(p))
    }
}

// ---------- grade primario ----------

/// Grade primario per pixel.
/// - `exposure`: stop (EV), 0 = invariato, +1 = doppio della luce
/// - `contrast`: 1 = invariato, >1 più contrasto attorno a 0.5
/// - `saturation`: 1 = invariato, 0 = bianco e nero
/// - `temperature`: -1 freddo (blu) .. +1 caldo (rosso), 0 neutro
/// - `tint`: -1 verde .. +1 magenta, 0 neutro
/// Ordine: bilanciamento bianco, esposizione, contrasto, saturazione.
pub fn grade_pixel(px: [f32; 4], exposure: f32, contrast: f32,
                   saturation: f32, temperature: f32, tint: f32)
    -> [f32; 4] {
    let temp = temperature.clamp(-1.0, 1.0);
    let tint = tint.clamp(-1.0, 1.0);
    let wb = [1.0 + 0.25 * temp + 0.10 * tint,
              1.0 - 0.15 * tint,
              1.0 - 0.25 * temp + 0.10 * tint];
    let ev = powf_approx(2.0, exposure);
    let mut rgb = [0.0f32; 3];
    for c in 0..3 {
        let v = px[c] * wb[c] * ev;
        rgb[c] = (v - 0.5) * contrast + 0.5;
    }
    let lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
    [clamp01(lerp(lum, rgb[0], saturation)),
     clamp01(lerp(lum, rgb[1], saturation)),
     clamp01(lerp(lum, rgb[2], saturation)),
     px[3]]
}
pub fn grade_image(img: &RgbaImage, exposure: f32, contrast: f32,
                   saturation: f32, temperature: f32, tint: f32)
    -> RgbaImage {
    crate::map_pixels(img, |p| grade_pixel(p, exposure, contrast,
                                           saturation, temperature, tint))
}

// ---------- curve RGB ----------

/// Curva tonale a punti di controllo (x,y in [0,1]), interpolazione
/// lineare tra punti, estremi piatti fuori range. I punti vengono
/// ordinati per x alla costruzione; y monotona se i punti lo sono.
#[derive(Clone, Debug)]
pub struct RgbCurve {
    pub points: Vec<(f32, f32)>,
}
impl Default for RgbCurve {
    fn default() -> Self { Self::identity() }
}
impl RgbCurve {
    pub fn identity() -> Self {
        Self { points: vec![(0.0, 0.0), (1.0, 1.0)] }
    }
    pub fn new(mut points: Vec<(f32, f32)>) -> Self {
        points.sort_by(|a, b| a.0.partial_cmp(&b.0)
            .unwrap_or(core::cmp::Ordering::Equal));
        if points.is_empty() { return Self::identity(); }
        Self { points }
    }
    /// Curva a S classica: solleva le alte luci, abbassa le ombre.
    pub fn s_curve(strength: f32) -> Self {
        let s = strength.clamp(0.0, 0.45);
        Self::new(vec![(0.0, 0.0), (0.25, 0.25 - s * 0.5), (0.5, 0.5),
                       (0.75, 0.75 + s * 0.5), (1.0, 1.0)])
    }
    pub fn value_at(&self, x: f32) -> f32 {
        let pts = &self.points;
        if pts.is_empty() { return clamp01(x); }
        if x <= pts[0].0 { return clamp01(pts[0].1); }
        for w in pts.windows(2) {
            if x <= w[1].0 {
                let span = (w[1].0 - w[0].0).max(1e-9);
                return clamp01(lerp(w[0].1, w[1].1, (x - w[0].0) / span));
            }
        }
        clamp01(pts[pts.len() - 1].1)
    }
    /// Applica la stessa curva a R, G, B (alpha invariata).
    pub fn apply_pixel(&self, px: [f32; 4]) -> [f32; 4] {
        [self.value_at(px[0]), self.value_at(px[1]),
         self.value_at(px[2]), px[3]]
    }
    pub fn apply_image(&self, img: &RgbaImage) -> RgbaImage {
        crate::map_pixels(img, |p| self.apply_pixel(p))
    }
    /// Alias breve di apply_image.
    pub fn apply(&self, img: &RgbaImage) -> RgbaImage {
        self.apply_image(img)
    }
}

// ---------- HSL + qualifier ----------

/// RGB [0,1] -> (hue gradi [0,360), saturazione [0,1], lightness [0,1]).
pub fn rgb_to_hsl(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let l = (max + min) / 2.0;
    let d = max - min;
    if d < 1e-9 { return (0.0, 0.0, l); }
    let s = if l > 0.5 { d / (2.0 - max - min) } else { d / (max + min) };
    let h = if max == r {
        60.0 * (((g - b) / d) % 6.0)
    } else if max == g {
        60.0 * ((b - r) / d + 2.0)
    } else {
        60.0 * ((r - g) / d + 4.0)
    };
    ((h + 360.0) % 360.0, clamp01(s), clamp01(l))
}
/// Inversa di rgb_to_hsl.
pub fn hsl_to_rgb(h: f32, s: f32, l: f32) -> [f32; 3] {
    let h = ((h % 360.0) + 360.0) % 360.0;
    let s = clamp01(s);
    let l = clamp01(l);
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = l - c / 2.0;
    let (r, g, b) = if h < 60.0 { (c, x, 0.0) }
        else if h < 120.0 { (x, c, 0.0) }
        else if h < 180.0 { (0.0, c, x) }
        else if h < 240.0 { (0.0, x, c) }
        else if h < 300.0 { (x, 0.0, c) }
        else { (c, 0.0, x) };
    [clamp01(r + m), clamp01(g + m), clamp01(b + m)]
}

/// Qualifier HSL (selezione secondaria): maschera morbida attorno a
/// una tinta. `hue_width` è l'ampiezza totale in gradi, `softness`
/// 0..1 allarga i bordi di caduta (hue, saturazione, luminanza).
#[derive(Clone, Copy, Debug)]
pub struct HslQualifier {
    pub hue_center: f32,
    pub hue_width: f32,
    pub sat_min: f32,
    pub lum_min: f32,
    pub lum_max: f32,
    pub softness: f32,
}
impl Default for HslQualifier {
    fn default() -> Self {
        Self { hue_center: 0.0, hue_width: 60.0, sat_min: 0.1,
               lum_min: 0.0, lum_max: 1.0, softness: 0.3 }
    }
}
impl HslQualifier {
    pub fn mask_alpha(&self, px: [f32; 4]) -> f32 {
        let (h, s, l) = rgb_to_hsl(px[0], px[1], px[2]);
        let soft = self.softness.clamp(0.0, 1.0);
        // distanza circolare dalla tinta centrale
        let mut dh = (h - self.hue_center).abs() % 360.0;
        if dh > 180.0 { dh = 360.0 - dh; }
        let half = (self.hue_width.max(0.0) / 2.0).max(0.5);
        let feather = half * soft + 1.0;
        let hue_k = 1.0 - smoothstep(half - feather * 0.5,
                                     half + feather * 0.5, dh);
        let sat_k = smoothstep(self.sat_min - soft * 0.3,
                               self.sat_min + soft * 0.3 + 1e-4, s);
        let lum_k = smoothstep(self.lum_min - soft * 0.2,
                               self.lum_min + soft * 0.2 + 1e-4, l)
            * (1.0 - smoothstep(self.lum_max - soft * 0.2,
                                self.lum_max + soft * 0.2 + 1e-4, l));
        clamp01(hue_k * sat_k * lum_k)
    }
    /// Immagine maschera in scala di grigi (alpha 1).
    pub fn mask_image(&self, img: &RgbaImage) -> RgbaImage {
        crate::map_pixels(img, |p| {
            let a = self.mask_alpha(p);
            [a, a, a, 1.0]
        })
    }
}

// ---------- scope ----------

/// Istogramma per canale: [R,G,B,A] × 256 bin.
pub fn histogram(img: &RgbaImage) -> [[u32; 256]; 4] {
    let mut hist = [[0u32; 256]; 4];
    for p in &img.pixels {
        for c in 0..4 {
            let bin = (clamp01(p[c]) * 255.0 + 0.5) as usize;
            hist[c][bin.min(255)] += 1;
        }
    }
    hist
}

fn scope_grid(img: &RgbaImage, buckets: usize,
              channel: Option<usize>) -> Vec<Vec<f32>> {
    let buckets = buckets.max(1);
    let mut grid = vec![vec![0.0f32; buckets]; buckets];
    if img.width == 0 || img.height == 0 { return grid; }
    for y in 0..img.height {
        for x in 0..img.width {
            let p = img.get(x as i32, y as i32);
            let v = match channel {
                Some(c) => clamp01(p[c]),
                None => clamp01(luminance(p)),
            };
            let col = (x as usize * buckets / img.width as usize)
                .min(buckets - 1);
            // riga 0 = valore 1.0 (alto), ultima riga = 0.0
            let row = ((1.0 - v) * (buckets - 1) as f32 + 0.5) as usize;
            grid[col][row.min(buckets - 1)] += 1.0;
        }
    }
    // normalizza sul massimo: densità 0..1
    let max = grid.iter().flatten().fold(0.0f32, |m, v| m.max(*v));
    if max > 0.0 {
        for col in grid.iter_mut() {
            for v in col.iter_mut() { *v /= max; }
        }
    }
    grid
}

/// Waveform luminanza: griglia [colonna][riga], entrambe `buckets`,
/// valori densità normalizzata 0..1, riga 0 = luminanza massima.
pub fn waveform(img: &RgbaImage, buckets: usize) -> Vec<Vec<f32>> {
    scope_grid(img, buckets, None)
}
/// Parade RGB: tre griglie come waveform, una per canale R, G, B.
pub fn parade(img: &RgbaImage, buckets: usize) -> [Vec<Vec<f32>>; 3] {
    [scope_grid(img, buckets, Some(0)),
     scope_grid(img, buckets, Some(1)),
     scope_grid(img, buckets, Some(2))]
}
/// Vectorscope: griglia size×size row-major, densità normalizzata.
/// Assi: x = (B - luminanza), y = (R - luminanza) ribaltata
/// (riga 0 in alto = rosso forte). Grigio/nero/bianco cadono al centro.
pub fn vectorscope(img: &RgbaImage, size: usize) -> Vec<f32> {
    let size = size.max(1);
    let mut grid = vec![0.0f32; size * size];
    for p in &img.pixels {
        let lum = luminance(*p);
        let u = clamp01((p[2] - lum) + 0.5);
        let v = clamp01((p[0] - lum) + 0.5);
        let x = (u * (size - 1) as f32 + 0.5) as usize;
        let y = ((1.0 - v) * (size - 1) as f32 + 0.5) as usize;
        grid[y.min(size - 1) * size + x.min(size - 1)] += 1.0;
    }
    let max = grid.iter().fold(0.0f32, |m, v| m.max(*v));
    if max > 0.0 {
        for v in grid.iter_mut() { *v /= max; }
    }
    grid
}

// ---------- LUT 3D .cube ----------

/// LUT 3D formato .cube (Adobe/IRIDAS): dimensione, dati RGB con R che
/// varia più in fretta, dominio di ingresso. Applicazione trilineare.
#[derive(Clone, Debug)]
pub struct CubeLut {
    pub size: usize,
    pub data: Vec<[f32; 3]>,
    pub title: String,
    pub domain_min: [f32; 3],
    pub domain_max: [f32; 3],
}
impl CubeLut {
    pub fn identity(size: usize) -> Self {
        let size = size.max(2);
        let mut data = Vec::with_capacity(size * size * size);
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    let d = (size - 1) as f32;
                    data.push([r as f32 / d, g as f32 / d, b as f32 / d]);
                }
            }
        }
        Self { size, data, title: String::from("identity"),
               domain_min: [0.0; 3], domain_max: [1.0; 3] }
    }
    /// Parser .cube: commenti `#`, TITLE, LUT_3D_SIZE, DOMAIN_MIN/MAX,
    /// righe dati `r g b`. Errori chiari su dimensione/dati mancanti.
    pub fn parse(text: &str) -> Result<CubeLut, String> {
        let mut size: Option<usize> = None;
        let mut title = String::new();
        let mut domain_min = [0.0f32; 3];
        let mut domain_max = [1.0f32; 3];
        let mut data: Vec<[f32; 3]> = Vec::new();
        for (lineno, raw) in text.lines().enumerate() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() { continue; }
            let mut parts = line.split_whitespace();
            let head = parts.next().unwrap_or("");
            match head {
                "TITLE" => {
                    title = line[5..].trim()
                        .trim_matches('"').into();
                }
                "LUT_3D_SIZE" => {
                    size = Some(parts.next()
                        .and_then(|v| v.parse::<usize>().ok())
                        .ok_or_else(|| format!(
                            "riga {}: LUT_3D_SIZE non valido", lineno + 1))?);
                }
                "DOMAIN_MIN" | "DOMAIN_MAX" => {
                    let vals: Vec<f32> = parts
                        .filter_map(|v| v.parse::<f32>().ok()).collect();
                    if vals.len() != 3 {
                        return Err(format!("riga {}: {} vuole 3 numeri",
                                           lineno + 1, head));
                    }
                    if head == "DOMAIN_MIN" {
                        domain_min = [vals[0], vals[1], vals[2]];
                    } else {
                        domain_max = [vals[0], vals[1], vals[2]];
                    }
                }
                "LUT_1D_SIZE" | "LUT_1D_INPUT_RANGE" | "LUT_3D_INPUT_RANGE" => {
                    return Err(format!(
                        "riga {}: {} non supportato (solo LUT 3D)",
                        lineno + 1, head));
                }
                _ => {
                    let vals: Vec<f32> = line.split_whitespace()
                        .map(|v| v.parse::<f32>())
                        .collect::<Result<_, _>>()
                        .map_err(|_| format!(
                            "riga {}: dato LUT non numerico '{}'",
                            lineno + 1, line))?;
                    if vals.len() != 3 {
                        return Err(format!(
                            "riga {}: attesi 3 valori RGB, trovati {}",
                            lineno + 1, vals.len()));
                    }
                    data.push([vals[0], vals[1], vals[2]]);
                }
            }
        }
        let size = size.ok_or("LUT_3D_SIZE mancante")?;
        if size < 2 { return Err(format!("LUT_3D_SIZE {size} troppo piccolo")); }
        let expected = size * size * size;
        if data.len() != expected {
            return Err(format!(
                "dati LUT: attesi {expected} punti ({size}^3), trovati {}",
                data.len()));
        }
        Ok(Self { size, data, title, domain_min, domain_max })
    }
    fn at(&self, r: usize, g: usize, b: usize) -> [f32; 3] {
        let s = self.size;
        self.data[(b.min(s - 1) * s + g.min(s - 1)) * s + r.min(s - 1)]
    }
    pub fn apply_pixel(&self, px: [f32; 4]) -> [f32; 4] {
        let s = self.size;
        if s < 2 || self.data.len() != s * s * s { return px; }
        let mut coord = [0.0f32; 3];
        let mut base = [0usize; 3];
        let mut frac = [0.0f32; 3];
        for c in 0..3 {
            let span = (self.domain_max[c] - self.domain_min[c]).max(1e-9);
            let t = clamp01((px[c] - self.domain_min[c]) / span);
            coord[c] = t * (s - 1) as f32;
            base[c] = (coord[c].floor() as usize).min(s - 2);
            frac[c] = coord[c] - base[c] as f32;
        }
        let (r, g, b) = (base[0], base[1], base[2]);
        let (fr, fg, fb) = (frac[0], frac[1], frac[2]);
        let mut out = [0.0f32; 4];
        for c in 0..3 {
            let c000 = self.at(r, g, b)[c];
            let c100 = self.at(r + 1, g, b)[c];
            let c010 = self.at(r, g + 1, b)[c];
            let c110 = self.at(r + 1, g + 1, b)[c];
            let c001 = self.at(r, g, b + 1)[c];
            let c101 = self.at(r + 1, g, b + 1)[c];
            let c011 = self.at(r, g + 1, b + 1)[c];
            let c111 = self.at(r + 1, g + 1, b + 1)[c];
            let v = lerp(
                lerp(lerp(c000, c100, fr), lerp(c010, c110, fr), fg),
                lerp(lerp(c001, c101, fr), lerp(c011, c111, fr), fg), fb);
            out[c] = clamp01(v);
        }
        out[3] = px[3];
        out
    }
    pub fn apply_image(&self, img: &RgbaImage) -> RgbaImage {
        crate::map_pixels(img, |p| self.apply_pixel(p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lift_gamma_gain_identity_and_lift() {
        let id = LiftGammaGain::default();
        let px = [0.2, 0.5, 0.8, 1.0];
        let out = id.apply_pixel(px);
        for c in 0..3 { assert!((out[c] - px[c]).abs() < 1e-5); }
        let lifted = LiftGammaGain { lift: [0.2; 3], ..Default::default() };
        assert!(lifted.apply_pixel([0.0, 0.0, 0.0, 1.0])[0] > 0.15);
        // gamma > 1 schiarisce i mezzitoni
        let gam = LiftGammaGain { gamma: [2.0; 3], ..Default::default() };
        assert!(gam.apply_pixel([0.25, 0.25, 0.25, 1.0])[0] > 0.45);
        let img = RgbaImage::new(4, 4, [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(id.apply_image(&img).pixels, img.pixels);
    }
    #[test]
    fn grade_exposure_saturation_temperature() {
        let px = [0.25, 0.25, 0.25, 1.0];
        assert!((grade_pixel(px, 1.0, 1.0, 1.0, 0.0, 0.0)[0] - 0.5).abs() < 0.01);
        let bw = grade_pixel([1.0, 0.0, 0.0, 1.0], 0.0, 1.0, 0.0, 0.0, 0.0);
        assert!((bw[0] - bw[1]).abs() < 1e-5 && (bw[0] - 0.2126).abs() < 0.01);
        let warm = grade_pixel([0.5, 0.5, 0.5, 1.0], 0.0, 1.0, 1.0, 1.0, 0.0);
        assert!(warm[0] > warm[2]);
        let cold = grade_pixel([0.5, 0.5, 0.5, 1.0], 0.0, 1.0, 1.0, -1.0, 0.0);
        assert!(cold[2] > cold[0]);
    }
    #[test]
    fn curve_interp_and_s_curve() {
        let curve = RgbCurve::new(vec![(1.0, 0.9), (0.0, 0.1), (0.5, 0.5)]);
        assert!((curve.value_at(0.0) - 0.1).abs() < 1e-6);
        assert!((curve.value_at(0.25) - 0.3).abs() < 1e-6);
        assert!((curve.value_at(2.0) - 0.9).abs() < 1e-6);
        let s = RgbCurve::s_curve(0.2);
        assert!(s.value_at(0.25) < 0.25 && s.value_at(0.75) > 0.75);
        assert!((s.value_at(0.5) - 0.5).abs() < 1e-6);
        // monotona crescente
        let mut prev = -1.0;
        for i in 0..=20 {
            let v = s.value_at(i as f32 / 20.0);
            assert!(v >= prev);
            prev = v;
        }
    }
    #[test]
    fn hsl_roundtrip_and_qualifier() {
        for rgb in [[1.0, 0.0, 0.0], [0.2, 0.6, 0.9], [0.5, 0.5, 0.5]] {
            let (h, s, l) = rgb_to_hsl(rgb[0], rgb[1], rgb[2]);
            let back = hsl_to_rgb(h, s, l);
            for c in 0..3 {
                assert!((back[c] - rgb[c]).abs() < 0.01,
                        "{rgb:?} -> hsl({h},{s},{l}) -> {back:?}");
            }
        }
        let reds = HslQualifier { hue_center: 0.0, hue_width: 40.0,
                                  ..Default::default() };
        assert!(reds.mask_alpha([1.0, 0.0, 0.0, 1.0]) > 0.9);
        assert!(reds.mask_alpha([0.0, 0.0, 1.0, 1.0]) < 0.05);
        assert!(reds.mask_alpha([0.5, 0.5, 0.5, 1.0]) < 0.2); // grigio: sat 0
    }
    #[test]
    fn scopes_histogram_waveform_vectorscope() {
        let mut img = RgbaImage::new(16, 16, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..8 {
            for x in 0..16 { img.set(x, y, [1.0, 1.0, 1.0, 1.0]); }
        }
        let hist = histogram(&img);
        assert_eq!(hist[0][0], 128);
        assert_eq!(hist[0][255], 128);
        assert_eq!(hist[3][255], 256);
        let wave = waveform(&img, 16);
        assert_eq!(wave.len(), 16);
        assert!(wave[0][0] > 0.9);        // bianco in alto
        assert!(wave[0][15] > 0.9);       // nero in basso
        let par = parade(&img, 8);
        assert!(par[0][0][0] > 0.9 && par[2][0][7] > 0.9);
        // grigio puro: vectorscope tutto al centro
        let gray = RgbaImage::new(8, 8, [0.5, 0.5, 0.5, 1.0]);
        let vec_scope = vectorscope(&gray, 15);
        assert!((vec_scope[7 * 15 + 7] - 1.0).abs() < 1e-6);
        // rosso puro: fuori centro, metà alta
        let red = RgbaImage::new(8, 8, [1.0, 0.0, 0.0, 1.0]);
        let vs = vectorscope(&red, 15);
        let (idx, _) = vs.iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap();
        assert!(idx / 15 < 7, "rosso deve stare in alto, riga {}", idx / 15);
    }
    #[test]
    fn cube_lut_parse_identity_and_errors() {
        let mut text = String::from(
            "# commento\nTITLE \"test\"\nLUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n");
        for b in 0..2 { for g in 0..2 { for r in 0..2 {
            text.push_str(&format!("{} {} {}\n", r, g, b));
        } } }
        let lut = CubeLut::parse(&text).unwrap();
        assert_eq!(lut.size, 2);
        assert_eq!(lut.title, "test");
        let px = [0.3, 0.6, 0.9, 1.0];
        let out = lut.apply_pixel(px);
        for c in 0..3 { assert!((out[c] - px[c]).abs() < 1e-5); }
        // LUT invertente 2^3: 1-r, 1-g, 1-b
        let mut inv = String::from("LUT_3D_SIZE 2\n");
        for b in 0..2 { for g in 0..2 { for r in 0..2 {
            inv.push_str(&format!("{} {} {}\n", 1 - r, 1 - g, 1 - b));
        } } }
        let lut2 = CubeLut::parse(&inv).unwrap();
        let out2 = lut2.apply_pixel([0.25, 0.5, 0.75, 1.0]);
        assert!((out2[0] - 0.75).abs() < 1e-5);
        assert!((out2[2] - 0.25).abs() < 1e-5);
        assert!(CubeLut::parse("0 0 0\n").is_err());          // no size
        assert!(CubeLut::parse("LUT_3D_SIZE 2\n0 0 0\n").is_err()); // pochi dati
        assert!(CubeLut::parse("LUT_3D_SIZE 2\nx y z\n").is_err());
        let id = CubeLut::identity(4);
        let out3 = id.apply_image(&RgbaImage::new(2, 2, px));
        assert!((out3.get(0, 0)[1] - 0.6).abs() < 0.01);
    }
}
