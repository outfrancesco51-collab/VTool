//! vtool-composite — compositing media originale VTool (MIT), Rust 100%.
//!
//! Ispirato concettualmente agli editor non-lineari moderni (timeline,
//! keyframe su ogni parametro, GPU con fallback software — idee viste in
//! Venturi, GPL-3.0-or-later: NESSUN codice copiato, implementazione
//! originale) e ai compositori a nodi tipo After Effects/Nuke.
//!
//! Core zero-dipendenze, no_std-friendly (alloc): node graph, layer,
//! timeline/keyframe/easing, maschere, blend, blur/bloom/glow/cromatica,
//! transform 3D con camera prospettica, strumenti immagine tipo
//! Photoshop (pennello, gomma, clone, riempimento, selezione, crop),
//! render frame PPM/PNG. Backend: CPU testato; trait wgpu-ready per GPU.

#![cfg_attr(feature = "no-std", no_std)]
extern crate alloc;
use alloc::{format, string::String, vec, vec::Vec};

// Motore timeline/compositing completo (originale MIT, zero dipendenze):
// modello timeline multi-traccia con operazioni di montaggio, keyframe su
// ogni parametro, OpenTimelineIO, formato progetto, audio/mixer/EQ/
// compressore, colore/scopes/LUT, effetti, media probe, espressioni stile
// After Effects e render multi-traccia CPU. Ispirato solo alle funzionalità
// pubbliche degli editor NLE moderni (Venturi, GPL-3.0: nessun codice
// copiato). Vedi docs/COMPOSITING.md.
pub mod audio;
pub mod color;
pub mod effects;
pub mod expressions;
pub mod inference;
pub mod json;
pub mod keyframe;
pub mod media;
pub mod models;
pub mod nodes;
pub mod ffi;
pub mod formats;
pub mod optimize;
pub mod otio;
pub mod packs;
pub mod project;
pub mod psd;
pub mod render;
pub mod scene3d;
pub mod timeline;

// ---------- math no_std-friendly ----------
pub fn clamp01(v: f32) -> f32 { v.clamp(0.0, 1.0) }
pub fn lerp(a: f32, b: f32, t: f32) -> f32 { a + (b - a) * t }
pub fn sqrt_approx(v: f32) -> f32 {
    if v <= 0.0 { return 0.0; }
    let mut x = v.max(1.0);
    for _ in 0..24 { x = 0.5 * (x + v / x); }
    x
}
pub fn sin_approx(x: f32) -> f32 {
    let pi = core::f32::consts::PI;
    let mut a = x % (2.0 * pi);
    if a > pi { a -= 2.0 * pi; }
    if a < -pi { a += 2.0 * pi; }
    let a2 = a * a;
    a * (1.0 - a2 / 6.0 + a2 * a2 / 120.0 - a2 * a2 * a2 / 5040.0)
}
pub fn cos_approx(x: f32) -> f32 { sin_approx(x + core::f32::consts::FRAC_PI_2) }

// ---------- immagine ----------
#[derive(Clone, Debug, PartialEq)]
pub struct RgbaImage { pub width: u32, pub height: u32, pub pixels: Vec<[f32; 4]> }

impl RgbaImage {
    pub fn new(width: u32, height: u32, fill: [f32; 4]) -> Self {
        Self { width, height, pixels: vec![fill; (width * height) as usize] }
    }
    pub fn idx(&self, x: u32, y: u32) -> usize { (y * self.width + x) as usize }
    pub fn get(&self, x: i32, y: i32) -> [f32; 4] {
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return [0.0, 0.0, 0.0, 0.0];
        }
        self.pixels[self.idx(x as u32, y as u32)]
    }
    pub fn set(&mut self, x: u32, y: u32, px: [f32; 4]) {
        if x < self.width && y < self.height {
            let i = self.idx(x, y);
            self.pixels[i] = px;
        }
    }
    pub fn sample_bilinear(&self, x: f32, y: f32) -> [f32; 4] {
        let x0 = x.floor() as i32;
        let y0 = y.floor() as i32;
        let fx = x - x0 as f32;
        let fy = y - y0 as f32;
        let mut out = [0.0f32; 4];
        for c in 0..4 {
            out[c] = lerp(
                lerp(self.get(x0, y0)[c], self.get(x0 + 1, y0)[c], fx),
                lerp(self.get(x0, y0 + 1)[c], self.get(x0 + 1, y0 + 1)[c], fx),
                fy);
        }
        out
    }
    pub fn to_rgba8(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.pixels.len() * 4);
        for p in &self.pixels {
            for c in 0..4 { out.push((clamp01(p[c]) * 255.0 + 0.5) as u8); }
        }
        out
    }
    pub fn to_ppm(&self) -> Vec<u8> {
        let mut out = format!("P6\n{} {}\n255\n", self.width, self.height)
            .into_bytes();
        for p in &self.pixels {
            for c in 0..3 { out.push((clamp01(p[c]) * 255.0 + 0.5) as u8); }
        }
        out
    }
    /// PNG RGBA8 con blocchi zlib stored (zero dipendenze, valido ovunque).
    pub fn to_png(&self) -> Vec<u8> {
        fn crc32(data: &[u8]) -> u32 {
            let mut crc = 0xFFFF_FFFFu32;
            for &b in data {
                crc ^= b as u32;
                for _ in 0..8 {
                    crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 }
                          else { crc >> 1 };
                }
            }
            !crc
        }
        fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            out.extend_from_slice(kind);
            out.extend_from_slice(data);
            let mut crc_data = Vec::with_capacity(4 + data.len());
            crc_data.extend_from_slice(kind);
            crc_data.extend_from_slice(data);
            out.extend_from_slice(&crc32(&crc_data).to_be_bytes());
        }
        let raw8 = self.to_rgba8();
        let stride = self.width as usize * 4;
        let mut raw = Vec::with_capacity((stride + 1) * self.height as usize);
        for y in 0..self.height as usize {
            raw.push(0u8); // filtro None
            raw.extend_from_slice(&raw8[y * stride..(y + 1) * stride]);
        }
        // zlib: header 0x7801 + blocchi stored + Adler32
        let mut idat = vec![0x78u8, 0x01];
        let mut chunks = raw.chunks(65535).peekable();
        while let Some(block) = chunks.next() {
            idat.push(if chunks.peek().is_none() { 1 } else { 0 });
            idat.extend_from_slice(&(block.len() as u16).to_le_bytes());
            idat.extend_from_slice(&(!(block.len() as u16)).to_le_bytes());
            idat.extend_from_slice(block);
        }
        let (mut a, mut b) = (1u32, 0u32);
        for &byte in &raw {
            a = (a + byte as u32) % 65521;
            b = (b + a) % 65521;
        }
        idat.extend_from_slice(&((b << 16) | a).to_be_bytes());
        let mut png = vec![137u8, 80, 78, 71, 13, 10, 26, 10];
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&self.width.to_be_bytes());
        ihdr.extend_from_slice(&self.height.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]); // 8bit RGBA
        chunk(&mut png, b"IHDR", &ihdr);
        chunk(&mut png, b"IDAT", &idat);
        chunk(&mut png, b"IEND", &[]);
        png
    }
}

// ---------- easing / keyframe / timeline ----------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Easing { Linear, EaseIn, EaseOut, EaseInOut, CubicBezier, Bounce, Elastic, Hold }

pub fn ease(kind: Easing, t: f32) -> f32 {
    let t = clamp01(t);
    match kind {
        Easing::Linear => t,
        Easing::Hold => if t >= 1.0 { 1.0 } else { 0.0 },
        Easing::EaseIn => t * t * t,
        Easing::EaseOut => 1.0 - (1.0 - t).powi(3),
        Easing::EaseInOut => if t < 0.5 { 4.0 * t * t * t }
                              else { 1.0 - (-2.0 * t + 2.0).powi(3) / 2.0 },
        Easing::CubicBezier => { // bezier(0.42,0,0.58,1) approssimata
            let u = 1.0 - t;
            3.0 * u * u * t * 0.0 + 3.0 * u * t * t * 1.0 + t * t * t
        }
        Easing::Bounce => {
            let n1 = 7.5625; let d1 = 2.75;
            if t < 1.0 / d1 { n1 * t * t }
            else if t < 2.0 / d1 { let u = t - 1.5 / d1; n1 * u * u + 0.75 }
            else if t < 2.5 / d1 { let u = t - 2.25 / d1; n1 * u * u + 0.9375 }
            else { let u = t - 2.625 / d1; n1 * u * u + 0.984375 }
        }
        Easing::Elastic => {
            if t == 0.0 || t == 1.0 { return t; }
            let c4 = 2.0 * core::f32::consts::PI / 3.0;
            // 2^(-10t) approssimato con exp via serie su ln2
            let decay = exp_approx(-10.0 * t * core::f32::consts::LN_2);
            decay * sin_approx((t * 10.0 - 0.75) * c4) + 1.0
        }
    }
}
pub fn exp_approx(x: f32) -> f32 {
    let mut term = 1.0f32; let mut sum = 1.0f32;
    for n in 1..18 { term *= x / n as f32; sum += term; }
    sum
}

#[derive(Clone, Copy, Debug)]
pub struct Keyframe { pub time: f32, pub value: f32, pub easing: Easing }

#[derive(Clone, Debug, Default)]
pub struct Track { pub keys: Vec<Keyframe> }
impl Track {
    pub fn new(mut keys: Vec<Keyframe>) -> Self {
        keys.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap());
        Self { keys }
    }
    pub fn constant(v: f32) -> Self {
        Self { keys: vec![Keyframe { time: 0.0, value: v, easing: Easing::Linear }] }
    }
    pub fn sample(&self, time: f32) -> f32 {
        if self.keys.is_empty() { return 0.0; }
        if time <= self.keys[0].time { return self.keys[0].value; }
        for w in self.keys.windows(2) {
            let (a, b) = (w[0], w[1]);
            if time <= b.time {
                let span = (b.time - a.time).max(1e-6);
                return lerp(a.value, b.value, ease(a.easing, (time - a.time) / span));
            }
        }
        self.keys[self.keys.len() - 1].value
    }
}

#[derive(Clone, Debug)]
pub struct Timeline { pub fps: f32, pub duration: f32 }
impl Timeline {
    pub fn frame_time(&self, frame: u32) -> f32 { frame as f32 / self.fps.max(1.0) }
    pub fn frame_count(&self) -> u32 { (self.duration * self.fps).ceil() as u32 }
}

// ---------- blend / maschere ----------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendMode { Normal, Screen, Multiply, Overlay, Add, SoftLight, Difference }

pub fn blend_pixel(base: [f32; 4], top: [f32; 4], mode: BlendMode,
                   opacity: f32) -> [f32; 4] {
    let a = clamp01(top[3] * opacity);
    let mut out = [0.0f32; 4];
    for c in 0..3 {
        let mixed = match mode {
            BlendMode::Normal => top[c],
            BlendMode::Screen => 1.0 - (1.0 - base[c]) * (1.0 - top[c]),
            BlendMode::Multiply => base[c] * top[c],
            BlendMode::Overlay => if base[c] < 0.5 { 2.0 * base[c] * top[c] }
                else { 1.0 - 2.0 * (1.0 - base[c]) * (1.0 - top[c]) },
            BlendMode::Add => clamp01(base[c] + top[c]),
            BlendMode::SoftLight => (1.0 - 2.0 * top[c]) * base[c] * base[c]
                + 2.0 * top[c] * base[c],
            BlendMode::Difference => (base[c] - top[c]).abs(),
        };
        out[c] = clamp01(lerp(base[c], mixed, a));
    }
    out[3] = clamp01(base[3] + a * (1.0 - base[3]));
    out
}

#[derive(Clone, Copy, Debug)]
pub enum Mask {
    None,
    Rect { x: f32, y: f32, w: f32, h: f32, feather: f32, invert: bool },
    Ellipse { cx: f32, cy: f32, rx: f32, ry: f32, feather: f32, invert: bool },
}
impl Mask {
    pub fn alpha(&self, x: f32, y: f32) -> f32 {
        let raw = match *self {
            Mask::None => return 1.0,
            Mask::Rect { x: rx, y: ry, w, h, feather, .. } => {
                let dx = (rx - x).max(x - (rx + w));
                let dy = (ry - y).max(y - (ry + h));
                let d = dx.max(dy);
                if feather <= 0.0 { if d <= 0.0 { 1.0 } else { 0.0 } }
                else { clamp01(0.5 - d / feather) }
            }
            Mask::Ellipse { cx, cy, rx, ry, feather, .. } => {
                let nx = (x - cx) / rx.max(1.0);
                let ny = (y - cy) / ry.max(1.0);
                let d = sqrt_approx(nx * nx + ny * ny) - 1.0;
                if feather <= 0.0 { if d <= 0.0 { 1.0 } else { 0.0 } }
                else { clamp01(0.5 - d * rx.min(ry) / feather) }
            }
        };
        match *self {
            Mask::Rect { invert: true, .. } | Mask::Ellipse { invert: true, .. }
                => 1.0 - raw,
            _ => raw,
        }
    }
}

// ---------- effetti 2D ----------
#[derive(Clone, Copy, Debug)]
pub enum Effect {
    Blur { radius: u32 },
    Bloom { threshold: f32, intensity: f32, radius: u32 },
    Glow { intensity: f32, radius: u32 },
    Chromatic { offset: i32 },
    Vignette { amount: f32 },
    Grade { exposure: f32, contrast: f32, saturation: f32 },
    Sharpen { amount: f32 },
    Pixelate { block: u32 },
    Invert, Grayscale, Sepia,
    Posterize { levels: u32 },
    EdgeDetect { strength: f32 },
    HueRotate { degrees: f32 },
}

pub fn box_blur(img: &RgbaImage, radius: u32) -> RgbaImage {
    if radius == 0 { return img.clone(); }
    let r = radius as i32;
    let mut tmp = RgbaImage::new(img.width, img.height, [0.0; 4]);
    for y in 0..img.height as i32 {
        for x in 0..img.width as i32 {
            let mut acc = [0.0f32; 4];
            for dx in -r..=r {
                let p = img.get((x + dx).clamp(0, img.width as i32 - 1), y);
                for c in 0..4 { acc[c] += p[c]; }
            }
            let n = (2 * r + 1) as f32;
            tmp.set(x as u32, y as u32,
                    [acc[0] / n, acc[1] / n, acc[2] / n, acc[3] / n]);
        }
    }
    let mut out = RgbaImage::new(img.width, img.height, [0.0; 4]);
    for y in 0..img.height as i32 {
        for x in 0..img.width as i32 {
            let mut acc = [0.0f32; 4];
            for dy in -r..=r {
                let p = tmp.get(x, (y + dy).clamp(0, img.height as i32 - 1));
                for c in 0..4 { acc[c] += p[c]; }
            }
            let n = (2 * r + 1) as f32;
            out.set(x as u32, y as u32,
                    [acc[0] / n, acc[1] / n, acc[2] / n, acc[3] / n]);
        }
    }
    out
}

pub fn apply_effect(img: &RgbaImage, effect: Effect) -> RgbaImage {
    match effect {
        Effect::Blur { radius } => box_blur(img, radius),
        Effect::Bloom { threshold, intensity, radius } => {
            let mut bright = img.clone();
            for p in bright.pixels.iter_mut() {
                let lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                let k = clamp01((lum - threshold) / (1.0 - threshold).max(1e-4));
                for c in 0..3 { p[c] *= k; }
            }
            let blurred = box_blur(&box_blur(&bright, radius), radius);
            let mut out = img.clone();
            for (o, b) in out.pixels.iter_mut().zip(blurred.pixels.iter()) {
                for c in 0..3 { o[c] = clamp01(o[c] + b[c] * intensity); }
            }
            out
        }
        Effect::Glow { intensity, radius } => {
            let blurred = box_blur(img, radius);
            let mut out = img.clone();
            for (o, b) in out.pixels.iter_mut().zip(blurred.pixels.iter()) {
                for c in 0..3 {
                    o[c] = clamp01(1.0 - (1.0 - o[c]) *
                                   (1.0 - b[c] * intensity).max(0.0));
                }
            }
            out
        }
        Effect::Chromatic { offset } => {
            let mut out = img.clone();
            for y in 0..img.height as i32 {
                for x in 0..img.width as i32 {
                    let r = img.get(x - offset, y)[0];
                    let b = img.get(x + offset, y)[2];
                    let g = img.get(x, y)[1];
                    let a = img.get(x, y)[3];
                    out.set(x as u32, y as u32, [r, g, b, a]);
                }
            }
            out
        }
        Effect::Vignette { amount } => {
            let mut out = img.clone();
            let (cx, cy) = (img.width as f32 / 2.0, img.height as f32 / 2.0);
            let maxd = sqrt_approx(cx * cx + cy * cy).max(1.0);
            for y in 0..img.height {
                for x in 0..img.width {
                    let d = sqrt_approx((x as f32 - cx).powi(2)
                                        + (y as f32 - cy).powi(2)) / maxd;
                    let k = 1.0 - amount * d * d;
                    let i = out.idx(x, y);
                    for c in 0..3 { out.pixels[i][c] *= k; }
                }
            }
            out
        }
        Effect::Grade { exposure, contrast, saturation } => {
            let mut out = img.clone();
            for p in out.pixels.iter_mut() {
                let lum = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
                for c in 0..3 {
                    let mut v = p[c] * exposure;
                    v = (v - 0.5) * contrast + 0.5;
                    p[c] = clamp01(lerp(lum, v, saturation));
                }
            }
            out
        }
        Effect::Sharpen { amount } => {
            let blurred = box_blur(img, 1);
            let mut out = img.clone();
            for (o, b) in out.pixels.iter_mut().zip(blurred.pixels.iter()) {
                for c in 0..3 { o[c] = clamp01(o[c] + (o[c] - b[c]) * amount); }
            }
            out
        }
        Effect::Pixelate { block } => {
            let block = block.max(1);
            let mut out = img.clone();
            for y in 0..img.height {
                for x in 0..img.width {
                    let sx = (x / block) * block + block / 2;
                    let sy = (y / block) * block + block / 2;
                    out.set(x, y, img.get(sx.min(img.width - 1) as i32,
                                          sy.min(img.height - 1) as i32));
                }
            }
            out
        }
        Effect::Invert => map_pixels(img, |p| [1.0 - p[0], 1.0 - p[1], 1.0 - p[2], p[3]]),
        Effect::Grayscale => map_pixels(img, |p| {
            let l = 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
            [l, l, l, p[3]]
        }),
        Effect::Sepia => map_pixels(img, |p| [
            clamp01(p[0] * 0.393 + p[1] * 0.769 + p[2] * 0.189),
            clamp01(p[0] * 0.349 + p[1] * 0.686 + p[2] * 0.168),
            clamp01(p[0] * 0.272 + p[1] * 0.534 + p[2] * 0.131), p[3]]),
        Effect::Posterize { levels } => {
            let lv = levels.max(2) as f32;
            map_pixels(img, |p| {
                let q = |v: f32| (v * (lv - 1.0)).round() / (lv - 1.0);
                [q(p[0]), q(p[1]), q(p[2]), p[3]]
            })
        }
        Effect::EdgeDetect { strength } => {
            let mut out = RgbaImage::new(img.width, img.height, [0.0, 0.0, 0.0, 1.0]);
            for y in 0..img.height as i32 {
                for x in 0..img.width as i32 {
                    let gx = lum(img.get(x + 1, y)) - lum(img.get(x - 1, y));
                    let gy = lum(img.get(x, y + 1)) - lum(img.get(x, y - 1));
                    let e = clamp01(sqrt_approx(gx * gx + gy * gy) * strength);
                    out.set(x as u32, y as u32, [e, e, e, 1.0]);
                }
            }
            out
        }
        Effect::HueRotate { degrees } => {
            // rotazione approssimata YIQ
            let a = degrees * core::f32::consts::PI / 180.0;
            let (cos_a, sin_a) = (cos_approx(a), sin_approx(a));
            map_pixels(img, |p| {
                let m = [
                    [0.299 + 0.701 * cos_a + 0.168 * sin_a,
                     0.587 - 0.587 * cos_a + 0.330 * sin_a,
                     0.114 - 0.114 * cos_a - 0.500 * sin_a],
                    [0.299 - 0.299 * cos_a - 0.328 * sin_a,
                     0.587 + 0.413 * cos_a + 0.035 * sin_a,
                     0.114 - 0.114 * cos_a + 0.292 * sin_a],
                    [0.299 - 0.300 * cos_a + 1.250 * sin_a,
                     0.587 - 0.588 * cos_a - 1.050 * sin_a,
                     0.114 + 0.886 * cos_a - 0.203 * sin_a],
                ];
                [clamp01(m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2]),
                 clamp01(m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2]),
                 clamp01(m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2]), p[3]]
            })
        }
    }
}
fn lum(p: [f32; 4]) -> f32 { 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2] }
pub fn map_pixels<F: Fn([f32; 4]) -> [f32; 4]>(img: &RgbaImage, f: F) -> RgbaImage {
    let mut out = img.clone();
    for p in out.pixels.iter_mut() { *p = f(*p); }
    out
}

// ---------- sorgenti procedurali ----------
#[derive(Clone, Debug)]
pub enum Source {
    Solid([f32; 4]),
    Gradient { from: [f32; 4], to: [f32; 4], angle_deg: f32 },
    Checker { a: [f32; 4], b: [f32; 4], cell: u32 },
    Circles { bg: [f32; 4], fg: [f32; 4], count: u32, seed: u32 },
    Noise { seed: u32, color: [f32; 4] },
    Bars { colors: Vec<[f32; 4]> },
    Image(RgbaImage),
}
fn hash32(mut x: u32) -> u32 {
    x ^= x >> 16; x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15; x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16; x
}
impl Source {
    pub fn render(&self, width: u32, height: u32, time: f32) -> RgbaImage {
        match self {
            Source::Solid(c) => RgbaImage::new(width, height, *c),
            Source::Image(img) => resize_bilinear(img, width, height),
            Source::Gradient { from, to, angle_deg } => {
                let a = angle_deg * core::f32::consts::PI / 180.0;
                let (dx, dy) = (cos_approx(a), sin_approx(a));
                let mut out = RgbaImage::new(width, height, *from);
                for y in 0..height {
                    for x in 0..width {
                        let t = clamp01(0.5 + ((x as f32 / width as f32 - 0.5) * dx
                            + (y as f32 / height as f32 - 0.5) * dy));
                        let mut px = [0.0; 4];
                        for c in 0..4 { px[c] = lerp(from[c], to[c], t); }
                        out.set(x, y, px);
                    }
                }
                out
            }
            Source::Checker { a, b, cell } => {
                let cell = (*cell).max(1);
                let mut out = RgbaImage::new(width, height, *a);
                for y in 0..height {
                    for x in 0..width {
                        if (x / cell + y / cell) % 2 == 1 { out.set(x, y, *b); }
                    }
                }
                out
            }
            Source::Circles { bg, fg, count, seed } => {
                let mut out = RgbaImage::new(width, height, *bg);
                for i in 0..*count {
                    let h = hash32(seed.wrapping_add(i.wrapping_mul(2654435761)));
                    let cx = (h % 1000) as f32 / 1000.0 * width as f32
                        + sin_approx(time * 0.9 + i as f32) * 18.0;
                    let cy = ((h >> 10) % 1000) as f32 / 1000.0 * height as f32
                        + cos_approx(time * 0.7 + i as f32 * 1.3) * 14.0;
                    let r = 12.0 + ((h >> 20) % 60) as f32;
                    for y in 0..height {
                        for x in 0..width {
                            let d = sqrt_approx((x as f32 - cx).powi(2)
                                                + (y as f32 - cy).powi(2));
                            if d < r {
                                let k = 1.0 - d / r;
                                let base = out.get(x as i32, y as i32);
                                let mut px = [0.0; 4];
                                for c in 0..3 { px[c] = lerp(base[c], fg[c], k * 0.9); }
                                px[3] = 1.0;
                                out.set(x, y, px);
                            }
                        }
                    }
                }
                out
            }
            Source::Noise { seed, color } => {
                let mut out = RgbaImage::new(width, height, [0.0, 0.0, 0.0, 1.0]);
                for y in 0..height {
                    for x in 0..width {
                        let h = hash32(seed ^ x.wrapping_mul(374761393)
                                       ^ y.wrapping_mul(668265263));
                        let v = (h % 1000) as f32 / 1000.0;
                        out.set(x, y, [color[0] * v, color[1] * v,
                                       color[2] * v, color[3]]);
                    }
                }
                out
            }
            Source::Bars { colors } => {
                let mut out = RgbaImage::new(width, height, [0.0, 0.0, 0.0, 1.0]);
                if colors.is_empty() { return out; }
                for y in 0..height {
                    for x in 0..width {
                        let i = (x as usize * colors.len()) / width.max(1) as usize;
                        out.set(x, y, colors[i.min(colors.len() - 1)]);
                    }
                }
                out
            }
        }
    }
}

// ---------- transform 2D/3D + camera ----------
#[derive(Clone, Copy, Debug)]
pub struct Transform3D {
    pub x: f32, pub y: f32, pub z: f32,
    pub scale_x: f32, pub scale_y: f32,
    pub rotation_deg: f32, pub rot_x_deg: f32, pub rot_y_deg: f32,
    pub anchor_x: f32, pub anchor_y: f32, pub opacity: f32,
}
impl Default for Transform3D {
    fn default() -> Self {
        Self { x: 0.0, y: 0.0, z: 0.0, scale_x: 1.0, scale_y: 1.0,
               rotation_deg: 0.0, rot_x_deg: 0.0, rot_y_deg: 0.0,
               anchor_x: 0.5, anchor_y: 0.5, opacity: 1.0 }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Camera { pub fov_deg: f32, pub z: f32, pub x: f32, pub y: f32 }
impl Default for Camera {
    fn default() -> Self { Self { fov_deg: 50.0, z: 800.0, x: 0.0, y: 0.0 } }
}

/// Warp prospettico approssimato: rotazioni X/Y come scorcio + scala
/// prospettica da z/camera, rotazione 2D esatta, campionamento bilineare.
pub fn warp_transform(src: &RgbaImage, t: &Transform3D, cam: &Camera,
                      out_w: u32, out_h: u32) -> RgbaImage {
    let mut out = RgbaImage::new(out_w, out_h, [0.0, 0.0, 0.0, 0.0]);
    let persp = cam.z / (cam.z + t.z).max(1.0);
    let foreshorten_x = cos_approx(t.rot_y_deg * core::f32::consts::PI / 180.0)
        .abs().max(0.05);
    let foreshorten_y = cos_approx(t.rot_x_deg * core::f32::consts::PI / 180.0)
        .abs().max(0.05);
    let sx = (t.scale_x * persp * foreshorten_x).max(1e-4);
    let sy = (t.scale_y * persp * foreshorten_y).max(1e-4);
    let a = t.rotation_deg * core::f32::consts::PI / 180.0;
    let (cos_a, sin_a) = (cos_approx(a), sin_approx(a));
    let cx = out_w as f32 / 2.0 + t.x - cam.x;
    let cy = out_h as f32 / 2.0 + t.y - cam.y;
    let ax = t.anchor_x * src.width as f32;
    let ay = t.anchor_y * src.height as f32;
    for y in 0..out_h {
        for x in 0..out_w {
            let dx = x as f32 - cx;
            let dy = y as f32 - cy;
            // inversa rotazione 2D poi scala
            let lx = (dx * cos_a + dy * sin_a) / sx + ax;
            let ly = (-dx * sin_a + dy * cos_a) / sy + ay;
            if lx >= 0.0 && ly >= 0.0 && lx < src.width as f32
                && ly < src.height as f32 {
                let mut px = src.sample_bilinear(lx, ly);
                px[3] *= t.opacity;
                out.set(x, y, px);
            }
        }
    }
    out
}

pub fn resize_bilinear(img: &RgbaImage, width: u32, height: u32) -> RgbaImage {
    if img.width == width && img.height == height { return img.clone(); }
    let mut out = RgbaImage::new(width, height, [0.0; 4]);
    for y in 0..height {
        for x in 0..width {
            let sx = x as f32 * img.width as f32 / width.max(1) as f32;
            let sy = y as f32 * img.height as f32 / height.max(1) as f32;
            out.set(x, y, img.sample_bilinear(sx, sy));
        }
    }
    out
}
pub fn crop(img: &RgbaImage, x: u32, y: u32, w: u32, h: u32) -> RgbaImage {
    let mut out = RgbaImage::new(w, h, [0.0; 4]);
    for yy in 0..h {
        for xx in 0..w {
            out.set(xx, yy, img.get((x + xx) as i32, (y + yy) as i32));
        }
    }
    out
}

// ---------- strumenti immagine (tipo Photoshop, originali) ----------
pub fn brush_stamp(img: &mut RgbaImage, cx: f32, cy: f32, radius: f32,
                   color: [f32; 4], hardness: f32) {
    let r = radius.max(0.5);
    for y in (cy - r).floor() as i32..=(cy + r).ceil() as i32 {
        for x in (cx - r).floor() as i32..=(cx + r).ceil() as i32 {
            if x < 0 || y < 0 { continue; }
            let d = sqrt_approx((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)) / r;
            if d <= 1.0 {
                let fall = clamp01((1.0 - d) / (1.0 - hardness.clamp(0.0, 0.99)));
                let base = img.get(x, y);
                img.set(x as u32, y as u32,
                        blend_pixel(base, color, BlendMode::Normal, fall));
            }
        }
    }
}
pub fn eraser_stamp(img: &mut RgbaImage, cx: f32, cy: f32, radius: f32,
                    strength: f32) {
    let r = radius.max(0.5);
    for y in (cy - r).floor() as i32..=(cy + r).ceil() as i32 {
        for x in (cx - r).floor() as i32..=(cx + r).ceil() as i32 {
            if x < 0 || y < 0 || x >= img.width as i32 || y >= img.height as i32 {
                continue;
            }
            let d = sqrt_approx((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)) / r;
            if d <= 1.0 {
                let i = img.idx(x as u32, y as u32);
                img.pixels[i][3] *= 1.0 - clamp01(strength) * (1.0 - d);
            }
        }
    }
}
pub fn clone_stamp(img: &mut RgbaImage, cx: f32, cy: f32, radius: f32,
                   offset_x: f32, offset_y: f32) {
    let snapshot = img.clone();
    let r = radius.max(0.5);
    for y in (cy - r).floor() as i32..=(cy + r).ceil() as i32 {
        for x in (cx - r).floor() as i32..=(cx + r).ceil() as i32 {
            if x < 0 || y < 0 { continue; }
            let d = sqrt_approx((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)) / r;
            if d <= 1.0 {
                let src = snapshot.sample_bilinear(x as f32 + offset_x,
                                                   y as f32 + offset_y);
                let base = img.get(x, y);
                img.set(x as u32, y as u32,
                        blend_pixel(base, src, BlendMode::Normal, 1.0 - d * 0.5));
            }
        }
    }
}
pub fn flood_fill(img: &mut RgbaImage, start_x: u32, start_y: u32,
                  color: [f32; 4], tolerance: f32) -> usize {
    if start_x >= img.width || start_y >= img.height { return 0; }
    let target = img.get(start_x as i32, start_y as i32);
    let mut stack = vec![(start_x, start_y)];
    let mut seen = vec![false; (img.width * img.height) as usize];
    let mut filled = 0usize;
    while let Some((x, y)) = stack.pop() {
        let i = img.idx(x, y);
        if seen[i] { continue; }
        seen[i] = true;
        let p = img.pixels[i];
        let dist = (0..3).map(|c| (p[c] - target[c]).abs())
            .fold(0.0f32, f32::max);
        if dist > tolerance { continue; }
        img.pixels[i] = color;
        filled += 1;
        if x > 0 { stack.push((x - 1, y)); }
        if y > 0 { stack.push((x, y - 1)); }
        if x + 1 < img.width { stack.push((x + 1, y)); }
        if y + 1 < img.height { stack.push((x, y + 1)); }
    }
    filled
}
#[derive(Clone, Copy, Debug)]
pub enum Selection { Rect { x: f32, y: f32, w: f32, h: f32 },
                     Ellipse { cx: f32, cy: f32, rx: f32, ry: f32 } }
impl Selection {
    pub fn contains(&self, x: f32, y: f32) -> bool {
        match *self {
            Selection::Rect { x: rx, y: ry, w, h } =>
                x >= rx && x < rx + w && y >= ry && y < ry + h,
            Selection::Ellipse { cx, cy, rx, ry } => {
                let nx = (x - cx) / rx.max(1.0);
                let ny = (y - cy) / ry.max(1.0);
                nx * nx + ny * ny <= 1.0
            }
        }
    }
    pub fn apply_effect(&self, img: &RgbaImage, effect: Effect) -> RgbaImage {
        let effected = apply_effect(img, effect);
        let mut out = img.clone();
        for y in 0..img.height {
            for x in 0..img.width {
                if self.contains(x as f32, y as f32) {
                    out.set(x, y, effected.get(x as i32, y as i32));
                }
            }
        }
        out
    }
}

// ---------- layer / scena / timeline ----------
#[derive(Clone, Debug)]
pub struct Layer {
    pub name: String,
    pub source: Source,
    pub width: u32, pub height: u32,
    pub transform: Transform3D,
    pub blend: BlendMode,
    pub mask: Mask,
    pub effects: Vec<Effect>,
    pub visible: bool,
    pub in_time: f32, pub out_time: f32,
    /// tracce keyframe: (parametro, track) — x,y,scale,rotation,opacity,rot_x,rot_y
    pub tracks: Vec<(String, Track)>,
}
impl Layer {
    pub fn new(name: &str, source: Source, width: u32, height: u32) -> Self {
        Self { name: String::from(name), source, width, height,
               transform: Transform3D::default(), blend: BlendMode::Normal,
               mask: Mask::None, effects: Vec::new(), visible: true,
               in_time: 0.0, out_time: f32::MAX, tracks: Vec::new() }
    }
    pub fn transform_at(&self, time: f32) -> Transform3D {
        let mut t = self.transform;
        for (param, track) in &self.tracks {
            let v = track.sample(time);
            match param.as_str() {
                "x" => t.x = v, "y" => t.y = v, "z" => t.z = v,
                "scale" => { t.scale_x = v; t.scale_y = v; }
                "scale_x" => t.scale_x = v, "scale_y" => t.scale_y = v,
                "rotation" => t.rotation_deg = v,
                "rot_x" => t.rot_x_deg = v, "rot_y" => t.rot_y_deg = v,
                "opacity" => t.opacity = clamp01(v),
                _ => {}
            }
        }
        t
    }
}

#[derive(Clone, Debug)]
pub struct Scene {
    pub width: u32, pub height: u32,
    pub background: [f32; 4],
    pub layers: Vec<Layer>,
    pub camera: Camera,
    pub timeline: Timeline,
    pub master_effects: Vec<Effect>,
}
impl Scene {
    pub fn render_frame(&self, time: f32) -> RgbaImage {
        let mut canvas = RgbaImage::new(self.width, self.height, self.background);
        for layer in &self.layers {
            if !layer.visible || time < layer.in_time || time > layer.out_time {
                continue;
            }
            let mut img = layer.source.render(layer.width, layer.height, time);
            for effect in &layer.effects { img = apply_effect(&img, *effect); }
            let t = layer.transform_at(time);
            let warped = warp_transform(&img, &t, &self.camera,
                                        self.width, self.height);
            for y in 0..self.height {
                for x in 0..self.width {
                    let mut top = warped.get(x as i32, y as i32);
                    top[3] *= layer.mask.alpha(x as f32, y as f32);
                    if top[3] <= 0.001 { continue; }
                    let base = canvas.get(x as i32, y as i32);
                    canvas.set(x, y, blend_pixel(base, top, layer.blend, 1.0));
                }
            }
        }
        for effect in &self.master_effects {
            canvas = apply_effect(&canvas, *effect);
        }
        canvas
    }
}

// ---------- node graph ----------
#[derive(Clone, Debug)]
pub enum NodeKind {
    Source(Source),
    Effect(Effect),
    Transform(Transform3D),
    Blend { mode: BlendMode, opacity: f32 },
    MaskApply(Mask),
    Output,
}
#[derive(Clone, Debug)]
pub struct Node { pub name: String, pub kind: NodeKind, pub inputs: Vec<usize> }
#[derive(Clone, Debug, Default)]
pub struct NodeGraph { pub nodes: Vec<Node> }
impl NodeGraph {
    pub fn add(&mut self, name: &str, kind: NodeKind, inputs: Vec<usize>) -> usize {
        self.nodes.push(Node { name: String::from(name), kind, inputs });
        self.nodes.len() - 1
    }
    pub fn evaluate(&self, node: usize, width: u32, height: u32, time: f32)
        -> Result<RgbaImage, String> {
        let mut visiting = vec![false; self.nodes.len()];
        self.eval_inner(node, width, height, time, &mut visiting)
    }
    fn eval_inner(&self, node: usize, width: u32, height: u32, time: f32,
                  visiting: &mut Vec<bool>) -> Result<RgbaImage, String> {
        let n = self.nodes.get(node)
            .ok_or_else(|| format!("nodo {node} inesistente"))?;
        if visiting[node] {
            return Err(format!("ciclo nel grafo al nodo '{}'", n.name));
        }
        visiting[node] = true;
        let mut inputs = Vec::new();
        for &input in &n.inputs {
            inputs.push(self.eval_inner(input, width, height, time, visiting)?);
        }
        visiting[node] = false;
        let blank = || RgbaImage::new(width, height, [0.0, 0.0, 0.0, 0.0]);
        Ok(match &n.kind {
            NodeKind::Source(src) => src.render(width, height, time),
            NodeKind::Effect(effect) => apply_effect(
                inputs.first().unwrap_or(&blank()), *effect),
            NodeKind::Transform(t) => warp_transform(
                inputs.first().unwrap_or(&blank()), t, &Camera::default(),
                width, height),
            NodeKind::Blend { mode, opacity } => {
                let base = inputs.first().cloned().unwrap_or_else(blank);
                let top = inputs.get(1).cloned().unwrap_or_else(blank);
                let mut out = base;
                for y in 0..height {
                    for x in 0..width {
                        let b = out.get(x as i32, y as i32);
                        let tp = top.get(x as i32, y as i32);
                        out.set(x, y, blend_pixel(b, tp, *mode, *opacity));
                    }
                }
                out
            }
            NodeKind::MaskApply(mask) => {
                let mut out = inputs.first().cloned().unwrap_or_else(blank);
                for y in 0..height {
                    for x in 0..width {
                        let i = out.idx(x, y);
                        out.pixels[i][3] *= mask.alpha(x as f32, y as f32);
                    }
                }
                out
            }
            NodeKind::Output => inputs.first().cloned().unwrap_or_else(blank),
        })
    }
}

// ---------- profili piattaforma / backend ----------
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlatformProfile { Windows, Linux, Raspberry, Vm, Mini, PspLite }
impl PlatformProfile {
    pub fn describe(&self) -> (&'static str, u32, u32, &'static str) {
        match self {
            Self::Windows => ("windows", 1920, 1080,
                "CLI .exe CMD/PowerShell, wgpu/DX12-Vulkan ready, fallback CPU"),
            Self::Linux => ("linux", 1920, 1080,
                "Vulkan wgpu-ready, fallback CPU, AppImage/tar"),
            Self::Raspberry => ("raspberry", 1280, 720,
                "aarch64, CPU NEON-friendly, effetti ridotti, niente GPU richiesta"),
            Self::Vm => ("vm", 1280, 720,
                "nessuna GPU assunta: CPU, thread limitati, memoria contenuta"),
            Self::Mini => ("mini", 854, 480,
                "core lite: blur/bloom a raggio piccolo, frame PPM"),
            Self::PspLite => ("psp-lite", 480, 272,
                "core no_std-friendly alloc, target documentato, NON testato su PSP reale"),
        }
    }
    pub fn all() -> [Self; 6] {
        [Self::Windows, Self::Linux, Self::Raspberry, Self::Vm, Self::Mini,
         Self::PspLite]
    }
}

pub trait RenderBackend {
    fn name(&self) -> &'static str;
    fn render(&self, scene: &Scene, time: f32) -> RgbaImage;
}
pub struct CpuBackend;
impl RenderBackend for CpuBackend {
    fn name(&self) -> &'static str { "cpu (testato)" }
    fn render(&self, scene: &Scene, time: f32) -> RgbaImage {
        scene.render_frame(time)
    }
}
/// Design wgpu-ready: stessa interfaccia, oggi delega CPU dichiarandolo.
/// Il backend GPU reale (wgpu Vulkan/Metal/DX12) si innesta qui senza
/// cambiare scena/nodi; finché non è collegato NON dichiariamo GPU attiva.
pub struct WgpuReadyBackend { pub gpu_available: bool }
impl RenderBackend for WgpuReadyBackend {
    fn name(&self) -> &'static str {
        if self.gpu_available { "wgpu-ready (fallback CPU attivo)" }
        else { "wgpu-ready (nessuna GPU: CPU)" }
    }
    fn render(&self, scene: &Scene, time: f32) -> RgbaImage {
        scene.render_frame(time)
    }
}

/// Scena demo animata usata da CLI, UI screenshot e test.
pub fn demo_scene(width: u32, height: u32) -> Scene {
    let mut bg = Layer::new("Sfondo gradiente", Source::Gradient {
        from: [0.05, 0.03, 0.16, 1.0], to: [0.0, 0.10, 0.16, 1.0],
        angle_deg: 35.0 }, width, height);
    bg.blend = BlendMode::Normal;
    let mut floor = Layer::new("Pavimento 3D", Source::Checker {
        a: [0.10, 0.08, 0.28, 1.0], b: [0.02, 0.35, 0.45, 1.0], cell: 42 },
        width, height / 2);
    floor.transform.y = height as f32 * 0.30;
    floor.transform.rot_x_deg = 58.0;
    floor.transform.scale_x = 1.6;
    floor.opacity_track(0.85);
    let mut orbs = Layer::new("Sfere glow", Source::Circles {
        bg: [0.0, 0.0, 0.0, 0.0], fg: [0.35, 0.85, 1.0, 1.0],
        count: 14, seed: 42 }, width, height);
    orbs.blend = BlendMode::Screen;
    orbs.effects = vec![Effect::Bloom { threshold: 0.25, intensity: 1.4,
                                        radius: 6 },
                        Effect::Chromatic { offset: 2 }];
    orbs.tracks = vec![
        (String::from("x"), Track::new(vec![
            Keyframe { time: 0.0, value: -40.0, easing: Easing::EaseInOut },
            Keyframe { time: 2.0, value: 40.0, easing: Easing::EaseInOut },
            Keyframe { time: 4.0, value: -40.0, easing: Easing::Linear }])),
        (String::from("rotation"), Track::new(vec![
            Keyframe { time: 0.0, value: -3.0, easing: Easing::EaseInOut },
            Keyframe { time: 4.0, value: 3.0, easing: Easing::Linear }])),
    ];
    let mut title = Layer::new("Barre titolo", Source::Bars { colors: vec![
        [0.55, 0.36, 1.0, 0.9], [0.13, 0.83, 0.93, 0.9],
        [1.0, 0.30, 0.55, 0.9]] }, width / 2, 26);
    title.transform.y = -(height as f32) * 0.34;
    title.mask = Mask::Rect { x: width as f32 * 0.18, y: height as f32 * 0.10,
                              w: width as f32 * 0.64, h: 60.0,
                              feather: 18.0, invert: false };
    title.tracks = vec![(String::from("opacity"), Track::new(vec![
        Keyframe { time: 0.0, value: 0.0, easing: Easing::EaseOut },
        Keyframe { time: 0.8, value: 1.0, easing: Easing::Linear }]))];
    Scene { width, height, background: [0.02, 0.02, 0.06, 1.0],
            layers: vec![bg, floor, orbs, title],
            camera: Camera::default(),
            timeline: Timeline { fps: 30.0, duration: 4.0 },
            master_effects: vec![Effect::Vignette { amount: 0.45 },
                                 Effect::Grade { exposure: 1.05,
                                                 contrast: 1.06,
                                                 saturation: 1.12 }] }
}
impl Layer {
    pub fn opacity_track(&mut self, v: f32) {
        self.tracks.push((String::from("opacity"), Track::constant(v)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn easing_endpoints_and_bounce() {
        for kind in [Easing::Linear, Easing::EaseIn, Easing::EaseOut,
                     Easing::EaseInOut, Easing::Bounce, Easing::Elastic] {
            assert!(ease(kind, 0.0).abs() < 0.01, "{kind:?} start");
            assert!((ease(kind, 1.0) - 1.0).abs() < 0.01, "{kind:?} end");
        }
        assert!(ease(Easing::EaseInOut, 0.5) > 0.45);
    }
    #[test]
    fn keyframe_track_samples() {
        let track = Track::new(vec![
            Keyframe { time: 0.0, value: 0.0, easing: Easing::Linear },
            Keyframe { time: 2.0, value: 100.0, easing: Easing::Linear }]);
        assert_eq!(track.sample(-1.0), 0.0);
        assert_eq!(track.sample(1.0), 50.0);
        assert_eq!(track.sample(9.0), 100.0);
    }
    #[test]
    fn blend_modes() {
        let base = [0.2, 0.4, 0.6, 1.0];
        let top = [0.5, 0.5, 0.5, 1.0];
        assert!((blend_pixel(base, top, BlendMode::Multiply, 1.0)[0] - 0.1).abs() < 1e-5);
        assert!(blend_pixel(base, top, BlendMode::Screen, 1.0)[0] > base[0]);
        assert_eq!(blend_pixel(base, top, BlendMode::Normal, 0.0), base);
    }
    #[test]
    fn blur_spreads_and_bloom_brightens() {
        let mut img = RgbaImage::new(32, 32, [0.0, 0.0, 0.0, 1.0]);
        img.set(16, 16, [1.0, 1.0, 1.0, 1.0]);
        let blurred = box_blur(&img, 3);
        assert!(blurred.get(16, 16)[0] < 1.0);
        assert!(blurred.get(18, 16)[0] > 0.0);
        let bloomed = apply_effect(&img, Effect::Bloom {
            threshold: 0.5, intensity: 1.5, radius: 4 });
        assert!(bloomed.get(19, 16)[0] > img.get(19, 16)[0]);
    }
    #[test]
    fn chromatic_and_mask_and_grade() {
        let mut img = RgbaImage::new(16, 8, [0.0, 0.5, 0.0, 1.0]);
        for y in 0..8 { img.set(8, y, [1.0, 0.5, 1.0, 1.0]); }
        let shifted = apply_effect(&img, Effect::Chromatic { offset: 2 });
        assert!(shifted.get(10, 4)[0] > 0.9);
        let mask = Mask::Ellipse { cx: 8.0, cy: 4.0, rx: 4.0, ry: 3.0,
                                   feather: 2.0, invert: false };
        assert!(mask.alpha(8.0, 4.0) > 0.9);
        assert!(mask.alpha(0.0, 0.0) < 0.1);
        let graded = apply_effect(&img, Effect::Grade {
            exposure: 1.2, contrast: 1.0, saturation: 0.0 });
        let p = graded.get(0, 0);
        assert!((p[0] - p[1]).abs() < 0.05);
    }
    #[test]
    fn png_and_ppm_formats() {
        let img = RgbaImage::new(8, 6, [0.5, 0.25, 0.75, 1.0]);
        let png = img.to_png();
        assert_eq!(&png[..8], &[137, 80, 78, 71, 13, 10, 26, 10]);
        assert!(png.windows(4).any(|w| w == b"IHDR"));
        assert!(png.windows(4).any(|w| w == b"IDAT"));
        assert!(img.to_ppm().starts_with(b"P6\n8 6\n255\n"));
    }
    #[test]
    fn node_graph_and_cycle_detection() {
        let mut graph = NodeGraph::default();
        let src = graph.add("grad", NodeKind::Source(Source::Gradient {
            from: [0.0, 0.0, 0.0, 1.0], to: [1.0, 1.0, 1.0, 1.0],
            angle_deg: 0.0 }), vec![]);
        let fx = graph.add("bloom", NodeKind::Effect(Effect::Bloom {
            threshold: 0.4, intensity: 1.0, radius: 2 }), vec![src]);
        let out = graph.add("out", NodeKind::Output, vec![fx]);
        let img = graph.evaluate(out, 32, 24, 0.0).unwrap();
        assert_eq!((img.width, img.height), (32, 24));
        let mut cyclic = NodeGraph::default();
        cyclic.add("a", NodeKind::Output, vec![1]);
        cyclic.add("b", NodeKind::Output, vec![0]);
        assert!(cyclic.evaluate(0, 8, 8, 0.0).is_err());
    }
    #[test]
    fn tools_brush_eraser_clone_fill_selection() {
        let mut img = RgbaImage::new(40, 40, [0.0, 0.0, 0.0, 1.0]);
        brush_stamp(&mut img, 20.0, 20.0, 8.0, [1.0, 0.0, 0.0, 1.0], 0.8);
        assert!(img.get(20, 20)[0] > 0.8);
        eraser_stamp(&mut img, 20.0, 20.0, 6.0, 1.0);
        assert!(img.get(20, 20)[3] < 0.2);
        clone_stamp(&mut img, 8.0, 8.0, 4.0, 12.0, 12.0);
        let mut flat = RgbaImage::new(20, 20, [0.2, 0.2, 0.2, 1.0]);
        let filled = flood_fill(&mut flat, 0, 0, [1.0, 1.0, 0.0, 1.0], 0.05);
        assert_eq!(filled, 400);
        let sel = Selection::Ellipse { cx: 20.0, cy: 20.0, rx: 10.0, ry: 10.0 };
        let inverted = sel.apply_effect(&img, Effect::Invert);
        assert_ne!(inverted.get(20, 20), img.get(20, 20));
        assert_eq!(inverted.get(0, 0), img.get(0, 0));
    }
    #[test]
    fn transform_identity_and_3d_foreshorten() {
        let src = RgbaImage::new(20, 20, [1.0, 0.0, 0.0, 1.0]);
        let identity = warp_transform(&src, &Transform3D::default(),
                                      &Camera::default(), 20, 20);
        assert!(identity.get(10, 10)[0] > 0.9);
        let mut tilted = Transform3D::default();
        tilted.rot_y_deg = 70.0;
        let warped = warp_transform(&src, &tilted, &Camera::default(), 20, 20);
        let red_identity = identity.pixels.iter().filter(|p| p[3] > 0.5).count();
        let red_warped = warped.pixels.iter().filter(|p| p[3] > 0.5).count();
        assert!(red_warped < red_identity);
    }
    #[test]
    fn demo_scene_renders_and_profiles() {
        let scene = demo_scene(160, 90);
        let frame = CpuBackend.render(&scene, 1.0);
        assert_eq!((frame.width, frame.height), (160, 90));
        let varied = frame.pixels.iter()
            .filter(|p| p[0] + p[1] + p[2] > 0.3).count();
        assert!(varied > 500, "frame troppo vuoto: {varied}");
        assert_eq!(PlatformProfile::all().len(), 6);
        assert!(PlatformProfile::PspLite.describe().3.contains("NON testato"));
        assert!(WgpuReadyBackend { gpu_available: false }.name()
                .contains("CPU"));
    }
}
