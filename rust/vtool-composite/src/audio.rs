//! Audio originale VTool (MIT), zero dipendenze, core+alloc.
//!
//! Metering (peak/RMS/dBFS), pan equal-power, fade, biquad RBJ veri,
//! EQ 6 bande, compressore con soft-knee, multibanda 3 vie, mixdown
//! stereo, normalizzazione, rilevamento silenzi e segmenti vocali per
//! energia (VAD: nessuna biometria, nessuna identificazione).
//!
//! Ispirato solo a funzionalità pubbliche degli editor NLE; nessun
//! codice copiato da Venturi (GPL-3.0) o da altri progetti.

use alloc::{vec, vec::Vec};
use crate::sqrt_approx;

// ---------- helper matematici core-only condivisi dai moduli nuovi ----------
// lib.rs espone sin_approx/cos_approx/exp_approx, ma sin_approx è poco
// preciso vicino a ±π; qui versioni con riduzione di range, usate anche
// da color/effects/expressions/render tramite pub(crate).

pub(crate) fn sin_full(x: f32) -> f32 {
    let pi = core::f32::consts::PI;
    let mut a = x % (2.0 * pi);
    if a > pi { a -= 2.0 * pi; }
    if a < -pi { a += 2.0 * pi; }
    // riduzione a [-π/2, π/2]
    let a = if a > pi / 2.0 { pi - a }
            else if a < -pi / 2.0 { -pi - a } else { a };
    let a2 = a * a;
    a * (1.0 + a2 * (-1.0 / 6.0 + a2 * (1.0 / 120.0
        + a2 * (-1.0 / 5040.0 + a2 / 362880.0))))
}
pub(crate) fn cos_full(x: f32) -> f32 {
    sin_full(x + core::f32::consts::FRAC_PI_2)
}
pub(crate) fn ln_approx(x: f32) -> f32 {
    if x <= 0.0 { return f32::NEG_INFINITY; }
    // estrai esponente: x = m * 2^e, m in [1,2)
    let bits = x.to_bits();
    let e = ((bits >> 23) & 0xff) as i32 - 127;
    let m = f32::from_bits((bits & 0x007f_ffff) | (127 << 23));
    // ln(m) = 2*atanh((m-1)/(m+1)), serie convergente per m in [1,2)
    let z = (m - 1.0) / (m + 1.0);
    let z2 = z * z;
    let mut sum = 0.0f32;
    let mut term = z;
    for k in 0..14 {
        sum += term / (2 * k + 1) as f32;
        term *= z2;
    }
    e as f32 * core::f32::consts::LN_2 + 2.0 * sum
}
pub(crate) fn exp_full(x: f32) -> f32 {
    let x = x.clamp(-80.0, 80.0);
    let k = (x / core::f32::consts::LN_2).round() as i32;
    let r = x - k as f32 * core::f32::consts::LN_2;
    let mut term = 1.0f32;
    let mut sum = 1.0f32;
    for n in 1..14 { term *= r / n as f32; sum += term; }
    // moltiplica per 2^k costruendo il float dai bit
    sum * f32::from_bits(((k + 127) as u32) << 23)
}
pub(crate) fn powf_approx(base: f32, exp: f32) -> f32 {
    if base <= 0.0 { return if exp == 0.0 { 1.0 } else { 0.0 }; }
    exp_full(exp * ln_approx(base))
}
pub(crate) fn log10_approx(x: f32) -> f32 {
    ln_approx(x) / core::f32::consts::LN_10
}

// ---------- metering / conversioni dB ----------

/// Coppie (min, max) per bucket, per disegnare la waveform.
/// Bucket vuoti (più bucket che campioni) danno (0,0).
pub fn peaks(samples: &[f32], buckets: usize) -> Vec<(f32, f32)> {
    if buckets == 0 { return Vec::new(); }
    let mut out = vec![(f32::INFINITY, f32::NEG_INFINITY); buckets];
    for (i, &s) in samples.iter().enumerate() {
        let b = (i * buckets / samples.len()).min(buckets - 1);
        if s < out[b].0 { out[b].0 = s; }
        if s > out[b].1 { out[b].1 = s; }
    }
    // bucket senza campioni -> (0,0)
    for pair in out.iter_mut() {
        if !pair.0.is_finite() { *pair = (0.0, 0.0); }
    }
    out
}
pub fn peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0f32, |m, s| m.max(s.abs()))
}
pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() { return 0.0; }
    let acc: f32 = samples.iter().map(|s| s * s).sum();
    sqrt_approx(acc / samples.len() as f32)
}
/// dBFS con pavimento a -120 dB (silenzio digitale), mai -inf/NaN.
pub fn linear_to_db(v: f32) -> f32 {
    if v <= 1e-6 { -120.0 } else { (20.0 * log10_approx(v)).max(-120.0) }
}
pub fn gain_db_to_linear(db: f32) -> f32 {
    powf_approx(10.0, db / 20.0)
}
pub fn peak_dbfs(samples: &[f32]) -> f32 { linear_to_db(peak(samples)) }
pub fn rms_dbfs(samples: &[f32]) -> f32 { linear_to_db(rms(samples)) }

/// Pan equal-power: pan in [-1,1] (sx..dx), ritorna (gain_L, gain_R).
/// Al centro entrambi valgono ~0.707 (-3 dB), potenza totale costante.
pub fn pan_gains(pan: f32) -> (f32, f32) {
    let angle = (pan.clamp(-1.0, 1.0) + 1.0) * core::f32::consts::FRAC_PI_4;
    (cos_full(angle), sin_full(angle))
}

// ---------- fade ----------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FadeCurve { Linear, EqualPower, SCurve }

/// Guadagno di fade-in a posizione normalizzata pos01 in [0,1].
/// Per il fade-out usare `fade_gain(1.0 - pos, curve)`.
pub fn fade_gain(pos01: f32, curve: FadeCurve) -> f32 {
    let p = pos01.clamp(0.0, 1.0);
    let g = match curve {
        FadeCurve::Linear => p,
        FadeCurve::EqualPower => sin_full(p * core::f32::consts::FRAC_PI_2),
        FadeCurve::SCurve => p * p * (3.0 - 2.0 * p),
    };
    g.clamp(0.0, 1.0)
}

/// Applica fade-in/out (secondi) e ritorna un nuovo buffer; l'originale
/// non viene toccato. Se i fade si sovrappongono i guadagni si moltiplicano.
pub fn apply_fades(samples: &[f32], sample_rate: u32, fade_in_s: f32,
                   fade_out_s: f32, curve: FadeCurve) -> Vec<f32> {
    let sr = sample_rate.max(1) as f32;
    let n = samples.len();
    let in_len = (fade_in_s.max(0.0) * sr) as usize;
    let out_len = (fade_out_s.max(0.0) * sr) as usize;
    samples.iter().enumerate().map(|(i, &s)| {
        let mut g = 1.0f32;
        if in_len > 0 && i < in_len {
            g *= fade_gain(i as f32 / in_len as f32, curve);
        }
        if out_len > 0 && i + out_len >= n {
            let pos = (n - 1 - i) as f32 / out_len as f32;
            g *= fade_gain(pos, curve);
        }
        s * g
    }).collect()
}

// ---------- biquad RBJ ----------

/// Filtro biquad Direct Form I con coefficienti RBJ Audio EQ Cookbook
/// (formule pubbliche standard), stato interno x/y precedenti.
#[derive(Clone, Copy, Debug)]
pub struct Biquad {
    pub b0: f32, pub b1: f32, pub b2: f32,
    pub a1: f32, pub a2: f32,
    x1: f32, x2: f32, y1: f32, y2: f32,
}
impl Biquad {
    pub fn identity() -> Self {
        Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0,
               x1: 0.0, x2: 0.0, y1: 0.0, y2: 0.0 }
    }
    fn from_coeffs(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Self {
        Self { b0: b0 / a0, b1: b1 / a0, b2: b2 / a0,
               a1: a1 / a0, a2: a2 / a0, x1: 0.0, x2: 0.0, y1: 0.0, y2: 0.0 }
    }
    fn w_alpha(freq: f32, sample_rate: f32, q: f32) -> (f32, f32, f32) {
        let sr = sample_rate.max(1.0);
        let f = freq.clamp(10.0, sr * 0.49);
        let w = 2.0 * core::f32::consts::PI * f / sr;
        let alpha = sin_full(w) / (2.0 * q.max(0.05));
        (w, alpha, cos_full(w))
    }
    pub fn lowpass(freq: f32, sample_rate: f32, q: f32) -> Self {
        let (_, alpha, cos_w) = Self::w_alpha(freq, sample_rate, q);
        Self::from_coeffs((1.0 - cos_w) / 2.0, 1.0 - cos_w,
                          (1.0 - cos_w) / 2.0, 1.0 + alpha,
                          -2.0 * cos_w, 1.0 - alpha)
    }
    pub fn highpass(freq: f32, sample_rate: f32, q: f32) -> Self {
        let (_, alpha, cos_w) = Self::w_alpha(freq, sample_rate, q);
        Self::from_coeffs((1.0 + cos_w) / 2.0, -(1.0 + cos_w),
                          (1.0 + cos_w) / 2.0, 1.0 + alpha,
                          -2.0 * cos_w, 1.0 - alpha)
    }
    pub fn peaking(freq: f32, sample_rate: f32, q: f32, gain_db: f32) -> Self {
        let (_, alpha, cos_w) = Self::w_alpha(freq, sample_rate, q);
        let a = powf_approx(10.0, gain_db / 40.0);
        Self::from_coeffs(1.0 + alpha * a, -2.0 * cos_w, 1.0 - alpha * a,
                          1.0 + alpha / a, -2.0 * cos_w, 1.0 - alpha / a)
    }
    fn shelf_alpha(freq: f32, sample_rate: f32, gain_db: f32) -> (f32, f32, f32) {
        // pendenza shelf S = 1 (valore musicale standard)
        let sr = sample_rate.max(1.0);
        let f = freq.clamp(10.0, sr * 0.49);
        let w = 2.0 * core::f32::consts::PI * f / sr;
        let a = powf_approx(10.0, gain_db / 40.0);
        let alpha = sin_full(w) / 2.0
            * sqrt_approx((a + 1.0 / a) * (1.0 / 1.0 - 1.0) + 2.0);
        (a, alpha, cos_full(w))
    }
    pub fn lowshelf(freq: f32, sample_rate: f32, gain_db: f32) -> Self {
        let (a, alpha, cos_w) = Self::shelf_alpha(freq, sample_rate, gain_db);
        let sq = 2.0 * sqrt_approx(a) * alpha;
        Self::from_coeffs(
            a * ((a + 1.0) - (a - 1.0) * cos_w + sq),
            2.0 * a * ((a - 1.0) - (a + 1.0) * cos_w),
            a * ((a + 1.0) - (a - 1.0) * cos_w - sq),
            (a + 1.0) + (a - 1.0) * cos_w + sq,
            -2.0 * ((a - 1.0) + (a + 1.0) * cos_w),
            (a + 1.0) + (a - 1.0) * cos_w - sq)
    }
    pub fn highshelf(freq: f32, sample_rate: f32, gain_db: f32) -> Self {
        let (a, alpha, cos_w) = Self::shelf_alpha(freq, sample_rate, gain_db);
        let sq = 2.0 * sqrt_approx(a) * alpha;
        Self::from_coeffs(
            a * ((a + 1.0) + (a - 1.0) * cos_w + sq),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w),
            a * ((a + 1.0) + (a - 1.0) * cos_w - sq),
            (a + 1.0) - (a - 1.0) * cos_w + sq,
            2.0 * ((a - 1.0) - (a + 1.0) * cos_w),
            (a + 1.0) - (a - 1.0) * cos_w - sq)
    }
    pub fn reset(&mut self) {
        self.x1 = 0.0; self.x2 = 0.0; self.y1 = 0.0; self.y2 = 0.0;
    }
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1 - self.a2 * self.y2;
        self.x2 = self.x1; self.x1 = x;
        self.y2 = self.y1; self.y1 = y;
        y
    }
    pub fn process_block(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() { *s = self.process(*s); }
    }
}

// ---------- EQ 6 bande ----------

/// EQ grafico 6 bande: lowshelf 60 Hz, peaking 230/910/3600/9000 Hz,
/// highshelf 14 kHz. Gain per banda in dB.
#[derive(Clone, Debug)]
pub struct Eq6 {
    pub sample_rate: f32,
    pub gains_db: [f32; 6],
    bands: [Biquad; 6],
}
impl Eq6 {
    pub const FREQS: [f32; 6] = [60.0, 230.0, 910.0, 3600.0, 9000.0, 14000.0];
    pub fn new(sample_rate: f32, gains_db: [f32; 6]) -> Self {
        let mut eq = Self { sample_rate, gains_db,
                            bands: [Biquad::identity(); 6] };
        eq.rebuild();
        eq
    }
    fn rebuild(&mut self) {
        let sr = self.sample_rate;
        let g = self.gains_db;
        self.bands = [
            Biquad::lowshelf(Self::FREQS[0], sr, g[0]),
            Biquad::peaking(Self::FREQS[1], sr, 1.0, g[1]),
            Biquad::peaking(Self::FREQS[2], sr, 1.0, g[2]),
            Biquad::peaking(Self::FREQS[3], sr, 1.0, g[3]),
            Biquad::peaking(Self::FREQS[4], sr, 1.0, g[4]),
            Biquad::highshelf(Self::FREQS[5], sr, g[5]),
        ];
    }
    pub fn set_gain(&mut self, band: usize, gain_db: f32) {
        if band < 6 {
            self.gains_db[band] = gain_db.clamp(-24.0, 24.0);
            self.rebuild();
        }
    }
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let mut y = x;
        for band in self.bands.iter_mut() { y = band.process(y); }
        y
    }
    pub fn process_block(&mut self, samples: &mut [f32]) {
        for s in samples.iter_mut() { *s = self.process_sample(*s); }
    }
}

// ---------- compressore ----------

/// Compressore feed-forward: detector di inviluppo attack/release,
/// curva statica con soft-knee, makeup gain. `process_block` applica
/// in-place e ritorna la riduzione di guadagno media in dB (>= 0).
#[derive(Clone, Copy, Debug)]
pub struct Compressor {
    pub threshold_db: f32,
    pub ratio: f32,
    pub attack_ms: f32,
    pub release_ms: f32,
    pub makeup_db: f32,
    pub knee_db: f32,
    envelope: f32,
}
impl Default for Compressor {
    fn default() -> Self {
        Self { threshold_db: -18.0, ratio: 3.0, attack_ms: 10.0,
               release_ms: 120.0, makeup_db: 0.0, knee_db: 6.0,
               envelope: 0.0 }
    }
}
impl Compressor {
    pub fn new(threshold_db: f32, ratio: f32) -> Self {
        Self { threshold_db, ratio: ratio.max(1.0), ..Self::default() }
    }
    fn coeff(ms: f32, sample_rate: f32) -> f32 {
        let t = (ms.max(0.01) / 1000.0) * sample_rate.max(1.0);
        exp_full(-1.0 / t)
    }
    /// Riduzione (dB, >=0) per un livello di ingresso in dBFS.
    pub fn gain_reduction_db(&self, level_db: f32) -> f32 {
        let over = level_db - self.threshold_db;
        let slope = 1.0 - 1.0 / self.ratio.max(1.0);
        let knee = self.knee_db.max(0.0);
        if knee <= 0.0 {
            if over > 0.0 { over * slope } else { 0.0 }
        } else if over <= -knee / 2.0 {
            0.0
        } else if over >= knee / 2.0 {
            over * slope
        } else {
            // raccordo quadratico soft-knee
            let x = over + knee / 2.0;
            slope * x * x / (2.0 * knee)
        }
    }
    pub fn process_block(&mut self, samples: &mut [f32],
                         sample_rate: f32) -> f32 {
        if samples.is_empty() { return 0.0; }
        let attack = Self::coeff(self.attack_ms, sample_rate);
        let release = Self::coeff(self.release_ms, sample_rate);
        let makeup = gain_db_to_linear(self.makeup_db);
        let mut gr_sum = 0.0f32;
        for s in samples.iter_mut() {
            let level = s.abs();
            let c = if level > self.envelope { attack } else { release };
            self.envelope = c * self.envelope + (1.0 - c) * level;
            let gr = self.gain_reduction_db(linear_to_db(self.envelope));
            gr_sum += gr;
            *s *= gain_db_to_linear(-gr) * makeup;
        }
        gr_sum / samples.len() as f32
    }
}

/// Multibanda base a 3 vie: crossover one-pole complementari a 200 Hz e
/// 3 kHz (low = LP200, mid = LP3k del residuo, high = residuo), un
/// compressore per banda, somma delle bande. Non è un crossover
/// Linkwitz-Riley: dichiarato approssimato, senza ripple di fase curato.
#[derive(Clone, Debug)]
pub struct MultibandCompressor {
    pub low: Compressor,
    pub mid: Compressor,
    pub high: Compressor,
    lp_low_state: f32,
    lp_mid_state: f32,
}
impl Default for MultibandCompressor {
    fn default() -> Self {
        Self { low: Compressor::new(-20.0, 3.0),
               mid: Compressor::new(-18.0, 2.5),
               high: Compressor::new(-16.0, 2.0),
               lp_low_state: 0.0, lp_mid_state: 0.0 }
    }
}
impl MultibandCompressor {
    fn onepole_coeff(freq: f32, sample_rate: f32) -> f32 {
        // alpha = 1 - exp(-2πf/sr)
        1.0 - exp_full(-2.0 * core::f32::consts::PI * freq
                       / sample_rate.max(1.0))
    }
    pub fn process_block(&mut self, samples: &mut [f32], sample_rate: f32) {
        let a_low = Self::onepole_coeff(200.0, sample_rate);
        let a_mid = Self::onepole_coeff(3000.0, sample_rate);
        let n = samples.len();
        let (mut lo, mut mid, mut hi) =
            (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
        for i in 0..n {
            let x = samples[i];
            self.lp_low_state += a_low * (x - self.lp_low_state);
            let rest = x - self.lp_low_state;
            self.lp_mid_state += a_mid * (rest - self.lp_mid_state);
            lo[i] = self.lp_low_state;
            mid[i] = self.lp_mid_state;
            hi[i] = rest - self.lp_mid_state;
        }
        self.low.process_block(&mut lo, sample_rate);
        self.mid.process_block(&mut mid, sample_rate);
        self.high.process_block(&mut hi, sample_rate);
        for i in 0..n { samples[i] = lo[i] + mid[i] + hi[i]; }
    }
}

// ---------- mixer / normalizzazione ----------

#[derive(Clone, Copy, Debug)]
pub struct MixerChannel {
    pub gain_db: f32,
    pub pan: f32,
    pub muted: bool,
    pub solo: bool,
}
impl Default for MixerChannel {
    fn default() -> Self {
        Self { gain_db: 0.0, pan: 0.0, muted: false, solo: false }
    }
}

/// Mixdown di tracce mono in stereo interleaved [L,R,L,R,...].
/// Lunghezza = traccia più lunga × 2; tracce corte = silenzio dopo la
/// fine. Se una traccia è in solo, le non-solo sono escluse; muted
/// esclude sempre. Master gain applicato alla somma (nessun limiter).
pub fn mixdown(tracks: &[(&[f32], MixerChannel)],
               master_gain_db: f32) -> Vec<f32> {
    let frames = tracks.iter().map(|(s, _)| s.len()).max().unwrap_or(0);
    let any_solo = tracks.iter().any(|(_, ch)| ch.solo && !ch.muted);
    let master = gain_db_to_linear(master_gain_db);
    let mut out = vec![0.0f32; frames * 2];
    for (samples, ch) in tracks {
        if ch.muted || (any_solo && !ch.solo) { continue; }
        let g = gain_db_to_linear(ch.gain_db) * master;
        let (gl, gr) = pan_gains(ch.pan);
        for (i, &s) in samples.iter().enumerate() {
            out[i * 2] += s * g * gl;
            out[i * 2 + 1] += s * g * gr;
        }
    }
    out
}

/// Scala il buffer (nuova copia) così il picco raggiunge target_db dBFS.
/// Buffer silenzioso: ritorna copia invariata.
pub fn normalize_peak(samples: &[f32], target_db: f32) -> Vec<f32> {
    let p = peak(samples);
    if p <= 1e-9 { return samples.to_vec(); }
    let g = gain_db_to_linear(target_db) / p;
    samples.iter().map(|s| s * g).collect()
}

// ---------- silenzi / VAD energia / loudness approssimata ----------

/// Intervalli (inizio_s, fine_s) dove |campione| resta sotto soglia
/// per almeno min_silence_s.
pub fn detect_silence(samples: &[f32], sample_rate: u32,
                      threshold_db: f32, min_silence_s: f32)
    -> Vec<(f32, f32)> {
    let sr = sample_rate.max(1) as f32;
    let thr = gain_db_to_linear(threshold_db);
    let min_len = (min_silence_s.max(0.0) * sr) as usize;
    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for i in 0..=samples.len() {
        let silent = i < samples.len() && samples[i].abs() <= thr;
        match (silent, start) {
            (true, None) => start = Some(i),
            (false, Some(s)) => {
                if i - s >= min_len.max(1) {
                    out.push((s as f32 / sr, i as f32 / sr));
                }
                start = None;
            }
            _ => {}
        }
    }
    out
}

/// Segmenti "voce" per energia: frame da 10 ms, RMS sopra soglia =
/// attivo; buchi più corti di min_gap_s vengono uniti, segmenti più
/// corti di min_voice_s scartati. VAD energetico generico: non
/// riconosce né identifica persone.
pub fn voice_segments(samples: &[f32], sample_rate: u32,
                      threshold_db: f32, min_voice_s: f32,
                      min_gap_s: f32) -> Vec<(f32, f32)> {
    let sr = sample_rate.max(1) as f32;
    let frame = ((sr * 0.010) as usize).max(1);
    let thr = gain_db_to_linear(threshold_db);
    let mut raw: Vec<(f32, f32)> = Vec::new();
    let mut start: Option<usize> = None;
    let frames = samples.len().div_ceil(frame);
    for f in 0..=frames {
        let active = f < frames && {
            let s = f * frame;
            let e = ((f + 1) * frame).min(samples.len());
            rms(&samples[s..e]) > thr
        };
        match (active, start) {
            (true, None) => start = Some(f),
            (false, Some(s)) => {
                raw.push((s as f32 * frame as f32 / sr,
                          f as f32 * frame as f32 / sr));
                start = None;
            }
            _ => {}
        }
    }
    // unisci buchi brevi, poi scarta segmenti brevi
    let mut merged: Vec<(f32, f32)> = Vec::new();
    for seg in raw {
        if let Some(last) = merged.last_mut() {
            if seg.0 - last.1 <= min_gap_s {
                last.1 = seg.1;
                continue;
            }
        }
        merged.push(seg);
    }
    merged.retain(|(a, b)| b - a >= min_voice_s);
    merged
}

/// Loudness approssimata: RMS con pre-filtro passa-alto one-pole a
/// ~100 Hz (attenua il rombo sub) e offset -0.691 stile K-weighting.
/// NON è EBU R128 / LUFS certificata: niente gating, niente shelf
/// K completo. Utile solo come confronto relativo tra clip.
pub fn loudness_approx_db(samples: &[f32], sample_rate: u32) -> f32 {
    if samples.is_empty() { return -120.0; }
    let sr = sample_rate.max(1) as f32;
    let alpha = 1.0 - exp_full(-2.0 * core::f32::consts::PI * 100.0 / sr);
    let mut lp = 0.0f32;
    let mut acc = 0.0f32;
    for &s in samples {
        lp += alpha * (s - lp);
        let hp = s - lp;
        acc += hp * hp;
    }
    let mean_sq = acc / samples.len() as f32;
    if mean_sq <= 1e-12 { -120.0 }
    else { (10.0 * log10_approx(mean_sq) - 0.691).max(-120.0) }
}
/// Alias breve di `loudness_approx_db`.
pub fn loudness_approx(samples: &[f32], sample_rate: u32) -> f32 {
    loudness_approx_db(samples, sample_rate)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sine(freq: f32, sr: f32, n: usize, amp: f32) -> Vec<f32> {
        (0..n).map(|i| amp * sin_full(
            2.0 * core::f32::consts::PI * freq * i as f32 / sr)).collect()
    }
    #[test]
    fn metering_and_db_roundtrip() {
        let s = sine(440.0, 48000.0, 4800, 0.5);
        assert!((peak(&s) - 0.5).abs() < 0.01);
        assert!((rms(&s) - 0.5 / sqrt_approx(2.0)).abs() < 0.01);
        assert!((peak_dbfs(&s) + 6.02).abs() < 0.2);
        assert!((gain_db_to_linear(linear_to_db(0.25)) - 0.25).abs() < 1e-4);
        assert_eq!(linear_to_db(0.0), -120.0);
        let p = peaks(&[0.1, -0.9, 0.3, 0.2], 2);
        assert_eq!(p[0], (-0.9, 0.1));
        assert_eq!(p[1], (0.2, 0.3));
    }
    #[test]
    fn pan_equal_power_and_fades() {
        let (l, r) = pan_gains(0.0);
        assert!((l - r).abs() < 1e-5 && (l * l + r * r - 1.0).abs() < 1e-4);
        assert!(pan_gains(-1.0).1.abs() < 1e-5);
        assert!(pan_gains(1.0).0.abs() < 1e-5);
        assert_eq!(fade_gain(0.0, FadeCurve::SCurve), 0.0);
        assert_eq!(fade_gain(1.0, FadeCurve::EqualPower), 1.0);
        let faded = apply_fades(&vec![1.0; 1000], 1000, 0.1, 0.1,
                                FadeCurve::Linear);
        assert!(faded[0].abs() < 1e-6 && (faded[500] - 1.0).abs() < 1e-6);
        assert!(faded[999] < 0.02);
    }
    #[test]
    fn biquad_lowpass_attenuates_highs() {
        let sr = 48000.0;
        let mut lp = Biquad::lowpass(500.0, sr, 0.707);
        let mut hi = sine(12000.0, sr, 4800, 1.0);
        lp.process_block(&mut hi);
        assert!(rms(&hi[2400..]) < 0.05, "rms={}", rms(&hi[2400..]));
        let mut lp2 = Biquad::lowpass(500.0, sr, 0.707);
        let mut lo = sine(100.0, sr, 4800, 1.0);
        lp2.process_block(&mut lo);
        assert!(rms(&lo[2400..]) > 0.6);
        // peaking +12 dB a 1 kHz amplifica un tono a 1 kHz
        let mut pk = Biquad::peaking(1000.0, sr, 1.0, 12.0);
        let mut tone = sine(1000.0, sr, 4800, 0.2);
        pk.process_block(&mut tone);
        assert!(peak(&tone[2400..]) > 0.5);
    }
    #[test]
    fn eq6_flat_is_transparent_and_boost_works() {
        let sr = 48000.0;
        let src = sine(910.0, sr, 4800, 0.3);
        let mut flat = Eq6::new(sr, [0.0; 6]);
        let mut a = src.clone();
        flat.process_block(&mut a);
        assert!((rms(&a[2400..]) - rms(&src[2400..])).abs() < 0.02);
        let mut boosted = Eq6::new(sr, [0.0, 0.0, 12.0, 0.0, 0.0, 0.0]);
        let mut b = src.clone();
        boosted.process_block(&mut b);
        assert!(rms(&b[2400..]) > rms(&src[2400..]) * 2.0);
    }
    #[test]
    fn compressor_reduces_loud_and_spares_quiet() {
        let sr = 48000.0;
        let mut comp = Compressor::new(-18.0, 4.0);
        comp.attack_ms = 1.0;
        let mut loud = sine(440.0, sr, 9600, 0.9);
        let gr = comp.process_block(&mut loud, sr);
        assert!(gr > 1.0, "GR media {gr}");
        assert!(peak(&loud[4800..]) < 0.75);
        let mut comp2 = Compressor::new(-18.0, 4.0);
        let mut quiet = sine(440.0, sr, 4800, 0.01);
        let gr2 = comp2.process_block(&mut quiet, sr);
        assert!(gr2 < 0.1);
        // multibanda: non esplode, conserva energia circa
        let mut mb = MultibandCompressor::default();
        let mut mix = sine(220.0, sr, 9600, 0.5);
        mb.process_block(&mut mix, sr);
        assert!(peak(&mix) < 1.5 && rms(&mix[4800..]) > 0.05);
    }
    #[test]
    fn mixdown_solo_mute_pan_and_normalize() {
        let a = vec![1.0f32; 4];
        let b = vec![1.0f32; 2];
        let left = MixerChannel { pan: -1.0, ..Default::default() };
        let muted = MixerChannel { muted: true, ..Default::default() };
        let out = mixdown(&[(&a, left), (&b, muted)], 0.0);
        assert_eq!(out.len(), 8);
        assert!((out[0] - 1.0).abs() < 1e-4 && out[1].abs() < 1e-4);
        let solo_b = MixerChannel { solo: true, pan: 1.0, ..Default::default() };
        let out2 = mixdown(&[(&a, left), (&b, solo_b)], 0.0);
        assert!(out2[0].abs() < 1e-4 && (out2[1] - 1.0).abs() < 1e-4);
        let norm = normalize_peak(&[0.25, -0.5], -6.0);
        assert!((peak_dbfs(&norm) + 6.0).abs() < 0.1);
        assert_eq!(normalize_peak(&[0.0, 0.0], -1.0), vec![0.0, 0.0]);
    }
    #[test]
    fn silence_voice_and_loudness() {
        let sr = 8000u32;
        let mut s = vec![0.0f32; 8000];
        for v in s.iter_mut().take(6000).skip(2000) { *v = 0.4; }
        let sil = detect_silence(&s, sr, -50.0, 0.1);
        assert_eq!(sil.len(), 2);
        assert!(sil[0].0.abs() < 0.01 && (sil[0].1 - 0.25).abs() < 0.01);
        let voice = voice_segments(&s, sr, -40.0, 0.05, 0.1);
        assert_eq!(voice.len(), 1);
        assert!((voice[0].0 - 0.25).abs() < 0.03);
        assert!((voice[0].1 - 0.75).abs() < 0.03);
        let loud = loudness_approx_db(&sine(1000.0, 48000.0, 48000, 0.5),
                                      48000);
        assert!(loud < -8.0 && loud > -13.0, "loudness {loud}");
        assert_eq!(loudness_approx_db(&[], 48000), -120.0);
    }
}
