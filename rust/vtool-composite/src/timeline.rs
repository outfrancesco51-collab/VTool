//! Timeline NLE originale (MIT): tracce, clip, transizioni, marker,
//! operazioni di editing (split/trim/ripple/roll/slip/slide/snap),
//! compound, link audio/video, copia proprietà, validazione, undo/redo.
//!
//! Convenzioni:
//! - Tutti i tempi sono secondi `f32` sulla timeline, salvo `source_in`
//!   (secondi nel media sorgente) e i tempi dei keyframe, che sono
//!   **locali alla clip** (0 = inizio clip).
//! - `Transition.at` è l'istante di taglio; la finestra attiva è
//!   `[at - duration/2, at + duration/2]`.
//! - Le clip `Compound` hanno `children` con tempi relativi all'inizio
//!   della compound stessa.

use crate::keyframe::{AnimProp, Interp};
use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

const EPS: f32 = 1e-4;

// ---------------------------------------------------------------- Rational

/// Frame rate razionale esatto (es. 30000/1001 per 29.97), normalizzato.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rational {
    pub num: i64,
    pub den: i64,
}

fn gcd(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

impl Rational {
    pub const FPS_24: Rational = Rational { num: 24, den: 1 };
    pub const FPS_25: Rational = Rational { num: 25, den: 1 };
    pub const FPS_30: Rational = Rational { num: 30, den: 1 };
    pub const FPS_2997: Rational = Rational { num: 30000, den: 1001 };
    pub const FPS_60: Rational = Rational { num: 60, den: 1 };

    /// Normalizza segno e riduce ai minimi termini. `den == 0` diventa 1.
    pub fn new(num: i64, den: i64) -> Self {
        let den = if den == 0 { 1 } else { den };
        let g = gcd(num, den);
        let (mut n, mut d) = (num / g, den / g);
        if d < 0 {
            n = -n;
            d = -d;
        }
        Self { num: n, den: d }
    }

    /// Da un fps approssimato: riconosce 23.976/29.97/59.94, altrimenti
    /// arrotonda all'intero più vicino.
    pub fn from_fps_approx(fps: f32) -> Self {
        if (fps - 24000.0 / 1001.0).abs() < 0.01 {
            Rational::new(24000, 1001)
        } else if (fps - 30000.0 / 1001.0).abs() < 0.01 {
            Rational::FPS_2997
        } else if (fps - 60000.0 / 1001.0).abs() < 0.02 {
            Rational::new(60000, 1001)
        } else {
            Rational::new(fps.round().max(1.0) as i64, 1)
        }
    }

    pub fn fps_f32(&self) -> f32 {
        if self.den == 0 { 0.0 } else { self.num as f32 / self.den as f32 }
    }

    pub fn fps_f64(&self) -> f64 {
        if self.den == 0 { 0.0 } else { self.num as f64 / self.den as f64 }
    }

    /// Fps nominale intero usato dai timecode (30 per 29.97, 60 per 59.94).
    pub fn nominal_fps(&self) -> i64 {
        (self.fps_f64().round() as i64).max(1)
    }

    pub fn seconds_to_frames(&self, seconds: f32) -> i64 {
        (seconds as f64 * self.fps_f64()).round() as i64
    }

    pub fn frames_to_seconds(&self, frames: i64) -> f32 {
        if self.num == 0 {
            0.0
        } else {
            (frames as f64 * self.den as f64 / self.num as f64) as f32
        }
    }

    fn drop_count(&self) -> Option<i64> {
        // Drop-frame SMPTE definito solo per 30000/1001 e 60000/1001.
        if self.num == 30000 && self.den == 1001 {
            Some(2)
        } else if self.num == 60000 && self.den == 1001 {
            Some(4)
        } else {
            None
        }
    }

    /// Timecode SMPTE `HH:MM:SS:FF`. Con `drop=true` e rate 29.97/59.94 usa
    /// il drop-frame (`HH:MM:SS;FF`, salta i primi 2/4 numeri di frame a
    /// inizio minuto tranne i multipli di 10); per altri rate `drop` è
    /// ignorato. Frame negativi sono clampati a 0.
    pub fn timecode(&self, frame: i64, drop: bool) -> String {
        let nominal = self.nominal_fps();
        let frame = frame.max(0);
        let (display, sep) = match (drop, self.drop_count()) {
            (true, Some(drop_n)) => {
                let frames_per_10min = nominal * 600 - drop_n * 9;
                let frames_per_min = nominal * 60 - drop_n;
                let d = frame / frames_per_10min;
                let m = frame % frames_per_10min;
                let extra = if m > drop_n {
                    drop_n * ((m - drop_n) / frames_per_min)
                } else {
                    0
                };
                (frame + drop_n * 9 * d + extra, ';')
            }
            _ => (frame, ':'),
        };
        let ff = display % nominal;
        let total_seconds = display / nominal;
        let ss = total_seconds % 60;
        let mm = (total_seconds / 60) % 60;
        let hh = total_seconds / 3600;
        format!("{hh:02}:{mm:02}:{ss:02}{sep}{ff:02}")
    }

    /// Inverso di [`Rational::timecode`]: accetta `HH:MM:SS:FF` e
    /// `HH:MM:SS;FF` (il `;` attiva la correzione drop-frame se il rate
    /// la supporta). `None` se il formato o i campi non sono validi.
    pub fn parse_timecode(&self, text: &str) -> Option<i64> {
        let drop = text.contains(';');
        let normalized: String = text.chars()
            .map(|c| if c == ';' { ':' } else { c }).collect();
        let parts: Vec<&str> = normalized.trim().split(':').collect();
        if parts.len() != 4 {
            return None;
        }
        let mut fields = [0i64; 4];
        for (i, part) in parts.iter().enumerate() {
            if part.is_empty() || !part.chars().all(|c| c.is_ascii_digit()) {
                return None;
            }
            fields[i] = part.parse().ok()?;
        }
        let [hh, mm, ss, ff] = fields;
        let nominal = self.nominal_fps();
        if mm >= 60 || ss >= 60 || ff >= nominal {
            return None;
        }
        let mut frame = ((hh * 60 + mm) * 60 + ss) * nominal + ff;
        if drop {
            if let Some(drop_n) = self.drop_count() {
                let total_minutes = hh * 60 + mm;
                frame -= drop_n * (total_minutes - total_minutes / 10);
            }
        }
        if frame < 0 { None } else { Some(frame) }
    }
}

pub fn fps_24() -> Rational { Rational::FPS_24 }
pub fn fps_25() -> Rational { Rational::FPS_25 }
pub fn fps_30() -> Rational { Rational::FPS_30 }
pub fn fps_2997() -> Rational { Rational::FPS_2997 }
pub fn fps_60() -> Rational { Rational::FPS_60 }

// ------------------------------------------------------------------- kinds

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackKind {
    Video,
    Audio,
    Adjustment,
    Title,
}

impl TrackKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            TrackKind::Video => "video",
            TrackKind::Audio => "audio",
            TrackKind::Adjustment => "adjustment",
            TrackKind::Title => "title",
        }
    }
    pub fn from_str(text: &str) -> Option<TrackKind> {
        match text.to_ascii_lowercase().as_str() {
            "video" => Some(TrackKind::Video),
            "audio" => Some(TrackKind::Audio),
            "adjustment" => Some(TrackKind::Adjustment),
            "title" => Some(TrackKind::Title),
            _ => None,
        }
    }
    pub fn is_audio(&self) -> bool { matches!(self, TrackKind::Audio) }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipKind {
    Media,
    Solid,
    Title,
    Adjustment,
    Compound,
    Gap,
}

impl ClipKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ClipKind::Media => "media",
            ClipKind::Solid => "solid",
            ClipKind::Title => "title",
            ClipKind::Adjustment => "adjustment",
            ClipKind::Compound => "compound",
            ClipKind::Gap => "gap",
        }
    }
    pub fn from_str(text: &str) -> Option<ClipKind> {
        match text.to_ascii_lowercase().as_str() {
            "media" => Some(ClipKind::Media),
            "solid" => Some(ClipKind::Solid),
            "title" => Some(ClipKind::Title),
            "adjustment" => Some(ClipKind::Adjustment),
            "compound" => Some(ClipKind::Compound),
            "gap" => Some(ClipKind::Gap),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransitionKind {
    CrossDissolve,
    Wipe,
    Slide,
    Zoom,
    DipToBlack,
}

impl TransitionKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            TransitionKind::CrossDissolve => "cross_dissolve",
            TransitionKind::Wipe => "wipe",
            TransitionKind::Slide => "slide",
            TransitionKind::Zoom => "zoom",
            TransitionKind::DipToBlack => "dip_to_black",
        }
    }
    pub fn from_str(text: &str) -> Option<TransitionKind> {
        let norm: String = text.chars()
            .map(|c| if c == '-' || c == ' ' { '_' } else { c.to_ascii_lowercase() })
            .collect();
        match norm.as_str() {
            "cross_dissolve" | "dissolve" | "smpte_dissolve" | "crossfade" =>
                Some(TransitionKind::CrossDissolve),
            "wipe" => Some(TransitionKind::Wipe),
            "slide" | "push" => Some(TransitionKind::Slide),
            "zoom" => Some(TransitionKind::Zoom),
            "dip_to_black" | "dip" | "fade_to_black" => Some(TransitionKind::DipToBlack),
            _ => None,
        }
    }
    pub fn all() -> [TransitionKind; 5] {
        [TransitionKind::CrossDissolve, TransitionKind::Wipe, TransitionKind::Slide,
         TransitionKind::Zoom, TransitionKind::DipToBlack]
    }
}

// ------------------------------------------------------------------- clip

/// Effetto applicato a una clip: `kind` libero ("blur", "bloom", "grade",
/// "vignette", "grain", ...) con due parametri generici interpretati dal
/// renderer (es. grade: amount=esposizione, amount2=saturazione).
#[derive(Clone, Debug, PartialEq)]
pub struct EffectSpec {
    pub kind: String,
    pub amount: f32,
    pub amount2: f32,
    pub enabled: bool,
}

impl EffectSpec {
    pub fn new(kind: &str, amount: f32) -> Self {
        Self { kind: kind.to_owned(), amount, amount2: 0.0, enabled: true }
    }
    pub fn with_amount2(mut self, amount2: f32) -> Self {
        self.amount2 = amount2;
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Clip {
    pub id: u64,
    pub name: String,
    pub kind: ClipKind,
    /// Inizio sulla timeline (secondi).
    pub start: f32,
    pub duration: f32,
    /// Inizio nel media sorgente (secondi).
    pub source_in: f32,
    /// Moltiplicatore di velocità costante (0 = fermo immagine).
    pub speed: f32,
    pub enabled: bool,
    /// Id della clip linkata (tipicamente audio <-> video), se presente.
    pub linked: Option<u64>,
    /// Colore RGBA per solidi/titoli/tinta clip.
    pub color: [f32; 4],
    pub text: String,
    pub media_ref: String,
    pub blend: String,
    pub opacity: AnimProp,
    pub position_x: AnimProp,
    pub position_y: AnimProp,
    pub scale: AnimProp,
    pub rotation: AnimProp,
    pub gain_db: AnimProp,
    pub pan: AnimProp,
    /// Rampa di velocità: se ha keyframe, `source_time_at` la integra e
    /// ignora `speed`. Valori = moltiplicatore istantaneo.
    pub speed_prop: AnimProp,
    pub effects: Vec<EffectSpec>,
    /// Solo per `Compound`: clip figlie con tempi relativi a `start`.
    pub children: Vec<Clip>,
}

impl Clip {
    pub fn new(id: u64, name: &str, kind: ClipKind, start: f32, duration: f32) -> Self {
        Self {
            id,
            name: name.to_owned(),
            kind,
            start,
            duration,
            source_in: 0.0,
            speed: 1.0,
            enabled: true,
            linked: None,
            color: [1.0, 1.0, 1.0, 1.0],
            text: String::new(),
            media_ref: String::new(),
            blend: "normal".to_owned(),
            opacity: AnimProp::new("opacity", 1.0),
            position_x: AnimProp::new("position_x", 0.0),
            position_y: AnimProp::new("position_y", 0.0),
            scale: AnimProp::new("scale", 1.0),
            rotation: AnimProp::new("rotation", 0.0),
            gain_db: AnimProp::new("gain_db", 0.0),
            pan: AnimProp::new("pan", 0.0),
            speed_prop: AnimProp::new("speed", 1.0),
            effects: Vec::new(),
            children: Vec::new(),
        }
    }

    pub fn end(&self) -> f32 {
        self.start + self.duration
    }

    /// `t` dentro `[start, end)`.
    pub fn contains(&self, t: f32) -> bool {
        t >= self.start && t < self.end()
    }

    /// Tempo locale alla clip (può essere negativo/fuori durata).
    pub fn local_time(&self, t: f32) -> f32 {
        t - self.start
    }

    /// Tempo nel sorgente corrispondente all'istante timeline `t`.
    /// Con keyframe su `speed_prop` integra numericamente la rampa
    /// (trapezi sui tratti fra keyframe); altrimenti
    /// `source_in + (t - start) * speed` (freeze con speed 0).
    /// Il tempo locale è clampato a `>= 0`.
    pub fn source_time_at(&self, t: f32) -> f32 {
        let local = (t - self.start).max(0.0);
        if !self.speed_prop.has_keys() {
            return self.source_in + local * self.speed;
        }
        // Punti di spezzamento: 0, keyframe interni, local.
        let mut points: Vec<f32> = vec![0.0];
        for key in &self.speed_prop.keys {
            if key.time > 0.0 && key.time < local {
                points.push(key.time);
            }
        }
        points.push(local);
        let mut integral = 0.0f32;
        for pair in points.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            let steps = 24;
            let h = (b - a) / steps as f32;
            let mut sum = 0.0f32;
            for i in 0..=steps {
                let w = if i == 0 || i == steps { 0.5 } else { 1.0 };
                sum += w * self.speed_prop.value_at(a + h * i as f32);
            }
            integral += sum * h;
        }
        self.source_in + integral
    }

    /// Cambia velocità conservando il tratto di sorgente coperto:
    /// `duration` viene ricalcolata. Velocità clampata a `[0.01, 100]`.
    /// Da fermo immagine (speed 0) la durata resta invariata.
    /// Nota: con rampa `speed_prop` attiva questo imposta solo il campo
    /// `speed`; la rampa continua a governare `source_time_at`.
    pub fn set_speed_preserving_source(&mut self, new_speed: f32) {
        let new_speed = new_speed.clamp(0.01, 100.0);
        if self.speed > 0.0 {
            let source_span = self.duration * self.speed;
            self.duration = source_span / new_speed;
        }
        self.speed = new_speed;
        if !self.speed_prop.has_keys() {
            self.speed_prop.default = new_speed;
        }
    }

    /// Fermo immagine sul frame sorgente a `at_source_time`.
    pub fn freeze_frame(&mut self, at_source_time: f32) {
        self.source_in = at_source_time.max(0.0);
        self.speed = 0.0;
        self.speed_prop.clear();
        self.speed_prop.default = 0.0;
    }

    /// Tutte le proprietà animabili (per serializzazione/split/trim).
    pub fn anim_props(&self) -> Vec<&AnimProp> {
        vec![&self.opacity, &self.position_x, &self.position_y, &self.scale,
             &self.rotation, &self.gain_db, &self.pan, &self.speed_prop]
    }

    pub fn anim_props_mut(&mut self) -> Vec<&mut AnimProp> {
        vec![&mut self.opacity, &mut self.position_x, &mut self.position_y,
             &mut self.scale, &mut self.rotation, &mut self.gain_db,
             &mut self.pan, &mut self.speed_prop]
    }

    pub fn anim_prop_mut(&mut self, name: &str) -> Option<&mut AnimProp> {
        match name {
            "opacity" => Some(&mut self.opacity),
            "position_x" => Some(&mut self.position_x),
            "position_y" => Some(&mut self.position_y),
            "scale" => Some(&mut self.scale),
            "rotation" => Some(&mut self.rotation),
            "gain_db" => Some(&mut self.gain_db),
            "pan" => Some(&mut self.pan),
            "speed" => Some(&mut self.speed_prop),
            _ => None,
        }
    }
}

/// Proprietà copiabili fra clip (incolla attributi): tutto tranne identità,
/// tempi, nome, testo e riferimento media.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipProperties {
    pub opacity: AnimProp,
    pub position_x: AnimProp,
    pub position_y: AnimProp,
    pub scale: AnimProp,
    pub rotation: AnimProp,
    pub gain_db: AnimProp,
    pub pan: AnimProp,
    pub speed_prop: AnimProp,
    pub speed: f32,
    pub blend: String,
    pub color: [f32; 4],
    pub effects: Vec<EffectSpec>,
}

impl ClipProperties {
    pub fn from_clip(clip: &Clip) -> Self {
        Self {
            opacity: clip.opacity.clone(),
            position_x: clip.position_x.clone(),
            position_y: clip.position_y.clone(),
            scale: clip.scale.clone(),
            rotation: clip.rotation.clone(),
            gain_db: clip.gain_db.clone(),
            pan: clip.pan.clone(),
            speed_prop: clip.speed_prop.clone(),
            speed: clip.speed,
            blend: clip.blend.clone(),
            color: clip.color,
            effects: clip.effects.clone(),
        }
    }

    pub fn apply_to(&self, clip: &mut Clip) {
        clip.opacity = self.opacity.clone();
        clip.position_x = self.position_x.clone();
        clip.position_y = self.position_y.clone();
        clip.scale = self.scale.clone();
        clip.rotation = self.rotation.clone();
        clip.gain_db = self.gain_db.clone();
        clip.pan = self.pan.clone();
        clip.speed_prop = self.speed_prop.clone();
        clip.speed = self.speed;
        clip.blend = self.blend.clone();
        clip.color = self.color;
        clip.effects = self.effects.clone();
    }
}

// ------------------------------------------------------- transition/marker

#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    pub id: u64,
    pub kind: TransitionKind,
    /// Istante di taglio; finestra attiva `[at-duration/2, at+duration/2]`.
    pub at: f32,
    pub duration: f32,
}

impl Transition {
    pub fn new(id: u64, kind: TransitionKind, at: f32, duration: f32) -> Self {
        Self { id, kind, at, duration }
    }

    pub fn window(&self) -> (f32, f32) {
        (self.at - self.duration / 2.0, self.at + self.duration / 2.0)
    }

    /// Progresso 0..1 dentro la finestra, `None` fuori.
    pub fn progress_at(&self, t: f32) -> Option<f32> {
        if self.duration <= 0.0 {
            return if t >= self.at { Some(1.0) } else { None };
        }
        let (start, end) = self.window();
        if t < start || t > end {
            None
        } else {
            Some(((t - start) / self.duration).clamp(0.0, 1.0))
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Marker {
    pub time: f32,
    pub name: String,
    pub color: String,
    pub note: String,
}

impl Marker {
    pub fn new(time: f32, name: &str) -> Self {
        Self {
            time,
            name: name.to_owned(),
            color: "red".to_owned(),
            note: String::new(),
        }
    }
}

// ------------------------------------------------------------------- track

#[derive(Clone, Debug, PartialEq)]
pub struct Track {
    pub id: u64,
    pub name: String,
    pub kind: TrackKind,
    pub clips: Vec<Clip>,
    pub transitions: Vec<Transition>,
    pub muted: bool,
    pub solo: bool,
    pub locked: bool,
    pub gain_db: f32,
    pub pan: f32,
}

impl Track {
    pub fn new(id: u64, name: &str, kind: TrackKind) -> Self {
        Self {
            id,
            name: name.to_owned(),
            kind,
            clips: Vec::new(),
            transitions: Vec::new(),
            muted: false,
            solo: false,
            locked: false,
            gain_db: 0.0,
            pan: 0.0,
        }
    }

    pub fn end(&self) -> f32 {
        self.clips.iter().map(|c| c.end()).fold(0.0f32, f32::max)
    }

    /// Prima clip (per inizio) che contiene `t`, anche se disabilitata.
    pub fn clip_at(&self, t: f32) -> Option<&Clip> {
        self.clips.iter().filter(|c| c.contains(t))
            .min_by(|a, b| a.start.partial_cmp(&b.start)
                .unwrap_or(core::cmp::Ordering::Equal))
    }

    pub fn sort_clips(&mut self) {
        self.clips.sort_by(|a, b| a.start.partial_cmp(&b.start)
            .unwrap_or(core::cmp::Ordering::Equal));
    }
}

// ---------------------------------------------------------------- timeline

#[derive(Clone, Debug, PartialEq)]
pub struct Timeline {
    pub name: String,
    pub fps: Rational,
    pub width: u32,
    pub height: u32,
    pub tracks: Vec<Track>,
    pub markers: Vec<Marker>,
    pub playhead: f32,
}

/// Sposta i keyframe di tutte le proprietà di `delta` secondi locali.
/// Keyframe che finiscono prima di 0: se la proprietà era animata, viene
/// inserito un keyframe a 0 con il valore campionato al taglio, così la
/// forma dell'animazione dal nuovo inizio è preservata.
fn shift_clip_keys(clip: &mut Clip, delta: f32) {
    if delta.abs() <= EPS {
        return;
    }
    for prop in clip.anim_props_mut() {
        if !prop.has_keys() {
            continue;
        }
        if delta < 0.0 {
            // Testa tagliata: campiona il valore al nuovo zero.
            let cut_value = prop.value_at(-delta);
            let had_beyond = prop.keys.iter().any(|k| k.time + delta > EPS);
            prop.keys.retain(|k| k.time + delta > EPS);
            for key in prop.keys.iter_mut() {
                key.time += delta;
            }
            if had_beyond || prop.keys.is_empty() {
                prop.set_key(0.0, cut_value, Interp::Linear);
            }
        } else {
            for key in prop.keys.iter_mut() {
                key.time += delta;
            }
        }
        prop.sort_keys();
    }
}

fn reassign_ids(clip: &mut Clip, next: &mut u64) {
    clip.id = *next;
    *next += 1;
    for child in clip.children.iter_mut() {
        reassign_ids(child, next);
    }
}

fn max_id_in_clip(clip: &Clip, current: u64) -> u64 {
    let mut max = current.max(clip.id);
    for child in &clip.children {
        max = max_id_in_clip(child, max);
    }
    max
}

fn find_in_clips<'a>(clips: &'a [Clip], id: u64) -> Option<&'a Clip> {
    for clip in clips {
        if clip.id == id {
            return Some(clip);
        }
        if let Some(found) = find_in_clips(&clip.children, id) {
            return Some(found);
        }
    }
    None
}

fn find_in_clips_mut<'a>(clips: &'a mut [Clip], id: u64) -> Option<&'a mut Clip> {
    for clip in clips.iter_mut() {
        if clip.id == id {
            return Some(clip);
        }
        if let Some(found) = find_in_clips_mut(&mut clip.children, id) {
            return Some(found);
        }
    }
    None
}

fn remove_from_clips(clips: &mut Vec<Clip>, id: u64) -> Option<Clip> {
    if let Some(pos) = clips.iter().position(|c| c.id == id) {
        return Some(clips.remove(pos));
    }
    for clip in clips.iter_mut() {
        if let Some(found) = remove_from_clips(&mut clip.children, id) {
            return Some(found);
        }
    }
    None
}

impl Timeline {
    pub fn new(name: &str, fps: Rational, width: u32, height: u32) -> Self {
        Self {
            name: name.to_owned(),
            fps,
            width,
            height,
            tracks: Vec::new(),
            markers: Vec::new(),
            playhead: 0.0,
        }
    }

    pub fn duration(&self) -> f32 {
        self.tracks.iter().map(|t| t.end()).fold(0.0f32, f32::max)
    }

    /// Prossimo id libero (max fra tracce/clip figlie/transizioni + 1).
    pub fn next_id(&self) -> u64 {
        let mut max = 0u64;
        for track in &self.tracks {
            max = max.max(track.id);
            for clip in &track.clips {
                max = max_id_in_clip(clip, max);
            }
            for transition in &track.transitions {
                max = max.max(transition.id);
            }
        }
        max + 1
    }

    /// Aggiunge una traccia in fondo; restituisce il suo indice.
    pub fn add_track(&mut self, kind: TrackKind, name: &str) -> usize {
        let id = self.next_id();
        self.tracks.push(Track::new(id, name, kind));
        self.tracks.len() - 1
    }

    /// Aggiunge una clip (id 0 = assegnato automaticamente) e riordina la
    /// traccia. Restituisce l'id della clip, 0 se la traccia non esiste.
    pub fn add_clip(&mut self, track_idx: usize, mut clip: Clip) -> u64 {
        if track_idx >= self.tracks.len() {
            return 0;
        }
        if clip.id == 0 {
            clip.id = self.next_id();
        }
        let id = clip.id;
        self.tracks[track_idx].clips.push(clip);
        self.tracks[track_idx].sort_clips();
        id
    }

    /// Cerca una clip anche dentro le compound. Restituisce (indice traccia, clip).
    pub fn find_clip(&self, id: u64) -> Option<(usize, &Clip)> {
        for (idx, track) in self.tracks.iter().enumerate() {
            if let Some(clip) = find_in_clips(&track.clips, id) {
                return Some((idx, clip));
            }
        }
        None
    }

    pub fn find_clip_mut(&mut self, id: u64) -> Option<(usize, &mut Clip)> {
        for (idx, track) in self.tracks.iter_mut().enumerate() {
            if let Some(clip) = find_in_clips_mut(&mut track.clips, id) {
                return Some((idx, clip));
            }
        }
        None
    }

    /// Rimuove una clip (anche figlia di compound). Se era linkata, il link
    /// della partner viene pulito.
    pub fn remove_clip(&mut self, id: u64) -> Option<Clip> {
        let mut removed = None;
        for track in self.tracks.iter_mut() {
            if let Some(clip) = remove_from_clips(&mut track.clips, id) {
                removed = Some(clip);
                break;
            }
        }
        if let Some(clip) = &removed {
            if let Some(partner) = clip.linked {
                if let Some((_, other)) = self.find_clip_mut(partner) {
                    if other.linked == Some(id) {
                        other.linked = None;
                    }
                }
            }
        }
        removed
    }

    /// Taglia la clip a `at` (deve essere strettamente dentro). La metà
    /// destra è una nuova clip: `source_in` avanzato secondo velocità/rampa,
    /// keyframe ri-basati (a sinistra chiusi con un keyframe al taglio se
    /// l'animazione continuava, a destra spostati con keyframe a 0 campionato),
    /// effetti copiati, link azzerato sulla destra. Restituisce il nuovo id.
    pub fn split_clip(&mut self, track_idx: usize, clip_id: u64, at: f32) -> Option<u64> {
        let new_id = self.next_id();
        let track = self.tracks.get_mut(track_idx)?;
        let pos = track.clips.iter().position(|c| c.id == clip_id)?;
        let original = track.clips[pos].clone();
        if at <= original.start + EPS || at >= original.end() - EPS {
            return None;
        }
        let split_local = at - original.start;
        let mut left = original.clone();
        left.duration = split_local;
        let mut right = original.clone();
        right.id = new_id;
        right.start = at;
        right.duration = original.end() - at;
        right.source_in = original.source_time_at(at);
        right.linked = None;

        // Keyframe: sinistra chiude al taglio, destra ri-basa a 0.
        let left_props: Vec<(bool, f32)> = original.anim_props().iter()
            .map(|p| (p.keys.iter().any(|k| k.time > split_local + EPS),
                      p.value_at(split_local)))
            .collect();
        for (prop, (continues, cut_value)) in
            left.anim_props_mut().into_iter().zip(left_props.iter())
        {
            prop.keys.retain(|k| k.time <= split_local + EPS);
            if *continues && prop.has_keys() {
                prop.set_key(split_local, *cut_value, Interp::Linear);
            }
        }
        for prop in right.anim_props_mut() {
            if !prop.has_keys() {
                continue;
            }
            let cut_value = prop.value_at(split_local);
            prop.keys.retain(|k| k.time > split_local + EPS);
            for key in prop.keys.iter_mut() {
                key.time -= split_local;
            }
            prop.set_key(0.0, cut_value, Interp::Linear);
            prop.sort_keys();
        }
        // Figlie compound: tagliate/ri-basate come le clip normali.
        if !original.children.is_empty() {
            left.children = original.children.iter()
                .filter(|c| c.start < split_local - EPS)
                .map(|c| {
                    let mut child = c.clone();
                    child.duration = child.duration.min(split_local - child.start);
                    child
                })
                .collect();
            let mut counter = new_id + 1;
            right.children = original.children.iter()
                .filter(|c| c.end() > split_local + EPS)
                .map(|c| {
                    let mut child = c.clone();
                    let head_cut = (split_local - child.start).max(0.0);
                    child.source_in = c.source_time_at(c.start + head_cut);
                    child.duration = c.end() - split_local.max(c.start);
                    child.start = (c.start - split_local).max(0.0);
                    shift_clip_keys(&mut child, -head_cut);
                    reassign_ids(&mut child, &mut counter);
                    child
                })
                .collect();
        }

        track.clips[pos] = left;
        track.clips.insert(pos + 1, right);
        track.sort_clips();
        Some(new_id)
    }

    /// Trim assoluto: imposta inizio e durata. Spostare la testa avanza
    /// `source_in` secondo la velocità e ri-basa i keyframe in modo che
    /// l'animazione resti allo stesso istante assoluto.
    pub fn trim_clip(&mut self, track_idx: usize, clip_id: u64,
                     new_start: f32, new_duration: f32) -> bool {
        if new_start < 0.0 || new_duration <= EPS {
            return false;
        }
        let Some(track) = self.tracks.get_mut(track_idx) else { return false };
        let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id)
        else { return false };
        let delta = new_start - clip.start;
        if delta.abs() > EPS {
            if !clip.speed_prop.has_keys() {
                clip.source_in = (clip.source_in + delta * clip.speed).max(0.0);
            } else {
                // Con rampa: il nuovo source_in è quello campionato al taglio.
                clip.source_in = clip.source_time_at(new_start).max(0.0);
            }
            shift_clip_keys(clip, -delta);
            clip.start = new_start;
        }
        clip.duration = new_duration;
        track.sort_clips();
        true
    }

    /// Elimina la clip e chiude il buco: le clip successive sulla stessa
    /// traccia (e le transizioni dopo l'inizio della clip rimossa)
    /// arretrano della sua durata.
    pub fn ripple_delete(&mut self, track_idx: usize, clip_id: u64) -> bool {
        let Some(track) = self.tracks.get_mut(track_idx) else { return false };
        let Some(pos) = track.clips.iter().position(|c| c.id == clip_id)
        else { return false };
        let removed = track.clips.remove(pos);
        for clip in track.clips.iter_mut() {
            if clip.start >= removed.end() - EPS {
                clip.start = (clip.start - removed.duration).max(0.0);
            }
        }
        for transition in track.transitions.iter_mut() {
            if transition.at > removed.start + EPS {
                transition.at = (transition.at - removed.duration).max(0.0);
            }
        }
        track.sort_clips();
        true
    }

    /// Allunga/accorcia la coda della clip di `delta_end` e sposta le clip
    /// successive sulla traccia della stessa quantità (ripple).
    pub fn ripple_trim(&mut self, track_idx: usize, clip_id: u64, delta_end: f32) -> bool {
        let Some(track) = self.tracks.get_mut(track_idx) else { return false };
        let Some(pos) = track.clips.iter().position(|c| c.id == clip_id)
        else { return false };
        let old_end = track.clips[pos].end();
        if track.clips[pos].duration + delta_end <= EPS {
            return false;
        }
        track.clips[pos].duration += delta_end;
        for (i, clip) in track.clips.iter_mut().enumerate() {
            if i != pos && clip.start >= old_end - EPS {
                clip.start = (clip.start + delta_end).max(0.0);
            }
        }
        for transition in track.transitions.iter_mut() {
            if transition.at >= old_end - EPS {
                transition.at = (transition.at + delta_end).max(0.0);
            }
        }
        track.sort_clips();
        true
    }

    /// Roll edit: sposta il taglio fra due clip adiacenti a `new_cut`
    /// (coda della sinistra e testa della destra si compensano).
    pub fn roll_edit(&mut self, track_idx: usize, left_id: u64, right_id: u64,
                     new_cut: f32) -> bool {
        let Some(track) = self.tracks.get_mut(track_idx) else { return false };
        let Some(left_pos) = track.clips.iter().position(|c| c.id == left_id)
        else { return false };
        let Some(right_pos) = track.clips.iter().position(|c| c.id == right_id)
        else { return false };
        if left_pos == right_pos {
            return false;
        }
        let (left_start, right_start, right_end) = (
            track.clips[left_pos].start,
            track.clips[right_pos].start,
            track.clips[right_pos].end(),
        );
        if new_cut <= left_start + EPS || new_cut >= right_end - EPS {
            return false;
        }
        let delta = new_cut - right_start;
        track.clips[left_pos].duration = new_cut - left_start;
        {
            let right = &mut track.clips[right_pos];
            if !right.speed_prop.has_keys() {
                right.source_in = (right.source_in + delta * right.speed).max(0.0);
            } else {
                right.source_in = right.source_time_at(new_cut).max(0.0);
            }
            shift_clip_keys(right, -delta);
            right.start = new_cut;
            right.duration = right_end - new_cut;
        }
        track.sort_clips();
        true
    }

    /// Slip: sposta la finestra sorgente senza muovere la clip.
    /// `source_in` è clampato a `>= 0`.
    pub fn slip_clip(&mut self, track_idx: usize, clip_id: u64, delta_source: f32) -> bool {
        let Some(track) = self.tracks.get_mut(track_idx) else { return false };
        let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id)
        else { return false };
        clip.source_in = (clip.source_in + delta_source).max(0.0);
        true
    }

    /// Slide: muove la clip di `delta`; la vicina precedente si allunga/
    /// accorcia in coda e la successiva si sposta compensando in testa.
    /// Fallisce senza modifiche se una vicina diventerebbe troppo corta
    /// o la clip andrebbe prima di 0 (in quel caso delta è clampato).
    pub fn slide_clip(&mut self, track_idx: usize, clip_id: u64, delta: f32) -> bool {
        let Some(track) = self.tracks.get_mut(track_idx) else { return false };
        track.sort_clips();
        let Some(pos) = track.clips.iter().position(|c| c.id == clip_id)
        else { return false };
        let clip_start = track.clips[pos].start;
        let clip_end = track.clips[pos].end();
        let effective = delta.max(-clip_start);
        if effective.abs() <= EPS {
            return effective == delta;
        }
        let prev = (0..pos).rev()
            .find(|&i| track.clips[i].end() <= clip_start + EPS);
        let next = (pos + 1..track.clips.len())
            .find(|&i| track.clips[i].start >= clip_end - EPS);
        if let Some(i) = prev {
            if track.clips[i].duration + effective <= EPS {
                return false;
            }
        }
        if let Some(i) = next {
            if track.clips[i].duration - effective <= EPS {
                return false;
            }
        }
        if let Some(i) = prev {
            track.clips[i].duration += effective;
        }
        if let Some(i) = next {
            let neighbor = &mut track.clips[i];
            if !neighbor.speed_prop.has_keys() {
                neighbor.source_in =
                    (neighbor.source_in + effective * neighbor.speed).max(0.0);
            }
            shift_clip_keys(neighbor, -effective);
            neighbor.start += effective;
            neighbor.duration -= effective;
        }
        track.clips[pos].start += effective;
        track.sort_clips();
        true
    }

    /// Punti di snap: 0, playhead, marker, bordi clip e tagli transizione.
    pub fn snap_points(&self) -> Vec<f32> {
        let mut points = vec![0.0, self.playhead];
        for marker in &self.markers {
            points.push(marker.time);
        }
        for track in &self.tracks {
            for clip in &track.clips {
                points.push(clip.start);
                points.push(clip.end());
            }
            for transition in &track.transitions {
                points.push(transition.at);
            }
        }
        points.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
        points.dedup_by(|a, b| (*a - *b).abs() <= EPS);
        points
    }

    /// Aggancia `t` al punto di snap più vicino entro `threshold`.
    pub fn snap_time(&self, t: f32, threshold: f32) -> f32 {
        self.snap_time_excluding(t, threshold, None)
    }

    fn snap_time_excluding(&self, t: f32, threshold: f32, exclude: Option<u64>) -> f32 {
        let mut best: Option<(f32, f32)> = None; // (distanza, punto)
        let consider = |point: f32, best: &mut Option<(f32, f32)>| {
            let dist = (point - t).abs();
            if dist <= threshold && best.map_or(true, |(d, _)| dist < d) {
                *best = Some((dist, point));
            }
        };
        consider(0.0, &mut best);
        consider(self.playhead, &mut best);
        for marker in &self.markers {
            consider(marker.time, &mut best);
        }
        for track in &self.tracks {
            for clip in &track.clips {
                if Some(clip.id) == exclude {
                    continue;
                }
                consider(clip.start, &mut best);
                consider(clip.end(), &mut best);
            }
            for transition in &track.transitions {
                consider(transition.at, &mut best);
            }
        }
        best.map_or(t, |(_, point)| point)
    }

    /// Muove la clip a `new_start` (clampato a `>= 0`). Con `snap`, aggancia
    /// il bordo iniziale o finale più vicino a playhead/marker/bordi altrui
    /// entro `threshold`. Restituisce lo start effettivo (se la clip non
    /// esiste, restituisce `new_start` senza modifiche).
    pub fn move_clip(&mut self, track_idx: usize, clip_id: u64, new_start: f32,
                     snap: bool, threshold: f32) -> f32 {
        let duration = match self.tracks.get(track_idx)
            .and_then(|t| t.clips.iter().find(|c| c.id == clip_id))
        {
            Some(clip) => clip.duration,
            None => return new_start,
        };
        let mut target = new_start.max(0.0);
        if snap && threshold > 0.0 {
            let snapped_start =
                self.snap_time_excluding(target, threshold, Some(clip_id));
            let snapped_end =
                self.snap_time_excluding(target + duration, threshold, Some(clip_id))
                    - duration;
            let dist_start = (snapped_start - target).abs();
            let dist_end = (snapped_end - target).abs();
            target = if dist_end < dist_start && snapped_end >= 0.0 {
                snapped_end
            } else {
                snapped_start
            };
            target = target.max(0.0);
        }
        if let Some(track) = self.tracks.get_mut(track_idx) {
            if let Some(clip) = track.clips.iter_mut().find(|c| c.id == clip_id) {
                clip.start = target;
            }
            track.sort_clips();
        }
        target
    }

    /// Linka due clip in entrambe le direzioni (sciogliendo link precedenti).
    pub fn link_clips(&mut self, a: u64, b: u64) -> bool {
        if a == b || self.find_clip(a).is_none() || self.find_clip(b).is_none() {
            return false;
        }
        self.unlink(a);
        self.unlink(b);
        if let Some((_, clip)) = self.find_clip_mut(a) {
            clip.linked = Some(b);
        }
        if let Some((_, clip)) = self.find_clip_mut(b) {
            clip.linked = Some(a);
        }
        true
    }

    /// Scioglie il link della clip e della sua partner.
    pub fn unlink(&mut self, clip_id: u64) -> bool {
        let partner = match self.find_clip(clip_id) {
            Some((_, clip)) => clip.linked,
            None => return false,
        };
        if let Some((_, clip)) = self.find_clip_mut(clip_id) {
            clip.linked = None;
        }
        if let Some(partner) = partner {
            if let Some((_, other)) = self.find_clip_mut(partner) {
                if other.linked == Some(clip_id) {
                    other.linked = None;
                }
            }
        }
        true
    }

    pub fn copy_properties(&self, src_id: u64) -> Option<ClipProperties> {
        self.find_clip(src_id).map(|(_, clip)| ClipProperties::from_clip(clip))
    }

    pub fn paste_properties(&mut self, dst_id: u64, props: &ClipProperties) -> bool {
        match self.find_clip_mut(dst_id) {
            Some((_, clip)) => {
                props.apply_to(clip);
                true
            }
            None => false,
        }
    }

    /// Raggruppa le clip indicate (sulla stessa traccia) in una `Compound`:
    /// le figlie sono ri-basate a 0 rispetto all'inizio della compound.
    /// Le transizioni sulla traccia restano dove sono (anche quelle interne
    /// all'intervallo: chi chiama può rimuoverle). Restituisce il nuovo id.
    pub fn compound_clips(&mut self, track_idx: usize, ids: &[u64],
                          name: &str) -> Option<u64> {
        if ids.is_empty() {
            return None;
        }
        let new_id = self.next_id();
        let track = self.tracks.get_mut(track_idx)?;
        let mut children: Vec<Clip> = Vec::new();
        let mut remaining: Vec<Clip> = Vec::new();
        for clip in track.clips.drain(..) {
            if ids.contains(&clip.id) {
                children.push(clip);
            } else {
                remaining.push(clip);
            }
        }
        if children.len() != ids.len() {
            // Id mancanti: ripristina tutto senza modifiche.
            remaining.extend(children);
            track.clips = remaining;
            track.sort_clips();
            return None;
        }
        let start = children.iter().map(|c| c.start).fold(f32::MAX, f32::min);
        let end = children.iter().map(|c| c.end()).fold(0.0f32, f32::max);
        for child in children.iter_mut() {
            child.start -= start;
            child.linked = None;
        }
        children.sort_by(|a, b| a.start.partial_cmp(&b.start)
            .unwrap_or(core::cmp::Ordering::Equal));
        let mut compound = Clip::new(new_id, name, ClipKind::Compound,
                                     start, (end - start).max(EPS));
        compound.children = children;
        track.clips = remaining;
        track.clips.push(compound);
        track.sort_clips();
        Some(new_id)
    }

    /// Clip attive a `t`: clip abilitate che contengono `t`, su tracce non
    /// mute; se almeno una traccia è in solo, contano solo quelle in solo
    /// (regola applicata a tutti i tipi di traccia, audio e video).
    /// Ordine: indice traccia crescente, poi inizio clip.
    pub fn active_clips_at(&self, t: f32) -> Vec<(usize, &Clip)> {
        let any_solo = self.tracks.iter().any(|track| track.solo);
        let mut out = Vec::new();
        for (idx, track) in self.tracks.iter().enumerate() {
            if track.muted || (any_solo && !track.solo) {
                continue;
            }
            let mut active: Vec<&Clip> = track.clips.iter()
                .filter(|c| c.enabled && c.contains(t))
                .collect();
            active.sort_by(|a, b| a.start.partial_cmp(&b.start)
                .unwrap_or(core::cmp::Ordering::Equal));
            for clip in active {
                out.push((idx, clip));
            }
        }
        out
    }

    pub fn add_marker(&mut self, time: f32, name: &str) {
        self.markers.push(Marker::new(time, name));
    }

    pub fn add_marker_full(&mut self, marker: Marker) {
        self.markers.push(marker);
    }

    /// Marker ordinati per tempo (copia).
    pub fn markers_sorted(&self) -> Vec<Marker> {
        let mut markers = self.markers.clone();
        markers.sort_by(|a, b| a.time.partial_cmp(&b.time)
            .unwrap_or(core::cmp::Ordering::Equal));
        markers
    }

    /// Problemi strutturali in linguaggio leggibile; vuoto = timeline sana.
    pub fn validate(&self) -> Vec<String> {
        let mut problems = Vec::new();
        if self.width == 0 || self.height == 0 {
            problems.push(format!("risoluzione non valida {}x{}",
                                  self.width, self.height));
        }
        if self.fps.num <= 0 || self.fps.den <= 0 {
            problems.push(format!("fps non valido {}/{}",
                                  self.fps.num, self.fps.den));
        }
        let duration = self.duration();
        let mut seen_ids: Vec<u64> = Vec::new();
        for track in &self.tracks {
            let mut sorted: Vec<&Clip> = track.clips.iter().collect();
            sorted.sort_by(|a, b| a.start.partial_cmp(&b.start)
                .unwrap_or(core::cmp::Ordering::Equal));
            for (i, clip) in sorted.iter().enumerate() {
                if clip.duration <= 0.0 {
                    problems.push(format!(
                        "clip '{}' (id {}) su '{}': durata non positiva {}",
                        clip.name, clip.id, track.name, clip.duration));
                }
                if clip.start < 0.0 {
                    problems.push(format!(
                        "clip '{}' (id {}) su '{}': inizio negativo {}",
                        clip.name, clip.id, track.name, clip.start));
                }
                if clip.source_in < 0.0 {
                    problems.push(format!(
                        "clip '{}' (id {}): source_in negativo {}",
                        clip.name, clip.id, clip.source_in));
                }
                if clip.speed < 0.0 {
                    problems.push(format!(
                        "clip '{}' (id {}): velocità negativa {}",
                        clip.name, clip.id, clip.speed));
                }
                if seen_ids.contains(&clip.id) {
                    problems.push(format!("id clip duplicato {}", clip.id));
                }
                seen_ids.push(clip.id);
                if let Some(linked) = clip.linked {
                    if self.find_clip(linked).is_none() {
                        problems.push(format!(
                            "clip '{}' (id {}): link a id inesistente {}",
                            clip.name, clip.id, linked));
                    }
                }
                for child in &clip.children {
                    if child.start < -EPS || child.end() > clip.duration + EPS {
                        problems.push(format!(
                            "figlia '{}' fuori dalla compound '{}'",
                            child.name, clip.name));
                    }
                }
                if i + 1 < sorted.len() {
                    let next = sorted[i + 1];
                    if next.start < clip.end() - EPS {
                        problems.push(format!(
                            "overlap su '{}': '{}' finisce a {:.3} ma '{}' inizia a {:.3}",
                            track.name, clip.name, clip.end(),
                            next.name, next.start));
                    }
                }
            }
            for transition in &track.transitions {
                if transition.duration <= 0.0 {
                    problems.push(format!(
                        "transizione id {} su '{}': durata non positiva",
                        transition.id, track.name));
                }
                let (win_start, win_end) = transition.window();
                if win_start < -EPS || (duration > 0.0 && win_end > duration + EPS) {
                    problems.push(format!(
                        "transizione id {} su '{}': finestra [{:.3}, {:.3}] fuori dalla timeline",
                        transition.id, track.name, win_start, win_end));
                }
            }
        }
        for marker in &self.markers {
            if marker.time < 0.0 || (duration > 0.0 && marker.time > duration + EPS) {
                problems.push(format!(
                    "marker '{}' a {:.3}s fuori dalla timeline",
                    marker.name, marker.time));
            }
        }
        problems
    }
}

// ----------------------------------------------------------------- history

/// Undo/redo illimitato a snapshot completi della timeline.
///
/// Uso: prima di una modifica chiama `push(timeline.clone(), "etichetta")`
/// con lo stato **precedente**; `undo(current)` restituisce lo stato
/// precedente e parcheggia `current` nel redo; `redo(current)` è l'inverso.
/// Una nuova `push` azzera il redo.
#[derive(Clone, Debug, Default)]
pub struct History {
    undo_stack: Vec<(String, Timeline)>,
    redo_stack: Vec<(String, Timeline)>,
}

impl History {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, state: Timeline, label: &str) {
        self.undo_stack.push((label.to_owned(), state));
        self.redo_stack.clear();
    }

    pub fn undo(&mut self, current: Timeline) -> Option<Timeline> {
        let (label, previous) = self.undo_stack.pop()?;
        self.redo_stack.push((label, current));
        Some(previous)
    }

    pub fn redo(&mut self, current: Timeline) -> Option<Timeline> {
        let (label, next) = self.redo_stack.pop()?;
        self.undo_stack.push((label, current));
        Some(next)
    }

    pub fn can_undo(&self) -> bool { !self.undo_stack.is_empty() }
    pub fn can_redo(&self) -> bool { !self.redo_stack.is_empty() }
    pub fn undo_len(&self) -> usize { self.undo_stack.len() }
    pub fn redo_len(&self) -> usize { self.redo_stack.len() }

    /// Etichette degli stati annullabili, dal più vecchio al più recente.
    pub fn labels(&self) -> Vec<String> {
        self.undo_stack.iter().map(|(label, _)| label.clone()).collect()
    }

    /// Salta allo stato `index` di [`History::labels`] (0 = più vecchio).
    /// Gli stati successivi e `current` finiscono nel redo in ordine, così
    /// `redo` ripercorre la sequenza in avanti.
    pub fn jump(&mut self, current: Timeline, index: usize) -> Option<Timeline> {
        if index >= self.undo_stack.len() {
            return None;
        }
        let drained: Vec<(String, Timeline)> =
            self.undo_stack.drain(index..).collect();
        let mut iter = drained.into_iter();
        let (_label, target) = iter.next()?;
        let future: Vec<(String, Timeline)> = iter.collect();
        // Fondo redo = current, cima = primo stato dopo il target.
        self.redo_stack.clear();
        self.redo_stack.push(("corrente".to_owned(), current));
        for entry in future.into_iter().rev() {
            self.redo_stack.push(entry);
        }
        Some(target)
    }

    pub fn clear(&mut self) {
        self.undo_stack.clear();
        self.redo_stack.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32) -> bool { (a - b).abs() < 1e-3 }

    fn timeline_with_clips() -> (Timeline, usize, Vec<u64>) {
        let mut tl = Timeline::new("test", fps_25(), 1920, 1080);
        let v = tl.add_track(TrackKind::Video, "V1");
        let mut ids = Vec::new();
        for (i, start) in [0.0f32, 4.0, 8.0].iter().enumerate() {
            let mut clip = Clip::new(0, &format!("clip{i}"), ClipKind::Media,
                                     *start, 4.0);
            clip.source_in = *start * 2.0;
            ids.push(tl.add_clip(v, clip));
        }
        (tl, v, ids)
    }

    #[test]
    fn rational_normalize_and_presets() {
        assert_eq!(Rational::new(50, 2), Rational::FPS_25);
        assert_eq!(Rational::new(-30, -1), Rational::FPS_30);
        assert_eq!(Rational::new(24, 0).den, 1);
        assert!(close(fps_2997().fps_f32(), 29.97));
        assert_eq!(Rational::from_fps_approx(29.97), Rational::FPS_2997);
        assert_eq!(Rational::from_fps_approx(25.0), Rational::FPS_25);
        assert_eq!(fps_25().seconds_to_frames(2.0), 50);
        assert!(close(fps_25().frames_to_seconds(50), 2.0));
        assert_eq!(fps_2997().nominal_fps(), 30);
    }

    #[test]
    fn timecode_plain_and_drop_frame() {
        assert_eq!(fps_25().timecode(0, false), "00:00:00:00");
        assert_eq!(fps_25().timecode(25 * 3661 + 12, false), "01:01:01:12");
        // Drop-frame 29.97: il frame 1800 si chiama 00:01:00;02.
        assert_eq!(fps_2997().timecode(1800, true), "00:01:00;02");
        assert_eq!(fps_2997().timecode(17982, true), "00:10:00;00");
        assert_eq!(fps_2997().timecode(1800, false), "00:01:00:00");
        // Drop ignorato su rate non supportati.
        assert_eq!(fps_25().timecode(25 * 60, true), "00:01:00:00");
        // 59.94: drop di 4.
        let fps5994 = Rational::new(60000, 1001);
        assert_eq!(fps5994.timecode(3600, true), "00:01:00;04");
    }

    #[test]
    fn timecode_parse_round_trip() {
        for frame in [0i64, 1, 1799, 1800, 17981, 17982, 107892, 100000] {
            let text = fps_2997().timecode(frame, true);
            assert_eq!(fps_2997().parse_timecode(&text), Some(frame), "{text}");
        }
        for frame in [0i64, 24, 25, 90061] {
            let text = fps_25().timecode(frame, false);
            assert_eq!(fps_25().parse_timecode(&text), Some(frame), "{text}");
        }
        assert_eq!(fps_25().parse_timecode("00:00:01:25"), None, "ff >= fps");
        assert_eq!(fps_25().parse_timecode("1:2:3"), None);
        assert_eq!(fps_25().parse_timecode("aa:00:00:00"), None);
    }

    #[test]
    fn clip_defaults_source_time_and_speed() {
        let mut clip = Clip::new(1, "a", ClipKind::Media, 2.0, 4.0);
        assert_eq!(clip.opacity.default, 1.0);
        assert_eq!(clip.scale.default, 1.0);
        assert!(clip.contains(2.0) && clip.contains(5.99) && !clip.contains(6.0));
        clip.source_in = 10.0;
        clip.speed = 2.0;
        assert!(close(clip.source_time_at(4.0), 14.0));
        clip.set_speed_preserving_source(0.5);
        assert!(close(clip.duration, 16.0), "span sorgente 8s a 0.5x");
        clip.set_speed_preserving_source(1000.0);
        assert_eq!(clip.speed, 100.0, "clamp velocità");
        clip.freeze_frame(7.5);
        assert_eq!(clip.source_time_at(3.0), 7.5);
        assert_eq!(clip.source_time_at(5.0), 7.5);
    }

    #[test]
    fn speed_ramp_integrates() {
        let mut clip = Clip::new(1, "rampa", ClipKind::Media, 0.0, 4.0);
        clip.source_in = 100.0;
        // Velocità lineare 0 -> 2 in 4s: integrale a t=4 è 4s di sorgente.
        clip.speed_prop.set_key(0.0, 0.0, Interp::Linear);
        clip.speed_prop.set_key(4.0, 2.0, Interp::Linear);
        assert!(close(clip.source_time_at(0.0), 100.0));
        assert!((clip.source_time_at(2.0) - 101.0).abs() < 0.05,
                "integrale 0..2 di t/2 = 1: {}", clip.source_time_at(2.0));
        assert!((clip.source_time_at(4.0) - 104.0).abs() < 0.05);
        // Freeze dentro la rampa: velocità 0 costante.
        clip.speed_prop.clear();
        clip.speed_prop.set_key(0.0, 0.0, Interp::Hold);
        clip.speed_prop.set_key(4.0, 0.0, Interp::Linear);
        assert!(close(clip.source_time_at(3.0), 100.0));
    }

    #[test]
    fn split_clip_rebases_source_and_keys() {
        let (mut tl, v, ids) = timeline_with_clips();
        {
            let (_, clip) = tl.find_clip_mut(ids[1]).unwrap();
            clip.speed = 2.0;
            clip.opacity.set_key(0.0, 0.0, Interp::Linear);
            clip.opacity.set_key(4.0, 1.0, Interp::Linear);
        }
        // clip1: start 4, durata 4, source_in 8, speed 2. Taglio a 6.
        let right_id = tl.split_clip(v, ids[1], 6.0).unwrap();
        let (_, left) = tl.find_clip(ids[1]).unwrap();
        assert!(close(left.duration, 2.0));
        assert!(close(left.opacity.value_at(2.0), 0.5), "chiusura al taglio");
        let (_, right) = tl.find_clip(right_id).unwrap();
        assert!(close(right.start, 6.0) && close(right.duration, 2.0));
        assert!(close(right.source_in, 12.0), "8 + 2s*2x");
        assert!(close(right.opacity.value_at(0.0), 0.5));
        assert!(close(right.opacity.value_at(2.0), 1.0));
        assert_eq!(tl.tracks[v].clips.len(), 4);
        assert!(tl.split_clip(v, ids[0], 0.0).is_none(), "taglio sul bordo");
        assert!(tl.split_clip(v, ids[0], 99.0).is_none());
    }

    #[test]
    fn trim_slip_and_roll() {
        let (mut tl, v, ids) = timeline_with_clips();
        // Trim testa clip1 da 4 a 5 (source_in 8 -> 9 a speed 1).
        assert!(tl.trim_clip(v, ids[1], 5.0, 3.0));
        let (_, clip) = tl.find_clip(ids[1]).unwrap();
        assert!(close(clip.source_in, 9.0) && close(clip.end(), 8.0));
        assert!(!tl.trim_clip(v, ids[1], -1.0, 3.0));
        assert!(!tl.trim_clip(v, ids[1], 5.0, 0.0));
        // Slip: solo sorgente.
        assert!(tl.slip_clip(v, ids[1], 2.5));
        assert!(close(tl.find_clip(ids[1]).unwrap().1.source_in, 11.5));
        assert!(tl.slip_clip(v, ids[1], -100.0));
        assert_eq!(tl.find_clip(ids[1]).unwrap().1.source_in, 0.0);
        // Roll fra clip0 (0..4) e clip1 (5..8): taglio a 4.5.
        assert!(tl.roll_edit(v, ids[0], ids[1], 4.5));
        assert!(close(tl.find_clip(ids[0]).unwrap().1.end(), 4.5));
        let (_, right) = tl.find_clip(ids[1]).unwrap();
        assert!(close(right.start, 4.5) && close(right.end(), 8.0));
        assert!(!tl.roll_edit(v, ids[0], ids[1], 99.0));
    }

    #[test]
    fn ripple_delete_and_trim_close_gaps() {
        let (mut tl, v, ids) = timeline_with_clips();
        assert!(tl.ripple_delete(v, ids[0]));
        assert!(close(tl.find_clip(ids[1]).unwrap().1.start, 0.0));
        assert!(close(tl.find_clip(ids[2]).unwrap().1.start, 4.0));
        assert!(close(tl.duration(), 8.0));
        // Ripple trim: accorcia la prima di 1s, la seconda arretra.
        assert!(tl.ripple_trim(v, ids[1], -1.0));
        assert!(close(tl.find_clip(ids[1]).unwrap().1.duration, 3.0));
        assert!(close(tl.find_clip(ids[2]).unwrap().1.start, 3.0));
        assert!(!tl.ripple_trim(v, ids[1], -99.0));
        assert!(!tl.ripple_delete(v, 9999));
    }

    #[test]
    fn slide_moves_neighbors() {
        let (mut tl, v, ids) = timeline_with_clips();
        assert!(tl.slide_clip(v, ids[1], 1.0));
        assert!(close(tl.find_clip(ids[0]).unwrap().1.duration, 5.0));
        let (_, mid) = tl.find_clip(ids[1]).unwrap();
        assert!(close(mid.start, 5.0) && close(mid.duration, 4.0));
        let (_, last) = tl.find_clip(ids[2]).unwrap();
        assert!(close(last.start, 9.0) && close(last.duration, 3.0));
        // Slide eccessivo: la vicina destra morirebbe, nessuna modifica.
        assert!(!tl.slide_clip(v, ids[1], 10.0));
        assert!(close(tl.find_clip(ids[1]).unwrap().1.start, 5.0));
    }

    #[test]
    fn move_clip_snapping() {
        let (mut tl, v, ids) = timeline_with_clips();
        tl.playhead = 6.0;
        tl.add_marker(10.0, "segno");
        // Bordo iniziale vicino alla playhead: aggancia a 6.
        let start = tl.move_clip(v, ids[2], 6.08, true, 0.15);
        assert!(close(start, 6.0), "snap playhead: {start}");
        // Bordo finale vicino al marker 10: start = 10 - durata 4 = 6.
        let start = tl.move_clip(v, ids[2], 5.93, true, 0.15);
        assert!(close(start, 6.0), "snap bordo finale: {start}");
        // Senza snap o lontano dai punti: posizione libera.
        assert!(close(tl.move_clip(v, ids[2], 6.08, false, 0.15), 6.08));
        assert!(close(tl.move_clip(v, ids[2], 20.0, true, 0.15), 20.0));
        assert!(close(tl.snap_time(10.05, 0.1), 10.0));
        assert!(tl.snap_points().contains(&6.0));
    }

    #[test]
    fn link_unlink_and_remove_cleans_partner() {
        let (mut tl, _v, ids) = timeline_with_clips();
        let a = tl.add_track(TrackKind::Audio, "A1");
        let audio = tl.add_clip(a, Clip::new(0, "voce", ClipKind::Media, 4.0, 4.0));
        assert!(tl.link_clips(ids[1], audio));
        assert_eq!(tl.find_clip(ids[1]).unwrap().1.linked, Some(audio));
        assert_eq!(tl.find_clip(audio).unwrap().1.linked, Some(ids[1]));
        assert!(!tl.link_clips(ids[1], ids[1]));
        let removed = tl.remove_clip(audio).unwrap();
        assert_eq!(removed.name, "voce");
        assert_eq!(tl.find_clip(ids[1]).unwrap().1.linked, None);
    }

    #[test]
    fn copy_paste_properties_and_compound() {
        let (mut tl, v, ids) = timeline_with_clips();
        {
            let (_, clip) = tl.find_clip_mut(ids[0]).unwrap();
            clip.opacity.set_key(0.0, 0.0, Interp::EaseOut);
            clip.opacity.set_key(0.5, 1.0, Interp::Linear);
            clip.blend = "screen".to_owned();
            clip.effects.push(EffectSpec::new("bloom", 0.8));
        }
        let props = tl.copy_properties(ids[0]).unwrap();
        assert!(tl.paste_properties(ids[2], &props));
        let (_, dst) = tl.find_clip(ids[2]).unwrap();
        assert_eq!(dst.blend, "screen");
        assert_eq!(dst.effects.len(), 1);
        assert!(close(dst.opacity.value_at(0.25),
                      tl.find_clip(ids[0]).unwrap().1.opacity.value_at(0.25)));
        assert!(close(dst.start, 8.0), "tempi non copiati");

        let compound = tl.compound_clips(v, &[ids[0], ids[1]], "gruppo").unwrap();
        let (_, comp) = tl.find_clip(compound).unwrap();
        assert_eq!(comp.kind, ClipKind::Compound);
        assert!(close(comp.start, 0.0) && close(comp.duration, 8.0));
        assert_eq!(comp.children.len(), 2);
        assert!(close(comp.children[1].start, 4.0), "figlie ri-basate");
        // find dentro la compound.
        assert!(tl.find_clip(ids[1]).is_some());
        assert!(tl.compound_clips(v, &[424242], "x").is_none());
        assert_eq!(tl.tracks[v].clips.len(), 2, "ripristino dopo errore");
    }

    #[test]
    fn active_clips_mute_solo_enabled() {
        let (mut tl, v, ids) = timeline_with_clips();
        let a = tl.add_track(TrackKind::Audio, "A1");
        let audio = tl.add_clip(a, Clip::new(0, "musica", ClipKind::Media, 0.0, 12.0));
        let active = tl.active_clips_at(5.0);
        assert_eq!(active.len(), 2);
        assert_eq!(active[0].1.id, ids[1]);
        assert_eq!(active[1].1.id, audio);
        tl.tracks[a].muted = true;
        assert_eq!(tl.active_clips_at(5.0).len(), 1);
        tl.tracks[a].muted = false;
        tl.tracks[a].solo = true;
        let solo = tl.active_clips_at(5.0);
        assert_eq!(solo.len(), 1);
        assert_eq!(solo[0].0, a);
        tl.tracks[a].solo = false;
        tl.find_clip_mut(ids[1]).unwrap().1.enabled = false;
        assert!(tl.active_clips_at(5.0).iter().all(|(_, c)| c.id != ids[1]));
        assert_eq!(tl.tracks[v].clip_at(5.0).unwrap().id, ids[1]);
    }

    #[test]
    fn validate_reports_problems() {
        let (mut tl, v, ids) = timeline_with_clips();
        assert!(tl.validate().is_empty(), "{:?}", tl.validate());
        tl.move_clip(v, ids[1], 3.0, false, 0.0); // overlap con clip0
        tl.tracks[v].transitions.push(
            Transition::new(900, TransitionKind::Wipe, 100.0, 1.0));
        tl.add_marker(999.0, "fuori");
        let problems = tl.validate();
        assert!(problems.iter().any(|p| p.contains("overlap")), "{problems:?}");
        assert!(problems.iter().any(|p| p.contains("transizione")), "{problems:?}");
        assert!(problems.iter().any(|p| p.contains("marker")), "{problems:?}");
    }

    #[test]
    fn transition_progress_window() {
        let tr = Transition::new(1, TransitionKind::CrossDissolve, 4.0, 1.0);
        assert_eq!(tr.window(), (3.5, 4.5));
        assert_eq!(tr.progress_at(3.4), None);
        assert!(close(tr.progress_at(3.5).unwrap(), 0.0));
        assert!(close(tr.progress_at(4.0).unwrap(), 0.5));
        assert!(close(tr.progress_at(4.5).unwrap(), 1.0));
        assert_eq!(tr.progress_at(4.6), None);
        assert_eq!(TransitionKind::from_str("SMPTE_Dissolve"),
                   Some(TransitionKind::CrossDissolve));
        assert_eq!(TrackKind::from_str("Audio"), Some(TrackKind::Audio));
        assert_eq!(ClipKind::from_str("compound"), Some(ClipKind::Compound));
    }

    #[test]
    fn history_undo_redo_jump() {
        let (mut tl, v, ids) = timeline_with_clips();
        let mut history = History::new();
        assert!(!history.can_undo());
        history.push(tl.clone(), "prima del taglio");
        tl.split_clip(v, ids[0], 2.0);
        history.push(tl.clone(), "dopo il taglio");
        tl.ripple_delete(v, ids[1]);
        assert_eq!(history.labels(),
                   vec!["prima del taglio".to_owned(), "dopo il taglio".to_owned()]);
        let undone = history.undo(tl).unwrap();
        assert_eq!(undone.tracks[v].clips.len(), 4);
        assert!(history.can_redo());
        let redone = history.redo(undone).unwrap();
        assert_eq!(redone.tracks[v].clips.len(), 3);
        // Jump al più vecchio, poi redo ripercorre in avanti.
        let jumped = history.jump(redone, 0).unwrap();
        assert_eq!(jumped.tracks[v].clips.len(), 3);
        assert!(close(jumped.duration(), 12.0));
        let forward = history.redo(jumped).unwrap();
        assert_eq!(forward.tracks[v].clips.len(), 4);
        // Nuova push azzera il redo.
        history.push(forward.clone(), "nuova modifica");
        assert!(!history.can_redo());
        assert!(history.jump(forward, 99).is_none());
    }
}
