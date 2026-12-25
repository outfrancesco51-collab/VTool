//! Keyframe e proprietà animabili (implementazione originale MIT).
//!
//! Ogni parametro di clip (opacità, posizione, scala, rotazione, gain, pan,
//! velocità) è un [`AnimProp`]: valore di default + keyframe ordinati.
//! L'interpolazione di un segmento è decisa dal keyframe di sinistra.
//!
//! Bezier: maniglie normalizzate rispetto al segmento. Per il segmento
//! `A -> B`, i punti di controllo della cubica sono
//! `P0=(0,0)`, `P1=A.out_handle`, `P2=(1,1)+B.in_handle`, `P3=(1,1)` in
//! coordinate (frazione di tempo, frazione di delta valore). Le maniglie di
//! default `(1/3,1/3)` / `(-1/3,-1/3)` danno la diagonale (lineare).
//! `x(u)=t` è risolta numericamente (Newton con fallback bisezione).
//! Nota: se `A.value == B.value` il delta è zero e il segmento resta piatto
//! (le maniglie sono relative al delta), come negli editor classici.

use alloc::borrow::ToOwned;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Tolleranza temporale (secondi) per identificare "lo stesso" keyframe.
pub const KEY_EPS: f32 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Interp {
    Hold,
    Linear,
    Bezier,
    EaseIn,
    EaseOut,
    EaseInOut,
}

impl Interp {
    pub fn as_str(&self) -> &'static str {
        match self {
            Interp::Hold => "hold",
            Interp::Linear => "linear",
            Interp::Bezier => "bezier",
            Interp::EaseIn => "ease_in",
            Interp::EaseOut => "ease_out",
            Interp::EaseInOut => "ease_in_out",
        }
    }

    /// Parsing tollerante: maiuscole/minuscole e varianti con `-`/spazi.
    pub fn from_str(text: &str) -> Option<Interp> {
        let mut norm = String::new();
        for ch in text.chars() {
            match ch {
                '-' | ' ' => norm.push('_'),
                c => norm.push(c.to_ascii_lowercase()),
            }
        }
        match norm.as_str() {
            "hold" | "constant" | "step" => Some(Interp::Hold),
            "linear" => Some(Interp::Linear),
            "bezier" | "cubic" | "cubic_bezier" => Some(Interp::Bezier),
            "ease_in" | "easein" => Some(Interp::EaseIn),
            "ease_out" | "easeout" => Some(Interp::EaseOut),
            "ease_in_out" | "easeinout" | "smooth" => Some(Interp::EaseInOut),
            _ => None,
        }
    }

    pub fn all() -> [Interp; 6] {
        [Interp::Hold, Interp::Linear, Interp::Bezier,
         Interp::EaseIn, Interp::EaseOut, Interp::EaseInOut]
    }

    /// Applica l'easing a `t` in `[0,1]` (Bezier qui usa maniglie standard
    /// ease-in-out; per le maniglie del keyframe vedi `AnimProp::value_at`).
    pub fn apply(&self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Interp::Hold => if t >= 1.0 { 1.0 } else { 0.0 },
            Interp::Linear => t,
            Interp::EaseIn => t * t * t,
            Interp::EaseOut => 1.0 - (1.0 - t).powi(3),
            Interp::EaseInOut => ease_in_out(t),
            Interp::Bezier => bezier_y_at_x(t, (0.42, 0.0), (0.58, 1.0)),
        }
    }
}

fn ease_in_out(t: f32) -> f32 {
    if t < 0.5 {
        4.0 * t * t * t
    } else {
        1.0 - (-2.0 * t + 2.0).powi(3) / 2.0
    }
}

/// Cubica di Bezier con P0=(0,0), P3=(1,1): dato x=t trova u con x(u)=t
/// (Newton + bisezione di sicurezza) e restituisce y(u).
fn bezier_y_at_x(t: f32, p1: (f32, f32), p2: (f32, f32)) -> f32 {
    let x1 = p1.0.clamp(0.0, 1.0);
    let x2 = p2.0.clamp(0.0, 1.0);
    let sample = |u: f32, a: f32, b: f32| -> f32 {
        let v = 1.0 - u;
        3.0 * v * v * u * a + 3.0 * v * u * u * b + u * u * u
    };
    let deriv_x = |u: f32| -> f32 {
        let v = 1.0 - u;
        3.0 * v * v * x1 + 6.0 * v * u * (x2 - x1) + 3.0 * u * u * (1.0 - x2)
    };
    let mut u = t.clamp(0.0, 1.0);
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..32 {
        let err = sample(u, x1, x2) - t;
        if err.abs() < 1e-6 {
            break;
        }
        if err > 0.0 { hi = u; } else { lo = u; }
        let d = deriv_x(u);
        let newton = if d.abs() > 1e-6 { u - err / d } else { f32::NAN };
        u = if newton.is_finite() && newton > lo && newton < hi {
            newton
        } else {
            0.5 * (lo + hi)
        };
    }
    sample(u, p1.1, p2.1)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimKey {
    /// Tempo in secondi, locale alla clip (0 = inizio clip).
    pub time: f32,
    pub value: f32,
    /// Interpolazione dal segmento che parte da questo keyframe.
    pub interp: Interp,
    /// Maniglia entrante normalizzata (vedi doc del modulo).
    pub in_handle: (f32, f32),
    /// Maniglia uscente normalizzata (vedi doc del modulo).
    pub out_handle: (f32, f32),
}

impl AnimKey {
    pub fn new(time: f32, value: f32, interp: Interp) -> Self {
        Self {
            time,
            value,
            interp,
            in_handle: (-1.0 / 3.0, -1.0 / 3.0),
            out_handle: (1.0 / 3.0, 1.0 / 3.0),
        }
    }

    pub fn with_handles(mut self, in_handle: (f32, f32), out_handle: (f32, f32)) -> Self {
        self.in_handle = in_handle;
        self.out_handle = out_handle;
        self
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnimProp {
    pub name: String,
    /// Valore usato quando non ci sono keyframe.
    pub default: f32,
    /// Keyframe ordinati per tempo crescente (invariante mantenuto dai metodi).
    pub keys: Vec<AnimKey>,
}

impl AnimProp {
    pub fn new(name: &str, default: f32) -> Self {
        Self { name: name.to_owned(), default, keys: Vec::new() }
    }

    /// Proprietà costante: default = value e un keyframe a t=0, così
    /// `value_at` è `value` ovunque e la UI mostra un keyframe esistente.
    pub fn constant(name: &str, value: f32) -> Self {
        Self {
            name: name.to_owned(),
            default: value,
            keys: vec![AnimKey::new(0.0, value, Interp::Linear)],
        }
    }

    pub fn has_keys(&self) -> bool {
        !self.keys.is_empty()
    }

    pub fn key_times(&self) -> Vec<f32> {
        self.keys.iter().map(|k| k.time).collect()
    }

    pub fn key_at(&self, time: f32) -> Option<&AnimKey> {
        self.keys.iter().find(|k| (k.time - time).abs() <= KEY_EPS)
    }

    /// Inserisce o sostituisce il keyframe a `time` (maniglie esistenti
    /// conservate in caso di sostituzione). Mantiene l'ordinamento.
    pub fn set_key(&mut self, time: f32, value: f32, interp: Interp) {
        if let Some(existing) =
            self.keys.iter_mut().find(|k| (k.time - time).abs() <= KEY_EPS)
        {
            existing.time = time;
            existing.value = value;
            existing.interp = interp;
            return;
        }
        let key = AnimKey::new(time, value, interp);
        let pos = self.keys.iter().position(|k| k.time > time)
            .unwrap_or(self.keys.len());
        self.keys.insert(pos, key);
    }

    /// Come `set_key`, con maniglie Bezier esplicite.
    pub fn set_key_with_handles(&mut self, time: f32, value: f32, interp: Interp,
                                in_handle: (f32, f32), out_handle: (f32, f32)) {
        self.set_key(time, value, interp);
        if let Some(key) =
            self.keys.iter_mut().find(|k| (k.time - time).abs() <= KEY_EPS)
        {
            key.in_handle = in_handle;
            key.out_handle = out_handle;
        }
    }

    pub fn remove_key(&mut self, time: f32) -> bool {
        if let Some(pos) =
            self.keys.iter().position(|k| (k.time - time).abs() <= KEY_EPS)
        {
            self.keys.remove(pos);
            true
        } else {
            false
        }
    }

    /// Sposta un keyframe conservando valore/interpolazione/maniglie.
    /// Se a destinazione esiste già un keyframe, quello spostato lo sostituisce.
    pub fn move_key(&mut self, old_time: f32, new_time: f32) -> bool {
        let Some(pos) =
            self.keys.iter().position(|k| (k.time - old_time).abs() <= KEY_EPS)
        else {
            return false;
        };
        let mut key = self.keys.remove(pos);
        key.time = new_time;
        self.keys.retain(|k| (k.time - new_time).abs() > KEY_EPS);
        let insert = self.keys.iter().position(|k| k.time > new_time)
            .unwrap_or(self.keys.len());
        self.keys.insert(insert, key);
        true
    }

    pub fn clear(&mut self) {
        self.keys.clear();
    }

    /// Valore al tempo locale `t`. Prima del primo keyframe e dopo l'ultimo
    /// il valore resta quello estremo (niente estrapolazione).
    pub fn value_at(&self, t: f32) -> f32 {
        if self.keys.is_empty() {
            return self.default;
        }
        if t <= self.keys[0].time {
            return self.keys[0].value;
        }
        let last = self.keys[self.keys.len() - 1];
        if t >= last.time {
            return last.value;
        }
        for pair in self.keys.windows(2) {
            let (a, b) = (pair[0], pair[1]);
            if t >= a.time && t <= b.time {
                let span = (b.time - a.time).max(1e-9);
                let u = ((t - a.time) / span).clamp(0.0, 1.0);
                let k = match a.interp {
                    Interp::Hold => 0.0,
                    Interp::Linear => u,
                    Interp::EaseIn => u * u * u,
                    Interp::EaseOut => 1.0 - (1.0 - u).powi(3),
                    Interp::EaseInOut => ease_in_out(u),
                    Interp::Bezier => bezier_y_at_x(
                        u,
                        a.out_handle,
                        (1.0 + b.in_handle.0, 1.0 + b.in_handle.1),
                    ),
                };
                return a.value + (b.value - a.value) * k;
            }
        }
        last.value
    }

    /// Derivata numerica (differenza centrale) in unità valore/secondo.
    pub fn derivative_at(&self, t: f32) -> f32 {
        let h = 1e-3;
        (self.value_at(t + h) - self.value_at(t - h)) / (2.0 * h)
    }

    /// Riordina i keyframe (utile dopo modifiche dirette al campo `keys`).
    pub fn sort_keys(&mut self) {
        self.keys.sort_by(|a, b| {
            a.time.partial_cmp(&b.time).unwrap_or(core::cmp::Ordering::Equal)
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, eps: f32) -> bool { (a - b).abs() <= eps }

    #[test]
    fn default_and_constant() {
        let p = AnimProp::new("opacity", 0.75);
        assert!(!p.has_keys());
        assert_eq!(p.value_at(0.0), 0.75);
        assert_eq!(p.value_at(100.0), 0.75);
        let c = AnimProp::constant("scale", 1.5);
        assert!(c.has_keys());
        assert_eq!(c.value_at(-3.0), 1.5);
        assert_eq!(c.value_at(9.0), 1.5);
    }

    #[test]
    fn linear_hold_and_clamping() {
        let mut p = AnimProp::new("x", 0.0);
        p.set_key(1.0, 10.0, Interp::Linear);
        p.set_key(3.0, 30.0, Interp::Hold);
        p.set_key(5.0, 50.0, Interp::Linear);
        assert_eq!(p.value_at(0.0), 10.0, "prima del primo keyframe");
        assert!(close(p.value_at(2.0), 20.0, 1e-5));
        assert_eq!(p.value_at(4.9), 30.0, "hold fino al keyframe dopo");
        assert_eq!(p.value_at(5.0), 50.0);
        assert_eq!(p.value_at(99.0), 50.0, "dopo l'ultimo keyframe");
        assert_eq!(p.key_times(), vec![1.0, 3.0, 5.0]);
    }

    #[test]
    fn easing_shapes() {
        let mk = |interp: Interp| {
            let mut p = AnimProp::new("v", 0.0);
            p.set_key(0.0, 0.0, interp);
            p.set_key(1.0, 1.0, Interp::Linear);
            p
        };
        assert!(mk(Interp::EaseIn).value_at(0.5) < 0.2);
        assert!(mk(Interp::EaseOut).value_at(0.5) > 0.8);
        assert!(close(mk(Interp::EaseInOut).value_at(0.5), 0.5, 1e-5));
        assert!(close(mk(Interp::EaseInOut).value_at(0.25), 0.0625, 1e-5));
        for interp in Interp::all() {
            let p = mk(interp);
            assert!(close(p.value_at(0.0), 0.0, 1e-6), "{interp:?} inizio");
            assert!(close(p.value_at(1.0), 1.0, 1e-6), "{interp:?} fine");
        }
    }

    #[test]
    fn bezier_default_handles_are_linear_custom_handles_bend() {
        let mut p = AnimProp::new("v", 0.0);
        p.set_key(0.0, 0.0, Interp::Bezier);
        p.set_key(2.0, 100.0, Interp::Linear);
        assert!(close(p.value_at(1.0), 50.0, 0.5),
                "maniglie diagonali ~ lineare: {}", p.value_at(1.0));
        // Partenza lentissima, arrivo rapido: out_handle schiacciata in basso.
        p.set_key_with_handles(0.0, 0.0, Interp::Bezier,
                               (-1.0 / 3.0, -1.0 / 3.0), (0.8, 0.0));
        p.set_key_with_handles(2.0, 100.0, Interp::Linear,
                               (-0.05, -0.6), (1.0 / 3.0, 1.0 / 3.0));
        assert!(p.value_at(1.0) < 30.0,
                "bezier lenta a metà: {}", p.value_at(1.0));
        assert!(close(p.value_at(2.0), 100.0, 1e-4));
        // Monotonia su tutto il segmento.
        let mut prev = -1.0;
        for i in 0..=20 {
            let v = p.value_at(i as f32 * 0.1);
            assert!(v >= prev - 1e-4, "non monotona a {i}: {v} < {prev}");
            prev = v;
        }
    }

    #[test]
    fn set_replace_remove_move_clear() {
        let mut p = AnimProp::new("v", 0.0);
        p.set_key(2.0, 20.0, Interp::Linear);
        p.set_key(0.0, 0.0, Interp::Linear);
        p.set_key(1.0, 10.0, Interp::EaseIn);
        assert_eq!(p.key_times(), vec![0.0, 1.0, 2.0], "sempre ordinati");
        p.set_key(1.0, 12.0, Interp::Linear); // sostituisce
        assert_eq!(p.keys.len(), 3);
        assert_eq!(p.key_at(1.0).unwrap().value, 12.0);
        assert!(p.move_key(2.0, 0.5));
        assert_eq!(p.key_times(), vec![0.0, 0.5, 1.0]);
        assert!(!p.move_key(9.0, 0.0));
        assert!(p.remove_key(0.5));
        assert!(!p.remove_key(0.5));
        p.clear();
        assert!(!p.has_keys());
        assert_eq!(p.value_at(1.0), 0.0);
    }

    #[test]
    fn derivative_numeric() {
        let mut p = AnimProp::new("v", 0.0);
        p.set_key(0.0, 0.0, Interp::Linear);
        p.set_key(4.0, 100.0, Interp::Linear);
        assert!(close(p.derivative_at(2.0), 25.0, 0.1));
        let mut hold = AnimProp::new("h", 0.0);
        hold.set_key(0.0, 5.0, Interp::Hold);
        hold.set_key(4.0, 9.0, Interp::Linear);
        assert!(close(hold.derivative_at(2.0), 0.0, 0.01));
        let mut ease = AnimProp::new("e", 0.0);
        ease.set_key(0.0, 0.0, Interp::EaseIn);
        ease.set_key(1.0, 1.0, Interp::Linear);
        assert!(ease.derivative_at(0.95) > ease.derivative_at(0.05) + 1.0);
    }

    #[test]
    fn interp_str_round_trip() {
        for interp in Interp::all() {
            assert_eq!(Interp::from_str(interp.as_str()), Some(interp));
        }
        assert_eq!(Interp::from_str("Ease-In-Out"), Some(Interp::EaseInOut));
        assert_eq!(Interp::from_str("constant"), Some(Interp::Hold));
        assert_eq!(Interp::from_str("rimbalzo"), None);
    }
}
