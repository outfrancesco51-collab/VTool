//! Espressioni originali VTool (MIT), zero dipendenze, core+alloc.
//!
//! Parser ricorsivo proprio in stile After Effects (funzionalità
//! pubblica): numeri, `time`, `value`, `fps`, `pi`, operatori
//! + - * / % ^ (potenza associativa a destra), unario, parentesi e
//! funzioni sin/cos/abs/floor/ceil/round/sqrt/min/max/clamp/linear/
//! ease/wiggle/noise/random/loop_out.
//!
//! Semantica dichiarata:
//! - `wiggle(freq, amp[, seed])` ritorna SOLO l'offset di rumore
//!   smooth in [-amp, amp] (usare `value + wiggle(2, 10)`), rumore
//!   value-noise interpolato smoothstep: deterministico, continuo.
//! - `noise(t)` rumore smooth in [-1,1] al tempo t (seed dal contesto).
//! - `random(seed)` / `random()` deterministico in [0,1), non dipende
//!   dal tempo (stesso seed = stesso valore a ogni frame).
//! - `loop_out(period)` ritorna `time` ri-mappato in [0, period):
//!   da usare dentro linear/ease, es. `linear(loop_out(2),0,2,0,100)`.
//! - `linear(x,a,b,c,d)` / `ease(...)`: rimappa x da [a,b] a [c,d]
//!   con clamp; ease usa smoothstep. Range invertiti supportati.
//! Nessun codice copiato da Venturi (GPL-3.0) o altri progetti.

use alloc::{format, string::String, vec::Vec};
use crate::audio::{cos_full, powf_approx, sin_full};
use crate::{clamp01, lerp, sqrt_approx};

#[derive(Clone, Copy, Debug)]
pub struct ExprContext {
    pub time: f32,
    pub value: f32,
    pub fps: f32,
    pub seed: u64,
}
impl Default for ExprContext {
    fn default() -> Self {
        Self { time: 0.0, value: 0.0, fps: 30.0, seed: 1 }
    }
}

/// Hash deterministico (splitmix64) -> [0,1).
fn hash01(seed: u64, index: i64) -> f32 {
    let mut z = seed ^ (index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 40) as f32 / (1u64 << 24) as f32
}
/// Value noise 1D smooth in [-1,1]: valori hash agli interi,
/// interpolazione smoothstep (derivata nulla ai nodi, continua).
fn value_noise(x: f32, seed: u64) -> f32 {
    let i = x.floor();
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash01(seed, i as i64) * 2.0 - 1.0;
    let b = hash01(seed, i as i64 + 1) * 2.0 - 1.0;
    lerp(a, b, u)
}

struct Parser<'a> {
    chars: Vec<char>,
    pos: usize,
    ctx: &'a ExprContext,
}
impl<'a> Parser<'a> {
    fn peek(&self) -> Option<char> { self.chars.get(self.pos).copied() }
    fn bump(&mut self) -> Option<char> {
        let c = self.peek();
        if c.is_some() { self.pos += 1; }
        c
    }
    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(c) if c.is_whitespace()) {
            self.pos += 1;
        }
    }
    fn expect(&mut self, want: char) -> Result<(), String> {
        self.skip_ws();
        if self.bump() == Some(want) { Ok(()) }
        else { Err(format!("atteso '{want}' a posizione {}", self.pos)) }
    }

    fn parse_expr(&mut self) -> Result<f32, String> {
        let mut v = self.parse_term()?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some('+') => { self.bump(); v += self.parse_term()?; }
                Some('-') => { self.bump(); v -= self.parse_term()?; }
                _ => return Ok(v),
            }
        }
    }
    fn parse_term(&mut self) -> Result<f32, String> {
        let mut v = self.parse_factor()?;
        loop {
            self.skip_ws();
            match self.peek() {
                Some('*') => { self.bump(); v *= self.parse_factor()?; }
                Some('/') => {
                    self.bump();
                    let d = self.parse_factor()?;
                    if d == 0.0 {
                        return Err("divisione per zero".into());
                    }
                    v /= d;
                }
                Some('%') => {
                    self.bump();
                    let d = self.parse_factor()?;
                    if d == 0.0 {
                        return Err("modulo per zero".into());
                    }
                    v %= d;
                }
                _ => return Ok(v),
            }
        }
    }
    fn parse_factor(&mut self) -> Result<f32, String> {
        // potenza associativa a destra, priorità sopra * / %
        let base = self.parse_unary()?;
        self.skip_ws();
        if self.peek() == Some('^') {
            self.bump();
            let exp = self.parse_factor()?;
            if base < 0.0 && exp.fract() != 0.0 {
                return Err("potenza frazionaria di base negativa".into());
            }
            let sign = if base < 0.0 && (exp as i64) % 2 != 0 {
                -1.0
            } else { 1.0 };
            Ok(sign * powf_approx(base.abs(), exp))
        } else {
            Ok(base)
        }
    }
    fn parse_unary(&mut self) -> Result<f32, String> {
        self.skip_ws();
        match self.peek() {
            Some('-') => { self.bump(); Ok(-self.parse_unary()?) }
            Some('+') => { self.bump(); self.parse_unary() }
            _ => self.parse_primary(),
        }
    }
    fn parse_primary(&mut self) -> Result<f32, String> {
        self.skip_ws();
        match self.peek() {
            None => Err("fine espressione inattesa".into()),
            Some('(') => {
                self.bump();
                let v = self.parse_expr()?;
                self.expect(')')?;
                Ok(v)
            }
            Some(c) if c.is_ascii_digit() || c == '.' => self.parse_number(),
            Some(c) if c.is_ascii_alphabetic() || c == '_' => {
                let name = self.parse_ident();
                self.skip_ws();
                if self.peek() == Some('(') {
                    self.bump();
                    let mut args = Vec::new();
                    self.skip_ws();
                    if self.peek() != Some(')') {
                        loop {
                            args.push(self.parse_expr()?);
                            self.skip_ws();
                            if self.peek() == Some(',') {
                                self.bump();
                            } else { break; }
                        }
                    }
                    self.expect(')')?;
                    self.call(&name, &args)
                } else {
                    match name.as_str() {
                        "time" => Ok(self.ctx.time),
                        "value" => Ok(self.ctx.value),
                        "fps" => Ok(self.ctx.fps),
                        "pi" => Ok(core::f32::consts::PI),
                        "e" => Ok(core::f32::consts::E),
                        _ => Err(format!("variabile sconosciuta '{name}'")),
                    }
                }
            }
            Some(c) => Err(format!(
                "carattere inatteso '{c}' a posizione {}", self.pos)),
        }
    }
    fn parse_number(&mut self) -> Result<f32, String> {
        let start = self.pos;
        let mut seen_dot = false;
        while let Some(c) = self.peek() {
            if c.is_ascii_digit() {
                self.bump();
            } else if c == '.' && !seen_dot {
                seen_dot = true;
                self.bump();
            } else if (c == 'e' || c == 'E')
                && self.pos > start {
                // esponente: consuma e/E, segno opzionale, cifre
                self.bump();
                if matches!(self.peek(), Some('+') | Some('-')) {
                    self.bump();
                }
                if !matches!(self.peek(), Some(d) if d.is_ascii_digit()) {
                    return Err("esponente numerico malformato".into());
                }
                while matches!(self.peek(), Some(d) if d.is_ascii_digit()) {
                    self.bump();
                }
                break;
            } else {
                break;
            }
        }
        let text: String = self.chars[start..self.pos].iter().collect();
        text.parse::<f32>()
            .map_err(|_| format!("numero non valido '{text}'"))
    }
    fn parse_ident(&mut self) -> String {
        let start = self.pos;
        while matches!(self.peek(),
                       Some(c) if c.is_ascii_alphanumeric() || c == '_') {
            self.bump();
        }
        self.chars[start..self.pos].iter().collect()
    }
    fn arity(&self, name: &str, args: &[f32],
             allowed: &[usize]) -> Result<(), String> {
        if allowed.contains(&args.len()) { Ok(()) }
        else {
            Err(format!("{name}() vuole {} argomenti, ricevuti {}",
                        allowed.iter().map(|n| {
                            let mut s = String::new();
                            s.push_str(&format!("{n}"));
                            s
                        }).collect::<Vec<_>>().join(" o "),
                        args.len()))
        }
    }
    fn call(&self, name: &str, args: &[f32]) -> Result<f32, String> {
        let ctx = self.ctx;
        let remap = |x: f32, a: f32, b: f32, c: f32, d: f32,
                     smooth: bool| -> Result<f32, String> {
            if (b - a).abs() < 1e-12 {
                return Err("range di ingresso nullo in linear/ease".into());
            }
            let mut t = clamp01((x - a) / (b - a));
            if smooth { t = t * t * (3.0 - 2.0 * t); }
            Ok(lerp(c, d, t))
        };
        match name {
            "sin" => { self.arity(name, args, &[1])?; Ok(sin_full(args[0])) }
            "cos" => { self.arity(name, args, &[1])?; Ok(cos_full(args[0])) }
            "abs" => { self.arity(name, args, &[1])?; Ok(args[0].abs()) }
            "floor" => { self.arity(name, args, &[1])?; Ok(args[0].floor()) }
            "ceil" => { self.arity(name, args, &[1])?; Ok(args[0].ceil()) }
            "round" => { self.arity(name, args, &[1])?; Ok(args[0].round()) }
            "sqrt" => {
                self.arity(name, args, &[1])?;
                if args[0] < 0.0 {
                    Err("sqrt di numero negativo".into())
                } else { Ok(sqrt_approx(args[0])) }
            }
            "min" | "max" => {
                if args.is_empty() {
                    return Err(format!("{name}() vuole almeno 1 argomento"));
                }
                Ok(args.iter().copied().reduce(|a, b| {
                    if name == "min" { a.min(b) } else { a.max(b) }
                }).unwrap())
            }
            "clamp" => {
                self.arity(name, args, &[3])?;
                let (lo, hi) = if args[1] <= args[2] {
                    (args[1], args[2])
                } else { (args[2], args[1]) };
                Ok(args[0].clamp(lo, hi))
            }
            "linear" => {
                self.arity(name, args, &[5])?;
                remap(args[0], args[1], args[2], args[3], args[4], false)
            }
            "ease" => {
                self.arity(name, args, &[5])?;
                remap(args[0], args[1], args[2], args[3], args[4], true)
            }
            "wiggle" => {
                self.arity(name, args, &[2, 3])?;
                let seed = if args.len() == 3 {
                    args[2] as i64 as u64
                } else { ctx.seed };
                Ok(args[1] * value_noise(ctx.time * args[0], seed))
            }
            "noise" => {
                self.arity(name, args, &[1])?;
                Ok(value_noise(args[0], ctx.seed))
            }
            "random" => {
                self.arity(name, args, &[0, 1])?;
                let seed = if args.is_empty() { ctx.seed }
                           else { args[0] as i64 as u64 };
                Ok(hash01(seed, 0x51AB))
            }
            "loop_out" => {
                self.arity(name, args, &[1])?;
                let period = args[0];
                if period <= 0.0 {
                    return Err("loop_out() vuole un periodo > 0".into());
                }
                let t = ctx.time % period;
                Ok(if t < 0.0 { t + period } else { t })
            }
            _ => Err(format!("funzione sconosciuta '{name}()'")),
        }
    }
}

/// Valuta un'espressione nel contesto dato. Errori testuali chiari
/// (sintassi, nomi sconosciuti, arità, divisione per zero).
pub fn eval(expr: &str, ctx: &ExprContext) -> Result<f32, String> {
    if expr.trim().is_empty() {
        return Err("espressione vuota".into());
    }
    let mut parser = Parser {
        chars: expr.chars().collect(), pos: 0, ctx };
    let value = parser.parse_expr()?;
    parser.skip_ws();
    if parser.pos != parser.chars.len() {
        return Err(format!("token inatteso a posizione {} ('{}')",
                           parser.pos,
                           parser.chars[parser.pos]));
    }
    if !value.is_finite() {
        return Err("risultato non finito".into());
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn ctx() -> ExprContext {
        ExprContext { time: 2.5, value: 10.0, fps: 30.0, seed: 7 }
    }
    #[test]
    fn precedence_parens_power_unary() {
        let c = ctx();
        assert_eq!(eval("2+3*4", &c).unwrap(), 14.0);
        assert_eq!(eval("(2+3)*4", &c).unwrap(), 20.0);
        assert_eq!(eval("2^3^2", &c).unwrap(), 512.0); // destra: 2^(3^2)
        assert_eq!(eval("-3+5", &c).unwrap(), 2.0);
        assert_eq!(eval("10%3", &c).unwrap(), 1.0);
        assert_eq!(eval("1.5e2", &c).unwrap(), 150.0);
        assert!((eval("2^-2", &c).unwrap() - 0.25).abs() < 1e-6);
        assert!((eval("(-2)^3", &c).unwrap() + 8.0).abs() < 1e-5);
    }
    #[test]
    fn variables_and_math_functions() {
        let c = ctx();
        assert_eq!(eval("time*2+value", &c).unwrap(), 15.0);
        assert_eq!(eval("fps/2", &c).unwrap(), 15.0);
        assert!(eval("sin(pi/2)", &c).unwrap() > 0.999);
        assert!(eval("cos(0)", &c).unwrap() > 0.999);
        assert_eq!(eval("abs(-4)+floor(1.9)+ceil(1.1)", &c).unwrap(), 7.0);
        assert_eq!(eval("min(3,1,2)+max(3,1,2)", &c).unwrap(), 4.0);
        assert_eq!(eval("clamp(15,0,10)", &c).unwrap(), 10.0);
        assert!((eval("sqrt(144)", &c).unwrap() - 12.0).abs() < 0.01);
    }
    #[test]
    fn linear_ease_loop_out() {
        let c = ctx(); // time 2.5
        assert_eq!(eval("linear(time,0,5,0,100)", &c).unwrap(), 50.0);
        assert_eq!(eval("linear(99,0,5,0,100)", &c).unwrap(), 100.0); // clamp
        assert_eq!(eval("linear(0,0,5,100,0)", &c).unwrap(), 100.0);
        // ease: estremi esatti, centro a metà, più lenta agli estremi
        assert_eq!(eval("ease(0,0,1,0,10)", &c).unwrap(), 0.0);
        assert_eq!(eval("ease(1,0,1,0,10)", &c).unwrap(), 10.0);
        assert!((eval("ease(0.5,0,1,0,10)", &c).unwrap() - 5.0).abs() < 1e-5);
        assert!(eval("ease(0.25,0,1,0,1)", &c).unwrap() < 0.25);
        assert_eq!(eval("loop_out(2)", &c).unwrap(), 0.5);
        assert_eq!(eval("linear(loop_out(2),0,2,0,100)", &c).unwrap(), 25.0);
    }
    #[test]
    fn wiggle_deterministic_bounded_smooth() {
        let mut c = ctx();
        let a = eval("value + wiggle(2, 10)", &c).unwrap();
        let b = eval("value + wiggle(2, 10)", &c).unwrap();
        assert_eq!(a, b); // deterministico
        // limitato e continuo su molti campioni
        let mut prev: Option<f32> = None;
        for i in 0..200 {
            c.time = i as f32 * 0.02;
            let v = eval("wiggle(2, 10)", &c).unwrap();
            assert!(v.abs() <= 10.0, "wiggle fuori range {v}");
            if let Some(p) = prev {
                assert!((v - p).abs() < 2.0,
                        "salto non smooth: {p} -> {v}");
            }
            prev = Some(v);
        }
        // seed esplicito diverso -> traiettoria diversa (quasi certo)
        c.time = 1.234;
        let s1 = eval("wiggle(2,10,1)", &c).unwrap();
        let s2 = eval("wiggle(2,10,2)", &c).unwrap();
        assert!((s1 - s2).abs() > 1e-4);
        // random deterministico in [0,1), indipendente dal tempo
        let r1 = eval("random(42)", &c).unwrap();
        c.time = 99.0;
        assert_eq!(r1, eval("random(42)", &c).unwrap());
        assert!((0.0..1.0).contains(&r1));
        let n = eval("noise(3.7)", &c).unwrap();
        assert!((-1.0..=1.0).contains(&n));
    }
    #[test]
    fn errors_are_clear() {
        let c = ctx();
        for bad in ["", "2+", "(2+3", "foo", "bar(1)", "1/0", "1%0",
                    "clamp(1,2)", "linear(1,0,0,0,1)", "loop_out(0)",
                    "2 3", "sqrt(-1)", "wiggle(1)"] {
            assert!(eval(bad, &c).is_err(), "'{bad}' deve fallire");
        }
        assert!(eval("1/0", &c).unwrap_err().contains("zero"));
        assert!(eval("foo", &c).unwrap_err().contains("foo"));
    }
}
