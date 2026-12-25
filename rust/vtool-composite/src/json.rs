//! JSON minimale originale (MIT), zero dipendenze.
//!
//! Parser completo RFC 8259 (oggetti, array, stringhe con escape `\uXXXX`
//! incluse coppie surrogate, numeri, `true`/`false`/`null`) e serializer
//! compatto/pretty con escape corretti. Gli oggetti conservano l'ordine di
//! inserimento (`Vec` di coppie), utile per OTIO e file progetto leggibili.

use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    /// Valore associato a `key` se `self` è un oggetto (prima occorrenza).
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Obj(pairs) => pairs.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[Json]> {
        match self {
            Json::Arr(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&[(String, Json)]> {
        match self {
            Json::Obj(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    /// Intero se il numero è finito e senza parte frazionaria.
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Num(n) if n.is_finite() && n.fract() == 0.0
                && *n >= i64::MIN as f64 && *n <= i64::MAX as f64 =>
            {
                Some(*n as i64)
            }
            _ => None,
        }
    }

    /// Inserisce/sostituisce una chiave (solo su oggetti; altrimenti no-op).
    pub fn set(&mut self, key: &str, value: Json) {
        if let Json::Obj(pairs) = self {
            if let Some(slot) = pairs.iter_mut().find(|(k, _)| k == key) {
                slot.1 = value;
            } else {
                pairs.push((key.to_owned(), value));
            }
        }
    }
}

/// Helper: oggetto da coppie `(&str, Json)`.
pub fn obj(pairs: Vec<(&str, Json)>) -> Json {
    Json::Obj(pairs.into_iter().map(|(k, v)| (k.to_owned(), v)).collect())
}

/// Helper: stringa JSON.
pub fn s(text: &str) -> Json {
    Json::Str(text.to_owned())
}

/// Helper: numero JSON.
pub fn n(value: f64) -> Json {
    Json::Num(value)
}

/// Helper: booleano JSON.
pub fn b(value: bool) -> Json {
    Json::Bool(value)
}

// ---------------------------------------------------------------- parser

const MAX_DEPTH: usize = 512;

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn err(&self, msg: &str) -> String {
        format!("JSON: {msg} alla posizione {}", self.pos)
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.pos += 1;
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        self.skip_ws();
        if self.peek() == Some(byte) {
            self.pos += 1;
            Ok(())
        } else {
            Err(self.err(&format!("atteso '{}'", byte as char)))
        }
    }

    fn parse_value(&mut self, depth: usize) -> Result<Json, String> {
        if depth > MAX_DEPTH {
            return Err(self.err("annidamento troppo profondo"));
        }
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_object(depth),
            Some(b'[') => self.parse_array(depth),
            Some(b'"') => Ok(Json::Str(self.parse_string()?)),
            Some(b't') => self.parse_literal("true", Json::Bool(true)),
            Some(b'f') => self.parse_literal("false", Json::Bool(false)),
            Some(b'n') => self.parse_literal("null", Json::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            Some(other) => Err(self.err(&format!("carattere inatteso '{}'", other as char))),
            None => Err(self.err("fine input inattesa")),
        }
    }

    fn parse_literal(&mut self, literal: &str, value: Json) -> Result<Json, String> {
        if self.bytes[self.pos..].starts_with(literal.as_bytes()) {
            self.pos += literal.len();
            Ok(value)
        } else {
            Err(self.err(&format!("letterale non valido, atteso {literal}")))
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<Json, String> {
        self.pos += 1; // '{'
        let mut pairs = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(Json::Obj(pairs));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some(b'"') {
                return Err(self.err("attesa chiave stringa in oggetto"));
            }
            let key = self.parse_string()?;
            self.expect(b':')?;
            let value = self.parse_value(depth + 1)?;
            pairs.push((key, value));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(Json::Obj(pairs));
                }
                _ => return Err(self.err("atteso ',' o '}' in oggetto")),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Result<Json, String> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(Json::Arr(items));
        }
        loop {
            items.push(self.parse_value(depth + 1)?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(Json::Arr(items));
                }
                _ => return Err(self.err("atteso ',' o ']' in array")),
            }
        }
    }

    fn parse_hex4(&mut self) -> Result<u32, String> {
        let mut value: u32 = 0;
        for _ in 0..4 {
            let digit = match self.peek() {
                Some(c @ b'0'..=b'9') => (c - b'0') as u32,
                Some(c @ b'a'..=b'f') => (c - b'a' + 10) as u32,
                Some(c @ b'A'..=b'F') => (c - b'A' + 10) as u32,
                _ => return Err(self.err("escape \\u non valido")),
            };
            value = value * 16 + digit;
            self.pos += 1;
        }
        Ok(value)
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.pos += 1; // '"'
        let mut out = String::new();
        loop {
            let byte = self.peek().ok_or_else(|| self.err("stringa non terminata"))?;
            match byte {
                b'"' => {
                    self.pos += 1;
                    return Ok(out);
                }
                b'\\' => {
                    self.pos += 1;
                    let esc = self.peek().ok_or_else(|| self.err("escape incompleto"))?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let first = self.parse_hex4()?;
                            if (0xD800..0xDC00).contains(&first) {
                                // Surrogato alto: deve seguire \uDC00-\uDFFF.
                                if self.peek() == Some(b'\\')
                                    && self.bytes.get(self.pos + 1) == Some(&b'u')
                                {
                                    self.pos += 2;
                                    let second = self.parse_hex4()?;
                                    if !(0xDC00..0xE000).contains(&second) {
                                        return Err(self.err("surrogato basso non valido"));
                                    }
                                    let code = 0x10000
                                        + ((first - 0xD800) << 10)
                                        + (second - 0xDC00);
                                    out.push(
                                        char::from_u32(code)
                                            .ok_or_else(|| self.err("code point non valido"))?,
                                    );
                                } else {
                                    return Err(self.err("surrogato alto senza coppia"));
                                }
                            } else if (0xDC00..0xE000).contains(&first) {
                                return Err(self.err("surrogato basso isolato"));
                            } else {
                                out.push(
                                    char::from_u32(first)
                                        .ok_or_else(|| self.err("code point non valido"))?,
                                );
                            }
                        }
                        _ => return Err(self.err("escape non valido")),
                    }
                }
                0x00..=0x1F => return Err(self.err("carattere di controllo in stringa")),
                _ => {
                    // Copia un carattere UTF-8 intero validandolo.
                    let rest = &self.bytes[self.pos..];
                    let text = core::str::from_utf8(rest)
                        .map_err(|_| self.err("UTF-8 non valido in stringa"))?;
                    let ch = text.chars().next().unwrap();
                    out.push(ch);
                    self.pos += ch.len_utf8();
                }
            }
        }
    }

    fn parse_number(&mut self) -> Result<Json, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        // Parte intera: '0' oppure [1-9][0-9]*
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(self.err("numero non valido")),
        }
        // Frazione
        if self.peek() == Some(b'.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("cifre attese dopo '.'"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        // Esponente
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(self.err("cifre attese in esponente"));
            }
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
        }
        let text = core::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| self.err("numero non UTF-8"))?;
        text.parse::<f64>()
            .map(Json::Num)
            .map_err(|_| self.err("numero fuori intervallo"))
    }
}

/// Parsa un documento JSON completo. Errori con posizione in byte.
pub fn parse(text: &str) -> Result<Json, String> {
    let mut parser = Parser { bytes: text.as_bytes(), pos: 0 };
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(parser.err("contenuto extra dopo il valore JSON"));
    }
    Ok(value)
}

// ------------------------------------------------------------ serializer

fn write_string(out: &mut String, text: &str) {
    out.push('"');
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_number(out: &mut String, value: f64) {
    if !value.is_finite() {
        // JSON non ha NaN/Infinity: serializzati come null (documentato).
        out.push_str("null");
    } else if value == value.trunc() && value.abs() < 1e15 {
        out.push_str(&format!("{}", value as i64));
    } else {
        // Display di f64 in Rust produce la rappresentazione più corta che
        // riletta dà lo stesso valore.
        out.push_str(&format!("{value}"));
    }
}

fn write_value(out: &mut String, value: &Json, indent: Option<usize>, level: usize) {
    match value {
        Json::Null => out.push_str("null"),
        Json::Bool(true) => out.push_str("true"),
        Json::Bool(false) => out.push_str("false"),
        Json::Num(num) => write_number(out, *num),
        Json::Str(text) => write_string(out, text),
        Json::Arr(items) => {
            if items.is_empty() {
                out.push_str("[]");
                return;
            }
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Some(width) = indent {
                    out.push('\n');
                    for _ in 0..width * (level + 1) {
                        out.push(' ');
                    }
                }
                write_value(out, item, indent, level + 1);
            }
            if let Some(width) = indent {
                out.push('\n');
                for _ in 0..width * level {
                    out.push(' ');
                }
            }
            out.push(']');
        }
        Json::Obj(pairs) => {
            if pairs.is_empty() {
                out.push_str("{}");
                return;
            }
            out.push('{');
            for (i, (key, val)) in pairs.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Some(width) = indent {
                    out.push('\n');
                    for _ in 0..width * (level + 1) {
                        out.push(' ');
                    }
                }
                write_string(out, key);
                out.push(':');
                if indent.is_some() {
                    out.push(' ');
                }
                write_value(out, val, indent, level + 1);
            }
            if let Some(width) = indent {
                out.push('\n');
                for _ in 0..width * level {
                    out.push(' ');
                }
            }
            out.push('}');
        }
    }
}

/// Serializzazione compatta.
pub fn stringify(value: &Json) -> String {
    let mut out = String::new();
    write_value(&mut out, value, None, 0);
    out
}

/// Serializzazione indentata (2 spazi), per file progetto/OTIO leggibili.
pub fn stringify_pretty(value: &Json) -> String {
    let mut out = String::new();
    write_value(&mut out, value, Some(2), 0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn parse_scalars_and_containers() {
        let v = parse(r#"{"a":[1,-2.5e2,true,false,null,"x"],"b":{}}"#).unwrap();
        let a = v.get("a").unwrap().as_arr().unwrap();
        assert_eq!(a[0].as_f64(), Some(1.0));
        assert_eq!(a[1].as_f64(), Some(-250.0));
        assert_eq!(a[2].as_bool(), Some(true));
        assert_eq!(a[3].as_bool(), Some(false));
        assert!(a[4].is_null());
        assert_eq!(a[5].as_str(), Some("x"));
        assert_eq!(v.get("b").unwrap().as_obj().unwrap().len(), 0);
        assert!(v.get("manca").is_none());
    }

    #[test]
    fn parse_string_escapes_and_unicode() {
        let v = parse(r#""a\nb\t\"q\"\\Aé😀""#).unwrap();
        assert_eq!(v.as_str(), Some("a\nb\t\"q\"\\Aé\u{1F600}"));
        // Round-trip attraverso il serializer.
        let again = parse(&stringify(&v)).unwrap();
        assert_eq!(again, v);
    }

    #[test]
    fn parse_errors_have_position() {
        for bad in ["", "{", "[1,]", "{\"a\":}", "tru", "01", "1.", "\"abc", "[1] x", "{'a':1}"] {
            let err = parse(bad).unwrap_err();
            assert!(err.contains("posizione"), "{bad:?} -> {err}");
        }
        assert!(parse(r#""\ud800x""#).is_err(), "surrogato isolato");
        assert!(parse("1e").is_err());
        assert!(parse("-").is_err());
    }

    #[test]
    fn stringify_escapes_and_numbers() {
        let v = obj(vec![
            ("testo", s("riga1\nriga2 \"virgolette\" \\ \u{0001}")),
            ("intero", n(42.0)),
            ("negativo", n(-0.5)),
            ("grande", n(1.25e9)),
            ("nan", n(f64::NAN)),
        ]);
        let text = stringify(&v);
        assert!(text.contains(r#""intero":42"#), "{text}");
        assert!(text.contains(r#""negativo":-0.5"#), "{text}");
        assert!(text.contains(r#""nan":null"#), "{text}");
        assert!(text.contains("\\u0001"), "{text}");
        let back = parse(&text).unwrap();
        assert_eq!(back.get("testo").unwrap().as_str(),
                   Some("riga1\nriga2 \"virgolette\" \\ \u{0001}"));
        assert_eq!(back.get("grande").unwrap().as_f64(), Some(1.25e9));
    }

    #[test]
    fn pretty_round_trip_nested() {
        let v = obj(vec![
            ("nome", s("demo")),
            ("tracce", Json::Arr(vec![
                obj(vec![("kind", s("Video")), ("gain", n(-3.5))]),
                obj(vec![("kind", s("Audio")), ("vuota", Json::Arr(vec![]))]),
            ])),
        ]);
        let pretty = stringify_pretty(&v);
        assert!(pretty.contains("\n  \"nome\": \"demo\""), "{pretty}");
        assert_eq!(parse(&pretty).unwrap(), v);
        assert_eq!(parse(&stringify(&v)).unwrap(), v);
    }

    #[test]
    fn helpers_and_accessors() {
        let mut v = obj(vec![("n", n(7.0)), ("f", n(7.5))]);
        assert_eq!(v.get("n").unwrap().as_i64(), Some(7));
        assert_eq!(v.get("f").unwrap().as_i64(), None);
        v.set("n", s("sette"));
        assert_eq!(v.get("n").unwrap().as_str(), Some("sette"));
        v.set("nuova", b(true));
        assert_eq!(v.get("nuova").unwrap().as_bool(), Some(true));
        assert_eq!(Json::Null.as_str(), None);
        assert_eq!(s("x").as_f64(), None);
    }

    #[test]
    fn deep_nesting_is_rejected_not_stack_overflow() {
        let mut text = String::new();
        for _ in 0..600 { text.push('['); }
        for _ in 0..600 { text.push(']'); }
        assert!(parse(&text).is_err());
        let ok = "[[[[1]]]]";
        assert!(parse(ok).is_ok());
    }
}
