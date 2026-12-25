//! Formati aperti di interscambio (implementazione originale MIT, zero
//! dipendenze): EDL CMX3600 import/export, FCPXML 1.10 export base,
//! import base di forme SVG. OTIO vive in `crate::otio`; PSD in
//! `crate::psd`. AAF non è supportato (vedi [`format_support_matrix`]).
//!
//! Limiti dichiarati:
//! - EDL: eventi cut (C) per clip video e audio, reel a 8 caratteri,
//!   timecode non-drop; transizioni/effetti/keyframe non rappresentabili
//!   in EDL non vengono esportati. L'import accetta anche eventi con
//!   dissolve/wipe (durata transizione saltata) e normalizza il record
//!   start minimo a 0 (gli EDL esterni partono spesso da 01:00:00:00).
//! - FCPXML: solo export base (spine sequenziale + lane per le tracce
//!   sopra/sotto la principale, asset per i media_ref). Niente import,
//!   niente effetti/titoli animati: solidi e titoli diventano `<clip>`
//!   generiche con nome, i media `<asset-clip>`.
//! - SVG: parser stringa base per rect/circle/ellipse/line/path
//!   (attributi principali, bbox del path stimata dai numeri in `d`).
//!   Niente trasformazioni, gradienti, gruppi annidati o testo.

use crate::keyframe::AnimProp;
use crate::timeline::{Clip, ClipKind, Rational, Timeline, Track, TrackKind};
use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

// --------------------------------------------------------------------- EDL

/// Reel CMX3600: max 8 caratteri, maiuscole, solo alfanumerici e `_`.
/// Deriva dal nome file di `media_ref` (senza estensione) o dal nome
/// clip; vuoto -> "AX" (reel ausiliario convenzionale).
fn reel_name(clip: &Clip) -> String {
    let source = if clip.media_ref.is_empty() {
        clip.name.as_str()
    } else {
        let base = clip
            .media_ref
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(clip.media_ref.as_str());
        base.rsplit_once('.').map(|(stem, _)| stem).unwrap_or(base)
    };
    let mut reel: String = source
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .take(8)
        .collect();
    while reel.starts_with('_') {
        reel.remove(0);
    }
    if reel.is_empty() {
        "AX".to_owned()
    } else {
        reel
    }
}

fn one_line(text: &str) -> String {
    text.chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect()
}

/// Export EDL CMX3600: TITLE, FCM NON-DROP FRAME, un evento cut per
/// clip (prima le tracce video in ordine temporale, poi le audio),
/// commenti `* FROM CLIP NAME` / `* SOURCE FILE` per il round-trip.
/// Le clip Gap sono omesse (il buco resta nei record timecode).
pub fn timeline_to_edl(tl: &Timeline) -> String {
    let mut out = String::new();
    out.push_str(&format!("TITLE: {}\n", one_line(&tl.name)));
    out.push_str("FCM: NON-DROP FRAME\n\n");
    let fps = tl.fps;
    let tc = |seconds: f32| fps.timecode(fps.seconds_to_frames(seconds.max(0.0)), false);

    // (audio?, start, indice traccia, clip) ordinati: video prima.
    let mut events: Vec<(bool, usize, &Clip)> = Vec::new();
    for (track_idx, track) in tl.tracks.iter().enumerate() {
        for clip in &track.clips {
            if clip.kind == ClipKind::Gap {
                continue;
            }
            events.push((track.kind == TrackKind::Audio, track_idx, clip));
        }
    }
    events.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| {
                a.2.start
                    .partial_cmp(&b.2.start)
                    .unwrap_or(core::cmp::Ordering::Equal)
            })
            .then_with(|| a.1.cmp(&b.1))
    });

    for (i, (is_audio, _, clip)) in events.iter().enumerate() {
        let track_code = if *is_audio { "A" } else { "V" };
        let source_span = if clip.speed > 0.0 {
            clip.duration * clip.speed
        } else {
            clip.duration
        };
        out.push_str(&format!(
            "{:03}  {:<8} {:<5} C        {} {} {} {}\n",
            i + 1,
            reel_name(clip),
            track_code,
            tc(clip.source_in),
            tc(clip.source_in + source_span),
            tc(clip.start),
            tc(clip.end()),
        ));
        out.push_str(&format!("* FROM CLIP NAME: {}\n", one_line(&clip.name)));
        if !clip.media_ref.is_empty() {
            out.push_str(&format!("* SOURCE FILE: {}\n", one_line(&clip.media_ref)));
        }
    }
    out
}

struct EdlEvent {
    reel: String,
    is_audio: bool,
    name: Option<String>,
    source_file: Option<String>,
    source_in_frames: i64,
    record_in_frames: i64,
    record_out_frames: i64,
}

/// Import EDL CMX3600 base: eventi numerati con tracce V/A (A2, AA,
/// B ecc. ricondotte ad audio se iniziano per A/B), transizioni C/D/W
/// (la durata dissolve/wipe viene saltata), commenti FROM CLIP NAME e
/// SOURCE FILE. Il record start minimo è normalizzato a 0. Risultato:
/// una traccia video V1 e, se ci sono eventi audio, una A1.
/// Dimensioni 1920x1080 (l'EDL non le porta), fps dal chiamante.
pub fn timeline_from_edl(text: &str, fps: Rational) -> Result<Timeline, String> {
    let mut title = "EDL Import".to_owned();
    let mut events: Vec<EdlEvent> = Vec::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("TITLE:") {
            let name = rest.trim();
            if !name.is_empty() {
                title = name.to_owned();
            }
            continue;
        }
        if line.starts_with("FCM:") {
            continue; // drop-frame gestito dal ';' nei timecode stessi
        }
        if let Some(comment) = line.strip_prefix('*') {
            let comment = comment.trim();
            if let Some(last) = events.last_mut() {
                if let Some(name) = comment.strip_prefix("FROM CLIP NAME:") {
                    last.name = Some(name.trim().to_owned());
                } else if let Some(file) = comment.strip_prefix("SOURCE FILE:") {
                    last.source_file = Some(file.trim().to_owned());
                }
            }
            continue;
        }
        let tokens: Vec<&str> = line.split_whitespace().collect();
        // Evento: NNN REEL TRACK TRANS [DUR] SRC_IN SRC_OUT REC_IN REC_OUT
        if tokens.len() < 8
            || tokens[0].is_empty()
            || !tokens[0].chars().all(|c| c.is_ascii_digit())
        {
            continue; // riga non evento (header vari, note): tollera
        }
        let reel = tokens[1].to_owned();
        let track_code = tokens[2].to_ascii_uppercase();
        let is_audio = track_code.starts_with('A') || track_code.starts_with('B');
        let transition = tokens[3].to_ascii_uppercase();
        // Con dissolve/wipe/key segue un campo durata numerico.
        let tc_start = if transition == "C" { 4 } else { 5 };
        if tokens.len() < tc_start + 4 {
            return Err(format!("EDL: evento {} incompleto: '{line}'", tokens[0]));
        }
        let parse_tc = |tok: &str| {
            fps.parse_timecode(tok)
                .ok_or_else(|| format!("EDL: timecode non valido '{tok}'"))
        };
        let source_in = parse_tc(tokens[tc_start])?;
        let _source_out = parse_tc(tokens[tc_start + 1])?;
        let record_in = parse_tc(tokens[tc_start + 2])?;
        let record_out = parse_tc(tokens[tc_start + 3])?;
        if record_out <= record_in {
            return Err(format!(
                "EDL: evento {} con record out <= in",
                tokens[0]
            ));
        }
        events.push(EdlEvent {
            reel,
            is_audio,
            name: None,
            source_file: None,
            source_in_frames: source_in,
            record_in_frames: record_in,
            record_out_frames: record_out,
        });
    }
    if events.is_empty() {
        return Err("EDL: nessun evento trovato".to_owned());
    }
    let offset = events.iter().map(|e| e.record_in_frames).min().unwrap_or(0);
    let mut tl = Timeline::new(&title, fps, 1920, 1080);
    let mut video = Track::new(1, "V1", TrackKind::Video);
    let mut audio = Track::new(2, "A1", TrackKind::Audio);
    let mut next_id = 10u64;
    for event in &events {
        let start = fps.frames_to_seconds(event.record_in_frames - offset);
        let duration = fps.frames_to_seconds(event.record_out_frames - event.record_in_frames);
        let name = event.name.clone().unwrap_or_else(|| event.reel.clone());
        let mut clip = Clip::new(next_id, &name, ClipKind::Media, start, duration);
        next_id += 1;
        clip.source_in = fps.frames_to_seconds(event.source_in_frames);
        clip.media_ref = match &event.source_file {
            Some(file) => file.clone(),
            None if event.reel != "AX" && event.reel != "BL" => event.reel.clone(),
            None => String::new(),
        };
        if event.is_audio {
            audio.clips.push(clip);
        } else {
            video.clips.push(clip);
        }
    }
    video.sort_clips();
    tl.tracks.push(video);
    if !audio.clips.is_empty() {
        audio.sort_clips();
        tl.tracks.push(audio);
    }
    Ok(tl)
}

// ----------------------------------------------------------------- FCPXML

fn xml_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\n' | '\r' => out.push(' '),
            _ => out.push(c),
        }
    }
    out
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Secondi razionali FCPXML da frame: `frames * den / num` ridotto,
/// es. 50 frame a 25fps -> "2s", 123 frame -> "123/25s", 0 -> "0s".
fn fcpxml_time(frames: i64, fps: Rational) -> String {
    if frames <= 0 {
        return "0s".to_owned();
    }
    let num = frames * fps.den;
    let den = fps.num.max(1);
    let g = gcd_i64(num, den);
    let (num, den) = (num / g, den / g);
    if den == 1 {
        format!("{num}s")
    } else {
        format!("{num}/{den}s")
    }
}

fn asset_src(media_ref: &str) -> String {
    if media_ref.contains("://") {
        xml_escape(media_ref)
    } else {
        let path = media_ref.replace('\\', "/").replace(' ', "%20");
        if path.starts_with('/') {
            format!("file://{}", xml_escape(&path))
        } else {
            format!("file:///{}", xml_escape(&path))
        }
    }
}

/// Export FCPXML 1.10 base: format r1 dal fps/dimensioni timeline,
/// un asset per media_ref distinto, spine con la prima traccia video
/// in sequenza (gap espliciti per i buchi) e le altre tracce come
/// clip con `lane` (positive sopra, negative per l'audio).
/// Solo export: vedi limiti del modulo.
pub fn timeline_to_fcpxml(tl: &Timeline) -> String {
    let fps = tl.fps;
    let frames = |seconds: f32| fps.seconds_to_frames(seconds.max(0.0));
    let mut out = String::new();
    out.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    out.push_str("<!DOCTYPE fcpxml>\n");
    out.push_str("<fcpxml version=\"1.10\">\n");
    out.push_str("  <resources>\n");
    out.push_str(&format!(
        "    <format id=\"r1\" name=\"VToolFormat\" frameDuration=\"{}\" width=\"{}\" height=\"{}\"/>\n",
        fcpxml_time(1, fps),
        tl.width,
        tl.height
    ));
    // Asset unici per media_ref, id r2, r3, ...
    let mut assets: Vec<(String, String)> = Vec::new(); // (media_ref, id)
    for track in &tl.tracks {
        for clip in &track.clips {
            if !clip.media_ref.is_empty()
                && !assets.iter().any(|(m, _)| m == &clip.media_ref)
            {
                let id = format!("r{}", assets.len() + 2);
                assets.push((clip.media_ref.clone(), id));
            }
        }
    }
    for (media_ref, id) in &assets {
        let name = media_ref
            .rsplit(['/', '\\'])
            .next()
            .unwrap_or(media_ref.as_str());
        out.push_str(&format!(
            "    <asset id=\"{id}\" name=\"{}\" src=\"{}\" start=\"0s\" duration=\"{}\" hasVideo=\"1\" hasAudio=\"1\" format=\"r1\"/>\n",
            xml_escape(name),
            asset_src(media_ref),
            fcpxml_time(frames(tl.duration()).max(1), fps),
        ));
    }
    out.push_str("  </resources>\n");
    out.push_str("  <library>\n");
    out.push_str(&format!(
        "    <event name=\"{}\">\n",
        xml_escape(&tl.name)
    ));
    out.push_str(&format!(
        "      <project name=\"{}\">\n",
        xml_escape(&tl.name)
    ));
    out.push_str(&format!(
        "        <sequence format=\"r1\" duration=\"{}\" tcStart=\"0s\" tcFormat=\"NDF\">\n",
        fcpxml_time(frames(tl.duration()), fps)
    ));
    out.push_str("          <spine>\n");

    let clip_element = |clip: &Clip, lane: Option<i32>| -> String {
        let lane_attr = lane.map(|l| format!(" lane=\"{l}\"")).unwrap_or_default();
        let offset = fcpxml_time(frames(clip.start), fps);
        let duration = fcpxml_time(frames(clip.duration).max(1), fps);
        let start = fcpxml_time(frames(clip.source_in), fps);
        match assets.iter().find(|(m, _)| m == &clip.media_ref) {
            Some((_, id)) if !clip.media_ref.is_empty() => format!(
                "            <asset-clip ref=\"{id}\" name=\"{}\"{lane_attr} offset=\"{offset}\" duration=\"{duration}\" start=\"{start}\"/>\n",
                xml_escape(&clip.name)
            ),
            _ => format!(
                "            <clip name=\"{}\"{lane_attr} offset=\"{offset}\" duration=\"{duration}\" start=\"{start}\"/>\n",
                xml_escape(&clip.name)
            ),
        }
    };

    // Traccia principale: prima traccia non audio. In sequenza con gap.
    let primary_idx = tl
        .tracks
        .iter()
        .position(|t| t.kind != TrackKind::Audio);
    let mut lane_counter = 0i32;
    let mut audio_lane = 0i32;
    for (track_idx, track) in tl.tracks.iter().enumerate() {
        let mut clips: Vec<&Clip> = track
            .clips
            .iter()
            .filter(|c| c.kind != ClipKind::Gap)
            .collect();
        clips.sort_by(|a, b| {
            a.start
                .partial_cmp(&b.start)
                .unwrap_or(core::cmp::Ordering::Equal)
        });
        if Some(track_idx) == primary_idx {
            let mut cursor_frames = 0i64;
            for clip in clips {
                let start_frames = frames(clip.start);
                if start_frames > cursor_frames {
                    out.push_str(&format!(
                        "            <gap name=\"Gap\" offset=\"{}\" duration=\"{}\"/>\n",
                        fcpxml_time(cursor_frames, fps),
                        fcpxml_time(start_frames - cursor_frames, fps)
                    ));
                }
                out.push_str(&clip_element(clip, None));
                cursor_frames = cursor_frames.max(frames(clip.end()));
            }
        } else {
            let lane = if track.kind == TrackKind::Audio {
                audio_lane -= 1;
                audio_lane
            } else {
                lane_counter += 1;
                lane_counter
            };
            for clip in clips {
                out.push_str(&clip_element(clip, Some(lane)));
            }
        }
    }

    out.push_str("          </spine>\n");
    out.push_str("        </sequence>\n");
    out.push_str("      </project>\n");
    out.push_str("    </event>\n");
    out.push_str("  </library>\n");
    out.push_str("</fcpxml>\n");
    out
}

// --------------------------------------------------------------------- SVG

/// Forma SVG importata (base): bounding box + fill + eventuale path.
#[derive(Clone, Debug, PartialEq)]
pub struct SvgShape {
    /// "rect" | "circle" | "ellipse" | "line" | "path"
    pub kind: String,
    /// Attributo `id` o nome generato `kind_N`.
    pub name: String,
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    /// Fill grezzo ("#rrggbb", "none", nome colore, ...); default nero.
    pub fill: String,
    /// Attributo `d` per i path, vuoto altrimenti.
    pub path_data: String,
}

/// Parsa un numero SVG iniziale ("12.5px", "-3", ".5", "1e2") -> f32.
fn svg_number(text: &str) -> Option<f32> {
    let text = text.trim();
    let mut end = 0;
    for (i, c) in text.char_indices() {
        if c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E') {
            end = i + c.len_utf8();
        } else {
            break;
        }
    }
    if end == 0 {
        return None;
    }
    text[..end].parse::<f32>().ok()
}

/// Estrae gli attributi di un tag come coppie (nome minuscolo, valore).
fn svg_attrs(tag_inner: &str) -> Vec<(String, String)> {
    let bytes = tag_inner.as_bytes();
    let mut attrs = Vec::new();
    let mut i = 0;
    // Salta il nome del tag.
    while i < bytes.len() && !bytes[i].is_ascii_whitespace() && bytes[i] != b'/' {
        i += 1;
    }
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b'/') {
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let name_start = i;
        while i < bytes.len()
            && !bytes[i].is_ascii_whitespace()
            && bytes[i] != b'='
            && bytes[i] != b'/'
        {
            i += 1;
        }
        if i == name_start {
            i += 1;
            continue;
        }
        let name = tag_inner[name_start..i].to_ascii_lowercase();
        while i < bytes.len() && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        let mut value = String::new();
        if i < bytes.len() && bytes[i] == b'=' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < bytes.len() && (bytes[i] == b'"' || bytes[i] == b'\'') {
                let quote = bytes[i];
                i += 1;
                let value_start = i;
                while i < bytes.len() && bytes[i] != quote {
                    i += 1;
                }
                value = tag_inner[value_start..i].to_owned();
                if i < bytes.len() {
                    i += 1;
                }
            } else {
                let value_start = i;
                while i < bytes.len()
                    && !bytes[i].is_ascii_whitespace()
                    && bytes[i] != b'/'
                {
                    i += 1;
                }
                value = tag_inner[value_start..i].to_owned();
            }
        }
        attrs.push((name, value));
    }
    attrs
}

fn attr<'a>(attrs: &'a [(String, String)], name: &str) -> Option<&'a str> {
    attrs
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v.as_str())
}

fn attr_num(attrs: &[(String, String)], name: &str) -> f32 {
    attr(attrs, name).and_then(svg_number).unwrap_or(0.0)
}

/// Bounding box stimata di un path: coppie (x,y) dai numeri in `d`.
/// Approssimazione dichiarata (archi/curve relative non interpretate).
fn path_bbox(d: &str) -> (f32, f32, f32, f32) {
    let mut numbers: Vec<f32> = Vec::new();
    let mut current = String::new();
    for c in d.chars() {
        if c.is_ascii_digit() || matches!(c, '.' | '-' | '+') {
            // Un '-' dopo un numero inizia un nuovo numero in SVG.
            if (c == '-' || c == '+') && !current.is_empty() && current != "-" {
                if let Some(n) = svg_number(&current) {
                    numbers.push(n);
                }
                current = String::new();
            }
            current.push(c);
        } else {
            if let Some(n) = svg_number(&current) {
                numbers.push(n);
            }
            current = String::new();
        }
    }
    if let Some(n) = svg_number(&current) {
        numbers.push(n);
    }
    if numbers.len() < 2 {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let (mut min_x, mut min_y) = (f32::MAX, f32::MAX);
    let (mut max_x, mut max_y) = (f32::MIN, f32::MIN);
    for pair in numbers.chunks_exact(2) {
        min_x = min_x.min(pair[0]);
        max_x = max_x.max(pair[0]);
        min_y = min_y.min(pair[1]);
        max_y = max_y.max(pair[1]);
    }
    (min_x, min_y, (max_x - min_x).max(0.0), (max_y - min_y).max(0.0))
}

/// Import base SVG: rect/circle/ellipse/line/path con attributi
/// x/y/width/height/cx/cy/r/rx/ry/x1/y1/x2/y2/fill/d/id.
/// Tag sconosciuti, commenti e chiusure vengono ignorati.
pub fn parse_svg_shapes(svg: &str) -> Vec<SvgShape> {
    let mut shapes = Vec::new();
    let mut rest = svg;
    while let Some(open) = rest.find('<') {
        rest = &rest[open + 1..];
        let Some(close) = rest.find('>') else { break };
        let inner = &rest[..close];
        rest = &rest[close + 1..];
        let inner = inner.trim();
        if inner.starts_with('/') || inner.starts_with('!') || inner.starts_with('?') {
            continue;
        }
        let kind = inner
            .split(|c: char| c.is_ascii_whitespace() || c == '/')
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        if !matches!(kind.as_str(), "rect" | "circle" | "ellipse" | "line" | "path") {
            continue;
        }
        let attrs = svg_attrs(inner);
        let fill = attr(&attrs, "fill")
            .map(|f| f.trim().to_owned())
            .filter(|f| !f.is_empty())
            .unwrap_or_else(|| "#000000".to_owned());
        let name = attr(&attrs, "id")
            .map(|n| n.trim().to_owned())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| format!("{}_{}", kind, shapes.len() + 1));
        let (x, y, width, height, path_data) = match kind.as_str() {
            "rect" => (
                attr_num(&attrs, "x"),
                attr_num(&attrs, "y"),
                attr_num(&attrs, "width").max(0.0),
                attr_num(&attrs, "height").max(0.0),
                String::new(),
            ),
            "circle" => {
                let r = attr_num(&attrs, "r").max(0.0);
                (
                    attr_num(&attrs, "cx") - r,
                    attr_num(&attrs, "cy") - r,
                    2.0 * r,
                    2.0 * r,
                    String::new(),
                )
            }
            "ellipse" => {
                let rx = attr_num(&attrs, "rx").max(0.0);
                let ry = attr_num(&attrs, "ry").max(0.0);
                (
                    attr_num(&attrs, "cx") - rx,
                    attr_num(&attrs, "cy") - ry,
                    2.0 * rx,
                    2.0 * ry,
                    String::new(),
                )
            }
            "line" => {
                let (x1, y1) = (attr_num(&attrs, "x1"), attr_num(&attrs, "y1"));
                let (x2, y2) = (attr_num(&attrs, "x2"), attr_num(&attrs, "y2"));
                (
                    x1.min(x2),
                    y1.min(y2),
                    (x2 - x1).abs(),
                    (y2 - y1).abs(),
                    String::new(),
                )
            }
            _ => {
                // path
                let d = attr(&attrs, "d").unwrap_or("").to_owned();
                let (x, y, w, h) = path_bbox(&d);
                (x, y, w, h, d)
            }
        };
        shapes.push(SvgShape {
            kind,
            name,
            x,
            y,
            width,
            height,
            fill,
            path_data,
        });
    }
    shapes
}

/// Parsa un fill SVG in RGBA float: #rgb, #rrggbb, #rrggbbaa,
/// rgb(r,g,b) con 0..255 o percentuali, nomi base, "none" (alpha 0).
/// Non riconosciuto -> nero opaco.
fn parse_fill(fill: &str) -> [f32; 4] {
    let fill = fill.trim().to_ascii_lowercase();
    if fill == "none" || fill == "transparent" {
        return [0.0, 0.0, 0.0, 0.0];
    }
    if let Some(hex) = fill.strip_prefix('#') {
        let nibble = |c: u8| -> Option<f32> {
            (c as char).to_digit(16).map(|v| v as f32 / 15.0)
        };
        let byte = |s: &str| -> Option<f32> {
            u8::from_str_radix(s, 16).ok().map(|v| v as f32 / 255.0)
        };
        let b = hex.as_bytes();
        return match hex.len() {
            3 => [
                nibble(b[0]).unwrap_or(0.0),
                nibble(b[1]).unwrap_or(0.0),
                nibble(b[2]).unwrap_or(0.0),
                1.0,
            ],
            6 => [
                byte(&hex[0..2]).unwrap_or(0.0),
                byte(&hex[2..4]).unwrap_or(0.0),
                byte(&hex[4..6]).unwrap_or(0.0),
                1.0,
            ],
            8 => [
                byte(&hex[0..2]).unwrap_or(0.0),
                byte(&hex[2..4]).unwrap_or(0.0),
                byte(&hex[4..6]).unwrap_or(0.0),
                byte(&hex[6..8]).unwrap_or(1.0),
            ],
            _ => [0.0, 0.0, 0.0, 1.0],
        };
    }
    if let Some(inner) = fill
        .strip_prefix("rgb(")
        .and_then(|s| s.strip_suffix(')'))
        .or_else(|| fill.strip_prefix("rgba(").and_then(|s| s.strip_suffix(')')))
    {
        let parts: Vec<f32> = inner
            .split(',')
            .map(|p| {
                let p = p.trim();
                if let Some(pct) = p.strip_suffix('%') {
                    pct.parse::<f32>().unwrap_or(0.0) / 100.0
                } else {
                    p.parse::<f32>().unwrap_or(0.0) / 255.0
                }
            })
            .collect();
        if parts.len() >= 3 {
            return [
                parts[0].clamp(0.0, 1.0),
                parts[1].clamp(0.0, 1.0),
                parts[2].clamp(0.0, 1.0),
                // rgba: alpha già 0..1 ma qui diviso per 255 se >1 resta
                // clampato; valori 0..1 diventano piccoli: correggi.
                if parts.len() >= 4 {
                    let a = parts[3] * 255.0;
                    if a <= 1.0 { a } else { parts[3] }.clamp(0.0, 1.0)
                } else {
                    1.0
                },
            ];
        }
    }
    match fill.as_str() {
        "white" => [1.0, 1.0, 1.0, 1.0],
        "red" => [1.0, 0.0, 0.0, 1.0],
        "green" => [0.0, 128.0 / 255.0, 0.0, 1.0],
        "blue" => [0.0, 0.0, 1.0, 1.0],
        "yellow" => [1.0, 1.0, 0.0, 1.0],
        "gray" | "grey" => [0.5, 0.5, 0.5, 1.0],
        _ => [0.0, 0.0, 0.0, 1.0],
    }
}

/// Converte una forma SVG in clip `Solid` (path/line inclusi: la
/// geometria originale viaggia in `text` come `svg:<kind> <path_data>`,
/// la bbox in posizione; il renderer disegna il solido colorato).
/// Il colore è quello reale del fill (l'UI resta B/N, il dato no).
pub fn svg_shape_to_clip(shape: &SvgShape, id: u64, start: f32, duration: f32) -> Clip {
    let mut clip = Clip::new(id, &shape.name, ClipKind::Solid, start, duration);
    clip.color = parse_fill(&shape.fill);
    clip.position_x = AnimProp::constant("position_x", shape.x);
    clip.position_y = AnimProp::constant("position_y", shape.y);
    clip.text = if shape.path_data.is_empty() {
        format!(
            "svg:{} {}x{} fill={}",
            shape.kind, shape.width, shape.height, shape.fill
        )
    } else {
        format!("svg:{} {}", shape.kind, shape.path_data)
    };
    clip
}

// ------------------------------------------------------------------ matrix

/// Matrice di supporto formati per docs/CLI: (formato, stato onesto).
pub fn format_support_matrix() -> Vec<(&'static str, &'static str)> {
    vec![
        ("OTIO", "import/export (OpenTimelineIO, vedi modulo otio)"),
        ("EDL", "import/export CMX3600 base (cut, reel 8 char, non-drop)"),
        ("FCPXML", "solo export base 1.10 (spine + lane, asset)"),
        ("PSD", "solo import: layer con pixel raw/RLE, RGB/grayscale, depth 8/16; no PSB"),
        ("SVG", "solo import base forme (rect/circle/ellipse/line/path)"),
        ("AAF", "non supportato: formato complesso, usa OTIO"),
    ]
}

// ------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_timeline() -> Timeline {
        let mut tl = Timeline::new("Montaggio & Prova", Rational::new(25, 1), 1920, 1080);
        let mut v1 = Track::new(1, "V1", TrackKind::Video);
        let mut a = Clip::new(10, "Intro clip", ClipKind::Media, 0.0, 2.0);
        a.media_ref = "media/intro_take1.mp4".to_owned();
        a.source_in = 1.0;
        let mut b = Clip::new(11, "Seconda", ClipKind::Media, 2.0, 3.0);
        b.media_ref = "media/seconda.mp4".to_owned();
        v1.clips.push(a);
        v1.clips.push(b);
        let mut v2 = Track::new(2, "V2", TrackKind::Video);
        let mut title = Clip::new(12, "Titolo <b>", ClipKind::Title, 1.0, 2.0);
        title.text = "Ciao".to_owned();
        v2.clips.push(title);
        let mut a1 = Track::new(3, "A1", TrackKind::Audio);
        let mut music = Clip::new(13, "Musica", ClipKind::Media, 0.0, 5.0);
        music.media_ref = "audio/musica.wav".to_owned();
        a1.clips.push(music);
        tl.tracks.push(v1);
        tl.tracks.push(v2);
        tl.tracks.push(a1);
        tl
    }

    #[test]
    fn edl_export_shape_and_round_trip() {
        let tl = sample_timeline();
        let edl = timeline_to_edl(&tl);
        assert!(edl.contains("TITLE: Montaggio & Prova"), "{edl}");
        assert!(edl.contains("FCM: NON-DROP FRAME"));
        // Reel sanitizzato max 8: INTRO_TA da intro_take1.
        assert!(edl.contains("INTRO_TA"), "{edl}");
        assert!(edl.contains("* FROM CLIP NAME: Intro clip"));
        // Source in 1s -> 00:00:01:00, record 0..2s a 25fps.
        assert!(edl.contains("00:00:01:00 00:00:03:00 00:00:00:00 00:00:02:00"), "{edl}");

        let back = timeline_from_edl(&edl, Rational::new(25, 1)).unwrap();
        assert_eq!(back.name, "Montaggio & Prova");
        // Video: Intro, Titolo (V2 confluisce in V1), Seconda = 3; audio 1.
        assert_eq!(back.tracks.len(), 2);
        assert_eq!(back.tracks[0].clips.len(), 3);
        assert_eq!(back.tracks[1].kind, TrackKind::Audio);
        assert_eq!(back.tracks[1].clips.len(), 1);
        let intro = &back.tracks[0].clips[0];
        assert_eq!(intro.name, "Intro clip");
        assert_eq!(intro.media_ref, "media/intro_take1.mp4");
        assert!((intro.start - 0.0).abs() < 0.021);
        assert!((intro.duration - 2.0).abs() < 0.021);
        assert!((intro.source_in - 1.0).abs() < 0.021);
        let seconda = back.tracks[0]
            .clips
            .iter()
            .find(|c| c.name == "Seconda")
            .expect("Seconda nel round-trip");
        assert!((seconda.start - 2.0).abs() < 0.021);
        assert!((seconda.duration - 3.0).abs() < 0.021);
        assert!((back.duration() - 5.0).abs() < 0.021);
    }

    #[test]
    fn edl_import_external_dissolve_and_hour_offset() {
        let text = "\
TITLE: Esterno
FCM: NON-DROP FRAME

001  REEL0001 V     C        00:00:10:00 00:00:12:00 01:00:00:00 01:00:02:00
002  REEL0002 V     D    025 00:00:00:00 00:00:03:00 01:00:02:00 01:00:05:00
* FROM CLIP NAME: Clip Due
003  REEL0003 A     C        00:00:00:00 00:00:05:00 01:00:00:00 01:00:05:00
";
        let tl = timeline_from_edl(text, Rational::new(25, 1)).unwrap();
        assert_eq!(tl.name, "Esterno");
        assert_eq!(tl.tracks[0].clips.len(), 2);
        // Offset 01:00:00:00 normalizzato a 0.
        assert!((tl.tracks[0].clips[0].start - 0.0).abs() < 0.021);
        assert!((tl.tracks[0].clips[0].source_in - 10.0).abs() < 0.021);
        assert_eq!(tl.tracks[0].clips[1].name, "Clip Due");
        assert!((tl.tracks[0].clips[1].duration - 3.0).abs() < 0.021);
        assert_eq!(tl.tracks[1].clips.len(), 1);
        assert!(timeline_from_edl("TITLE: Vuoto\n", Rational::new(25, 1)).is_err());
        assert!(timeline_from_edl(
            "001  REEL     V     C        xx yy zz ww\n",
            Rational::new(25, 1)
        )
        .is_err());
    }

    #[test]
    fn fcpxml_spine_lane_assets_and_escape() {
        let tl = sample_timeline();
        let xml = timeline_to_fcpxml(&tl);
        assert!(xml.starts_with("<?xml version=\"1.0\" encoding=\"UTF-8\"?>"));
        assert!(xml.contains("<!DOCTYPE fcpxml>"));
        assert!(xml.contains("<fcpxml version=\"1.10\">"));
        assert!(xml.contains("frameDuration=\"1/25s\""), "{xml}");
        assert!(xml.contains("width=\"1920\" height=\"1080\""));
        assert!(xml.contains("<spine>"));
        assert!(xml.contains("<asset-clip"), "{xml}");
        assert!(xml.contains("src=\"file:///media/intro_take1.mp4\""), "{xml}");
        // Escape: nome timeline con &, titolo con <b>.
        assert!(xml.contains("Montaggio &amp; Prova"), "{xml}");
        assert!(xml.contains("Titolo &lt;b&gt;"), "{xml}");
        assert!(!xml.contains("Titolo <b>"));
        // V2 sopra la principale: lane 1; audio lane -1.
        assert!(xml.contains("lane=\"1\""), "{xml}");
        assert!(xml.contains("lane=\"-1\""), "{xml}");
        // Durata sequenza 5s; offset seconda clip 2s razionale.
        assert!(xml.contains("duration=\"5s\""), "{xml}");
        assert!(xml.contains("offset=\"2s\""), "{xml}");
        // Frazione non intera: titolo offset 1s, durata 2s; intro start 1s.
        assert!(xml.contains("start=\"1s\""), "{xml}");
    }

    #[test]
    fn fcpxml_gap_and_fractional_time() {
        let mut tl = Timeline::new("GapTest", Rational::new(25, 1), 1280, 720);
        let mut v1 = Track::new(1, "V1", TrackKind::Video);
        // Prima clip a 1.24s = 31 frame -> gap 31/25s, offset 31/25s.
        v1.clips
            .push(Clip::new(10, "Tardi", ClipKind::Solid, 1.24, 1.0));
        tl.tracks.push(v1);
        let xml = timeline_to_fcpxml(&tl);
        assert!(xml.contains("<gap name=\"Gap\" offset=\"0s\" duration=\"31/25s\"/>"), "{xml}");
        assert!(xml.contains("offset=\"31/25s\""), "{xml}");
        assert!(xml.contains("<clip name=\"Tardi\""), "{xml}");
    }

    #[test]
    fn svg_parse_three_shapes_and_clip_color() {
        let svg = r##"<?xml version="1.0"?>
<svg xmlns="http://www.w3.org/2000/svg" width="800" height="600">
  <!-- commento -->
  <rect id="sfondo" x="10" y="20" width="300" height="200" fill="#204080"/>
  <circle cx="100" cy="100" r="40" fill="#ff0000"/>
  <path id="triangolo" d="M 0 100 L 50 0 L 100 100 Z" fill="none"/>
  <ellipse cx="50" cy="50" rx="30" ry="10" fill="rgb(0,128,255)"/>
  <line x1="0" y1="0" x2="80" y2="60"/>
  <text x="0" y="0">ignorato</text>
</svg>"##;
        let shapes = parse_svg_shapes(svg);
        assert_eq!(shapes.len(), 5);
        let rect = &shapes[0];
        assert_eq!(rect.kind, "rect");
        assert_eq!(rect.name, "sfondo");
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (10.0, 20.0, 300.0, 200.0));
        assert_eq!(rect.fill, "#204080");
        let circle = &shapes[1];
        assert_eq!((circle.x, circle.y, circle.width, circle.height), (60.0, 60.0, 80.0, 80.0));
        let path = &shapes[2];
        assert_eq!(path.kind, "path");
        assert_eq!(path.name, "triangolo");
        assert_eq!((path.x, path.y, path.width, path.height), (0.0, 0.0, 100.0, 100.0));
        assert!(path.path_data.contains("M 0 100"));
        assert_eq!(shapes[3].kind, "ellipse");
        assert_eq!(shapes[4].kind, "line");
        assert_eq!((shapes[4].width, shapes[4].height), (80.0, 60.0));

        let clip = svg_shape_to_clip(rect, 7, 0.5, 2.0);
        assert_eq!(clip.kind, ClipKind::Solid);
        assert_eq!(clip.name, "sfondo");
        assert!((clip.color[0] - 0x20 as f32 / 255.0).abs() < 0.01);
        assert!((clip.color[1] - 0x40 as f32 / 255.0).abs() < 0.01);
        assert!((clip.color[2] - 0x80 as f32 / 255.0).abs() < 0.01);
        assert!((clip.color[3] - 1.0).abs() < 0.01);
        assert!((clip.position_x.value_at(0.0) - 10.0).abs() < 0.01);
        // fill none -> alpha 0
        let path_clip = svg_shape_to_clip(path, 8, 0.0, 1.0);
        assert_eq!(path_clip.color[3], 0.0);
        assert!(path_clip.text.starts_with("svg:path"));
        // rgb() parsato
        let ellipse_clip = svg_shape_to_clip(&shapes[3], 9, 0.0, 1.0);
        assert!((ellipse_clip.color[1] - 128.0 / 255.0).abs() < 0.01);
        assert!((ellipse_clip.color[2] - 1.0).abs() < 0.01);
    }

    #[test]
    fn support_matrix_declares_aaf_unsupported() {
        let matrix = format_support_matrix();
        let aaf = matrix.iter().find(|(name, _)| *name == "AAF").expect("AAF in matrice");
        assert!(aaf.1.contains("non supportato"), "{}", aaf.1);
        assert!(aaf.1.contains("OTIO"));
        for expected in ["OTIO", "EDL", "FCPXML", "PSD", "SVG"] {
            assert!(matrix.iter().any(|(name, _)| *name == expected), "{expected}");
        }
    }
}
