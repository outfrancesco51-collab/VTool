//! Import/export OpenTimelineIO (OTIO) originale (MIT), zero dipendenze.
//!
//! Export: schema OTIO reale — `Timeline.1` con `tracks` `Stack.1`,
//! `Track.1` (kind `Video`/`Audio`), figli `Clip.1`/`Gap.1`/`Transition.1`,
//! `source_range` `TimeRange.1` con `RationalTime.1` (value in frame,
//! rate = fps), `media_reference` `ExternalReference.1`/`MissingReference.1`,
//! `Marker.2` con `marked_range`.
//!
//! Ciò che OTIO non rappresenta (titoli, solidi, adjustment, colore, testo,
//! effetti, keyframe, link, blend, compound) viaggia in `metadata.vtool`,
//! così il round-trip VTool -> OTIO -> VTool conserva tutto; altri editor
//! (DaVinci Resolve ecc.) leggono la parte standard e ignorano il metadata.
//! Tempi quantizzati al frame più vicino.
//!
//! Import tollerante: `Gap.1` avanza il cursore sequenziale della traccia,
//! `Transition.1` (es. `SMPTE_Dissolve`) è mappata al taglio corrente,
//! il rate è letto dai `RationalTime`, marker raccolti da timeline e tracce.

use crate::json::{self, Json};
use crate::keyframe::{AnimProp, Interp};
use crate::timeline::{
    Clip, ClipKind, EffectSpec, Marker, Rational, Timeline, Track, TrackKind,
    Transition, TransitionKind,
};
use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

// ------------------------------------------------------------------ export

fn rational_time(seconds: f32, fps: Rational) -> Json {
    json::obj(vec![
        ("OTIO_SCHEMA", json::s("RationalTime.1")),
        ("value", json::n(fps.seconds_to_frames(seconds) as f64)),
        ("rate", json::n(fps.fps_f64())),
    ])
}

fn time_range(start: f32, duration: f32, fps: Rational) -> Json {
    json::obj(vec![
        ("OTIO_SCHEMA", json::s("TimeRange.1")),
        ("start_time", rational_time(start, fps)),
        ("duration", rational_time(duration, fps)),
    ])
}

fn anim_to_json(prop: &AnimProp) -> Json {
    let keys: Vec<Json> = prop.keys.iter().map(|key| {
        json::obj(vec![
            ("time", json::n(key.time as f64)),
            ("value", json::n(key.value as f64)),
            ("interp", json::s(key.interp.as_str())),
            ("in", Json::Arr(vec![json::n(key.in_handle.0 as f64),
                                  json::n(key.in_handle.1 as f64)])),
            ("out", Json::Arr(vec![json::n(key.out_handle.0 as f64),
                                   json::n(key.out_handle.1 as f64)])),
        ])
    }).collect();
    json::obj(vec![
        ("default", json::n(prop.default as f64)),
        ("keys", Json::Arr(keys)),
    ])
}

/// Metadata completo di una clip (ricorsivo per le compound).
fn clip_vtool_metadata(clip: &Clip) -> Json {
    let effects: Vec<Json> = clip.effects.iter().map(|fx| {
        json::obj(vec![
            ("kind", json::s(&fx.kind)),
            ("amount", json::n(fx.amount as f64)),
            ("amount2", json::n(fx.amount2 as f64)),
            ("enabled", json::b(fx.enabled)),
        ])
    }).collect();
    let children: Vec<Json> = clip.children.iter()
        .map(|child| clip_vtool_metadata(child)).collect();
    json::obj(vec![
        ("id", json::n(clip.id as f64)),
        ("name", json::s(&clip.name)),
        ("kind", json::s(clip.kind.as_str())),
        ("start", json::n(clip.start as f64)),
        ("duration", json::n(clip.duration as f64)),
        ("source_in", json::n(clip.source_in as f64)),
        ("speed", json::n(clip.speed as f64)),
        ("enabled", json::b(clip.enabled)),
        ("linked", clip.linked.map_or(Json::Null, |id| json::n(id as f64))),
        ("color", Json::Arr(clip.color.iter().map(|c| json::n(*c as f64)).collect())),
        ("text", json::s(&clip.text)),
        ("media_ref", json::s(&clip.media_ref)),
        ("blend", json::s(&clip.blend)),
        ("effects", Json::Arr(effects)),
        ("children", Json::Arr(children)),
        ("anim", json::obj(vec![
            ("opacity", anim_to_json(&clip.opacity)),
            ("position_x", anim_to_json(&clip.position_x)),
            ("position_y", anim_to_json(&clip.position_y)),
            ("scale", anim_to_json(&clip.scale)),
            ("rotation", anim_to_json(&clip.rotation)),
            ("gain_db", anim_to_json(&clip.gain_db)),
            ("pan", anim_to_json(&clip.pan)),
            ("speed", anim_to_json(&clip.speed_prop)),
        ])),
    ])
}

fn clip_to_otio(clip: &Clip, fps: Rational) -> Json {
    let media_reference = if clip.media_ref.is_empty() {
        json::obj(vec![
            ("OTIO_SCHEMA", json::s("MissingReference.1")),
            ("name", json::s(&clip.name)),
        ])
    } else {
        json::obj(vec![
            ("OTIO_SCHEMA", json::s("ExternalReference.1")),
            ("name", json::s(&clip.name)),
            ("target_url", json::s(&clip.media_ref)),
        ])
    };
    json::obj(vec![
        ("OTIO_SCHEMA", json::s("Clip.1")),
        ("name", json::s(&clip.name)),
        ("source_range", time_range(clip.source_in, clip.duration, fps)),
        ("media_reference", media_reference),
        ("metadata", json::obj(vec![("vtool", clip_vtool_metadata(clip))])),
    ])
}

fn gap_to_otio(duration: f32, fps: Rational) -> Json {
    json::obj(vec![
        ("OTIO_SCHEMA", json::s("Gap.1")),
        ("name", json::s("")),
        ("source_range", time_range(0.0, duration, fps)),
    ])
}

fn transition_type_name(kind: TransitionKind) -> &'static str {
    match kind {
        TransitionKind::CrossDissolve => "SMPTE_Dissolve",
        TransitionKind::Wipe => "SMPTE_Wipe",
        TransitionKind::Slide => "Custom_Slide",
        TransitionKind::Zoom => "Custom_Zoom",
        TransitionKind::DipToBlack => "Custom_DipToBlack",
    }
}

fn transition_to_otio(transition: &Transition, fps: Rational) -> Json {
    // In OTIO la transizione consuma in_offset dalla clip precedente e
    // out_offset dalla successiva; la nostra finestra è centrata sul taglio.
    let half = transition.duration / 2.0;
    json::obj(vec![
        ("OTIO_SCHEMA", json::s("Transition.1")),
        ("name", json::s(transition.kind.as_str())),
        ("transition_type", json::s(transition_type_name(transition.kind))),
        ("in_offset", rational_time(half, fps)),
        ("out_offset", rational_time(half, fps)),
        ("metadata", json::obj(vec![("vtool", json::obj(vec![
            ("id", json::n(transition.id as f64)),
            ("kind", json::s(transition.kind.as_str())),
            ("at", json::n(transition.at as f64)),
            ("duration", json::n(transition.duration as f64)),
        ]))])),
    ])
}

fn marker_color_name(color: &str) -> String {
    // OTIO usa nomi colore maiuscoli (RED, GREEN, BLUE, ...).
    color.to_ascii_uppercase()
}

fn marker_to_otio(marker: &Marker, fps: Rational) -> Json {
    json::obj(vec![
        ("OTIO_SCHEMA", json::s("Marker.2")),
        ("name", json::s(&marker.name)),
        ("color", json::s(&marker_color_name(&marker.color))),
        ("marked_range", time_range(marker.time, 0.0, fps)),
        ("metadata", json::obj(vec![("vtool", json::obj(vec![
            ("color", json::s(&marker.color)),
            ("note", json::s(&marker.note)),
        ]))])),
    ])
}

fn track_to_otio(track: &Track, fps: Rational, markers: &[Marker]) -> Json {
    let mut clips: Vec<&Clip> = track.clips.iter().collect();
    clips.sort_by(|a, b| a.start.partial_cmp(&b.start)
        .unwrap_or(core::cmp::Ordering::Equal));
    let mut transitions: Vec<&Transition> = track.transitions.iter().collect();
    transitions.sort_by(|a, b| a.at.partial_cmp(&b.at)
        .unwrap_or(core::cmp::Ordering::Equal));

    let mut children: Vec<Json> = Vec::new();
    let mut cursor = 0.0f32;
    let mut pending: Vec<&Transition> = transitions;
    for clip in clips {
        if clip.start > cursor + 1e-4 {
            children.push(gap_to_otio(clip.start - cursor, fps));
            cursor = clip.start;
        }
        // Transizioni il cui taglio cade entro l'inizio di questa clip
        // vanno immediatamente prima di essa (posizione OTIO canonica).
        let mut still_pending = Vec::new();
        for transition in pending.drain(..) {
            if transition.at <= clip.start + 1e-4 {
                children.push(transition_to_otio(transition, fps));
            } else {
                still_pending.push(transition);
            }
        }
        pending = still_pending;
        children.push(clip_to_otio(clip, fps));
        cursor = cursor.max(clip.end());
    }
    for transition in pending {
        children.push(transition_to_otio(transition, fps));
    }

    let mut fields = vec![
        ("OTIO_SCHEMA", json::s("Track.1")),
        ("name", json::s(&track.name)),
        ("kind", json::s(if track.kind.is_audio() { "Audio" } else { "Video" })),
        ("children", Json::Arr(children)),
    ];
    if !markers.is_empty() {
        // Marker anche sulla traccia: è lì che li leggono gli editor esterni.
        fields.push(("markers", Json::Arr(
            markers.iter().map(|m| marker_to_otio(m, fps)).collect())));
    }
    fields.push(
        ("metadata", json::obj(vec![("vtool", json::obj(vec![
            ("id", json::n(track.id as f64)),
            ("track_kind", json::s(track.kind.as_str())),
            ("muted", json::b(track.muted)),
            ("solo", json::b(track.solo)),
            ("locked", json::b(track.locked)),
            ("gain_db", json::n(track.gain_db as f64)),
            ("pan", json::n(track.pan as f64)),
        ]))])),
    );
    json::obj(fields)
}

/// Serializza la timeline in OTIO JSON (pretty).
pub fn timeline_to_otio(tl: &Timeline) -> String {
    let sorted_markers = tl.markers_sorted();
    let tracks: Vec<Json> = tl.tracks.iter().enumerate()
        .map(|(i, track)| track_to_otio(
            track, tl.fps,
            if i == 0 { &sorted_markers } else { &[] },
        ))
        .collect();
    let markers: Vec<Json> = sorted_markers.iter()
        .map(|marker| marker_to_otio(marker, tl.fps)).collect();
    let root = json::obj(vec![
        ("OTIO_SCHEMA", json::s("Timeline.1")),
        ("name", json::s(&tl.name)),
        ("global_start_time", rational_time(0.0, tl.fps)),
        ("tracks", json::obj(vec![
            ("OTIO_SCHEMA", json::s("Stack.1")),
            ("name", json::s("tracks")),
            ("children", Json::Arr(tracks)),
        ])),
        ("markers", Json::Arr(markers)),
        ("metadata", json::obj(vec![("vtool", json::obj(vec![
            ("width", json::n(tl.width as f64)),
            ("height", json::n(tl.height as f64)),
            ("fps_num", json::n(tl.fps.num as f64)),
            ("fps_den", json::n(tl.fps.den as f64)),
            ("playhead", json::n(tl.playhead as f64)),
        ]))])),
    ]);
    json::stringify_pretty(&root)
}

// ------------------------------------------------------------------ import

fn get_f32(value: Option<&Json>, default: f32) -> f32 {
    value.and_then(|v| v.as_f64()).map_or(default, |n| n as f32)
}

fn get_str<'a>(value: Option<&'a Json>, default: &'a str) -> &'a str {
    value.and_then(|v| v.as_str()).unwrap_or(default)
}

fn get_bool(value: Option<&Json>, default: bool) -> bool {
    value.and_then(|v| v.as_bool()).unwrap_or(default)
}

fn get_u64(value: Option<&Json>) -> Option<u64> {
    value.and_then(|v| v.as_f64())
        .filter(|n| *n >= 0.0)
        .map(|n| n as u64)
}

/// Secondi da un RationalTime (value/rate); `fallback_rate` se manca rate.
fn rational_time_seconds(value: Option<&Json>, fallback_rate: f64) -> Option<f32> {
    let value = value?;
    let frames = value.get("value")?.as_f64()?;
    let rate = value.get("rate").and_then(|r| r.as_f64())
        .filter(|r| *r > 0.0)
        .unwrap_or(fallback_rate);
    if rate <= 0.0 {
        return None;
    }
    Some((frames / rate) as f32)
}

fn range_seconds(range: Option<&Json>, fallback_rate: f64) -> (f32, f32) {
    let start = rational_time_seconds(
        range.and_then(|r| r.get("start_time")), fallback_rate).unwrap_or(0.0);
    let duration = rational_time_seconds(
        range.and_then(|r| r.get("duration")), fallback_rate).unwrap_or(0.0);
    (start, duration)
}

fn anim_from_json(name: &str, value: Option<&Json>, default: f32) -> AnimProp {
    let mut prop = AnimProp::new(name, default);
    let Some(value) = value else { return prop };
    prop.default = get_f32(value.get("default"), default);
    if let Some(keys) = value.get("keys").and_then(|k| k.as_arr()) {
        for key in keys {
            let time = get_f32(key.get("time"), 0.0);
            let val = get_f32(key.get("value"), prop.default);
            let interp = key.get("interp").and_then(|i| i.as_str())
                .and_then(Interp::from_str)
                .unwrap_or(Interp::Linear);
            let handle = |field: &str, fallback: (f32, f32)| -> (f32, f32) {
                match key.get(field).and_then(|h| h.as_arr()) {
                    Some(pair) if pair.len() >= 2 => (
                        pair[0].as_f64().unwrap_or(fallback.0 as f64) as f32,
                        pair[1].as_f64().unwrap_or(fallback.1 as f64) as f32,
                    ),
                    _ => fallback,
                }
            };
            prop.set_key_with_handles(
                time, val, interp,
                handle("in", (-1.0 / 3.0, -1.0 / 3.0)),
                handle("out", (1.0 / 3.0, 1.0 / 3.0)),
            );
        }
    }
    prop
}

/// Ricostruisce una clip dal suo metadata vtool (usato anche per le figlie).
fn clip_from_vtool_metadata(meta: &Json) -> Clip {
    let kind = meta.get("kind").and_then(|k| k.as_str())
        .and_then(ClipKind::from_str)
        .unwrap_or(ClipKind::Media);
    let mut clip = Clip::new(
        get_u64(meta.get("id")).unwrap_or(0),
        get_str(meta.get("name"), ""),
        kind,
        get_f32(meta.get("start"), 0.0),
        get_f32(meta.get("duration"), 0.0),
    );
    clip.source_in = get_f32(meta.get("source_in"), 0.0);
    clip.speed = get_f32(meta.get("speed"), 1.0);
    clip.enabled = get_bool(meta.get("enabled"), true);
    clip.linked = get_u64(meta.get("linked"));
    if let Some(color) = meta.get("color").and_then(|c| c.as_arr()) {
        for (i, component) in color.iter().take(4).enumerate() {
            clip.color[i] = component.as_f64().unwrap_or(1.0) as f32;
        }
    }
    clip.text = get_str(meta.get("text"), "").to_owned();
    clip.media_ref = get_str(meta.get("media_ref"), "").to_owned();
    clip.blend = get_str(meta.get("blend"), "normal").to_owned();
    if let Some(effects) = meta.get("effects").and_then(|e| e.as_arr()) {
        for fx in effects {
            let mut spec = EffectSpec::new(
                get_str(fx.get("kind"), ""),
                get_f32(fx.get("amount"), 0.0),
            ).with_amount2(get_f32(fx.get("amount2"), 0.0));
            spec.enabled = get_bool(fx.get("enabled"), true);
            clip.effects.push(spec);
        }
    }
    if let Some(children) = meta.get("children").and_then(|c| c.as_arr()) {
        clip.children = children.iter().map(clip_from_vtool_metadata).collect();
    }
    let anim = meta.get("anim");
    let get_anim = |field: &str| anim.and_then(|a| a.get(field));
    clip.opacity = anim_from_json("opacity", get_anim("opacity"), 1.0);
    clip.position_x = anim_from_json("position_x", get_anim("position_x"), 0.0);
    clip.position_y = anim_from_json("position_y", get_anim("position_y"), 0.0);
    clip.scale = anim_from_json("scale", get_anim("scale"), 1.0);
    clip.rotation = anim_from_json("rotation", get_anim("rotation"), 0.0);
    clip.gain_db = anim_from_json("gain_db", get_anim("gain_db"), 0.0);
    clip.pan = anim_from_json("pan", get_anim("pan"), 0.0);
    clip.speed_prop = anim_from_json("speed", get_anim("speed"), 1.0);
    clip
}

fn marker_from_otio(value: &Json, fallback_rate: f64) -> Option<Marker> {
    let (start, _) = range_seconds(value.get("marked_range"), fallback_rate);
    let meta = value.get("metadata").and_then(|m| m.get("vtool"));
    let color = meta
        .and_then(|m| m.get("color")).and_then(|c| c.as_str())
        .map(|c| c.to_owned())
        .unwrap_or_else(|| {
            get_str(value.get("color"), "RED").to_ascii_lowercase()
        });
    Some(Marker {
        time: start,
        name: get_str(value.get("name"), "").to_owned(),
        color,
        note: meta.map_or("", |m| get_str(m.get("note"), "")).to_owned(),
    })
}

fn transition_kind_from_type(transition_type: &str) -> TransitionKind {
    let lower = transition_type.to_ascii_lowercase();
    if lower.contains("wipe") {
        TransitionKind::Wipe
    } else if lower.contains("slide") || lower.contains("push") {
        TransitionKind::Slide
    } else if lower.contains("zoom") {
        TransitionKind::Zoom
    } else if lower.contains("dip") {
        TransitionKind::DipToBlack
    } else {
        // SMPTE_Dissolve e qualsiasi altro tipo: dissolvenza.
        TransitionKind::CrossDissolve
    }
}

/// Trova il primo rate dichiarato in un RationalTime dell'albero (per fps).
fn find_rate(value: &Json) -> Option<f64> {
    match value {
        Json::Obj(_) => {
            if let Some(schema) = value.get("OTIO_SCHEMA").and_then(|s| s.as_str()) {
                if schema.starts_with("RationalTime") {
                    if let Some(rate) = value.get("rate").and_then(|r| r.as_f64()) {
                        if rate > 0.0 {
                            return Some(rate);
                        }
                    }
                }
            }
            value.as_obj().and_then(|pairs| {
                pairs.iter().find_map(|(_, v)| find_rate(v))
            })
        }
        Json::Arr(items) => items.iter().find_map(find_rate),
        _ => None,
    }
}

/// Parsa un file OTIO. Tollerante verso varianti di altri editor.
pub fn timeline_from_otio(text: &str) -> Result<Timeline, String> {
    let root = json::parse(text).map_err(|e| format!("OTIO non valido: {e}"))?;
    let schema = get_str(root.get("OTIO_SCHEMA"), "");
    let tracks_node = root.get("tracks")
        .ok_or_else(|| "OTIO: campo 'tracks' mancante".to_owned())?;
    if !schema.is_empty() && !schema.starts_with("Timeline") {
        return Err(format!("OTIO: schema radice inatteso '{schema}'"));
    }

    let vtool = root.get("metadata").and_then(|m| m.get("vtool"));
    let rate = find_rate(&root).unwrap_or(25.0);
    let fps = match (vtool.and_then(|v| v.get("fps_num")),
                     vtool.and_then(|v| v.get("fps_den"))) {
        (Some(num), Some(den)) => Rational::new(
            num.as_f64().unwrap_or(25.0) as i64,
            den.as_f64().unwrap_or(1.0) as i64,
        ),
        _ => Rational::from_fps_approx(rate as f32),
    };
    let width = vtool.and_then(|v| v.get("width"))
        .and_then(|w| w.as_f64()).unwrap_or(1920.0) as u32;
    let height = vtool.and_then(|v| v.get("height"))
        .and_then(|h| h.as_f64()).unwrap_or(1080.0) as u32;

    let mut tl = Timeline::new(get_str(root.get("name"), "Timeline OTIO"),
                               fps, width, height);
    tl.playhead = vtool.map_or(0.0, |v| get_f32(v.get("playhead"), 0.0));

    // children dello Stack, oppure tracks già array (varianti tollerate).
    let track_nodes: Vec<Json> = match tracks_node {
        Json::Arr(items) => items.clone(),
        _ => tracks_node.get("children")
            .and_then(|c| c.as_arr())
            .map(|items| items.to_vec())
            .unwrap_or_default(),
    };

    let mut markers: Vec<Marker> = Vec::new();
    if let Some(list) = root.get("markers").and_then(|m| m.as_arr()) {
        for marker in list {
            if let Some(marker) = marker_from_otio(marker, rate) {
                markers.push(marker);
            }
        }
    }

    for track_node in &track_nodes {
        let track_schema = get_str(track_node.get("OTIO_SCHEMA"), "");
        if !track_schema.is_empty() && !track_schema.starts_with("Track") {
            continue;
        }
        let track_meta = track_node.get("metadata").and_then(|m| m.get("vtool"));
        let kind = track_meta
            .and_then(|m| m.get("track_kind")).and_then(|k| k.as_str())
            .and_then(TrackKind::from_str)
            .unwrap_or_else(|| {
                if get_str(track_node.get("kind"), "Video")
                    .eq_ignore_ascii_case("audio")
                {
                    TrackKind::Audio
                } else {
                    TrackKind::Video
                }
            });
        let mut track = Track::new(
            track_meta.and_then(|m| get_u64(m.get("id"))).unwrap_or(0),
            get_str(track_node.get("name"), ""),
            kind,
        );
        if let Some(meta) = track_meta {
            track.muted = get_bool(meta.get("muted"), false);
            track.solo = get_bool(meta.get("solo"), false);
            track.locked = get_bool(meta.get("locked"), false);
            track.gain_db = get_f32(meta.get("gain_db"), 0.0);
            track.pan = get_f32(meta.get("pan"), 0.0);
        }
        if let Some(list) = track_node.get("markers").and_then(|m| m.as_arr()) {
            for marker in list {
                if let Some(marker) = marker_from_otio(marker, rate) {
                    // Deduplica rispetto ai marker già raccolti a livello timeline.
                    if !markers.iter().any(|m| (m.time - marker.time).abs() < 1e-4
                        && m.name == marker.name)
                    {
                        markers.push(marker);
                    }
                }
            }
        }

        let mut cursor = 0.0f32;
        if let Some(children) = track_node.get("children").and_then(|c| c.as_arr()) {
            for child in children {
                let child_schema = get_str(child.get("OTIO_SCHEMA"), "");
                if child_schema.starts_with("Gap") {
                    let (_, duration) =
                        range_seconds(child.get("source_range"), rate);
                    cursor += duration.max(0.0);
                } else if child_schema.starts_with("Transition") {
                    let meta = child.get("metadata").and_then(|m| m.get("vtool"));
                    let in_offset = rational_time_seconds(
                        child.get("in_offset"), rate).unwrap_or(0.0);
                    let out_offset = rational_time_seconds(
                        child.get("out_offset"), rate).unwrap_or(0.0);
                    let kind = meta
                        .and_then(|m| m.get("kind")).and_then(|k| k.as_str())
                        .and_then(TransitionKind::from_str)
                        .unwrap_or_else(|| transition_kind_from_type(
                            get_str(child.get("transition_type"), "")));
                    track.transitions.push(Transition {
                        id: meta.and_then(|m| get_u64(m.get("id"))).unwrap_or(0),
                        kind,
                        // Senza metadata il taglio è al cursore corrente
                        // (fine della clip precedente).
                        at: meta.map_or(cursor, |m| get_f32(m.get("at"), cursor)),
                        duration: meta.map_or(
                            in_offset + out_offset,
                            |m| get_f32(m.get("duration"), in_offset + out_offset),
                        ),
                    });
                } else if child_schema.starts_with("Clip")
                    || child_schema.is_empty()
                {
                    let (source_in, duration) =
                        range_seconds(child.get("source_range"), rate);
                    let meta = child.get("metadata").and_then(|m| m.get("vtool"));
                    let clip = match meta {
                        // Metadata vtool presente: ricostruzione completa,
                        // start/durata esatti (niente quantizzazione).
                        Some(meta) => clip_from_vtool_metadata(meta),
                        None => {
                            let mut clip = Clip::new(
                                0,
                                get_str(child.get("name"), ""),
                                ClipKind::Media,
                                cursor,
                                duration,
                            );
                            clip.source_in = source_in;
                            if let Some(reference) = child.get("media_reference") {
                                clip.media_ref = get_str(
                                    reference.get("target_url"), "").to_owned();
                            }
                            clip
                        }
                    };
                    if meta.is_none() {
                        cursor += duration.max(0.0);
                    } else {
                        cursor = cursor.max(clip.end());
                    }
                    // Clip marker OTIO: raccolti come marker timeline.
                    if let Some(list) = child.get("markers").and_then(|m| m.as_arr()) {
                        for marker in list {
                            if let Some(mut marker) = marker_from_otio(marker, rate) {
                                marker.time += clip.start;
                                markers.push(marker);
                            }
                        }
                    }
                    track.clips.push(clip);
                }
                // Schemi sconosciuti ignorati (import tollerante).
            }
        }
        track.sort_clips();
        tl.tracks.push(track);
    }

    // Id mancanti (0) o duplicati: riassegnati in sequenza, link preservati
    // solo se puntano a id ancora validi.
    let mut used: Vec<u64> = Vec::new();
    let mut next = 1u64;
    let fresh_id = |used: &Vec<u64>, next: &mut u64| -> u64 {
        while used.contains(next) {
            *next += 1;
        }
        let id = *next;
        *next += 1;
        id
    };
    for track in tl.tracks.iter_mut() {
        if track.id == 0 || used.contains(&track.id) {
            track.id = fresh_id(&used, &mut next);
        }
        used.push(track.id);
        for clip in track.clips.iter_mut() {
            if clip.id == 0 || used.contains(&clip.id) {
                clip.id = fresh_id(&used, &mut next);
            }
            used.push(clip.id);
        }
        for transition in track.transitions.iter_mut() {
            if transition.id == 0 || used.contains(&transition.id) {
                transition.id = fresh_id(&used, &mut next);
            }
            used.push(transition.id);
        }
    }
    let valid_ids = used;
    for track in tl.tracks.iter_mut() {
        for clip in track.clips.iter_mut() {
            if let Some(linked) = clip.linked {
                if !valid_ids.contains(&linked) {
                    clip.linked = None;
                }
            }
        }
    }

    tl.markers = markers;
    Ok(tl)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::fps_25;

    fn close(a: f32, b: f32) -> bool { (a - b).abs() < 0.021 } // mezzo frame 25fps

    fn sample_timeline() -> Timeline {
        let mut tl = Timeline::new("Montaggio prova", fps_25(), 1920, 1080);
        let v = tl.add_track(TrackKind::Video, "V1");
        let titles = tl.add_track(TrackKind::Title, "V2 Titoli");
        let a = tl.add_track(TrackKind::Audio, "A1");
        let mut first = Clip::new(0, "apertura", ClipKind::Media, 0.0, 4.0);
        first.media_ref = "media/apertura.mp4".to_owned();
        first.source_in = 2.0;
        first.opacity.set_key(0.0, 0.0, Interp::EaseOut);
        first.opacity.set_key(0.5, 1.0, Interp::Linear);
        first.effects.push(EffectSpec::new("grade", 1.1).with_amount2(0.9));
        let first_id = tl.add_clip(v, first);
        let mut second = Clip::new(0, "chiusura", ClipKind::Media, 4.0, 4.0);
        second.media_ref = "media/chiusura.mp4".to_owned();
        let second_id = tl.add_clip(v, second);
        let transition_id = tl.next_id();
        tl.tracks[v].transitions.push(Transition::new(
            transition_id, TransitionKind::CrossDissolve, 4.0, 0.8));
        let mut title = Clip::new(0, "titolo", ClipKind::Title, 0.5, 3.0);
        title.text = "VTOOL DEMO".to_owned();
        title.color = [1.0, 1.0, 1.0, 1.0];
        tl.add_clip(titles, title);
        let mut voice = Clip::new(0, "voce", ClipKind::Media, 4.0, 4.0);
        voice.media_ref = "media/voce.wav".to_owned();
        let voice_id = tl.add_clip(a, voice);
        tl.link_clips(second_id, voice_id);
        let _ = first_id;
        tl.add_marker(4.0, "dissolvenza");
        let mut marker = Marker::new(0.0, "inizio");
        marker.note = "partenza".to_owned();
        tl.add_marker_full(marker);
        tl
    }

    #[test]
    fn export_has_real_otio_schema() {
        let text = timeline_to_otio(&sample_timeline());
        for needle in [
            "\"OTIO_SCHEMA\": \"Timeline.1\"",
            "\"OTIO_SCHEMA\": \"Stack.1\"",
            "\"OTIO_SCHEMA\": \"Track.1\"",
            "\"OTIO_SCHEMA\": \"Clip.1\"",
            "\"OTIO_SCHEMA\": \"Gap.1\"", // titolo a 0.5 e voce a 4.0
            "\"OTIO_SCHEMA\": \"Transition.1\"",
            "\"transition_type\": \"SMPTE_Dissolve\"",
            "\"OTIO_SCHEMA\": \"TimeRange.1\"",
            "\"OTIO_SCHEMA\": \"RationalTime.1\"",
            "\"OTIO_SCHEMA\": \"ExternalReference.1\"",
            "\"target_url\": \"media/apertura.mp4\"",
            "\"OTIO_SCHEMA\": \"Marker.2\"",
            "\"marked_range\"",
            "\"rate\": 25",
        ] {
            assert!(text.contains(needle), "manca {needle}");
        }
        // Il JSON esportato è parsabile.
        assert!(json::parse(&text).is_ok());
    }

    #[test]
    fn round_trip_preserves_structure() {
        let original = sample_timeline();
        let restored = timeline_from_otio(&timeline_to_otio(&original)).unwrap();
        assert_eq!(restored.name, "Montaggio prova");
        assert_eq!(restored.fps, fps_25());
        assert_eq!((restored.width, restored.height), (1920, 1080));
        assert_eq!(restored.tracks.len(), 3);
        assert_eq!(restored.tracks[0].name, "V1");
        assert_eq!(restored.tracks[1].kind, TrackKind::Title);
        assert_eq!(restored.tracks[2].kind, TrackKind::Audio);

        let v1 = &restored.tracks[0];
        assert_eq!(v1.clips.len(), 2);
        assert_eq!(v1.clips[0].name, "apertura");
        assert!(close(v1.clips[0].start, 0.0) && close(v1.clips[0].duration, 4.0));
        assert!(close(v1.clips[0].source_in, 2.0));
        assert_eq!(v1.clips[0].media_ref, "media/apertura.mp4");
        assert_eq!(v1.clips[0].effects.len(), 1);
        assert_eq!(v1.clips[0].effects[0].kind, "grade");
        assert!((v1.clips[0].opacity.value_at(0.25)
            - original.tracks[0].clips[0].opacity.value_at(0.25)).abs() < 1e-4);
        assert_eq!(v1.transitions.len(), 1);
        assert_eq!(v1.transitions[0].kind, TransitionKind::CrossDissolve);
        assert!(close(v1.transitions[0].at, 4.0));
        assert!(close(v1.transitions[0].duration, 0.8));

        let title = &restored.tracks[1].clips[0];
        assert_eq!(title.kind, ClipKind::Title);
        assert_eq!(title.text, "VTOOL DEMO");
        assert!(close(title.start, 0.5));

        let voice = &restored.tracks[2].clips[0];
        assert!(close(voice.start, 4.0));
        assert_eq!(voice.linked, Some(v1.clips[1].id), "link conservato");
        assert_eq!(v1.clips[1].linked, Some(voice.id));

        let markers = restored.markers_sorted();
        assert_eq!(markers.len(), 2);
        assert_eq!(markers[0].name, "inizio");
        assert_eq!(markers[0].note, "partenza");
        assert_eq!(markers[1].name, "dissolvenza");
        assert!(close(markers[1].time, 4.0));
        assert!(restored.validate().is_empty(), "{:?}", restored.validate());
    }

    #[test]
    fn import_handwritten_davinci_style_otio() {
        // OTIO scritto a mano come lo esporterebbe un editor esterno:
        // niente metadata vtool, gap, transizione SMPTE, marker su traccia.
        let text = r#"{
          "OTIO_SCHEMA": "Timeline.1",
          "name": "Resolve export",
          "global_start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": 0, "rate": 25},
          "tracks": {
            "OTIO_SCHEMA": "Stack.1",
            "name": "tracks",
            "children": [
              {
                "OTIO_SCHEMA": "Track.1",
                "name": "Video 1",
                "kind": "Video",
                "children": [
                  {
                    "OTIO_SCHEMA": "Clip.1",
                    "name": "A001.mov",
                    "source_range": {
                      "OTIO_SCHEMA": "TimeRange.1",
                      "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": 50, "rate": 25},
                      "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": 100, "rate": 25}
                    },
                    "media_reference": {
                      "OTIO_SCHEMA": "ExternalReference.1",
                      "name": "A001.mov",
                      "target_url": "file:///media/A001.mov"
                    }
                  },
                  {
                    "OTIO_SCHEMA": "Transition.1",
                    "name": "Cross Dissolve",
                    "transition_type": "SMPTE_Dissolve",
                    "in_offset": {"OTIO_SCHEMA": "RationalTime.1", "value": 10, "rate": 25},
                    "out_offset": {"OTIO_SCHEMA": "RationalTime.1", "value": 10, "rate": 25}
                  },
                  {
                    "OTIO_SCHEMA": "Clip.1",
                    "name": "A002.mov",
                    "source_range": {
                      "OTIO_SCHEMA": "TimeRange.1",
                      "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": 0, "rate": 25},
                      "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": 75, "rate": 25}
                    },
                    "media_reference": {"OTIO_SCHEMA": "MissingReference.1", "name": "A002.mov"}
                  }
                ],
                "markers": [
                  {
                    "OTIO_SCHEMA": "Marker.2",
                    "name": "punto chiave",
                    "color": "GREEN",
                    "marked_range": {
                      "OTIO_SCHEMA": "TimeRange.1",
                      "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": 100, "rate": 25},
                      "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": 0, "rate": 25}
                    }
                  }
                ]
              },
              {
                "OTIO_SCHEMA": "Track.1",
                "name": "Audio 1",
                "kind": "Audio",
                "children": [
                  {
                    "OTIO_SCHEMA": "Gap.1",
                    "name": "",
                    "source_range": {
                      "OTIO_SCHEMA": "TimeRange.1",
                      "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": 0, "rate": 25},
                      "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": 25, "rate": 25}
                    }
                  },
                  {
                    "OTIO_SCHEMA": "Clip.1",
                    "name": "musica.wav",
                    "source_range": {
                      "OTIO_SCHEMA": "TimeRange.1",
                      "start_time": {"OTIO_SCHEMA": "RationalTime.1", "value": 0, "rate": 25},
                      "duration": {"OTIO_SCHEMA": "RationalTime.1", "value": 150, "rate": 25}
                    },
                    "media_reference": {
                      "OTIO_SCHEMA": "ExternalReference.1",
                      "target_url": "file:///media/musica.wav"
                    }
                  }
                ]
              }
            ]
          }
        }"#;
        let tl = timeline_from_otio(text).unwrap();
        assert_eq!(tl.name, "Resolve export");
        assert_eq!(tl.fps, fps_25());
        assert_eq!(tl.tracks.len(), 2);
        let video = &tl.tracks[0];
        assert_eq!(video.clips.len(), 2);
        assert!(close(video.clips[0].start, 0.0));
        assert!(close(video.clips[0].source_in, 2.0));
        assert!(close(video.clips[0].duration, 4.0));
        assert_eq!(video.clips[0].media_ref, "file:///media/A001.mov");
        assert!(close(video.clips[1].start, 4.0));
        assert!(close(video.clips[1].duration, 3.0));
        assert_eq!(video.transitions.len(), 1);
        assert_eq!(video.transitions[0].kind, TransitionKind::CrossDissolve);
        assert!(close(video.transitions[0].at, 4.0), "taglio al cursore");
        assert!(close(video.transitions[0].duration, 0.8));
        let audio = &tl.tracks[1];
        assert_eq!(audio.kind, TrackKind::Audio);
        assert!(close(audio.clips[0].start, 1.0), "gap di 25 frame");
        assert!(close(audio.clips[0].duration, 6.0));
        assert_eq!(tl.markers.len(), 1);
        assert_eq!(tl.markers[0].name, "punto chiave");
        assert_eq!(tl.markers[0].color, "green");
        assert!(close(tl.markers[0].time, 4.0));
        // Id assegnati e univoci.
        assert!(tl.tracks.iter().all(|t| t.id != 0));
        assert!(tl.validate().is_empty(), "{:?}", tl.validate());
    }

    #[test]
    fn import_rejects_garbage_and_wrong_schema() {
        assert!(timeline_from_otio("non json").is_err());
        assert!(timeline_from_otio("{}").is_err(), "manca tracks");
        assert!(timeline_from_otio(
            r#"{"OTIO_SCHEMA":"Clip.1","tracks":{"children":[]}}"#).is_err());
        // Stack vuoto è accettato (timeline vuota).
        let empty = timeline_from_otio(
            r#"{"OTIO_SCHEMA":"Timeline.1","name":"vuota",
                "tracks":{"OTIO_SCHEMA":"Stack.1","children":[]}}"#).unwrap();
        assert_eq!(empty.tracks.len(), 0);
        assert_eq!(empty.name, "vuota");
    }

    #[test]
    fn round_trip_2997_rate_and_compound() {
        let mut tl = Timeline::new("NTSC", Rational::FPS_2997, 1280, 720);
        let v = tl.add_track(TrackKind::Video, "V1");
        let a = tl.add_clip(v, Clip::new(0, "a", ClipKind::Media, 0.0, 2.0));
        let b = tl.add_clip(v, Clip::new(0, "b", ClipKind::Media, 2.0, 2.0));
        let compound = tl.compound_clips(v, &[a, b], "gruppo").unwrap();
        let text = timeline_to_otio(&tl);
        assert!(text.contains("29.97002997002997") || text.contains("\"rate\": 29.97"),
                "rate 29.97 esportato");
        let restored = timeline_from_otio(&text).unwrap();
        assert_eq!(restored.fps, Rational::FPS_2997);
        let (_, comp) = restored.find_clip(compound).unwrap();
        assert_eq!(comp.kind, ClipKind::Compound);
        assert_eq!(comp.children.len(), 2);
        assert!(close(comp.children[1].start, 2.0));
    }
}
