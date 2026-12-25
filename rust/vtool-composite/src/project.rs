//! File progetto VTool (`.vtoolproj`, JSON) originale MIT, zero dipendenze.
//!
//! Serializza l'intera timeline: tracce, clip (anche figlie compound),
//! proprietà animate con keyframe e maniglie Bezier, effetti, transizioni,
//! marker, link, blend, colore, testo. Lettura tollerante: campi mancanti
//! prendono default sensati, versioni future vengono comunque tentate.

use crate::json::{self, Json};
use crate::keyframe::{AnimProp, Interp};
use crate::timeline::{
    fps_25, Clip, ClipKind, EffectSpec, Marker, Rational, Timeline, Track,
    TrackKind, Transition, TransitionKind,
};
use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Versione corrente del formato progetto.
pub const PROJECT_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq)]
pub struct MediaItem {
    pub id: u64,
    pub name: String,
    pub path: String,
    /// "video" | "audio" | "image" (libero).
    pub kind: String,
    pub duration: f32,
    pub width: u32,
    pub height: u32,
    pub sample_rate: u32,
    pub channels: u32,
}

impl MediaItem {
    pub fn new(id: u64, name: &str, path: &str, kind: &str, duration: f32) -> Self {
        Self {
            id,
            name: name.to_owned(),
            path: path.to_owned(),
            kind: kind.to_owned(),
            duration,
            width: 0,
            height: 0,
            sample_rate: 0,
            channels: 0,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Project {
    pub version: u32,
    pub name: String,
    pub timeline: Timeline,
    pub media_pool: Vec<MediaItem>,
}

impl Project {
    /// Progetto nuovo: timeline 1920x1080 a 25 fps, nessuna traccia
    /// (le aggiunge chi chiama o `demo_project`).
    pub fn new(name: &str) -> Self {
        Self {
            version: PROJECT_VERSION,
            name: name.to_owned(),
            timeline: Timeline::new(name, fps_25(), 1920, 1080),
            media_pool: Vec::new(),
        }
    }

    /// Aggiunge un media al pool con id automatico; restituisce l'id.
    pub fn add_media(&mut self, name: &str, path: &str, kind: &str,
                     duration: f32) -> u64 {
        let id = self.media_pool.iter().map(|m| m.id).max().unwrap_or(0) + 1;
        self.media_pool.push(MediaItem::new(id, name, path, kind, duration));
        id
    }

    /// Aggiunge un `MediaItem` già compilato (id 0 = automatico).
    pub fn add_media_item(&mut self, mut item: MediaItem) -> u64 {
        if item.id == 0 {
            item.id = self.media_pool.iter().map(|m| m.id).max().unwrap_or(0) + 1;
        }
        let id = item.id;
        self.media_pool.push(item);
        id
    }

    pub fn find_media(&self, id: u64) -> Option<&MediaItem> {
        self.media_pool.iter().find(|m| m.id == id)
    }

    /// Nome file autosave: `base.autosave-<unix_secs>.vtoolproj`.
    /// Un'eventuale estensione `.vtoolproj`/`.json` di `base` è rimossa;
    /// eventuali directory nel percorso sono conservate.
    pub fn autosave_filename(base: &str, unix_secs: u64) -> String {
        let stem = base
            .strip_suffix(".vtoolproj")
            .or_else(|| base.strip_suffix(".json"))
            .unwrap_or(base);
        let stem = if stem.is_empty() { "progetto" } else { stem };
        format!("{stem}.autosave-{unix_secs}.vtoolproj")
    }

    pub fn to_json_string(&self) -> String {
        json::stringify_pretty(&self.to_json())
    }

    pub fn to_json(&self) -> Json {
        json::obj(vec![
            ("format", json::s("vtoolproj")),
            ("version", json::n(self.version as f64)),
            ("name", json::s(&self.name)),
            ("timeline", timeline_to_json(&self.timeline)),
            ("media_pool", Json::Arr(
                self.media_pool.iter().map(media_to_json).collect())),
        ])
    }

    pub fn from_json_string(text: &str) -> Result<Project, String> {
        let root = json::parse(text)
            .map_err(|e| format!("progetto non valido: {e}"))?;
        if !matches!(root, Json::Obj(_)) {
            return Err("progetto non valido: radice non è un oggetto".to_owned());
        }
        let version = root.get("version")
            .and_then(|v| v.as_f64())
            .map_or(PROJECT_VERSION, |v| v.max(0.0) as u32);
        // Versioni future: lettura tentata comunque (campi ignoti ignorati).
        let name = get_str(root.get("name"), "Progetto").to_owned();
        let timeline = match root.get("timeline") {
            Some(node) => timeline_from_json(node, &name),
            None => Timeline::new(&name, fps_25(), 1920, 1080),
        };
        let media_pool = root.get("media_pool")
            .and_then(|m| m.as_arr())
            .map(|items| items.iter().map(media_from_json).collect())
            .unwrap_or_default();
        Ok(Project { version, name, timeline, media_pool })
    }
}

// ------------------------------------------------------------- serializing

fn get_f32(value: Option<&Json>, default: f32) -> f32 {
    value.and_then(|v| v.as_f64()).map_or(default, |n| n as f32)
}

fn get_str<'a>(value: Option<&'a Json>, default: &'a str) -> &'a str {
    value.and_then(|v| v.as_str()).unwrap_or(default)
}

fn get_bool(value: Option<&Json>, default: bool) -> bool {
    value.and_then(|v| v.as_bool()).unwrap_or(default)
}

fn get_u64(value: Option<&Json>, default: u64) -> u64 {
    value.and_then(|v| v.as_f64())
        .filter(|n| *n >= 0.0)
        .map_or(default, |n| n as u64)
}

fn anim_to_json(prop: &AnimProp) -> Json {
    json::obj(vec![
        ("name", json::s(&prop.name)),
        ("default", json::n(prop.default as f64)),
        ("keys", Json::Arr(prop.keys.iter().map(|key| {
            json::obj(vec![
                ("time", json::n(key.time as f64)),
                ("value", json::n(key.value as f64)),
                ("interp", json::s(key.interp.as_str())),
                ("in", Json::Arr(vec![json::n(key.in_handle.0 as f64),
                                      json::n(key.in_handle.1 as f64)])),
                ("out", Json::Arr(vec![json::n(key.out_handle.0 as f64),
                                       json::n(key.out_handle.1 as f64)])),
            ])
        }).collect())),
    ])
}

fn anim_from_json(value: Option<&Json>, fallback_name: &str, default: f32) -> AnimProp {
    let mut prop = AnimProp::new(fallback_name, default);
    let Some(value) = value else { return prop };
    prop.name = get_str(value.get("name"), fallback_name).to_owned();
    prop.default = get_f32(value.get("default"), default);
    if let Some(keys) = value.get("keys").and_then(|k| k.as_arr()) {
        for key in keys {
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
                get_f32(key.get("time"), 0.0),
                get_f32(key.get("value"), prop.default),
                interp,
                handle("in", (-1.0 / 3.0, -1.0 / 3.0)),
                handle("out", (1.0 / 3.0, 1.0 / 3.0)),
            );
        }
    }
    prop
}

fn clip_to_json(clip: &Clip) -> Json {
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
        ("opacity", anim_to_json(&clip.opacity)),
        ("position_x", anim_to_json(&clip.position_x)),
        ("position_y", anim_to_json(&clip.position_y)),
        ("scale", anim_to_json(&clip.scale)),
        ("rotation", anim_to_json(&clip.rotation)),
        ("gain_db", anim_to_json(&clip.gain_db)),
        ("pan", anim_to_json(&clip.pan)),
        ("speed_prop", anim_to_json(&clip.speed_prop)),
        ("effects", Json::Arr(clip.effects.iter().map(|fx| {
            json::obj(vec![
                ("kind", json::s(&fx.kind)),
                ("amount", json::n(fx.amount as f64)),
                ("amount2", json::n(fx.amount2 as f64)),
                ("enabled", json::b(fx.enabled)),
            ])
        }).collect())),
        ("children", Json::Arr(clip.children.iter().map(clip_to_json).collect())),
    ])
}

fn clip_from_json(value: &Json) -> Clip {
    let kind = value.get("kind").and_then(|k| k.as_str())
        .and_then(ClipKind::from_str)
        .unwrap_or(ClipKind::Media);
    let mut clip = Clip::new(
        get_u64(value.get("id"), 0),
        get_str(value.get("name"), ""),
        kind,
        get_f32(value.get("start"), 0.0),
        get_f32(value.get("duration"), 0.0),
    );
    clip.source_in = get_f32(value.get("source_in"), 0.0);
    clip.speed = get_f32(value.get("speed"), 1.0);
    clip.enabled = get_bool(value.get("enabled"), true);
    clip.linked = value.get("linked")
        .and_then(|v| v.as_f64())
        .filter(|n| *n >= 0.0)
        .map(|n| n as u64);
    if let Some(color) = value.get("color").and_then(|c| c.as_arr()) {
        for (i, component) in color.iter().take(4).enumerate() {
            clip.color[i] = component.as_f64().unwrap_or(1.0) as f32;
        }
    }
    clip.text = get_str(value.get("text"), "").to_owned();
    clip.media_ref = get_str(value.get("media_ref"), "").to_owned();
    clip.blend = get_str(value.get("blend"), "normal").to_owned();
    clip.opacity = anim_from_json(value.get("opacity"), "opacity", 1.0);
    clip.position_x = anim_from_json(value.get("position_x"), "position_x", 0.0);
    clip.position_y = anim_from_json(value.get("position_y"), "position_y", 0.0);
    clip.scale = anim_from_json(value.get("scale"), "scale", 1.0);
    clip.rotation = anim_from_json(value.get("rotation"), "rotation", 0.0);
    clip.gain_db = anim_from_json(value.get("gain_db"), "gain_db", 0.0);
    clip.pan = anim_from_json(value.get("pan"), "pan", 0.0);
    clip.speed_prop = anim_from_json(value.get("speed_prop"), "speed", 1.0);
    if let Some(effects) = value.get("effects").and_then(|e| e.as_arr()) {
        for fx in effects {
            let mut spec = EffectSpec::new(
                get_str(fx.get("kind"), ""),
                get_f32(fx.get("amount"), 0.0),
            ).with_amount2(get_f32(fx.get("amount2"), 0.0));
            spec.enabled = get_bool(fx.get("enabled"), true);
            clip.effects.push(spec);
        }
    }
    if let Some(children) = value.get("children").and_then(|c| c.as_arr()) {
        clip.children = children.iter().map(clip_from_json).collect();
    }
    clip
}

fn timeline_to_json(tl: &Timeline) -> Json {
    json::obj(vec![
        ("name", json::s(&tl.name)),
        ("fps", json::obj(vec![
            ("num", json::n(tl.fps.num as f64)),
            ("den", json::n(tl.fps.den as f64)),
        ])),
        ("width", json::n(tl.width as f64)),
        ("height", json::n(tl.height as f64)),
        ("playhead", json::n(tl.playhead as f64)),
        ("markers", Json::Arr(tl.markers.iter().map(|marker| {
            json::obj(vec![
                ("time", json::n(marker.time as f64)),
                ("name", json::s(&marker.name)),
                ("color", json::s(&marker.color)),
                ("note", json::s(&marker.note)),
            ])
        }).collect())),
        ("tracks", Json::Arr(tl.tracks.iter().map(|track| {
            json::obj(vec![
                ("id", json::n(track.id as f64)),
                ("name", json::s(&track.name)),
                ("kind", json::s(track.kind.as_str())),
                ("muted", json::b(track.muted)),
                ("solo", json::b(track.solo)),
                ("locked", json::b(track.locked)),
                ("gain_db", json::n(track.gain_db as f64)),
                ("pan", json::n(track.pan as f64)),
                ("transitions", Json::Arr(track.transitions.iter().map(|tr| {
                    json::obj(vec![
                        ("id", json::n(tr.id as f64)),
                        ("kind", json::s(tr.kind.as_str())),
                        ("at", json::n(tr.at as f64)),
                        ("duration", json::n(tr.duration as f64)),
                    ])
                }).collect())),
                ("clips", Json::Arr(track.clips.iter().map(clip_to_json).collect())),
            ])
        }).collect())),
    ])
}

fn timeline_from_json(value: &Json, fallback_name: &str) -> Timeline {
    let fps = match value.get("fps") {
        Some(node) => Rational::new(
            get_f32(node.get("num"), 25.0) as i64,
            get_f32(node.get("den"), 1.0) as i64,
        ),
        None => fps_25(),
    };
    let mut tl = Timeline::new(
        get_str(value.get("name"), fallback_name),
        fps,
        get_u64(value.get("width"), 1920) as u32,
        get_u64(value.get("height"), 1080) as u32,
    );
    tl.playhead = get_f32(value.get("playhead"), 0.0);
    if let Some(markers) = value.get("markers").and_then(|m| m.as_arr()) {
        for marker in markers {
            tl.markers.push(Marker {
                time: get_f32(marker.get("time"), 0.0),
                name: get_str(marker.get("name"), "").to_owned(),
                color: get_str(marker.get("color"), "red").to_owned(),
                note: get_str(marker.get("note"), "").to_owned(),
            });
        }
    }
    if let Some(tracks) = value.get("tracks").and_then(|t| t.as_arr()) {
        for node in tracks {
            let kind = node.get("kind").and_then(|k| k.as_str())
                .and_then(TrackKind::from_str)
                .unwrap_or(TrackKind::Video);
            let mut track = Track::new(
                get_u64(node.get("id"), 0),
                get_str(node.get("name"), ""),
                kind,
            );
            track.muted = get_bool(node.get("muted"), false);
            track.solo = get_bool(node.get("solo"), false);
            track.locked = get_bool(node.get("locked"), false);
            track.gain_db = get_f32(node.get("gain_db"), 0.0);
            track.pan = get_f32(node.get("pan"), 0.0);
            if let Some(transitions) =
                node.get("transitions").and_then(|t| t.as_arr())
            {
                for tr in transitions {
                    track.transitions.push(Transition {
                        id: get_u64(tr.get("id"), 0),
                        kind: tr.get("kind").and_then(|k| k.as_str())
                            .and_then(TransitionKind::from_str)
                            .unwrap_or(TransitionKind::CrossDissolve),
                        at: get_f32(tr.get("at"), 0.0),
                        duration: get_f32(tr.get("duration"), 0.0),
                    });
                }
            }
            if let Some(clips) = node.get("clips").and_then(|c| c.as_arr()) {
                track.clips = clips.iter().map(clip_from_json).collect();
            }
            track.sort_clips();
            tl.tracks.push(track);
        }
    }
    tl
}

fn media_to_json(item: &MediaItem) -> Json {
    json::obj(vec![
        ("id", json::n(item.id as f64)),
        ("name", json::s(&item.name)),
        ("path", json::s(&item.path)),
        ("kind", json::s(&item.kind)),
        ("duration", json::n(item.duration as f64)),
        ("width", json::n(item.width as f64)),
        ("height", json::n(item.height as f64)),
        ("sample_rate", json::n(item.sample_rate as f64)),
        ("channels", json::n(item.channels as f64)),
    ])
}

fn media_from_json(value: &Json) -> MediaItem {
    MediaItem {
        id: get_u64(value.get("id"), 0),
        name: get_str(value.get("name"), "").to_owned(),
        path: get_str(value.get("path"), "").to_owned(),
        kind: get_str(value.get("kind"), "video").to_owned(),
        duration: get_f32(value.get("duration"), 0.0),
        width: get_u64(value.get("width"), 0) as u32,
        height: get_u64(value.get("height"), 0) as u32,
        sample_rate: get_u64(value.get("sample_rate"), 0) as u32,
        channels: get_u64(value.get("channels"), 0) as u32,
    }
}

// ------------------------------------------------------------------ preset

/// Preset di proprietà applicabile a una clip: sostituisce opacity/scale/
/// rotation (con eventuali fade keyframed) e la lista effetti.
#[derive(Clone, Debug, PartialEq)]
pub struct PropertyPreset {
    pub name: String,
    pub opacity: f32,
    pub scale: f32,
    pub rotation: f32,
    pub effects: Vec<EffectSpec>,
    /// Se > 0, l'opacità sale da 0 a `opacity` in questi secondi.
    pub fade_in_secs: f32,
    /// Se > 0, l'opacità scende a 0 negli ultimi secondi della clip.
    pub fade_out_secs: f32,
}

impl PropertyPreset {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_owned(),
            opacity: 1.0,
            scale: 1.0,
            rotation: 0.0,
            effects: Vec::new(),
            fade_in_secs: 0.0,
            fade_out_secs: 0.0,
        }
    }

    pub fn apply_to(&self, clip: &mut Clip) {
        clip.opacity.clear();
        clip.opacity.default = self.opacity;
        if self.fade_in_secs > 0.0 {
            clip.opacity.set_key(0.0, 0.0, Interp::EaseOut);
            clip.opacity.set_key(self.fade_in_secs, self.opacity, Interp::Linear);
        }
        if self.fade_out_secs > 0.0 && clip.duration > self.fade_out_secs {
            if !clip.opacity.has_keys() {
                clip.opacity.set_key(0.0, self.opacity, Interp::Linear);
            }
            clip.opacity.set_key(clip.duration - self.fade_out_secs,
                                 self.opacity, Interp::EaseIn);
            clip.opacity.set_key(clip.duration, 0.0, Interp::Linear);
        }
        clip.scale.clear();
        clip.scale.default = self.scale;
        clip.rotation.clear();
        clip.rotation.default = self.rotation;
        clip.effects = self.effects.clone();
    }
}

/// Preset integrati: fade, punch-in, grade bianco/nero, glow morbido,
/// inquadratura inclinata.
pub fn builtin_presets() -> Vec<PropertyPreset> {
    let mut fade_in = PropertyPreset::new("fade_in");
    fade_in.fade_in_secs = 0.6;
    fade_in.fade_out_secs = 0.6;

    let mut punch_in = PropertyPreset::new("punch_in");
    punch_in.scale = 1.18;
    punch_in.effects = vec![EffectSpec::new("sharpen", 0.35)];

    let mut bw_grade = PropertyPreset::new("bw_grade");
    // grade: amount = esposizione, amount2 = saturazione (0 = bianco/nero).
    bw_grade.effects = vec![
        EffectSpec::new("grade", 1.05).with_amount2(0.0),
        EffectSpec::new("grain", 0.15),
        EffectSpec::new("vignette", 0.35),
    ];

    let mut soft_glow = PropertyPreset::new("soft_glow");
    soft_glow.effects = vec![
        EffectSpec::new("blur", 2.0),
        EffectSpec::new("bloom", 0.6).with_amount2(0.7),
    ];

    let mut dutch_angle = PropertyPreset::new("dutch_angle");
    dutch_angle.rotation = -4.0;
    dutch_angle.scale = 1.1;

    vec![fade_in, punch_in, bw_grade, soft_glow, dutch_angle]
}

// -------------------------------------------------------------------- demo

/// Progetto demo ricco e deterministico (~12s, 1920x1080, 25 fps):
/// titoli, adjustment + solido nero, 3 clip video con 2 transizioni,
/// musica con fade-out, voce linkata alla clip centrale, marker nominati,
/// keyframe opacity/position/scale, effetti blur/bloom/grade/vignette/grain.
pub fn demo_project() -> Project {
    let mut project = Project::new("Demo VTool");
    let tl = &mut project.timeline;
    tl.name = "Demo VTool".to_owned();

    // Ordine tracce: indice 0 = piu' in basso (convenzione render/OTIO:
    // la prima traccia dello stack e' quella sotto). Audio, poi V1, V2, V3.
    let a1 = tl.add_track(TrackKind::Audio, "A1 Musica");
    let a2 = tl.add_track(TrackKind::Audio, "A2 Voce");
    let v1 = tl.add_track(TrackKind::Video, "V1 Video principale");
    let v2 = tl.add_track(TrackKind::Adjustment, "V2 Overlay");
    let v3 = tl.add_track(TrackKind::Title, "V3 Titoli");

    // --- V1: tre clip consecutive 0-4, 4-8, 8-12
    let mut apertura = Clip::new(0, "Apertura città", ClipKind::Media, 0.0, 4.0);
    apertura.media_ref = "media/citta.mp4".to_owned();
    apertura.source_in = 2.0;
    apertura.opacity.set_key(0.0, 0.0, Interp::EaseOut);
    apertura.opacity.set_key(0.5, 1.0, Interp::Linear);
    apertura.scale.set_key(0.0, 1.0, Interp::EaseInOut);
    apertura.scale.set_key(4.0, 1.08, Interp::Linear);
    apertura.position_x.set_key(0.0, -12.0, Interp::EaseInOut);
    apertura.position_x.set_key(4.0, 12.0, Interp::Linear);
    apertura.effects = vec![
        EffectSpec::new("grade", 1.08).with_amount2(1.1),
        EffectSpec::new("vignette", 0.35),
    ];
    tl.add_clip(v1, apertura);

    let mut dettaglio = Clip::new(0, "Dettaglio mani", ClipKind::Media, 4.0, 4.0);
    dettaglio.media_ref = "media/mani.mp4".to_owned();
    dettaglio.source_in = 10.0;
    dettaglio.opacity.set_key(0.0, 0.85, Interp::EaseInOut);
    dettaglio.opacity.set_key(0.4, 1.0, Interp::Linear);
    dettaglio.position_y.set_key(0.0, 18.0, Interp::EaseOut);
    dettaglio.position_y.set_key(1.2, 0.0, Interp::Linear);
    dettaglio.scale.set_key(0.0, 1.12, Interp::EaseInOut);
    dettaglio.scale.set_key(4.0, 1.0, Interp::Linear);
    dettaglio.effects = vec![
        EffectSpec::new("bloom", 0.55).with_amount2(0.7),
        EffectSpec::new("blur", 1.5),
        EffectSpec::new("grain", 0.12),
    ];
    let dettaglio_id = tl.add_clip(v1, dettaglio);

    let mut chiusura = Clip::new(0, "Chiusura tramonto", ClipKind::Media, 8.0, 4.0);
    chiusura.media_ref = "media/tramonto.mp4".to_owned();
    chiusura.source_in = 5.0;
    chiusura.effects = vec![
        EffectSpec::new("grade", 1.02).with_amount2(1.25),
        EffectSpec::new("vignette", 0.5),
        EffectSpec::new("grain", 0.18),
    ];
    tl.add_clip(v1, chiusura);

    let dissolve_id = tl.next_id();
    tl.tracks[v1].transitions.push(Transition::new(
        dissolve_id, TransitionKind::CrossDissolve, 4.0, 0.8));
    let dip_id = tl.next_id();
    tl.tracks[v1].transitions.push(Transition::new(
        dip_id, TransitionKind::DipToBlack, 8.0, 1.0));

    // --- V2: adjustment globale + solido nero in chiusura (fade to black)
    let mut grade = Clip::new(0, "Grade globale", ClipKind::Adjustment, 1.0, 9.0);
    grade.effects = vec![
        EffectSpec::new("grade", 1.03).with_amount2(1.05),
        EffectSpec::new("vignette", 0.25),
    ];
    tl.add_clip(v2, grade);
    let mut nero = Clip::new(0, "Solido nero", ClipKind::Solid, 10.0, 2.0);
    nero.color = [0.0, 0.0, 0.0, 1.0];
    nero.opacity.set_key(0.0, 0.0, Interp::EaseIn);
    nero.opacity.set_key(2.0, 1.0, Interp::Linear);
    tl.add_clip(v2, nero);

    // --- V3: titoli
    let mut titolo = Clip::new(0, "Titolo principale", ClipKind::Title, 0.5, 3.0);
    titolo.text = "VTOOL\nMontaggio demo".to_owned();
    titolo.color = [1.0, 1.0, 1.0, 1.0];
    titolo.opacity.set_key(0.0, 0.0, Interp::EaseOut);
    titolo.opacity.set_key(0.4, 1.0, Interp::Linear);
    titolo.opacity.set_key(2.6, 1.0, Interp::EaseIn);
    titolo.opacity.set_key(3.0, 0.0, Interp::Linear);
    titolo.position_y.set_key(0.0, 24.0, Interp::EaseOut);
    titolo.position_y.set_key(0.6, 0.0, Interp::Linear);
    tl.add_clip(v3, titolo);
    let mut fine = Clip::new(0, "Titolo finale", ClipKind::Title, 8.5, 3.0);
    fine.text = "Fine".to_owned();
    fine.opacity.set_key(0.0, 0.0, Interp::EaseOut);
    fine.opacity.set_key(0.5, 1.0, Interp::Linear);
    tl.add_clip(v3, fine);

    // --- A1: musica 0-12 con fade-out, A2: voce linkata alla clip centrale
    let mut musica = Clip::new(0, "Colonna sonora", ClipKind::Media, 0.0, 12.0);
    musica.media_ref = "media/musica.wav".to_owned();
    musica.gain_db.set_key(0.0, -6.0, Interp::Linear);
    musica.gain_db.set_key(10.0, -6.0, Interp::EaseIn);
    musica.gain_db.set_key(12.0, -30.0, Interp::Linear);
    tl.add_clip(a1, musica);

    let mut voce = Clip::new(0, "Voce fuori campo", ClipKind::Media, 4.0, 4.0);
    voce.media_ref = "media/voce.wav".to_owned();
    voce.gain_db.set_key(0.0, 0.0, Interp::Linear);
    voce.gain_db.set_key(4.0, -3.0, Interp::Linear);
    voce.pan.default = -0.1;
    let voce_id = tl.add_clip(a2, voce);
    tl.link_clips(dettaglio_id, voce_id);

    // --- Marker nominati
    let mut inizio = Marker::new(0.0, "Inizio");
    inizio.color = "green".to_owned();
    inizio.note = "Apertura città".to_owned();
    tl.add_marker_full(inizio);
    let mut dissolvenza = Marker::new(4.0, "Dissolvenza");
    dissolvenza.color = "blue".to_owned();
    dissolvenza.note = "Cross dissolve + ingresso voce".to_owned();
    tl.add_marker_full(dissolvenza);
    let mut atto = Marker::new(8.0, "Atto finale");
    atto.color = "orange".to_owned();
    tl.add_marker_full(atto);
    let mut chiusura_marker = Marker::new(11.5, "Chiusura");
    chiusura_marker.color = "red".to_owned();
    chiusura_marker.note = "Fade to black quasi completo".to_owned();
    tl.add_marker_full(chiusura_marker);

    // --- Media pool coerente con i media_ref
    let mut citta = MediaItem::new(0, "citta.mp4", "media/citta.mp4", "video", 18.0);
    citta.width = 1920;
    citta.height = 1080;
    project.add_media_item(citta);
    let mut mani = MediaItem::new(0, "mani.mp4", "media/mani.mp4", "video", 22.0);
    mani.width = 1920;
    mani.height = 1080;
    project.add_media_item(mani);
    let mut tramonto =
        MediaItem::new(0, "tramonto.mp4", "media/tramonto.mp4", "video", 15.0);
    tramonto.width = 1920;
    tramonto.height = 1080;
    project.add_media_item(tramonto);
    let mut musica_item =
        MediaItem::new(0, "musica.wav", "media/musica.wav", "audio", 12.0);
    musica_item.sample_rate = 48000;
    musica_item.channels = 2;
    project.add_media_item(musica_item);
    let mut voce_item =
        MediaItem::new(0, "voce.wav", "media/voce.wav", "audio", 6.0);
    voce_item.sample_rate = 48000;
    voce_item.channels = 1;
    project.add_media_item(voce_item);

    project
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::fps_2997;

    fn close(a: f32, b: f32) -> bool { (a - b).abs() < 1e-4 }

    #[test]
    fn demo_project_structure() {
        let project = demo_project();
        let tl = &project.timeline;
        assert_eq!(tl.width, 1920);
        assert_eq!(tl.height, 1080);
        assert_eq!(tl.fps, fps_25());
        assert!(close(tl.duration(), 12.0), "durata {}", tl.duration());
        assert_eq!(tl.tracks.len(), 5);
        assert_eq!(tl.tracks[0].kind, TrackKind::Audio);
        assert_eq!(tl.tracks[1].kind, TrackKind::Audio);
        assert_eq!(tl.tracks[2].name, "V1 Video principale");
        assert_eq!(tl.tracks[3].kind, TrackKind::Adjustment);
        assert_eq!(tl.tracks[4].name, "V3 Titoli");
        assert_eq!(tl.tracks[4].kind, TrackKind::Title);

        let v1 = &tl.tracks[2];
        assert_eq!(v1.clips.len(), 3);
        assert!(close(v1.clips[0].start, 0.0));
        assert!(close(v1.clips[1].start, 4.0));
        assert!(close(v1.clips[2].start, 8.0));
        assert_eq!(v1.transitions.len(), 2);
        assert_eq!(v1.transitions[0].kind, TransitionKind::CrossDissolve);
        assert_eq!(v1.transitions[1].kind, TransitionKind::DipToBlack);

        // Keyframe opacity/position/scale su almeno due clip V1.
        assert!(v1.clips[0].opacity.has_keys());
        assert!(v1.clips[0].scale.has_keys());
        assert!(v1.clips[0].position_x.has_keys());
        assert!(v1.clips[1].position_y.has_keys());
        assert!(v1.clips[1].scale.has_keys());

        // Effetti richiesti presenti da qualche parte.
        let mut kinds: Vec<&str> = Vec::new();
        for track in &tl.tracks {
            for clip in &track.clips {
                for fx in &clip.effects {
                    kinds.push(&fx.kind);
                }
            }
        }
        for expected in ["blur", "bloom", "grade", "vignette", "grain"] {
            assert!(kinds.contains(&expected), "effetto {expected} mancante");
        }

        // Titolo con testo, solido nero, voce linkata alla clip centrale.
        let title = &tl.tracks[4].clips[0];
        assert_eq!(title.kind, ClipKind::Title);
        assert!(title.text.contains("VTOOL"));
        let solid = tl.tracks[3].clips.iter()
            .find(|c| c.kind == ClipKind::Solid).unwrap();
        assert_eq!(solid.color, [0.0, 0.0, 0.0, 1.0]);
        let voice = &tl.tracks[1].clips[0];
        assert_eq!(voice.linked, Some(v1.clips[1].id));
        assert_eq!(v1.clips[1].linked, Some(voice.id));
        assert!(voice.gain_db.has_keys());
        assert!(tl.tracks[0].clips[0].gain_db.has_keys(), "fade musica");

        let markers = tl.markers_sorted();
        assert_eq!(markers.len(), 4);
        assert_eq!(markers[0].name, "Inizio");
        assert_eq!(markers[3].name, "Chiusura");
        assert_eq!(project.media_pool.len(), 5);
        assert!(tl.validate().is_empty(), "{:?}", tl.validate());
        // Deterministica: due generazioni identiche.
        assert_eq!(demo_project().to_json_string(), project.to_json_string());
    }

    #[test]
    fn project_round_trip_demo() {
        let project = demo_project();
        let text = project.to_json_string();
        assert!(text.contains("\"format\": \"vtoolproj\""));
        let restored = Project::from_json_string(&text).unwrap();
        assert_eq!(restored.version, PROJECT_VERSION);
        assert_eq!(restored.name, project.name);
        assert_eq!(restored.media_pool, project.media_pool);
        assert_eq!(restored.timeline.tracks.len(), 5);
        // Confronto completo via ri-serializzazione (float esatti in JSON).
        assert_eq!(restored.to_json_string(), text);
        let voice = &restored.timeline.tracks[1].clips[0];
        assert_eq!(voice.linked,
                   Some(restored.timeline.tracks[2].clips[1].id));
    }

    #[test]
    fn project_round_trip_compound_and_bezier() {
        let mut project = Project::new("Compound test");
        project.timeline.fps = fps_2997();
        let v = project.timeline.add_track(TrackKind::Video, "V1");
        let mut a = Clip::new(0, "a", ClipKind::Media, 0.0, 2.0);
        a.blend = "screen".to_owned();
        a.color = [0.2, 0.4, 0.6, 0.8];
        a.opacity.set_key_with_handles(0.0, 0.0, Interp::Bezier,
                                       (-0.1, -0.2), (0.7, 0.1));
        a.opacity.set_key(2.0, 1.0, Interp::Linear);
        let a_id = project.timeline.add_clip(v, a);
        let b_id = project.timeline.add_clip(
            v, Clip::new(0, "b", ClipKind::Title, 2.0, 2.0));
        project.timeline.find_clip_mut(b_id).unwrap().1.text = "ciao".to_owned();
        let compound = project.timeline.compound_clips(v, &[a_id, b_id], "gruppo")
            .unwrap();
        project.timeline.playhead = 1.5;

        let restored = Project::from_json_string(&project.to_json_string()).unwrap();
        assert_eq!(restored.timeline.fps, fps_2997());
        assert!(close(restored.timeline.playhead, 1.5));
        let (_, comp) = restored.timeline.find_clip(compound).unwrap();
        assert_eq!(comp.kind, ClipKind::Compound);
        assert_eq!(comp.children.len(), 2);
        let child = &comp.children[0];
        assert_eq!(child.blend, "screen");
        assert_eq!(child.color, [0.2, 0.4, 0.6, 0.8]);
        let key = child.opacity.key_at(0.0).unwrap();
        assert_eq!(key.interp, Interp::Bezier);
        assert_eq!(key.out_handle, (0.7, 0.1));
        assert_eq!(comp.children[1].text, "ciao");
    }

    #[test]
    fn autosave_filename_rules() {
        assert_eq!(Project::autosave_filename("film", 123),
                   "film.autosave-123.vtoolproj");
        assert_eq!(Project::autosave_filename("film.vtoolproj", 123),
                   "film.autosave-123.vtoolproj");
        assert_eq!(Project::autosave_filename("progetti/film.json", 42),
                   "progetti/film.autosave-42.vtoolproj");
        assert_eq!(Project::autosave_filename("", 7),
                   "progetto.autosave-7.vtoolproj");
    }

    #[test]
    fn add_media_ids_and_lookup() {
        let mut project = Project::new("pool");
        let first = project.add_media("a.mp4", "media/a.mp4", "video", 10.0);
        let second = project.add_media("b.wav", "media/b.wav", "audio", 5.0);
        assert_ne!(first, second);
        assert_eq!(project.find_media(second).unwrap().kind, "audio");
        assert!(project.find_media(999).is_none());
    }

    #[test]
    fn presets_apply() {
        let presets = builtin_presets();
        let names: Vec<&str> = presets.iter().map(|p| p.name.as_str()).collect();
        for expected in ["fade_in", "punch_in", "bw_grade"] {
            assert!(names.contains(&expected), "preset {expected}");
        }
        let mut clip = Clip::new(1, "x", ClipKind::Media, 0.0, 4.0);
        let fade = presets.iter().find(|p| p.name == "fade_in").unwrap();
        fade.apply_to(&mut clip);
        assert!(close(clip.opacity.value_at(0.0), 0.0));
        assert!(close(clip.opacity.value_at(2.0), 1.0));
        assert!(close(clip.opacity.value_at(4.0), 0.0), "fade out finale");

        let bw = presets.iter().find(|p| p.name == "bw_grade").unwrap();
        bw.apply_to(&mut clip);
        let grade = clip.effects.iter().find(|fx| fx.kind == "grade").unwrap();
        assert_eq!(grade.amount2, 0.0, "saturazione zero = B/N");
        assert!(!clip.opacity.has_keys(), "preset senza fade azzera i key");

        let punch = presets.iter().find(|p| p.name == "punch_in").unwrap();
        punch.apply_to(&mut clip);
        assert!(close(clip.scale.default, 1.18));
        assert!(close(clip.scale.value_at(1.0), 1.18));
    }

    #[test]
    fn from_json_tolerant_and_errors() {
        assert!(Project::from_json_string("non json").is_err());
        assert!(Project::from_json_string("[1,2]").is_err());
        // Oggetto minimo: default sensati.
        let minimal = Project::from_json_string(r#"{"name":"Minimo"}"#).unwrap();
        assert_eq!(minimal.name, "Minimo");
        assert_eq!(minimal.timeline.width, 1920);
        assert_eq!(minimal.timeline.tracks.len(), 0);
        // Campi ignoti e versione futura tollerati.
        let future = Project::from_json_string(
            r#"{"version":99,"name":"Futuro","campo_nuovo":{"x":1},
                "timeline":{"name":"T","tracks":[]}}"#).unwrap();
        assert_eq!(future.version, 99);
        assert_eq!(future.timeline.name, "T");
    }
}
