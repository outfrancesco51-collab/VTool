//! Node compositing originale VTool (MIT), zero dipendenze, core+alloc.
//!
//! Grafo a nodi vero in stile compositori professionali (concetto
//! pubblico, nessun codice copiato da Venturi/Adobe/Nuke): porte tipate
//! (Image/Alpha/Mask/Number/Color), validazione connessioni con
//! rifiuto di cicli (DFS di raggiungibilità), ordine topologico
//! (Kahn deterministico), valutazione ricorsiva con cache per nodo e
//! serializzazione JSON round-trip.
//!
//! Convenzioni:
//! - Le porte Alpha/Mask trasportano un'immagine il cui canale alpha
//!   È la maschera (0..1); Alpha e Mask sono intercambiabili, gli
//!   altri tipi richiedono corrispondenza esatta.
//! - Porte Number/Color esistono per la UI/validazione tipata: il
//!   valore effettivo resta nei `params`/`color` del nodo (nessun
//!   nodo sorgente numerico/colore in questa versione).
//! - Un solo collegamento per porta di input: il secondo è un errore
//!   esplicito (disconnect prima), mai sostituzione silenziosa.
//! - Cache: una entry per nodo, chiave FNV-1a su id, kind, params
//!   quantizzati a 1e-3, text, effect, colore quantizzato, tempo
//!   quantizzato al centesimo, dimensioni e chiavi degli input
//!   (ricorsive: cambiare un parametro a monte invalida a valle).
//!   Posizione x/y UI esclusa dalla chiave (non cambia i pixel).
//! - MediaPlaceholder NON decodifica media: pattern procedurale
//!   deterministico dal nome (o green-screen sintetico con
//!   param `greenscreen=1`), dichiarato placeholder.
//! - Transform3D qui è un'approssimazione 2.5D (foreshortening +
//!   keystone); il 3D vero con camera/luci è in `scene3d.rs`.

use alloc::{format, string::String, vec, vec::Vec};
use crate::color::{grade_image, LiftGammaGain};
use crate::effects::{chroma_key, drop_shadow, film_grain, fractal_noise,
                     gaussian_blur, gradient_image, lens_flare, solid_image,
                     title_image, transform_clip_image, GradientKind};
use crate::json::{self, Json};
use crate::{apply_effect, blend_pixel, clamp01, lerp, sin_approx,
            BlendMode, Effect, Mask, RgbaImage};

// ------------------------------------------------------------------ tipi

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PortType { Image, Alpha, Mask, Number, Color }

impl PortType {
    pub fn as_str(&self) -> &'static str {
        match self {
            PortType::Image => "image",
            PortType::Alpha => "alpha",
            PortType::Mask => "mask",
            PortType::Number => "number",
            PortType::Color => "color",
        }
    }
    /// Compatibilità output -> input: pari tipo, più Alpha<->Mask.
    pub fn compatible(from: PortType, to: PortType) -> bool {
        from == to
            || matches!((from, to),
                        (PortType::Alpha, PortType::Mask)
                        | (PortType::Mask, PortType::Alpha))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NodeKind {
    Solid, Title, MediaPlaceholder, Effect, ColorGrade, Keyer, Blur,
    Transform2D, Transform3D, Mask, Merge, Output,
}

impl NodeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            NodeKind::Solid => "solid",
            NodeKind::Title => "title",
            NodeKind::MediaPlaceholder => "media",
            NodeKind::Effect => "effect",
            NodeKind::ColorGrade => "grade",
            NodeKind::Keyer => "keyer",
            NodeKind::Blur => "blur",
            NodeKind::Transform2D => "transform2d",
            NodeKind::Transform3D => "transform3d",
            NodeKind::Mask => "mask",
            NodeKind::Merge => "merge",
            NodeKind::Output => "output",
        }
    }
    pub fn from_str(text: &str) -> Option<NodeKind> {
        Some(match text {
            "solid" => NodeKind::Solid,
            "title" => NodeKind::Title,
            "media" | "media_placeholder" => NodeKind::MediaPlaceholder,
            "effect" => NodeKind::Effect,
            "grade" | "color_grade" => NodeKind::ColorGrade,
            "keyer" => NodeKind::Keyer,
            "blur" => NodeKind::Blur,
            "transform2d" | "transform" => NodeKind::Transform2D,
            "transform3d" => NodeKind::Transform3D,
            "mask" => NodeKind::Mask,
            "merge" => NodeKind::Merge,
            "output" => NodeKind::Output,
            _ => return None,
        })
    }
    pub fn all() -> [NodeKind; 12] {
        [NodeKind::Solid, NodeKind::Title, NodeKind::MediaPlaceholder,
         NodeKind::Effect, NodeKind::ColorGrade, NodeKind::Keyer,
         NodeKind::Blur, NodeKind::Transform2D, NodeKind::Transform3D,
         NodeKind::Mask, NodeKind::Merge, NodeKind::Output]
    }
}

/// Porte di input per kind: (nome, tipo). Le porte `mask`, `amount`,
/// `color`, `opacity` sono opzionali; le altre sono obbligatorie
/// (vedi `required_inputs`).
pub fn input_ports(kind: NodeKind) -> Vec<(&'static str, PortType)> {
    use NodeKind as K;
    use PortType as P;
    match kind {
        K::Solid | K::Title => vec![("color", P::Color)],
        K::MediaPlaceholder => vec![],
        K::Effect | K::Blur => vec![("image", P::Image),
                                     ("mask", P::Mask),
                                     ("amount", P::Number)],
        K::ColorGrade | K::Transform2D | K::Transform3D | K::Mask =>
            vec![("image", P::Image), ("mask", P::Mask)],
        K::Keyer => vec![("image", P::Image)],
        K::Merge => vec![("a", P::Image), ("b", P::Image),
                          ("mask", P::Mask), ("opacity", P::Number)],
        K::Output => vec![("image", P::Image)],
    }
}

pub fn output_ports(kind: NodeKind) -> Vec<(&'static str, PortType)> {
    use NodeKind as K;
    use PortType as P;
    match kind {
        K::Output => vec![],
        K::Keyer => vec![("image", P::Image), ("alpha", P::Alpha)],
        K::Mask => vec![("image", P::Image), ("mask", P::Mask)],
        _ => vec![("image", P::Image)],
    }
}

/// Input senza i quali il nodo non è valutabile.
pub fn required_inputs(kind: NodeKind) -> Vec<&'static str> {
    use NodeKind as K;
    match kind {
        K::Solid | K::Title | K::MediaPlaceholder => vec![],
        K::Merge => vec!["a", "b"],
        _ => vec!["image"],
    }
}

// ------------------------------------------------------------------ nodo

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub id: u64,
    pub name: String,
    pub kind: NodeKind,
    /// Posizione nella UI a nodi (non influenza i pixel né la cache).
    pub x: f32,
    pub y: f32,
    pub params: Vec<(String, f32)>,
    /// Testo per Title / nome media per MediaPlaceholder.
    pub text: String,
    pub color: [f32; 4],
    /// Nome effetto per NodeKind::Effect (es. "glow", "grain").
    pub effect: String,
}

impl Node {
    pub fn new(id: u64, kind: NodeKind, name: &str) -> Self {
        Self { id, name: String::from(name), kind, x: 0.0, y: 0.0,
               params: Vec::new(), text: String::new(),
               color: [1.0, 1.0, 1.0, 1.0], effect: String::new() }
    }
    pub fn param(&self, name: &str, default: f32) -> f32 {
        self.params.iter().find(|(k, _)| k == name)
            .map(|(_, v)| *v).unwrap_or(default)
    }
    pub fn set_param(&mut self, name: &str, value: f32) {
        if let Some(slot) = self.params.iter_mut().find(|(k, _)| k == name) {
            slot.1 = value;
        } else {
            self.params.push((String::from(name), value));
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Connection {
    pub from_node: u64,
    pub from_port: String,
    pub to_node: u64,
    pub to_port: String,
}

// ------------------------------------------------------------------ grafo

#[derive(Clone, Debug, Default)]
pub struct NodeGraph {
    pub nodes: Vec<Node>,
    pub connections: Vec<Connection>,
    /// Cache per nodo: (id, chiave, immagine). Una entry per nodo:
    /// bounded in memoria, invalidata dal cambio chiave.
    cache: Vec<(u64, u64, RgbaImage)>,
    cache_hits: usize,
    cache_misses: usize,
}

impl NodeGraph {
    pub fn new() -> Self { Self::default() }

    /// Aggiunge un nodo. Se l'id è già usato ne assegna uno nuovo
    /// (max+1) e lo restituisce: gli id nel grafo restano univoci.
    pub fn add_node(&mut self, mut node: Node) -> u64 {
        if self.nodes.iter().any(|n| n.id == node.id) {
            node.id = self.nodes.iter().map(|n| n.id).max().unwrap_or(0) + 1;
        }
        let id = node.id;
        self.nodes.push(node);
        id
    }

    /// Rimuove nodo, tutte le sue connessioni e la sua entry cache.
    pub fn remove_node(&mut self, id: u64) -> bool {
        let before = self.nodes.len();
        self.nodes.retain(|n| n.id != id);
        if self.nodes.len() == before { return false; }
        self.connections.retain(|c| c.from_node != id && c.to_node != id);
        self.cache.retain(|(cid, _, _)| *cid != id);
        true
    }

    pub fn node(&self, id: u64) -> Option<&Node> {
        self.nodes.iter().find(|n| n.id == id)
    }
    pub fn node_mut(&mut self, id: u64) -> Option<&mut Node> {
        self.nodes.iter_mut().find(|n| n.id == id)
    }

    /// `start` raggiunge `goal` seguendo le connessioni in uscita?
    fn reaches(&self, start: u64, goal: u64) -> bool {
        let mut stack = vec![start];
        let mut seen: Vec<u64> = Vec::new();
        while let Some(cur) = stack.pop() {
            if cur == goal { return true; }
            if seen.contains(&cur) { continue; }
            seen.push(cur);
            for c in &self.connections {
                if c.from_node == cur { stack.push(c.to_node); }
            }
        }
        false
    }

    /// Collega output -> input con validazione completa: nodi e porte
    /// esistenti, tipi compatibili, porta input libera, niente
    /// auto-connessione, niente cicli.
    pub fn connect(&mut self, from: u64, from_port: &str,
                   to: u64, to_port: &str) -> Result<(), String> {
        if from == to {
            return Err(format!("auto-connessione rifiutata sul nodo {from}"));
        }
        let from_node = self.node(from)
            .ok_or_else(|| format!("nodo sorgente {from} inesistente"))?;
        let to_node = self.node(to)
            .ok_or_else(|| format!("nodo destinazione {to} inesistente"))?;
        let out_type = output_ports(from_node.kind).into_iter()
            .find(|(name, _)| *name == from_port).map(|(_, t)| t)
            .ok_or_else(|| format!("il nodo '{}' ({}) non ha output '{from_port}'",
                                   from_node.name, from_node.kind.as_str()))?;
        let in_type = input_ports(to_node.kind).into_iter()
            .find(|(name, _)| *name == to_port).map(|(_, t)| t)
            .ok_or_else(|| format!("il nodo '{}' ({}) non ha input '{to_port}'",
                                   to_node.name, to_node.kind.as_str()))?;
        if !PortType::compatible(out_type, in_type) {
            return Err(format!(
                "tipi incompatibili: {}.{from_port} è {} ma {}.{to_port} vuole {}",
                from_node.name, out_type.as_str(),
                to_node.name, in_type.as_str()));
        }
        if self.connections.iter()
            .any(|c| c.to_node == to && c.to_port == to_port) {
            return Err(format!(
                "input '{to_port}' del nodo '{}' già collegato: disconnect prima",
                to_node.name));
        }
        if self.reaches(to, from) {
            return Err(format!(
                "connessione rifiutata: creerebbe un ciclo ({} -> {})",
                from_node.name, to_node.name));
        }
        self.connections.push(Connection {
            from_node: from, from_port: String::from(from_port),
            to_node: to, to_port: String::from(to_port),
        });
        Ok(())
    }

    pub fn disconnect(&mut self, to: u64, to_port: &str) -> bool {
        let before = self.connections.len();
        self.connections.retain(|c| !(c.to_node == to && c.to_port == to_port));
        self.connections.len() != before
    }

    /// Ordine topologico (Kahn, deterministico per ordine di
    /// inserimento): ogni nodo dopo tutti i suoi input.
    pub fn topological_order(&self) -> Result<Vec<u64>, String> {
        let mut order: Vec<u64> = Vec::with_capacity(self.nodes.len());
        let mut done: Vec<u64> = Vec::new();
        // Ripeti passate in ordine di inserimento finché progredisce:
        // O(n*(n+e)) ma deterministico e senza hash map (no_std ok).
        loop {
            let mut progressed = false;
            for node in &self.nodes {
                if done.contains(&node.id) { continue; }
                let ready = self.connections.iter()
                    .filter(|c| c.to_node == node.id)
                    .all(|c| done.contains(&c.from_node)
                         || self.node(c.from_node).is_none());
                if ready {
                    done.push(node.id);
                    order.push(node.id);
                    progressed = true;
                }
            }
            if order.len() == self.nodes.len() { return Ok(order); }
            if !progressed {
                return Err(String::from(
                    "ciclo nel grafo: ordine topologico impossibile"));
            }
        }
    }

    /// Problemi strutturali leggibili (vuoto = grafo sano). Non
    /// blocca evaluate, che riporta comunque l'errore puntuale.
    pub fn validate(&self) -> Vec<String> {
        let mut problems = Vec::new();
        let outputs: Vec<&Node> = self.nodes.iter()
            .filter(|n| n.kind == NodeKind::Output).collect();
        if outputs.is_empty() {
            problems.push(String::from("nessun nodo Output nel grafo"));
        } else if outputs.len() > 1 {
            problems.push(format!("{} nodi Output: evaluate usa il primo",
                                  outputs.len()));
        }
        for (i, a) in self.nodes.iter().enumerate() {
            if self.nodes[..i].iter().any(|b| b.id == a.id) {
                problems.push(format!("id nodo duplicato: {}", a.id));
            }
            for req in required_inputs(a.kind) {
                if !self.connections.iter()
                    .any(|c| c.to_node == a.id && c.to_port == req) {
                    problems.push(format!(
                        "nodo '{}' ({}): input obbligatorio '{req}' scollegato",
                        a.name, a.kind.as_str()));
                }
            }
        }
        for c in &self.connections {
            match (self.node(c.from_node), self.node(c.to_node)) {
                (None, _) => problems.push(format!(
                    "connessione da nodo inesistente {}", c.from_node)),
                (_, None) => problems.push(format!(
                    "connessione verso nodo inesistente {}", c.to_node)),
                (Some(f), Some(t)) => {
                    if !output_ports(f.kind).iter()
                        .any(|(n, _)| *n == c.from_port) {
                        problems.push(format!(
                            "porta output inesistente '{}.{}'", f.name, c.from_port));
                    }
                    if !input_ports(t.kind).iter()
                        .any(|(n, _)| *n == c.to_port) {
                        problems.push(format!(
                            "porta input inesistente '{}.{}'", t.name, c.to_port));
                    }
                }
            }
        }
        if let Err(e) = self.topological_order() { problems.push(e); }
        problems
    }

    pub fn cache_stats(&self) -> (usize, usize) {
        (self.cache_hits, self.cache_misses)
    }
    pub fn clear_cache(&mut self) { self.cache.clear(); }

    /// Valuta il grafo fino al primo nodo Output al tempo `t`
    /// (secondi; usato da placeholder/grain/effetti animati).
    pub fn evaluate(&mut self, t: f32, width: u32, height: u32)
        -> Result<RgbaImage, String> {
        if width == 0 || height == 0 {
            return Err(String::from("dimensioni frame zero"));
        }
        let out_id = self.nodes.iter()
            .find(|n| n.kind == NodeKind::Output).map(|n| n.id)
            .ok_or_else(|| String::from("nessun nodo Output da valutare"))?;
        let mut visiting: Vec<u64> = Vec::new();
        let (img, _) = self.eval_node(out_id, t, width, height, &mut visiting)?;
        Ok(img)
    }

    fn eval_node(&mut self, id: u64, t: f32, w: u32, h: u32,
                 visiting: &mut Vec<u64>)
        -> Result<(RgbaImage, u64), String> {
        if visiting.contains(&id) {
            return Err(format!("ciclo rilevato valutando il nodo {id}"));
        }
        let node = self.node(id).cloned()
            .ok_or_else(|| format!("nodo {id} inesistente"))?;
        visiting.push(id);
        // Valuta gli input collegati (immagine + chiave cache).
        let mut inputs: Vec<(String, RgbaImage, u64)> = Vec::new();
        let conns: Vec<Connection> = self.connections.iter()
            .filter(|c| c.to_node == id).cloned().collect();
        for c in &conns {
            // Number/Color non trasportano pixel: saltati in evaluate.
            let port_type = input_ports(node.kind).into_iter()
                .find(|(n, _)| *n == c.to_port).map(|(_, ty)| ty);
            if matches!(port_type, Some(PortType::Number | PortType::Color)) {
                continue;
            }
            let (img, key) = self.eval_node(c.from_node, t, w, h, visiting)?;
            inputs.push((c.to_port.clone(), img, key));
        }
        visiting.pop();

        let key = node_cache_key(&node, t, w, h, &inputs);
        if let Some((_, _, img)) = self.cache.iter()
            .find(|(cid, ckey, _)| *cid == id && *ckey == key) {
            self.cache_hits += 1;
            return Ok((img.clone(), key));
        }
        self.cache_misses += 1;
        let img = compute_node(&node, &inputs, t, w, h)?;
        if let Some(slot) = self.cache.iter_mut().find(|(cid, _, _)| *cid == id) {
            slot.1 = key;
            slot.2 = img.clone();
        } else {
            self.cache.push((id, key, img.clone()));
        }
        Ok((img, key))
    }

    // ------------------------------------------------------ serializzazione

    pub fn to_json(&self) -> Json {
        let nodes: Vec<Json> = self.nodes.iter().map(|n| {
            json::obj(vec![
                ("id", json::n(n.id as f64)),
                ("name", json::s(&n.name)),
                ("kind", json::s(n.kind.as_str())),
                ("x", json::n(n.x as f64)),
                ("y", json::n(n.y as f64)),
                ("text", json::s(&n.text)),
                ("effect", json::s(&n.effect)),
                ("color", Json::Arr(n.color.iter()
                    .map(|c| json::n(*c as f64)).collect())),
                ("params", Json::Arr(n.params.iter().map(|(k, v)| {
                    Json::Arr(vec![json::s(k), json::n(*v as f64)])
                }).collect())),
            ])
        }).collect();
        let conns: Vec<Json> = self.connections.iter().map(|c| {
            json::obj(vec![
                ("from_node", json::n(c.from_node as f64)),
                ("from_port", json::s(&c.from_port)),
                ("to_node", json::n(c.to_node as f64)),
                ("to_port", json::s(&c.to_port)),
            ])
        }).collect();
        json::obj(vec![
            ("version", json::n(1.0)),
            ("nodes", Json::Arr(nodes)),
            ("connections", Json::Arr(conns)),
        ])
    }

    pub fn to_json_string(&self) -> String { json::stringify(&self.to_json()) }

    /// Ricostruisce validando ogni connessione con `connect`
    /// (cicli/tipi/porte errati nel file = errore, non grafo rotto).
    pub fn from_json(value: &Json) -> Result<NodeGraph, String> {
        let mut graph = NodeGraph::new();
        let nodes = value.get("nodes").and_then(|v| v.as_arr())
            .ok_or_else(|| String::from("node graph JSON: manca 'nodes'"))?;
        for entry in nodes {
            let kind_text = entry.get("kind").and_then(|v| v.as_str())
                .ok_or_else(|| String::from("nodo senza 'kind'"))?;
            let kind = NodeKind::from_str(kind_text)
                .ok_or_else(|| format!("kind nodo sconosciuto: '{kind_text}'"))?;
            let id = entry.get("id").and_then(|v| v.as_f64())
                .ok_or_else(|| String::from("nodo senza 'id'"))? as u64;
            if graph.node(id).is_some() {
                return Err(format!("id nodo duplicato nel JSON: {id}"));
            }
            let mut node = Node::new(id, kind,
                entry.get("name").and_then(|v| v.as_str()).unwrap_or(""));
            node.x = entry.get("x").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            node.y = entry.get("y").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
            node.text = String::from(
                entry.get("text").and_then(|v| v.as_str()).unwrap_or(""));
            node.effect = String::from(
                entry.get("effect").and_then(|v| v.as_str()).unwrap_or(""));
            if let Some(color) = entry.get("color").and_then(|v| v.as_arr()) {
                for (i, c) in color.iter().take(4).enumerate() {
                    node.color[i] = c.as_f64().unwrap_or(1.0) as f32;
                }
            }
            if let Some(params) = entry.get("params").and_then(|v| v.as_arr()) {
                for pair in params {
                    if let Some(kv) = pair.as_arr() {
                        if kv.len() == 2 {
                            if let (Some(k), Some(v)) =
                                (kv[0].as_str(), kv[1].as_f64()) {
                                node.params.push((String::from(k), v as f32));
                            }
                        }
                    }
                }
            }
            graph.nodes.push(node);
        }
        if let Some(conns) = value.get("connections").and_then(|v| v.as_arr()) {
            for entry in conns {
                let from = entry.get("from_node").and_then(|v| v.as_f64())
                    .ok_or_else(|| String::from("connessione senza from_node"))?
                    as u64;
                let to = entry.get("to_node").and_then(|v| v.as_f64())
                    .ok_or_else(|| String::from("connessione senza to_node"))?
                    as u64;
                let from_port = entry.get("from_port")
                    .and_then(|v| v.as_str()).unwrap_or("image");
                let to_port = entry.get("to_port")
                    .and_then(|v| v.as_str()).unwrap_or("image");
                graph.connect(from, from_port, to, to_port)?;
            }
        }
        Ok(graph)
    }

    pub fn from_json_string(text: &str) -> Result<NodeGraph, String> {
        Self::from_json(&json::parse(text)?)
    }
}

// ------------------------------------------------------------------ cache key

fn fnv(mut hash: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}
fn fnv_f32(hash: u64, v: f32) -> u64 {
    // quantizzazione 1e-3: jitter sotto soglia non invalida la cache
    fnv(hash, &((v * 1000.0).round() as i64).to_le_bytes())
}

fn node_cache_key(node: &Node, t: f32, w: u32, h: u32,
                  inputs: &[(String, RgbaImage, u64)]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    hash = fnv(hash, &node.id.to_le_bytes());
    hash = fnv(hash, node.kind.as_str().as_bytes());
    hash = fnv(hash, node.name.as_bytes());
    hash = fnv(hash, node.text.as_bytes());
    hash = fnv(hash, node.effect.as_bytes());
    for c in node.color { hash = fnv_f32(hash, c); }
    for (k, v) in &node.params {
        hash = fnv(hash, k.as_bytes());
        hash = fnv_f32(hash, *v);
    }
    // tempo al centesimo di secondo, dimensioni frame
    hash = fnv(hash, &((t * 100.0).round() as i64).to_le_bytes());
    hash = fnv(hash, &w.to_le_bytes());
    hash = fnv(hash, &h.to_le_bytes());
    // chiavi input in ordine di porta (stabile a prescindere dall'ordine
    // in cui le connessioni sono state create)
    let mut sorted: Vec<&(String, RgbaImage, u64)> = inputs.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    for (port, _, key) in sorted {
        hash = fnv(hash, port.as_bytes());
        hash = fnv(hash, &key.to_le_bytes());
    }
    hash
}

// ------------------------------------------------------------------ compute

fn input_img<'a>(inputs: &'a [(String, RgbaImage, u64)], port: &str)
    -> Option<&'a RgbaImage> {
    inputs.iter().find(|(p, _, _)| p == port).map(|(_, img, _)| img)
}

fn require_input<'a>(node: &Node, inputs: &'a [(String, RgbaImage, u64)],
                     port: &str) -> Result<&'a RgbaImage, String> {
    input_img(inputs, port).ok_or_else(|| format!(
        "nodo '{}' ({}): input '{port}' non collegato",
        node.name, node.kind.as_str()))
}

/// Moltiplica l'alpha per l'alpha della maschera (porta mask/alpha).
fn apply_mask_alpha(img: &mut RgbaImage, mask: &RgbaImage) {
    for y in 0..img.height {
        for x in 0..img.width {
            let m = mask.get(x as i32, y as i32)[3];
            let i = img.idx(x, y);
            img.pixels[i][3] *= clamp01(m);
        }
    }
}

fn compute_node(node: &Node, inputs: &[(String, RgbaImage, u64)],
                t: f32, w: u32, h: u32) -> Result<RgbaImage, String> {
    let p = |name: &str, default: f32| node.param(name, default);
    let mut out = match node.kind {
        NodeKind::Solid => {
            let mut img = solid_image(w, h, node.color);
            let opacity = clamp01(p("opacity", 1.0));
            if opacity < 1.0 {
                for px in img.pixels.iter_mut() { px[3] *= opacity; }
            }
            img
        }
        NodeKind::Title => {
            let text = if node.text.is_empty() { &node.name } else { &node.text };
            let scale = p("scale", ((h / 36).max(1)) as f32).max(1.0) as u32;
            title_image(w, h, text, scale, node.color,
                        [0.0, 0.0, 0.0, clamp01(p("bg_alpha", 0.0))])
        }
        NodeKind::MediaPlaceholder => media_placeholder(node, t, w, h),
        NodeKind::Effect => {
            let src = require_input(node, inputs, "image")?;
            apply_named_effect(node, src, t, w, h)?
        }
        NodeKind::ColorGrade => {
            let src = require_input(node, inputs, "image")?;
            let mut img = grade_image(src, p("exposure", 0.0),
                p("contrast", 1.0), p("saturation", 1.0),
                p("temperature", 0.0), p("tint", 0.0));
            // ruote lift/gamma/gain uniformi, solo se impostate
            if node.params.iter().any(|(k, _)| k == "lift" || k == "gamma"
                                      || k == "gain") {
                let lgg = LiftGammaGain {
                    lift: [p("lift", 0.0); 3],
                    gamma: [p("gamma", 1.0); 3],
                    gain: [p("gain", 1.0); 3],
                    offset: [p("offset", 0.0); 3],
                };
                img = lgg.apply_image(&img);
            }
            img
        }
        NodeKind::Keyer => {
            let src = require_input(node, inputs, "image")?;
            chroma_key(src,
                [p("key_r", 0.0), p("key_g", 1.0), p("key_b", 0.0)],
                p("tolerance", 0.25), p("softness", 0.35), p("spill", 0.8))
        }
        NodeKind::Blur => {
            let src = require_input(node, inputs, "image")?;
            gaussian_blur(src, p("sigma", p("amount", 2.0)).max(0.0))
        }
        NodeKind::Transform2D => {
            let src = require_input(node, inputs, "image")?;
            transform_clip_image(src,
                (p("pos_x", w as f32 / 2.0), p("pos_y", h as f32 / 2.0)),
                p("scale", 1.0), p("rotation", 0.0), w, h,
                p("opacity", 1.0))
        }
        NodeKind::Transform3D => {
            let src = require_input(node, inputs, "image")?;
            transform_25d(node, src, w, h)
        }
        NodeKind::Mask => {
            let src = require_input(node, inputs, "image")?;
            mask_shape(node, src)
        }
        NodeKind::Merge => {
            let a = require_input(node, inputs, "a")?;
            let b = require_input(node, inputs, "b")?;
            let mode = match p("blend", 0.0).round() as i32 {
                1 => BlendMode::Screen,
                2 => BlendMode::Multiply,
                3 => BlendMode::Overlay,
                4 => BlendMode::Add,
                5 => BlendMode::SoftLight,
                6 => BlendMode::Difference,
                _ => BlendMode::Normal,
            };
            let opacity = clamp01(p("opacity", 1.0));
            let mask = input_img(inputs, "mask");
            let mut img = RgbaImage::new(w, h, [0.0; 4]);
            for y in 0..h as i32 {
                for x in 0..w as i32 {
                    let m = mask.map(|m| clamp01(m.get(x, y)[3]))
                        .unwrap_or(1.0);
                    img.set(x as u32, y as u32,
                            blend_pixel(a.get(x, y), b.get(x, y),
                                        mode, opacity * m));
                }
            }
            img
        }
        NodeKind::Output => require_input(node, inputs, "image")?.clone(),
    };
    // Maschera opzionale generica (Merge la usa già nel blend).
    if node.kind != NodeKind::Merge {
        if let Some(mask) = input_img(inputs, "mask") {
            apply_mask_alpha(&mut out, mask);
        }
    }
    Ok(out)
}

/// Effetti per nome sul nodo Effect: riusa `apply_effect` (lib) ed
/// `effects::`. `amount` è il parametro generico, i nomi specifici
/// (radius/threshold/levels/...) hanno precedenza se presenti.
fn apply_named_effect(node: &Node, src: &RgbaImage, t: f32,
                      w: u32, h: u32) -> Result<RgbaImage, String> {
    let p = |name: &str, default: f32| node.param(name, default);
    let amount = p("amount", 0.5);
    let radius = p("radius", 3.0).max(0.0).round() as u32;
    let name = node.effect.to_ascii_lowercase();
    Ok(match name.as_str() {
        "" | "none" => src.clone(),
        "blur" => gaussian_blur(src, p("sigma", amount * 4.0).max(0.0)),
        "bloom" => apply_effect(src, Effect::Bloom {
            threshold: p("threshold", 0.7), intensity: amount, radius }),
        "glow" => apply_effect(src, Effect::Glow {
            intensity: amount, radius }),
        "grain" | "film_grain" => film_grain(src, amount * 0.25,
            p("seed", (t * 24.0).floor()) as u64),
        "vignette" => apply_effect(src, Effect::Vignette { amount }),
        "grade" => grade_image(src, p("exposure", 0.0), p("contrast", 1.0),
            p("saturation", 1.0), p("temperature", 0.0), p("tint", 0.0)),
        "posterize" => apply_effect(src, Effect::Posterize {
            levels: p("levels", 6.0).max(2.0) as u32 }),
        "invert" => apply_effect(src, Effect::Invert),
        "grayscale" | "greyscale" | "bw" =>
            apply_effect(src, Effect::Grayscale),
        "sepia" => apply_effect(src, Effect::Sepia),
        "pixelate" | "mosaic" => apply_effect(src, Effect::Pixelate {
            block: p("block", 8.0).max(1.0) as u32 }),
        "sharpen" => apply_effect(src, Effect::Sharpen { amount }),
        "chromatic" => apply_effect(src, Effect::Chromatic {
            offset: p("offset", 3.0).round() as i32 }),
        "edge" => apply_effect(src, Effect::EdgeDetect {
            strength: p("strength", 2.0) }),
        "hue" => apply_effect(src, Effect::HueRotate {
            degrees: p("degrees", amount * 180.0) }),
        "shadow" | "drop_shadow" => drop_shadow(src,
            p("dx", 6.0).round() as i32, p("dy", 6.0).round() as i32,
            p("blur", 3.0), p("opacity", 0.7)),
        "fractal" => {
            // fractal noise come overlay screen modulato da amount
            let noise = fractal_noise(w, h, p("scale", 48.0),
                p("octaves", 4.0).clamp(1.0, 8.0) as u32,
                p("seed", 7.0) as u64, p("evolution", t));
            let mut out = src.clone();
            for (o, n) in out.pixels.iter_mut().zip(noise.pixels.iter()) {
                for c in 0..3 {
                    o[c] = clamp01(lerp(o[c],
                        1.0 - (1.0 - o[c]) * (1.0 - n[c]), amount));
                }
            }
            out
        }
        "flare" | "lens_flare" => lens_flare(src,
            p("cx", 0.7) * w as f32, p("cy", 0.3) * h as f32, amount),
        other => return Err(format!(
            "effetto sconosciuto '{other}' sul nodo '{}' (validi: blur, \
             bloom, glow, grain, vignette, grade, posterize, invert, \
             grayscale, sepia, pixelate, sharpen, chromatic, edge, hue, \
             shadow, fractal, flare)", node.name)),
    })
}

/// Placeholder media deterministico: NON decodifica file. Pattern dal
/// hash del nome (gradiente + scacchiera + bordo + etichetta), oppure
/// green-screen sintetico con soggetto che si muove con `t`
/// (param `greenscreen=1`), utile per provare il Keyer.
fn media_placeholder(node: &Node, t: f32, w: u32, h: u32) -> RgbaImage {
    let label = if node.text.is_empty() { &node.name } else { &node.text };
    if node.param("greenscreen", 0.0) > 0.5 {
        let mut img = RgbaImage::new(w, h, [0.02, 0.85, 0.05, 1.0]);
        // soggetto: ellisse corpo + testa, deriva orizzontale con t
        let cx = w as f32 * (0.5 + 0.08 * sin_approx(t * 1.7));
        let cy = h as f32 * 0.58;
        let (rx, ry) = (w as f32 * 0.16, h as f32 * 0.30);
        for y in 0..h {
            for x in 0..w {
                let nx = (x as f32 - cx) / rx.max(1.0);
                let ny = (y as f32 - cy) / ry.max(1.0);
                let head_d = ((x as f32 - cx) / (rx * 0.55)).powi(2)
                    + ((y as f32 - (cy - ry * 1.25)) / (ry * 0.45)).powi(2);
                if nx * nx + ny * ny <= 1.0 {
                    img.set(x, y, [0.75, 0.35, 0.25, 1.0]); // maglione
                } else if head_d <= 1.0 {
                    img.set(x, y, [0.92, 0.72, 0.58, 1.0]); // volto
                }
            }
        }
        return img;
    }
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    hash = fnv(hash, label.as_bytes());
    let chan = |shift: u32| ((hash >> shift) & 0xff) as f32 / 255.0;
    let from = [0.15 + 0.5 * chan(0), 0.15 + 0.5 * chan(8),
                0.15 + 0.5 * chan(16), 1.0];
    let to = [0.1 + 0.4 * chan(24), 0.1 + 0.4 * chan(32),
              0.1 + 0.4 * chan(40), 1.0];
    let mut img = gradient_image(w, h, from, to, GradientKind::Linear,
                                 chan(48) * 360.0);
    let cell = (w.min(h) / 8).max(4);
    for y in 0..h {
        for x in 0..w {
            let border = x < 2 || y < 2 || x >= w.saturating_sub(2)
                || y >= h.saturating_sub(2);
            let checker = ((x / cell) + (y / cell)) % 2 == 0;
            let i = img.idx(x, y);
            if border {
                img.pixels[i] = [0.95, 0.95, 0.95, 1.0];
            } else if checker {
                for c in 0..3 { img.pixels[i][c] *= 0.82; }
            }
        }
    }
    // etichetta col nome: rende evidente che è un placeholder
    let label_img = title_image(w, h, label, (h / 48).max(1),
                                [1.0, 1.0, 1.0, 0.9], [0.0; 4]);
    for (o, l) in img.pixels.iter_mut().zip(label_img.pixels.iter()) {
        *o = blend_pixel(*o, *l, BlendMode::Normal, 1.0);
    }
    img
}

/// Approssimazione 2.5D del Transform3D: foreshortening cos(rot) +
/// keystone (scala x variabile con y) + shift prospettico. NON è una
/// proiezione 3D vera: per camera/luci/parenting usa scene3d.rs.
fn transform_25d(node: &Node, src: &RgbaImage, w: u32, h: u32) -> RgbaImage {
    let p = |name: &str, default: f32| node.param(name, default);
    let rot_x = p("rot_x", 0.0) * core::f32::consts::PI / 180.0;
    let rot_y = p("rot_y", 0.0) * core::f32::consts::PI / 180.0;
    let rot_z = p("rot_z", p("rotation", 0.0)) * core::f32::consts::PI / 180.0;
    let scale = p("scale", 1.0);
    let persp = p("perspective", 0.6).clamp(0.0, 2.0);
    let cx = p("pos_x", w as f32 / 2.0)
        + sin_approx(rot_y) * persp * w as f32 * 0.08;
    let cy = p("pos_y", h as f32 / 2.0)
        - sin_approx(rot_x) * persp * h as f32 * 0.08;
    // scale assiali da foreshortening (mai zero: bordo visibile)
    let sx = (scale * crate::cos_approx(rot_y)).clamp(-4.0, 4.0);
    let sy = (scale * crate::cos_approx(rot_x)).clamp(-4.0, 4.0);
    let sx = if sx.abs() < 0.02 { 0.02 } else { sx };
    let sy = if sy.abs() < 0.02 { 0.02 } else { sy };
    let (cos_z, sin_z) = (crate::cos_approx(rot_z), sin_approx(rot_z));
    let opacity = clamp01(p("opacity", 1.0));
    let mut out = RgbaImage::new(w, h, [0.0; 4]);
    for y in 0..h {
        for x in 0..w {
            let dx = x as f32 + 0.5 - cx;
            let dy = y as f32 + 0.5 - cy;
            // undo rot_z
            let ux = dx * cos_z + dy * sin_z;
            let uy = -dx * sin_z + dy * cos_z;
            // keystone: la scala x varia con la y locale (trapezio)
            let keystone = 1.0 + persp * sin_approx(rot_x)
                * (uy / h.max(1) as f32);
            let lx = ux / (sx * keystone.max(0.2)) + src.width as f32 / 2.0;
            let ly = uy / sy + src.height as f32 / 2.0;
            if lx >= 0.0 && ly >= 0.0
                && lx < src.width as f32 && ly < src.height as f32 {
                let mut px = src.sample_bilinear(lx - 0.5, ly - 0.5);
                px[3] *= opacity;
                out.set(x, y, px);
            }
        }
    }
    out
}

/// Maschera rettangolo (shape=0) o ellisse (shape=1) in coordinate
/// frazionarie: cx/cy/w/h 0..1 del frame, feather in pixel, invert.
fn mask_shape(node: &Node, src: &RgbaImage) -> RgbaImage {
    let p = |name: &str, default: f32| node.param(name, default);
    let (w, h) = (src.width as f32, src.height as f32);
    let cx = p("cx", 0.5) * w;
    let cy = p("cy", 0.5) * h;
    let mw = (p("w", 0.8) * w).max(1.0);
    let mh = (p("h", 0.8) * h).max(1.0);
    let feather = p("feather", 4.0).max(0.0);
    let invert = p("invert", 0.0) > 0.5;
    let mask = if p("shape", 0.0) > 0.5 {
        Mask::Ellipse { cx, cy, rx: mw / 2.0, ry: mh / 2.0, feather, invert }
    } else {
        Mask::Rect { x: cx - mw / 2.0, y: cy - mh / 2.0, w: mw, h: mh,
                     feather, invert }
    };
    let mut out = src.clone();
    for y in 0..src.height {
        for x in 0..src.width {
            let i = out.idx(x, y);
            out.pixels[i][3] *= mask.alpha(x as f32 + 0.5, y as f32 + 0.5);
        }
    }
    out
}

// ------------------------------------------------------------------ demo

/// Grafo demo completo: green-screen placeholder -> keyer -> grade ->
/// glow -> merge su fondo solido -> titolo -> output. Posizioni x/y
/// pensate per una UI a nodi (colonne da 220px, righe da 180px).
pub fn demo_graph() -> NodeGraph {
    let mut g = NodeGraph::new();
    let mut media = Node::new(1, NodeKind::MediaPlaceholder, "Soggetto (placeholder)");
    media.x = 40.0; media.y = 40.0;
    media.text = String::from("clip_soggetto.mp4");
    media.set_param("greenscreen", 1.0);

    let mut keyer = Node::new(2, NodeKind::Keyer, "Chroma Key");
    keyer.x = 300.0; keyer.y = 40.0;
    keyer.set_param("key_g", 0.85);
    keyer.set_param("tolerance", 0.30);
    keyer.set_param("softness", 0.30);
    keyer.set_param("spill", 0.9);

    let mut grade = Node::new(3, NodeKind::ColorGrade, "Grade");
    grade.x = 560.0; grade.y = 40.0;
    grade.set_param("exposure", 0.15);
    grade.set_param("contrast", 1.08);
    grade.set_param("saturation", 1.20);
    grade.set_param("temperature", 0.15);

    let mut glow = Node::new(4, NodeKind::Effect, "Glow");
    glow.x = 820.0; glow.y = 40.0;
    glow.effect = String::from("glow");
    glow.set_param("amount", 0.45);
    glow.set_param("radius", 3.0);

    let mut bg = Node::new(5, NodeKind::Solid, "Fondo");
    bg.x = 300.0; bg.y = 260.0;
    bg.color = [0.05, 0.07, 0.13, 1.0];

    let mut merge = Node::new(6, NodeKind::Merge, "Merge soggetto");
    merge.x = 820.0; merge.y = 260.0;
    merge.set_param("blend", 0.0);
    merge.set_param("opacity", 1.0);

    let mut title = Node::new(7, NodeKind::Title, "Titolo");
    title.x = 560.0; title.y = 260.0;
    title.text = String::from("VTOOL");
    title.color = [0.96, 0.96, 0.98, 1.0];

    let mut merge_title = Node::new(8, NodeKind::Merge, "Merge titolo");
    merge_title.x = 1080.0; merge_title.y = 150.0;

    let mut output = Node::new(9, NodeKind::Output, "Output");
    output.x = 1340.0; output.y = 150.0;

    for node in [media, keyer, grade, glow, bg, merge, title,
                 merge_title, output] {
        g.add_node(node);
    }
    // demo costruita a mano: le connessioni sono valide per costruzione
    let _ = g.connect(1, "image", 2, "image");
    let _ = g.connect(2, "image", 3, "image");
    let _ = g.connect(3, "image", 4, "image");
    let _ = g.connect(5, "image", 6, "a");
    let _ = g.connect(4, "image", 6, "b");
    let _ = g.connect(6, "image", 8, "a");
    let _ = g.connect(7, "image", 8, "b");
    let _ = g.connect(8, "image", 9, "image");
    g
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn solid(id: u64, color: [f32; 4]) -> Node {
        let mut n = Node::new(id, NodeKind::Solid, "solido");
        n.color = color;
        n
    }

    #[test]
    fn cycle_self_and_occupied_input_rejected() {
        let mut g = NodeGraph::new();
        g.add_node(Node::new(1, NodeKind::Effect, "a"));
        g.add_node(Node::new(2, NodeKind::Effect, "b"));
        g.add_node(Node::new(3, NodeKind::Effect, "c"));
        g.connect(1, "image", 2, "image").unwrap();
        g.connect(2, "image", 3, "image").unwrap();
        // chiudere il ciclo 3 -> 1 deve fallire
        let err = g.connect(3, "image", 1, "image").unwrap_err();
        assert!(err.contains("ciclo"), "{err}");
        // auto-connessione
        assert!(g.connect(1, "image", 1, "mask").is_err());
        // porta input già occupata: errore chiaro, non sostituzione
        let err = g.connect(1, "image", 3, "image").unwrap_err();
        assert!(err.contains("già collegato"), "{err}");
        assert_eq!(g.connections.len(), 2);
    }

    #[test]
    fn incompatible_types_and_missing_ports_rejected() {
        let mut g = NodeGraph::new();
        g.add_node(solid(1, [1.0, 0.0, 0.0, 1.0]));
        g.add_node(Node::new(2, NodeKind::Effect, "fx"));
        g.add_node(Node::new(3, NodeKind::Keyer, "key"));
        g.add_node(Node::new(4, NodeKind::Merge, "merge"));
        // Image -> Number: incompatibile
        let err = g.connect(1, "image", 2, "amount").unwrap_err();
        assert!(err.contains("incompatibili"), "{err}");
        // Image -> Mask: incompatibile (serve alpha/mask vera)
        assert!(g.connect(1, "image", 4, "mask").is_err());
        // Alpha -> Mask: intercambiabili, accettato
        g.connect(3, "alpha", 4, "mask").unwrap();
        // porte inesistenti e nodi inesistenti
        assert!(g.connect(1, "nope", 2, "image").is_err());
        assert!(g.connect(1, "image", 2, "nope").is_err());
        assert!(g.connect(99, "image", 2, "image").is_err());
        assert!(g.connect(1, "image", 99, "image").is_err());
        // Output non ha output
        g.add_node(Node::new(5, NodeKind::Output, "out"));
        assert!(g.connect(5, "image", 2, "image").is_err());
    }

    #[test]
    fn topological_order_respects_dependencies() {
        let g = demo_graph();
        let order = g.topological_order().unwrap();
        assert_eq!(order.len(), g.nodes.len());
        let pos = |id: u64| order.iter().position(|&x| x == id).unwrap();
        for c in &g.connections {
            assert!(pos(c.from_node) < pos(c.to_node),
                    "{} prima di {}", c.from_node, c.to_node);
        }
        assert_eq!(*order.last().unwrap(), 9); // Output per ultimo qui
    }

    #[test]
    fn demo_evaluate_nonempty_and_differs_from_background() {
        let mut g = demo_graph();
        assert!(g.validate().is_empty(), "{:?}", g.validate());
        let frame = g.evaluate(0.5, 192, 108).unwrap();
        assert_eq!((frame.width, frame.height), (192, 108));
        let bg = [0.05f32, 0.07, 0.13];
        let different = frame.pixels.iter().filter(|p| {
            (p[0] - bg[0]).abs() + (p[1] - bg[1]).abs()
                + (p[2] - bg[2]).abs() > 0.15
        }).count();
        // soggetto keyato + titolo: una fetta consistente del frame
        assert!(different > 800, "pixel diversi dal fondo: {different}");
        // il verde del green-screen è sparito
        let green = frame.pixels.iter()
            .filter(|p| p[1] > 0.6 && p[0] < 0.2).count();
        assert_eq!(green, 0);
        // titolo bianco presente
        assert!(frame.pixels.iter()
            .any(|p| p[0] > 0.85 && p[1] > 0.85 && p[2] > 0.85));
    }

    #[test]
    fn cache_hit_second_evaluate_and_param_change_invalidates() {
        let mut g = demo_graph();
        let f1 = g.evaluate(0.5, 96, 54).unwrap();
        let (hits1, misses1) = g.cache_stats();
        assert_eq!(hits1, 0);
        assert!(misses1 >= 9, "misses {misses1}");
        let f2 = g.evaluate(0.5, 96, 54).unwrap();
        let (hits2, misses2) = g.cache_stats();
        assert!(hits2 > hits1, "seconda evaluate deve colpire la cache");
        assert_eq!(misses2, misses1);
        assert_eq!(f1.pixels, f2.pixels);
        // cambio parametro a monte: nuove miss a valle, frame diverso
        g.node_mut(3).unwrap().set_param("exposure", 0.9);
        let f3 = g.evaluate(0.5, 96, 54).unwrap();
        let (_, misses3) = g.cache_stats();
        assert!(misses3 > misses2);
        assert_ne!(f1.pixels, f3.pixels);
        // spostare un nodo nella UI non invalida nulla
        let (h_before, m_before) = g.cache_stats();
        g.node_mut(3).unwrap().x += 120.0;
        let _ = g.evaluate(0.5, 96, 54).unwrap();
        let (h_after, m_after) = g.cache_stats();
        assert!(h_after > h_before);
        assert_eq!(m_after, m_before);
    }

    #[test]
    fn merge_blend_modes_and_mask() {
        let build = |blend: f32, with_mask: bool| {
            let mut g = NodeGraph::new();
            g.add_node(solid(1, [0.2, 0.2, 0.2, 1.0]));
            g.add_node(solid(2, [0.6, 0.6, 0.6, 1.0]));
            let mut merge = Node::new(3, NodeKind::Merge, "m");
            merge.set_param("blend", blend);
            g.add_node(merge);
            g.add_node(Node::new(4, NodeKind::Output, "out"));
            g.connect(1, "image", 3, "a").unwrap();
            g.connect(2, "image", 3, "b").unwrap();
            if with_mask {
                // maschera ellisse piccola: fuori deve restare A
                let mut mask = Node::new(5, NodeKind::Mask, "mask");
                mask.set_param("shape", 1.0);
                mask.set_param("w", 0.4);
                mask.set_param("h", 0.4);
                mask.set_param("feather", 0.0);
                g.add_node(mask);
                g.add_node(solid(6, [1.0, 1.0, 1.0, 1.0]));
                g.connect(6, "image", 5, "image").unwrap();
                g.connect(5, "mask", 3, "mask").unwrap();
            }
            g.connect(3, "image", 4, "image").unwrap();
            g.evaluate(0.0, 32, 32).unwrap()
        };
        let normal = build(0.0, false);
        assert!((normal.get(16, 16)[0] - 0.6).abs() < 0.01);
        let screen = build(1.0, false);
        let expected = 1.0 - (1.0 - 0.2) * (1.0 - 0.6); // 0.68
        assert!((screen.get(16, 16)[0] - expected).abs() < 0.01);
        let multiply = build(2.0, false);
        assert!((multiply.get(16, 16)[0] - 0.12).abs() < 0.01);
        let masked = build(0.0, true);
        assert!((masked.get(16, 16)[0] - 0.6).abs() < 0.05); // dentro: B
        assert!((masked.get(1, 1)[0] - 0.2).abs() < 0.01);   // fuori: A
    }

    #[test]
    fn json_round_trip_preserves_graph_and_pixels() {
        let mut g = demo_graph();
        let text = g.to_json_string();
        let mut back = NodeGraph::from_json_string(&text).unwrap();
        assert_eq!(back.nodes.len(), g.nodes.len());
        assert_eq!(back.connections, g.connections);
        for (a, b) in g.nodes.iter().zip(back.nodes.iter()) {
            assert_eq!(a.id, b.id);
            assert_eq!(a.kind, b.kind);
            assert_eq!(a.name, b.name);
            assert_eq!(a.text, b.text);
            assert_eq!(a.effect, b.effect);
            assert_eq!(a.params.len(), b.params.len());
            for (k, v) in &a.params {
                assert!((b.param(k, f32::NAN) - v).abs() < 1e-6);
            }
            for c in 0..4 { assert!((a.color[c] - b.color[c]).abs() < 1e-6); }
        }
        let f1 = g.evaluate(0.25, 96, 54).unwrap();
        let f2 = back.evaluate(0.25, 96, 54).unwrap();
        assert_eq!(f1.pixels, f2.pixels);
        // JSON con ciclo: rifiutato in lettura
        let cyclic = r#"{"nodes":[
            {"id":1,"kind":"effect","name":"a"},
            {"id":2,"kind":"effect","name":"b"}],
            "connections":[
            {"from_node":1,"from_port":"image","to_node":2,"to_port":"image"},
            {"from_node":2,"from_port":"image","to_node":1,"to_port":"image"}]}"#;
        assert!(NodeGraph::from_json_string(cyclic).is_err());
        assert!(NodeGraph::from_json_string("{rotto").is_err());
        assert!(NodeGraph::from_json_string(
            r#"{"nodes":[{"id":1,"kind":"boh"}]}"#).is_err());
    }

    #[test]
    fn remove_node_cleans_connections_and_validate_reports() {
        let mut g = demo_graph();
        assert!(g.remove_node(3)); // grade, in mezzo alla catena
        assert!(g.node(3).is_none());
        assert!(g.connections.iter()
            .all(|c| c.from_node != 3 && c.to_node != 3));
        assert!(!g.remove_node(999));
        let problems = g.validate();
        assert!(problems.iter().any(|p| p.contains("Glow")),
                "{problems:?}");
        // evaluate con input scollegato: errore puntuale, non panic
        assert!(g.evaluate(0.0, 32, 32).is_err());
        // disconnect libera la porta per un nuovo collegamento
        assert!(g.disconnect(4, "image") == false); // già pulita da remove
        assert!(g.disconnect(6, "b"));
        g.connect(2, "image", 6, "b").unwrap();
        // grafo senza Output
        let mut empty = NodeGraph::new();
        empty.add_node(solid(1, [1.0; 4]));
        assert!(empty.validate().iter().any(|p| p.contains("Output")));
        assert!(empty.evaluate(0.0, 8, 8).is_err());
    }

    #[test]
    fn effect_names_and_unknown_effect_error() {
        let build = |effect: &str| {
            let mut g = NodeGraph::new();
            g.add_node(solid(1, [0.8, 0.2, 0.2, 1.0]));
            let mut fx = Node::new(2, NodeKind::Effect, "fx");
            fx.effect = String::from(effect);
            fx.set_param("amount", 0.5);
            g.add_node(fx);
            g.add_node(Node::new(3, NodeKind::Output, "out"));
            g.connect(1, "image", 2, "image").unwrap();
            g.connect(2, "image", 3, "image").unwrap();
            g.evaluate(0.0, 24, 24)
        };
        let inv = build("invert").unwrap();
        assert!((inv.get(12, 12)[0] - 0.2).abs() < 0.02);
        let gray = build("grayscale").unwrap();
        let px = gray.get(12, 12);
        assert!((px[0] - px[1]).abs() < 0.01 && (px[1] - px[2]).abs() < 0.01);
        for name in ["blur", "bloom", "glow", "grain", "vignette",
                     "posterize", "sepia", "pixelate", "sharpen",
                     "chromatic", "edge", "hue", "shadow", "fractal",
                     "flare", "grade"] {
            assert!(build(name).is_ok(), "effetto {name}");
        }
        let err = build("teletrasporto").unwrap_err();
        assert!(err.contains("sconosciuto"), "{err}");
    }

    #[test]
    fn transform_and_mask_nodes() {
        // Transform2D scala 0.5: gli angoli diventano trasparenti
        let mut g = NodeGraph::new();
        g.add_node(solid(1, [1.0, 0.0, 0.0, 1.0]));
        let mut tr = Node::new(2, NodeKind::Transform2D, "tr");
        tr.set_param("scale", 0.5);
        g.add_node(tr);
        g.add_node(Node::new(3, NodeKind::Output, "out"));
        g.connect(1, "image", 2, "image").unwrap();
        g.connect(2, "image", 3, "image").unwrap();
        let frame = g.evaluate(0.0, 40, 40).unwrap();
        assert!(frame.get(20, 20)[3] > 0.9);
        assert!(frame.get(1, 1)[3] < 0.1);
        // Transform3D identità approssimata con rotazioni zero
        let mut g2 = NodeGraph::new();
        g2.add_node(solid(1, [0.0, 0.0, 1.0, 1.0]));
        g2.add_node(Node::new(2, NodeKind::Transform3D, "t3d"));
        g2.add_node(Node::new(3, NodeKind::Output, "out"));
        g2.connect(1, "image", 2, "image").unwrap();
        g2.connect(2, "image", 3, "image").unwrap();
        let frame = g2.evaluate(0.0, 40, 40).unwrap();
        assert!(frame.get(20, 20)[2] > 0.9 && frame.get(20, 20)[3] > 0.9);
        // rot_y 60°: larghezza compressa, lati trasparenti
        g2.node_mut(2).unwrap().set_param("rot_y", 60.0);
        let frame = g2.evaluate(0.0, 40, 40).unwrap();
        assert!(frame.get(20, 20)[3] > 0.9);
        assert!(frame.get(2, 20)[3] < 0.1);
    }

    #[test]
    fn kind_and_port_strings_round_trip() {
        for kind in NodeKind::all() {
            assert_eq!(NodeKind::from_str(kind.as_str()), Some(kind));
            // ogni kind ha almeno una porta (in o out)
            assert!(!input_ports(kind).is_empty()
                    || !output_ports(kind).is_empty());
        }
        assert_eq!(PortType::Image.as_str(), "image");
        assert!(PortType::compatible(PortType::Alpha, PortType::Mask));
        assert!(!PortType::compatible(PortType::Image, PortType::Mask));
        assert!(!PortType::compatible(PortType::Number, PortType::Color));
        // id duplicato in add_node: riassegnato univoco
        let mut g = NodeGraph::new();
        assert_eq!(g.add_node(solid(7, [1.0; 4])), 7);
        let second = g.add_node(solid(7, [0.0, 0.0, 0.0, 1.0]));
        assert_ne!(second, 7);
        assert_eq!(g.nodes.len(), 2);
        let _ = vec![0u8]; // alloc vec usato nei test
    }
}
