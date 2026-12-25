//! Pacchetti opzionali scaricabili ("packs") — modello tipo Godot.
//!
//! Il core di VTool resta leggero: i contenuti pesanti (build FFmpeg/codec,
//! modelli AI per matting/upscale/trascrizione/chat, template e preset,
//! LUT/font liberi, progetti di esempio, documentazione offline) sono
//! pacchetti opzionali separati, pensati come asset di release distinti dal
//! binario principale. Nel repository non entrano file pesanti.
//!
//! Onestà dei dati: il manifest embedded ([`embedded_manifest`]) dichiara
//! dimensioni **stimate**, `url` e `sha256` vuoti e stato
//! [`PackStatus::Planned`] per ogni voce, perché quegli asset non esistono
//! ancora. Nessun URL inventato: quando un pacchetto verrà pubblicato, la
//! sua voce passerà a [`PackStatus::Available`] con URL HTTPS reale e
//! checksum SHA-256 del file, verificabile con [`verify_sha256`].
//!
//! Convenzione su disco (l'I/O lo fa la CLI, qui solo logica pura su
//! stringhe, zero dipendenze e no_std-friendly con `alloc`):
//!
//! ```text
//! packs/
//!   .installed.json      <- InstalledState serializzato
//!   <pack-id>/           <- contenuto estratto del pacchetto
//!     ...
//! ```
//!
//! Limite noto: [`plan_download`] non conosce la piattaforma dell'utente,
//! quindi include ad esempio tutte le build FFmpeg (Windows/Linux/macOS).
//! Chi chiama (CLI) dovrebbe pre-filtrare il manifest per piattaforma
//! prima di pianificare, finché il manifest non avrà un campo piattaforma
//! dedicato.

use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::json::{self, Json};

// ---------------------------------------------------------------- SHA-256
//
// Implementazione originale secondo FIPS 180-4, zero dipendenze.
// Serve a verificare l'integrità dei pacchetti scaricati prima di
// installarli: il checksum atteso arriva dal manifest, il file scaricato
// si confronta con `verify_sha256`.

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const SHA256_H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// Hasher SHA-256 incrementale (FIPS 180-4).
///
/// ```ignore
/// let mut h = Sha256::new();
/// h.update(b"ab");
/// h.update(b"c");
/// assert_eq!(h.finalize(), Sha256::digest(b"abc"));
/// ```
#[derive(Clone, Debug)]
pub struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Sha256 {
            state: SHA256_H0,
            buffer: [0u8; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    /// Digest one-shot di `data`.
    pub fn digest(data: &[u8]) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(data);
        h.finalize()
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buffer_len > 0 {
            let take = (64 - self.buffer_len).min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        // Padding FIPS 180-4: 0x80, zeri, lunghezza in bit (64 bit BE).
        self.update(&[0x80]);
        while self.buffer_len != 56 {
            self.update(&[0]);
        }
        // Scrive la lunghezza senza farla conteggiare in total_len:
        // a questo punto buffer_len == 56, gli 8 byte chiudono il blocco.
        self.buffer[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);
        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (slot, value) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(value);
        }
    }
}

/// SHA-256 di `data` come stringa esadecimale minuscola (64 caratteri).
pub fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// `true` se SHA-256 di `data` corrisponde a `expected_hex`.
///
/// Il confronto è case-insensitive; un `expected_hex` che non sia
/// esattamente 64 caratteri esadecimali è sempre `false` (mai panico),
/// così un manifest con checksum malformato non può far passare un file.
pub fn verify_sha256(data: &[u8], expected_hex: &str) -> bool {
    if expected_hex.len() != 64 || !expected_hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    sha256_hex(data).eq_ignore_ascii_case(expected_hex)
}

// ---------------------------------------------------------------- categorie

/// Categoria di un pacchetto opzionale.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackCategory {
    FfmpegCodec,
    AiMatting,
    AiUpscale,
    AiTranscribe,
    AiChat,
    Templates,
    LutFonts,
    Examples,
    Docs,
}

impl PackCategory {
    pub const ALL: [PackCategory; 9] = [
        PackCategory::FfmpegCodec,
        PackCategory::AiMatting,
        PackCategory::AiUpscale,
        PackCategory::AiTranscribe,
        PackCategory::AiChat,
        PackCategory::Templates,
        PackCategory::LutFonts,
        PackCategory::Examples,
        PackCategory::Docs,
    ];

    /// Slug kebab-case usato nel manifest JSON (es. `"ffmpeg-codec"`).
    pub fn as_str(&self) -> &'static str {
        match self {
            PackCategory::FfmpegCodec => "ffmpeg-codec",
            PackCategory::AiMatting => "ai-matting",
            PackCategory::AiUpscale => "ai-upscale",
            PackCategory::AiTranscribe => "ai-transcribe",
            PackCategory::AiChat => "ai-chat",
            PackCategory::Templates => "templates",
            PackCategory::LutFonts => "lut-fonts",
            PackCategory::Examples => "examples",
            PackCategory::Docs => "docs",
        }
    }

    pub fn from_str(slug: &str) -> Option<PackCategory> {
        PackCategory::ALL
            .into_iter()
            .find(|cat| cat.as_str() == slug)
    }

    /// Etichetta italiana per l'interfaccia.
    pub fn label(&self) -> &'static str {
        match self {
            PackCategory::FfmpegCodec => "FFmpeg e codec",
            PackCategory::AiMatting => "IA: scontorno (matting)",
            PackCategory::AiUpscale => "IA: upscale",
            PackCategory::AiTranscribe => "IA: trascrizione e sottotitoli",
            PackCategory::AiChat => "IA: assistente chat locale",
            PackCategory::Templates => "Template e preset",
            PackCategory::LutFonts => "LUT e font liberi",
            PackCategory::Examples => "Progetti di esempio",
            PackCategory::Docs => "Documentazione offline",
        }
    }

    /// Priorità nel piano di download (più basso = scaricato prima).
    ///
    /// Ordine: FFmpeg/codec (sblocca import/export) > template > LUT/font >
    /// esempi > documentazione > modelli IA (matting > trascrizione >
    /// upscale > chat, il più pesante e opzionale per ultimo).
    pub fn priority(&self) -> u32 {
        match self {
            PackCategory::FfmpegCodec => 0,
            PackCategory::Templates => 1,
            PackCategory::LutFonts => 2,
            PackCategory::Examples => 3,
            PackCategory::Docs => 4,
            PackCategory::AiMatting => 5,
            PackCategory::AiTranscribe => 6,
            PackCategory::AiUpscale => 7,
            PackCategory::AiChat => 8,
        }
    }
}

/// Stato di pubblicazione/installazione di un pacchetto.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PackStatus {
    /// Pianificato: asset non ancora pubblicato, niente URL/checksum.
    Planned,
    /// Pubblicato e scaricabile (URL HTTPS + SHA-256 presenti).
    Available,
    /// Già presente su disco (vedi [`InstalledState`]).
    Installed,
}

impl PackStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            PackStatus::Planned => "planned",
            PackStatus::Available => "available",
            PackStatus::Installed => "installed",
        }
    }

    pub fn from_str(slug: &str) -> Option<PackStatus> {
        match slug {
            "planned" => Some(PackStatus::Planned),
            "available" => Some(PackStatus::Available),
            "installed" => Some(PackStatus::Installed),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            PackStatus::Planned => "In arrivo",
            PackStatus::Available => "Disponibile",
            PackStatus::Installed => "Installato",
        }
    }
}

// ---------------------------------------------------------------- manifest

/// Un pacchetto opzionale scaricabile.
///
/// `size_bytes` per le voci `Planned` è una **stima** dichiarata nella
/// descrizione; `url`/`sha256` restano vuoti finché l'asset non esiste.
#[derive(Clone, Debug, PartialEq)]
pub struct Pack {
    pub id: String,
    pub name: String,
    pub version: String,
    pub category: PackCategory,
    pub size_bytes: u64,
    /// SHA-256 esadecimale del file scaricabile; vuota se non pubblicato.
    pub sha256: String,
    /// URL HTTPS dell'asset; vuota se non pubblicato.
    pub url: String,
    pub status: PackStatus,
    pub description: String,
    pub license: String,
}

impl Pack {
    fn to_json(&self) -> Json {
        json::obj(alloc::vec![
            ("id", json::s(&self.id)),
            ("name", json::s(&self.name)),
            ("version", json::s(&self.version)),
            ("category", json::s(self.category.as_str())),
            // f64 rappresenta esattamente gli interi fino a 2^53: più che
            // abbastanza per dimensioni di pacchetti.
            ("size_bytes", json::n(self.size_bytes as f64)),
            ("sha256", json::s(&self.sha256)),
            ("url", json::s(&self.url)),
            ("status", json::s(self.status.as_str())),
            ("description", json::s(&self.description)),
            ("license", json::s(&self.license)),
        ])
    }

    fn from_json(value: &Json) -> Result<Pack, String> {
        let text = |key: &str| -> String {
            value
                .get(key)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned()
        };
        let category_slug = text("category");
        let category = PackCategory::from_str(&category_slug)
            .ok_or_else(|| format!("categoria pacchetto sconosciuta: '{category_slug}'"))?;
        let status_slug = text("status");
        let status = if status_slug.is_empty() {
            PackStatus::Planned
        } else {
            PackStatus::from_str(&status_slug)
                .ok_or_else(|| format!("stato pacchetto sconosciuto: '{status_slug}'"))?
        };
        let size_bytes = match value.get("size_bytes") {
            Some(Json::Num(n)) if n.is_finite() && *n >= 0.0 => *n as u64,
            Some(_) => return Err("size_bytes deve essere un numero >= 0".to_owned()),
            None => 0,
        };
        Ok(Pack {
            id: text("id"),
            name: text("name"),
            version: text("version"),
            category,
            size_bytes,
            sha256: text("sha256"),
            url: text("url"),
            status,
            description: text("description"),
            license: text("license"),
        })
    }
}

/// Manifest dei pacchetti: la lista che la CLI mostra e da cui pianifica.
#[derive(Clone, Debug, PartialEq)]
pub struct PackManifest {
    pub version: u32,
    pub packs: Vec<Pack>,
}

impl PackManifest {
    /// Parsa un manifest JSON: `{ "version": 1, "packs": [ {...}, ... ] }`.
    pub fn parse_json(text: &str) -> Result<PackManifest, String> {
        let root = json::parse(text)?;
        let version = root
            .get("version")
            .and_then(|v| v.as_i64())
            .filter(|v| *v >= 0)
            .unwrap_or(1) as u32;
        let items = root
            .get("packs")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| "manifest: manca l'array 'packs'".to_owned())?;
        let mut packs = Vec::with_capacity(items.len());
        for item in items {
            packs.push(Pack::from_json(item)?);
        }
        Ok(PackManifest { version, packs })
    }

    pub fn to_json_string(&self) -> String {
        let root = json::obj(alloc::vec![
            ("version", json::n(self.version as f64)),
            (
                "packs",
                Json::Arr(self.packs.iter().map(|p| p.to_json()).collect()),
            ),
        ]);
        json::stringify_pretty(&root)
    }

    /// Problemi del manifest, uno per stringa (vuoto = manifest pulito).
    ///
    /// Controlla: id vuoti o duplicati, `size_bytes` a zero, `sha256`
    /// presente ma non esadecimale da 64 caratteri, `url` presente ma non
    /// HTTPS, pacchetto `Available` senza URL o checksum. Un pacchetto
    /// `Planned` senza URL/checksum **non** è un problema: è lo stato
    /// onesto di un asset non ancora pubblicato.
    pub fn validate(&self) -> Vec<String> {
        let mut problems = Vec::new();
        for (i, pack) in self.packs.iter().enumerate() {
            if pack.id.trim().is_empty() {
                problems.push(format!("pacchetto #{i}: id vuoto"));
            } else if self.packs[..i].iter().any(|p| p.id == pack.id) {
                problems.push(format!("id duplicato: '{}'", pack.id));
            }
            if pack.size_bytes == 0 {
                problems.push(format!("'{}': size_bytes è 0", pack.id));
            }
            if !pack.sha256.is_empty()
                && (pack.sha256.len() != 64
                    || !pack.sha256.bytes().all(|b| b.is_ascii_hexdigit()))
            {
                problems.push(format!(
                    "'{}': sha256 non è esadecimale da 64 caratteri",
                    pack.id
                ));
            }
            if !pack.url.is_empty() && !pack.url.starts_with("https://") {
                problems.push(format!("'{}': url non HTTPS: '{}'", pack.id, pack.url));
            }
            if pack.status == PackStatus::Available {
                if pack.url.is_empty() {
                    problems.push(format!(
                        "'{}': status available ma url vuota",
                        pack.id
                    ));
                }
                if pack.sha256.is_empty() {
                    problems.push(format!(
                        "'{}': status available ma sha256 vuota",
                        pack.id
                    ));
                }
            }
        }
        problems
    }

    pub fn total_bytes(&self) -> u64 {
        self.packs
            .iter()
            .fold(0u64, |acc, p| acc.saturating_add(p.size_bytes))
    }

    pub fn by_category(&self, category: PackCategory) -> Vec<&Pack> {
        self.packs
            .iter()
            .filter(|p| p.category == category)
            .collect()
    }

    pub fn get(&self, id: &str) -> Option<&Pack> {
        self.packs.iter().find(|p| p.id == id)
    }
}

/// Manifest embedded nel core: il catalogo pianificato dei pacchetti.
///
/// Tutte le voci sono [`PackStatus::Planned`] con URL e checksum vuoti e
/// dimensioni **stimate** (dichiarate nelle descrizioni): gli asset non
/// esistono ancora e nessun URL viene inventato. Le versioni
/// `"planned-1"` dicono la stessa cosa. Le licenze sono quelle attese e
/// vanno verificate alla pubblicazione effettiva di ciascun asset.
///
/// Le voci rispecchiano i componenti reali del bundle Full
/// (`packaging/full-bundle-manifest.json`, assemblato da
/// `scripts/build_full_bundle.py`): FFmpeg BtbN LGPL-3.0, Qwen2.5-1.5B
/// GGUF Apache-2.0, Whisper small-q5_1 MIT, U2-Net Apache-2.0,
/// Real-ESRGAN BSD-3-Clause, font SIL OFL. Restano `Planned` finché
/// l'asset bundle non è pubblicato in GitHub Releases.
///
/// Totale stimato: circa 2,26 GB (tutte le piattaforme FFmpeg incluse;
/// per singola piattaforma il bundle Full sta sotto i 2 GiB) — sopra un
/// budget tipo 999 MB, così [`plan_for_budget_mb`] seleziona un
/// sottoinsieme sensato rimandando i modelli più pesanti.
pub fn embedded_manifest() -> PackManifest {
    // Dimensioni in byte decimali (1 MB = 1_000_000 byte, come human_bytes).
    const MB: u64 = 1_000_000;
    let pack = |id: &str,
                name: &str,
                category: PackCategory,
                size_mb: u64,
                description: &str,
                license: &str|
     -> Pack {
        Pack {
            id: id.to_owned(),
            name: name.to_owned(),
            version: "planned-1".to_owned(),
            category,
            size_bytes: size_mb * MB,
            sha256: String::new(),
            url: String::new(),
            status: PackStatus::Planned,
            description: description.to_owned(),
            license: license.to_owned(),
        }
    };
    PackManifest {
        version: 1,
        packs: alloc::vec![
            pack(
                "ffmpeg-windows-x64",
                "FFmpeg BtbN LGPL per Windows x64",
                PackCategory::FfmpegCodec,
                180,
                "Build statica FFmpeg BtbN (variante LGPL, senza libx264/libx265) per import/export su Windows x64, come nel bundle Full. Dimensione stimata; scarica solo la build della tua piattaforma.",
                "LGPL-3.0-or-later (build BtbN lgpl; fonte github.com/BtbN/FFmpeg-Builds)",
            ),
            pack(
                "ffmpeg-linux-x64",
                "FFmpeg BtbN LGPL per Linux x64",
                PackCategory::FfmpegCodec,
                170,
                "Build statica FFmpeg BtbN (variante LGPL, senza libx264/libx265) per import/export su Linux x64, come nel bundle Full. Dimensione stimata; scarica solo la build della tua piattaforma.",
                "LGPL-3.0-or-later (build BtbN lgpl; fonte github.com/BtbN/FFmpeg-Builds)",
            ),
            pack(
                "ffmpeg-macos-arm64",
                "FFmpeg per macOS Apple Silicon",
                PackCategory::FfmpegCodec,
                85,
                "Build FFmpeg per import/export su macOS arm64 (BtbN non pubblica build macOS: sorgente da scegliere). Dimensione stimata; scarica solo la build della tua piattaforma.",
                "LGPL-3.0-or-later se build LGPL, da verificare alla pubblicazione",
            ),
            pack(
                "templates-titoli",
                "Template titoli e preset",
                PackCategory::Templates,
                120,
                "Titoli animati, lower-third, preset di effetti e transizioni pronti all'uso. Dimensione stimata.",
                "Contenuti originali del progetto (licenza da dichiarare alla pubblicazione)",
            ),
            pack(
                "lut-font-liberi",
                "LUT e font liberi",
                PackCategory::LutFonts,
                60,
                "Raccolta di LUT cinematografiche e font liberamente ridistribuibili. Dimensione stimata.",
                "Font SIL OFL 1.1 (Montserrat, Inter, JetBrains Mono, Playfair Display, Oswald, Bebas Neue da google/fonts, con OFL.txt); LUT originali MIT",
            ),
            pack(
                "progetti-esempio",
                "Progetti di esempio",
                PackCategory::Examples,
                80,
                "Progetti VTool completi da aprire e modificare per imparare timeline, nodi ed effetti. Dimensione stimata (media inclusa).",
                "Contenuti originali del progetto; eventuali media di terzi con licenza libera dichiarata",
            ),
            pack(
                "docs-offline",
                "Documentazione offline",
                PackCategory::Docs,
                40,
                "Manuale completo e riferimento effetti/nodi consultabili senza rete. Dimensione stimata.",
                "Documentazione del progetto (licenza da dichiarare alla pubblicazione)",
            ),
            pack(
                "ai-matting",
                "Modello IA scontorno U2-Net ONNX",
                PackCategory::AiMatting,
                168,
                "U2-Net (u2net.onnx) per scontorno soggetto/sfondo senza green screen, come nel bundle Full. Dimensione stimata. Escluso bria-rmbg (CC BY-NC, non commerciale).",
                "Apache-2.0 (xuebinqin/U-2-Net; distribuzione ONNX rembg MIT)",
            ),
            pack(
                "ai-transcribe-whisper",
                "Modello IA trascrizione Whisper small q5_1",
                PackCategory::AiTranscribe,
                190,
                "ggml-small-q5_1 multilingue per sottotitoli automatici, anche in italiano, come nel bundle Full. Dimensione stimata.",
                "MIT (modelli OpenAI Whisper; formato ggml whisper.cpp, huggingface.co/ggerganov/whisper.cpp)",
            ),
            pack(
                "ai-upscale",
                "Upscale Real-ESRGAN ncnn-vulkan",
                PackCategory::AiUpscale,
                45,
                "Real-ESRGAN ncnn-vulkan con modelli x4plus per super-risoluzione clip SD/HD, come nel bundle Full. Dimensione stimata.",
                "BSD-3-Clause (xinntao/Real-ESRGAN)",
            ),
            pack(
                "ai-chat-qwen-gguf",
                "Modello IA chat Qwen2.5-1.5B GGUF Q4_K_M",
                PackCategory::AiChat,
                1120,
                "Qwen2.5-1.5B-Instruct GGUF Q4_K_M per assistente locale senza rete, come nel bundle Full; in alternativa un proprio file GGUF. Dimensione stimata.",
                "Apache-2.0 (Qwen/Qwen2.5-1.5B-Instruct-GGUF su Hugging Face)",
            ),
        ],
    }
}

// ---------------------------------------------------------------- piano

/// Risultato di [`plan_download`]: cosa scaricare entro un budget.
#[derive(Clone, Debug, PartialEq)]
pub struct PackPlan {
    pub selected: Vec<Pack>,
    pub total_bytes: u64,
    pub budget_bytes: u64,
}

impl PackPlan {
    /// Byte di budget rimasti inutilizzati.
    pub fn remaining_bytes(&self) -> u64 {
        self.budget_bytes.saturating_sub(self.total_bytes)
    }
}

/// Pianifica il download entro `budget_bytes`.
///
/// Selezione greedy per valore pratico: prima la priorità di categoria
/// ([`PackCategory::priority`]: codec e contenuti leggeri prima dei
/// modelli IA pesanti), dentro la stessa categoria dimensione crescente
/// (a parità di categoria, più pacchetti leggeri battono uno pesante).
/// Un pacchetto che non entra nel budget residuo viene saltato e si
/// prova il successivo, così il budget viene riempito bene senza mai
/// superarlo. Nessun duplicato (id ripetuti nel manifest contano una
/// volta sola). Se `categories` è dato, considera solo quelle categorie.
///
/// Nota: non filtra per piattaforma (vedi doc del modulo) né per stato:
/// anche i pacchetti `Planned` possono entrare nel piano, perché il piano
/// serve anche a mostrare "quanto peserebbe" prima della pubblicazione;
/// sarà la CLI a scaricare solo gli `Available`.
pub fn plan_download(
    manifest: &PackManifest,
    budget_bytes: u64,
    categories: Option<&[PackCategory]>,
) -> PackPlan {
    let mut candidates: Vec<&Pack> = manifest
        .packs
        .iter()
        .filter(|p| categories.map_or(true, |cats| cats.contains(&p.category)))
        .collect();
    candidates.sort_by(|a, b| {
        a.category
            .priority()
            .cmp(&b.category.priority())
            .then_with(|| a.size_bytes.cmp(&b.size_bytes))
            .then_with(|| a.id.cmp(&b.id))
    });
    let mut selected: Vec<Pack> = Vec::new();
    let mut total_bytes: u64 = 0;
    for pack in candidates {
        if selected.iter().any(|p: &Pack| p.id == pack.id) {
            continue;
        }
        if total_bytes.saturating_add(pack.size_bytes) <= budget_bytes {
            total_bytes += pack.size_bytes;
            selected.push(pack.clone());
        }
    }
    PackPlan {
        selected,
        total_bytes,
        budget_bytes,
    }
}

/// Come [`plan_download`] senza filtro categorie, con budget in MB
/// **decimali**: 1 MB = 1_000_000 byte (come [`human_bytes`]).
pub fn plan_for_budget_mb(manifest: &PackManifest, budget_mb: u64) -> PackPlan {
    plan_download(manifest, budget_mb.saturating_mul(1_000_000), None)
}

// ---------------------------------------------------------------- installati

/// Stato dei pacchetti installati: coppie `(id, versione)`.
///
/// Si serializza nel file `packs/.installed.json`; il contenuto di ogni
/// pacchetto vive in `packs/<id>/`. Lettura/scrittura del file e download
/// sono compito della CLI: qui solo conversioni pure da/a stringa.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InstalledState {
    pub installed: Vec<(String, String)>,
}

impl InstalledState {
    pub fn new() -> Self {
        InstalledState {
            installed: Vec::new(),
        }
    }

    /// Formato: `{ "version": 1, "installed": [ {"id": ..., "version": ...} ] }`.
    pub fn to_json_string(&self) -> String {
        let root = json::obj(alloc::vec![
            ("version", json::n(1.0)),
            (
                "installed",
                Json::Arr(
                    self.installed
                        .iter()
                        .map(|(id, version)| {
                            json::obj(alloc::vec![
                                ("id", json::s(id)),
                                ("version", json::s(version)),
                            ])
                        })
                        .collect(),
                ),
            ),
        ]);
        json::stringify_pretty(&root)
    }

    pub fn from_json_string(text: &str) -> Result<InstalledState, String> {
        let root = json::parse(text)?;
        let items = root
            .get("installed")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| "stato installati: manca l'array 'installed'".to_owned())?;
        let mut state = InstalledState::new();
        for item in items {
            let id = item
                .get("id")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "stato installati: voce senza 'id'".to_owned())?;
            let version = item
                .get("version")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            state.mark_installed(id, version);
        }
        Ok(state)
    }

    pub fn is_installed(&self, id: &str) -> bool {
        self.installed.iter().any(|(installed_id, _)| installed_id == id)
    }

    pub fn installed_version(&self, id: &str) -> Option<&str> {
        self.installed
            .iter()
            .find(|(installed_id, _)| installed_id == id)
            .map(|(_, version)| version.as_str())
    }

    /// Registra (o aggiorna la versione di) un pacchetto installato.
    pub fn mark_installed(&mut self, id: &str, version: &str) {
        if let Some(slot) = self
            .installed
            .iter_mut()
            .find(|(installed_id, _)| installed_id == id)
        {
            slot.1 = version.to_owned();
        } else {
            self.installed.push((id.to_owned(), version.to_owned()));
        }
    }

    /// Byte occupati dai pacchetti installati secondo il manifest
    /// (id installati ma assenti dal manifest non contano: dimensione
    /// sconosciuta).
    pub fn installed_bytes(&self, manifest: &PackManifest) -> u64 {
        manifest
            .packs
            .iter()
            .filter(|p| self.is_installed(&p.id))
            .fold(0u64, |acc, p| acc.saturating_add(p.size_bytes))
    }
}

/// Pacchetti del piano non ancora installati: cosa resta da scaricare.
pub fn missing_from_plan(plan: &PackPlan, state: &InstalledState) -> Vec<Pack> {
    plan.selected
        .iter()
        .filter(|p| !state.is_installed(&p.id))
        .cloned()
        .collect()
}

// ---------------------------------------------------------------- utilità

/// Dimensione leggibile in unità decimali con un decimale:
/// `999 B`, `1.5 KB`, `90.0 MB`, `1.5 GB` (1 KB = 1_000 byte).
pub fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    if n < 1_000 {
        return format!("{n} B");
    }
    let mut value = n as f64;
    let mut unit = 0usize;
    while value >= 1_000.0 && unit < UNITS.len() - 1 {
        value /= 1_000.0;
        unit += 1;
    }
    // 999_999 byte -> 1000.0 KB: promuovi a 1.0 MB invece di mostrarlo.
    if value >= 999.95 && unit < UNITS.len() - 1 {
        value /= 1_000.0;
        unit += 1;
    }
    format!("{value:.1} {}", UNITS[unit])
}

impl ToString for PackCategory {
    fn to_string(&self) -> String {
        self.as_str().to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn sha256_vettori_noti() {
        // Vettori FIPS 180-4 / NIST noti.
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // Vettore FIPS da 56 byte (padding a cavallo di due blocchi).
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn sha256_milione_di_a() {
        let data = vec![b'a'; 1_000_000];
        assert_eq!(
            sha256_hex(&data),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn sha256_update_a_chunk_uguale_one_shot() {
        let data: Vec<u8> = (0..10_000u32).map(|i| (i % 251) as u8).collect();
        let mut h = Sha256::new();
        // Chunk di dimensioni irregolari, anche a cavallo dei blocchi da 64.
        let mut offset = 0;
        for chunk_len in [1usize, 63, 64, 65, 7, 1000, 55, 56, 57] {
            h.update(&data[offset..offset + chunk_len]);
            offset += chunk_len;
        }
        h.update(&data[offset..]);
        h.update(&[]);
        assert_eq!(h.finalize(), Sha256::digest(&data));
    }

    #[test]
    fn verify_sha256_case_insensitive_e_validato() {
        let hex = sha256_hex(b"vtool");
        assert!(verify_sha256(b"vtool", &hex));
        assert!(verify_sha256(b"vtool", &hex.to_uppercase()));
        assert!(!verify_sha256(b"altro", &hex));
        assert!(!verify_sha256(b"vtool", ""));
        assert!(!verify_sha256(b"vtool", &hex[..63]));
        assert!(!verify_sha256(b"vtool", &format!("{}zz", &hex[..62])));
    }

    #[test]
    fn categorie_e_stati_round_trip_slug() {
        for cat in PackCategory::ALL {
            assert_eq!(PackCategory::from_str(cat.as_str()), Some(cat));
            assert!(!cat.label().is_empty());
        }
        assert_eq!(PackCategory::FfmpegCodec.as_str(), "ffmpeg-codec");
        assert_eq!(PackCategory::from_str("inesistente"), None);
        for status in [
            PackStatus::Planned,
            PackStatus::Available,
            PackStatus::Installed,
        ] {
            assert_eq!(PackStatus::from_str(status.as_str()), Some(status));
        }
        assert_eq!(PackStatus::from_str("boh"), None);
    }

    #[test]
    fn manifest_embedded_pulito_e_onesto() {
        let manifest = embedded_manifest();
        assert_eq!(manifest.validate(), Vec::<String>::new());
        // Tutto planned, niente URL/checksum inventati, stime dichiarate.
        for pack in &manifest.packs {
            assert_eq!(pack.status, PackStatus::Planned, "{}", pack.id);
            assert!(pack.url.is_empty(), "{}", pack.id);
            assert!(pack.sha256.is_empty(), "{}", pack.id);
            assert!(pack.description.contains("stimat"), "{}", pack.id);
            assert!(!pack.license.is_empty(), "{}", pack.id);
        }
        // Totale ~2,26 GB (componenti bundle Full, tutte le piattaforme
        // FFmpeg incluse; per singola piattaforma sotto i 2 GiB).
        let total = manifest.total_bytes();
        assert!(
            (2_100_000_000..=2_400_000_000).contains(&total),
            "totale embedded: {total}"
        );
        assert_eq!(manifest.by_category(PackCategory::FfmpegCodec).len(), 3);
        assert!(manifest.get("ai-transcribe-whisper").is_some());
    }

    #[test]
    fn manifest_parse_to_json_round_trip() {
        let manifest = embedded_manifest();
        let text = manifest.to_json_string();
        let parsed = PackManifest::parse_json(&text).expect("round-trip JSON");
        assert_eq!(parsed, manifest);
        assert!(PackManifest::parse_json("{}").is_err());
        assert!(PackManifest::parse_json("non json").is_err());
        assert!(PackManifest::parse_json(
            r#"{"version":1,"packs":[{"id":"x","category":"boh","size_bytes":10}]}"#
        )
        .is_err());
    }

    fn pack_di_prova(id: &str, category: PackCategory, size: u64) -> Pack {
        Pack {
            id: id.to_owned(),
            name: id.to_owned(),
            version: "1".to_owned(),
            category,
            size_bytes: size,
            sha256: String::new(),
            url: String::new(),
            status: PackStatus::Planned,
            description: String::new(),
            license: String::new(),
        }
    }

    #[test]
    fn validate_becca_problemi() {
        let mut manifest = PackManifest {
            version: 1,
            packs: vec![
                pack_di_prova("dup", PackCategory::Docs, 10),
                pack_di_prova("dup", PackCategory::Docs, 10),
                pack_di_prova("", PackCategory::Docs, 10),
                pack_di_prova("zero", PackCategory::Docs, 0),
            ],
        };
        let mut cattivo = pack_di_prova("cattivo", PackCategory::Docs, 10);
        cattivo.sha256 = "xyz".to_owned();
        cattivo.url = "http://esempio.invalid/pack.zip".to_owned();
        manifest.packs.push(cattivo);
        let mut disponibile = pack_di_prova("disponibile", PackCategory::Docs, 10);
        disponibile.status = PackStatus::Available; // senza url/sha
        manifest.packs.push(disponibile);

        let problems = manifest.validate();
        let joined = problems.join("\n");
        assert!(joined.contains("duplicato"), "{joined}");
        assert!(joined.contains("id vuoto"), "{joined}");
        assert!(joined.contains("size_bytes è 0"), "{joined}");
        assert!(joined.contains("sha256"), "{joined}");
        assert!(joined.contains("non HTTPS"), "{joined}");
        assert!(joined.contains("available ma url vuota"), "{joined}");
        assert!(joined.contains("available ma sha256 vuota"), "{joined}");

        // Available completo e Planned senza url: nessun problema.
        let mut ok = pack_di_prova("ok", PackCategory::Docs, 10);
        ok.status = PackStatus::Available;
        ok.url = "https://esempio.invalid/pack.zip".to_owned();
        ok.sha256 = sha256_hex(b"contenuto");
        let pulito = PackManifest {
            version: 1,
            packs: vec![ok, pack_di_prova("futuro", PackCategory::Docs, 10)],
        };
        assert_eq!(pulito.validate(), Vec::<String>::new());
    }

    #[test]
    fn piano_999mb_rispetta_budget_e_priorita() {
        let manifest = embedded_manifest();
        let plan = plan_for_budget_mb(&manifest, 999);
        assert_eq!(plan.budget_bytes, 999_000_000);
        assert!(plan.total_bytes <= plan.budget_bytes);
        assert_eq!(
            plan.total_bytes,
            plan.selected.iter().map(|p| p.size_bytes).sum::<u64>()
        );
        let ids: Vec<&str> = plan.selected.iter().map(|p| p.id.as_str()).collect();
        // Codec e template entrano; il modello chat (ultimo per priorità,
        // più pesante) resta fuori.
        assert!(ids.contains(&"ffmpeg-windows-x64"), "{ids:?}");
        assert!(ids.contains(&"templates-titoli"), "{ids:?}");
        assert!(!ids.contains(&"ai-chat-qwen-gguf"), "{ids:?}");
        // Ordine di selezione = priorità di categoria non decrescente.
        let priorities: Vec<u32> = plan
            .selected
            .iter()
            .map(|p| p.category.priority())
            .collect();
        assert!(priorities.windows(2).all(|w| w[0] <= w[1]));
        // Nessun duplicato.
        let mut unici = ids.clone();
        unici.sort_unstable();
        unici.dedup();
        assert_eq!(unici.len(), ids.len());
    }

    #[test]
    fn piano_budget_piccolo_e_categorie_filtrate() {
        let manifest = embedded_manifest();
        // Budget minuscolo: niente entra, totale zero, nessun panico.
        let plan = plan_for_budget_mb(&manifest, 10);
        assert!(plan.selected.is_empty());
        assert_eq!(plan.total_bytes, 0);
        // Solo IA trascrizione+upscale: niente codec/template anche se
        // avrebbero priorità più alta.
        let plan = plan_download(
            &manifest,
            500_000_000,
            Some(&[PackCategory::AiTranscribe, PackCategory::AiUpscale]),
        );
        assert!(plan.total_bytes <= 500_000_000);
        assert_eq!(plan.selected.len(), 2);
        assert!(plan
            .selected
            .iter()
            .all(|p| matches!(p.category, PackCategory::AiTranscribe | PackCategory::AiUpscale)));
        // Budget enorme: entra tutto, totale = totale manifest.
        let plan = plan_for_budget_mb(&manifest, 100_000);
        assert_eq!(plan.total_bytes, manifest.total_bytes());
        assert_eq!(plan.selected.len(), manifest.packs.len());
    }

    #[test]
    fn piano_niente_duplicati_da_manifest_sporco() {
        let manifest = PackManifest {
            version: 1,
            packs: vec![
                pack_di_prova("stesso", PackCategory::Docs, 100),
                pack_di_prova("stesso", PackCategory::Docs, 100),
            ],
        };
        let plan = plan_download(&manifest, 1_000, None);
        assert_eq!(plan.selected.len(), 1);
        assert_eq!(plan.total_bytes, 100);
    }

    #[test]
    fn stato_installato_round_trip_e_missing() {
        let manifest = embedded_manifest();
        let mut state = InstalledState::new();
        assert!(!state.is_installed("ffmpeg-windows-x64"));
        state.mark_installed("ffmpeg-windows-x64", "planned-1");
        state.mark_installed("templates-titoli", "planned-1");
        // Re-mark aggiorna la versione senza duplicare.
        state.mark_installed("templates-titoli", "planned-2");
        assert_eq!(state.installed.len(), 2);
        assert_eq!(state.installed_version("templates-titoli"), Some("planned-2"));

        let text = state.to_json_string();
        let parsed = InstalledState::from_json_string(&text).expect("round-trip stato");
        assert_eq!(parsed, state);
        assert!(InstalledState::from_json_string("{}").is_err());

        assert_eq!(
            state.installed_bytes(&manifest),
            180_000_000 + 120_000_000
        );

        let plan = plan_for_budget_mb(&manifest, 999);
        let missing = missing_from_plan(&plan, &state);
        assert_eq!(missing.len(), plan.selected.len() - 2);
        assert!(missing.iter().all(|p| !state.is_installed(&p.id)));
    }

    #[test]
    fn human_bytes_decimali() {
        assert_eq!(human_bytes(0), "0 B");
        assert_eq!(human_bytes(999), "999 B");
        assert_eq!(human_bytes(1_500), "1.5 KB");
        assert_eq!(human_bytes(90_000_000), "90.0 MB");
        assert_eq!(human_bytes(999_000_000), "999.0 MB");
        assert_eq!(human_bytes(999_999), "1.0 MB");
        assert_eq!(human_bytes(1_465_000_000), "1.5 GB");
    }
}
