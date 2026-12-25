//! Model pack multi-parte — modelli AI grandi come asset di release separati.
//!
//! Perché esiste: un LLM classe 35B (qui Qwen2.5-32B-Instruct GGUF Q4_K_M,
//! ~19.85GB stimati) non entra in un singolo asset GitHub Release (limite
//! 2GiB per asset) e non gira su macchine con 8/16GB RAM senza GPU adeguata.
//! La soluzione onesta è un *model pack* separato dal core: alla
//! pubblicazione il file del modello viene spezzato ([`split_file`]) in
//! parti `<file_name>.part001`, `.part002`, ... da al massimo
//! [`PART_MAX_BYTES`] byte l'una (una release può avere fino a 1000 asset,
//! totale illimitato), ogni parte con il suo SHA-256 in un manifest di
//! release `<id>.sha256.json`. L'utente scarica le parti con resume
//! (`curl -L -C -`), poi [`verify_and_assemble`] verifica lo SHA-256 di
//! ogni parte e riassembla il file unico in streaming (mai tutto in RAM:
//! 20GB non devono passare dalla memoria).
//!
//! Onestà dei dati: il manifest embedded ([`embedded_manifest`], copia di
//! `packaging/model-packs.json` — un test verifica che non divergano)
//! dichiara dimensioni **stimate** (`size_estimate_bytes`,
//! `parts_estimate`) e URL upstream reali (repo ufficiali Qwen su Hugging
//! Face, whisper.cpp, rembg). Dimensioni e SHA-256 reali esistono solo
//! alla pubblicazione delle parti: qui nessuno checksum viene inventato.
//! Scaricare il 32B non significa poterlo eseguire: [`recommend`] dichiara
//! i requisiti (32B: RAM>=32GB oppure VRAM>=24GB) e consiglia il modello
//! LLM più grande che gira davvero sull'hardware dichiarato.
//!
//! Zero dipendenze: parsing con [`crate::json`], SHA-256 con
//! [`crate::packs::Sha256`] (incrementale, per lo streaming) e le helper
//! [`crate::packs::sha256_hex`]/[`crate::packs::verify_sha256`]. La logica
//! pura (manifest, piano parti, raccomandazione) è no_std-friendly con
//! `alloc`; le funzioni su filesystem richiedono la feature `std`.

use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use crate::json::{self, Json};

#[cfg(all(feature = "std", not(feature = "no-std")))]
use crate::packs::Sha256;
#[cfg(all(feature = "std", not(feature = "no-std")))]
use std::fs::File;
#[cfg(all(feature = "std", not(feature = "no-std")))]
use std::io::{BufReader, BufWriter, Read, Write};
#[cfg(all(feature = "std", not(feature = "no-std")))]
use std::path::{Path, PathBuf};

/// Dimensione massima di una parte di model pack: 1.9GB decimali, sotto il
/// limite di 2GiB (2_147_483_648 byte) per singolo asset GitHub Release,
/// con margine per eventuali metadati.
pub const PART_MAX_BYTES: u64 = 1_900_000_000;

/// Copia embedded di `packaging/model-packs.json` (il file sta fuori dal
/// crate, quindi niente `include_str!` portabile: la copia è generata a
/// mano e il test `embedded_coincide_con_packaging` la confronta con il
/// file nel repo quando è presente).
pub const EMBEDDED_MANIFEST_JSON: &str = r#"{
  "models": [
    {
      "file_name": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
      "id": "qwen2.5-1.5b",
      "kind": "llm",
      "license": "Apache-2.0",
      "min_ram_gb": 4,
      "min_vram_gb": 0,
      "name": "Qwen2.5-1.5B-Instruct GGUF Q4_K_M",
      "notes": "Dimensione stimata (~1.12GB): sta in una singola parte sotto il limite asset GitHub Release di 2GiB. Parti generate alla pubblicazione spezzando il file (split in <file_name>.part001, .part002, ...); sha256 per parte e totale nel manifest di release (<id>.sha256.json). Qui solo stime: dimensione e sha256 reali si registrano alla pubblicazione.",
      "parts_estimate": 1,
      "recommended_profile": "8GB RAM (CPU ok)",
      "size_estimate_bytes": 1120000000,
      "source": "Hugging Face, repo ufficiale Qwen: Qwen/Qwen2.5-1.5B-Instruct-GGUF",
      "url": "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
    },
    {
      "file_name": "qwen2.5-7b-instruct-q4_k_m.gguf",
      "id": "qwen2.5-7b",
      "kind": "llm",
      "license": "Apache-2.0",
      "min_ram_gb": 10,
      "min_vram_gb": 8,
      "name": "Qwen2.5-7B-Instruct GGUF Q4_K_M",
      "notes": "Dimensione stimata (~4.68GB): supera il limite di 2GiB per singolo asset GitHub Release, quindi va pubblicato come model pack multi-parte (stima 3 parti da max 1.9GB). Parti generate alla pubblicazione spezzando il file (split in <file_name>.part001, .part002, ...); sha256 per parte e totale nel manifest di release (<id>.sha256.json), download con resume per parte e riassemblaggio verificato. Qui solo stime: dimensione e sha256 reali si registrano alla pubblicazione.",
      "parts_estimate": 3,
      "recommended_profile": "16GB RAM, oppure GPU con 8GB VRAM",
      "size_estimate_bytes": 4680000000,
      "source": "Hugging Face, repo ufficiale Qwen: Qwen/Qwen2.5-7B-Instruct-GGUF",
      "url": "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF/resolve/main/qwen2.5-7b-instruct-q4_k_m.gguf"
    },
    {
      "file_name": "qwen2.5-14b-instruct-q4_k_m.gguf",
      "id": "qwen2.5-14b",
      "kind": "llm",
      "license": "Apache-2.0",
      "min_ram_gb": 18,
      "min_vram_gb": 12,
      "name": "Qwen2.5-14B-Instruct GGUF Q4_K_M",
      "notes": "Dimensione stimata (~8.99GB): model pack multi-parte obbligatorio (stima 5 parti da max 1.9GB, sotto il limite di 2GiB per asset GitHub Release; una release puo' avere fino a 1000 asset). Parti generate alla pubblicazione spezzando il file (split in <file_name>.part001, .part002, ...); sha256 per parte e totale nel manifest di release (<id>.sha256.json), download con resume per parte e riassemblaggio verificato. Su 16GB RAM senza GPU adeguata non gira in modo usabile. Qui solo stime: dimensione e sha256 reali si registrano alla pubblicazione.",
      "parts_estimate": 5,
      "recommended_profile": "32GB RAM, oppure GPU con 12GB VRAM",
      "size_estimate_bytes": 8990000000,
      "source": "Hugging Face, repo ufficiale Qwen: Qwen/Qwen2.5-14B-Instruct-GGUF",
      "url": "https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-GGUF/resolve/main/qwen2.5-14b-instruct-q4_k_m.gguf"
    },
    {
      "file_name": "qwen2.5-32b-instruct-q4_k_m.gguf",
      "id": "qwen2.5-32b",
      "kind": "llm",
      "license": "Apache-2.0",
      "min_ram_gb": 32,
      "min_vram_gb": 24,
      "name": "Qwen2.5-32B-Instruct GGUF Q4_K_M",
      "notes": "Classe 35B richiesta: Qwen2.5-32B Q4_K_M pesa ~19.85GB stimati, non entra in un singolo asset GitHub Release da 2GiB e NON gira su 8/16GB RAM senza GPU adeguata. Soluzione model pack multi-parte: stima 11 parti da max 1.9GB (una release puo' avere fino a 1000 asset, totale illimitato), download con resume per parte, sha256 per parte e riassemblaggio verificato; servono ~20GB disco a regime e circa il doppio durante download parti + assemblaggio. Parti generate alla pubblicazione spezzando il file (split in <file_name>.part001, .part002, ...); sha256 per parte e totale nel manifest di release (<id>.sha256.json). Qui solo stime: dimensione e sha256 reali si registrano alla pubblicazione. Requisito dichiarato: RAM>=32GB oppure VRAM>=24GB.",
      "parts_estimate": 11,
      "recommended_profile": "32GB+ RAM, oppure GPU con 24GB VRAM",
      "size_estimate_bytes": 19850000000,
      "source": "Hugging Face, repo ufficiale Qwen: Qwen/Qwen2.5-32B-Instruct-GGUF",
      "url": "https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-GGUF/resolve/main/qwen2.5-32b-instruct-q4_k_m.gguf"
    },
    {
      "file_name": "ggml-small-q5_1.bin",
      "id": "whisper-small-q5_1",
      "kind": "stt",
      "license": "MIT",
      "min_ram_gb": 2,
      "min_vram_gb": 0,
      "name": "Whisper small q5_1 (ggml, multilingue)",
      "notes": "Dimensione stimata (~190MB): modello singolo, 1 parte, sta in un asset GitHub Release. Per la trascrizione/sottotitoli locali, anche in italiano. Sha256 reale da registrare alla pubblicazione nel manifest di release (<id>.sha256.json); qui solo stima.",
      "parts_estimate": 1,
      "recommended_profile": "8GB RAM (CPU ok)",
      "size_estimate_bytes": 190000000,
      "source": "Hugging Face: ggerganov/whisper.cpp (modelli OpenAI Whisper, formato ggml)",
      "url": "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin"
    },
    {
      "file_name": "u2net.onnx",
      "id": "u2net",
      "kind": "matting",
      "license": "Apache-2.0",
      "min_ram_gb": 2,
      "min_vram_gb": 0,
      "name": "U2-Net ONNX (scontorno soggetto/sfondo)",
      "notes": "Dimensione stimata (~168MB): modello singolo, 1 parte, sta in un asset GitHub Release. Per scontorno/matting senza green screen. Sha256 reale da registrare alla pubblicazione nel manifest di release (<id>.sha256.json); qui solo stima.",
      "parts_estimate": 1,
      "recommended_profile": "8GB RAM (CPU ok)",
      "size_estimate_bytes": 168000000,
      "source": "GitHub: danielgatis/rembg, release v0.0.0 (modello U-2-Net di xuebinqin)",
      "url": "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"
    },
    {
      "file_name": "qwen3.6-35b-a3b-q4_k_m.gguf",
      "id": "qwen3.6-35b-a3b-q4_k_m",
      "kind": "llm",
      "license": "da verificare sul repo del modello (Qwen3.6-35B-A3B)",
      "min_ram_gb": 32,
      "min_vram_gb": 24,
      "name": "Qwen3.6-35B-A3B MoE GGUF Q4_K_M",
      "notes": "Quant piena ~19-21GB stimati. MoE 35B totali / ~3B attivi per token. Parti generate alla pubblicazione spezzando il file (split in <file_name>.part001...); sha256 per parte e totale nel manifest di release (<id>.sha256.json). Qui solo stime. Inferenza stratificata GPU/RAM/SSD: vedi docs/COMPOSITING.md sezione 18 e vtool-cli models plan --model qwen3.6-35b-a3b. Licenza da verificare sul repo GGUF scelto prima della ridistribuzione.",
      "parts_estimate": 11,
      "recommended_profile": "64GB RAM + 24GB VRAM (review Strata: 32-52GB RAM)",
      "size_estimate_bytes": 20000000000,
      "source": "Repo GGUF Qwen3.6-35B-A3B da pinnare alla pubblicazione (URL non inventata)",
      "url": ""
    },
    {
      "file_name": "qwen3.6-35b-a3b-q3_k_m.gguf",
      "id": "qwen3.6-35b-a3b-q3_k_m",
      "kind": "llm",
      "license": "da verificare sul repo del modello (Qwen3.6-35B-A3B)",
      "min_ram_gb": 24,
      "min_vram_gb": 16,
      "name": "Qwen3.6-35B-A3B MoE GGUF Q3_K_M",
      "notes": "Compromesso ~16,5GB stimati. MoE 35B totali / ~3B attivi per token. Parti generate alla pubblicazione spezzando il file (split in <file_name>.part001...); sha256 per parte e totale nel manifest di release (<id>.sha256.json). Qui solo stime. Inferenza stratificata GPU/RAM/SSD: vedi docs/COMPOSITING.md sezione 18 e vtool-cli models plan --model qwen3.6-35b-a3b. Licenza da verificare sul repo GGUF scelto prima della ridistribuzione.",
      "parts_estimate": 9,
      "recommended_profile": "32GB RAM + 12GB VRAM",
      "size_estimate_bytes": 16500000000,
      "source": "Repo GGUF Qwen3.6-35B-A3B da pinnare alla pubblicazione (URL non inventata)",
      "url": ""
    },
    {
      "file_name": "qwen3.6-35b-a3b-q2_k.gguf",
      "id": "qwen3.6-35b-a3b-q2_k",
      "kind": "llm",
      "license": "da verificare sul repo del modello (Qwen3.6-35B-A3B)",
      "min_ram_gb": 24,
      "min_vram_gb": 24,
      "name": "Qwen3.6-35B-A3B MoE GGUF Q2_K",
      "notes": "Quant estrema ~12,5GB, qualita ridotta. MoE 35B totali / ~3B attivi per token. Parti generate alla pubblicazione spezzando il file (split in <file_name>.part001...); sha256 per parte e totale nel manifest di release (<id>.sha256.json). Qui solo stime. Inferenza stratificata GPU/RAM/SSD: vedi docs/COMPOSITING.md sezione 18 e vtool-cli models plan --model qwen3.6-35b-a3b. Licenza da verificare sul repo GGUF scelto prima della ridistribuzione.",
      "parts_estimate": 7,
      "recommended_profile": "24GB RAM + 8GB VRAM; su 16GB+8GB solo sperimentale lento con offload MoE+mmap SSD",
      "size_estimate_bytes": 12500000000,
      "source": "Repo GGUF Qwen3.6-35B-A3B da pinnare alla pubblicazione (URL non inventata)",
      "url": ""
    },
    {
      "file_name": "qwen3.6-35b-a3b-iq2_xxs.gguf",
      "id": "qwen3.6-35b-a3b-iq2_xxs",
      "kind": "llm",
      "license": "da verificare sul repo del modello (Qwen3.6-35B-A3B)",
      "min_ram_gb": 20,
      "min_vram_gb": 16,
      "name": "Qwen3.6-35B-A3B MoE GGUF IQ2_XXS",
      "notes": "Quant estrema ~10,6GB, qualita molto ridotta. MoE 35B totali / ~3B attivi per token. Parti generate alla pubblicazione spezzando il file (split in <file_name>.part001...); sha256 per parte e totale nel manifest di release (<id>.sha256.json). Qui solo stime. Inferenza stratificata GPU/RAM/SSD: vedi docs/COMPOSITING.md sezione 18 e vtool-cli models plan --model qwen3.6-35b-a3b. Licenza da verificare sul repo GGUF scelto prima della ridistribuzione.",
      "parts_estimate": 6,
      "recommended_profile": "20GB RAM + 8GB VRAM; su 16GB+8GB solo sperimentale lento",
      "size_estimate_bytes": 10600000000,
      "source": "Repo GGUF Qwen3.6-35B-A3B da pinnare alla pubblicazione (URL non inventata)",
      "url": ""
    }
  ],
  "part_max_bytes": 1900000000,
  "version": 1
}"#;

/// Tipo di modello nel catalogo.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelKind {
    /// LLM locale (chat/assistente), file GGUF.
    Llm,
    /// Speech-to-text (trascrizione/sottotitoli).
    Stt,
    /// Matting/scontorno soggetto-sfondo.
    Matting,
}

impl ModelKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            ModelKind::Llm => "llm",
            ModelKind::Stt => "stt",
            ModelKind::Matting => "matting",
        }
    }

    pub fn from_str(slug: &str) -> Option<ModelKind> {
        match slug {
            "llm" => Some(ModelKind::Llm),
            "stt" => Some(ModelKind::Stt),
            "matting" => Some(ModelKind::Matting),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            ModelKind::Llm => "LLM locale",
            ModelKind::Stt => "trascrizione (STT)",
            ModelKind::Matting => "scontorno (matting)",
        }
    }
}

/// Un modello del catalogo model-pack (una voce di `model-packs.json`).
///
/// `size_estimate_bytes` e `parts_estimate` sono **stime dichiarate**: i
/// valori reali (e gli SHA-256 per parte) si registrano alla pubblicazione
/// delle parti nella release. `min_vram_gb == 0` significa "gira su CPU,
/// nessuna GPU richiesta"; altrimenti RAM e VRAM sono alternative
/// (basta soddisfarne una, vedi [`ModelPack::fits`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ModelPack {
    pub id: String,
    pub name: String,
    pub kind: ModelKind,
    pub license: String,
    /// Provenienza dichiarata (repo upstream ufficiale).
    pub source: String,
    /// URL HTTPS del file singolo upstream (download diretto con resume).
    pub url: String,
    pub file_name: String,
    pub size_estimate_bytes: u64,
    pub parts_estimate: u32,
    pub min_ram_gb: u32,
    pub min_vram_gb: u32,
    pub recommended_profile: String,
    pub notes: String,
}

impl ModelPack {
    /// `true` se l'hardware dichiarato soddisfa i requisiti minimi:
    /// RAM sufficiente **oppure** VRAM sufficiente (offload su GPU).
    pub fn fits(&self, ram_gb: u32, vram_gb: u32) -> bool {
        ram_gb >= self.min_ram_gb
            || (self.min_vram_gb > 0 && vram_gb >= self.min_vram_gb)
    }

    /// Requisiti in forma leggibile, es. `RAM>=32GB o VRAM>=24GB` oppure
    /// `RAM>=4GB (CPU ok)`.
    pub fn requirements_label(&self) -> String {
        if self.min_vram_gb > 0 {
            format!("RAM>={}GB o VRAM>={}GB", self.min_ram_gb, self.min_vram_gb)
        } else {
            format!("RAM>={}GB (CPU ok)", self.min_ram_gb)
        }
    }

    /// Dimensioni stimate delle parti con il tetto `part_max_bytes`.
    pub fn planned_parts(&self, part_max_bytes: u64) -> Vec<u64> {
        plan_parts(self.size_estimate_bytes, part_max_bytes)
    }

    fn from_json(value: &Json, index: usize, part_max_bytes: u64) -> Result<ModelPack, String> {
        let text = |key: &str| -> String {
            value
                .get(key)
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned()
        };
        let number = |key: &str| -> Result<Option<u64>, String> {
            match value.get(key) {
                None => Ok(None),
                Some(Json::Num(n)) if n.is_finite() && *n >= 0.0 => Ok(Some(*n as u64)),
                Some(_) => Err(format!(
                    "modello #{index}: '{key}' deve essere un numero >= 0"
                )),
            }
        };
        let id = text("id");
        if id.trim().is_empty() {
            return Err(format!("modello #{index}: manca 'id'"));
        }
        let kind_slug = text("kind");
        let kind = ModelKind::from_str(&kind_slug).ok_or_else(|| {
            format!("modello '{id}': kind sconosciuto '{kind_slug}' (attesi llm|stt|matting)")
        })?;
        let file_name = text("file_name");
        if file_name.trim().is_empty() {
            return Err(format!("modello '{id}': manca 'file_name'"));
        }
        // URL vuota = repo upstream non ancora pinnato (es. Qwen3.6-35B:
        // licenza/URL da verificare prima della pubblicazione). Mai URL
        // inventate: il download resta pianificato finché non è pinnata.
        let url = text("url");
        let size_estimate_bytes = number("size_estimate_bytes")?
            .filter(|n| *n > 0)
            .ok_or_else(|| {
                format!("modello '{id}': 'size_estimate_bytes' deve essere > 0 (stima dichiarata)")
            })?;
        let parts_estimate = match number("parts_estimate")? {
            Some(n) if n > 0 => n as u32,
            _ => plan_parts(size_estimate_bytes, part_max_bytes).len() as u32,
        };
        Ok(ModelPack {
            id,
            name: text("name"),
            kind,
            license: text("license"),
            source: text("source"),
            url,
            file_name,
            size_estimate_bytes,
            parts_estimate,
            min_ram_gb: number("min_ram_gb")?.unwrap_or(0) as u32,
            min_vram_gb: number("min_vram_gb")?.unwrap_or(0) as u32,
            recommended_profile: text("recommended_profile"),
            notes: text("notes"),
        })
    }
}

/// Manifest dei model pack: `{version, part_max_bytes, models: [...]}`.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelManifest {
    pub version: u32,
    pub part_max_bytes: u64,
    pub models: Vec<ModelPack>,
}

impl ModelManifest {
    /// Parsa un manifest JSON nel formato di `packaging/model-packs.json`.
    pub fn parse_json(text: &str) -> Result<ModelManifest, String> {
        let root = json::parse(text)
            .map_err(|e| format!("manifest modelli non valido: {e}"))?;
        let version = root
            .get("version")
            .and_then(|v| v.as_i64())
            .filter(|v| *v >= 0)
            .unwrap_or(1) as u32;
        let part_max_bytes = match root.get("part_max_bytes") {
            Some(Json::Num(n)) if n.is_finite() && *n > 0.0 => *n as u64,
            Some(_) => {
                return Err(
                    "manifest modelli: 'part_max_bytes' deve essere un numero > 0".to_owned(),
                )
            }
            None => PART_MAX_BYTES,
        };
        let items = root
            .get("models")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| "manifest modelli: manca l'array 'models'".to_owned())?;
        let mut models = Vec::with_capacity(items.len());
        for (index, item) in items.iter().enumerate() {
            models.push(ModelPack::from_json(item, index, part_max_bytes)?);
        }
        Ok(ModelManifest {
            version,
            part_max_bytes,
            models,
        })
    }

    pub fn get(&self, id: &str) -> Option<&ModelPack> {
        self.models.iter().find(|m| m.id == id)
    }

    /// Problemi del manifest, uno per stringa (vuoto = pulito): id
    /// duplicati, `parts_estimate` incoerente con dimensione/tetto parte,
    /// URL non HTTPS, licenza vuota, `file_name` con separatori di path
    /// (mai scrivere fuori dalla cartella modelli), tetto parte sopra il
    /// limite asset GitHub Release di 2GiB.
    pub fn validate(&self) -> Vec<String> {
        let mut problems = Vec::new();
        if self.part_max_bytes >= 2_147_483_648 {
            problems.push(format!(
                "part_max_bytes {} è >= 2GiB: una parte non entrerebbe in un asset GitHub Release",
                self.part_max_bytes
            ));
        }
        for (i, model) in self.models.iter().enumerate() {
            if self.models[..i].iter().any(|m| m.id == model.id) {
                problems.push(format!("id duplicato: '{}'", model.id));
            }
            let planned = plan_parts(model.size_estimate_bytes, self.part_max_bytes).len();
            if model.parts_estimate as usize != planned {
                problems.push(format!(
                    "'{}': parts_estimate {} incoerente con stima {} byte / tetto {} (attese {} parti)",
                    model.id, model.parts_estimate, model.size_estimate_bytes,
                    self.part_max_bytes, planned
                ));
            }
            if !model.url.is_empty() && !model.url.starts_with("https://") {
                problems.push(format!("'{}': url non HTTPS: '{}'", model.id, model.url));
            }
            if model.license.trim().is_empty() {
                problems.push(format!("'{}': licenza vuota", model.id));
            }
            if model.file_name.contains('/')
                || model.file_name.contains('\\')
                || model.file_name.contains("..")
            {
                problems.push(format!(
                    "'{}': file_name non deve contenere path: '{}'",
                    model.id, model.file_name
                ));
            }
        }
        problems
    }
}

/// Manifest embedded nel core (copia di `packaging/model-packs.json`).
pub fn embedded_manifest() -> ModelManifest {
    ModelManifest::parse_json(EMBEDDED_MANIFEST_JSON)
        .expect("manifest modelli embedded valido (coperto da test)")
}

/// Tutti i modelli del catalogo embedded, in ordine di manifest
/// (LLM crescente, poi STT e matting).
pub fn embedded_models() -> Vec<ModelPack> {
    embedded_manifest().models
}

/// Un modello del catalogo embedded per id (es. `qwen2.5-32b`).
pub fn find_model(id: &str) -> Option<ModelPack> {
    embedded_manifest().get(id).cloned()
}

/// Nome file della parte `index` (1-based): `<file_name>.part001`, ...
/// Tre cifre coprono fino a 999 parti (limite asset per release: 1000).
pub fn part_file_name(file_name: &str, index: u32) -> String {
    format!("{file_name}.part{index:03}")
}

/// Piano di spezzamento: dimensioni delle parti per un file di
/// `size_bytes` con tetto `part_max_bytes` per parte. Tutte le parti
/// tranne l'ultima sono esattamente `part_max_bytes`.
/// `size_bytes == 0` → nessuna parte; `part_max_bytes == 0` → una sola
/// parte (nessun tetto dichiarato, mai divisione per zero).
pub fn plan_parts(size_bytes: u64, part_max_bytes: u64) -> Vec<u64> {
    if size_bytes == 0 {
        return Vec::new();
    }
    if part_max_bytes == 0 || size_bytes <= part_max_bytes {
        return alloc::vec![size_bytes];
    }
    let full = size_bytes / part_max_bytes;
    let rest = size_bytes % part_max_bytes;
    let mut parts = alloc::vec![part_max_bytes; full as usize];
    if rest > 0 {
        parts.push(rest);
    }
    parts
}

/// Esito di [`recommend`]: il modello consigliato, se rientra nei
/// requisiti dichiarati, il motivo e l'eventuale avviso onesto.
#[derive(Clone, Debug, PartialEq)]
pub struct Recommendation {
    pub model: ModelPack,
    /// `false` solo nel fallback sotto i requisiti minimi (RAM < 4GB):
    /// il modello più piccolo viene consigliato comunque, con `warning`.
    pub fits: bool,
    pub reason: String,
    pub warning: Option<String>,
}

/// Consiglia l'LLM più grande che gira sull'hardware dichiarato
/// (`ram_gb`, `vram_gb`; `vram_gb = 0` se nessuna GPU utile).
///
/// Regole (requisiti dichiarati nel manifest): 1.5B RAM>=4GB, 7B
/// RAM>=10GB o VRAM>=8GB, 14B RAM>=18GB o VRAM>=12GB, 32B RAM>=32GB o
/// VRAM>=24GB. Se neanche il più piccolo rientra (RAM<4GB e VRAM<8GB)
/// consiglia comunque il 1.5B con un warning esplicito, invece di
/// fingere che giri bene.
pub fn recommend(ram_gb: u32, vram_gb: u32) -> Recommendation {
    recommend_in(&embedded_models(), ram_gb, vram_gb)
        .expect("il catalogo embedded contiene almeno un LLM (coperto da test)")
}

/// Come [`recommend`], su un catalogo fornito da chi chiama.
/// `None` se il catalogo non contiene nessun LLM.
pub fn recommend_in(models: &[ModelPack], ram_gb: u32, vram_gb: u32) -> Option<Recommendation> {
    let llms: Vec<&ModelPack> = models.iter().filter(|m| m.kind == ModelKind::Llm).collect();
    let chosen = llms
        .iter()
        .filter(|m| m.fits(ram_gb, vram_gb))
        .max_by_key(|m| m.size_estimate_bytes);
    match chosen {
        Some(model) => {
            let via_ram = ram_gb >= model.min_ram_gb;
            let via_vram = model.min_vram_gb > 0 && vram_gb >= model.min_vram_gb;
            let how = match (via_ram, via_vram) {
                (true, true) => format!(
                    "RAM {ram_gb}GB e VRAM {vram_gb}GB soddisfano entrambi i requisiti ({})",
                    model.requirements_label()
                ),
                (true, false) => format!(
                    "RAM {ram_gb}GB soddisfa il requisito ({})",
                    model.requirements_label()
                ),
                (false, true) => format!(
                    "VRAM {vram_gb}GB soddisfa il requisito GPU ({}) anche con RAM {ram_gb}GB: offload su GPU",
                    model.requirements_label()
                ),
                (false, false) => unreachable!("fits() garantisce almeno una via"),
            };
            let warning = if ram_gb < 4 {
                Some(format!(
                    "ATTENZIONE: RAM di sistema molto bassa ({ram_gb}GB): anche con offload su GPU servono RAM per sistema operativo, runtime e contesto; chiudi le altre applicazioni."
                ))
            } else {
                None
            };
            Some(Recommendation {
                model: (*model).clone(),
                fits: true,
                reason: format!(
                    "È l'LLM più grande del catalogo che gira su questo hardware: {how}."
                ),
                warning,
            })
        }
        None => {
            let smallest = llms.iter().min_by_key(|m| m.size_estimate_bytes)?;
            Some(Recommendation {
                model: (*smallest).clone(),
                fits: false,
                reason: format!(
                    "Nessun LLM del catalogo rientra nei requisiti dichiarati con RAM {ram_gb}GB e VRAM {vram_gb}GB; il più piccolo è {} ({}).",
                    smallest.name,
                    smallest.requirements_label()
                ),
                warning: Some(format!(
                    "ATTENZIONE: RAM {ram_gb}GB sotto il minimo dichiarato di {}GB per {}: potrebbe non partire, usare swap ed essere lentissimo. Chiudi le altre applicazioni o usa una macchina con più RAM/GPU; i modelli più grandi richiedono ancora di più (32B: RAM>=32GB o VRAM>=24GB).",
                    smallest.min_ram_gb, smallest.name
                )),
            })
        }
    }
}

/// SHA-256 attesi da un manifest di release `<id>.sha256.json`:
/// per parte (in ordine) e totale del file riassemblato, se dichiarati.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PartShaManifest {
    pub per_part: Vec<Option<String>>,
    pub total: Option<String>,
}

/// Parsa un `<id>.sha256.json` nei formati accettati alla pubblicazione:
/// `{"parts":[{"file":"...part001","sha256":"..."},...],"sha256_total":"..."}`,
/// `{"sha256_per_part":["...",...],"sha256_total":"..."}`,
/// `{"parts":["...",...]}` oppure un semplice array `["...",...]`.
/// Voci `null`/vuote diventano `None` (parte non verificabile, dichiarato).
pub fn parse_part_sha256_json(text: &str) -> Result<PartShaManifest, String> {
    let root = json::parse(text)
        .map_err(|e| format!("manifest sha256 parti non valido: {e}"))?;
    let entry_sha = |value: &Json| -> Option<String> {
        let raw = match value {
            Json::Str(s) => Some(s.clone()),
            Json::Obj(_) => value
                .get("sha256")
                .and_then(|v| v.as_str())
                .map(|s| s.to_owned()),
            _ => None,
        };
        raw.map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
    };
    let from_array = |items: &[Json]| -> Vec<Option<String>> {
        items.iter().map(&entry_sha).collect()
    };
    match &root {
        Json::Arr(items) => Ok(PartShaManifest {
            per_part: from_array(items),
            total: None,
        }),
        Json::Obj(_) => {
            let per_part = root
                .get("parts")
                .and_then(|v| v.as_arr())
                .map(from_array)
                .or_else(|| {
                    root.get("sha256_per_part")
                        .and_then(|v| v.as_arr())
                        .map(from_array)
                })
                .ok_or_else(|| {
                    "manifest sha256 parti: manca l'array 'parts' (o 'sha256_per_part')"
                        .to_owned()
                })?;
            let total = root
                .get("sha256_total")
                .or_else(|| root.get("total_sha256"))
                .and_then(|v| v.as_str())
                .map(|s| s.trim().to_lowercase())
                .filter(|s| !s.is_empty());
            Ok(PartShaManifest { per_part, total })
        }
        _ => Err(
            "manifest sha256 parti: atteso un oggetto con 'parts' o un array di sha256"
                .to_owned(),
        ),
    }
}

// ------------------------------------------------------------ filesystem
// Solo con feature `std`: streaming a blocchi da 1MiB, mai il modello
// intero (o una parte da 1.9GB) in RAM.

#[cfg(all(feature = "std", not(feature = "no-std")))]
fn hex_digest(digest: [u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

#[cfg(all(feature = "std", not(feature = "no-std")))]
fn is_sha256_hex(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// SHA-256 di un file, in streaming. Utile per verificare un modello già
/// scaricato come file singolo senza caricarlo in memoria.
#[cfg(all(feature = "std", not(feature = "no-std")))]
pub fn sha256_file(path: &Path) -> Result<String, String> {
    let file = File::open(path)
        .map_err(|e| format!("apertura {} fallita: {e}", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buffer = alloc::vec![0u8; 1 << 20];
    loop {
        let read = reader
            .read(&mut buffer)
            .map_err(|e| format!("lettura {} fallita: {e}", path.display()))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(hex_digest(hasher.finalize()))
}

/// Verifica le parti e le riassembla nel file unico `out_path`, in ordine
/// e in streaming. Ritorna lo SHA-256 totale del file assemblato.
///
/// `expected_sha256_per_part`: vuoto = nessuna verifica per parte (solo
/// riassemblaggio, dichiarato da chi chiama); altrimenti deve avere una
/// voce per parte, `Some(sha)` da verificare o `None` per saltare quella
/// parte. Scrive prima su `<out_path>.assembling` e rinomina solo a
/// successo: una parte corrotta/incompleta non lascia mai un file finale
/// che sembra buono. Errori chiari in italiano.
#[cfg(all(feature = "std", not(feature = "no-std")))]
pub fn verify_and_assemble(
    part_paths: &[PathBuf],
    expected_sha256_per_part: &[Option<String>],
    out_path: &Path,
) -> Result<String, String> {
    if part_paths.is_empty() {
        return Err(
            "nessuna parte da assemblare: scarica prima le parti del model pack (o il file singolo upstream)"
                .to_owned(),
        );
    }
    if !expected_sha256_per_part.is_empty()
        && expected_sha256_per_part.len() != part_paths.len()
    {
        return Err(format!(
            "manifest sha256 incoerente: {} checksum per {} parti; riscarica il manifest di release (<id>.sha256.json) o rimuovilo per assemblare senza verifica per parte",
            expected_sha256_per_part.len(),
            part_paths.len()
        ));
    }
    for (index, expected) in expected_sha256_per_part.iter().enumerate() {
        if let Some(sha) = expected {
            if !is_sha256_hex(sha.trim()) {
                return Err(format!(
                    "sha256 atteso malformato per la parte {}: '{sha}' (servono 64 caratteri esadecimali)",
                    index + 1
                ));
            }
        }
    }
    for (index, part) in part_paths.iter().enumerate() {
        match std::fs::metadata(part) {
            Ok(meta) if meta.is_file() && meta.len() > 0 => {}
            Ok(meta) if meta.is_file() => {
                return Err(format!(
                    "parte {} vuota (0 byte): {} — download incompleto, riscaricala con resume (curl -L -C -) e riprova",
                    index + 1,
                    part.display()
                ));
            }
            _ => {
                return Err(format!(
                    "parte {} mancante: {} — scaricala (resume: curl -L -C -) e riprova",
                    index + 1,
                    part.display()
                ));
            }
        }
    }
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| {
                format!("creazione cartella {} fallita: {e}", parent.display())
            })?;
        }
    }
    let temp_path = PathBuf::from(format!("{}.assembling", out_path.display()));
    let assemble = |temp_path: &Path| -> Result<String, String> {
        let out_file = File::create(temp_path).map_err(|e| {
            format!("creazione file temporaneo {} fallita: {e}", temp_path.display())
        })?;
        let mut writer = BufWriter::new(out_file);
        let mut total_hasher = Sha256::new();
        let mut buffer = alloc::vec![0u8; 1 << 20];
        for (index, part) in part_paths.iter().enumerate() {
            let file = File::open(part).map_err(|e| {
                format!("apertura parte {} ({}) fallita: {e}", index + 1, part.display())
            })?;
            let mut reader = BufReader::new(file);
            let mut part_hasher = Sha256::new();
            loop {
                let read = reader.read(&mut buffer).map_err(|e| {
                    format!("lettura parte {} ({}) fallita: {e}", index + 1, part.display())
                })?;
                if read == 0 {
                    break;
                }
                part_hasher.update(&buffer[..read]);
                total_hasher.update(&buffer[..read]);
                writer.write_all(&buffer[..read]).map_err(|e| {
                    format!(
                        "scrittura su {} fallita (disco pieno?): {e}",
                        temp_path.display()
                    )
                })?;
            }
            if let Some(Some(expected)) = expected_sha256_per_part.get(index) {
                let actual = hex_digest(part_hasher.finalize());
                if !actual.eq_ignore_ascii_case(expected.trim()) {
                    return Err(format!(
                        "SHA-256 NON corrisponde per la parte {} ({}): atteso {}, reale {}. Parte corrotta o incompleta: riscaricala con resume (curl -L -C -) e riprova; il file assemblato NON è stato creato",
                        index + 1,
                        part.display(),
                        expected.trim().to_lowercase(),
                        actual
                    ));
                }
            }
        }
        writer.flush().map_err(|e| {
            format!("scrittura finale su {} fallita (disco pieno?): {e}", temp_path.display())
        })?;
        drop(writer);
        Ok(hex_digest(total_hasher.finalize()))
    };
    let total_sha = match assemble(&temp_path) {
        Ok(sha) => sha,
        Err(error) => {
            let _ = std::fs::remove_file(&temp_path);
            return Err(error);
        }
    };
    // Rinomina sul file finale (su Windows rename non sovrascrive).
    if out_path.exists() {
        std::fs::remove_file(out_path).map_err(|e| {
            let _ = std::fs::remove_file(&temp_path);
            format!(
                "rimozione del vecchio {} fallita: {e} (file assemblato lasciato in {})",
                out_path.display(),
                temp_path.display()
            )
        })?;
    }
    std::fs::rename(&temp_path, out_path).map_err(|e| {
        format!(
            "rinomina {} -> {} fallita: {e}",
            temp_path.display(),
            out_path.display()
        )
    })?;
    Ok(total_sha)
}

/// Spezza `in_path` in parti `<base_name>.part001`, `.part002`, ... da al
/// massimo `part_max_bytes` dentro `out_dir` (creata se serve), in
/// streaming. Ritorna `(path, sha256, size)` per parte, in ordine: è il
/// passo di preparazione alla pubblicazione del model pack (le parti
/// diventano asset di release, gli sha256 finiscono in
/// `<id>.sha256.json`). Nessuna parte vuota finale se la dimensione è un
/// multiplo esatto del tetto.
#[cfg(all(feature = "std", not(feature = "no-std")))]
pub fn split_file(
    in_path: &Path,
    part_max_bytes: u64,
    out_dir: &Path,
    base_name: &str,
) -> Result<Vec<(PathBuf, String, u64)>, String> {
    if part_max_bytes == 0 {
        return Err("part_max_bytes deve essere > 0 per spezzare un file".to_owned());
    }
    if base_name.trim().is_empty()
        || base_name.contains('/')
        || base_name.contains('\\')
        || base_name.contains("..")
    {
        return Err(format!(
            "base_name non valido per le parti: '{base_name}' (solo nome file, niente path)"
        ));
    }
    let size = std::fs::metadata(in_path)
        .map_err(|e| format!("file sorgente {} non leggibile: {e}", in_path.display()))?
        .len();
    if size == 0 {
        return Err(format!(
            "file sorgente vuoto (0 byte): {} — niente da spezzare, controlla il download",
            in_path.display()
        ));
    }
    std::fs::create_dir_all(out_dir)
        .map_err(|e| format!("creazione cartella {} fallita: {e}", out_dir.display()))?;
    let planned = plan_parts(size, part_max_bytes);
    let in_file = File::open(in_path)
        .map_err(|e| format!("apertura {} fallita: {e}", in_path.display()))?;
    let mut reader = BufReader::new(in_file);
    let mut buffer = alloc::vec![0u8; 1 << 20];
    let mut parts = Vec::with_capacity(planned.len());
    for (index, &part_size) in planned.iter().enumerate() {
        let part_path = out_dir.join(part_file_name(base_name, index as u32 + 1));
        let write_part = |reader: &mut BufReader<File>,
                          buffer: &mut [u8]|
         -> Result<String, String> {
            let out_file = File::create(&part_path).map_err(|e| {
                format!("creazione parte {} fallita: {e}", part_path.display())
            })?;
            let mut writer = BufWriter::new(out_file);
            let mut hasher = Sha256::new();
            let mut written: u64 = 0;
            while written < part_size {
                let want = ((part_size - written).min(buffer.len() as u64)) as usize;
                let read = reader.read(&mut buffer[..want]).map_err(|e| {
                    format!("lettura {} fallita: {e}", in_path.display())
                })?;
                if read == 0 {
                    return Err(format!(
                        "lettura corta da {}: attesi {size} byte, file finito dopo {} byte (file cambiato durante lo split?)",
                        in_path.display(),
                        planned[..index].iter().sum::<u64>() + written
                    ));
                }
                hasher.update(&buffer[..read]);
                writer.write_all(&buffer[..read]).map_err(|e| {
                    format!(
                        "scrittura parte {} fallita (disco pieno?): {e}",
                        part_path.display()
                    )
                })?;
                written += read as u64;
            }
            writer.flush().map_err(|e| {
                format!("scrittura finale parte {} fallita: {e}", part_path.display())
            })?;
            Ok(hex_digest(hasher.finalize()))
        };
        match write_part(&mut reader, &mut buffer) {
            Ok(sha) => parts.push((part_path, sha, part_size)),
            Err(error) => {
                let _ = std::fs::remove_file(&part_path);
                return Err(error);
            }
        }
    }
    Ok(parts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_embedded_valido_e_completo() {
        let manifest = embedded_manifest();
        assert_eq!(manifest.version, 1);
        assert_eq!(manifest.part_max_bytes, PART_MAX_BYTES);
        assert_eq!(manifest.models.len(), 10);
        assert!(manifest.validate().is_empty(), "{:?}", manifest.validate());
        let big = manifest.get("qwen2.5-32b").expect("32B nel catalogo");
        assert_eq!(big.kind, ModelKind::Llm);
        assert_eq!(big.license, "Apache-2.0");
        assert_eq!(big.file_name, "qwen2.5-32b-instruct-q4_k_m.gguf");
        assert_eq!(big.size_estimate_bytes, 19_850_000_000);
        assert_eq!(big.parts_estimate, 11);
        assert_eq!((big.min_ram_gb, big.min_vram_gb), (32, 24));
        assert!(big.url.starts_with("https://huggingface.co/Qwen/Qwen2.5-32B-Instruct-GGUF/"));
        for (id, parts, license) in [
            ("qwen2.5-1.5b", 1, "Apache-2.0"),
            ("qwen2.5-7b", 3, "Apache-2.0"),
            ("qwen2.5-14b", 5, "Apache-2.0"),
            ("whisper-small-q5_1", 1, "MIT"),
            ("u2net", 1, "Apache-2.0"),
        ] {
            let model = manifest.get(id).unwrap_or_else(|| panic!("{id} nel catalogo"));
            assert_eq!(model.parts_estimate, parts, "{id}");
            assert_eq!(model.license, license, "{id}");
            assert!(model.url.starts_with("https://"), "{id}");
        }
        assert_eq!(embedded_models().len(), 10);
        assert!(find_model("non-esiste").is_none());
    }

    #[cfg(all(feature = "std", not(feature = "no-std")))]
    #[test]
    fn embedded_coincide_con_packaging() {
        // Il crate vive in rust/vtool-composite: ../../packaging è la
        // cartella packaging/ del repo. Se il crate viene distribuito da
        // solo il file non c'è: skip dichiarato, niente falso verde.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../packaging/model-packs.json");
        let Ok(text) = std::fs::read_to_string(&path) else {
            eprintln!("skip: {} assente (crate fuori dal repo)", path.display());
            return;
        };
        let from_file = ModelManifest::parse_json(&text)
            .expect("packaging/model-packs.json deve parsare");
        assert_eq!(
            embedded_manifest(),
            from_file,
            "copia embedded e packaging/model-packs.json divergono: aggiornali insieme"
        );
    }

    #[test]
    fn recommend_casi_dichiarati() {
        let cases = [
            ((8, 0), "qwen2.5-1.5b"),
            ((16, 6), "qwen2.5-7b"),
            ((32, 24), "qwen3.6-35b-a3b-q4_k_m"),
            ((16, 0), "qwen2.5-7b"),
            ((16, 8), "qwen2.5-7b"),
            // Via VRAM: 12GB bastano per il 14B anche con 8GB RAM,
            // ma non per il 32B (servono 24GB VRAM o 32GB RAM).
            ((8, 12), "qwen2.5-14b"),
            ((8, 24), "qwen3.6-35b-a3b-q4_k_m"),
            ((64, 0), "qwen3.6-35b-a3b-q4_k_m"),
        ];
        for ((ram, vram), expected) in cases {
            let rec = recommend(ram, vram);
            assert_eq!(rec.model.id, expected, "RAM {ram}GB VRAM {vram}GB");
            assert!(rec.fits, "RAM {ram}GB VRAM {vram}GB deve rientrare");
            assert!(rec.warning.is_none(), "RAM {ram}GB VRAM {vram}GB: {:?}", rec.warning);
        }
        // Sotto il minimo: 1.5B consigliato comunque, ma con warning.
        let low = recommend(2, 0);
        assert_eq!(low.model.id, "qwen2.5-1.5b");
        assert!(!low.fits);
        let warning = low.warning.expect("warning obbligatorio sotto i requisiti");
        assert!(warning.contains("ATTENZIONE") && warning.contains("32B"));
    }

    #[test]
    fn plan_parts_32b_e_casi_limite() {
        let parts = plan_parts(19_850_000_000, PART_MAX_BYTES);
        assert_eq!(parts.len(), 11);
        assert!(parts[..10].iter().all(|p| *p == PART_MAX_BYTES));
        assert_eq!(parts[10], 850_000_000);
        assert_eq!(parts.iter().sum::<u64>(), 19_850_000_000);
        assert_eq!(plan_parts(2_500, 1_000), alloc::vec![1_000, 1_000, 500]);
        assert_eq!(plan_parts(1_000, 1_000), alloc::vec![1_000]);
        assert_eq!(plan_parts(500, 1_000), alloc::vec![500]);
        assert!(plan_parts(0, 1_000).is_empty());
        assert_eq!(plan_parts(500, 0), alloc::vec![500]);
        assert_eq!(part_file_name("modello.gguf", 1), "modello.gguf.part001");
        assert_eq!(part_file_name("modello.gguf", 11), "modello.gguf.part011");
    }

    #[test]
    fn parse_manifest_e_sha_parti() {
        let manifest = ModelManifest::parse_json(
            r#"{"version":1,"part_max_bytes":1000,"models":[
                {"id":"x","name":"X","kind":"llm","license":"MIT","source":"test",
                 "url":"https://example.invalid/x.gguf","file_name":"x.gguf",
                 "size_estimate_bytes":2500,"min_ram_gb":4,"min_vram_gb":0,
                 "recommended_profile":"8GB","notes":""}]}"#,
        )
        .expect("manifest minimo");
        // parts_estimate assente: calcolata dal tetto dichiarato.
        assert_eq!(manifest.models[0].parts_estimate, 3);
        let bad_kind = ModelManifest::parse_json(
            r#"{"models":[{"id":"x","kind":"video","url":"https://e.invalid/x","file_name":"x","size_estimate_bytes":1}]}"#,
        );
        assert!(bad_kind.unwrap_err().contains("kind sconosciuto"));

        let sha_a = "a".repeat(64);
        let sha_b = "B".repeat(64);
        let parsed = parse_part_sha256_json(&format!(
            r#"{{"parts":[{{"file":"x.gguf.part001","sha256":"{sha_a}"}},{{"file":"x.gguf.part002","sha256":"{sha_b}"}}],"sha256_total":"{}"}}"#,
            "c".repeat(64)
        ))
        .expect("formato parts oggetti");
        assert_eq!(parsed.per_part, alloc::vec![Some(sha_a.clone()), Some("b".repeat(64))]);
        assert_eq!(parsed.total, Some("c".repeat(64)));
        let parsed = parse_part_sha256_json(&format!(r#"["{sha_a}",null]"#))
            .expect("formato array");
        assert_eq!(parsed.per_part, alloc::vec![Some(sha_a), None]);
        assert!(parse_part_sha256_json("{}").is_err());
    }

    #[cfg(all(feature = "std", not(feature = "no-std")))]
    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "vtool-models-test-{}-{tag}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("crea temp dir test");
        dir
    }

    #[cfg(all(feature = "std", not(feature = "no-std")))]
    #[test]
    fn split_e_assemble_round_trip() {
        use crate::packs::{sha256_hex, verify_sha256};
        let dir = temp_dir("round-trip");
        // 2500 byte con pattern non banale: parti da 1000 -> 3 parti.
        let original: Vec<u8> = (0..2500u32).map(|i| (i * 31 % 251) as u8).collect();
        let in_path = dir.join("modello.gguf");
        std::fs::write(&in_path, &original).unwrap();

        let parts = split_file(&in_path, 1_000, &dir.join("parti"), "modello.gguf")
            .expect("split 2500 byte in parti da 1000");
        assert_eq!(parts.len(), 3);
        assert_eq!(
            parts.iter().map(|(_, _, size)| *size).collect::<Vec<_>>(),
            alloc::vec![1_000, 1_000, 500]
        );
        for (index, (path, sha, _)) in parts.iter().enumerate() {
            assert_eq!(
                path.file_name().unwrap().to_string_lossy(),
                part_file_name("modello.gguf", index as u32 + 1)
            );
            let bytes = std::fs::read(path).unwrap();
            assert!(verify_sha256(&bytes, sha), "sha parte {} verificabile", index + 1);
        }

        let part_paths: Vec<_> = parts.iter().map(|(path, _, _)| path.clone()).collect();
        let expected: Vec<Option<String>> =
            parts.iter().map(|(_, sha, _)| Some(sha.clone())).collect();
        let out_path = dir.join("riassemblato.gguf");
        let total_sha = verify_and_assemble(&part_paths, &expected, &out_path)
            .expect("assemble con sha corretti");
        assert_eq!(total_sha, sha256_hex(&original));
        assert_eq!(std::fs::read(&out_path).unwrap(), original, "byte-identici");
        assert_eq!(sha256_file(&out_path).unwrap(), total_sha);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(all(feature = "std", not(feature = "no-std")))]
    #[test]
    fn assemble_sha_sbagliato_e_parte_mancante_rifiutati() {
        let dir = temp_dir("rifiuti");
        let original: Vec<u8> = (0..2500u32).map(|i| (i % 256) as u8).collect();
        let in_path = dir.join("modello.gguf");
        std::fs::write(&in_path, &original).unwrap();
        let parts = split_file(&in_path, 1_000, &dir, "modello.gguf").expect("split");
        let part_paths: Vec<_> = parts.iter().map(|(path, _, _)| path.clone()).collect();

        // SHA sbagliato sulla seconda parte: rifiuto, nessun file finale.
        let mut expected: Vec<Option<String>> =
            parts.iter().map(|(_, sha, _)| Some(sha.clone())).collect();
        expected[1] = Some("0".repeat(64));
        let out_path = dir.join("non-deve-esistere.gguf");
        let error = verify_and_assemble(&part_paths, &expected, &out_path)
            .expect_err("sha sbagliato deve essere rifiutato");
        assert!(error.contains("SHA-256 NON corrisponde"), "{error}");
        assert!(error.contains("parte 2"), "{error}");
        assert!(!out_path.exists(), "niente file assemblato da parti corrotte");
        assert!(!dir.join("non-deve-esistere.gguf.assembling").exists());

        // Parte mancante e manifest sha incoerente: errori chiari.
        let mut missing = part_paths.clone();
        missing[2] = dir.join("modello.gguf.part999");
        let error = verify_and_assemble(&missing, &[], &out_path)
            .expect_err("parte mancante deve essere rifiutata");
        assert!(error.contains("mancante"), "{error}");
        let error = verify_and_assemble(&part_paths, &[Some("a".repeat(64))], &out_path)
            .expect_err("conteggio sha incoerente deve essere rifiutato");
        assert!(error.contains("incoerente"), "{error}");
        assert!(verify_and_assemble(&[], &[], &out_path).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
