//! Pianificazione onesta dell'inferenza locale di modelli linguistici GGUF.
//!
//! Questo modulo è **codice originale VTool (licenza MIT del progetto)** e usa
//! solo la libreria standard: nessun `use crate::`, così è testabile da solo
//! con `rustc --edition 2021 --test inference.rs`.
//!
//! Non esegue inferenza e non include alcun motore. Genera soltanto:
//! - una stima di come i pesi di un modello quantizzato si distribuirebbero
//!   tra VRAM, RAM ed eventuale mmap su SSD;
//! - un verdetto prudente (mai una promessa di fluidità o di token/secondo);
//! - comandi di esempio per motori esterni opzionali (llama.cpp, Strata),
//!   entrambi MIT, da scaricare separatamente. Nessun codice di quei motori
//!   è copiato qui: sono citati solo nei comandi generati.
//!
//! ## Verità di partenza (dichiarate, non nascoste)
//!
//! Un MoE tipo Qwen3.6-35B-A3B ha ~35 miliardi di parametri totali e ~3
//! miliardi attivi per token. L'idea "stile Strata" è: attention, router,
//! shared expert, KV cache ed expert "caldi" in VRAM; expert restanti in RAM
//! calcolati dalla CPU (AVX2/AVX-512); pesi freddi su SSD letti via mmap.
//! Però le review di quel modello in Strata indicano circa **32–52 GB di
//! RAM**; il GGUF Q4_K_M pesa ~19–21 GB, Q2_K ~12–13 GB, IQ2_XXS ~10,6 GB.
//! Con un profilo tipo 16 GB RAM + 8 GB VRAM è quindi possibile solo una
//! quantizzazione estrema (Q2/IQ2) con offload MoE su CPU ed eventuale
//! paging/mmap su SSD: lento, qualità ridotta, possibile usura/latenza da
//! paging. Per l'uso quotidiano su quel profilo è più sensato un modello
//! più piccolo (es. Qwen2.5-7B Q4, o 14B Q4 con offload parziale).
//! I verdetti qui sotto dicono esattamente questo.
//!
//! Tutte le ripartizioni per tier sono **stime dichiarate** (vedi
//! [`estimated_fixed_gb`] ed [`estimated_kv_cache_gb`]), non misure.
//!
//! Sopra [`plan`] ci sono le [`UsageMode`] ([`mode_plan`],
//! [`francy_modes`]): Compositing / Assistente / 35B sperimentale
//! pianificano a budget **netti**, sottraendo prima le riserve VRAM/RAM
//! di preview, sistema e desktop — mai sui totali lordi. Il preset
//! [`HardwareProfile::francy_rtx4060`] è l'hardware confermato di
//! Francy (RTX 4060 Laptop 8 GB, i7-13 AVX2, 16 GB RAM; SSD NVMe e
//! 8 thread sono assunzioni dichiarate e modificabili).

/// Tipo di disco usato per l'eventuale tier SSD/mmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SsdKind {
    /// SSD NVMe: paging/mmap relativamente rapido.
    Nvme,
    /// SSD SATA: sensibilmente più lento di NVMe nel paging casuale.
    Sata,
    /// Disco meccanico: paging di pesi praticamente inutilizzabile.
    Hdd,
    /// Tipo ignoto: si assume prudenzialmente lento.
    Unknown,
}

impl SsdKind {
    /// Etichetta italiana per la UI.
    pub fn label_it(self) -> &'static str {
        match self {
            SsdKind::Nvme => "SSD NVMe",
            SsdKind::Sata => "SSD SATA",
            SsdKind::Hdd => "HDD meccanico",
            SsdKind::Unknown => "disco sconosciuto",
        }
    }

    /// Fattore di velocità di paging **relativo e stimato** (NVMe = 1,0).
    ///
    /// È una stima dichiarata per confrontare gli scenari, non un benchmark:
    /// i valori reali dipendono da controller, interfaccia, thermals e
    /// pattern di accesso degli expert.
    pub fn paging_speed_factor(self) -> f64 {
        match self {
            SsdKind::Nvme => 1.0,
            SsdKind::Sata => 0.35,
            SsdKind::Hdd => 0.05,
            SsdKind::Unknown => 0.20,
        }
    }
}

/// Profilo hardware su cui pianificare. Tutti i valori sono modificabili:
/// i preset sono esempi, non rilevamenti automatici della macchina.
#[derive(Debug, Clone, PartialEq)]
pub struct HardwareProfile {
    /// Etichetta leggibile del preset (es. la macchina reale dell'utente),
    /// se nota. `None` = profilo personalizzato dichiarato a mano.
    pub label: Option<String>,
    /// RAM di sistema totale in GB.
    pub ram_gb: f64,
    /// VRAM della GPU in GB (0 = solo CPU).
    pub vram_gb: f64,
    /// Tipo di disco per l'eventuale tier SSD/mmap.
    pub ssd: SsdKind,
    /// true se la CPU supporta AVX-512 (aiuta gli expert su CPU, senza
    /// garantire alcuna velocità specifica).
    pub cpu_avx512: bool,
    /// Thread CPU da passare al motore (`-t` in llama.cpp).
    pub cpu_threads: u32,
}

impl HardwareProfile {
    /// Hardware **confermato** di Francy: laptop con NVIDIA RTX 4060 Laptop
    /// (Ada, 8 GB VRAM), 16 GB RAM, Intel Core i7 di 13a generazione.
    ///
    /// Dichiarati e modificabili, perché non confermati o non univoci:
    /// - SSD: tipo non dichiarato, si **assume NVMe** come default
    ///   modificabile (se fosse SATA/HDD il tier mmap peggiora molto);
    /// - thread CPU: 8 è una **stima** da tarare sul modello esatto di
    ///   i7-13xx (core fisici/logici variano per variante);
    /// - AVX-512: `false`, gli i7 consumer di 13a generazione hanno AVX2
    ///   e non AVX-512.
    pub fn francy_rtx4060() -> Self {
        HardwareProfile {
            label: Some("Francy — RTX 4060 Laptop / i7-13 / 16GB".to_string()),
            ram_gb: 16.0,
            vram_gb: 8.0,
            ssd: SsdKind::Nvme,
            cpu_avx512: false,
            cpu_threads: 8,
        }
    }

    /// Compatibilità: vecchio nome del preset di Francy (16 GB RAM + 8 GB
    /// VRAM). Ora è un alias di [`HardwareProfile::francy_rtx4060`], che
    /// porta l'hardware confermato e la sua etichetta.
    pub fn francy_16_8() -> Self {
        Self::francy_rtx4060()
    }

    /// Profilo basso di esempio: 8 GB RAM, nessuna GPU dedicata.
    pub fn low_8_0() -> Self {
        HardwareProfile {
            label: Some("Esempio basso — 8GB RAM, nessuna GPU".to_string()),
            ram_gb: 8.0,
            vram_gb: 0.0,
            ssd: SsdKind::Sata,
            cpu_avx512: false,
            cpu_threads: 4,
        }
    }

    /// Profilo medio di esempio: 32 GB RAM + 12 GB VRAM, SSD NVMe.
    pub fn mid_32_12() -> Self {
        HardwareProfile {
            label: Some("Esempio medio — 32GB RAM + 12GB VRAM".to_string()),
            ram_gb: 32.0,
            vram_gb: 12.0,
            ssd: SsdKind::Nvme,
            cpu_avx512: false,
            cpu_threads: 12,
        }
    }

    /// Profilo alto di esempio: 64 GB RAM + 24 GB VRAM, SSD NVMe, AVX-512.
    pub fn high_64_24() -> Self {
        HardwareProfile {
            label: Some("Esempio alto — 64GB RAM + 24GB VRAM, AVX-512".to_string()),
            ram_gb: 64.0,
            vram_gb: 24.0,
            ssd: SsdKind::Nvme,
            cpu_avx512: true,
            cpu_threads: 16,
        }
    }

    /// Etichetta da mostrare in UI/CLI (fallback per profili a mano).
    pub fn display_label(&self) -> &str {
        self.label.as_deref().unwrap_or("Profilo personalizzato")
    }

    /// RAM realmente pianificabile: totale meno ~2 GB riservati a sistema
    /// operativo e applicazioni. Stima dichiarata.
    pub fn usable_ram_gb(&self) -> f64 {
        (self.ram_gb - OS_RAM_RESERVE_GB).max(0.0)
    }
}

/// RAM riservata a sistema operativo e applicazioni (stima dichiarata).
pub const OS_RAM_RESERVE_GB: f64 = 2.0;

/// VRAM riservata a display/compositor e buffer vari (stima dichiarata).
pub const VRAM_RESERVE_GB: f64 = 0.3;

/// Contesto usato per stimare la KV cache e nei comandi generati.
pub const DEFAULT_CTX_SIZE: u32 = 8192;

/// Numero di layer MoE **stimato** solo per proporzionare `--n-cpu-moe`
/// alla frazione di expert su CPU. Non è un dato dichiarato del modello:
/// va tarato sul modello/motore reali.
pub const ESTIMATED_MOE_LAYERS: f64 = 40.0;

/// Una quantizzazione GGUF disponibile per un modello.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantOption {
    /// Nome GGUF, es. `Q4_K_M`, `Q2_K`, `IQ2_XXS`.
    pub name: &'static str,
    /// Dimensione approssimativa del file GGUF in GB.
    pub size_gb: f64,
    /// Nota onesta sulla qualità attesa rispetto a precisioni maggiori.
    pub quality_note: &'static str,
}

/// Architettura del modello: Mixture-of-Experts oppure denso classico.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelKind {
    /// Mixture-of-Experts: solo una parte dei parametri è attiva per token;
    /// gli expert possono essere ripartiti tra VRAM/RAM/SSD.
    MoE,
    /// Modello denso: tutti i parametri sono attivi; offload classico a
    /// layer (`-ngl`), nessun tier "expert".
    Dense,
}

impl ModelKind {
    /// Etichetta italiana per la UI.
    pub fn label_it(self) -> &'static str {
        match self {
            ModelKind::MoE => "MoE (Mixture-of-Experts)",
            ModelKind::Dense => "denso",
        }
    }
}

/// Scheda di un modello nel catalogo locale.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelSpec {
    /// Identificatore stabile usato da [`plan`], es. `qwen2.5-7b`.
    pub id: &'static str,
    /// Nome leggibile.
    pub name: &'static str,
    /// MoE o denso.
    pub kind: ModelKind,
    /// Parametri totali in miliardi.
    pub total_params_b: f64,
    /// Parametri attivi per token in miliardi (per i densi = totali).
    pub active_params_b: f64,
    /// Quantizzazioni note, dalla più grande/qualitativa alla più piccola.
    pub quants: Vec<QuantOption>,
    /// Licenza del modello. Se non verificata, lo dice esplicitamente:
    /// non inventare mai una licenza.
    pub license: &'static str,
    /// Provenienza delle dimensioni/nota sulla fonte da verificare.
    pub source_note: &'static str,
}

/// Catalogo dei modelli pianificabili.
///
/// Le dimensioni GGUF sono valori tipici/approssimativi dei file Q4_K_M
/// (e, per il 35B, delle quantizzazioni estreme) e vanno verificate sul
/// repository GGUF effettivamente scaricato: file diversi con lo stesso
/// nome di quantizzazione possono differire di qualche centinaio di MB.
pub fn catalog() -> Vec<ModelSpec> {
    vec![
        ModelSpec {
            id: "qwen3.6-35b-a3b",
            name: "Qwen3.6-35B-A3B",
            kind: ModelKind::MoE,
            total_params_b: 35.0,
            active_params_b: 3.0,
            quants: vec![
                QuantOption {
                    name: "Q4_K_M",
                    size_gb: 20.0,
                    quality_note: "qualità di riferimento per uso locale (~19–21 GB secondo il GGUF)",
                },
                QuantOption {
                    name: "Q3_K_M",
                    size_gb: 16.5,
                    quality_note: "stima: perdita di qualità visibile rispetto a Q4",
                },
                QuantOption {
                    name: "Q2_K",
                    size_gb: 12.5,
                    quality_note: "quantizzazione estrema: qualità nettamente ridotta, più errori e ripetizioni",
                },
                QuantOption {
                    name: "IQ2_XXS",
                    size_gb: 10.6,
                    quality_note: "quantizzazione estrema: qualità fortemente ridotta, solo per sperimentare",
                },
            ],
            // NON dichiarare Apache-2.0 (o altro) senza verifica sul repo.
            license: "da verificare sul repo del modello (Qwen3.6-35B-A3B)",
            source_note: "Dimensioni GGUF approssimative (Q4_K_M ~19–21 GB, Q2_K ~12–13 GB, IQ2_XXS ~10,6 GB; Q3_K_M stimata). Le review in Strata indicano ~32–52 GB di RAM: verificare licenza, file e requisiti sul repository scelto prima del download.",
        },
        ModelSpec {
            id: "qwen2.5-32b",
            name: "Qwen2.5-32B",
            kind: ModelKind::Dense,
            total_params_b: 32.0,
            active_params_b: 32.0,
            quants: vec![QuantOption {
                name: "Q4_K_M",
                size_gb: 19.85,
                quality_note: "qualità di riferimento per uso locale",
            }],
            license: "Apache-2.0",
            source_note: "Dimensione GGUF Q4_K_M tipica; verificare il file sul repository scelto.",
        },
        ModelSpec {
            id: "qwen2.5-14b",
            name: "Qwen2.5-14B",
            kind: ModelKind::Dense,
            total_params_b: 14.0,
            active_params_b: 14.0,
            quants: vec![QuantOption {
                name: "Q4_K_M",
                size_gb: 8.99,
                quality_note: "qualità di riferimento per uso locale",
            }],
            license: "Apache-2.0",
            source_note: "Dimensione GGUF Q4_K_M tipica; verificare il file sul repository scelto.",
        },
        ModelSpec {
            id: "qwen2.5-7b",
            name: "Qwen2.5-7B",
            kind: ModelKind::Dense,
            total_params_b: 7.0,
            active_params_b: 7.0,
            quants: vec![
                QuantOption {
                    name: "Q5_K_M",
                    size_gb: 5.4,
                    quality_note: "stima dichiarata ~5,4 GB: qualità sopra Q4_K_M, da verificare sul GGUF scaricato",
                },
                QuantOption {
                    name: "Q4_K_M",
                    size_gb: 4.68,
                    quality_note: "qualità di riferimento per uso locale",
                },
            ],
            license: "Apache-2.0",
            source_note: "Dimensione GGUF Q4_K_M tipica; Q5_K_M stimata ~5,4 GB. Verificare il file sul repository scelto.",
        },
        ModelSpec {
            id: "qwen2.5-3b",
            name: "Qwen2.5-3B",
            kind: ModelKind::Dense,
            total_params_b: 3.0,
            active_params_b: 3.0,
            quants: vec![QuantOption {
                name: "Q4_K_M",
                size_gb: 2.0,
                quality_note: "stima dichiarata ~2,0 GB: modello piccolo per assistere senza rubare VRAM al compositing; capacità sotto un 7B",
            }],
            license: "Apache-2.0",
            source_note: "Dimensione GGUF Q4_K_M stimata ~2,0 GB; verificare il file sul repository scelto.",
        },
        ModelSpec {
            id: "qwen2.5-1.5b",
            name: "Qwen2.5-1.5B",
            kind: ModelKind::Dense,
            total_params_b: 1.5,
            active_params_b: 1.5,
            quants: vec![QuantOption {
                name: "Q4_K_M",
                size_gb: 1.12,
                quality_note: "qualità di riferimento per uso locale; modello piccolo, capacità limitate",
            }],
            license: "Apache-2.0",
            source_note: "Dimensione GGUF Q4_K_M tipica; verificare il file sul repository scelto.",
        },
    ]
}

/// Cerca un modello nel catalogo per id esatto.
pub fn find_model(model_id: &str) -> Option<ModelSpec> {
    catalog().into_iter().find(|m| m.id == model_id)
}

/// Verdetto prudente sulla combinazione hardware + modello + quantizzazione.
///
/// Non è mai una promessa di velocità: anche "Ottimo" significa solo che i
/// pesi stanno in VRAM/RAM con margine a una quantizzazione sensata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// Pesi (quasi) tutti in VRAM, quantizzazione >= Q4, margine presente.
    Ottimo,
    /// Sta in VRAM+RAM (o con pochissimo SSD NVMe) a quantizzazione >= Q3:
    /// utilizzabile, con eventuale parte calcolata dalla CPU.
    Usabile,
    /// Gira solo con compromessi pesanti: quantizzazione estrema, RAM sotto
    /// i requisiti noti, o paging SSD significativo. Lento e/o qualità
    /// ridotta: da sperimentare, non da uso quotidiano.
    SperimentaleLento,
    /// Nemmeno la quantizzazione più piccola sta in modo sensato, o la RAM
    /// è sotto il minimo per questa classe di modello.
    NonConsigliato,
}

impl Verdict {
    /// Etichetta italiana per la UI.
    pub fn label_it(self) -> &'static str {
        match self {
            Verdict::Ottimo => "Ottimo",
            Verdict::Usabile => "Usabile",
            Verdict::SperimentaleLento => "Sperimentale / lento",
            Verdict::NonConsigliato => "Non consigliato",
        }
    }

    /// Icona testuale (niente emoji colorate).
    pub fn icon(self) -> &'static str {
        match self {
            Verdict::Ottimo => "●",
            Verdict::Usabile => "◐",
            Verdict::SperimentaleLento => "○",
            Verdict::NonConsigliato => "✕",
        }
    }
}

/// Ripartizione stimata dei pesi tra i tier di memoria.
///
/// Invariante: `vram_gb + ram_gb + ssd_gb` è uguale alla dimensione della
/// quantizzazione scelta, con tolleranza di arrotondamento dichiarata di
/// 0,6 GB (in pratica l'errore è <= 0,02 GB). La KV cache è **aggiuntiva**
/// rispetto ai pesi: l'ingombro VRAM totale stimato è `vram_gb +
/// kv_cache_gb` (più la riserva display). `hot_experts_gb` è la parte di
/// `vram_gb` occupata da expert caldi oltre alla parte fissa;
/// `cold_experts_ram_gb` è la parte di `ram_gb` occupata da expert freddi.
/// Per i modelli densi entrambi valgono 0: non esiste un tier expert.
#[derive(Debug, Clone, PartialEq)]
pub struct TierAllocation {
    /// Pesi residenti in VRAM in GB.
    pub vram_gb: f64,
    /// Pesi residenti in RAM in GB.
    pub ram_gb: f64,
    /// Pesi lasciati su SSD via mmap/paging in GB (0 = tutto residente).
    pub ssd_gb: f64,
    /// KV cache stimata in GB (aggiuntiva rispetto ai pesi, vedi sopra).
    pub kv_cache_gb: f64,
    /// Expert "caldi" in VRAM in GB (solo MoE; 0 per i densi).
    pub hot_experts_gb: f64,
    /// Expert "freddi" pinnati in RAM in GB (solo MoE; 0 per i densi).
    pub cold_experts_ram_gb: f64,
    /// Note italiane che spiegano la ripartizione e le sue stime.
    pub notes: Vec<String>,
}

impl TierAllocation {
    /// Somma dei pesi ripartiti (deve avvicinarsi alla dimensione quant).
    pub fn weights_total_gb(&self) -> f64 {
        self.vram_gb + self.ram_gb + self.ssd_gb
    }
}

/// Piano completo per una combinazione hardware + modello.
#[derive(Debug, Clone, PartialEq)]
pub struct InferencePlan {
    /// Id del modello (come in [`catalog`]).
    pub model_id: String,
    /// Nome leggibile del modello.
    pub model_name: String,
    /// Quantizzazione scelta (automatica o preferita dall'utente).
    pub quant: String,
    /// Verdetto prudente.
    pub verdict: Verdict,
    /// Motivi e avvisi onesti in italiano: requisiti, compromessi, stime,
    /// cose da verificare. Nessuna promessa di velocità.
    pub reasons: Vec<String>,
    /// Ripartizione stimata VRAM/RAM/SSD.
    pub tiers: TierAllocation,
    /// Comando di esempio per llama.cpp (motore esterno opzionale, MIT).
    /// Il nome file GGUF va adattato a quello effettivamente scaricato.
    pub llama_cpp_command: String,
    /// Comando di esempio per Strata (motore esterno opzionale, MIT).
    /// I flag esatti vanno verificati sulla versione installata: vedi
    /// `reasons`.
    pub strata_command: String,
    /// Alternativa più sensata per uso quotidiano, quando il verdetto è
    /// SperimentaleLento o NonConsigliato.
    pub recommended_alternative: Option<String>,
}

impl InferencePlan {
    /// Riassunto di una riga in italiano, per liste/log.
    pub fn summary_it(&self) -> String {
        format!(
            "{} {} {} — VRAM {:.1} GB, RAM {:.1} GB, SSD {:.1} GB (KV ~{:.1} GB)",
            self.verdict.icon(),
            self.verdict.label_it(),
            self.quant,
            self.tiers.vram_gb,
            self.tiers.ram_gb,
            self.tiers.ssd_gb,
            self.tiers.kv_cache_gb
        )
    }
}

/// Motore di inferenza esterno opzionale citato nei comandi generati.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineInfo {
    /// Nome del motore.
    pub name: &'static str,
    /// Licenza del motore.
    pub license: &'static str,
    /// URL del progetto.
    pub url: &'static str,
    /// Stato rispetto a VTool.
    pub status: &'static str,
    /// Nota su ruolo e limiti.
    pub note: &'static str,
}

/// Motori esterni opzionali supportati dai comandi generati.
///
/// Nessuno dei due è incluso in VTool né il suo codice è copiato qui:
/// vanno scaricati e installati separatamente dall'utente.
pub fn engines() -> Vec<EngineInfo> {
    vec![
        EngineInfo {
            name: "llama.cpp",
            license: "MIT",
            url: "https://github.com/ggml-org/llama.cpp",
            status: "motore esterno opzionale, non incluso in VTool, download separato",
            note: "Motore GGUF di riferimento: offload a layer (-ngl) per i densi e offload expert MoE su CPU (--n-cpu-moe) per i MoE. Verificare i flag sulla versione installata.",
        },
        EngineInfo {
            name: "Strata",
            license: "MIT",
            url: "https://github.com/Niko1221/Strata",
            status: "motore esterno opzionale, non incluso in VTool, download separato",
            note: "Motore orientato ai MoE con distribuzione VRAM/RAM/SSD (attention/router/shared expert e cache expert caldi in VRAM, expert in RAM su CPU, pesi freddi su SSD via mmap, speculative/MTP se supportato). I flag del comando generato sono un esempio da verificare sulla versione installata.",
        },
    ]
}

/// Parte "fissa" stimata dei pesi MoE che conviene tenere in VRAM:
/// attention, router, shared expert, embedding e norme.
///
/// Stima dichiarata: per un MoE da 35B ~2,5 GB, scalata linearmente coi
/// parametri totali. Per i densi non esiste una parte fissa separata (0).
pub fn estimated_fixed_gb(model: &ModelSpec) -> f64 {
    match model.kind {
        ModelKind::MoE => round2(2.5 * model.total_params_b / 35.0),
        ModelKind::Dense => 0.0,
    }
}

/// KV cache stimata in GB per contesto 8192 con cache q8_0.
///
/// Stima dichiarata: ~0,8 GB per il MoE 35B, scalata con la radice dei
/// parametri totali. Cresce linearmente col contesto: a 32768 token è
/// circa il quadruplo e può spingere pesi su SSD/RAM.
pub fn estimated_kv_cache_gb(model: &ModelSpec) -> f64 {
    round2(0.8 * (model.total_params_b / 35.0).sqrt())
}

/// RAM minima consigliata (GB) per la classe del modello.
///
/// Per i modelli da ~30B in su sono 32 GB: è il limite basso dell'intervallo
/// 32–52 GB indicato dalle review del 35B-A3B in Strata. Sotto questa soglia
/// il verdetto non supera mai "Sperimentale / lento".
pub fn recommended_ram_gb(model: &ModelSpec) -> f64 {
    if model.total_params_b >= 30.0 {
        32.0
    } else if model.total_params_b >= 14.0 {
        16.0
    } else if model.total_params_b >= 7.0 {
        8.0
    } else {
        4.0
    }
}

/// Rango qualitativo approssimativo di una quantizzazione (più alto =
/// migliore). Solo per confrontare Q4/Q3/Q2/IQ2/IQ1 tra loro.
fn quant_rank(name: &str) -> f64 {
    let n = name.to_ascii_uppercase();
    if n.starts_with("Q8") || n.starts_with("F16") || n.starts_with("BF16") {
        8.0
    } else if n.starts_with("Q6") {
        6.0
    } else if n.starts_with("Q5") {
        5.0
    } else if n.starts_with("Q4") || n.starts_with("IQ4") {
        4.0
    } else if n.starts_with("Q3") || n.starts_with("IQ3") {
        3.0
    } else if n.starts_with("Q2") {
        2.0
    } else if n.starts_with("IQ2") {
        1.5
    } else if n.starts_with("IQ1") || n.starts_with("Q1") {
        1.0
    } else {
        0.0
    }
}

/// true per quantizzazioni estreme (Q2/IQ2/IQ1): qualità nettamente ridotta.
fn is_extreme_quant(name: &str) -> bool {
    quant_rank(name) < 3.0
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

/// La quantizzazione "sta" in automatico se pesi + KV + riserva OS + un
/// margine di lavoro stanno nel budget RAM+VRAM.
///
/// Il margine (30% della dimensione per i MoE, 15% per i densi) copre
/// working set del routing expert, attivazioni, page cache e le altre
/// applicazioni (VTool incluso): è il motivo per cui su 16+8 GB il 35B
/// ricade su Q2_K e non su Q3/Q4, pur sommando nominalmente 24 GB.
/// È una regola conservativa dichiarata, non una misura.
fn fits_automatically(hw: &HardwareProfile, model: &ModelSpec, quant: &QuantOption) -> bool {
    let headroom_frac = match model.kind {
        ModelKind::MoE => 0.30,
        ModelKind::Dense => 0.15,
    };
    let needed = quant.size_gb
        + estimated_kv_cache_gb(model)
        + OS_RAM_RESERVE_GB
        + quant.size_gb * headroom_frac;
    needed <= hw.ram_gb + hw.vram_gb
}

/// Ripartisce i pesi tra VRAM, RAM e SSD secondo la strategia dichiarata:
///
/// 1. In VRAM vanno prima parte fissa (attention/router/shared expert) e
///    KV cache; la VRAM restante ospita expert caldi (MoE) o layer (densi).
/// 2. In RAM vanno gli expert freddi / layer restanti, fino a RAM − 2 GB
///    riservati al sistema.
/// 3. Ciò che avanza resta su SSD via mmap/paging.
fn allocate_tiers(hw: &HardwareProfile, model: &ModelSpec, quant: &QuantOption) -> TierAllocation {
    let size = quant.size_gb;
    let kv = estimated_kv_cache_gb(model);
    let fixed = estimated_fixed_gb(model);

    // Capacità VRAM per i soli pesi: totale meno KV e riserva display.
    let vram_weights_capacity = if hw.vram_gb > 0.0 {
        (hw.vram_gb - kv - VRAM_RESERVE_GB).max(0.0)
    } else {
        0.0
    };
    let vram_gb = round2(size.min(vram_weights_capacity));
    let remaining = (size - vram_gb).max(0.0);
    let ram_gb = round2(remaining.min(hw.usable_ram_gb()));
    // SSD per differenza: garantisce vram+ram+ssd == size (a meno di 0,01).
    let ssd_gb = round2((size - vram_gb - ram_gb).max(0.0));

    let (hot_experts_gb, cold_experts_ram_gb) = match model.kind {
        ModelKind::MoE => {
            let expert_total = (size - fixed).max(0.0);
            let hot = round2((vram_gb - fixed).max(0.0).min(expert_total));
            // Se la VRAM non copre nemmeno la parte fissa, un pezzo di RAM
            // è occupato dalla parte fissa e non da expert freddi.
            let fixed_in_ram = (fixed - vram_gb).max(0.0);
            let cold = round2((ram_gb - fixed_in_ram).max(0.0).min(expert_total));
            (hot, cold)
        }
        ModelKind::Dense => (0.0, 0.0),
    };

    let mut notes = Vec::new();
    match model.kind {
        ModelKind::MoE => {
            notes.push(format!(
                "Stima dichiarata: parte fissa (attention/router/shared expert/embedding) ~{:.1} GB in VRAM per prima, KV cache q8_0 a contesto {} ~{:.1} GB aggiuntivi; la VRAM restante ospita expert caldi.",
                fixed, DEFAULT_CTX_SIZE, kv
            ));
            notes.push(format!(
                "Expert caldi in VRAM ~{:.1} GB; expert freddi pinnati in RAM ~{:.1} GB e calcolati dalla CPU ({}); il resto, se c'è, resta su SSD via mmap.",
                hot_experts_gb,
                cold_experts_ram_gb,
                if hw.cpu_avx512 { "AVX-512" } else { "AVX2" }
            ));
            if vram_gb < fixed {
                notes.push(
                    "La VRAM non copre nemmeno la parte fissa stimata: parte di attention/router finirebbe in RAM/SSD, con un forte rallentamento.".to_string(),
                );
            }
        }
        ModelKind::Dense => {
            notes.push(format!(
                "Modello denso: nessun tier expert. Offload classico a layer: ~{:.1} GB di layer in VRAM, ~{:.1} GB in RAM calcolati dalla CPU, eventuale resto su SSD via mmap. KV cache q8_0 a contesto {} stimata ~{:.1} GB aggiuntivi.",
                vram_gb, ram_gb, DEFAULT_CTX_SIZE, kv
            ));
        }
    }
    if ssd_gb > 0.0 {
        notes.push(format!(
            "~{:.1} GB di pesi resterebbero su {} via mmap/paging (fattore di velocità di paging stimato {:.2} rispetto a NVMe): attese latenze alte e, con paging continuo, usura dell'SSD.",
            ssd_gb,
            hw.ssd.label_it(),
            hw.ssd.paging_speed_factor()
        ));
    } else {
        notes.push(
            "Tutti i pesi risultano residenti in VRAM+RAM a contesto 8192; contesti più lunghi (KV più grande) o altre applicazioni aperte possono comunque spingere parte dei pesi su SSD via mmap/paging.".to_string(),
        );
    }

    TierAllocation {
        vram_gb,
        ram_gb,
        ssd_gb,
        kv_cache_gb: kv,
        hot_experts_gb,
        cold_experts_ram_gb,
        notes,
    }
}

/// Alternativa quotidiana più sensata, in base alla RAM disponibile.
fn alternative_for(hw: &HardwareProfile, model: &ModelSpec) -> Option<String> {
    if model.id == "qwen2.5-1.5b" {
        return None;
    }
    let suggestion = if hw.ram_gb >= 16.0 && model.total_params_b > 14.0 {
        "qwen2.5-14b in Q4_K_M (~8,99 GB, Apache-2.0) con offload parziale in VRAM, oppure qwen2.5-7b in Q4_K_M (~4,68 GB) quasi tutto in VRAM"
    } else if hw.ram_gb >= 8.0 {
        "qwen2.5-7b in Q4_K_M (~4,68 GB, Apache-2.0)"
    } else {
        "qwen2.5-1.5b in Q4_K_M (~1,12 GB, Apache-2.0)"
    };
    Some(format!(
        "Per l'uso quotidiano su questo profilo è più sensato {}: qualità Q4 piena e pesi residenti, invece di un modello grande a quantizzazione estrema.",
        suggestion
    ))
}

/// Pianifica l'inferenza locale di `model_id` sul profilo `hw`.
///
/// Se `preferred_quant` è `None`, sceglie la quantizzazione più grande che
/// sta nel budget RAM+VRAM con riserva OS (~2 GB), KV cache e margine di
/// lavoro (vedi la regola conservativa dichiarata nel modulo); se nessuna
/// sta, ripiega sulla più piccola e il verdetto lo segnala. Se
/// `preferred_quant` è indicata, viene rispettata anche se non sta: la
/// ripartizione mostrerà l'eventuale tier SSD e il verdetto ne terrà conto.
///
/// Errori: profilo non valido, modello sconosciuto, quantizzazione non in
/// catalogo per quel modello.
pub fn plan(
    hw: &HardwareProfile,
    model_id: &str,
    preferred_quant: Option<&str>,
) -> Result<InferencePlan, String> {
    if hw.ram_gb <= 0.0 || hw.vram_gb < 0.0 {
        return Err(format!(
            "Profilo hardware non valido: RAM {:.1} GB, VRAM {:.1} GB.",
            hw.ram_gb, hw.vram_gb
        ));
    }
    let model = find_model(model_id).ok_or_else(|| {
        let ids: Vec<&str> = catalog().iter().map(|m| m.id).collect();
        format!(
            "Modello sconosciuto '{}'. Modelli in catalogo: {}.",
            model_id,
            ids.join(", ")
        )
    })?;

    let (quant, quant_was_automatic) = match preferred_quant {
        Some(wanted) => {
            let found = model
                .quants
                .iter()
                .find(|q| q.name.eq_ignore_ascii_case(wanted))
                .ok_or_else(|| {
                    let names: Vec<&str> = model.quants.iter().map(|q| q.name).collect();
                    format!(
                        "Quantizzazione '{}' non in catalogo per {}. Disponibili: {}.",
                        wanted,
                        model.id,
                        names.join(", ")
                    )
                })?;
            (found.clone(), false)
        }
        None => {
            // Catalogo ordinato dalla più grande alla più piccola.
            let chosen = model
                .quants
                .iter()
                .find(|q| fits_automatically(hw, &model, q))
                .unwrap_or_else(|| model.quants.last().expect("catalogo senza quantizzazioni"));
            (chosen.clone(), true)
        }
    };

    let tiers = allocate_tiers(hw, &model, &quant);
    let rank = quant_rank(quant.name);
    let extreme = is_extreme_quant(quant.name);
    let recommended_ram = recommended_ram_gb(&model);
    let below_recommended_ram = hw.ram_gb < recommended_ram;
    let smallest_size = model
        .quants
        .iter()
        .map(|q| q.size_gb)
        .fold(f64::INFINITY, f64::min);
    // Capacità residente totale (pesi): VRAM per i pesi + RAM utilizzabile.
    let resident_capacity = (if hw.vram_gb > 0.0 {
        (hw.vram_gb - tiers.kv_cache_gb - VRAM_RESERVE_GB).max(0.0)
    } else {
        0.0
    }) + hw.usable_ram_gb();
    let nothing_fits = smallest_size > resident_capacity;
    let majority_on_ssd = tiers.ssd_gb > quant.size_gb * 0.5;

    let verdict = if (model.total_params_b >= 30.0 && hw.ram_gb < 8.0)
        || nothing_fits
        || majority_on_ssd
    {
        Verdict::NonConsigliato
    } else if extreme
        || below_recommended_ram
        || tiers.ssd_gb > 1.5
        || (tiers.ssd_gb > 0.0 && hw.ssd != SsdKind::Nvme)
    {
        // Quantizzazione estrema, RAM sotto i requisiti noti o paging SSD
        // significativo: sperimentale e lento, mai "fluido" per promessa.
        Verdict::SperimentaleLento
    } else if tiers.ssd_gb == 0.0
        && rank >= 4.0
        && quant.size_gb > 0.0
        && tiers.vram_gb / quant.size_gb >= 0.85
    {
        Verdict::Ottimo
    } else {
        // Sta in VRAM+RAM (o con pochissimo SSD NVMe) a quantizzazione
        // >= Q3 e RAM sufficiente: usabile, con eventuale lavoro CPU.
        Verdict::Usabile
    };

    // ---- Motivi e avvisi onesti -------------------------------------------
    let mut reasons: Vec<String> = Vec::new();
    reasons.push(format!(
        "{} ({}): {:.0}B parametri totali, {:.0}B attivi per token; quantizzazione {} ~{:.1} GB — {}.",
        model.name,
        model.kind.label_it(),
        model.total_params_b,
        model.active_params_b,
        quant.name,
        quant.size_gb,
        quant.quality_note
    ));
    if quant_was_automatic {
        reasons.push(
            "Quantizzazione scelta in automatico: la più grande che sta nel budget RAM+VRAM con ~2 GB di RAM riservati al sistema, KV cache e margine di lavoro (30% per i MoE, 15% per i densi). È una regola conservativa dichiarata: forzare una quantizzazione più grande è possibile, ma il verdetto e i tier mostreranno il compromesso.".to_string(),
        );
    }
    if model.total_params_b >= 30.0 {
        reasons.push(format!(
            "Per questa classe di modello le review indicano circa 32–52 GB di RAM (minimo consigliato qui: {:.0} GB); questo profilo ne ha {:.0} GB.",
            recommended_ram, hw.ram_gb
        ));
    }
    if below_recommended_ram {
        reasons.push(format!(
            "Avviso RAM: {:.0} GB sono sotto i {:.0} GB consigliati per {}: attesi rallentamenti, paging su SSD e possibili chiusure per memoria insufficiente se altre applicazioni occupano RAM.",
            hw.ram_gb, recommended_ram, model.name
        ));
    }
    if extreme {
        reasons.push(format!(
            "Avviso qualità: {} è una quantizzazione estrema. Il modello può girare, ma con qualità nettamente ridotta rispetto a Q4_K_M: più errori, ripetizioni e ragionamenti fragili. Va bene per sperimentare, non come modello quotidiano.",
            quant.name
        ));
    }
    if tiers.ssd_gb > 0.0 {
        reasons.push(format!(
            "Avviso SSD: ~{:.1} GB di pesi resterebbero su {} via mmap/paging (fattore di velocità stimato {:.2} rispetto a NVMe). Il paging continuo degli expert è lento e consuma cicli di scrittura dell'SSD (usura); su HDD è praticamente inutilizzabile.",
            tiers.ssd_gb,
            hw.ssd.label_it(),
            hw.ssd.paging_speed_factor()
        ));
    } else if verdict == Verdict::SperimentaleLento {
        reasons.push(
            "Avviso SSD: a contesto 8192 i pesi risultano residenti in VRAM+RAM, ma il margine è sottile: contesto più lungo, KV cache più grande o altre applicazioni aperte spingono pesi su SSD via mmap/paging, con latenze alte e usura dell'SSD se il paging è continuo.".to_string(),
        );
    }
    match model.kind {
        ModelKind::MoE => {
            if tiers.cold_experts_ram_gb > 0.0 || tiers.ssd_gb > 0.0 {
                reasons.push(format!(
                    "Gli expert fuori dalla VRAM (~{:.1} GB in RAM, ~{:.1} GB su SSD) vengono calcolati dalla CPU ({}): è lì che si perde la maggior parte della velocità, anche se gli attivi per token sono solo ~{:.0}B. Nessuna fluidità è promessa: i token/secondo reali dipendono da CPU, banda RAM, routing degli expert e motore.",
                    tiers.cold_experts_ram_gb,
                    tiers.ssd_gb,
                    if hw.cpu_avx512 { "AVX-512" } else { "AVX2" },
                    model.active_params_b
                ));
            } else {
                reasons.push(
                    "Tutti gli expert risultano in VRAM a questa quantizzazione: la CPU non è il collo di bottiglia principale. La velocità reale resta da misurare sul motore scelto.".to_string(),
                );
            }
            reasons.push(
                "Speculative decoding / MTP: utile solo se modello e motore lo supportano davvero; non è incluso nel comando base e non va dato per scontato.".to_string(),
            );
        }
        ModelKind::Dense => {
            if hw.vram_gb <= 0.0 {
                reasons.push(
                    "Nessuna GPU: tutti i layer vengono calcolati dalla CPU. Per modelli densi la velocità è limitata dalla banda della RAM; nessuna fluidità è promessa.".to_string(),
                );
            } else if tiers.ram_gb > 0.0 {
                reasons.push(format!(
                    "Offload parziale: ~{:.1} GB di layer restano in RAM e vengono calcolati dalla CPU a ogni token (modello denso: tutti i parametri sono attivi), quindi la velocità sarà sensibilmente sotto quella di un modello tutto in VRAM.",
                    tiers.ram_gb
                ));
            }
        }
    }
    if verdict == Verdict::NonConsigliato {
        if nothing_fits {
            reasons.push(format!(
                "Nemmeno la quantizzazione più piccola in catalogo (~{:.1} GB) sta nella memoria residente disponibile (~{:.1} GB tra VRAM per i pesi e RAM utilizzabile): la maggior parte del lavoro finirebbe in paging su SSD.",
                smallest_size, resident_capacity
            ));
        }
        if model.total_params_b >= 30.0 && hw.ram_gb < 8.0 {
            reasons.push(
                "RAM sotto gli 8 GB per un modello da ~30B+: non consigliato in nessuna quantizzazione del catalogo.".to_string(),
            );
        }
    }
    reasons.push(format!(
        "Licenza del modello: {}. {}",
        model.license, model.source_note
    ));
    reasons.push(
        "Comandi: motori esterni opzionali (llama.cpp e Strata, entrambi MIT, non inclusi in VTool). Il nome file GGUF va adattato a quello scaricato; per Strata i flag esatti vanno verificati sulla versione installata, perché qui sono un esempio plausibile, non una garanzia di interfaccia.".to_string(),
    );

    // ---- Comandi generati --------------------------------------------------
    let threads = hw.cpu_threads.max(1);
    let gguf_file = format!("models/{}-{}.gguf", model.id, quant.name);
    let llama_cpp_command = match model.kind {
        ModelKind::MoE => {
            // Layer MoE con expert su CPU, proporzionati alla frazione di
            // expert fuori dalla VRAM (stima dichiarata, da tarare).
            let expert_total = (quant.size_gb - estimated_fixed_gb(&model)).max(0.1);
            let cpu_expert_frac =
                ((tiers.cold_experts_ram_gb + tiers.ssd_gb) / expert_total).clamp(0.0, 1.0);
            let n_cpu_moe = (ESTIMATED_MOE_LAYERS * cpu_expert_frac).round() as u32;
            format!(
                "llama-cli -m {} --n-cpu-moe {} -ngl 99 --ctx-size {} --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 -t {} -b 512 --mmap",
                gguf_file, n_cpu_moe, DEFAULT_CTX_SIZE, threads
            )
        }
        ModelKind::Dense => {
            // -ngl proporzionale alla frazione di pesi in VRAM (99 = tutti
            // i layer); è una stima: il numero reale di layer dipende dal
            // modello, valori oltre il massimo vengono limitati dal motore.
            let vram_frac = if quant.size_gb > 0.0 {
                (tiers.vram_gb / quant.size_gb).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let ngl = (99.0 * vram_frac).round() as u32;
            format!(
                "llama-cli -m {} -ngl {} --ctx-size {} --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 -t {} -b 512 --mmap",
                gguf_file, ngl, DEFAULT_CTX_SIZE, threads
            )
        }
    };
    let vram_budget = (hw.vram_gb - VRAM_RESERVE_GB).max(0.0);
    let strata_command = format!(
        "strata --model {} --vram-budget-gb {:.1} --ram-budget-gb {:.1} --ssd-mmap",
        gguf_file,
        vram_budget,
        hw.usable_ram_gb()
    );
    if model.kind == ModelKind::Dense {
        reasons.push(
            "Nota Strata: è un motore orientato ai MoE; per un modello denso il percorso consigliato è llama.cpp con offload a layer.".to_string(),
        );
    }

    let recommended_alternative = match verdict {
        Verdict::SperimentaleLento | Verdict::NonConsigliato => alternative_for(hw, &model),
        Verdict::Ottimo | Verdict::Usabile => None,
    };

    Ok(InferencePlan {
        model_id: model.id.to_string(),
        model_name: model.name.to_string(),
        quant: quant.name.to_string(),
        verdict,
        reasons,
        tiers,
        llama_cpp_command,
        strata_command,
        recommended_alternative,
    })
}

/// Modalità d'uso: decide **quanta memoria si riserva al resto** (preview
/// di compositing, sistema, desktop) prima di dare il budget al modello.
///
/// Il punto è non pianificare mai sui totali lordi (es. 16+8 GB): il
/// modello riceve solo il budget **netto** dopo le riserve della modalità.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UsageMode {
    /// Compositing prioritario: preview/effetti/3D tengono la loro VRAM,
    /// l'assistente locale è piccolo e sta nella VRAM residua.
    Compositing,
    /// Assistente prioritario: LLM 7B quasi tutto in VRAM, compositing
    /// solo leggero (preview ridotta, niente 3D pesante insieme).
    Assistente,
    /// Esperimento 35B MoE a quantizzazione estrema: preview pesante
    /// chiusa, expert in RAM calcolati dalla CPU, mmap su SSD.
    Sperimentale35B,
}

impl UsageMode {
    /// Tutte le modalità, nell'ordine di presentazione.
    pub fn all() -> [UsageMode; 3] {
        [
            UsageMode::Compositing,
            UsageMode::Assistente,
            UsageMode::Sperimentale35B,
        ]
    }

    /// Slug stabile per CLI/API (`compositing`, `assistente`,
    /// `35b-sperimentale`).
    pub fn slug(self) -> &'static str {
        match self {
            UsageMode::Compositing => "compositing",
            UsageMode::Assistente => "assistente",
            UsageMode::Sperimentale35B => "35b-sperimentale",
        }
    }

    /// Da slug CLI (accetta anche `35b`/`sperimentale` come alias).
    pub fn from_slug(slug: &str) -> Option<UsageMode> {
        match slug.trim().to_ascii_lowercase().as_str() {
            "compositing" => Some(UsageMode::Compositing),
            "assistente" => Some(UsageMode::Assistente),
            "35b-sperimentale" | "sperimentale-35b" | "35b" | "sperimentale" => {
                Some(UsageMode::Sperimentale35B)
            }
            _ => None,
        }
    }

    /// Etichetta italiana per la UI.
    pub fn label_it(self) -> &'static str {
        match self {
            UsageMode::Compositing => "Compositing",
            UsageMode::Assistente => "Assistente",
            UsageMode::Sperimentale35B => "35B sperimentale",
        }
    }

    /// Descrizione italiana: cosa è prioritario e cosa si sacrifica.
    pub fn description_it(self) -> &'static str {
        match self {
            UsageMode::Compositing => {
                "Compositing prioritario: preview, effetti e 3D tengono la loro VRAM; \
                 l'assistente locale è un modello piccolo nella VRAM residua."
            }
            UsageMode::Assistente => {
                "Assistente prioritario: LLM 7B quasi tutto in VRAM con contesto lungo; \
                 compositing solo leggero (preview ridotta, niente 3D pesante insieme)."
            }
            UsageMode::Sperimentale35B => {
                "Esperimento: MoE 35B a quantizzazione estrema con expert in RAM su CPU \
                 e mmap su SSD; preview pesante chiusa, lentezza attesa, nessuna fluidità promessa."
            }
        }
    }
}

/// Piano per una [`UsageMode`] su un profilo hardware, a budget **netti**.
///
/// Invarianti (sul profilo di Francy e in generale quando le riserve
/// stanno nei totali): `vram_model_budget_gb = vram totale −
/// vram_reserve_gb` e `ram_model_budget_gb = ram totale −
/// ram_reserve_gb`, quindi entrambi i budget sono **sotto** i totali
/// lordi. Riserve e KV sono stime dichiarate, non misure.
#[derive(Debug, Clone, PartialEq)]
pub struct ModePlan {
    /// Modalità pianificata.
    pub mode: UsageMode,
    /// Id del modello scelto (come in [`catalog`]).
    pub model_id: String,
    /// Nome leggibile del modello scelto.
    pub model_name: String,
    /// Quantizzazione scelta.
    pub quant: String,
    /// Dimensione stimata del GGUF scelto in GB.
    pub quant_size_gb: f64,
    /// Contesto (`--ctx-size`) consigliato per questa modalità.
    pub ctx_size: u32,
    /// KV cache q8_0 stimata a `ctx_size` in GB (stima dichiarata,
    /// inclusa nel budget VRAM del modello).
    pub kv_cache_estimate_gb: f64,
    /// VRAM riservata a compositing/sistema, sottratta prima del modello.
    pub vram_reserve_gb: f64,
    /// A cosa serve la riserva VRAM, in italiano.
    pub vram_reserve_note: String,
    /// Budget VRAM netto per modello+KV in GB.
    pub vram_model_budget_gb: f64,
    /// RAM riservata a sistema+app, sottratta prima del modello.
    pub ram_reserve_gb: f64,
    /// A cosa serve la riserva RAM, in italiano.
    pub ram_reserve_note: String,
    /// Budget RAM netto per il modello in GB.
    pub ram_model_budget_gb: f64,
    /// Verdetto prudente (mai una promessa di fluidità).
    pub verdict: Verdict,
    /// Motivi: contabilità delle riserve + motivi del planner stratificato.
    pub reasons: Vec<String>,
    /// Avvisi operativi della modalità (termica, preview, caricatore...).
    pub warnings: Vec<String>,
    /// Comando llama.cpp coerente con modalità, contesto e thread.
    pub llama_cpp_command: String,
    /// Note oneste: stime dichiarate, assunzioni, fallback.
    pub notes: Vec<String>,
}

impl ModePlan {
    /// Riassunto di una riga in italiano, per liste/log.
    pub fn summary_it(&self) -> String {
        format!(
            "{} {} {} {} ctx {} — budget netti VRAM {:.1} GB / RAM {:.1} GB (riserve {:.1}/{:.1} GB)",
            self.verdict.icon(),
            self.mode.label_it(),
            self.model_name,
            self.quant,
            self.ctx_size,
            self.vram_model_budget_gb,
            self.ram_model_budget_gb,
            self.vram_reserve_gb,
            self.ram_reserve_gb
        )
    }
}

/// Pianifica una [`UsageMode`] su `hw` sottraendo le riserve della
/// modalità e riusando [`plan`] sull'hardware **netto** risultante
/// (RAM netta + riserva OS interna del planner, VRAM netta), invece di
/// duplicare la logica di tier/verdetto.
///
/// Scelte per modalità (tarate sul profilo confermato di Francy —
/// RTX 4060 Laptop 8 GB, i7-13 AVX2, 16 GB RAM — ma espresse come
/// riserve, quindi applicabili a profili simili):
/// - **Compositing**: riserva VRAM 3.0 GB (range dichiarato 2.5–3.0 per
///   preview/effetti/3D) → budget modello ~5 GB su 8; riserva RAM 6 GB
///   (sistema+app di compositing). Modello piccolo 3B Q4_K_M (~2.0 GB
///   stimati) + KV ~0.3 GB a ctx 8192: sta nella VRAM residua e lascia
///   margine alla preview.
/// - **Assistente**: riserva VRAM 0.7 GB (desktop/compositing leggero) →
///   budget ~7.3 GB; riserva RAM 4 GB. 7B nella quantizzazione più
///   grande che sta nel budget netto con KV q8_0 stimata 1.0–1.5 GB a
///   ctx 16384 (usato 1.25, punto medio dichiarato): Q5_K_M ~5.4 GB
///   stimati + KV ~1.25 = ~6.65 ≤ 7.3 GB.
/// - **Sperimentale35B**: riserva VRAM 0.5 GB (solo desktop, preview
///   pesante chiusa) → budget 7.5 GB; riserva RAM 2.5 GB (sistema/app
///   leggere) → budget RAM 13.5 GB su 16. La quantizzazione la sceglie
///   la regola automatica di [`plan`] sul netto: su Francy ricade su
///   Q2_K/IQ2_XXS e il verdetto è **obbligatoriamente**
///   [`Verdict::SperimentaleLento`] finché la RAM è sotto i 32 GB
///   consigliati per la classe 35B (mai declassato a "usabile").
pub fn mode_plan(hw: &HardwareProfile, mode: UsageMode) -> ModePlan {
    // (riserva VRAM, nota VRAM, riserva RAM, nota RAM, ctx, modello, KV stimata)
    let (vram_reserve, vram_note, ram_reserve, ram_note, ctx_size, model_id, kv_estimate): (
        f64,
        &str,
        f64,
        &str,
        u32,
        &str,
        f64,
    ) = match mode {
            UsageMode::Compositing => (
                3.0,
                "preview/effetti/3D del compositing (range dichiarato 2.5-3.0 GB: se la preview 4K/3D ne chiede di più, il modello deve scendere)",
                6.0,
                "sistema operativo + app di compositing (progetto, cache frame, buffer)",
                8192,
                "qwen2.5-3b",
                0.3,
            ),
            UsageMode::Assistente => (
                0.7,
                "desktop + compositing leggero soltanto (preview ridotta, niente 3D pesante insieme)",
                4.0,
                "sistema operativo + VTool leggero/browser",
                16384,
                "qwen2.5-7b",
                1.25,
            ),
            UsageMode::Sperimentale35B => (
                0.5,
                "solo desktop: preview pesante chiusa, la VRAM va ad attention/KV/expert caldi",
                2.5,
                "sistema operativo + app leggere (chiudi quelle RAMivore)",
                8192,
                "qwen3.6-35b-a3b",
                0.8,
            ),
        };

    // Riserve clampate ai totali: su hardware più piccolo i budget
    // netti vanno a 0 e il verdetto del planner lo segnala, senza
    // budget negativi. Su Francy le riserve sono esatte.
    let vram_reserve_gb = round2(vram_reserve.min(hw.vram_gb.max(0.0)));
    let ram_reserve_gb = round2(ram_reserve.min(hw.ram_gb.max(0.0)));
    let vram_model_budget_gb = round2((hw.vram_gb - vram_reserve_gb).max(0.0));
    let ram_model_budget_gb = round2((hw.ram_gb - ram_reserve_gb).max(0.0));

    // Hardware netto per il planner stratificato: VRAM = budget modello
    // (il planner sottrarrà ancora KV e la sua riserva display 0.3 GB,
    // quindi è conservativo); RAM = budget modello + riserva OS interna
    // del planner, così la RAM "utilizzabile" del planner è esattamente
    // il budget netto dichiarato qui.
    let net_hw = HardwareProfile {
        label: Some(format!(
            "{} (netto modalità {})",
            hw.display_label(),
            mode.slug()
        )),
        ram_gb: ram_model_budget_gb + OS_RAM_RESERVE_GB,
        vram_gb: vram_model_budget_gb,
        ssd: hw.ssd,
        cpu_avx512: hw.cpu_avx512,
        cpu_threads: hw.cpu_threads,
    };

    // Quantizzazione: Assistente sceglie esplicitamente la più grande
    // che sta nel budget VRAM netto includendo la KV stimata a ctx
    // lungo; le altre lasciano scegliere la regola automatica di plan()
    // sul netto (Compositing: unica Q4 del 3B; 35B: Q2/IQ2 su Francy).
    let preferred_quant: Option<&str> = match mode {
        UsageMode::Assistente => find_model(model_id).and_then(|model| {
            model
                .quants
                .iter()
                .find(|q| q.size_gb + kv_estimate <= vram_model_budget_gb)
                .map(|q| q.name)
        }),
        _ => None,
    };

    let inner = plan(&net_hw, model_id, preferred_quant)
        .expect("modello di modalità sempre in catalogo e profilo netto valido");

    // Verdetto: quello del planner sul netto, con il tetto obbligato
    // per il 35B sotto i 32 GB di RAM consigliati: sperimentale/lento,
    // mai "usabile/ottimo" per ottimismo (un NonConsigliato del planner
    // su hardware ancora più piccolo resta NonConsigliato).
    let verdict = if mode == UsageMode::Sperimentale35B
        && hw.ram_gb < 32.0
        && matches!(inner.verdict, Verdict::Ottimo | Verdict::Usabile)
    {
        Verdict::SperimentaleLento
    } else {
        inner.verdict
    };

    let quant_size_gb = find_model(model_id)
        .and_then(|m| {
            m.quants
                .iter()
                .find(|q| q.name == inner.quant)
                .map(|q| q.size_gb)
        })
        .unwrap_or(0.0);

    // Comando coerente con la modalità: quello del planner (tier,
    // --n-cpu-moe/-ngl, KV q8_0, thread del profilo) col ctx della
    // modalità al posto del default 8192.
    let llama_cpp_command = inner.llama_cpp_command.replace(
        &format!("--ctx-size {}", DEFAULT_CTX_SIZE),
        &format!("--ctx-size {}", ctx_size),
    );

    let mut reasons = vec![
        format!(
            "Modalità {}: {}",
            mode.label_it(),
            mode.description_it()
        ),
        format!(
            "Budget netti (mai i lordi {:.1}+{:.1} GB): VRAM {:.1} - riserva {:.1} ({}) = {:.1} GB per modello+KV; RAM {:.1} - riserva {:.1} ({}) = {:.1} GB per il modello. Riserve e KV sono stime dichiarate.",
            hw.ram_gb, hw.vram_gb,
            hw.vram_gb, vram_reserve_gb, vram_note, vram_model_budget_gb,
            hw.ram_gb, ram_reserve_gb, ram_note, ram_model_budget_gb
        ),
        format!(
            "Scelta: {} {} ~{:.1} GB + KV q8_0 stimata ~{:.2} GB a ctx {} = ~{:.2} GB contro budget VRAM netto {:.1} GB{}; il planner stratificato è stato chiamato sull'hardware netto, quindi i suoi tier/verdetto già escludono le riserve.",
            inner.model_name, inner.quant, quant_size_gb, kv_estimate, ctx_size,
            quant_size_gb + kv_estimate, vram_model_budget_gb,
            if quant_size_gb + kv_estimate <= vram_model_budget_gb {
                " (sta in VRAM con margine)"
            } else {
                " (NON sta tutto in VRAM: il resto va in RAM/SSD, vedi tier del planner)"
            }
        ),
    ];
    reasons.extend(inner.reasons.iter().cloned());
    if let Some(alt) = &inner.recommended_alternative {
        reasons.push(format!("Alternativa quotidiana: {alt}"));
    }

    let is_francy = hw
        .label
        .as_deref()
        .map(|l| l.contains("RTX 4060"))
        .unwrap_or(false);
    let (mut warnings, mut notes): (Vec<String>, Vec<String>) = match mode {
        UsageMode::Compositing => (
            vec![
                "Il compositing è prioritario: se la preview 4K o il 3D pesante supera la riserva VRAM dichiarata (2.5-3.0 GB), scendi a qwen2.5-1.5b Q4_K_M (~1.12 GB) o sposta l'assistente su CPU: non rubare VRAM alla preview.".to_string(),
                "Assistente piccolo di proposito (3B): va bene per aiuti rapidi, riassunti e bozze; per ragionamento lungo passa alla modalità Assistente chiudendo o alleggerendo la preview.".to_string(),
            ],
            vec![
                "KV q8_0 a ctx 8192 per un 3B stimata ~0.3 GB (stima dichiarata): pesi+KV ~2.3 GB stanno nei ~5 GB di VRAM residua con margine per picchi della preview.".to_string(),
            ],
        ),
        UsageMode::Assistente => (
            vec![
                "Compositing solo leggero in questa modalità: la riserva VRAM è ~0.7 GB, quindi preview ridotta e niente 3D pesante o preview 4K insieme al 7B, o la VRAM finisce e il motore scarica layer in RAM (lento) o va in OOM.".to_string(),
                "Se il motore segnala VRAM insufficiente, le leve sono: ctx 16384 -> 8192 (KV circa dimezzata) oppure quant Q5_K_M -> Q4_K_M (~4.68 GB); chiudi anche le app RAMivore per rispettare la riserva RAM.".to_string(),
            ],
            vec![
                "KV q8_0 a ctx 16384 per un 7B stimata 1.0-1.5 GB (qui usato 1.25 GB, punto medio dichiarato, non misurato): Q5_K_M ~5.4 GB stimati + KV ~1.25 = ~6.65 GB entro il budget netto ~7.3 GB; con la KV al limite alto della stima il margine si assottiglia.".to_string(),
                "È la quantizzazione più grande del catalogo che sta nel budget netto: un 9B/14B Q4 non ci starebbe in VRAM insieme alla KV a ctx 16384 e ricadrebbe in offload CPU parziale.".to_string(),
            ],
        ),
        UsageMode::Sperimentale35B => (
            vec![
                "Lentezza attesa e nessuna fluidità promessa: gli expert fuori VRAM li calcola la CPU e il ritmo dipende da routing expert, banda RAM e paging; è un esperimento, non il modello quotidiano.".to_string(),
                "Qualità da quantizzazione estrema (Q2_K/IQ2_XXS): più errori, ripetizioni e ragionamenti fragili rispetto a un 7B Q4/Q5 pieno; Q3/Q4 non sono scelti perché la regola conservativa (KV + margine di lavoro + riserve) li esclude sul budget netto, anche se la somma nominale dei GB sembrerebbe bastare.".to_string(),
                if is_francy {
                    "Termica laptop: RTX 4060 Laptop + i7-13 sotto carico GPU+CPU insieme scaldano e vanno in throttling termico/di potenza; la velocità cala dopo pochi minuti e dipende dal raffreddamento del singolo laptop. Superficie rigida, prese d'aria libere, sessioni brevi.".to_string()
                } else {
                    "Termica: GPU+CPU sotto carico insieme scaldano e possono andare in throttling termico/di potenza, soprattutto su laptop; la velocità cala dopo pochi minuti.".to_string()
                },
                "Caricatore collegato obbligatorio: a batteria la potenza di CPU+GPU è limitata dal firmware e il 35B diventa ancora più lento (oltre a scaricare la batteria in fretta).".to_string(),
                "Chiudi la preview pesante e le app RAMivore prima di partire: la riserva è solo desktop (~0.5 GB VRAM) + sistema/app leggere (~2.5 GB RAM); preview 4K/3D o browser pesanti rubano il budget e innescano paging.".to_string(),
                format!(
                    "Paging/mmap su {}: gli expert freddi restano pinnati in RAM finché c'è margine, ma contesto più lungo, altre app o page cache sotto pressione spingono letture su SSD via mmap: latenze alte e, con paging continuo, usura dell'SSD. Su SATA/HDD peggiora molto.",
                    hw.ssd.label_it()
                ),
            ],
            vec![
                "Ripartizione prevista: attention/router/shared expert, KV q8_0 a ctx 8192 (~0.8 GB stimati) ed expert caldi in VRAM entro il budget netto 7.5 GB; expert restanti in RAM calcolati dalla CPU (--n-cpu-moe nel comando), pesi freddi via mmap su SSD.".to_string(),
                if hw.cpu_avx512 {
                    "CPU con AVX-512 dichiarata nel profilo: aiuta gli expert su CPU, senza garantire alcuna velocità specifica.".to_string()
                } else {
                    "CPU solo AVX2 (niente AVX-512: gli i7 consumer di 13a generazione non ce l'hanno): gli expert su CPU girano in AVX2, è il collo di bottiglia principale.".to_string()
                },
            ],
        ),
    };

    // Note comuni oneste su assunzioni del profilo.
    if hw.ssd == SsdKind::Nvme {
        notes.push(
            "SSD NVMe assunto come default dichiarato e modificabile (tipo non confermato): se il disco reale è SATA/HDD, il tier mmap/paging è molto più lento di quanto pianificato.".to_string(),
        );
    }
    notes.push(format!(
        "Thread CPU nel comando: -t {} dal profilo (stima dichiarata da tarare sui core fisici reali e sulla termica: troppi thread su laptop possono peggiorare throttling e latenza della preview).",
        hw.cpu_threads.max(1)
    ));
    if mode == UsageMode::Sperimentale35B && verdict == Verdict::SperimentaleLento {
        warnings.push(
            "Verdetto obbligato su questo hardware: con RAM sotto i 32 GB consigliati per la classe 35B (review: 32-52 GB) questa modalità resta Sperimentale/lento anche quando i pesi Q2 risultano residenti a ctx 8192.".to_string(),
        );
    }

    ModePlan {
        mode,
        model_id: inner.model_id.clone(),
        model_name: inner.model_name.clone(),
        quant: inner.quant.clone(),
        quant_size_gb,
        ctx_size,
        kv_cache_estimate_gb: kv_estimate,
        vram_reserve_gb,
        vram_reserve_note: vram_note.to_string(),
        vram_model_budget_gb,
        ram_reserve_gb,
        ram_reserve_note: ram_note.to_string(),
        ram_model_budget_gb,
        verdict,
        reasons,
        warnings,
        llama_cpp_command,
        notes,
    }
}

/// Le tre modalità sul preset confermato di Francy
/// ([`HardwareProfile::francy_rtx4060`]): Compositing, Assistente,
/// 35B sperimentale, a budget netti dopo le riserve di ciascuna.
pub fn francy_modes() -> Vec<ModePlan> {
    let hw = HardwareProfile::francy_rtx4060();
    UsageMode::all()
        .iter()
        .map(|mode| mode_plan(&hw, *mode))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn joined_reasons(plan: &InferencePlan) -> String {
        plan.reasons.join("\n")
    }

    #[test]
    fn francy_16_8_con_35b_e_sperimentale_con_quant_estrema() {
        let hw = HardwareProfile::francy_16_8();
        let plan = plan(&hw, "qwen3.6-35b-a3b", None).expect("piano valido");
        assert!(
            plan.quant == "IQ2_XXS" || plan.quant == "Q2_K",
            "quant attesa estrema, ottenuta {}",
            plan.quant
        );
        assert_eq!(plan.verdict, Verdict::SperimentaleLento);
        let reasons = joined_reasons(&plan);
        assert!(reasons.contains("RAM"), "manca avviso RAM: {reasons}");
        assert!(reasons.contains("SSD"), "manca avviso SSD: {reasons}");
        assert!(
            plan.llama_cpp_command.contains("--n-cpu-moe"),
            "comando senza --n-cpu-moe: {}",
            plan.llama_cpp_command
        );
        assert!(plan.recommended_alternative.is_some());
    }

    #[test]
    fn profilo_64_24_con_35b_q4_senza_ssd() {
        let hw = HardwareProfile::high_64_24();
        let plan = plan(&hw, "qwen3.6-35b-a3b", None).expect("piano valido");
        assert_eq!(plan.quant, "Q4_K_M");
        assert!(
            matches!(plan.verdict, Verdict::Usabile | Verdict::Ottimo),
            "verdetto inatteso: {:?}",
            plan.verdict
        );
        assert_eq!(plan.tiers.ssd_gb, 0.0);
    }

    #[test]
    fn profilo_8_0_con_35b_non_consigliato_con_alternativa() {
        let hw = HardwareProfile::low_8_0();
        let plan = plan(&hw, "qwen3.6-35b-a3b", None).expect("piano valido");
        assert!(
            matches!(
                plan.verdict,
                Verdict::NonConsigliato | Verdict::SperimentaleLento
            ),
            "verdetto inatteso: {:?}",
            plan.verdict
        );
        assert!(
            plan.recommended_alternative.is_some(),
            "manca l'alternativa consigliata"
        );
    }

    #[test]
    fn somma_tier_coerente_con_dimensione_quant() {
        let profiles = [
            HardwareProfile::francy_16_8(),
            HardwareProfile::low_8_0(),
            HardwareProfile::mid_32_12(),
            HardwareProfile::high_64_24(),
        ];
        for hw in &profiles {
            for model in catalog() {
                for quant in &model.quants {
                    let plan = plan(hw, model.id, Some(quant.name)).expect("piano valido");
                    let diff = (plan.tiers.weights_total_gb() - quant.size_gb).abs();
                    assert!(
                        diff <= 0.6,
                        "{} {} su RAM {:.0}/VRAM {:.0}: somma tier {:.2} vs quant {:.2}",
                        model.id,
                        quant.name,
                        hw.ram_gb,
                        hw.vram_gb,
                        plan.tiers.weights_total_gb(),
                        quant.size_gb
                    );
                }
            }
        }
    }

    #[test]
    fn francy_16_8_con_7b_q5_ottimo_o_usabile() {
        let hw = HardwareProfile::francy_16_8();
        // Q4_K_M resta forzabile esplicitamente...
        let q4 = plan(&hw, "qwen2.5-7b", Some("Q4_K_M")).expect("Q4 forzata");
        assert_eq!(q4.quant, "Q4_K_M");
        // ...ma l'automatico è la più grande che sta nel budget: Q5_K_M.
        let plan = plan(&hw, "qwen2.5-7b", None).expect("piano valido");
        assert_eq!(plan.quant, "Q5_K_M");
        assert!(
            matches!(plan.verdict, Verdict::Ottimo | Verdict::Usabile),
            "verdetto inatteso: {:?}",
            plan.verdict
        );
        assert_eq!(plan.tiers.ssd_gb, 0.0);
        // Denso: niente --n-cpu-moe, offload a layer con -ngl.
        assert!(!plan.llama_cpp_command.contains("--n-cpu-moe"));
        assert!(plan.llama_cpp_command.contains("-ngl"));
        assert_eq!(plan.tiers.hot_experts_gb, 0.0);
        assert_eq!(plan.tiers.cold_experts_ram_gb, 0.0);
    }

    #[test]
    fn motori_esterni_licenza_mit() {
        let engines = engines();
        assert_eq!(engines.len(), 2);
        for engine in &engines {
            assert_eq!(engine.license, "MIT", "licenza di {}", engine.name);
            assert!(engine.status.contains("non incluso in VTool"));
        }
        assert!(engines.iter().any(|e| e.name == "llama.cpp"
            && e.url == "https://github.com/ggml-org/llama.cpp"));
        assert!(engines
            .iter()
            .any(|e| e.name == "Strata" && e.url == "https://github.com/Niko1221/Strata"));
    }

    #[test]
    fn forzare_q4_su_16_8_resta_sperimentale() {
        let hw = HardwareProfile::francy_16_8();
        let plan = plan(&hw, "qwen3.6-35b-a3b", Some("Q4_K_M")).expect("piano valido");
        assert_eq!(plan.quant, "Q4_K_M");
        // RAM sotto i 32 GB delle review: mai promesso come fluido/usabile.
        assert_eq!(plan.verdict, Verdict::SperimentaleLento);
        assert!(joined_reasons(&plan).contains("32"));
    }

    #[test]
    fn licenze_catalogo_oneste() {
        let moe = find_model("qwen3.6-35b-a3b").expect("35B in catalogo");
        assert!(
            moe.license.contains("da verificare"),
            "licenza 35B non deve essere inventata: {}",
            moe.license
        );
        for id in [
            "qwen2.5-32b",
            "qwen2.5-14b",
            "qwen2.5-7b",
            "qwen2.5-3b",
            "qwen2.5-1.5b",
        ] {
            let model = find_model(id).expect("modello in catalogo");
            assert_eq!(model.license, "Apache-2.0", "licenza di {id}");
        }
    }

    #[test]
    fn errori_modello_e_quant_sconosciuti() {
        let hw = HardwareProfile::francy_16_8();
        assert!(plan(&hw, "modello-inesistente", None).is_err());
        assert!(plan(&hw, "qwen2.5-7b", Some("IQ2_XXS")).is_err());
    }

    #[test]
    fn fattore_paging_ssd_ordinato() {
        assert!(SsdKind::Nvme.paging_speed_factor() > SsdKind::Sata.paging_speed_factor());
        assert!(SsdKind::Sata.paging_speed_factor() > SsdKind::Hdd.paging_speed_factor());
        assert_eq!(SsdKind::Nvme.paging_speed_factor(), 1.0);
    }

    #[test]
    fn profilo_32_12_con_35b_usabile_q4() {
        let hw = HardwareProfile::mid_32_12();
        let plan = plan(&hw, "qwen3.6-35b-a3b", None).expect("piano valido");
        assert_eq!(plan.quant, "Q4_K_M");
        assert_eq!(plan.verdict, Verdict::Usabile);
        assert_eq!(plan.tiers.ssd_gb, 0.0);
        assert!(plan.tiers.cold_experts_ram_gb > 0.0);
    }

    #[test]
    fn preset_francy_rtx4060_valori_esatti() {
        let hw = HardwareProfile::francy_rtx4060();
        assert_eq!(hw.ram_gb, 16.0);
        assert_eq!(hw.vram_gb, 8.0);
        assert_eq!(hw.ssd, SsdKind::Nvme, "NVMe assunto dichiarato");
        assert!(!hw.cpu_avx512, "i7-13 consumer: AVX2, niente AVX-512");
        assert_eq!(hw.cpu_threads, 8, "stima dichiarata da tarare");
        let label = hw.label.as_deref().expect("label preset");
        assert!(label.contains("RTX 4060"), "label: {label}");
        assert_eq!(label, "Francy — RTX 4060 Laptop / i7-13 / 16GB");
        // Compatibilità: il vecchio nome resta lo stesso preset.
        assert_eq!(HardwareProfile::francy_16_8(), hw);
    }

    #[test]
    fn modalita_francy_tre_verdetti_e_budget_netti() {
        let hw = HardwareProfile::francy_rtx4060();
        let modes = francy_modes();
        assert_eq!(modes.len(), 3);
        assert_eq!(modes[0].mode, UsageMode::Compositing);
        assert_eq!(modes[1].mode, UsageMode::Assistente);
        assert_eq!(modes[2].mode, UsageMode::Sperimentale35B);

        // Budget netti < lordi in tutte, e contabilità esatta.
        for m in &modes {
            assert!(m.vram_model_budget_gb < hw.vram_gb, "{}", m.summary_it());
            assert!(m.ram_model_budget_gb < hw.ram_gb, "{}", m.summary_it());
            assert!((m.vram_model_budget_gb + m.vram_reserve_gb - hw.vram_gb).abs() < 0.01);
            assert!((m.ram_model_budget_gb + m.ram_reserve_gb - hw.ram_gb).abs() < 0.01);
            assert!(m.reasons.join("\n").contains("Budget netti"));
            assert!(m.llama_cpp_command.contains("--cache-type-k q8_0"));
            assert!(m.llama_cpp_command.contains("-t 8"));
        }

        // Compositing: modello piccolo <=4B, riserva VRAM >=2.5, ctx 8192.
        let comp = &modes[0];
        assert!(matches!(comp.verdict, Verdict::Ottimo | Verdict::Usabile));
        assert_eq!(comp.model_id, "qwen2.5-3b");
        assert!(find_model(&comp.model_id).unwrap().total_params_b <= 4.0);
        assert_eq!(comp.quant, "Q4_K_M");
        assert_eq!(comp.ctx_size, 8192);
        assert!(comp.vram_reserve_gb >= 2.5);
        assert_eq!(comp.vram_model_budget_gb, 5.0);
        assert_eq!(comp.ram_reserve_gb, 6.0);
        assert_eq!(comp.ram_model_budget_gb, 10.0);
        assert!(comp.quant_size_gb + comp.kv_cache_estimate_gb <= comp.vram_model_budget_gb);
        assert!(comp.warnings.join("\n").contains("1.5b"));

        // Assistente: 7B Q4/Q5, ctx >=16384, budget netto rispettato.
        let ass = &modes[1];
        assert!(matches!(ass.verdict, Verdict::Ottimo | Verdict::Usabile));
        assert_eq!(ass.model_id, "qwen2.5-7b");
        assert!(ass.quant == "Q4_K_M" || ass.quant == "Q5_K_M", "{}", ass.quant);
        assert!(ass.ctx_size >= 16384);
        assert!(ass.vram_model_budget_gb <= 7.3);
        assert_eq!(ass.vram_reserve_gb, 0.7);
        assert!(
            ass.quant_size_gb + ass.kv_cache_estimate_gb <= ass.vram_model_budget_gb,
            "pesi+KV {:.2} oltre budget netto {:.1}",
            ass.quant_size_gb + ass.kv_cache_estimate_gb,
            ass.vram_model_budget_gb
        );
        assert!(ass.llama_cpp_command.contains("--ctx-size 16384"));
        assert!(ass.warnings.join("\n").contains("3D"));

        // 35B: verdetto obbligato, quant estrema, avvisi completi.
        let big = &modes[2];
        assert_eq!(big.verdict, Verdict::SperimentaleLento);
        assert_eq!(big.model_id, "qwen3.6-35b-a3b");
        assert!(big.quant == "IQ2_XXS" || big.quant == "Q2_K", "{}", big.quant);
        assert_eq!(big.ctx_size, 8192);
        assert_eq!(big.vram_reserve_gb, 0.5);
        assert_eq!(big.vram_model_budget_gb, 7.5);
        assert_eq!(big.ram_reserve_gb, 2.5);
        assert_eq!(big.ram_model_budget_gb, 13.5);
        assert!(big.llama_cpp_command.contains("--n-cpu-moe"));
        assert!(big.llama_cpp_command.contains("--ctx-size 8192"));
        let warnings = big.warnings.join("\n").to_lowercase();
        for needle in [
            "termica",
            "throttling",
            "caricatore",
            "batteria",
            "preview",
            "usura",
            "fluidità",
        ] {
            assert!(warnings.contains(needle), "manca avviso '{needle}': {warnings}");
        }
        let notes = big.notes.join("\n");
        assert!(notes.contains("AVX2") && notes.contains("AVX-512"), "{notes}");
        assert!(notes.contains("NVMe assunto"), "{notes}");
    }

    #[test]
    fn mode_plan_slug_e_singola_modalita_coerente() {
        assert_eq!(UsageMode::from_slug("compositing"), Some(UsageMode::Compositing));
        assert_eq!(UsageMode::from_slug("assistente"), Some(UsageMode::Assistente));
        assert_eq!(
            UsageMode::from_slug("35b-sperimentale"),
            Some(UsageMode::Sperimentale35B)
        );
        assert_eq!(UsageMode::from_slug("tutte"), None, "tutte è della CLI");
        for mode in UsageMode::all() {
            assert_eq!(UsageMode::from_slug(mode.slug()), Some(mode));
            assert!(!mode.label_it().is_empty());
            assert!(!mode.description_it().is_empty());
        }
        let hw = HardwareProfile::francy_rtx4060();
        assert_eq!(
            mode_plan(&hw, UsageMode::Sperimentale35B).verdict,
            Verdict::SperimentaleLento
        );
    }
}
