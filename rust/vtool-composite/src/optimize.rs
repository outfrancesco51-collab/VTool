//! Ottimizzazione inferenza locale per VTool (modulo originale, licenza MIT).
//!
//! Obiettivo dichiarato: ridurre sprechi (cache expert, precisione mista,
//! contesto, thread, termica, autotune) sull'hardware target di Francy:
//! RTX 4060 Laptop 8 GB VRAM, Intel i7 di 13a generazione (P-core + E-core,
//! AVX2, niente AVX-512), 16 GB RAM, NVMe assunto.
//!
//! Limiti onesti, validi per tutto il modulo:
//! - Ottimizzare riduce gli sprechi, **non crea RAM/VRAM**: un MoE ~35B su
//!   16 GB + 8 GB resta sperimentale e lento anche ottimizzato, perche' gli
//!   expert freddi devono comunque arrivare da RAM/NVMe.
//! - Nessuna velocita' (tok/s) e nessuna accuratezza numerica vengono
//!   promesse o inventate: la qualita' e' solo qualitativa
//!   (alta / media / sperimentale) e va misurata con bench propri.
//! - Motori esterni (llama.cpp e simili, licenza MIT) sono solo *citati*
//!   nei comandi/flag generati: qui non c'e' codice copiato da loro e i nomi
//!   dei flag vanno verificati nella versione del motore installata.
//! - Le trace del router generate qui sono **sintetiche** (struttura
//!   dichiarata: hot set per dominio, co-occorrenza a coppie, drift lento):
//!   servono a confrontare policy a parita' di condizioni, non a prevedere
//!   l'hit-rate di un modello reale multi-layer.
//!
//! Modulo puro `std`, nessuna dipendenza dal resto del crate: il wiring in
//! `lib.rs`/CLI e' compito del coordinatore.

use std::collections::HashMap;

/// Descrizione dell'hardware target per cui sono tarati i preset.
pub const HARDWARE_TARGET_IT: &str =
    "RTX 4060 Laptop 8 GB VRAM, i7-13 (P-core+E-core, AVX2, no AVX-512), 16 GB RAM, NVMe assunto";

/// Assunzione dichiarata per il preset: VRAM residua per la cache expert
/// dopo pesi non-expert, KV cache e buffer di compute.
pub const ASSUMED_VRAM_RESIDUAL_GB: f64 = 2.0;
/// Assunzione dichiarata per il preset: dimensione di una "fetta" expert
/// (un expert di un layer) alla quantizzazione di lavoro. Il valore reale
/// dipende dal modello: va sostituito con quello misurato dal file GGUF.
pub const ASSUMED_EXPERT_SLICE_MB: f64 = 64.0;

// ===========================================================================
// 1) Expert cache policy (MoE): trace sintetica + simulazione LRU/LFU/predittiva
// ===========================================================================

/// Dominio di lavoro: cambia quale sottoinsieme di expert e' "caldo".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    Coding,
    Compositing,
    Chat,
}

impl Domain {
    pub fn label_it(self) -> &'static str {
        match self {
            Domain::Coding => "coding",
            Domain::Compositing => "compositing",
            Domain::Chat => "chat",
        }
    }

    /// Offset (frazione del pool) da cui parte l'hot set del dominio.
    /// E' il *prior di dominio*: in un sistema reale verrebbe da profiling
    /// di sessioni precedenti, qui e' dichiarato e debole di proposito.
    fn hot_offset_fraction(self) -> f64 {
        match self {
            Domain::Coding => 0.0,
            Domain::Compositing => 1.0 / 3.0,
            Domain::Chat => 2.0 / 3.0,
        }
    }
}

/// Trace di routing: per ogni step, gli expert richiesti (id globali:
/// `layer * experts_per_layer + expert_nel_layer`).
#[derive(Debug, Clone, PartialEq)]
pub struct RouterTrace {
    pub layers: u32,
    pub experts_per_layer: u32,
    pub top_k: u32,
    pub domain: Domain,
    /// `true` se generata da [`generate_trace`]: struttura sintetica
    /// dichiarata, non una trace registrata da un modello reale.
    pub synthetic: bool,
    pub steps: Vec<Vec<u32>>,
}

impl RouterTrace {
    pub fn total_experts(&self) -> usize {
        let declared = (self.layers as usize).saturating_mul(self.experts_per_layer as usize);
        let max_id = self
            .steps
            .iter()
            .flat_map(|s| s.iter())
            .max()
            .map(|m| *m as usize + 1)
            .unwrap_or(0);
        declared.max(max_id)
    }

    pub fn total_accesses(&self) -> usize {
        self.steps.iter().map(|s| s.len()).sum()
    }
}

/// PRNG deterministico (xorshift64*): stessa seed, stessa trace, sempre.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniforme in [0, 1).
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn below(&mut self, n: u32) -> u32 {
        if n == 0 {
            0
        } else {
            (self.next_u64() % n as u64) as u32
        }
    }
}

/// Inizio e lunghezza dell'hot set dichiarato per un dominio su un pool di
/// `experts` expert (un quarto del pool, minimo 4).
fn domain_hot_range(domain: Domain, experts: u32) -> (u32, u32) {
    let hot_len = (experts / 4).max(4).min(experts.max(1));
    let start = ((experts as f64) * domain.hot_offset_fraction()) as u32 % experts.max(1);
    (start, hot_len)
}

/// Genera una trace sintetica a un layer con struttura realistica dichiarata:
///
/// - **hot set per dominio**: un quarto del pool, posizione diversa per
///   coding/compositing/chat, con frequenza interna a scalare (Zipf-like:
///   il rango 0 e' molto piu' frequente dell'ultimo rango caldo);
/// - **co-occorrenza**: gli expert caldi sono in coppie `(2i, 2i+1)`; quando
///   uno viene scelto, il partner entra nello stesso step con probabilita'
///   0.65 (e' il segnale che una policy predittiva puo' imparare dal passato);
/// - **drift lento**: l'hot set scivola di 1 expert ogni `steps/8` step,
///   come quando l'utente cambia argomento/file dentro lo stesso dominio;
/// - il resto: anello "warm" adiacente all'hot set e coda fredda uniforme.
pub fn generate_trace(
    seed: u64,
    steps: usize,
    experts: u32,
    top_k: u32,
    domain: Domain,
) -> RouterTrace {
    generate_trace_layers(seed, steps, 1, experts, top_k, domain)
}

/// Come [`generate_trace`], ma con piu' layer: ogni step contiene
/// `layers * top_k` id (semplificazione dichiarata: stesso prior di dominio
/// per layer, seed diversa per layer). Attenzione: con molti layer il pool
/// totale cresce e gli slot cache vanno rapportati a `layers * experts`.
pub fn generate_trace_layers(
    seed: u64,
    steps: usize,
    layers: u32,
    experts_per_layer: u32,
    top_k: u32,
    domain: Domain,
) -> RouterTrace {
    let layers = layers.max(1);
    let experts = experts_per_layer.max(4);
    let top_k = top_k.max(1).min(experts);
    let mut merged: Vec<Vec<u32>> = vec![Vec::new(); steps];
    for layer in 0..layers {
        let layer_steps = generate_single_layer(
            seed ^ (layer as u64).wrapping_mul(0xA076_1D64_78BD_642F),
            steps,
            experts,
            top_k,
            domain,
        );
        for (dst, src) in merged.iter_mut().zip(layer_steps.iter()) {
            dst.extend(src.iter().map(|e| layer * experts + e));
        }
    }
    RouterTrace {
        layers,
        experts_per_layer: experts,
        top_k,
        domain,
        synthetic: true,
        steps: merged,
    }
}

fn generate_single_layer(
    seed: u64,
    steps: usize,
    experts: u32,
    top_k: u32,
    domain: Domain,
) -> Vec<Vec<u32>> {
    let mut rng = Rng::new(seed);
    let (hot_start, hot_len) = domain_hot_range(domain, experts);
    let warm_len = hot_len; // anello warm subito dopo l'hot set
    let drift_period = (steps / 8).max(1);
    let mut out = Vec::with_capacity(steps);
    for step_idx in 0..steps {
        let drift = (step_idx / drift_period) as u32;
        let mut picks: Vec<u32> = Vec::with_capacity(top_k as usize);
        let mut guard = 0u32;
        while (picks.len() as u32) < top_k {
            guard += 1;
            if guard > 10_000 {
                break; // pool minuscolo: evita loop infiniti, step piu' corto
            }
            let roll = rng.next_f64();
            if roll < 0.78 {
                // Hot: rango geometrico (frequenze scalari dentro l'hot set).
                let mut rank = 0u32;
                while rank + 1 < hot_len && rng.next_f64() < 0.88 {
                    rank += 1;
                }
                let expert = (hot_start + drift + rank) % experts;
                if !picks.contains(&expert) {
                    picks.push(expert);
                    // Co-occorrenza: il partner di coppia tende a seguire.
                    let partner_rank = rank ^ 1;
                    if partner_rank < hot_len
                        && (picks.len() as u32) < top_k
                        && rng.next_f64() < 0.65
                    {
                        let partner = (hot_start + drift + partner_rank) % experts;
                        if !picks.contains(&partner) {
                            picks.push(partner);
                        }
                    }
                }
            } else if roll < 0.92 {
                // Warm: anello adiacente all'hot set (con lo stesso drift).
                let expert = (hot_start + drift + hot_len + rng.below(warm_len)) % experts;
                if !picks.contains(&expert) {
                    picks.push(expert);
                }
            } else {
                // Freddo: uniforme su tutto il pool (rumore di routing).
                let expert = rng.below(experts);
                if !picks.contains(&expert) {
                    picks.push(expert);
                }
            }
        }
        out.push(picks);
    }
    out
}

/// Policy di sostituzione della cache expert.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CachePolicy {
    /// Least Recently Used: semplice, ma con working set poco piu' grande
    /// della cache tende a sfrattare proprio cio' che sta per servire.
    Lru,
    /// Least Frequently Used con aging (i conteggi si dimezzano
    /// periodicamente, cosi' un hot set vecchio non blocca la cache).
    LfuAging,
    /// Policy predittiva VTool (originale): punteggio =
    /// frequenza recente con decay esponenziale
    /// + bonus di co-occorrenza con gli expert dello step corrente
    ///   (probabilita' condizionata stimata **solo dal passato**)
    /// + prior debole di dominio.
    /// Include anche ammissione selettiva (stile TinyLFU): un expert freddo
    /// visto una volta non sfratta un residente con punteggio molto piu'
    /// alto; la sua frequenza storica cresce comunque a ogni accesso, quindi
    /// se diventa caldo viene ammesso dopo pochi accessi.
    PredictiveVTool,
}

impl CachePolicy {
    pub fn label_it(self) -> &'static str {
        match self {
            CachePolicy::Lru => "LRU",
            CachePolicy::LfuAging => "LFU con aging",
            CachePolicy::PredictiveVTool => "predittiva VTool",
        }
    }
}

/// Esito di una simulazione di cache su una trace.
#[derive(Debug, Clone, PartialEq)]
pub struct CacheStats {
    pub policy: CachePolicy,
    pub slots: usize,
    pub accesses: u64,
    pub hits: u64,
    pub misses: u64,
    /// hits / accesses (0 se nessun accesso o nessuno slot).
    pub hit_rate: f64,
    /// Stima byte trasferiti da RAM/NVMe: `misses * expert_bytes`.
    /// E' una stima di traffico, non una misura di banda o di tempo.
    pub bytes_transferred_est: u64,
    pub evictions: u64,
    /// Miss in cui la policy predittiva ha scelto di non ammettere
    /// l'expert in cache (per LRU/LFU e' sempre 0).
    pub bypassed: u64,
}

/// Decay per step della frequenza recente (emivita ~138 step).
const FREQ_DECAY_PER_STEP: f64 = 0.995;
/// Peso del bonus di co-occorrenza (probabilita' condizionata 0..1 per
/// expert di contesto) rispetto alla frequenza decayed (scala ~0..60 per
/// un expert molto caldo).
const COOC_WEIGHT: f64 = 25.0;
/// Prior debole di dominio: bonus se l'expert e' nell'hot set dichiarato
/// del dominio, meta' bonus nell'anello warm. Volutamente piccolo rispetto
/// alla frequenza osservata: il prior aiuta a freddo, poi comanda la storia.
const DOMAIN_PRIOR_HOT: f64 = 2.0;
const DOMAIN_PRIOR_WARM: f64 = 0.5;
/// Protezione degli expert gia' usati nello step corrente: sfrattarli
/// subito e' quasi sempre un errore (LRU li protegge implicitamente).
const CURRENT_STEP_PROTECTION: f64 = 50.0;
/// Ammissione: l'entrante deve valere almeno questa frazione della vittima.
const ADMISSION_RATIO: f64 = 0.85;

/// Simula una policy di cache expert su una trace. Funzione pura e
/// deterministica: la policy predittiva usa solo storia passata (la
/// co-occorrenza si aggiorna a fine step, mai con lo step in corso).
pub fn simulate_cache(
    trace: &RouterTrace,
    policy: CachePolicy,
    cache_slots: usize,
    expert_bytes: u64,
) -> CacheStats {
    let total = trace.total_experts().max(1);
    let mut cache: Vec<u32> = Vec::with_capacity(cache_slots.min(total));
    let mut last_used_tick: Vec<u64> = vec![0; total];
    let mut lfu_count: Vec<u64> = vec![0; total];
    let mut decayed_freq: Vec<f64> = vec![0.0; total];
    let mut decayed_at_step: Vec<usize> = vec![0; total];
    // Co-occorrenza appresa dal passato: coppie ordinate (min, max) e
    // presenze per expert (per la probabilita' condizionata).
    let mut cooc: HashMap<(u32, u32), u32> = HashMap::new();
    let mut step_presence: Vec<u64> = vec![0; total];

    let mut tick: u64 = 0;
    let mut accesses: u64 = 0;
    let mut hits: u64 = 0;
    let mut misses: u64 = 0;
    let mut evictions: u64 = 0;
    let mut bypassed: u64 = 0;

    let effective_freq = |decayed_freq: &[f64], decayed_at_step: &[usize], e: u32, step: usize| {
        let age = step.saturating_sub(decayed_at_step[e as usize]) as i32;
        decayed_freq[e as usize] * FREQ_DECAY_PER_STEP.powi(age)
    };

    // Punteggio predittivo di un expert dato il contesto dello step corrente
    // (expert gia' processati in questo step + eventuale entrante).
    let predictive_score = |e: u32,
                            step: usize,
                            context: &[u32],
                            decayed_freq: &[f64],
                            decayed_at_step: &[usize],
                            cooc: &HashMap<(u32, u32), u32>,
                            step_presence: &[u64]|
     -> f64 {
        let mut score = effective_freq(decayed_freq, decayed_at_step, e, step);
        for &y in context {
            if y == e {
                score += CURRENT_STEP_PROTECTION;
                continue;
            }
            let key = if e < y { (e, y) } else { (y, e) };
            let together = *cooc.get(&key).unwrap_or(&0) as f64;
            let presence_y = step_presence[y as usize].max(1) as f64;
            score += COOC_WEIGHT * (together / presence_y).min(1.0);
        }
        score + domain_prior(trace, e)
    };

    for (step_idx, step) in trace.steps.iter().enumerate() {
        let mut processed: Vec<u32> = Vec::with_capacity(step.len());
        for &expert in step {
            tick += 1;
            accesses += 1;
            let e = expert as usize;
            if cache.contains(&expert) {
                hits += 1;
            } else {
                misses += 1;
                if cache_slots == 0 {
                    bypassed += 1;
                } else if cache.len() < cache_slots {
                    cache.push(expert);
                } else {
                    // Scegli la vittima secondo la policy.
                    let victim_pos = match policy {
                        CachePolicy::Lru => cache
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, &c)| last_used_tick[c as usize])
                            .map(|(i, _)| i)
                            .unwrap_or(0),
                        CachePolicy::LfuAging => cache
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, &c)| (lfu_count[c as usize], last_used_tick[c as usize]))
                            .map(|(i, _)| i)
                            .unwrap_or(0),
                        CachePolicy::PredictiveVTool => {
                            // Contesto: gia' processati in questo step +
                            // l'entrante (il suo partner residente va
                            // protetto: sta per servire in questo stesso step).
                            let mut context = processed.clone();
                            context.push(expert);
                            cache
                                .iter()
                                .enumerate()
                                .min_by(|(_, &a), (_, &b)| {
                                    let sa = predictive_score(
                                        a,
                                        step_idx,
                                        &context,
                                        &decayed_freq,
                                        &decayed_at_step,
                                        &cooc,
                                        &step_presence,
                                    );
                                    let sb = predictive_score(
                                        b,
                                        step_idx,
                                        &context,
                                        &decayed_freq,
                                        &decayed_at_step,
                                        &cooc,
                                        &step_presence,
                                    );
                                    sa.partial_cmp(&sb).unwrap_or(std::cmp::Ordering::Equal)
                                })
                                .map(|(i, _)| i)
                                .unwrap_or(0)
                        }
                    };
                    let admit = if policy == CachePolicy::PredictiveVTool {
                        let victim = cache[victim_pos];
                        let mut context = processed.clone();
                        context.push(expert);
                        let victim_score = predictive_score(
                            victim,
                            step_idx,
                            &context,
                            &decayed_freq,
                            &decayed_at_step,
                            &cooc,
                            &step_presence,
                        );
                        let incoming_score = predictive_score(
                            expert,
                            step_idx,
                            &processed,
                            &decayed_freq,
                            &decayed_at_step,
                            &cooc,
                            &step_presence,
                        );
                        incoming_score >= victim_score * ADMISSION_RATIO
                    } else {
                        true
                    };
                    if admit {
                        cache[victim_pos] = expert;
                        evictions += 1;
                    } else {
                        bypassed += 1;
                    }
                }
            }
            // Aggiorna la storia (anche per gli expert non ammessi: e' cosi'
            // che un expert che si scalda guadagna l'ammissione).
            last_used_tick[e] = tick;
            lfu_count[e] += 1;
            if policy == CachePolicy::LfuAging && accesses % 512 == 0 {
                for c in lfu_count.iter_mut() {
                    *c /= 2;
                }
            }
            decayed_freq[e] = effective_freq(&decayed_freq, &decayed_at_step, expert, step_idx) + 1.0;
            decayed_at_step[e] = step_idx;
            processed.push(expert);
        }
        // Apprendimento co-occorrenza SOLO a fine step (niente sguardo al
        // futuro: lo step corrente influenza le decisioni dagli step dopo).
        let mut unique: Vec<u32> = Vec::new();
        for &e in step {
            if !unique.contains(&e) {
                unique.push(e);
            }
        }
        for &e in &unique {
            step_presence[e as usize] += 1;
        }
        for i in 0..unique.len() {
            for j in (i + 1)..unique.len() {
                let (a, b) = (unique[i], unique[j]);
                let key = if a < b { (a, b) } else { (b, a) };
                *cooc.entry(key).or_insert(0) += 1;
            }
        }
    }

    CacheStats {
        policy,
        slots: cache_slots,
        accesses,
        hits,
        misses,
        hit_rate: if accesses > 0 {
            hits as f64 / accesses as f64
        } else {
            0.0
        },
        bytes_transferred_est: misses.saturating_mul(expert_bytes),
        evictions,
        bypassed,
    }
}

/// Prior di dominio (debole) per un expert: hot set dichiarato del dominio
/// della trace, calcolato modulo `experts_per_layer`.
fn domain_prior(trace: &RouterTrace, expert: u32) -> f64 {
    let per_layer = trace.experts_per_layer.max(1);
    let local = expert % per_layer;
    let (hot_start, hot_len) = domain_hot_range(trace.domain, per_layer);
    let rel = (local + per_layer - hot_start) % per_layer;
    if rel < hot_len {
        DOMAIN_PRIOR_HOT
    } else if rel < hot_len * 2 {
        DOMAIN_PRIOR_WARM
    } else {
        0.0
    }
}

/// Quanti slot expert stanno nella VRAM residua, data la dimensione di una
/// fetta expert. Ritorna 0 con input non validi (niente slot inventati).
pub fn choose_cache_slots(vram_residual_gb: f64, expert_size_mb: f64) -> usize {
    if !vram_residual_gb.is_finite() || !expert_size_mb.is_finite() {
        return 0;
    }
    if vram_residual_gb <= 0.0 || expert_size_mb <= 0.0 {
        return 0;
    }
    let slots = (vram_residual_gb * 1024.0 / expert_size_mb).floor();
    if slots < 1.0 {
        0
    } else {
        (slots as usize).min(65_536)
    }
}

/// Un punto della curva slot -> hit-rate simulata.
#[derive(Debug, Clone, PartialEq)]
pub struct CacheSizePoint {
    pub slots: usize,
    pub hit_rate: f64,
}

/// Scelta della taglia cache basata su simulazioni a piu' dimensioni.
#[derive(Debug, Clone, PartialEq)]
pub struct CacheSizing {
    /// Slot massimi che stanno nel budget VRAM dichiarato.
    pub max_slots_in_budget: usize,
    /// Slot scelti: la taglia piu' piccola che raggiunge almeno il 95%
    /// dell'hit-rate della taglia massima simulata (risparmia VRAM per KV
    /// e buffer quando la curva si appiattisce).
    pub chosen_slots: usize,
    pub chosen_hit_rate_est: f64,
    pub vram_used_gb_est: f64,
    /// Curva simulata (3-4 taglie). Su trace sintetica: confronto relativo,
    /// non previsione per un modello reale.
    pub simulated: Vec<CacheSizePoint>,
    pub note_it: String,
}

/// Simula 3-4 taglie (25/50/75/100% del budget) e sceglie come descritto in
/// [`CacheSizing::chosen_slots`].
pub fn choose_cache_slots_simulated(
    trace: &RouterTrace,
    policy: CachePolicy,
    vram_residual_gb: f64,
    expert_size_mb: f64,
    expert_bytes: u64,
) -> CacheSizing {
    let max_slots = choose_cache_slots(vram_residual_gb, expert_size_mb);
    if max_slots == 0 {
        return CacheSizing {
            max_slots_in_budget: 0,
            chosen_slots: 0,
            chosen_hit_rate_est: 0.0,
            vram_used_gb_est: 0.0,
            simulated: Vec::new(),
            note_it: "VRAM residua o dimensione expert non valide: nessuno slot cache, \
                      ogni expert arriva da RAM/NVMe a ogni uso."
                .to_string(),
        };
    }
    let mut sizes: Vec<usize> = [0.25, 0.5, 0.75, 1.0]
        .iter()
        .map(|f| ((max_slots as f64 * f).ceil() as usize).max(1))
        .collect();
    sizes.sort_unstable();
    sizes.dedup();
    let simulated: Vec<CacheSizePoint> = sizes
        .iter()
        .map(|&slots| CacheSizePoint {
            slots,
            hit_rate: simulate_cache(trace, policy, slots, expert_bytes).hit_rate,
        })
        .collect();
    let best = simulated
        .iter()
        .map(|p| p.hit_rate)
        .fold(0.0_f64, f64::max);
    let chosen = simulated
        .iter()
        .find(|p| p.hit_rate >= 0.95 * best)
        .cloned()
        .unwrap_or_else(|| simulated.last().cloned().unwrap());
    CacheSizing {
        max_slots_in_budget: max_slots,
        chosen_slots: chosen.slots,
        chosen_hit_rate_est: chosen.hit_rate,
        vram_used_gb_est: chosen.slots as f64 * expert_size_mb / 1024.0,
        simulated,
        note_it: "Curva da trace sintetica dichiarata: utile per scegliere la taglia \
                  relativa, non e' l'hit-rate promesso su un modello reale. \
                  Ricontrollare con una trace registrata dal router vero."
            .to_string(),
    }
}

/// Hit-rate stimato per una taglia intermedia, interpolando linearmente la
/// curva simulata (clamp agli estremi fuori intervallo).
pub fn estimate_hit_rate_interpolated(points: &[CacheSizePoint], slots: usize) -> f64 {
    if points.is_empty() {
        return 0.0;
    }
    if slots <= points[0].slots {
        return points[0].hit_rate;
    }
    for pair in points.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        if slots <= b.slots {
            if b.slots == a.slots {
                return b.hit_rate;
            }
            let t = (slots - a.slots) as f64 / (b.slots - a.slots) as f64;
            return a.hit_rate + t * (b.hit_rate - a.hit_rate);
        }
    }
    points[points.len() - 1].hit_rate
}

// ===========================================================================
// 2) Precisione mista per tier
// ===========================================================================

/// Riga del piano di precisione mista.
#[derive(Debug, Clone, PartialEq)]
pub struct TierQuantRow {
    pub componente: String,
    /// "protetto" / "hot" / "cold" / "kv" / "base".
    pub tier: String,
    pub quant: String,
    /// Solo qualitativa: "alta", "media", "sperimentale". Nessun numero
    /// di accuratezza inventato.
    pub qualita_qualitativa: String,
    pub nota: String,
}

/// Piano di quantizzazione per componente.
#[derive(Debug, Clone, PartialEq)]
pub struct MixedPrecisionPlan {
    pub model_kind_moe: bool,
    pub base_quant: String,
    pub ctx: u32,
    pub rows: Vec<TierQuantRow>,
    pub notes: Vec<String>,
}

/// Rango grossolano di una quantizzazione (solo per confrontare "base o
/// superiore", non e' una misura di qualita').
fn quant_rank(quant: &str) -> i32 {
    let q = quant.to_ascii_uppercase();
    if q.contains("Q8") || q.contains("F16") || q.contains("BF16") {
        80
    } else if q.contains("Q6") {
        60
    } else if q.contains("Q5") {
        50
    } else if q.contains("Q4") {
        40
    } else if q.contains("IQ3") || q.contains("Q3") {
        32
    } else if q.contains("IQ2") {
        18
    } else if q.contains("Q2") {
        20
    } else {
        40
    }
}

/// Piano di precisione mista: componenti sensibili e piccoli protetti a
/// Q8_0/Q6_K, expert caldi alla quantizzazione base o superiore, expert
/// freddi molto compressi, KV cache in base al contesto.
///
/// Nota onesta inclusa nel piano: serve un GGUF mixed-quant *preparato*
/// (tipo per-tensore) o un motore che supporti override per componente.
/// Non e' un flag magico applicabile a un file Q2 unico gia' quantizzato:
/// da un file gia' compresso non si recupera la precisione persa.
pub fn mixed_precision_plan(model_kind_moe: bool, base_quant: &str, ctx: u32) -> MixedPrecisionPlan {
    let base = if base_quant.trim().is_empty() {
        "Q4_K_M".to_string()
    } else {
        base_quant.trim().to_ascii_uppercase()
    };
    let kv_quant = if ctx <= 16_384 { "q8_0" } else { "q4_0" };
    let mut rows = vec![
        TierQuantRow {
            componente: "embedding (token_embd)".to_string(),
            tier: "protetto".to_string(),
            quant: "Q8_0".to_string(),
            qualita_qualitativa: "alta".to_string(),
            nota: "Piccolo rispetto al totale, sensibile: non comprimerlo forte.".to_string(),
        },
        TierQuantRow {
            componente: "output / lm_head".to_string(),
            tier: "protetto".to_string(),
            quant: "Q8_0".to_string(),
            qualita_qualitativa: "alta".to_string(),
            nota: "Decide i logit finali: errori qui si vedono subito nel testo.".to_string(),
        },
        TierQuantRow {
            componente: "attention (Q/K/V/O)".to_string(),
            tier: "protetto".to_string(),
            quant: "Q8_0".to_string(),
            qualita_qualitativa: "alta".to_string(),
            nota: "Alternativa Q6_K se la VRAM e' stretta; sotto Q6_K la qualita' \
                   qualitativa scende in modo percepibile sui contesti lunghi."
                .to_string(),
        },
    ];
    if model_kind_moe {
        let hot_quant = if quant_rank(&base) >= 40 {
            base.clone()
        } else {
            "Q4_K_M".to_string()
        };
        rows.push(TierQuantRow {
            componente: "router / gate MoE".to_string(),
            tier: "protetto".to_string(),
            quant: "Q8_0".to_string(),
            qualita_qualitativa: "alta".to_string(),
            nota: "Minuscolo ma decide quali expert si attivano: router rumoroso \
                   = expert sbagliati = qualita' e cache entrambe peggiori."
                .to_string(),
        });
        rows.push(TierQuantRow {
            componente: "shared expert (sempre attivo)".to_string(),
            tier: "protetto".to_string(),
            quant: "Q6_K".to_string(),
            qualita_qualitativa: "alta".to_string(),
            nota: "Lavora a ogni token: merita piu' bit degli expert routed.".to_string(),
        });
        rows.push(TierQuantRow {
            componente: "expert hot (frequenti nel dominio)".to_string(),
            tier: "hot".to_string(),
            quant: hot_quant,
            qualita_qualitativa: "media".to_string(),
            nota: "Quantizzazione base o superiore (Q4_K_M, o Q3_K_M se la VRAM \
                   residua non basta per la cache): sono quelli che restano in \
                   cache e fanno la maggior parte del lavoro."
                .to_string(),
        });
        rows.push(TierQuantRow {
            componente: "expert cold (rari)".to_string(),
            tier: "cold".to_string(),
            quant: "IQ2_XXS".to_string(),
            qualita_qualitativa: "sperimentale".to_string(),
            nota: "Compressione estrema accettabile solo perche' raramente attivi; \
                   alternativa Q2_K se file/motore non supportano IQ2_XXS. Se un \
                   expert cold diventa frequente (cambio dominio), la qualita' \
                   ne risente: riclassificare gli hot con profiling reale."
                .to_string(),
        });
    } else {
        rows.push(TierQuantRow {
            componente: "FFN gate/up/down (modello dense)".to_string(),
            tier: "base".to_string(),
            quant: base.clone(),
            qualita_qualitativa: "media".to_string(),
            nota: "Modello dense: niente tier hot/cold, la FFN lavora a ogni \
                   token. Down puo' stare un gradino sopra gate/up se c'e' spazio."
                .to_string(),
        });
    }
    rows.push(TierQuantRow {
        componente: "KV cache".to_string(),
        tier: "kv".to_string(),
        quant: kv_quant.to_string(),
        qualita_qualitativa: if kv_quant == "q8_0" { "alta" } else { "media" }.to_string(),
        nota: if kv_quant == "q8_0" {
            "Contesto <= 16384: q8_0 costa poca memoria e protegge la qualita'."
                .to_string()
        } else {
            "Contesto > 16384: q4_0 dimezza la KV rispetto a q8_0; qualita' \
             qualitativa media, da verificare sui propri prompt lunghi (richiamo \
             di dettagli lontani e' il primo a soffrire)."
                .to_string()
        },
    });

    MixedPrecisionPlan {
        model_kind_moe,
        base_quant: base,
        ctx,
        rows,
        notes: vec![
            "Richiede un GGUF mixed-quant preparato (tipo per-tensore, es. ricetta \
             con imatrix) oppure un motore che supporti override di quantizzazione \
             per componente: NON e' un flag applicabile a un file Q2 unico gia' \
             quantizzato, la precisione persa non si recupera a runtime."
                .to_string(),
            "La classificazione hot/cold va da profiling reale sul proprio uso \
             (coding/compositing/chat hanno hot set diversi): una classificazione \
             sbagliata mette a IQ2_XXS expert usati spesso."
                .to_string(),
            "Qualita' solo qualitativa (alta/media/sperimentale): prima dell'uso \
             serio, confrontare con perplexity o task propri, non fidarsi di \
             numeri generici."
                .to_string(),
        ],
    }
}

// ===========================================================================
// 3) Contesto adattivo
// ===========================================================================

/// Piano di contesto: dimensione, KV, cache prompt, compattazione, RAG.
#[derive(Debug, Clone, PartialEq)]
pub struct ContextPlan {
    pub ctx_size: u32,
    /// Finestra scorrevole *target* se il contesto e' grande. Applicabile
    /// solo se l'architettura del modello supporta SWA: altrimenti e' una
    /// policy di compattazione, non una feature del motore.
    pub sliding_window: Option<u32>,
    pub kv_quant: String,
    pub prompt_cache: bool,
    /// Oltre questa soglia di token, riassumere la storia vecchia invece di
    /// lasciar crescere il contesto (il riassunto perde dettaglio: dichiarato).
    pub compaction_threshold_tokens: u32,
    pub rag_chunk_tokens: u32,
    pub flags: Vec<String>,
    pub notes: Vec<String>,
    pub kv_budget_gb_est: f64,
    /// Stima dichiarata per classe di modello (vedi note), non misura.
    pub kv_bytes_per_token_est: u64,
}

/// Budget di contesto da memoria. `mode_label` riconosciute (case-insensitive,
/// basta un contenimento): "35b"/"studio" (MoE grande), "coding"/"code",
/// "compositing"/"render", altrimenti chat dense 7-8B.
///
/// Stime KV/token dichiarate per classe (FP16, poi scalate dalla quant):
/// MoE ~35B con GQA forte ~64 KiB/token; dense 7-8B ~128 KiB/token.
/// Sono assunzioni per dimensionare, da sostituire con i valori reali del
/// modello (layer, KV head, head dim) quando noti.
pub fn context_plan(ram_gb: f64, vram_gb: f64, mode_label: &str) -> ContextPlan {
    let mode = mode_label.to_ascii_lowercase();
    let (class_label, kv_fp16_per_token, ctx_cap, rag_chunk): (&str, u64, u32, u32) =
        if mode.contains("35") || mode.contains("studio") {
            ("MoE ~35B (assunzione)", 64 * 1024, 32_768, 768)
        } else if mode.contains("coding") || mode.contains("code") {
            ("dense 7-8B coding (assunzione)", 128 * 1024, 32_768, 1024)
        } else if mode.contains("compositing") || mode.contains("render") {
            ("dense 7-8B compositing (assunzione)", 128 * 1024, 16_384, 512)
        } else {
            ("dense 7-8B chat (assunzione)", 128 * 1024, 16_384, 768)
        };
    let ram = if ram_gb.is_finite() { ram_gb.max(0.0) } else { 0.0 };
    let vram = if vram_gb.is_finite() { vram_gb.max(0.0) } else { 0.0 };
    // Frazione di memoria riservata alla KV: il resto serve a pesi/expert
    // in streaming, buffer, sistema operativo e (in compositing) il render.
    let kv_budget_gb = if mode.contains("35") || mode.contains("studio") {
        (0.16 * ram + 0.08 * vram).clamp(0.25, 6.0)
    } else {
        (0.10 * ram + 0.15 * vram).clamp(0.25, 6.0)
    };
    let budget_bytes = kv_budget_gb * 1024.0 * 1024.0 * 1024.0;
    let ladder: [u32; 8] = [2048, 4096, 8192, 16_384, 24_576, 32_768, 49_152, 65_536];
    let fit = |bytes_per_token: u64, cap: u32| -> u32 {
        let tokens = (budget_bytes / bytes_per_token as f64) as u64;
        ladder
            .iter()
            .copied()
            .filter(|&c| c <= cap && (c as u64) <= tokens)
            .max()
            .unwrap_or(2048)
    };
    // q8_0 fino a 16384 (qualita'), q4_0 solo se compra davvero contesto.
    let ctx_q8 = fit(kv_fp16_per_token / 2, ctx_cap.min(16_384));
    let ctx_q4 = fit(kv_fp16_per_token / 4, ctx_cap);
    let (ctx_size, kv_quant) = if ctx_q4 > ctx_q8 && ctx_q4 >= 24_576 {
        (ctx_q4, "q4_0")
    } else {
        (ctx_q8, "q8_0")
    };
    let kv_bytes_per_token_est = if kv_quant == "q8_0" {
        kv_fp16_per_token / 2
    } else {
        kv_fp16_per_token / 4
    };
    let sliding_window = if ctx_size > 16_384 { Some(8192) } else { None };
    let compaction_threshold_tokens = (ctx_size as u64 * 70 / 100) as u32;
    let rag_chunk_tokens = rag_chunk.clamp(512, 1024);

    let mut flags = vec![
        format!("--ctx-size {ctx_size}"),
        format!("--cache-type-k {kv_quant}"),
        format!("--cache-type-v {kv_quant}"),
        "--flash-attn on".to_string(),
        "--prompt-cache <file-cache-prompt>".to_string(),
    ];
    let mut notes = vec![
        format!(
            "Classe modello assunta: {class_label}; KV stimata {} KiB/token a {kv_quant} \
             (stima per dimensionare, sostituire con layer/KV-head/head-dim reali). \
             Budget KV riservato: {kv_budget_gb:.2} GB su RAM {ram:.0} GB + VRAM {vram:.0} GB.",
            kv_bytes_per_token_est / 1024
        ),
        "Flag in stile llama.cpp: verificare nomi e valori nella versione del motore \
         installata (--flash-attn puo' volere on/off/auto o 1/0; --prompt-cache e' il \
         nome storico di llama-cli, in llama-server valutare --cache-reuse e la cache \
         prompt integrata). Nessun flag SWA viene generato: --swa-full e simili \
         esistono solo per modelli con sliding-window attention, da verificare nella \
         documentazione della propria build prima di usarli."
            .to_string(),
        format!(
            "Compattazione a {compaction_threshold_tokens} token (70% del contesto): \
             riassumere la storia vecchia in un blocco compatto e ripartire da li'. \
             Il riassunto perde dettaglio: tenere fuori dal riassunto fatti critici \
             (percorsi, decisioni, vincoli) in una nota strutturata."
        ),
        format!(
            "RAG: chunk da {rag_chunk_tokens} token con overlap 10-15% consigliato; \
             chunk piu' grandi migliorano il contesto locale ma consumano budget \
             che poi manca alla conversazione."
        ),
        "Prompt-cache: riusa il prefisso stabile (system prompt, istruzioni progetto) \
         tra una richiesta e l'altra; il file di cache contiene contenuto dei prompt: \
         trattarlo come dato privato, non condividerlo."
            .to_string(),
    ];
    if let Some(window) = sliding_window {
        notes.push(format!(
            "Contesto grande: finestra scorrevole target {window} token SOLO se \
             l'architettura del modello la supporta nativamente; in caso contrario \
             ottenere lo stesso effetto con la compattazione a soglia, senza flag \
             inventati."
        ));
        // Il flag resta fuori da `flags` di proposito (vedi nota sopra):
        // qui si registra solo l'intenzione, non un comando da eseguire.
        flags.push(format!(
            "# sliding-window target {window}: nessun flag generato, verificare supporto modello/motore"
        ));
    }
    if (ctx_size as u64) * kv_bytes_per_token_est > budget_bytes as u64 {
        notes.push(
            "Attenzione: anche il contesto minimo (2048) supera il budget KV stimato \
             con queste assunzioni: rischio OOM/swap, ridurre modello o quant KV."
                .to_string(),
        );
    }

    ContextPlan {
        ctx_size,
        sliding_window,
        kv_quant: kv_quant.to_string(),
        prompt_cache: true,
        compaction_threshold_tokens,
        rag_chunk_tokens,
        flags,
        notes,
        kv_budget_gb_est: kv_budget_gb,
        kv_bytes_per_token_est,
    }
}

// ===========================================================================
// 4) Decodifica speculativa
// ===========================================================================

/// Piano speculativo scelto.
#[derive(Debug, Clone, PartialEq)]
pub enum SpeculativePlan {
    /// Multi-token prediction integrata nel modello (se supportata).
    Mtp,
    /// Modello draft piccolo separato (stessa famiglia/tokenizer).
    DraftModel { path_hint: String, size_gb: f64 },
    /// Speculazione n-gram dal contesto: nessun modello extra.
    NGram,
    /// Nessuna speculazione: spazio insufficiente o non conveniente.
    None,
}

/// Decisione speculativa con flag, comando e fallback dichiarato.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeculativeDecision {
    pub plan: SpeculativePlan,
    pub flags: Vec<String>,
    pub command_hint: String,
    /// Cosa fare se il motore/modello rifiuta il piano scelto.
    pub fallback: String,
    pub notes: Vec<String>,
}

/// Sceglie il piano speculativo in base a supporto MTP e spazio residuo.
/// Nessun guadagno promesso: l'accettazione dei token draft dipende da
/// modello, prompt e temperatura; va misurato con l'autotune (sezione 7).
pub fn speculative_plan(
    model_supports_mtp: bool,
    vram_residual_gb: f64,
    ram_gb: f64,
) -> SpeculativeDecision {
    let vram = if vram_residual_gb.is_finite() {
        vram_residual_gb.max(0.0)
    } else {
        0.0
    };
    let ram = if ram_gb.is_finite() { ram_gb.max(0.0) } else { 0.0 };
    let verify_note = "Nomi flag in stile llama.cpp: le build recenti hanno rinominato \
                       parte delle opzioni speculative (es. --spec-type, --spec-draft-*): \
                       verificare con --help della propria build prima di usarli."
        .to_string();

    if model_supports_mtp {
        let flags = vec!["--spec-type draft-mtp".to_string()];
        return SpeculativeDecision {
            command_hint: format!(
                "llama-cli -m \"<modello-principale.gguf>\" {}",
                flags.join(" ")
            ),
            plan: SpeculativePlan::Mtp,
            flags,
            fallback: "Se il motore rifiuta MTP o il file non contiene le teste MTP: \
                       ripiegare su n-gram (--spec-type ngram-simple) o nessuna \
                       speculazione, senza cambiare modello principale."
                .to_string(),
            notes: vec![
                "MTP dichiarato supportato dal modello: nessun draft separato da \
                 tenere in memoria, ma le teste MTP devono essere presenti nel file."
                    .to_string(),
                verify_note,
            ],
        };
    }
    if vram >= 1.3 {
        let path_hint = "models/draft-1.5b-q4_k_m.gguf".to_string();
        let flags = vec![
            format!("--model-draft \"{path_hint}\""),
            "--draft-max 8".to_string(),
            "--draft-min 1".to_string(),
        ];
        return SpeculativeDecision {
            command_hint: format!(
                "llama-cli -m \"<modello-principale.gguf>\" {}",
                flags.join(" ")
            ),
            plan: SpeculativePlan::DraftModel {
                path_hint,
                size_gb: 1.0,
            },
            flags,
            fallback: "Se il draft non carica (tokenizer diverso, OOM): ripiegare su \
                       n-gram o nessuna speculazione."
                .to_string(),
            notes: vec![
                "Draft ~1.5B Q4_K_M: ~1.0 GB stimati con KV e buffer, sta nella VRAM \
                 residua dichiarata. Deve condividere tokenizer/vocabolario e \
                 famiglia col modello principale, altrimenti l'accettazione crolla."
                    .to_string(),
                verify_note,
            ],
        };
    }
    if vram >= 0.7 || (ram >= 14.0 && vram >= 0.25) {
        let path_hint = "models/draft-0.5b-q4_k_m.gguf".to_string();
        let flags = vec![
            format!("--model-draft \"{path_hint}\""),
            "--draft-max 6".to_string(),
            "--draft-min 1".to_string(),
        ];
        return SpeculativeDecision {
            command_hint: format!(
                "llama-cli -m \"<modello-principale.gguf>\" {}",
                flags.join(" ")
            ),
            plan: SpeculativePlan::DraftModel {
                path_hint,
                size_gb: 0.45,
            },
            flags,
            fallback: "Se il draft rallenta (contesa di banda RAM con lo streaming \
                       expert) o non carica: ripiegare su n-gram o nessuna speculazione."
                .to_string(),
            notes: vec![
                "Draft ~0.5B Q4_K_M: ~0.45 GB stimati. Con poca VRAM residua puo' \
                 finire parzialmente su CPU/RAM e contendere banda allo streaming \
                 degli expert: tenere solo se il bench dimostra un guadagno."
                    .to_string(),
                verify_note,
            ],
        };
    }
    if ram >= 8.0 {
        let flags = vec!["--spec-type ngram-simple".to_string()];
        return SpeculativeDecision {
            command_hint: format!(
                "llama-cli -m \"<modello-principale.gguf>\" {}",
                flags.join(" ")
            ),
            plan: SpeculativePlan::NGram,
            flags,
            fallback: "Se il motore non supporta la speculazione n-gram: nessuna \
                       speculazione, il modello principale non cambia."
                .to_string(),
            notes: vec![
                "Niente spazio per un draft: n-gram dal contesto non costa memoria \
                 extra; aiuta soprattutto su testo ripetitivo/codice con pattern \
                 ricorrenti, poco su testo libero."
                    .to_string(),
                verify_note,
            ],
        };
    }
    SpeculativeDecision {
        plan: SpeculativePlan::None,
        flags: Vec::new(),
        command_hint: "llama-cli -m \"<modello-principale.gguf>\"".to_string(),
        fallback: "Nessun fallback necessario: e' gia' il piano base.".to_string(),
        notes: vec![
            "Spazio insufficiente per draft e RAM sotto 8 GB: nessuna speculazione, \
             meglio spendere la memoria in cache expert e KV."
                .to_string(),
        ],
    }
}

// ===========================================================================
// 5) CPU ibrida i7-13 + 6) profili di potenza e governatore termico
// ===========================================================================

/// Profilo di potenza/termica.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowerProfile {
    Silenzioso,
    Bilanciato,
    Studio35B,
}

impl PowerProfile {
    pub fn label_it(self) -> &'static str {
        match self {
            PowerProfile::Silenzioso => "Silenzioso",
            PowerProfile::Bilanciato => "Bilanciato",
            PowerProfile::Studio35B => "Studio 35B",
        }
    }

    pub fn targets(self) -> PowerTargets {
        match self {
            PowerProfile::Silenzioso => PowerTargets {
                cpu_util_max_pct: 55.0,
                gpu_util_max_pct: 60.0,
                ctx_cap: 8192,
                threads_cap: 4,
                expert_cache_fraction: 0.35,
                pause_background_render_during_inference: false,
                pause_inference_during_render: true,
            },
            PowerProfile::Bilanciato => PowerTargets {
                cpu_util_max_pct: 75.0,
                gpu_util_max_pct: 85.0,
                ctx_cap: 16_384,
                threads_cap: 5,
                expert_cache_fraction: 0.60,
                pause_background_render_during_inference: true,
                pause_inference_during_render: false,
            },
            PowerProfile::Studio35B => PowerTargets {
                cpu_util_max_pct: 90.0,
                gpu_util_max_pct: 95.0,
                ctx_cap: 32_768,
                threads_cap: 6,
                expert_cache_fraction: 0.85,
                pause_background_render_during_inference: true,
                pause_inference_during_render: false,
            },
        }
    }
}

/// Target di un profilo di potenza.
#[derive(Debug, Clone, PartialEq)]
pub struct PowerTargets {
    pub cpu_util_max_pct: f64,
    pub gpu_util_max_pct: f64,
    pub ctx_cap: u32,
    pub threads_cap: u32,
    /// Frazione della VRAM residua dedicabile alla cache expert.
    pub expert_cache_fraction: f64,
    pub pause_background_render_during_inference: bool,
    pub pause_inference_during_render: bool,
}

/// Piano CPU per l'i7-13 ibrido. Assunzione dichiarata: variante laptop
/// tipo 6 P-core + 8 E-core (es. i7-13700H/13650HX); esistono varianti
/// 2P+8E (serie U): verificare il modello esatto e riscalare i thread.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuPlan {
    pub profile: PowerProfile,
    /// Thread di compute sui P-core (cap anti-termica: mai tutti i thread
    /// logici con Hyper-Threading, su laptop il throttling annulla il guadagno).
    pub compute_threads: u32,
    /// Thread E-core per IO/prefetch expert (policy dichiarata, vedi note).
    pub io_threads: u32,
    pub batch: u32,
    pub ubatch: u32,
    pub flash_attn: bool,
    pub mmap: bool,
    pub readahead_policy: String,
    /// Solo *opzionale*, mai attivo di default (vedi avvisi nelle note).
    pub hugepages_optional: bool,
    /// Solo *opzionale*, mai attivo di default (vedi avvisi nelle note).
    pub mlock_optional: bool,
    pub flags: Vec<String>,
    pub notes: Vec<String>,
}

pub fn cpu_plan(profile: PowerProfile) -> CpuPlan {
    let (compute_threads, io_threads, batch, ubatch) = match profile {
        PowerProfile::Silenzioso => (4, 2, 512, 128),
        PowerProfile::Bilanciato => (5, 3, 1024, 256),
        PowerProfile::Studio35B => (6, 4, 2048, 512),
    };
    let readahead_policy = match profile {
        PowerProfile::Silenzioso => {
            "prefetch conservativo: solo expert previsti con alta confidenza dal \
             router, niente readahead aggressivo (rumore e batteria prima di tutto)"
        }
        PowerProfile::Bilanciato => {
            "double-buffer: gli E-core pre-caricano gli expert previsti per lo step \
             successivo mentre P-core/GPU calcolano lo step corrente; readahead \
             sequenziale NVMe per gli expert freddi"
        }
        PowerProfile::Studio35B => {
            "double-buffer aggressivo: E-core dedicati a prefetch/streaming expert \
             (partner di co-occorrenza e hot set previsto), readahead NVMe ampio; \
             su batteria il governatore lo riduce comunque"
        }
    }
    .to_string();
    CpuPlan {
        profile,
        compute_threads,
        io_threads,
        batch,
        ubatch,
        flash_attn: true,
        mmap: true,
        readahead_policy,
        hugepages_optional: true,
        mlock_optional: true,
        flags: vec![
            format!("--threads {compute_threads}"),
            format!("--threads-batch {compute_threads}"),
            format!("--batch-size {batch}"),
            format!("--ubatch-size {ubatch}"),
            "--flash-attn on".to_string(),
            "--mmap".to_string(),
        ],
        notes: vec![
            "Assunzione CPU: i7-13 laptop tipo 6 P-core + 8 E-core, AVX2 (niente \
             AVX-512 su questa generazione laptop: build del motore con AVX2/AVX-VNNI \
             se disponibili). Verificare il modello esatto: le varianti serie U \
             hanno 2 P-core e questi numeri vanno riscalati."
                .to_string(),
            format!(
                "Compute sui P-core con cap a {compute_threads} thread (anti-termica: \
                 oltre, su laptop il throttling di solito annulla il guadagno); \
                 {io_threads} E-core riservati a IO/prefetch. La separazione P/E e il \
                 prefetch expert sono una policy dichiarata: llama.cpp standard non \
                 li espone come flag, servono affinity del sistema operativo e/o un \
                 motore/fork che supporti lo streaming expert; senza, restano solo \
                 --threads/--threads-batch."
            ),
            format!(
                "batch {batch} / ubatch {ubatch}: ubatch grande accelera il prompt \
                 processing ma ingrandisce i buffer di compute (VRAM/RAM): se compare \
                 OOM nei buffer, dimezzare ubatch prima di toccare il contesto."
            ),
            "mmap attivo: il file modello resta mappato e il sistema operativo pagina \
             gli expert freddi da NVMe su richiesta; su NVMe lento o disco quasi \
             pieno il vantaggio cala. --mmap e' il default in molte build \
             (--no-mmap per disattivarlo): verificare nella propria versione."
                .to_string(),
            "Hugepages e mlock SOLO opzionali e mai di default: mlock blocca RAM \
             impedendo al sistema di paginare (su 16 GB puo' causare OOM di altre \
             app, render incluso); hugepages su Windows richiede privilegi e \
             configurazione di sistema. Valutarli solo con misure alla mano."
                .to_string(),
            "Flash-attention attiva: riduce memoria e traffico dell'attenzione; se \
             una build/modello specifico da' risultati strani, e' la prima cosa da \
             disattivare per confronto."
                .to_string(),
        ],
    }
}

/// Stato termico/carico osservato (da sensori o stime del chiamante).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThermalState {
    pub cpu_temp_c: f64,
    pub gpu_temp_c: f64,
    pub cpu_util_pct: f64,
    pub gpu_util_pct: f64,
    pub on_battery: bool,
    pub background_render_active: bool,
}

impl Default for ThermalState {
    fn default() -> Self {
        ThermalState {
            cpu_temp_c: 60.0,
            gpu_temp_c: 55.0,
            cpu_util_pct: 30.0,
            gpu_util_pct: 30.0,
            on_battery: false,
            background_render_active: false,
        }
    }
}

/// Azione decisa dal governatore. Per `RiduciCacheExpert(f)` il valore e'
/// la *nuova frazione* target della VRAM residua per la cache (0..1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GovernorAction {
    Mantieni,
    RiduciThread(u32),
    RiduciContesto(u32),
    RiduciCacheExpert(f64),
    SospendiRenderBackground,
    SospendiInferenza,
    AvvisaCaricatore,
}

impl GovernorAction {
    pub fn label_it(self) -> String {
        match self {
            GovernorAction::Mantieni => "mantieni configurazione".to_string(),
            GovernorAction::RiduciThread(n) => format!("riduci thread compute a {n}"),
            GovernorAction::RiduciContesto(n) => format!("riduci contesto a {n} token"),
            GovernorAction::RiduciCacheExpert(f) => {
                format!("riduci cache expert a frazione {f:.2} della VRAM residua")
            }
            GovernorAction::SospendiRenderBackground => {
                "sospendi il render in background durante l'inferenza".to_string()
            }
            GovernorAction::SospendiInferenza => {
                "sospendi l'inferenza finche' il render non finisce".to_string()
            }
            GovernorAction::AvvisaCaricatore => {
                "avvisa: collega il caricatore, su batteria il profilo viene ridotto"
                    .to_string()
            }
        }
    }
}

/// Aggiunge un'azione deduplicando: per le riduzioni tiene il valore piu'
/// restrittivo (thread/contesto/cache minimi).
fn push_action(actions: &mut Vec<GovernorAction>, action: GovernorAction) {
    match action {
        GovernorAction::RiduciThread(n) => {
            if let Some(existing) = actions.iter_mut().find_map(|a| match a {
                GovernorAction::RiduciThread(v) => Some(v),
                _ => None,
            }) {
                *existing = (*existing).min(n);
            } else {
                actions.push(action);
            }
        }
        GovernorAction::RiduciContesto(n) => {
            if let Some(existing) = actions.iter_mut().find_map(|a| match a {
                GovernorAction::RiduciContesto(v) => Some(v),
                _ => None,
            }) {
                *existing = (*existing).min(n);
            } else {
                actions.push(action);
            }
        }
        GovernorAction::RiduciCacheExpert(f) => {
            if let Some(existing) = actions.iter_mut().find_map(|a| match a {
                GovernorAction::RiduciCacheExpert(v) => Some(v),
                _ => None,
            }) {
                *existing = existing.min(f);
            } else {
                actions.push(action);
            }
        }
        other => {
            if !actions.contains(&other) {
                actions.push(other);
            }
        }
    }
}

/// Governatore potenza/termica: funzione pura e deterministica.
///
/// Regole (in ordine):
/// - batteria: avvisa caricatore + riduci thread e contesto;
/// - GPU >= 87 C o CPU >= 95 C: riduci thread, contesto e cache expert;
/// - GPU >= 82 C o CPU >= 90 C: riduci thread di 1;
/// - render in background con profilo Studio35B/Bilanciato: sospendi il
///   render (l'inferenza ha priorita'); con Silenzioso e carico sopra
///   target: sospendi l'inferenza (il render/quiet ha priorita');
/// - Silenzioso con utilizzo molto sopra target: riduci thread e cache;
/// - altrimenti: `Mantieni`.
pub fn governor_decide(profile: PowerProfile, state: &ThermalState) -> Vec<GovernorAction> {
    let targets = profile.targets();
    let mut actions: Vec<GovernorAction> = Vec::new();

    if state.on_battery {
        push_action(&mut actions, GovernorAction::AvvisaCaricatore);
        push_action(
            &mut actions,
            GovernorAction::RiduciThread((targets.threads_cap / 2).max(2)),
        );
        push_action(
            &mut actions,
            GovernorAction::RiduciContesto(targets.ctx_cap.min(8192)),
        );
    }

    if state.gpu_temp_c >= 87.0 || state.cpu_temp_c >= 95.0 {
        push_action(
            &mut actions,
            GovernorAction::RiduciThread(targets.threads_cap.saturating_sub(2).max(2)),
        );
        push_action(
            &mut actions,
            GovernorAction::RiduciContesto((targets.ctx_cap / 2).max(2048)),
        );
        push_action(
            &mut actions,
            GovernorAction::RiduciCacheExpert(targets.expert_cache_fraction * 0.5),
        );
    } else if state.gpu_temp_c >= 82.0 || state.cpu_temp_c >= 90.0 {
        push_action(
            &mut actions,
            GovernorAction::RiduciThread(targets.threads_cap.saturating_sub(1).max(2)),
        );
    }

    if state.background_render_active {
        if targets.pause_background_render_during_inference {
            push_action(&mut actions, GovernorAction::SospendiRenderBackground);
        } else if targets.pause_inference_during_render
            && (state.cpu_util_pct > targets.cpu_util_max_pct
                || state.gpu_util_pct > targets.gpu_util_max_pct)
        {
            push_action(&mut actions, GovernorAction::SospendiInferenza);
        }
    }

    if profile == PowerProfile::Silenzioso
        && (state.cpu_util_pct > targets.cpu_util_max_pct + 10.0
            || state.gpu_util_pct > targets.gpu_util_max_pct + 10.0)
    {
        push_action(
            &mut actions,
            GovernorAction::RiduciThread(targets.threads_cap.saturating_sub(1).max(2)),
        );
        push_action(&mut actions, GovernorAction::RiduciCacheExpert(0.25));
    }

    if actions.is_empty() {
        actions.push(GovernorAction::Mantieni);
    }
    actions
}

// ===========================================================================
// 7) Autotune: griglia piccola, comando, scoring, parser bench, best JSON
// ===========================================================================

/// Una configurazione da provare nel bench.
#[derive(Debug, Clone, PartialEq)]
pub struct TuneConfig {
    pub id: String,
    pub quant: String,
    /// Layer MoE con expert tenuti su CPU (`--n-cpu-moe`): da clampare al
    /// numero reale di layer del modello; 0 per modelli dense.
    pub n_cpu_moe: u32,
    pub ctx: u32,
    pub ubatch: u32,
    pub threads: u32,
    pub kv_quant: String,
    /// Layer (non-expert) su GPU: 99 = "tutti quelli che stanno", il motore
    /// decide il massimo reale.
    pub n_gpu_layers: u32,
}

fn push_tune(
    grid: &mut Vec<TuneConfig>,
    quant: &str,
    n_cpu_moe: u32,
    ctx: u32,
    ubatch: u32,
    threads: u32,
    kv_quant: &str,
) {
    let id = format!("cfg-{:02}", grid.len() + 1);
    grid.push(TuneConfig {
        id,
        quant: quant.to_string(),
        n_cpu_moe,
        ctx,
        ubatch,
        threads,
        kv_quant: kv_quant.to_string(),
        n_gpu_layers: 99,
    });
}

/// Griglia di autotune piccola e sensata (max ~12 config, niente esplosione
/// combinatoriale) per il modello target dichiarato in `model_id`:
/// - contiene "35b": MoE ~35B, quant IQ2_XXS/Q2_K, varia n_cpu_moe/ctx/ubatch;
/// - contiene "7b"/"8b"/"3b": dense piccolo, Q4_K_M e vicini, n_cpu_moe 0;
/// - altro: generico Q4_K_M/Q3_K_M (n_cpu_moe > 0 solo se "moe" nel nome).
///
/// Con RAM < 12 GB o VRAM < 6 GB la griglia viene ristretta (ctx <= 8192,
/// thread <= 4): provare config che vanno in swap non insegna nulla.
pub fn autotune_grid(ram_gb: f64, vram_gb: f64, model_id: &str) -> Vec<TuneConfig> {
    let model = model_id.to_ascii_lowercase();
    let is_35b = model.contains("35b") || model.contains("35-b");
    let is_small_dense = ["7b", "8b", "3b", "1.5b", "4b"]
        .iter()
        .any(|s| model.contains(s));
    let is_moe = is_35b || model.contains("moe");
    let mut grid: Vec<TuneConfig> = Vec::new();

    if is_35b {
        // Curata a mano per 16 GB + 8 GB: expert quasi tutti su CPU/RAM,
        // attenzione/shared/KV su GPU. Le varianti con meno n_cpu_moe
        // provano a tenere piu' expert in VRAM: se vanno OOM, il bench le
        // scarta (score fuori budget) ed e' un'informazione utile.
        push_tune(&mut grid, "IQ2_XXS", 40, 8192, 256, 6, "q8_0");
        push_tune(&mut grid, "IQ2_XXS", 32, 8192, 256, 6, "q8_0");
        push_tune(&mut grid, "IQ2_XXS", 32, 16_384, 256, 6, "q4_0");
        push_tune(&mut grid, "IQ2_XXS", 24, 8192, 512, 6, "q8_0");
        push_tune(&mut grid, "Q2_K", 40, 8192, 256, 6, "q8_0");
        push_tune(&mut grid, "Q2_K", 32, 16_384, 512, 4, "q4_0");
        push_tune(&mut grid, "IQ2_XXS", 40, 16_384, 128, 4, "q4_0");
        push_tune(&mut grid, "Q2_K", 40, 4096, 128, 4, "q8_0");
    } else if is_small_dense {
        push_tune(&mut grid, "Q4_K_M", 0, 8192, 256, 6, "q8_0");
        push_tune(&mut grid, "Q4_K_M", 0, 16_384, 256, 6, "q8_0");
        push_tune(&mut grid, "Q4_K_M", 0, 32_768, 512, 6, "q4_0");
        push_tune(&mut grid, "Q5_K_M", 0, 16_384, 256, 4, "q8_0");
        push_tune(&mut grid, "Q4_K_M", 0, 16_384, 128, 4, "q8_0");
        push_tune(&mut grid, "Q3_K_M", 0, 32_768, 256, 6, "q4_0");
        push_tune(&mut grid, "Q4_K_M", 0, 8192, 512, 4, "q8_0");
    } else {
        let cpu_moe_a = if is_moe { 24 } else { 0 };
        let cpu_moe_b = if is_moe { 16 } else { 0 };
        push_tune(&mut grid, "Q4_K_M", cpu_moe_a, 8192, 256, 6, "q8_0");
        push_tune(&mut grid, "Q4_K_M", cpu_moe_b, 16_384, 256, 6, "q4_0");
        push_tune(&mut grid, "Q3_K_M", cpu_moe_a, 16_384, 512, 4, "q4_0");
        push_tune(&mut grid, "Q4_K_M", cpu_moe_a, 4096, 128, 4, "q8_0");
        push_tune(&mut grid, "IQ2_XXS", cpu_moe_a, 8192, 256, 6, "q8_0");
    }

    if ram_gb < 12.0 || vram_gb < 6.0 {
        for cfg in grid.iter_mut() {
            cfg.ctx = cfg.ctx.min(8192);
            cfg.threads = cfg.threads.min(4);
            cfg.ubatch = cfg.ubatch.min(256);
        }
    }
    grid.truncate(12);
    grid
}

/// Note oneste sull'autotune (da mostrare accanto alla griglia).
pub fn autotune_notes_it() -> Vec<String> {
    vec![
        "La griglia e' volutamente piccola: ogni config va provata con lo stesso \
         prompt fisso e temperatura 0, altrimenti i numeri non sono confrontabili."
            .to_string(),
        "n_cpu_moe va clampato al numero reale di layer MoE del modello; valori \
         oltre possono dare errore nel motore (e' un esito da registrare, non da \
         nascondere)."
            .to_string(),
        "Una config che va OOM o in swap non e' 'lenta': e' fuori budget e lo \
         scoring la penalizza sotto zero di proposito."
            .to_string(),
        "Misurare anche temperatura e rumore: su laptop la config piu' veloce a \
         freddo puo' essere la peggiore dopo dieci minuti di throttling."
            .to_string(),
    ]
}

/// Comando plausibile (stile llama-cli) per provare una config con prompt
/// fisso. Verificare i nomi flag nella propria build del motore.
pub fn tune_command(config: &TuneConfig, model_file: &str) -> String {
    let escaped = model_file.replace('\\', "\\\\").replace('"', "\\\"");
    let mut cmd = format!(
        "llama-cli -m \"{escaped}\" --ctx-size {} --n-gpu-layers {} --threads {} \
         --batch-size 1024 --ubatch-size {} --cache-type-k {} --cache-type-v {} \
         --flash-attn on --temp 0 -n 128 -p \"<prompt-di-test-fisso>\"",
        config.ctx,
        config.n_gpu_layers,
        config.threads,
        config.ubatch,
        config.kv_quant,
        config.kv_quant
    );
    if config.n_cpu_moe > 0 {
        cmd.push_str(&format!(" --n-cpu-moe {}", config.n_cpu_moe));
    }
    cmd
}

/// Risultato misurato di un bench (numeri del chiamante, mai inventati qui).
#[derive(Debug, Clone, PartialEq)]
pub struct BenchResult {
    pub config_id: String,
    pub gen_tok_s: f64,
    pub ttft_ms: f64,
    pub peak_ram_gb: f64,
    pub peak_vram_gb: f64,
    pub max_temp_c: f64,
}

/// `true` se i picchi misurati stanno nei budget dichiarati.
pub fn within_budget(result: &BenchResult, ram_budget_gb: f64, vram_budget_gb: f64) -> bool {
    result.peak_ram_gb <= ram_budget_gb && result.peak_vram_gb <= vram_budget_gb
}

/// Score di una config misurata. Formula dichiarata e trasparente:
///
/// `2*tok_s - 1.5*(ttft_s) - penalita_termica - 2*util_ram - 2*util_vram`
///
/// dove la penalita' termica e' `0.8` per grado sopra 75 C, piu' `2.0` per
/// grado sopra 90 C. Fuori budget (picco RAM o VRAM oltre il dichiarato):
/// score bassissimo e negativo (`-1000 - eccesso*100`), cosi' nessuna config
/// fuori budget puo' vincere contro una dentro budget. `gen_tok_s <= 0` o
/// non finito (bench fallito): `-1000`.
pub fn score_bench(result: &BenchResult, ram_budget_gb: f64, vram_budget_gb: f64) -> f64 {
    if !result.gen_tok_s.is_finite() || result.gen_tok_s <= 0.0 {
        return -1000.0;
    }
    if !within_budget(result, ram_budget_gb, vram_budget_gb) {
        let excess = (result.peak_ram_gb - ram_budget_gb).max(0.0)
            + (result.peak_vram_gb - vram_budget_gb).max(0.0);
        return -1000.0 - excess * 100.0;
    }
    let ttft_s = if result.ttft_ms.is_finite() {
        (result.ttft_ms / 1000.0).max(0.0)
    } else {
        0.0
    };
    let thermal = if result.max_temp_c.is_finite() {
        (result.max_temp_c - 75.0).max(0.0) * 0.8 + (result.max_temp_c - 90.0).max(0.0) * 2.0
    } else {
        0.0
    };
    let util_ram = result.peak_ram_gb / ram_budget_gb.max(0.001);
    let util_vram = result.peak_vram_gb / vram_budget_gb.max(0.001);
    result.gen_tok_s * 2.0 - ttft_s * 1.5 - thermal - util_ram * 2.0 - util_vram * 2.0
}

/// Parser tollerante di risultati bench. Formati accettati (dichiarati):
///
/// 1. JSON: array (o righe) di oggetti piatti con campi `config_id` (o
///    `config`/`id`), `gen_tok_s` (o `tok_s`), `ttft_ms`, `peak_ram_gb`
///    (o `ram_gb`), `peak_vram_gb` (o `vram_gb`), `max_temp_c` (o `temp_c`);
/// 2. righe testo `config=cfg-01 tok_s=5.2 ttft_ms=1800 ram_gb=11.5
///    vram_gb=6.9 temp_c=84` (stessi alias).
///
/// Righe/oggetti senza tok/s vengono ignorati; campi mancanti = 0;
/// config mancante = `sconosciuta-N`. Non e' un parser JSON completo:
/// oggetti annidati non sono supportati (formato dichiarato piatto).
pub fn parse_llama_bench(text: &str) -> Vec<BenchResult> {
    let mut results = parse_bench_json_objects(text);
    if results.is_empty() {
        results = parse_bench_key_value_lines(text);
    }
    results
}

fn bench_from_fields(
    config_id: Option<String>,
    gen_tok_s: Option<f64>,
    ttft_ms: Option<f64>,
    peak_ram_gb: Option<f64>,
    peak_vram_gb: Option<f64>,
    max_temp_c: Option<f64>,
    fallback_index: usize,
) -> Option<BenchResult> {
    let gen_tok_s = gen_tok_s?;
    Some(BenchResult {
        config_id: config_id.unwrap_or_else(|| format!("sconosciuta-{}", fallback_index + 1)),
        gen_tok_s,
        ttft_ms: ttft_ms.unwrap_or(0.0),
        peak_ram_gb: peak_ram_gb.unwrap_or(0.0),
        peak_vram_gb: peak_vram_gb.unwrap_or(0.0),
        max_temp_c: max_temp_c.unwrap_or(0.0),
    })
}

fn parse_bench_json_objects(text: &str) -> Vec<BenchResult> {
    let mut out = Vec::new();
    let bytes = text.as_bytes();
    let mut depth = 0i32;
    let mut start: Option<usize> = None;
    let mut in_string = false;
    let mut escaped = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            continue;
        }
        match b {
            b'"' => in_string = true,
            b'{' => {
                if depth == 0 {
                    start = Some(i);
                }
                depth += 1;
            }
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    if let Some(s) = start.take() {
                        let obj = &text[s..=i];
                        let idx = out.len();
                        if let Some(r) = bench_from_fields(
                            json_string_field(obj, &["config_id", "config", "id"])
                                .or_else(|| {
                                    json_number_field(obj, &["config_id", "config", "id"])
                                        .map(|n| format!("{n}"))
                                }),
                            json_number_field(obj, &["gen_tok_s", "tok_s", "tokens_per_second"]),
                            json_number_field(obj, &["ttft_ms"]),
                            json_number_field(obj, &["peak_ram_gb", "ram_gb"]),
                            json_number_field(obj, &["peak_vram_gb", "vram_gb"]),
                            json_number_field(obj, &["max_temp_c", "temp_c"]),
                            idx,
                        ) {
                            out.push(r);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// Cerca `"chiave": numero` in un oggetto JSON piatto.
fn json_number_field(obj: &str, keys: &[&str]) -> Option<f64> {
    for key in keys {
        let needle = format!("\"{key}\"");
        if let Some(pos) = obj.find(&needle) {
            let rest = &obj[pos + needle.len()..];
            if let Some(colon) = rest.find(':') {
                let after = rest[colon + 1..].trim_start();
                let num: String = after
                    .chars()
                    .take_while(|c| c.is_ascii_digit() || matches!(c, '-' | '+' | '.' | 'e' | 'E'))
                    .collect();
                if let Ok(v) = num.parse::<f64>() {
                    return Some(v);
                }
            }
        }
    }
    None
}

/// Cerca `"chiave": "stringa"` in un oggetto JSON piatto (escape semplici).
fn json_string_field(obj: &str, keys: &[&str]) -> Option<String> {
    for key in keys {
        let needle = format!("\"{key}\"");
        if let Some(pos) = obj.find(&needle) {
            let rest = &obj[pos + needle.len()..];
            if let Some(colon) = rest.find(':') {
                let after = rest[colon + 1..].trim_start();
                if let Some(stripped) = after.strip_prefix('"') {
                    let mut value = String::new();
                    let mut chars = stripped.chars();
                    while let Some(c) = chars.next() {
                        match c {
                            '\\' => {
                                if let Some(next) = chars.next() {
                                    value.push(next);
                                }
                            }
                            '"' => return Some(value),
                            _ => value.push(c),
                        }
                    }
                }
            }
        }
    }
    None
}

fn parse_bench_key_value_lines(text: &str) -> Vec<BenchResult> {
    let mut out = Vec::new();
    for line in text.lines() {
        let mut config_id: Option<String> = None;
        let mut gen_tok_s: Option<f64> = None;
        let mut ttft_ms: Option<f64> = None;
        let mut peak_ram_gb: Option<f64> = None;
        let mut peak_vram_gb: Option<f64> = None;
        let mut max_temp_c: Option<f64> = None;
        for token in line.split_whitespace() {
            if let Some((key, value)) = token.split_once('=') {
                let value = value.trim_matches(|c| c == ',' || c == ';' || c == '"');
                match key.trim().to_ascii_lowercase().as_str() {
                    "config" | "config_id" | "id" => config_id = Some(value.to_string()),
                    "tok_s" | "gen_tok_s" | "tokens_per_second" => {
                        gen_tok_s = value.parse().ok()
                    }
                    "ttft_ms" => ttft_ms = value.parse().ok(),
                    "ram_gb" | "peak_ram_gb" => peak_ram_gb = value.parse().ok(),
                    "vram_gb" | "peak_vram_gb" => peak_vram_gb = value.parse().ok(),
                    "temp_c" | "max_temp_c" => max_temp_c = value.parse().ok(),
                    _ => {}
                }
            }
        }
        let idx = out.len();
        if let Some(r) = bench_from_fields(
            config_id,
            gen_tok_s,
            ttft_ms,
            peak_ram_gb,
            peak_vram_gb,
            max_temp_c,
            idx,
        ) {
            out.push(r);
        }
    }
    out
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn json_num(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.4}")
    } else {
        "null".to_string()
    }
}

/// JSON (scritto a mano, niente serde) con la config migliore secondo
/// [`score_bench`]. Deterministico: `generated_at` e' `null` dichiarato,
/// cosi' lo stesso input produce sempre lo stesso output (niente data
/// inventata). Lista vuota: `config_id: null` con nota.
pub fn best_profile_json(
    results: &[BenchResult],
    ram_budget_gb: f64,
    vram_budget_gb: f64,
) -> String {
    best_profile_json_inner(results, None, ram_budget_gb, vram_budget_gb)
}

/// Come [`best_profile_json`], ma arricchita coi dettagli della config
/// vincente presi dalla griglia (quant, ctx, thread, ...).
pub fn best_profile_json_for_configs(
    results: &[BenchResult],
    configs: &[TuneConfig],
    ram_budget_gb: f64,
    vram_budget_gb: f64,
) -> String {
    best_profile_json_inner(results, Some(configs), ram_budget_gb, vram_budget_gb)
}

fn best_profile_json_inner(
    results: &[BenchResult],
    configs: Option<&[TuneConfig]>,
    ram_budget_gb: f64,
    vram_budget_gb: f64,
) -> String {
    let best = results.iter().max_by(|a, b| {
        score_bench(a, ram_budget_gb, vram_budget_gb)
            .partial_cmp(&score_bench(b, ram_budget_gb, vram_budget_gb))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    match best {
        None => format!(
            "{{\"config_id\":null,\"score\":null,\"ram_budget_gb\":{},\"vram_budget_gb\":{},\
             \"generated_at\":null,\"note\":\"nessun risultato bench: eseguire la griglia \
             autotune prima di scegliere un profilo\"}}",
            json_num(ram_budget_gb),
            json_num(vram_budget_gb)
        ),
        Some(r) => {
            let score = score_bench(r, ram_budget_gb, vram_budget_gb);
            let config_json = configs
                .and_then(|cs| cs.iter().find(|c| c.id == r.config_id))
                .map(|c| {
                    format!(
                        ",\"config\":{{\"quant\":\"{}\",\"n_cpu_moe\":{},\"ctx\":{},\
                         \"ubatch\":{},\"threads\":{},\"kv_quant\":\"{}\",\"n_gpu_layers\":{}}}",
                        json_escape(&c.quant),
                        c.n_cpu_moe,
                        c.ctx,
                        c.ubatch,
                        c.threads,
                        json_escape(&c.kv_quant),
                        c.n_gpu_layers
                    )
                })
                .unwrap_or_default();
            format!(
                "{{\"config_id\":\"{}\",\"score\":{},\"gen_tok_s\":{},\"ttft_ms\":{},\
                 \"peak_ram_gb\":{},\"peak_vram_gb\":{},\"max_temp_c\":{},\
                 \"ram_budget_gb\":{},\"vram_budget_gb\":{},\"within_budget\":{},\
                 \"generated_at\":null,\"note\":\"data assente per determinismo; \
                 score da formula dichiarata in score_bench, numeri misurati dal \
                 bench del chiamante\"{}}}",
                json_escape(&r.config_id),
                json_num(score),
                json_num(r.gen_tok_s),
                json_num(r.ttft_ms),
                json_num(r.peak_ram_gb),
                json_num(r.peak_vram_gb),
                json_num(r.max_temp_c),
                json_num(ram_budget_gb),
                json_num(vram_budget_gb),
                within_budget(r, ram_budget_gb, vram_budget_gb),
                config_json
            )
        }
    }
}

// ===========================================================================
// 8) Riassunto aggregato (preset Francy 16+8 Studio35B e generico)
// ===========================================================================

/// Aggregato di tutte le decisioni di ottimizzazione per un preset.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizationSummary {
    pub preset_label: String,
    pub profile: PowerProfile,
    pub cache_sizing: CacheSizing,
    pub mixed_precision: MixedPrecisionPlan,
    pub context: ContextPlan,
    pub speculative: SpeculativeDecision,
    pub cpu: CpuPlan,
    pub power_targets: PowerTargets,
    /// Righe riassuntive in italiano, pronte da mostrare.
    pub lines_it: Vec<String>,
    /// Avvisi onesti finali (limiti, assunzioni, verifiche necessarie).
    pub warnings_it: Vec<String>,
}

/// Aggrega cache + precisione mista + contesto + speculativo + CPU +
/// governatore per il modello dichiarato. Se `model_id` contiene "35b" il
/// preset e' Studio35B, altrimenti Bilanciato.
///
/// Assunzioni dichiarate nel riassunto: VRAM residua per cache expert
/// [`ASSUMED_VRAM_RESIDUAL_GB`] GB, fetta expert [`ASSUMED_EXPERT_SLICE_MB`]
/// MB, trace sintetica seed 42 (800 step, pool 128, top_k 4, dominio
/// compositing per Studio / coding altrimenti), MTP non dichiarato
/// supportato, VRAM residua per un eventuale draft 0.2 GB.
pub fn optimization_summary_it(ram_gb: f64, vram_gb: f64, model_id: &str) -> OptimizationSummary {
    let model = model_id.to_ascii_lowercase();
    let is_35b = model.contains("35b") || model.contains("35-b");
    let is_moe = is_35b || model.contains("moe");
    let profile = if is_35b {
        PowerProfile::Studio35B
    } else {
        PowerProfile::Bilanciato
    };
    let context = context_plan(
        ram_gb,
        vram_gb,
        if is_35b { "studio35b" } else { "coding" },
    );
    let mixed_precision = mixed_precision_plan(
        is_moe,
        if is_35b { "IQ2_XXS" } else { "Q4_K_M" },
        context.ctx_size,
    );
    let domain = if is_35b {
        Domain::Compositing
    } else {
        Domain::Coding
    };
    let trace = generate_trace(42, 800, 128, 4, domain);
    let expert_bytes = (ASSUMED_EXPERT_SLICE_MB * 1024.0 * 1024.0) as u64;
    let cache_sizing = choose_cache_slots_simulated(
        &trace,
        CachePolicy::PredictiveVTool,
        ASSUMED_VRAM_RESIDUAL_GB,
        ASSUMED_EXPERT_SLICE_MB,
        expert_bytes,
    );
    // Con un 35B in streaming la VRAM residua per un draft e' minima:
    // il piano ricade onestamente su n-gram finche' un bench non dimostra
    // che un draft piccolo conviene.
    let speculative = speculative_plan(false, 0.2, ram_gb);
    let cpu = cpu_plan(profile);
    let power_targets = profile.targets();

    let preset_label = format!(
        "{} — RAM {ram_gb:.0} GB + VRAM {vram_gb:.0} GB, modello '{model_id}', profilo {}",
        HARDWARE_TARGET_IT,
        profile.label_it()
    );
    let speculative_label = match &speculative.plan {
        SpeculativePlan::Mtp => "MTP".to_string(),
        SpeculativePlan::DraftModel { path_hint, size_gb } => {
            format!("draft {path_hint} (~{size_gb:.2} GB stimati)")
        }
        SpeculativePlan::NGram => "n-gram (nessun modello extra)".to_string(),
        SpeculativePlan::None => "nessuna".to_string(),
    };
    let lines_it = vec![
        format!("Preset: {preset_label}"),
        format!(
            "Cache expert: {} slot scelti su {} nel budget assunto ({:.2} GB VRAM \
             residua, fetta expert assunta {:.0} MB), hit-rate {:.1}% sulla trace \
             SINTETICA di confronto (policy predittiva VTool).",
            cache_sizing.chosen_slots,
            cache_sizing.max_slots_in_budget,
            ASSUMED_VRAM_RESIDUAL_GB,
            ASSUMED_EXPERT_SLICE_MB,
            cache_sizing.chosen_hit_rate_est * 100.0
        ),
        format!(
            "Precisione mista: {} righe (protetti Q8_0/Q6_K, hot base o superiore, \
             cold IQ2_XXS, KV {} a ctx {}). Richiede GGUF mixed-quant preparato.",
            mixed_precision.rows.len(),
            context.kv_quant,
            context.ctx_size
        ),
        format!(
            "Contesto: {} token, KV {}, compattazione a {} token, chunk RAG {} token, \
             prompt-cache {}.",
            context.ctx_size,
            context.kv_quant,
            context.compaction_threshold_tokens,
            context.rag_chunk_tokens,
            if context.prompt_cache { "attiva" } else { "spenta" }
        ),
        format!(
            "Speculativo: {speculative_label}. Fallback: {}",
            speculative.fallback
        ),
        format!(
            "CPU ibrida: {} thread compute P-core, {} E-core IO/prefetch, batch {}/\
             ubatch {}, flash-attention {}, mmap {}.",
            cpu.compute_threads,
            cpu.io_threads,
            cpu.batch,
            cpu.ubatch,
            if cpu.flash_attn { "on" } else { "off" },
            if cpu.mmap { "on" } else { "off" }
        ),
        format!(
            "Governatore {}: CPU max {:.0}%, GPU max {:.0}%, ctx cap {}, thread cap {}, \
             cache expert frazione {:.2}; render background {} durante l'inferenza.",
            profile.label_it(),
            power_targets.cpu_util_max_pct,
            power_targets.gpu_util_max_pct,
            power_targets.ctx_cap,
            power_targets.threads_cap,
            power_targets.expert_cache_fraction,
            if power_targets.pause_background_render_during_inference {
                "sospeso"
            } else {
                "non sospeso"
            }
        ),
    ];

    let mut warnings_it = vec![
        "Ottimizzare riduce gli sprechi, non crea RAM/VRAM: nessuna velocita' e' \
         promessa, i numeri veri vengono solo dal bench sulla macchina (autotune)."
            .to_string(),
        "Hit-rate e taglia cache derivano da una trace sintetica dichiarata e da \
         assunzioni su VRAM residua/dimensione expert: sostituirle con misure del \
         modello reale prima di fidarsi dei valori assoluti."
            .to_string(),
        "Flag e comandi sono in stile llama.cpp e vanno verificati con --help della \
         build installata: nomi e supporto (speculativo, prompt-cache, n-cpu-moe) \
         cambiano tra versioni."
            .to_string(),
        "Separazione P-core/E-core e prefetch expert sono policy dichiarate: senza \
         affinity del sistema operativo o motore che supporti lo streaming, restano \
         solo i thread di compute."
            .to_string(),
        "Hugepages/mlock restano opzionali e spenti di default: la RAM bloccata su \
         16 GB puo' far fallire render e altre app."
            .to_string(),
        "Termica laptop: il governatore riduce thread/contesto/cache a GPU >= 87 C \
         o CPU >= 95 C e avvisa su batteria; un supporto ventilato e il caricatore \
         collegato valgono piu' di qualsiasi flag."
            .to_string(),
    ];
    if is_35b {
        warnings_it.insert(
            0,
            "AVVISO PRINCIPALE: un MoE ~35B su 16 GB RAM + 8 GB VRAM resta \
             SPERIMENTALE e lento anche ottimizzato al massimo: gli expert freddi \
             arrivano da RAM/NVMe a ogni attivazione e la quantizzazione IQ2/Q2 e' \
             qualitativamente sperimentale. Per lavoro quotidiano fluido un modello \
             7-8B Q4_K_M (o MoE piccolo) su questa macchina e' la scelta onesta; il \
             35B ha senso per prove, batch offline e curiosita' tecnica."
                .to_string(),
        );
    }

    OptimizationSummary {
        preset_label,
        profile,
        cache_sizing,
        mixed_precision,
        context,
        speculative,
        cpu,
        power_targets,
        lines_it,
        warnings_it,
    }
}

/// Preset di Francy: 16 GB RAM + 8 GB VRAM, MoE ~35B, profilo Studio35B.
pub fn francy_preset_16_8_studio35b() -> OptimizationSummary {
    optimization_summary_it(16.0, 8.0, "modello-moe-35b")
}

/// Testo completo del riassunto (righe + avvisi onesti), pronto da mostrare.
pub fn render_summary_it(summary: &OptimizationSummary) -> String {
    let mut out = summary.lines_it.join("\n");
    out.push_str("\n\nAvvisi onesti:\n");
    for warning in &summary.warnings_it {
        out.push_str(&format!("- {warning}\n"));
    }
    out
}

// ===========================================================================
// Test
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn structured_trace() -> RouterTrace {
        // Trace sintetica dichiarata: hot set coding, co-occorrenza a coppie,
        // drift lento. Pool 64, top_k 4, cache stretta (12 slot): e' il
        // regime in cui LRU sfratta male e frequenza+co-occorrenza aiutano.
        generate_trace(42, 2000, 64, 4, Domain::Coding)
    }

    #[test]
    fn cache_zero_slot_hit_zero() {
        let trace = structured_trace();
        for policy in [
            CachePolicy::Lru,
            CachePolicy::LfuAging,
            CachePolicy::PredictiveVTool,
        ] {
            let stats = simulate_cache(&trace, policy, 0, 1024);
            assert_eq!(stats.hits, 0);
            assert_eq!(stats.hit_rate, 0.0);
            assert_eq!(stats.misses, stats.accesses);
        }
    }

    #[test]
    fn predittiva_batte_lru_su_trace_strutturata_sintetica() {
        let trace = structured_trace();
        let expert_bytes = 64 * 1024 * 1024;
        let lru = simulate_cache(&trace, CachePolicy::Lru, 12, expert_bytes);
        let lfu = simulate_cache(&trace, CachePolicy::LfuAging, 12, expert_bytes);
        let pred = simulate_cache(&trace, CachePolicy::PredictiveVTool, 12, expert_bytes);
        println!(
            "trace sintetica seed42 2000 step pool64 topk4 slot12: \
             LRU hit={:.4} LFU hit={:.4} predittiva hit={:.4} \
             (bypass predittiva={}, evictions LRU={} pred={})",
            lru.hit_rate, lfu.hit_rate, pred.hit_rate, pred.bypassed, lru.evictions,
            pred.evictions
        );
        assert!(trace.synthetic);
        assert!(
            pred.hit_rate >= lru.hit_rate,
            "predittiva {} < LRU {}",
            pred.hit_rate,
            lru.hit_rate
        );
        assert!(
            pred.hit_rate >= lfu.hit_rate,
            "predittiva {} < LFU {}",
            pred.hit_rate,
            lfu.hit_rate
        );
        // Esito reale osservato su questa trace: LFU sta tra LRU e predittiva.
        assert!(
            lfu.hit_rate >= lru.hit_rate,
            "LFU {} < LRU {}",
            lfu.hit_rate,
            lru.hit_rate
        );
        // Il traffico stimato segue i miss: meno miss, meno byte trasferiti.
        assert!(pred.bytes_transferred_est <= lru.bytes_transferred_est);
        assert_eq!(
            pred.bytes_transferred_est,
            pred.misses * expert_bytes
        );
    }

    #[test]
    fn trace_deterministica_e_domini_diversi() {
        let a = generate_trace(7, 200, 64, 4, Domain::Coding);
        let b = generate_trace(7, 200, 64, 4, Domain::Coding);
        assert_eq!(a, b);
        let c = generate_trace(8, 200, 64, 4, Domain::Coding);
        assert_ne!(a.steps, c.steps);
        // Hot set diversi per dominio: la media degli id chat e' piu' alta
        // di quella coding (offset 2/3 del pool contro 0).
        let mean = |t: &RouterTrace| -> f64 {
            let (sum, n) = t
                .steps
                .iter()
                .flat_map(|s| s.iter())
                .fold((0u64, 0u64), |(s, n), e| (s + *e as u64, n + 1));
            sum as f64 / n as f64
        };
        let chat = generate_trace(7, 500, 64, 4, Domain::Chat);
        let coding = generate_trace(7, 500, 64, 4, Domain::Coding);
        assert!(mean(&chat) > mean(&coding) + 10.0);
        // Nessun duplicato dentro uno step.
        for step in &a.steps {
            let mut sorted = step.clone();
            sorted.sort_unstable();
            sorted.dedup();
            assert_eq!(sorted.len(), step.len());
        }
    }

    #[test]
    fn scelta_slot_cache_e_curva_simulata() {
        assert_eq!(choose_cache_slots(2.0, 64.0), 32);
        assert_eq!(choose_cache_slots(0.0, 64.0), 0);
        assert_eq!(choose_cache_slots(2.0, 0.0), 0);
        assert_eq!(choose_cache_slots(f64::NAN, 64.0), 0);
        let trace = structured_trace();
        let sizing = choose_cache_slots_simulated(
            &trace,
            CachePolicy::PredictiveVTool,
            0.75, // 0.75 GB / 64 MB = 12 slot max
            64.0,
            64 * 1024 * 1024,
        );
        assert_eq!(sizing.max_slots_in_budget, 12);
        assert!(sizing.simulated.len() >= 3);
        assert!(sizing.chosen_slots >= 1 && sizing.chosen_slots <= 12);
        assert!(sizing.chosen_hit_rate_est > 0.0);
        // Interpolazione: agli estremi clamp, in mezzo tra i due valori.
        let points = vec![
            CacheSizePoint { slots: 4, hit_rate: 0.40 },
            CacheSizePoint { slots: 8, hit_rate: 0.60 },
        ];
        assert_eq!(estimate_hit_rate_interpolated(&points, 2), 0.40);
        assert!((estimate_hit_rate_interpolated(&points, 6) - 0.50).abs() < 1e-9);
        assert_eq!(estimate_hit_rate_interpolated(&points, 99), 0.60);
        assert_eq!(estimate_hit_rate_interpolated(&[], 8), 0.0);
    }

    #[test]
    fn precisione_mista_righe_protette_e_kv() {
        let plan = mixed_precision_plan(true, "IQ2_XXS", 32_768);
        let find = |needle: &str| {
            plan.rows
                .iter()
                .find(|r| r.componente.contains(needle))
                .unwrap_or_else(|| panic!("riga mancante: {needle}"))
        };
        assert_eq!(find("embedding").quant, "Q8_0");
        assert_eq!(find("output").quant, "Q8_0");
        assert_eq!(find("attention").quant, "Q8_0");
        assert_eq!(find("router").quant, "Q8_0");
        assert_eq!(find("shared").quant, "Q6_K");
        // Base IQ2: gli hot salgono a Q4_K_M (base o superiore).
        assert_eq!(find("hot").quant, "Q4_K_M");
        assert_eq!(find("cold").quant, "IQ2_XXS");
        assert_eq!(find("cold").qualita_qualitativa, "sperimentale");
        // ctx > 16384 -> KV q4_0 con nota qualita'.
        assert_eq!(find("KV").quant, "q4_0");
        // ctx piccolo -> KV q8_0.
        let plan_small = mixed_precision_plan(true, "Q4_K_M", 8192);
        let kv = plan_small
            .rows
            .iter()
            .find(|r| r.componente.contains("KV"))
            .unwrap();
        assert_eq!(kv.quant, "q8_0");
        // Base gia' Q4: hot resta Q4_K_M.
        let hot = plan_small
            .rows
            .iter()
            .find(|r| r.componente.contains("hot"))
            .unwrap();
        assert_eq!(hot.quant, "Q4_K_M");
        // Nota onesta sul GGUF mixed-quant presente.
        assert!(plan
            .notes
            .iter()
            .any(|n| n.contains("mixed-quant") && n.contains("NON")));
        // Dense: niente righe expert hot/cold.
        let dense = mixed_precision_plan(false, "Q4_K_M", 8192);
        assert!(!dense.rows.iter().any(|r| r.tier == "cold"));
        assert!(dense.rows.iter().any(|r| r.componente.contains("FFN")));
    }

    #[test]
    fn contesto_budget_e_flag() {
        let big = context_plan(16.0, 8.0, "studio35b");
        assert!(big.ctx_size >= 16_384);
        assert!(big.flags.iter().any(|f| f.starts_with("--ctx-size")));
        assert!(big.flags.iter().any(|f| f.contains("--cache-type-k")));
        assert!(big.prompt_cache);
        assert!(big.compaction_threshold_tokens < big.ctx_size);
        assert!((512..=1024).contains(&big.rag_chunk_tokens));
        // KV coerente con la regola q8 <= 16384 < q4.
        if big.ctx_size > 16_384 {
            assert_eq!(big.kv_quant, "q4_0");
            assert_eq!(big.sliding_window, Some(8192));
        } else {
            assert_eq!(big.kv_quant, "q8_0");
        }
        // Macchina piccola: contesto strettamente minore.
        let small = context_plan(4.0, 0.0, "chat");
        assert!(small.ctx_size < big.ctx_size);
        assert!(small.ctx_size >= 2048);
        // La nota di verifica flag e' presente (niente flag magici).
        assert!(big.notes.iter().any(|n| n.contains("verificare")));
    }

    #[test]
    fn speculativo_scelte_e_fallback() {
        let mtp = speculative_plan(true, 0.0, 16.0);
        assert_eq!(mtp.plan, SpeculativePlan::Mtp);
        assert!(mtp.fallback.contains("n-gram"));

        let draft_big = speculative_plan(false, 2.0, 16.0);
        match &draft_big.plan {
            SpeculativePlan::DraftModel { size_gb, .. } => {
                assert!(*size_gb <= 2.0 && *size_gb > 0.5)
            }
            other => panic!("atteso draft 1.5B, ottenuto {other:?}"),
        }
        assert!(draft_big.flags.iter().any(|f| f.contains("--model-draft")));

        let draft_small = speculative_plan(false, 0.8, 16.0);
        match &draft_small.plan {
            SpeculativePlan::DraftModel { size_gb, .. } => assert!(*size_gb < 0.6),
            other => panic!("atteso draft 0.5B, ottenuto {other:?}"),
        }

        // Niente VRAM residua ma RAM ok: n-gram.
        let ngram = speculative_plan(false, 0.0, 16.0);
        assert_eq!(ngram.plan, SpeculativePlan::NGram);
        // Niente spazio del tutto: nessuna speculazione.
        let none = speculative_plan(false, 0.0, 4.0);
        assert_eq!(none.plan, SpeculativePlan::None);
        assert!(none.flags.is_empty());
    }

    #[test]
    fn cpu_cap_silenzioso_minore_studio() {
        let silent = cpu_plan(PowerProfile::Silenzioso);
        let balanced = cpu_plan(PowerProfile::Bilanciato);
        let studio = cpu_plan(PowerProfile::Studio35B);
        assert!(silent.compute_threads < studio.compute_threads);
        assert!(silent.compute_threads <= balanced.compute_threads);
        assert!(balanced.compute_threads <= studio.compute_threads);
        assert!(silent.ubatch < studio.ubatch);
        for plan in [&silent, &balanced, &studio] {
            assert!(plan.flash_attn);
            assert!(plan.mmap);
            assert!(plan.hugepages_optional && plan.mlock_optional);
            assert!(plan
                .notes
                .iter()
                .any(|n| n.contains("mlock") && n.contains("blocc")));
            assert!(plan.flags.iter().any(|f| f.starts_with("--threads")));
        }
        assert!(studio.readahead_policy.contains("double-buffer"));
    }

    #[test]
    fn governatore_casi_principali() {
        let fresh = ThermalState::default();
        assert_eq!(
            governor_decide(PowerProfile::Bilanciato, &fresh),
            vec![GovernorAction::Mantieni]
        );

        // Batteria: avvisa + riduci.
        let battery = ThermalState {
            on_battery: true,
            ..fresh
        };
        let actions = governor_decide(PowerProfile::Studio35B, &battery);
        assert!(actions.contains(&GovernorAction::AvvisaCaricatore));
        assert!(actions
            .iter()
            .any(|a| matches!(a, GovernorAction::RiduciThread(_))));
        assert!(actions
            .iter()
            .any(|a| matches!(a, GovernorAction::RiduciContesto(_))));

        // GPU calda: riduci thread/contesto/cache.
        let hot_gpu = ThermalState {
            gpu_temp_c: 90.0,
            ..fresh
        };
        let actions = governor_decide(PowerProfile::Studio35B, &hot_gpu);
        assert!(actions
            .iter()
            .any(|a| matches!(a, GovernorAction::RiduciThread(n) if *n < 6)));
        assert!(actions
            .iter()
            .any(|a| matches!(a, GovernorAction::RiduciContesto(n) if *n < 32_768)));
        assert!(actions
            .iter()
            .any(|a| matches!(a, GovernorAction::RiduciCacheExpert(_))));

        // CPU caldissima: stessa famiglia di azioni anche in Bilanciato.
        let hot_cpu = ThermalState {
            cpu_temp_c: 97.0,
            ..fresh
        };
        let actions = governor_decide(PowerProfile::Bilanciato, &hot_cpu);
        assert!(actions
            .iter()
            .any(|a| matches!(a, GovernorAction::RiduciThread(_))));

        // Render background + Studio35B: sospendi il render.
        let rendering = ThermalState {
            background_render_active: true,
            ..fresh
        };
        let actions = governor_decide(PowerProfile::Studio35B, &rendering);
        assert!(actions.contains(&GovernorAction::SospendiRenderBackground));

        // Silenzioso con utilizzo alto: riduci.
        let loud = ThermalState {
            cpu_util_pct: 85.0,
            gpu_util_pct: 80.0,
            ..fresh
        };
        let actions = governor_decide(PowerProfile::Silenzioso, &loud);
        assert!(actions
            .iter()
            .any(|a| matches!(a, GovernorAction::RiduciThread(_))));
        assert!(!actions.contains(&GovernorAction::Mantieni));

        // Silenzioso + render + carico sopra target: l'inferenza cede.
        let silent_render = ThermalState {
            background_render_active: true,
            cpu_util_pct: 70.0,
            ..fresh
        };
        let actions = governor_decide(PowerProfile::Silenzioso, &silent_render);
        assert!(actions.contains(&GovernorAction::SospendiInferenza));
    }

    #[test]
    fn griglia_autotune_dimensione_e_budget() {
        let grid = autotune_grid(16.0, 8.0, "modello-moe-35b");
        assert!(!grid.is_empty() && grid.len() <= 12);
        // Per il 35B solo quant estreme dichiarate.
        assert!(grid
            .iter()
            .all(|c| c.quant == "IQ2_XXS" || c.quant == "Q2_K"));
        assert!(grid.iter().all(|c| c.n_cpu_moe > 0));
        assert!(grid.iter().all(|c| c.ctx <= 16_384));
        // Id unici.
        let mut ids: Vec<&str> = grid.iter().map(|c| c.id.as_str()).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), grid.len());

        let grid7 = autotune_grid(16.0, 8.0, "modello-7b");
        assert!(grid7.len() <= 12);
        assert!(grid7.iter().all(|c| c.n_cpu_moe == 0));
        assert!(grid7.iter().any(|c| c.quant == "Q4_K_M"));

        // Macchina piccola: griglia ristretta.
        let grid_small = autotune_grid(8.0, 4.0, "modello-moe-35b");
        assert!(grid_small.iter().all(|c| c.ctx <= 8192 && c.threads <= 4));

        // Comando plausibile e completo.
        let cmd = tune_command(&grid[0], "modelli/moe-35b-iq2.gguf");
        assert!(cmd.contains("llama-cli"));
        assert!(cmd.contains("modelli/moe-35b-iq2.gguf"));
        assert!(cmd.contains("--n-cpu-moe"));
        assert!(cmd.contains("--ctx-size"));
        assert!(cmd.contains("--cache-type-k"));
    }

    #[test]
    fn score_bench_ordinamento_e_fuori_budget() {
        let fast_cool = BenchResult {
            config_id: "cfg-01".to_string(),
            gen_tok_s: 8.0,
            ttft_ms: 900.0,
            peak_ram_gb: 11.0,
            peak_vram_gb: 6.5,
            max_temp_c: 78.0,
        };
        let slow_hot = BenchResult {
            config_id: "cfg-02".to_string(),
            gen_tok_s: 4.0,
            ttft_ms: 3000.0,
            peak_ram_gb: 13.0,
            peak_vram_gb: 7.5,
            max_temp_c: 92.0,
        };
        let out_of_budget = BenchResult {
            config_id: "cfg-03".to_string(),
            gen_tok_s: 20.0, // velocissima ma fuori budget: deve perdere
            ttft_ms: 100.0,
            peak_ram_gb: 15.5,
            peak_vram_gb: 9.5,
            max_temp_c: 70.0,
        };
        let s_fast = score_bench(&fast_cool, 14.0, 7.5);
        let s_slow = score_bench(&slow_hot, 14.0, 7.5);
        let s_out = score_bench(&out_of_budget, 14.0, 7.5);
        assert!(s_fast > s_slow, "{s_fast} vs {s_slow}");
        assert!(s_out < 0.0 && s_out < s_slow);
        assert!(within_budget(&fast_cool, 14.0, 7.5));
        assert!(!within_budget(&out_of_budget, 14.0, 7.5));
        // Bench fallito.
        let failed = BenchResult {
            gen_tok_s: 0.0,
            ..fast_cool.clone()
        };
        assert_eq!(score_bench(&failed, 14.0, 7.5), -1000.0);
    }

    #[test]
    fn parser_bench_json() {
        let text = r#"[
          {"config_id":"cfg-01","gen_tok_s":6.25,"ttft_ms":1200,"peak_ram_gb":11.5,"peak_vram_gb":6.9,"max_temp_c":84},
          {"config":"cfg-02","tok_s":4.5,"ttft_ms":2100,"ram_gb":12.0,"vram_gb":7.1,"temp_c":88},
          {"config_id":"cfg-rotta","note":"oom, nessun tok_s"}
        ]"#;
        let results = parse_llama_bench(text);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].config_id, "cfg-01");
        assert!((results[0].gen_tok_s - 6.25).abs() < 1e-9);
        assert!((results[0].peak_vram_gb - 6.9).abs() < 1e-9);
        assert_eq!(results[1].config_id, "cfg-02");
        assert!((results[1].max_temp_c - 88.0).abs() < 1e-9);
    }

    #[test]
    fn parser_bench_righe_testo() {
        let text = "\
            config=cfg-01 tok_s=5.2 ttft_ms=1800 ram_gb=11.5 vram_gb=6.9 temp_c=84\n\
            riga di log senza dati\n\
            config=cfg-02 gen_tok_s=3.9 ttft_ms=2600 peak_ram_gb=12.4 peak_vram_gb=7.0 max_temp_c=91\n";
        let results = parse_llama_bench(text);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].config_id, "cfg-01");
        assert!((results[0].gen_tok_s - 5.2).abs() < 1e-9);
        assert!((results[1].peak_ram_gb - 12.4).abs() < 1e-9);
        assert!(parse_llama_bench("").is_empty());
        assert!(parse_llama_bench("nessun dato utile").is_empty());
    }

    #[test]
    fn best_profile_json_contiene_vincente() {
        let results = vec![
            BenchResult {
                config_id: "cfg-01".to_string(),
                gen_tok_s: 5.0,
                ttft_ms: 1500.0,
                peak_ram_gb: 11.0,
                peak_vram_gb: 6.5,
                max_temp_c: 82.0,
            },
            BenchResult {
                config_id: "cfg-02".to_string(),
                gen_tok_s: 7.5,
                ttft_ms: 1000.0,
                peak_ram_gb: 11.5,
                peak_vram_gb: 6.8,
                max_temp_c: 80.0,
            },
            BenchResult {
                config_id: "cfg-03".to_string(),
                gen_tok_s: 30.0,
                ttft_ms: 50.0,
                peak_ram_gb: 15.9,
                peak_vram_gb: 7.9,
                max_temp_c: 99.0,
            },
        ];
        let json = best_profile_json(&results, 14.0, 7.5);
        assert!(json.contains("\"config_id\":\"cfg-02\""), "{json}");
        assert!(json.contains("\"within_budget\":true"));
        assert!(json.contains("\"generated_at\":null"));
        // Con la griglia: dettagli config inclusi.
        let grid = autotune_grid(16.0, 8.0, "modello-moe-35b");
        let json_full = best_profile_json_for_configs(&results, &grid, 14.0, 7.5);
        assert!(json_full.contains("\"quant\""), "{json_full}");
        // Vuoto: JSON con null dichiarato, niente config inventata.
        let empty = best_profile_json(&[], 14.0, 7.5);
        assert!(empty.contains("\"config_id\":null"));
    }

    #[test]
    fn riassunto_preset_francy_avvisi_onesti() {
        let summary = francy_preset_16_8_studio35b();
        assert_eq!(summary.profile, PowerProfile::Studio35B);
        assert!(summary.cache_sizing.chosen_slots > 0);
        assert!(!summary.lines_it.is_empty());
        assert!(summary
            .warnings_it
            .iter()
            .any(|w| w.contains("SPERIMENTALE") && w.contains("16 GB")));
        assert!(summary
            .warnings_it
            .iter()
            .any(|w| w.contains("non crea RAM")));
        // Nessuna promessa di velocita' nelle righe.
        assert!(!summary.lines_it.iter().any(|l| l.contains("tok/s garant")));
        let rendered = render_summary_it(&summary);
        assert!(rendered.contains("Avvisi onesti"));
        assert!(rendered.contains("SINTETICA"));
        // Modello piccolo: profilo Bilanciato, niente avviso 35B.
        let small = optimization_summary_it(16.0, 8.0, "modello-7b");
        assert_eq!(small.profile, PowerProfile::Bilanciato);
        assert!(!small
            .warnings_it
            .iter()
            .any(|w| w.contains("SPERIMENTALE e lento")));
    }
}
