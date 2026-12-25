//! Parser PSD in sola lettura (implementazione originale MIT, zero
//! dipendenze), scritto dalla specifica pubblica del formato Adobe
//! Photoshop File Format (sezioni: header, color mode data, image
//! resources, layer and mask information, image data). Nessun codice
//! Adobe, nessuna copia da altri progetti.
//!
//! Supportato:
//! - PSD versione 1 (`8BPS` v1). PSB (versione 2) **rifiutato** con
//!   errore chiaro: dimensioni/lunghezze a 64 bit non gestite.
//! - Color mode RGB (3) e Grayscale (1). Altri (CMYK, Lab, Indexed,
//!   Bitmap, Duotone, Multichannel) rifiutati con errore chiaro.
//! - Depth 8 nativa; depth 16 accettata prendendo il **byte alto** di
//!   ogni campione big-endian (perdita di precisione dichiarata).
//!   Depth 1 e 32 rifiutate.
//! - Layer: bounds, canali, blend mode, opacity, clipping, visibilità,
//!   nome Pascal (padding a multiplo di 4) e nome Unicode `luni` se
//!   presente, dati canale raw (compressione 0) e RLE PackBits (1).
//!   Canali 0/1/2 (R/G/B, o grigio) e -1 (alpha) decodificati; maschere
//!   (-2/-3) e canali extra saltati correttamente usando la lunghezza
//!   dichiarata. Compressioni ZIP (2/3) rifiutate con errore chiaro.
//! - Image resources saltate, con estrazione della resolution info
//!   (id 1005) in DPI se presente.
//! - Composite finale planare raw/RLE -> [`RgbaImage`].
//!
//! Robustezza: ogni lettura è controllata sui bounds; dati troncati o
//! corrotti producono `Err(String)`, mai panic (verificato da test su
//! tutti i prefissi di un file sintetico).

use crate::keyframe::AnimProp;
use crate::timeline::{Clip, ClipKind};
use crate::RgbaImage;
use alloc::borrow::ToOwned;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// Informazioni su un canale di layer come dichiarate nel record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PsdChannelInfo {
    /// 0/1/2 = R/G/B (o grigio), -1 = alpha, -2/-3 = maschere.
    pub id: i16,
    /// Lunghezza in byte dei dati canale, compressione inclusa.
    pub length: u32,
}

/// Un layer PSD con i pixel decodificati (se presenti e supportati).
#[derive(Clone, Debug, PartialEq)]
pub struct PsdLayer {
    pub name: String,
    pub top: i32,
    pub left: i32,
    pub bottom: i32,
    pub right: i32,
    /// Nome esteso del blend mode ("normal", "screen", "multiply", ...)
    /// oppure la chiave grezza ripulita se sconosciuta.
    pub blend_mode: String,
    pub opacity: u8,
    pub visible: bool,
    pub clipping: u8,
    pub channels: Vec<PsdChannelInfo>,
    /// Pixel del layer, dimensioni `(right-left) x (bottom-top)`.
    /// `None` solo se il layer non dichiara alcun canale decodificabile.
    pub image: Option<RgbaImage>,
}

impl PsdLayer {
    pub fn width(&self) -> i32 {
        (self.right - self.left).max(0)
    }
    pub fn height(&self) -> i32 {
        (self.bottom - self.top).max(0)
    }
}

/// Documento PSD decodificato.
#[derive(Clone, Debug, PartialEq)]
pub struct PsdDocument {
    pub width: u32,
    pub height: u32,
    /// Canali dichiarati nell'header (inclusa eventuale alpha).
    pub channels: u16,
    pub depth: u16,
    /// 1 = Grayscale, 3 = RGB (gli unici supportati).
    pub color_mode: u16,
    pub layers: Vec<PsdLayer>,
    /// Immagine composta finale, se presente nel file.
    pub composite: Option<RgbaImage>,
    /// Risoluzione orizzontale in DPI dalla resource 1005, se presente.
    pub resolution_dpi: Option<f32>,
}

// ------------------------------------------------------------------ reader

struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        if self.remaining() < n {
            return Err(format!(
                "PSD troncato: servono {n} byte a offset {}, restano {}",
                self.pos,
                self.remaining()
            ));
        }
        let out = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(out)
    }
    fn skip(&mut self, n: usize) -> Result<(), String> {
        self.bytes(n).map(|_| ())
    }
    fn seek(&mut self, pos: usize) -> Result<(), String> {
        if pos > self.data.len() {
            return Err(format!(
                "PSD troncato: seek a {pos} oltre la fine ({})",
                self.data.len()
            ));
        }
        self.pos = pos;
        Ok(())
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.bytes(1)?[0])
    }
    fn u16(&mut self) -> Result<u16, String> {
        let b = self.bytes(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }
    fn i16(&mut self) -> Result<i16, String> {
        Ok(self.u16()? as i16)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let b = self.bytes(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn i32(&mut self) -> Result<i32, String> {
        Ok(self.u32()? as i32)
    }
    fn tag4(&mut self) -> Result<[u8; 4], String> {
        let b = self.bytes(4)?;
        Ok([b[0], b[1], b[2], b[3]])
    }
}

// ---------------------------------------------------------------- PackBits

/// Decodifica PackBits (la RLE dei PSD): header `n` come i8:
/// `0..=127` copia i prossimi `n+1` byte letterali, `-127..=-1` ripete
/// il byte successivo `1-n` volte, `-128` è un no-op.
///
/// `expected` è la lunghezza esatta attesa dell'output; input esaurito
/// prima, o output che supererebbe `expected`, sono errori.
pub fn packbits_decode(data: &[u8], expected: usize) -> Result<Vec<u8>, String> {
    let mut out: Vec<u8> = Vec::with_capacity(expected);
    let mut i = 0usize;
    while out.len() < expected {
        if i >= data.len() {
            return Err(format!(
                "PackBits troncato: {} byte prodotti su {expected} attesi",
                out.len()
            ));
        }
        let header = data[i] as i8;
        i += 1;
        match header {
            -128 => {} // no-op
            0..=127 => {
                let count = header as usize + 1;
                if data.len() - i < count {
                    return Err("PackBits troncato in un run letterale".to_owned());
                }
                if out.len() + count > expected {
                    return Err(format!(
                        "PackBits: run letterale di {count} supera gli {expected} byte attesi"
                    ));
                }
                out.extend_from_slice(&data[i..i + count]);
                i += count;
            }
            _ => {
                // -127..=-1
                let count = (1i16 - header as i16) as usize;
                if i >= data.len() {
                    return Err("PackBits troncato in un run ripetuto".to_owned());
                }
                if out.len() + count > expected {
                    return Err(format!(
                        "PackBits: run ripetuto di {count} supera gli {expected} byte attesi"
                    ));
                }
                let byte = data[i];
                i += 1;
                out.resize(out.len() + count, byte);
            }
        }
    }
    Ok(out)
}

// ------------------------------------------------------------------- nomi

/// Mappa la chiave blend a 4 byte della specifica al nome esteso.
fn blend_key_name(key: &[u8; 4]) -> String {
    let name = match key {
        b"norm" => "normal",
        b"pass" => "pass_through",
        b"diss" => "dissolve",
        b"dark" => "darken",
        b"mul " => "multiply",
        b"idiv" => "color_burn",
        b"lbrn" => "linear_burn",
        b"dkCl" => "darker_color",
        b"lite" => "lighten",
        b"scrn" => "screen",
        b"div " => "color_dodge",
        b"lddg" => "linear_dodge",
        b"lgCl" => "lighter_color",
        b"over" => "overlay",
        b"sLit" => "soft_light",
        b"hLit" => "hard_light",
        b"vLit" => "vivid_light",
        b"lLit" => "linear_light",
        b"pLit" => "pin_light",
        b"hMix" => "hard_mix",
        b"diff" => "difference",
        b"excl" => "exclusion",
        b"subt" => "subtract",
        b"fdiv" => "divide",
        b"hue " => "hue",
        b"sat " => "saturation",
        b"colr" => "color",
        b"lum " => "luminosity",
        _ => {
            // Chiave sconosciuta: restituiscila ripulita, non inventare.
            let raw: String = key
                .iter()
                .filter(|b| **b != 0)
                .map(|b| *b as char)
                .collect();
            return raw.trim().to_owned();
        }
    };
    name.to_owned()
}

/// Nome layer Pascal: UTF-8 se valido, altrimenti mapping latin-1
/// (approssimazione del MacRoman storico per i byte alti).
fn decode_name(bytes: &[u8]) -> String {
    match core::str::from_utf8(bytes) {
        Ok(s) => s.trim_end_matches('\0').to_owned(),
        Err(_) => bytes.iter().map(|b| *b as char).collect::<String>()
            .trim_end_matches('\0')
            .to_owned(),
    }
}

// ------------------------------------------------------------ image data

/// Byte per campione memorizzati nel file (depth 16 -> 2, si tiene il
/// byte alto; depth 8 -> 1).
fn bytes_per_sample(depth: u16) -> usize {
    if depth == 16 { 2 } else { 1 }
}

/// Riduce un piano decodificato (width*height campioni) a byte 0..255.
fn plane_to_u8(raw: &[u8], depth: u16, samples: usize) -> Vec<u8> {
    if depth == 16 {
        // Campioni big-endian u16: byte alto = raw[2*i].
        (0..samples).map(|i| raw.get(2 * i).copied().unwrap_or(0)).collect()
    } else {
        let mut out = raw[..samples.min(raw.len())].to_vec();
        out.resize(samples, 0);
        out
    }
}

/// Decodifica i dati di UN canale layer dentro la sua fetta dichiarata
/// (`channel_data` include i 2 byte di compressione). Restituisce il
/// piano `width*height` in byte 0..255.
fn decode_layer_channel(
    channel_data: &[u8],
    width: usize,
    height: usize,
    depth: u16,
) -> Result<Vec<u8>, String> {
    let samples = width
        .checked_mul(height)
        .ok_or_else(|| "PSD: dimensioni layer overflow".to_owned())?;
    if samples == 0 {
        return Ok(Vec::new());
    }
    if channel_data.len() < 2 {
        return Err("PSD: dati canale troppo corti per la compressione".to_owned());
    }
    let compression = u16::from_be_bytes([channel_data[0], channel_data[1]]);
    let body = &channel_data[2..];
    let bps = bytes_per_sample(depth);
    let row_bytes = width * bps;
    match compression {
        0 => {
            let need = samples * bps;
            if body.len() < need {
                return Err(format!(
                    "PSD: canale raw troncato ({} byte su {need})",
                    body.len()
                ));
            }
            Ok(plane_to_u8(&body[..need], depth, samples))
        }
        1 => {
            // Tabella lunghezze righe (u16 per riga), poi PackBits riga
            // per riga. Le lunghezze delimitano ogni riga compressa.
            let table = height * 2;
            if body.len() < table {
                return Err("PSD: tabella RLE righe troncata".to_owned());
            }
            let mut counts = Vec::with_capacity(height);
            for row in 0..height {
                counts.push(u16::from_be_bytes([body[2 * row], body[2 * row + 1]]) as usize);
            }
            let mut offset = table;
            let mut raw: Vec<u8> = Vec::with_capacity(samples * bps);
            for (row, count) in counts.iter().enumerate() {
                if body.len() - offset.min(body.len()) < *count {
                    return Err(format!("PSD: riga RLE {row} troncata"));
                }
                let slice = &body[offset..offset + count];
                raw.extend_from_slice(&packbits_decode(slice, row_bytes)?);
                offset += count;
            }
            Ok(plane_to_u8(&raw, depth, samples))
        }
        2 | 3 => Err(format!(
            "PSD: compressione ZIP ({compression}) non supportata, solo raw (0) e RLE PackBits (1)"
        )),
        other => Err(format!("PSD: compressione canale sconosciuta {other}")),
    }
}

/// Assembla piani canale (id -> piano) in un'immagine RGBA float.
fn assemble_image(
    width: usize,
    height: usize,
    color_mode: u16,
    planes: &[(i16, Vec<u8>)],
) -> RgbaImage {
    let mut img = RgbaImage::new(width as u32, height as u32, [0.0, 0.0, 0.0, 1.0]);
    let plane = |id: i16| planes.iter().find(|(p, _)| *p == id).map(|(_, v)| v);
    let (r, g, b, a) = if color_mode == 1 {
        (plane(0), plane(0), plane(0), plane(-1))
    } else {
        (plane(0), plane(1), plane(2), plane(-1))
    };
    for i in 0..width * height {
        let get = |p: Option<&Vec<u8>>, default: u8| {
            p.and_then(|v| v.get(i).copied()).unwrap_or(default) as f32 / 255.0
        };
        img.pixels[i] = [get(r, 0), get(g, 0), get(b, 0), get(a, 255)];
    }
    img
}

// -------------------------------------------------------------- resources

/// Salta la sezione image resources estraendo la resolution info 1005.
fn parse_image_resources(r: &mut Reader, section_len: usize) -> Result<Option<f32>, String> {
    let end = r.pos + section_len;
    if end > r.data.len() {
        return Err("PSD troncato nella sezione image resources".to_owned());
    }
    let mut dpi = None;
    while r.pos + 4 <= end {
        let sig = r.tag4()?;
        if &sig != b"8BIM" && &sig != b"PHUT" && &sig != b"MeSa" {
            break; // sezione non allineata: ci pensa il seek finale
        }
        if r.pos + 2 > end {
            break;
        }
        let id = r.u16()?;
        // Nome Pascal paddato a dimensione totale pari (nome vuoto = 2 byte).
        if r.pos >= end {
            break;
        }
        let name_len = r.u8()? as usize;
        let name_total = 1 + name_len;
        let padded = if name_total % 2 == 1 { name_total + 1 } else { name_total };
        if r.pos + (padded - 1) > end {
            break;
        }
        r.skip(padded - 1)?;
        if r.pos + 4 > end {
            break;
        }
        let size = r.u32()? as usize;
        if r.pos + size > end {
            break;
        }
        let data_start = r.pos;
        if id == 1005 && size >= 16 {
            // ResolutionInfo: hRes fixed 16.16, hResUnit u16 (1=inch,
            // 2=cm), widthUnit, vRes, vResUnit, heightUnit.
            let raw = &r.data[data_start..data_start + 16];
            let h_res = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]) as f32 / 65536.0;
            let unit = u16::from_be_bytes([raw[4], raw[5]]);
            dpi = Some(if unit == 2 { h_res * 2.54 } else { h_res });
        }
        r.seek(data_start + size)?;
        if size % 2 == 1 {
            // Dati paddati a pari; se il padding manca a fine sezione
            // non è un errore fatale.
            if r.pos < end {
                r.pos += 1;
            }
        }
    }
    r.seek(end)?;
    Ok(dpi)
}

// ------------------------------------------------------------------ layers

struct LayerRecord {
    name: String,
    top: i32,
    left: i32,
    bottom: i32,
    right: i32,
    blend_mode: String,
    opacity: u8,
    visible: bool,
    clipping: u8,
    channels: Vec<PsdChannelInfo>,
}

/// Legge un record layer (metadati, senza pixel).
fn parse_layer_record(r: &mut Reader, section_end: usize) -> Result<LayerRecord, String> {
    let top = r.i32()?;
    let left = r.i32()?;
    let bottom = r.i32()?;
    let right = r.i32()?;
    let channel_count = r.u16()? as usize;
    if channel_count > 128 {
        return Err(format!("PSD: layer con {channel_count} canali, non plausibile"));
    }
    let mut channels = Vec::with_capacity(channel_count);
    for _ in 0..channel_count {
        let id = r.i16()?;
        let length = r.u32()?;
        channels.push(PsdChannelInfo { id, length });
    }
    let sig = r.tag4()?;
    if &sig != b"8BIM" {
        return Err(format!(
            "PSD: firma blend layer attesa 8BIM, trovata {:?}",
            core::str::from_utf8(&sig).unwrap_or("????")
        ));
    }
    let key = r.tag4()?;
    let blend_mode = blend_key_name(&key);
    let opacity = r.u8()?;
    let clipping = r.u8()?;
    let flags = r.u8()?;
    // Bit 1 dei flags = layer nascosto (i layer visibili lo hanno a 0;
    // il bit 3 segnala solo il formato Photoshop >= 5).
    let visible = flags & 0x02 == 0;
    let _filler = r.u8()?;
    let extra_len = r.u32()? as usize;
    let extra_start = r.pos;
    let extra_end = extra_start
        .checked_add(extra_len)
        .filter(|e| *e <= section_end && *e <= r.data.len())
        .ok_or_else(|| "PSD: extra data layer oltre la sezione".to_owned())?;

    // Layer mask data e blending ranges: salta per lunghezza dichiarata.
    for _ in 0..2 {
        if r.pos + 4 > extra_end {
            return Err("PSD: extra data layer troncata (mask/blending)".to_owned());
        }
        let len = r.u32()? as usize;
        if r.pos + len > extra_end {
            return Err("PSD: mask/blending ranges oltre extra data".to_owned());
        }
        r.skip(len)?;
    }
    // Nome Pascal paddato a multiplo di 4 (lunghezza inclusa).
    if r.pos >= extra_end {
        return Err("PSD: nome layer mancante".to_owned());
    }
    let name_len = r.u8()? as usize;
    if r.pos + name_len > extra_end {
        return Err("PSD: nome layer oltre extra data".to_owned());
    }
    let mut name = decode_name(r.bytes(name_len)?);
    let total = 1 + name_len;
    let pad = (4 - total % 4) % 4;
    if r.pos + pad > extra_end {
        return Err("PSD: padding nome layer oltre extra data".to_owned());
    }
    r.skip(pad)?;

    // Additional layer info: blocchi sig(4)+key(4)+len(u32)+dati (pari).
    // Cerchiamo solo 'luni' (nome Unicode UTF-16BE); il resto si salta.
    while r.pos + 12 <= extra_end {
        let block_sig = r.tag4()?;
        if &block_sig != b"8BIM" && &block_sig != b"8B64" {
            break;
        }
        let block_key = r.tag4()?;
        let block_len = r.u32()? as usize;
        if r.pos + block_len > extra_end {
            break; // blocco malformato: non bloccare tutto il parse
        }
        if &block_key == b"luni" && block_len >= 4 {
            let data = &r.data[r.pos..r.pos + block_len];
            let count = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
            if 4 + count * 2 <= block_len {
                let units: Vec<u16> = (0..count)
                    .map(|i| u16::from_be_bytes([data[4 + 2 * i], data[5 + 2 * i]]))
                    .collect();
                if let Ok(s) = String::from_utf16(&units) {
                    let s = s.trim_end_matches('\0').to_owned();
                    if !s.is_empty() {
                        name = s;
                    }
                }
            }
        }
        r.seek(r.pos + block_len)?;
        if block_len % 2 == 1 && r.pos < extra_end {
            r.pos += 1;
        }
    }
    r.seek(extra_end)?;
    Ok(LayerRecord {
        name,
        top,
        left,
        bottom,
        right,
        blend_mode,
        opacity,
        visible,
        clipping,
        channels,
    })
}

/// Sezione layer and mask: record + dati canale per tutti i layer.
fn parse_layers(
    r: &mut Reader,
    section_len: usize,
    depth: u16,
    color_mode: u16,
) -> Result<Vec<PsdLayer>, String> {
    let section_end = r.pos + section_len;
    if section_end > r.data.len() {
        return Err("PSD troncato nella sezione layer and mask".to_owned());
    }
    if section_len == 0 {
        return Ok(Vec::new());
    }
    // Layer info: lunghezza (paddata a pari), poi conteggio i16
    // (negativo = primo canale alpha assoluta, conteggio = valore assoluto).
    if r.pos + 4 > section_end {
        return Err("PSD: layer info troncata".to_owned());
    }
    let layer_info_len = r.u32()? as usize;
    let layer_info_start = r.pos;
    let layer_info_end = layer_info_start + layer_info_len;
    if layer_info_end > section_end {
        return Err("PSD: layer info oltre la sezione layer and mask".to_owned());
    }
    let mut layers: Vec<PsdLayer> = Vec::new();
    if layer_info_len >= 2 {
        let raw_count = r.i16()?;
        let count = (raw_count as i32).unsigned_abs() as usize;
        if count > 10_000 {
            return Err(format!("PSD: {count} layer, non plausibile"));
        }
        let mut records = Vec::with_capacity(count);
        for _ in 0..count {
            records.push(parse_layer_record(r, layer_info_end)?);
        }
        // Dati canale: layer per layer, canale per canale, ognuno lungo
        // quanto dichiarato nel record (compressione inclusa).
        for record in records {
            let width = (record.right - record.left).max(0) as usize;
            let height = (record.bottom - record.top).max(0) as usize;
            if width.checked_mul(height).map_or(true, |n| n > 100_000_000) {
                return Err(format!(
                    "PSD: layer '{}' {width}x{height} troppo grande",
                    record.name
                ));
            }
            let mut planes: Vec<(i16, Vec<u8>)> = Vec::new();
            for channel in &record.channels {
                let len = channel.length as usize;
                if r.pos + len > layer_info_end {
                    return Err(format!(
                        "PSD: dati canale {} del layer '{}' oltre la layer info",
                        channel.id, record.name
                    ));
                }
                let slice = &r.data[r.pos..r.pos + len];
                // Decodifica solo colore/alpha; maschere (-2/-3) e
                // canali extra si saltano per lunghezza (le maschere
                // possono avere bounds diversi dal layer).
                let decodable = matches!(channel.id, -1 | 0 | 1 | 2)
                    && !(color_mode == 1 && matches!(channel.id, 1 | 2));
                if decodable && len >= 2 && width > 0 && height > 0 {
                    planes.push((
                        channel.id,
                        decode_layer_channel(slice, width, height, depth)?,
                    ));
                }
                r.seek(r.pos + len)?;
            }
            let image = if planes.is_empty() && (width == 0 || height == 0) {
                Some(RgbaImage::new(0, 0, [0.0, 0.0, 0.0, 0.0]))
            } else if planes.is_empty() {
                None
            } else {
                Some(assemble_image(width, height, color_mode, &planes))
            };
            layers.push(PsdLayer {
                name: record.name,
                top: record.top,
                left: record.left,
                bottom: record.bottom,
                right: record.right,
                blend_mode: record.blend_mode,
                opacity: record.opacity,
                visible: record.visible,
                clipping: record.clipping,
                channels: record.channels,
                image,
            });
        }
    }
    // Global layer mask info + additional info: non ci servono, salta
    // fino a fine sezione (dove inizia il composite).
    r.seek(section_end)?;
    Ok(layers)
}

// --------------------------------------------------------------- composite

/// Immagine composta finale: compressione u16, poi piani canale.
/// In RLE la tabella conteggi righe copre TUTTI i canali in sequenza
/// (channels*height u16), a differenza dei canali layer.
fn parse_composite(
    r: &mut Reader,
    width: u32,
    height: u32,
    channels: u16,
    depth: u16,
    color_mode: u16,
) -> Result<Option<RgbaImage>, String> {
    if r.remaining() == 0 {
        return Ok(None);
    }
    let (w, h) = (width as usize, height as usize);
    let samples = w * h;
    let bps = bytes_per_sample(depth);
    let compression = r.u16()?;
    // Canali utili: RGB -> 0,1,2 (+alpha se il 4° canale esiste);
    // Grayscale -> 0 (+alpha se 2°). Extra (spot ecc.) saltati.
    let wanted: &[i16] = match (color_mode, channels) {
        (1, 1) => &[0],
        (1, _) => &[0, -1],
        (_, 0..=3) => &[0, 1, 2],
        _ => &[0, 1, 2, -1],
    };
    let total_channels = channels as usize;
    let mut planes: Vec<(i16, Vec<u8>)> = Vec::new();
    match compression {
        0 => {
            for index in 0..total_channels {
                let need = samples * bps;
                let raw = r.bytes(need).map_err(|_| {
                    format!("PSD: composite raw troncato al canale {index}")
                })?;
                if let Some(id) = wanted.get(index) {
                    planes.push((*id, plane_to_u8(raw, depth, samples)));
                }
            }
        }
        1 => {
            let rows_total = total_channels * h;
            let mut counts = Vec::with_capacity(rows_total);
            for _ in 0..rows_total {
                counts.push(r.u16()? as usize);
            }
            for index in 0..total_channels {
                let mut raw: Vec<u8> = Vec::with_capacity(samples * bps);
                for row in 0..h {
                    let count = counts[index * h + row];
                    let slice = r.bytes(count).map_err(|_| {
                        format!("PSD: composite RLE troncato canale {index} riga {row}")
                    })?;
                    raw.extend_from_slice(&packbits_decode(slice, w * bps)?);
                }
                if let Some(id) = wanted.get(index) {
                    planes.push((*id, plane_to_u8(&raw, depth, samples)));
                }
            }
        }
        2 | 3 => {
            return Err(format!(
                "PSD: composite con compressione ZIP ({compression}) non supportato, solo raw (0) e RLE PackBits (1)"
            ))
        }
        other => return Err(format!("PSD: compressione composite sconosciuta {other}")),
    }
    Ok(Some(assemble_image(w, h, color_mode, &planes)))
}

// ------------------------------------------------------------------- parse

/// Parsa un PSD (versione 1) completo: header, layer con pixel,
/// composite e risoluzione. Vedi la documentazione del modulo per il
/// supporto esatto e i limiti dichiarati.
pub fn parse_psd(data: &[u8]) -> Result<PsdDocument, String> {
    let mut r = Reader::new(data);
    let sig = r.tag4().map_err(|_| "PSD troppo corto per l'header".to_owned())?;
    if &sig != b"8BPS" {
        return Err(format!(
            "non è un PSD: firma attesa 8BPS, trovata {:?}",
            core::str::from_utf8(&sig).unwrap_or("????")
        ));
    }
    let version = r.u16()?;
    if version == 2 {
        return Err(
            "PSB (PSD versione 2, file grandi) non supportato: esporta come PSD versione 1"
                .to_owned(),
        );
    }
    if version != 1 {
        return Err(format!("versione PSD sconosciuta: {version}"));
    }
    r.skip(6)?; // riservato
    let channels = r.u16()?;
    let height = r.u32()?;
    let width = r.u32()?;
    let depth = r.u16()?;
    let color_mode = r.u16()?;
    if channels == 0 || channels > 64 {
        return Err(format!("PSD: numero canali non plausibile: {channels}"));
    }
    if width == 0 || height == 0 || width > 30_000 || height > 30_000 {
        return Err(format!(
            "PSD: dimensioni {width}x{height} fuori range (1..=30000)"
        ));
    }
    if depth != 8 && depth != 16 {
        return Err(format!(
            "PSD: depth {depth} non supportata (solo 8, o 16 con byte alto)"
        ));
    }
    match color_mode {
        1 | 3 => {}
        0 => return Err("PSD: color mode Bitmap (0) non supportato".to_owned()),
        2 => return Err("PSD: color mode Indexed (2) non supportato".to_owned()),
        4 => return Err("PSD: color mode CMYK (4) non supportato, converti in RGB".to_owned()),
        7 => return Err("PSD: color mode Multichannel (7) non supportato".to_owned()),
        8 => return Err("PSD: color mode Duotone (8) non supportato".to_owned()),
        9 => return Err("PSD: color mode Lab (9) non supportato, converti in RGB".to_owned()),
        other => return Err(format!("PSD: color mode sconosciuto {other}")),
    }

    // Color mode data (palette/duotone): salta.
    let color_mode_len = r.u32()? as usize;
    r.skip(color_mode_len)
        .map_err(|_| "PSD troncato nella sezione color mode data".to_owned())?;

    // Image resources: salta, estrai resolution 1005.
    let resources_len = r.u32()? as usize;
    let resolution_dpi = parse_image_resources(&mut r, resources_len)?;

    // Layer and mask information.
    let layer_section_len = r.u32()? as usize;
    let layers = parse_layers(&mut r, layer_section_len, depth, color_mode)?;

    // Image data (composite planare).
    let composite = parse_composite(&mut r, width, height, channels, depth, color_mode)?;

    Ok(PsdDocument {
        width,
        height,
        channels,
        depth,
        color_mode,
        layers,
        composite,
        resolution_dpi,
    })
}

// ------------------------------------------------------------- layer->clip

/// Mappa il blend mode PSD ai nomi blend di VTool
/// (normal/screen/multiply/overlay/difference/add/softlight);
/// tutto il resto ricade su "normal".
fn vtool_blend(psd_blend: &str) -> &'static str {
    match psd_blend {
        "screen" => "screen",
        "multiply" => "multiply",
        "overlay" => "overlay",
        "difference" => "difference",
        "linear_dodge" => "add",
        "soft_light" => "softlight",
        _ => "normal",
    }
}

/// Converte un layer PSD in una clip timeline `Media`: nome del layer,
/// opacity costante `opacity/255`, posizione dai bounds (left/top in
/// pixel documento), blend mappato, `enabled = visible`.
/// `media_ref` resta vuoto: è il chiamante a collegare il file/asset
/// esportato dal layer (i pixel sono in `layer.image`).
pub fn psd_layer_to_clip(layer: &PsdLayer, id: u64, start: f32, duration: f32) -> Clip {
    let mut clip = Clip::new(id, &layer.name, ClipKind::Media, start, duration);
    clip.opacity = AnimProp::constant("opacity", layer.opacity as f32 / 255.0);
    clip.position_x = AnimProp::constant("position_x", layer.left as f32);
    clip.position_y = AnimProp::constant("position_y", layer.top as f32);
    clip.blend = vtool_blend(&layer.blend_mode).to_owned();
    clip.enabled = layer.visible;
    clip
}

// ------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    fn be16(v: u16) -> [u8; 2] {
        v.to_be_bytes()
    }
    fn be32(v: u32) -> [u8; 4] {
        v.to_be_bytes()
    }

    /// Costruisce un PSD sintetico byte-per-byte: 4x3 RGBA, resource
    /// 1005 a 72 dpi, 2 layer ("Base" raw 4x3 norm/255 visibile,
    /// "Glow" RLE 2x2 a (1,1) scrn/128 nascosto), composite raw.
    fn synthetic_psd() -> Vec<u8> {
        let mut out: Vec<u8> = Vec::new();
        // Header
        out.extend_from_slice(b"8BPS");
        out.extend_from_slice(&be16(1)); // versione
        out.extend_from_slice(&[0u8; 6]); // riservato
        out.extend_from_slice(&be16(4)); // canali RGBA
        out.extend_from_slice(&be32(3)); // height
        out.extend_from_slice(&be32(4)); // width
        out.extend_from_slice(&be16(8)); // depth
        out.extend_from_slice(&be16(3)); // RGB
        // Color mode data vuota
        out.extend_from_slice(&be32(0));
        // Image resources: un blocco 1005 (72 dpi)
        let mut res: Vec<u8> = Vec::new();
        res.extend_from_slice(b"8BIM");
        res.extend_from_slice(&be16(1005));
        res.extend_from_slice(&[0, 0]); // nome Pascal vuoto (2 byte)
        res.extend_from_slice(&be32(16));
        res.extend_from_slice(&be32(72 << 16)); // hRes fixed 16.16
        res.extend_from_slice(&be16(1)); // px/inch
        res.extend_from_slice(&be16(1)); // width unit
        res.extend_from_slice(&be32(72 << 16)); // vRes
        res.extend_from_slice(&be16(1));
        res.extend_from_slice(&be16(1));
        out.extend_from_slice(&be32(res.len() as u32));
        out.extend_from_slice(&res);

        // --- record layer ---
        let mut records: Vec<u8> = Vec::new();
        // Layer "Base": bounds 0,0..3,4, canali -1,0,1,2 raw (2+12=14)
        for v in [0i32, 0, 3, 4] {
            records.extend_from_slice(&be32(v as u32));
        }
        records.extend_from_slice(&be16(4));
        for id in [-1i16, 0, 1, 2] {
            records.extend_from_slice(&be16(id as u16));
            records.extend_from_slice(&be32(14));
        }
        records.extend_from_slice(b"8BIMnorm");
        records.extend_from_slice(&[255, 0, 0x08, 0]); // opacity, clipping, flags visibile, filler
        // extra: mask(4) + blending(4) + nome Pascal "Base" paddato a 8
        let mut extra: Vec<u8> = Vec::new();
        extra.extend_from_slice(&be32(0));
        extra.extend_from_slice(&be32(0));
        extra.push(4);
        extra.extend_from_slice(b"Base");
        extra.extend_from_slice(&[0, 0, 0]); // 1+4=5 -> pad a 8
        records.extend_from_slice(&be32(extra.len() as u32));
        records.extend_from_slice(&extra);
        // Layer "Glow": bounds top1 left1 bottom3 right3 (2x2),
        // canali 0,1,2,-1 RLE (lunghezza 11 ciascuno, vedi sotto)
        for v in [1i32, 1, 3, 3] {
            records.extend_from_slice(&be32(v as u32));
        }
        records.extend_from_slice(&be16(4));
        for id in [0i16, 1, 2, -1] {
            records.extend_from_slice(&be16(id as u16));
            records.extend_from_slice(&be32(11));
        }
        records.extend_from_slice(b"8BIMscrn");
        records.extend_from_slice(&[128, 0, 0x0A, 0]); // opacity 128, flags nascosto
        let mut extra: Vec<u8> = Vec::new();
        extra.extend_from_slice(&be32(0));
        extra.extend_from_slice(&be32(0));
        extra.push(4);
        extra.extend_from_slice(b"Glow");
        extra.extend_from_slice(&[0, 0, 0]);
        records.extend_from_slice(&be32(extra.len() as u32));
        records.extend_from_slice(&extra);

        // --- dati canale ---
        let mut channel_data: Vec<u8> = Vec::new();
        // Base raw: alpha 255.., R=10.., G=20.., B=30.. (12 px)
        for base in [255u8, 10, 20, 30] {
            channel_data.extend_from_slice(&be16(0)); // raw
            for i in 0..12u8 {
                channel_data.push(if base == 255 { 255 } else { base + i });
            }
        }
        // Glow RLE 2x2 per canale: riga0 = [v,v] (repeat: 0xFF,v),
        // riga1 = [v+1,v+2] (literal: 0x01,v+1,v+2).
        // Lunghezza: compressione2 + conteggi4 + riga0 2 + riga1 3 = 11.
        for v in [200u8, 100, 50, 255] {
            channel_data.extend_from_slice(&be16(1)); // RLE
            channel_data.extend_from_slice(&be16(2)); // riga0 compressa
            channel_data.extend_from_slice(&be16(3)); // riga1 compressa
            channel_data.extend_from_slice(&[0xFF, v]);
            if v == 255 {
                channel_data.extend_from_slice(&[0x01, 254, 253]);
            } else {
                channel_data.extend_from_slice(&[0x01, v + 1, v + 2]);
            }
        }

        // Layer info: conteggio + record + dati canale, paddata a pari.
        let mut layer_info: Vec<u8> = Vec::new();
        layer_info.extend_from_slice(&be16(2));
        layer_info.extend_from_slice(&records);
        layer_info.extend_from_slice(&channel_data);
        if layer_info.len() % 2 == 1 {
            layer_info.push(0);
        }
        // Sezione layer and mask: layer info (con lunghezza) e basta.
        let section_len = 4 + layer_info.len();
        out.extend_from_slice(&be32(section_len as u32));
        out.extend_from_slice(&be32(layer_info.len() as u32));
        out.extend_from_slice(&layer_info);

        // Composite raw planare RGBA 4x3: R=1.., G=101.., B=201.., A=255
        out.extend_from_slice(&be16(0));
        for base in [1u8, 101, 201] {
            for i in 0..12u8 {
                out.push(base + i);
            }
        }
        out.extend_from_slice(&[255u8; 12]);
        out
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 0.01
    }

    #[test]
    fn parse_synthetic_two_layers_and_composite() {
        let doc = parse_psd(&synthetic_psd()).expect("parse PSD sintetico");
        assert_eq!((doc.width, doc.height), (4, 3));
        assert_eq!((doc.channels, doc.depth, doc.color_mode), (4, 8, 3));
        assert_eq!(doc.resolution_dpi, Some(72.0));
        assert_eq!(doc.layers.len(), 2);

        let base = &doc.layers[0];
        assert_eq!(base.name, "Base");
        assert_eq!((base.top, base.left, base.bottom, base.right), (0, 0, 3, 4));
        assert_eq!(base.blend_mode, "normal");
        assert_eq!(base.opacity, 255);
        assert!(base.visible);
        assert_eq!(base.channels.len(), 4);
        assert_eq!(base.channels[0].id, -1);
        let img = base.image.as_ref().expect("pixel Base");
        assert_eq!((img.width, img.height), (4, 3));
        // Pixel (0,0): R10 G20 B30 A255; pixel (3,2) indice 11: +11.
        assert!(close(img.pixels[0][0], 10.0 / 255.0));
        assert!(close(img.pixels[0][1], 20.0 / 255.0));
        assert!(close(img.pixels[0][2], 30.0 / 255.0));
        assert!(close(img.pixels[0][3], 1.0));
        assert!(close(img.pixels[11][0], 21.0 / 255.0));

        let glow = &doc.layers[1];
        assert_eq!(glow.name, "Glow");
        assert_eq!((glow.top, glow.left, glow.bottom, glow.right), (1, 1, 3, 3));
        assert_eq!(glow.blend_mode, "screen");
        assert_eq!(glow.opacity, 128);
        assert!(!glow.visible);
        let img = glow.image.as_ref().expect("pixel Glow RLE");
        assert_eq!((img.width, img.height), (2, 2));
        // (0,0): R200 G100 B50 A255; (1,1): R202 G102 B52 A253.
        assert!(close(img.pixels[0][0], 200.0 / 255.0));
        assert!(close(img.pixels[0][1], 100.0 / 255.0));
        assert!(close(img.pixels[0][2], 50.0 / 255.0));
        assert!(close(img.pixels[3][0], 202.0 / 255.0));
        assert!(close(img.pixels[3][3], 253.0 / 255.0));

        let comp = doc.composite.as_ref().expect("composite");
        assert_eq!((comp.width, comp.height), (4, 3));
        assert!(close(comp.pixels[0][0], 1.0 / 255.0));
        assert!(close(comp.pixels[0][1], 101.0 / 255.0));
        assert!(close(comp.pixels[0][2], 201.0 / 255.0));
        assert!(close(comp.pixels[11][0], 12.0 / 255.0));
        assert!(close(comp.pixels[11][3], 1.0));
    }

    #[test]
    fn layer_to_clip_maps_opacity_position_blend() {
        let doc = parse_psd(&synthetic_psd()).unwrap();
        let clip = psd_layer_to_clip(&doc.layers[1], 42, 1.5, 4.0);
        assert_eq!(clip.id, 42);
        assert_eq!(clip.name, "Glow");
        assert_eq!(clip.kind, ClipKind::Media);
        assert_eq!(clip.media_ref, "");
        assert_eq!(clip.blend, "screen");
        assert!(!clip.enabled); // layer nascosto
        assert!(close(clip.opacity.value_at(0.0), 128.0 / 255.0));
        assert!(close(clip.position_x.value_at(0.0), 1.0));
        assert!(close(clip.position_y.value_at(0.0), 1.0));
        assert!(close(clip.start, 1.5) && close(clip.duration, 4.0));
    }

    #[test]
    fn packbits_literal_repeat_noop_and_errors() {
        // literal 3 byte, noop, repeat 4x 0xAB, literal 1
        let data = [2u8, 10, 20, 30, 0x80, 0xFD, 0xAB, 0, 99];
        let out = packbits_decode(&data, 8).unwrap();
        assert_eq!(out, vec![10, 20, 30, 0xAB, 0xAB, 0xAB, 0xAB, 99]);
        assert!(packbits_decode(&[2, 10], 3).is_err()); // literal troncato
        assert!(packbits_decode(&[0xFF], 2).is_err()); // repeat senza byte
        assert!(packbits_decode(&[5, 1, 2, 3, 4, 5, 6], 3).is_err()); // supera expected
        assert!(packbits_decode(&[], 1).is_err());
        assert_eq!(packbits_decode(&[], 0).unwrap(), Vec::<u8>::new());
    }

    #[test]
    fn invalid_header_psb_and_color_mode_rejected() {
        assert!(parse_psd(b"").is_err());
        assert!(parse_psd(b"NOPE....").is_err());
        let mut psb = synthetic_psd();
        psb[5] = 2; // versione 2 = PSB
        let err = parse_psd(&psb).unwrap_err();
        assert!(err.contains("PSB"), "{err}");
        let mut cmyk = synthetic_psd();
        cmyk[25] = 4; // color mode CMYK (ultimo byte header)
        let err = parse_psd(&cmyk).unwrap_err();
        assert!(err.contains("CMYK"), "{err}");
        let mut depth32 = synthetic_psd();
        depth32[23] = 32; // depth u16 a offset 22..24
        assert!(parse_psd(&depth32).is_err());
    }

    #[test]
    fn truncated_never_panics() {
        let full = synthetic_psd();
        // Ogni prefisso: Ok o Err, mai panic.
        for cut in 0..full.len() {
            let _ = parse_psd(&full[..cut]);
        }
        // Tagli a metà sezione devono essere errori, non successi vuoti.
        assert!(parse_psd(&full[..40]).is_err());
        assert!(parse_psd(&full[..full.len() - 5]).is_err());
        // Byte corrotti in punti strutturali: niente panic.
        for pos in (0..full.len()).step_by(7) {
            let mut bad = full.clone();
            bad[pos] ^= 0xFF;
            let _ = parse_psd(&bad);
        }
    }

    #[test]
    fn grayscale_no_layers_composite_only() {
        let mut out: Vec<u8> = Vec::new();
        out.extend_from_slice(b"8BPS");
        out.extend_from_slice(&be16(1));
        out.extend_from_slice(&[0u8; 6]);
        out.extend_from_slice(&be16(1)); // 1 canale
        out.extend_from_slice(&be32(1)); // height
        out.extend_from_slice(&be32(2)); // width
        out.extend_from_slice(&be16(8));
        out.extend_from_slice(&be16(1)); // grayscale
        out.extend_from_slice(&be32(0)); // color mode data
        out.extend_from_slice(&be32(0)); // resources
        out.extend_from_slice(&be32(0)); // layer and mask vuota
        out.extend_from_slice(&be16(0)); // composite raw
        out.extend_from_slice(&[64, 192]);
        let doc = parse_psd(&out).unwrap();
        assert!(doc.layers.is_empty());
        assert_eq!(doc.resolution_dpi, None);
        let comp = doc.composite.unwrap();
        assert!(close(comp.pixels[0][0], 64.0 / 255.0));
        assert!(close(comp.pixels[0][1], 64.0 / 255.0));
        assert!(close(comp.pixels[1][2], 192.0 / 255.0));
        assert!(close(comp.pixels[1][3], 1.0));
    }
}
