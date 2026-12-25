//! Probe media originale VTool (MIT), zero dipendenze, core+alloc.
//!
//! Riconoscimento e metadati da header: PNG (IHDR), JPEG (scan marker
//! fino a SOF0/SOF1/SOF2), PPM P6/P3, WAV RIFF (fmt/data). Lettura
//! campioni WAV PCM16, waveform peaks da WAV, thumbnail box-downscale,
//! decode PPM P6 in RgbaImage. Niente decode PNG/JPEG/video: solo
//! probe dichiarati, la decodifica vera resta ai backend esterni.
//! Nessun codice copiato da Venturi (GPL-3.0) o altri progetti.

use alloc::{format, string::String, vec::Vec};
use crate::audio;
use crate::{clamp01, RgbaImage};

#[derive(Clone, Debug, Default, PartialEq)]
pub struct MediaInfo {
    pub kind: String,
    pub width: u32,
    pub height: u32,
    pub duration_s: f32,
    pub sample_rate: u32,
    pub channels: u32,
    pub bit_depth: u32,
}

fn be16(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_be_bytes([*b.get(at)?, *b.get(at + 1)?]))
}
fn be32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes([*b.get(at)?, *b.get(at + 1)?,
                             *b.get(at + 2)?, *b.get(at + 3)?]))
}
fn le16(b: &[u8], at: usize) -> Option<u16> {
    Some(u16::from_le_bytes([*b.get(at)?, *b.get(at + 1)?]))
}
fn le32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_le_bytes([*b.get(at)?, *b.get(at + 1)?,
                             *b.get(at + 2)?, *b.get(at + 3)?]))
}

/// PNG: firma 8 byte + chunk IHDR (larghezza, altezza, bit depth,
/// color type -> canali). Non decodifica IDAT.
pub fn probe_png(bytes: &[u8]) -> Result<MediaInfo, String> {
    const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
    if bytes.len() < 33 || bytes[..8] != SIG {
        return Err("non è un PNG (firma mancante o file troppo corto)".into());
    }
    if &bytes[12..16] != b"IHDR" {
        return Err("PNG senza IHDR come primo chunk".into());
    }
    let width = be32(bytes, 16).unwrap_or(0);
    let height = be32(bytes, 20).unwrap_or(0);
    let bit_depth = bytes[24] as u32;
    let channels = match bytes[25] {
        0 => 1, // grayscale
        2 => 3, // RGB
        3 => 1, // palette
        4 => 2, // gray+alpha
        6 => 4, // RGBA
        other => return Err(format!("PNG color type {other} sconosciuto")),
    };
    if width == 0 || height == 0 {
        return Err("PNG con dimensioni zero".into());
    }
    Ok(MediaInfo { kind: "png".into(), width, height, duration_s: 0.0,
                   sample_rate: 0, channels, bit_depth })
}

/// JPEG: scan dei marker fino a SOF0/SOF1/SOF2 (baseline/extended/
/// progressive), da cui precisione, dimensioni e componenti.
/// Non decodifica i dati entropici.
pub fn probe_jpeg(bytes: &[u8]) -> Result<MediaInfo, String> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return Err("non è un JPEG (SOI FFD8 mancante)".into());
    }
    let mut i = 2usize;
    while i + 1 < bytes.len() {
        if bytes[i] != 0xFF {
            return Err(format!("JPEG: atteso marker a offset {i}"));
        }
        // salta padding FF ripetuti
        let mut marker = bytes[i + 1];
        let mut advance = 2usize;
        while marker == 0xFF && i + advance < bytes.len() {
            marker = bytes[i + advance];
            advance += 1;
        }
        i += advance;
        match marker {
            0xD8 | 0x01 | 0xD0..=0xD7 => continue, // standalone, no payload
            0xD9 => break,                          // EOI senza SOF
            0xDA => return Err("JPEG: SOS prima di SOF".into()),
            0xC0 | 0xC1 | 0xC2 => {
                // payload: len(2) precision(1) height(2) width(2) comp(1)
                let precision = *bytes.get(i + 2)
                    .ok_or("JPEG SOF troncato")? as u32;
                let height = be16(bytes, i + 3)
                    .ok_or("JPEG SOF troncato")? as u32;
                let width = be16(bytes, i + 5)
                    .ok_or("JPEG SOF troncato")? as u32;
                let channels = *bytes.get(i + 7)
                    .ok_or("JPEG SOF troncato")? as u32;
                if width == 0 || height == 0 {
                    return Err("JPEG con dimensioni zero".into());
                }
                return Ok(MediaInfo {
                    kind: "jpeg".into(), width, height, duration_s: 0.0,
                    sample_rate: 0, channels, bit_depth: precision });
            }
            _ => {
                let len = be16(bytes, i)
                    .ok_or("JPEG: segmento troncato")? as usize;
                if len < 2 {
                    return Err("JPEG: lunghezza segmento non valida".into());
                }
                i += len;
            }
        }
    }
    Err("JPEG: nessun marker SOF trovato".into())
}

/// Token header PPM: salta whitespace e commenti `#...`. Ritorna
/// (token, offset subito dopo il token).
fn ppm_token(bytes: &[u8], mut at: usize) -> Option<(String, usize)> {
    loop {
        while at < bytes.len() && bytes[at].is_ascii_whitespace() { at += 1; }
        if at < bytes.len() && bytes[at] == b'#' {
            while at < bytes.len() && bytes[at] != b'\n' { at += 1; }
        } else {
            break;
        }
    }
    let start = at;
    while at < bytes.len() && !bytes[at].is_ascii_whitespace()
        && bytes[at] != b'#' {
        at += 1;
    }
    if start == at { return None; }
    Some((String::from_utf8_lossy(&bytes[start..at]).into_owned(), at))
}
fn ppm_header(bytes: &[u8]) -> Result<(bool, u32, u32, u32, usize), String> {
    let (magic, mut at) = ppm_token(bytes, 0)
        .ok_or("PPM vuoto")?;
    let binary = match magic.as_str() {
        "P6" => true,
        "P3" => false,
        _ => return Err(format!("non è un PPM P6/P3 (magic '{magic}')")),
    };
    let mut nums = [0u32; 3];
    for n in nums.iter_mut() {
        let (tok, next) = ppm_token(bytes, at)
            .ok_or("PPM: header incompleto")?;
        *n = tok.parse::<u32>()
            .map_err(|_| format!("PPM: valore header non numerico '{tok}'"))?;
        at = next;
    }
    if nums[0] == 0 || nums[1] == 0 || nums[2] == 0 {
        return Err("PPM con dimensioni/maxval zero".into());
    }
    Ok((binary, nums[0], nums[1], nums[2], at))
}
pub fn probe_ppm(bytes: &[u8]) -> Result<MediaInfo, String> {
    let (_, width, height, maxval, _) = ppm_header(bytes)?;
    Ok(MediaInfo { kind: "ppm".into(), width, height, duration_s: 0.0,
                   sample_rate: 0, channels: 3,
                   bit_depth: if maxval <= 255 { 8 } else { 16 } })
}

/// Decode PPM binario P6 (maxval <= 255) in RgbaImage alpha 1.
/// Dopo maxval ci deve essere esattamente un byte whitespace prima
/// dei dati, come da specifica Netpbm (gestito anche CRLF).
pub fn ppm_to_image(bytes: &[u8]) -> Result<RgbaImage, String> {
    let (binary, width, height, maxval, mut at) = ppm_header(bytes)?;
    if !binary {
        return Err("ppm_to_image supporta solo P6 binario".into());
    }
    if maxval > 255 {
        return Err(format!("PPM maxval {maxval} > 255 non supportato"));
    }
    // un solo delimitatore whitespace (CRLF conta come uno)
    if at < bytes.len() && bytes[at] == b'\r'
        && at + 1 < bytes.len() && bytes[at + 1] == b'\n' {
        at += 2;
    } else if at < bytes.len() && bytes[at].is_ascii_whitespace() {
        at += 1;
    }
    let needed = (width as usize) * (height as usize) * 3;
    let data = bytes.get(at..at + needed)
        .ok_or_else(|| format!(
            "PPM troncato: servono {needed} byte dati, disponibili {}",
            bytes.len().saturating_sub(at)))?;
    let scale = 1.0 / maxval as f32;
    let mut img = RgbaImage::new(width, height, [0.0, 0.0, 0.0, 1.0]);
    for i in 0..(width as usize * height as usize) {
        img.pixels[i] = [data[i * 3] as f32 * scale,
                         data[i * 3 + 1] as f32 * scale,
                         data[i * 3 + 2] as f32 * scale, 1.0];
    }
    Ok(img)
}

// ---------- WAV ----------

struct WavParts {
    audio_format: u16,
    channels: u32,
    sample_rate: u32,
    bit_depth: u32,
    data_start: usize,
    data_len: usize,
}
fn wav_parts(bytes: &[u8]) -> Result<WavParts, String> {
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF"
        || &bytes[8..12] != b"WAVE" {
        return Err("non è un WAV RIFF/WAVE".into());
    }
    let mut fmt: Option<(u16, u32, u32, u32)> = None;
    let mut data: Option<(usize, usize)> = None;
    let mut i = 12usize;
    while i + 8 <= bytes.len() {
        let id = &bytes[i..i + 4];
        let size = le32(bytes, i + 4).unwrap_or(0) as usize;
        let body = i + 8;
        if id == b"fmt " {
            if size < 16 || body + 16 > bytes.len() {
                return Err("WAV: chunk fmt troncato".into());
            }
            fmt = Some((
                le16(bytes, body).unwrap_or(0),
                le16(bytes, body + 2).unwrap_or(0) as u32,
                le32(bytes, body + 4).unwrap_or(0),
                le16(bytes, body + 14).unwrap_or(0) as u32));
        } else if id == b"data" {
            data = Some((body, size.min(bytes.len().saturating_sub(body))));
        }
        // chunk allineati a byte pari
        i = body + size + (size % 2);
    }
    let (audio_format, channels, sample_rate, bit_depth) =
        fmt.ok_or("WAV: chunk fmt mancante")?;
    let (data_start, data_len) = data.ok_or("WAV: chunk data mancante")?;
    if channels == 0 || sample_rate == 0 || bit_depth == 0 {
        return Err("WAV: canali/sample-rate/bit-depth zero".into());
    }
    Ok(WavParts { audio_format, channels, sample_rate, bit_depth,
                  data_start, data_len })
}
pub fn probe_wav(bytes: &[u8]) -> Result<MediaInfo, String> {
    let w = wav_parts(bytes)?;
    let bytes_per_frame = (w.channels * w.bit_depth / 8).max(1);
    let frames = w.data_len as u32 / bytes_per_frame;
    Ok(MediaInfo {
        kind: "wav".into(), width: 0, height: 0,
        duration_s: frames as f32 / w.sample_rate as f32,
        sample_rate: w.sample_rate, channels: w.channels,
        bit_depth: w.bit_depth })
}

/// Campioni WAV PCM16 normalizzati [-1,1], INTERLEAVED per canale
/// (stereo: L,R,L,R,...). Ritorna (campioni, sample_rate, canali).
/// Formati diversi da PCM 16 bit: errore chiaro.
pub fn wav_pcm16_samples(bytes: &[u8])
    -> Result<(Vec<f32>, u32, u32), String> {
    let w = wav_parts(bytes)?;
    if w.audio_format != 1 {
        return Err(format!(
            "WAV formato {} non PCM (supportato solo PCM=1)",
            w.audio_format));
    }
    if w.bit_depth != 16 {
        return Err(format!(
            "WAV {} bit non supportato (solo PCM16)", w.bit_depth));
    }
    let count = w.data_len / 2;
    let mut samples = Vec::with_capacity(count);
    for i in 0..count {
        let v = le16(bytes, w.data_start + i * 2).unwrap_or(0) as i16;
        samples.push(v as f32 / 32768.0);
    }
    Ok((samples, w.sample_rate, w.channels))
}

/// Peaks waveform da WAV PCM16: i canali vengono mediati a mono,
/// poi bucket (min,max) come audio::peaks.
pub fn waveform_peaks_from_wav(bytes: &[u8], buckets: usize)
    -> Result<Vec<(f32, f32)>, String> {
    let (samples, _, channels) = wav_pcm16_samples(bytes)?;
    let ch = channels.max(1) as usize;
    if ch == 1 {
        return Ok(audio::peaks(&samples, buckets));
    }
    let mono: Vec<f32> = samples.chunks(ch)
        .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
        .collect();
    Ok(audio::peaks(&mono, buckets))
}

/// Dispatch per magic bytes: PNG, JPEG, PPM, WAV.
pub fn probe(bytes: &[u8]) -> Result<MediaInfo, String> {
    if bytes.len() >= 8 && bytes[..8] == [137, 80, 78, 71, 13, 10, 26, 10] {
        probe_png(bytes)
    } else if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xD8 {
        probe_jpeg(bytes)
    } else if bytes.len() >= 4 && &bytes[0..4] == b"RIFF" {
        probe_wav(bytes)
    } else if bytes.len() >= 2 && &bytes[0..2] == b"P6"
        || bytes.len() >= 2 && &bytes[0..2] == b"P3" {
        probe_ppm(bytes)
    } else {
        Err("formato non riconosciuto (supportati probe PNG/JPEG/PPM/WAV)"
            .into())
    }
}

// ---------- thumbnail ----------

/// Miniatura proporzionale entro (max_w, max_h) con box downscale
/// (media dell'area sorgente di ogni pixel destinazione).
/// Se l'immagine già entra, ritorna una copia invariata (mai upscale).
pub fn thumbnail(img: &RgbaImage, max_w: u32, max_h: u32) -> RgbaImage {
    if img.width == 0 || img.height == 0 || max_w == 0 || max_h == 0 {
        return img.clone();
    }
    if img.width <= max_w && img.height <= max_h {
        return img.clone();
    }
    let scale = (max_w as f32 / img.width as f32)
        .min(max_h as f32 / img.height as f32);
    let out_w = ((img.width as f32 * scale).round() as u32).clamp(1, max_w);
    let out_h = ((img.height as f32 * scale).round() as u32).clamp(1, max_h);
    let mut out = RgbaImage::new(out_w, out_h, [0.0; 4]);
    for y in 0..out_h {
        let y0 = y * img.height / out_h;
        let y1 = (((y + 1) * img.height / out_h).max(y0 + 1))
            .min(img.height);
        for x in 0..out_w {
            let x0 = x * img.width / out_w;
            let x1 = (((x + 1) * img.width / out_w).max(x0 + 1))
                .min(img.width);
            let mut acc = [0.0f32; 4];
            let mut n = 0.0f32;
            for sy in y0..y1 {
                for sx in x0..x1 {
                    let p = img.get(sx as i32, sy as i32);
                    for c in 0..4 { acc[c] += p[c]; }
                    n += 1.0;
                }
            }
            for c in 0..4 { acc[c] = clamp01(acc[c] / n.max(1.0)); }
            out.set(x, y, acc);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    fn make_wav(samples_i16: &[i16], channels: u16, sample_rate: u32)
        -> Vec<u8> {
        let data_len = (samples_i16.len() * 2) as u32;
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_len).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());       // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&(sample_rate * channels as u32 * 2)
            .to_le_bytes());
        out.extend_from_slice(&(channels * 2).to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_len.to_le_bytes());
        for s in samples_i16 { out.extend_from_slice(&s.to_le_bytes()); }
        out
    }
    #[test]
    fn probe_png_from_encoder_and_dispatch() {
        let img = RgbaImage::new(24, 18, [0.5, 0.25, 0.75, 1.0]);
        let png = img.to_png();
        let info = probe(&png).unwrap();
        assert_eq!(info.kind, "png");
        assert_eq!((info.width, info.height), (24, 18));
        assert_eq!(info.channels, 4);
        assert_eq!(info.bit_depth, 8);
        assert!(probe_png(b"not a png at all........").is_err());
        assert!(probe(b"\x00\x01\x02\x03").is_err());
    }
    #[test]
    fn probe_jpeg_synthetic_sof() {
        // SOI, APP0 (JFIF), DQT finto, SOF0 640x480 3 componenti, EOI
        let mut jpg = vec![0xFF, 0xD8];
        jpg.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x10]);
        jpg.extend_from_slice(b"JFIF\0");
        jpg.extend_from_slice(&[0u8; 9]);
        jpg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x06, 0, 1, 2, 3]);
        jpg.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 8]);
        jpg.extend_from_slice(&480u16.to_be_bytes());
        jpg.extend_from_slice(&640u16.to_be_bytes());
        jpg.push(3);
        jpg.extend_from_slice(&[1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        jpg.extend_from_slice(&[0xFF, 0xD9]);
        let info = probe(&jpg).unwrap();
        assert_eq!(info.kind, "jpeg");
        assert_eq!((info.width, info.height), (640, 480));
        assert_eq!(info.channels, 3);
        assert_eq!(info.bit_depth, 8);
        assert!(probe_jpeg(&[0xFF, 0xD8, 0xFF, 0xD9]).is_err());
    }
    #[test]
    fn ppm_roundtrip_and_probe() {
        let mut img = RgbaImage::new(4, 3, [0.0, 0.0, 0.0, 1.0]);
        img.set(1, 1, [1.0, 0.5, 0.0, 1.0]);
        img.set(3, 2, [0.25, 0.75, 1.0, 1.0]);
        let ppm = img.to_ppm();
        let info = probe(&ppm).unwrap();
        assert_eq!((info.kind.as_str(), info.width, info.height),
                   ("ppm", 4, 3));
        let back = ppm_to_image(&ppm).unwrap();
        let p = back.get(1, 1);
        assert!((p[0] - 1.0).abs() < 0.01 && (p[1] - 0.5).abs() < 0.01);
        // header con commento
        let mut commented = b"P6\n# ciao\n2 1\n255\n".to_vec();
        commented.extend_from_slice(&[255, 0, 0, 0, 255, 0]);
        let img2 = ppm_to_image(&commented).unwrap();
        assert_eq!(img2.get(0, 0), [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(img2.get(1, 0), [0.0, 1.0, 0.0, 1.0]);
        assert!(ppm_to_image(b"P3\n1 1\n255\n0 0 0\n").is_err());
        assert!(ppm_to_image(b"P6\n4 4\n255\n\x00\x00").is_err());
    }
    #[test]
    fn wav_probe_samples_and_peaks() {
        // stereo: L=+0.5 costante, R=-0.5 costante, 8000 frame @8kHz = 1s
        let mut interleaved = Vec::new();
        for _ in 0..8000 {
            interleaved.push(16384i16);
            interleaved.push(-16384i16);
        }
        let wav = make_wav(&interleaved, 2, 8000);
        let info = probe(&wav).unwrap();
        assert_eq!(info.kind, "wav");
        assert_eq!(info.channels, 2);
        assert_eq!(info.sample_rate, 8000);
        assert!((info.duration_s - 1.0).abs() < 0.01);
        let (samples, sr, ch) = wav_pcm16_samples(&wav).unwrap();
        assert_eq!((sr, ch), (8000, 2));
        assert!((samples[0] - 0.5).abs() < 0.001);
        assert!((samples[1] + 0.5).abs() < 0.001);
        // mono mix L+R = 0 -> peaks piatti
        let peaks = waveform_peaks_from_wav(&wav, 16).unwrap();
        assert_eq!(peaks.len(), 16);
        assert!(peaks.iter().all(|(mn, mx)| mn.abs() < 0.001
                                 && mx.abs() < 0.001));
        let mono = make_wav(&[0, 32767, -32768, 0], 1, 44100);
        let peaks2 = waveform_peaks_from_wav(&mono, 2).unwrap();
        assert!(peaks2[0].1 > 0.99 && peaks2[1].0 < -0.99);
        assert!(probe_wav(b"RIFFxxxxNOPE").is_err());
    }
    #[test]
    fn thumbnail_proportional_box_average() {
        // metà sinistra bianca, metà destra nera
        let mut img = RgbaImage::new(100, 50, [0.0, 0.0, 0.0, 1.0]);
        for y in 0..50 {
            for x in 0..50 { img.set(x, y, [1.0, 1.0, 1.0, 1.0]); }
        }
        let thumb = thumbnail(&img, 20, 20);
        assert_eq!((thumb.width, thumb.height), (20, 10));
        assert!(thumb.get(2, 5)[0] > 0.95);
        assert!(thumb.get(17, 5)[0] < 0.05);
        // già piccola: invariata, mai upscale
        let small = thumbnail(&img, 200, 200);
        assert_eq!((small.width, small.height), (100, 50));
        // media box: checker 2x2 -> 1x1 grigio 0.5
        let mut check = RgbaImage::new(2, 2, [0.0, 0.0, 0.0, 1.0]);
        check.set(0, 0, [1.0, 1.0, 1.0, 1.0]);
        check.set(1, 1, [1.0, 1.0, 1.0, 1.0]);
        let one = thumbnail(&check, 1, 1);
        assert!((one.get(0, 0)[0] - 0.5).abs() < 0.01);
    }
}
