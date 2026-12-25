//! Ponte C ABI verso la libreria nativa `vtool_ffi`
//! (`native/include/vtool_ffi.h`, contratto condiviso):
//!
//! ```c
//! const char *vtool_ffi_version(void);                       // "6.5.1.0"
//! int vtool_ffi_composite_demo(uint8_t *rgba_out,
//!                              int width, int height, float time_s);
//! int vtool_ffi_fx_apply(uint8_t *rgba, int width, int height,
//!                        const char *effect, float amount);
//! int vtool_ffi_psd_info(const uint8_t *data, size_t len,
//!                        uint8_t *json_out, size_t json_cap);
//! ```
//!
//! Convenzioni assunte dal contratto: ritorno `0` = successo, `< 0` =
//! errore; `vtool_ffi_psd_info` scrive JSON terminato da NUL in
//! `json_out` (se ritorna `> 0` viene interpretato come numero di byte
//! scritti). Buffer RGBA8 row-major, 4 byte per pixel.
//!
//! # Linking (NON attivo di default)
//!
//! Le dichiarazioni `extern "C"` esistono solo con la feature `ffi` e
//! portano `#[link(name = "vtool_ffi")]`. Per linkare davvero serve:
//! 1. compilare la libreria nativa da `native/` (CMake) ottenendo
//!    `libvtool_ffi.a` / `vtool_ffi.lib` / equivalente;
//! 2. dire al linker dove trovarla, es.
//!    `RUSTFLAGS="-L native=<path>/native/build" cargo build --features ffi`
//!    (oppure un build script del crate finale che emetta
//!    `cargo:rustc-link-search`).
//!
//! Senza feature `ffi` il crate compila e testa sempre: le stesse API
//! pubbliche ritornano `Err("feature ffi non abilitata / libreria
//! nativa non linkata")` (`ffi_version` ritorna `None`). Non fingiamo
//! che la libreria nativa sia linkata di default: non lo è.
//!
//! Le conversioni pixel f32<->u8 sono funzioni pure sempre disponibili
//! e testate, indipendenti dal linking.

use crate::RgbaImage;
use alloc::format;
use alloc::string::String;
#[cfg(feature = "ffi")]
use alloc::vec;
use alloc::vec::Vec;

#[cfg(feature = "ffi")]
use alloc::borrow::ToOwned;

/// Messaggio unico per il percorso senza feature/libreria.
pub const FFI_UNAVAILABLE: &str = "feature ffi non abilitata / libreria nativa non linkata";

// ------------------------------------------------------- conversioni pure

/// Converte un'immagine float RGBA (0..1, clampata) in byte RGBA8
/// row-major, arrotondando al più vicino.
pub fn rgba_f32_to_u8(img: &RgbaImage) -> Vec<u8> {
    let mut out = Vec::with_capacity(img.pixels.len() * 4);
    for px in &img.pixels {
        for channel in px {
            let v = if channel.is_finite() {
                channel.clamp(0.0, 1.0)
            } else {
                0.0
            };
            out.push((v * 255.0 + 0.5) as u8);
        }
    }
    out
}

/// Converte byte RGBA8 row-major in immagine float. Errore se la
/// lunghezza non è esattamente `width*height*4`.
pub fn rgba_u8_to_f32(data: &[u8], width: u32, height: u32) -> Result<RgbaImage, String> {
    let pixels = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| format!("dimensioni {width}x{height} overflow"))?;
    let expected = pixels
        .checked_mul(4)
        .ok_or_else(|| format!("dimensioni {width}x{height} overflow"))?;
    if data.len() != expected {
        return Err(format!(
            "buffer RGBA8 di {} byte, attesi {expected} per {width}x{height}",
            data.len()
        ));
    }
    let mut img = RgbaImage::new(width, height, [0.0, 0.0, 0.0, 1.0]);
    for (i, chunk) in data.chunks_exact(4).enumerate() {
        img.pixels[i] = [
            chunk[0] as f32 / 255.0,
            chunk[1] as f32 / 255.0,
            chunk[2] as f32 / 255.0,
            chunk[3] as f32 / 255.0,
        ];
    }
    Ok(img)
}

// ------------------------------------------------------- dichiarazioni C

#[cfg(feature = "ffi")]
#[link(name = "vtool_ffi")]
extern "C" {
    fn vtool_ffi_version() -> *const core::ffi::c_char;
    fn vtool_ffi_composite_demo(
        rgba_out: *mut u8,
        width: i32,
        height: i32,
        time_s: f32,
    ) -> i32;
    fn vtool_ffi_fx_apply(
        rgba: *mut u8,
        width: i32,
        height: i32,
        effect: *const core::ffi::c_char,
        amount: f32,
    ) -> i32;
    fn vtool_ffi_psd_info(
        data: *const u8,
        len: usize,
        json_out: *mut u8,
        json_cap: usize,
    ) -> i32;
}

#[cfg(feature = "ffi")]
fn check_dims(width: u32, height: u32) -> Result<usize, String> {
    if width == 0 || height == 0 || width > 16_384 || height > 16_384 {
        return Err(format!(
            "dimensioni FFI non valide: {width}x{height} (1..=16384)"
        ));
    }
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| format!("dimensioni {width}x{height} overflow"))
}

// ------------------------------------------------------------ API sicure

/// Versione della libreria nativa (es. "6.5.1.0"), `None` senza
/// feature `ffi` o se la libreria ritorna un puntatore nullo.
#[cfg(feature = "ffi")]
pub fn ffi_version() -> Option<String> {
    // SAFETY: contratto C: ritorna puntatore a stringa statica
    // terminata da NUL, o NULL. Non lo liberiamo.
    let ptr = unsafe { vtool_ffi_version() };
    if ptr.is_null() {
        return None;
    }
    let text = unsafe { core::ffi::CStr::from_ptr(ptr) };
    Some(text.to_string_lossy().into_owned())
}

/// Versione della libreria nativa: senza feature `ffi` è `None`
/// (libreria non linkata, vedi doc del modulo).
#[cfg(not(feature = "ffi"))]
pub fn ffi_version() -> Option<String> {
    None
}

/// Frame demo di compositing dalla libreria nativa a `time_s`.
#[cfg(feature = "ffi")]
pub fn composite_demo(width: u32, height: u32, time_s: f32) -> Result<RgbaImage, String> {
    let byte_len = check_dims(width, height)?;
    let mut buffer = vec![0u8; byte_len];
    // SAFETY: buffer allocato di width*height*4 byte, dimensioni
    // validate e dentro i32; la libreria scrive solo lì dentro.
    let rc = unsafe {
        vtool_ffi_composite_demo(buffer.as_mut_ptr(), width as i32, height as i32, time_s)
    };
    if rc != 0 {
        return Err(format!("vtool_ffi_composite_demo ha ritornato {rc}"));
    }
    rgba_u8_to_f32(&buffer, width, height)
}

/// Senza feature `ffi`: errore dichiarato, nessun frame inventato.
#[cfg(not(feature = "ffi"))]
pub fn composite_demo(_width: u32, _height: u32, _time_s: f32) -> Result<RgbaImage, String> {
    Err(FFI_UNAVAILABLE.to_owned())
}

#[cfg(not(feature = "ffi"))]
use alloc::borrow::ToOwned;

/// Applica un effetto nativo per nome (es. "blur", "glow") in place,
/// con conversione f32 -> u8 -> f32 (quantizzazione a 8 bit dichiarata).
#[cfg(feature = "ffi")]
pub fn fx_apply(img: &mut RgbaImage, effect: &str, amount: f32) -> Result<(), String> {
    check_dims(img.width, img.height)?;
    if img.pixels.len() != img.width as usize * img.height as usize {
        return Err("immagine con numero di pixel incoerente con le dimensioni".to_owned());
    }
    let effect_c = alloc::ffi::CString::new(effect)
        .map_err(|_| "nome effetto con byte NUL interno".to_owned())?;
    let mut buffer = rgba_f32_to_u8(img);
    // SAFETY: buffer di width*height*4 byte, effect_c terminata da NUL
    // e viva per tutta la chiamata.
    let rc = unsafe {
        vtool_ffi_fx_apply(
            buffer.as_mut_ptr(),
            img.width as i32,
            img.height as i32,
            effect_c.as_ptr(),
            amount,
        )
    };
    if rc != 0 {
        return Err(format!(
            "vtool_ffi_fx_apply('{effect}') ha ritornato {rc}"
        ));
    }
    let converted = rgba_u8_to_f32(&buffer, img.width, img.height)?;
    img.pixels = converted.pixels;
    Ok(())
}

/// Senza feature `ffi`: errore dichiarato, immagine non toccata.
#[cfg(not(feature = "ffi"))]
pub fn fx_apply(_img: &mut RgbaImage, _effect: &str, _amount: f32) -> Result<(), String> {
    Err(FFI_UNAVAILABLE.to_owned())
}

/// Metadati PSD come JSON dalla libreria nativa. Per il parsing PSD
/// completo in Rust puro vedi `crate::psd::parse_psd` (sempre attivo).
#[cfg(feature = "ffi")]
pub fn psd_info_json(data: &[u8]) -> Result<String, String> {
    const JSON_CAP: usize = 65_536;
    let mut buffer = vec![0u8; JSON_CAP];
    // SAFETY: data valido per len byte (anche len 0 con ptr non nullo
    // da slice vuota), buffer scrivibile di JSON_CAP byte.
    let rc = unsafe {
        vtool_ffi_psd_info(data.as_ptr(), data.len(), buffer.as_mut_ptr(), JSON_CAP)
    };
    if rc < 0 {
        return Err(format!("vtool_ffi_psd_info ha ritornato {rc}"));
    }
    // JSON terminato da NUL; se rc > 0 lo trattiamo anche come
    // lunghezza scritta quando il NUL manca.
    let nul = buffer.iter().position(|b| *b == 0);
    let len = match nul {
        Some(pos) => pos,
        None if rc > 0 && (rc as usize) <= JSON_CAP => rc as usize,
        None => return Err("vtool_ffi_psd_info: JSON senza terminatore NUL".to_owned()),
    };
    String::from_utf8(buffer[..len].to_vec())
        .map_err(|_| "vtool_ffi_psd_info: JSON non UTF-8".to_owned())
}

/// Senza feature `ffi`: errore dichiarato (usa `crate::psd` in Rust).
#[cfg(not(feature = "ffi"))]
pub fn psd_info_json(_data: &[u8]) -> Result<String, String> {
    Err(FFI_UNAVAILABLE.to_owned())
}

// ------------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn pixel_conversion_round_trip_and_clamp() {
        let mut img = RgbaImage::new(2, 1, [0.0, 0.0, 0.0, 1.0]);
        img.pixels[0] = [1.0, 0.5, 0.0, 1.0];
        img.pixels[1] = [2.0, -1.0, f32::NAN, 128.0 / 255.0];
        let bytes = rgba_f32_to_u8(&img);
        // 0.5*255+0.5 -> 128; clamp sopra/sotto; NaN -> 0.
        assert_eq!(bytes, vec![255, 128, 0, 255, 255, 0, 0, 128]);
        let back = rgba_u8_to_f32(&bytes, 2, 1).unwrap();
        assert!((back.pixels[0][1] - 128.0 / 255.0).abs() < 0.001);
        assert_eq!(back.pixels[1][0], 1.0);
        assert_eq!(back.pixels[1][3], 128.0 / 255.0);
    }

    #[test]
    fn pixel_conversion_rejects_wrong_length() {
        assert!(rgba_u8_to_f32(&[0u8; 7], 2, 1).is_err());
        assert!(rgba_u8_to_f32(&[0u8; 9], 2, 1).is_err());
        assert!(rgba_u8_to_f32(&[], 0, 0).is_ok());
        assert!(rgba_u8_to_f32(&[0u8; 4], u32::MAX, u32::MAX).is_err());
    }

    #[cfg(not(feature = "ffi"))]
    #[test]
    fn without_feature_apis_report_unavailable() {
        assert_eq!(ffi_version(), None);
        let err = composite_demo(4, 4, 0.0).unwrap_err();
        assert!(err.contains("ffi"), "{err}");
        let mut img = RgbaImage::new(2, 2, [0.25, 0.5, 0.75, 1.0]);
        let before = img.clone();
        assert!(fx_apply(&mut img, "blur", 1.0).is_err());
        assert_eq!(img, before); // non toccata
        assert!(psd_info_json(b"8BPS").is_err());
    }

    // Con feature ffi i test che chiamano la libreria richiedono il
    // linking reale (native/build): qui verifichiamo solo che le API
    // esistano con le firme del contratto, senza invocarle.
    #[cfg(feature = "ffi")]
    #[test]
    fn with_feature_api_signatures_exist() {
        let _: fn() -> Option<String> = ffi_version;
        let _: fn(u32, u32, f32) -> Result<RgbaImage, String> = composite_demo;
        let _: fn(&mut RgbaImage, &str, f32) -> Result<(), String> = fx_apply;
        let _: fn(&[u8]) -> Result<String, String> = psd_info_json;
    }
}
