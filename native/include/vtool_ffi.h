/* VTool stable C ABI (FFI) for Rust / Python / other hosts.
 *
 * All buffers are packed RGBA8, row-major, width*height*4 bytes, owned by
 * the caller. Functions never throw across the boundary and never retain
 * pointers. Return conventions are documented per function.
 */
#ifndef VTOOL_FFI_H
#define VTOOL_FFI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(VTOOL_FFI_BUILDING)
#define VTOOL_FFI_API __declspec(dllexport)
#elif defined(_WIN32) && !defined(VTOOL_FFI_STATIC)
#define VTOOL_FFI_API __declspec(dllimport)
#else
#define VTOOL_FFI_API
#endif

/* Version string of this ABI build, e.g. "6.5.1.0". Static storage,
 * never NULL, do not free. */
VTOOL_FFI_API const char* vtool_ffi_version(void);

/* Render an original demo scene (black/white gradient, glowing spheres,
 * bars, animated light sweep) into rgba_out. time_s drives the animation
 * deterministically. Returns 0 on success, -1 on invalid arguments
 * (NULL buffer or non-positive / absurd dimensions). */
VTOOL_FFI_API int vtool_ffi_composite_demo(uint8_t* rgba_out, int width,
                                           int height, float time_s);

/* Apply a named effect in place. Effects and `amount` semantics:
 *   "invert"    amount 0..1 blend toward inverted colours
 *   "grayscale" amount 0..1 blend toward luminance
 *   "vignette"  amount 0..1 corner darkening strength
 *   "grain"     amount = grain strength (0.08 is subtle; fixed seed)
 *   "posterize" amount = number of levels per channel (>= 2)
 *   "chromatic" amount = radial channel shift in px at the corners
 *   "blur"      amount = Gaussian sigma in px (<= 0 is a no-op)
 *   "glow"      amount 0..1 glow strength (threshold 0.6)
 * Returns 0 on success, -1 on invalid arguments, -2 on unknown effect
 * (buffer left untouched in both error cases). */
VTOOL_FFI_API int vtool_ffi_fx_apply(uint8_t* rgba, int width, int height,
                                     const char* effect, float amount);

/* Parse a PSD (Photoshop document, signature "8BPS", version 1) header
 * from data[0..len) and describe it as JSON, e.g.
 *   {"format":"PSD","version":1,"channels":3,"width":800,"height":600,
 *    "depth":8,"color_mode":3,"color_mode_name":"RGB"}
 * Only the fixed 26-byte header is read; image data is not decoded.
 * Returns the number of JSON bytes needed (excluding the NUL terminator),
 * or -1 if the data is not a plausible PSD header (bad signature/version,
 * truncated, out-of-range fields). If json_out is NULL or json_cap is too
 * small to hold the JSON plus NUL, nothing is written and the needed
 * length is still returned, so callers can size their buffer in two calls. */
VTOOL_FFI_API int vtool_ffi_psd_info(const uint8_t* data, size_t len,
                                     char* json_out, size_t json_cap);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* VTOOL_FFI_H */
