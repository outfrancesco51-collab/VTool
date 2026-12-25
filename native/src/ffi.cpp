// VTool C ABI implementation: thin, exception-proof wrappers over the
// original header-only FX core in vtool_fx.hpp.
#include "vtool_ffi.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

#include "vtool_fx.hpp"

namespace {

namespace fx = vtool::fx;

bool sane_dims(int width, int height) {
    // Cap total pixels so a hostile/buggy caller cannot force a huge alloc:
    // 16384x16384 is far beyond any frame this ABI is meant to composite.
    return width > 0 && height > 0 && width <= 16384 && height <= 16384 &&
           static_cast<long long>(width) * height <= 268435456LL;
}

// Original demo plate: vertical B/W gradient, a row of bars along the
// bottom, three soft spheres drifting on sine paths, then glow + sweep.
fx::Image render_demo(int width, int height, float time_s) {
    fx::Image img(width, height);
    const float w = static_cast<float>(width);
    const float h = static_cast<float>(height);
    for (int y = 0; y < height; ++y) {
        const float t = height > 1 ? static_cast<float>(y) / (height - 1) : 0.0f;
        const float base = 0.08f + 0.35f * t;  // dark top, lighter bottom
        for (int x = 0; x < width; ++x) {
            const float side = 0.06f * std::sin(static_cast<float>(x) / w * fx::kPi);
            const float v = fx::clamp01(base + side);
            img.set_pixel(x, y, {v, v, v, 1.0f});
        }
    }
    // Bars: equaliser-like columns whose heights breathe with time.
    const int bars = 12;
    const float bar_w = w / bars;
    for (int b = 0; b < bars; ++b) {
        const float level = 0.25f + 0.2f * (0.5f + 0.5f * std::sin(time_s * 1.7f + b * 0.9f));
        const int top = static_cast<int>(h * (1.0f - level));
        const int x0 = static_cast<int>(b * bar_w + bar_w * 0.18f);
        const int x1 = static_cast<int>((b + 1) * bar_w - bar_w * 0.18f);
        const float shade = (b % 2 == 0) ? 0.85f : 0.55f;
        for (int y = std::max(0, top); y < height; ++y)
            for (int x = std::max(0, x0); x < std::min(width, x1); ++x)
                img.set_pixel(x, y, {shade, shade, shade, 1.0f});
    }
    // Soft spheres (radial falloff + small specular offset), additive.
    struct Sphere { float phase, radius_frac, brightness; };
    const Sphere spheres[] = {{0.0f, 0.16f, 0.95f}, {2.1f, 0.11f, 0.8f}, {4.2f, 0.08f, 0.7f}};
    for (const Sphere& s : spheres) {
        const float cx = w * (0.5f + 0.32f * std::sin(time_s * 0.6f + s.phase));
        const float cy = h * (0.38f + 0.18f * std::cos(time_s * 0.83f + s.phase));
        const float r = std::max(4.0f, std::min(w, h) * s.radius_frac);
        const int x0 = std::max(0, static_cast<int>(cx - r));
        const int x1 = std::min(width - 1, static_cast<int>(cx + r));
        const int y0 = std::max(0, static_cast<int>(cy - r));
        const int y1 = std::min(height - 1, static_cast<int>(cy + r));
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) {
                const float d = std::hypot(x - cx, y - cy) / r;
                if (d >= 1.0f) continue;
                const float body = std::sqrt(1.0f - d * d);  // sphere shading
                const float spec_d = std::hypot(x - (cx - r * 0.35f), y - (cy - r * 0.35f)) / (r * 0.45f);
                const float spec = spec_d < 1.0f ? (1.0f - spec_d) * (1.0f - spec_d) * 0.5f : 0.0f;
                const float v = fx::clamp01((0.25f + 0.75f * body) * s.brightness + spec);
                for (int c = 0; c < 3; ++c)
                    img.at(x, y, c) = std::max(img.at(x, y, c), v);
            }
    }
    img = fx::glow(img, 0.55f, std::max(2.0f, std::min(w, h) * 0.03f), 0.9f);
    const float sweep_pos = 0.5f + 0.5f * std::sin(time_s * 0.45f);
    img = fx::light_sweep(img, sweep_pos, 0.16f, 0.35f);
    img = fx::vignette(img, 0.45f);
    img.clamp_all();
    return img;
}

std::uint16_t read_be16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>((p[0] << 8) | p[1]);
}
std::uint32_t read_be32(const std::uint8_t* p) {
    return (static_cast<std::uint32_t>(p[0]) << 24) |
           (static_cast<std::uint32_t>(p[1]) << 16) |
           (static_cast<std::uint32_t>(p[2]) << 8) |
           static_cast<std::uint32_t>(p[3]);
}

const char* color_mode_name(int mode) {
    switch (mode) {
        case 0: return "Bitmap";
        case 1: return "Grayscale";
        case 2: return "Indexed";
        case 3: return "RGB";
        case 4: return "CMYK";
        case 7: return "Multichannel";
        case 8: return "Duotone";
        case 9: return "Lab";
        default: return "Unknown";
    }
}

}  // namespace

extern "C" {

const char* vtool_ffi_version(void) { return "6.5.1.0"; }

int vtool_ffi_composite_demo(uint8_t* rgba_out, int width, int height,
                             float time_s) {
    if (!rgba_out || !sane_dims(width, height) || !std::isfinite(time_s))
        return -1;
    try {
        fx::to_rgba8(render_demo(width, height, time_s), rgba_out);
        return 0;
    } catch (...) {
        return -1;
    }
}

int vtool_ffi_fx_apply(uint8_t* rgba, int width, int height,
                       const char* effect, float amount) {
    if (!rgba || !effect || !sane_dims(width, height) || !std::isfinite(amount))
        return -1;
    const std::string name(effect);
    static const char* kKnown[] = {"invert", "grayscale", "vignette", "grain",
                                   "posterize", "chromatic", "blur", "glow"};
    bool known = false;
    for (const char* k : kKnown) known = known || name == k;
    if (!known) return -2;
    try {
        fx::Image img = fx::from_rgba8(rgba, width, height);
        if (name == "invert") img = fx::invert(img, amount);
        else if (name == "grayscale") img = fx::grayscale(img, amount);
        else if (name == "vignette") img = fx::vignette(img, amount);
        else if (name == "grain") img = fx::grain(img, amount, 12345u);
        else if (name == "posterize")
            img = fx::posterize(img, static_cast<int>(std::lround(amount)));
        else if (name == "chromatic") img = fx::chromatic_aberration(img, amount);
        else if (name == "blur") img = fx::gaussian_blur(img, amount);
        else if (name == "glow")
            img = fx::glow(img, 0.6f, 2.0f + 8.0f * fx::clamp01(amount),
                           std::max(0.0f, amount));
        fx::to_rgba8(img, rgba);
        return 0;
    } catch (...) {
        return -1;
    }
}

int vtool_ffi_psd_info(const uint8_t* data, size_t len, char* json_out,
                       size_t json_cap) {
    // Fixed PSD header layout (26 bytes, big-endian):
    //   0  signature "8BPS"   4  version u16 (=1; 2 is PSB, rejected here)
    //   6  reserved[6]       12  channels u16   14  height u32
    //  18  width u32         22  depth u16      24  color mode u16
    if (!data || len < 26) return -1;
    if (std::memcmp(data, "8BPS", 4) != 0) return -1;
    const int version = read_be16(data + 4);
    if (version != 1) return -1;
    const int channels = read_be16(data + 12);
    const std::uint32_t height = read_be32(data + 14);
    const std::uint32_t width = read_be32(data + 18);
    const int depth = read_be16(data + 22);
    const int color_mode = read_be16(data + 24);
    // Plausibility ranges from the format definition (PSD v1 limits).
    if (channels < 1 || channels > 56) return -1;
    if (width < 1 || width > 30000 || height < 1 || height > 30000) return -1;
    if (depth != 1 && depth != 8 && depth != 16 && depth != 32) return -1;
    if (!(color_mode <= 4 || (color_mode >= 7 && color_mode <= 9))) return -1;

    char buf[256];
    const int needed = std::snprintf(
        buf, sizeof(buf),
        "{\"format\":\"PSD\",\"version\":%d,\"channels\":%d,\"width\":%u,"
        "\"height\":%u,\"depth\":%d,\"color_mode\":%d,\"color_mode_name\":\"%s\"}",
        version, channels, width, height, depth, color_mode,
        color_mode_name(color_mode));
    if (needed < 0) return -1;
    if (json_out && json_cap > static_cast<size_t>(needed))
        std::memcpy(json_out, buf, static_cast<size_t>(needed) + 1);
    return needed;
}

}  // extern "C"
