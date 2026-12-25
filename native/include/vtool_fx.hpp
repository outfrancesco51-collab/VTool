// VTool FX core: original compositing / motion-graphics effects. C++20,
// header-only, no third-party code and no assets. Every effect is a pure
// function of explicit parameters (plus an explicit seed where noise is
// involved), operating on a float RGBA buffer with channels nominally in
// [0, 1]. Coordinates are in pixels, origin top-left, y growing downward;
// angles are radians. Effects never identify people or content: they are
// plain image mathematics.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vtool::fx {

inline constexpr float kPi = 3.14159265358979323846f;

using Color = std::array<float, 4>;  // R, G, B, A
struct Vec2 {
    float x = 0.0f, y = 0.0f;
};

inline float clamp01(float v) { return std::clamp(v, 0.0f, 1.0f); }
inline float lerpf(float a, float b, float t) { return a + (b - a) * t; }
inline float smoothstep(float edge0, float edge1, float x) {
    if (edge0 == edge1) return x < edge0 ? 0.0f : 1.0f;
    const float t = clamp01((x - edge0) / (edge1 - edge0));
    return t * t * (3.0f - 2.0f * t);
}
inline float luminance(const Color& c) {
    return 0.2126f * c[0] + 0.7152f * c[1] + 0.0722f * c[2];
}

// ---------------------------------------------------------------- image ---
struct Image {
    int w = 0, h = 0;
    std::vector<float> px;  // RGBA, row-major, w*h*4 floats in [0, 1]

    Image() = default;
    Image(int width, int height, Color fill = {0, 0, 0, 1})
        : w(width), h(height) {
        if (w <= 0 || h <= 0)
            throw std::invalid_argument("fx::Image dimensions must be positive");
        px.resize(static_cast<std::size_t>(w) * h * 4);
        for (std::size_t i = 0; i < px.size(); i += 4)
            std::copy(fill.begin(), fill.end(), px.begin() + static_cast<std::ptrdiff_t>(i));
    }
    bool valid() const {
        return w > 0 && h > 0 &&
               px.size() == static_cast<std::size_t>(w) * h * 4;
    }
    float& at(int x, int y, int c) {
        return px[(static_cast<std::size_t>(y) * w + x) * 4 + c];
    }
    float at(int x, int y, int c) const {
        return px[(static_cast<std::size_t>(y) * w + x) * 4 + c];
    }
    Color pixel(int x, int y) const {
        const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 4;
        return {px[i], px[i + 1], px[i + 2], px[i + 3]};
    }
    void set_pixel(int x, int y, const Color& c) {
        const std::size_t i = (static_cast<std::size_t>(y) * w + x) * 4;
        std::copy(c.begin(), c.end(), px.begin() + static_cast<std::ptrdiff_t>(i));
    }
    void clamp_all() {
        for (float& v : px) v = clamp01(v);
    }
};

inline void require_valid(const Image& img, const char* what) {
    if (!img.valid()) throw std::invalid_argument(what);
}
inline void require_same_size(const Image& a, const Image& b, const char* what) {
    require_valid(a, what);
    require_valid(b, what);
    if (a.w != b.w || a.h != b.h) throw std::invalid_argument(what);
}

inline Image from_rgba8(const std::uint8_t* data, int width, int height) {
    if (!data) throw std::invalid_argument("from_rgba8: null data");
    Image img(width, height);
    for (std::size_t i = 0; i < img.px.size(); ++i)
        img.px[i] = data[i] / 255.0f;
    return img;
}
inline void to_rgba8(const Image& img, std::uint8_t* out) {
    require_valid(img, "to_rgba8: invalid image");
    if (!out) throw std::invalid_argument("to_rgba8: null out");
    for (std::size_t i = 0; i < img.px.size(); ++i)
        out[i] = static_cast<std::uint8_t>(std::lround(clamp01(img.px[i]) * 255.0f));
}
inline std::vector<std::uint8_t> to_rgba8(const Image& img) {
    std::vector<std::uint8_t> out(img.px.size());
    to_rgba8(img, out.data());
    return out;
}

enum class Edge { Clamp, Wrap, Mirror, Transparent };

inline int edge_index(int i, int n, Edge mode) {
    switch (mode) {
        case Edge::Clamp: return std::clamp(i, 0, n - 1);
        case Edge::Wrap: return ((i % n) + n) % n;
        case Edge::Mirror: {
            if (n == 1) return 0;
            const int period = 2 * n - 2;
            int m = ((i % period) + period) % period;
            return m < n ? m : period - m;
        }
        case Edge::Transparent: return i;  // caller range-checks
    }
    return i;
}

// Bilinear sample at fractional pixel coordinates (pixel centres at integers).
inline Color sample(const Image& img, float x, float y, Edge mode = Edge::Clamp) {
    require_valid(img, "sample: invalid image");
    const int x0 = static_cast<int>(std::floor(x));
    const int y0 = static_cast<int>(std::floor(y));
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);
    Color out{0, 0, 0, 0};
    for (int dy = 0; dy <= 1; ++dy)
        for (int dx = 0; dx <= 1; ++dx) {
            int sx = x0 + dx, sy = y0 + dy;
            if (mode == Edge::Transparent &&
                (sx < 0 || sy < 0 || sx >= img.w || sy >= img.h))
                continue;
            sx = edge_index(sx, img.w, mode);
            sy = edge_index(sy, img.h, mode);
            const float wgt = (dx ? fx : 1.0f - fx) * (dy ? fy : 1.0f - fy);
            const Color c = img.pixel(sx, sy);
            for (int ch = 0; ch < 4; ++ch) out[ch] += c[ch] * wgt;
        }
    return out;
}

// Generic inverse warp: fn(dest_x, dest_y) -> source position to sample.
inline Image warp(const Image& src,
                  const std::function<Vec2(float, float)>& fn,
                  Edge mode = Edge::Clamp) {
    require_valid(src, "warp: invalid image");
    Image out(src.w, src.h);
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            const Vec2 s = fn(static_cast<float>(x), static_cast<float>(y));
            out.set_pixel(x, y, sample(src, s.x, s.y, mode));
        }
    return out;
}

// ------------------------------------------------------- deterministic RNG --
// SplitMix64: tiny, seedable, identical on every platform.
struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed = 1) : state(seed) {}
    std::uint64_t next_u64() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float next01() {  // [0, 1)
        return static_cast<float>(next_u64() >> 40) / 16777216.0f;
    }
    float range(float lo, float hi) { return lo + (hi - lo) * next01(); }
};

// Integer lattice hash -> [0, 1). Original mixing constants.
inline float hash2i(int x, int y, std::uint32_t seed) {
    std::uint32_t h = seed * 0x9E3779B1u;
    h ^= static_cast<std::uint32_t>(x) * 0x85EBCA6Bu;
    h = (h << 13) | (h >> 19);
    h ^= static_cast<std::uint32_t>(y) * 0xC2B2AE35u;
    h ^= h >> 16;
    h *= 0x27D4EB2Fu;
    h ^= h >> 15;
    return static_cast<float>(h >> 8) / 16777216.0f;
}

// ------------------------------------------------------------ fractal noise -
// Value noise: hashed lattice values, smoothstep-interpolated. Range [0,1).
inline float value_noise(float x, float y, std::uint32_t seed = 1) {
    const int ix = static_cast<int>(std::floor(x));
    const int iy = static_cast<int>(std::floor(y));
    const float fx = x - static_cast<float>(ix);
    const float fy = y - static_cast<float>(iy);
    const float ux = fx * fx * (3.0f - 2.0f * fx);
    const float uy = fy * fy * (3.0f - 2.0f * fy);
    const float a = hash2i(ix, iy, seed), b = hash2i(ix + 1, iy, seed);
    const float c = hash2i(ix, iy + 1, seed), d = hash2i(ix + 1, iy + 1, seed);
    return lerpf(lerpf(a, b, ux), lerpf(c, d, ux), uy);
}

// Fractal Brownian motion: octaves of value noise, lacunarity 2, gain 0.5,
// normalised to roughly [0, 1].
inline float fbm(float x, float y, int octaves, std::uint32_t seed = 1) {
    octaves = std::clamp(octaves, 1, 12);
    float sum = 0.0f, amp = 0.5f, norm = 0.0f, fx = x, fy = y;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * value_noise(fx, fy, seed + static_cast<std::uint32_t>(o) * 101u);
        norm += amp;
        fx = fx * 2.03f + 17.31f;  // slight offset decorrelates octaves
        fy = fy * 2.03f + 9.17f;
        amp *= 0.5f;
    }
    return sum / norm;
}

// Turbulence: folded noise, sharp ridges, range [0, 1].
inline float turbulence(float x, float y, int octaves, std::uint32_t seed = 1) {
    octaves = std::clamp(octaves, 1, 12);
    float sum = 0.0f, amp = 0.5f, norm = 0.0f, fx = x, fy = y;
    for (int o = 0; o < octaves; ++o) {
        sum += amp * std::abs(value_noise(fx, fy, seed + static_cast<std::uint32_t>(o) * 57u) * 2.0f - 1.0f);
        norm += amp;
        fx = fx * 2.11f + 5.23f;
        fy = fy * 2.11f + 13.71f;
        amp *= 0.5f;
    }
    return sum / norm;
}

// Grayscale fractal plate. `scale` = noise features across the width,
// `evolution` shifts the sampled domain (animate it for evolving clouds),
// `contrast` pivots around mid-grey (1 = neutral).
inline Image generate_fractal(int w, int h, float scale = 4.0f, int octaves = 5,
                              std::uint32_t seed = 1, float evolution = 0.0f,
                              float contrast = 1.0f) {
    Image out(w, h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float nx = (static_cast<float>(x) / w) * scale + evolution;
            const float ny = (static_cast<float>(y) / w) * scale +
                             evolution * 0.618f;
            float v = fbm(nx, ny, octaves, seed);
            v = clamp01((v - 0.5f) * contrast + 0.5f);
            out.set_pixel(x, y, {v, v, v, 1.0f});
        }
    return out;
}

// ------------------------------------------------------------------- blur ---
// Separable Gaussian blur, edge-clamped. sigma <= 0 returns a copy.
inline Image gaussian_blur(const Image& src, float sigma) {
    require_valid(src, "gaussian_blur: invalid image");
    if (sigma <= 0.01f) return src;
    const int radius = std::max(1, static_cast<int>(std::ceil(sigma * 3.0f)));
    std::vector<float> kernel(static_cast<std::size_t>(2 * radius + 1));
    float ksum = 0.0f;
    for (int i = -radius; i <= radius; ++i) {
        const float v = std::exp(-static_cast<float>(i * i) / (2.0f * sigma * sigma));
        kernel[static_cast<std::size_t>(i + radius)] = v;
        ksum += v;
    }
    for (float& v : kernel) v /= ksum;
    Image tmp(src.w, src.h), out(src.w, src.h);
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            Color acc{0, 0, 0, 0};
            for (int i = -radius; i <= radius; ++i) {
                const Color c = src.pixel(edge_index(x + i, src.w, Edge::Clamp), y);
                const float wgt = kernel[static_cast<std::size_t>(i + radius)];
                for (int ch = 0; ch < 4; ++ch) acc[ch] += c[ch] * wgt;
            }
            tmp.set_pixel(x, y, acc);
        }
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            Color acc{0, 0, 0, 0};
            for (int i = -radius; i <= radius; ++i) {
                const Color c = tmp.pixel(x, edge_index(y + i, src.h, Edge::Clamp));
                const float wgt = kernel[static_cast<std::size_t>(i + radius)];
                for (int ch = 0; ch < 4; ++ch) acc[ch] += c[ch] * wgt;
            }
            out.set_pixel(x, y, acc);
        }
    return out;
}

// ------------------------------------------------------------- simple grades -
inline Image invert(const Image& src, float amount = 1.0f) {
    require_valid(src, "invert: invalid image");
    Image out = src;
    const float a = clamp01(amount);
    for (std::size_t i = 0; i < out.px.size(); i += 4)
        for (int c = 0; c < 3; ++c)
            out.px[i + c] = a >= 1.0f ? 1.0f - out.px[i + c]
                                      : lerpf(out.px[i + c], 1.0f - out.px[i + c], a);
    return out;
}
inline Image grayscale(const Image& src, float amount = 1.0f) {
    require_valid(src, "grayscale: invalid image");
    Image out = src;
    const float a = clamp01(amount);
    for (std::size_t i = 0; i < out.px.size(); i += 4) {
        const float l = luminance({out.px[i], out.px[i + 1], out.px[i + 2], 1});
        for (int c = 0; c < 3; ++c)
            out.px[i + c] = a >= 1.0f ? l : lerpf(out.px[i + c], l, a);
    }
    return out;
}
inline Image posterize(const Image& src, int levels) {
    require_valid(src, "posterize: invalid image");
    levels = std::clamp(levels, 2, 256);
    Image out = src;
    const float steps = static_cast<float>(levels - 1);
    for (std::size_t i = 0; i < out.px.size(); i += 4)
        for (int c = 0; c < 3; ++c)
            out.px[i + c] = std::round(clamp01(out.px[i + c]) * steps) / steps;
    return out;
}
inline Image vignette(const Image& src, float amount = 0.6f, float radius = 0.75f) {
    require_valid(src, "vignette: invalid image");
    Image out = src;
    const float cx = (src.w - 1) * 0.5f, cy = (src.h - 1) * 0.5f;
    const float max_d = std::hypot(cx, cy) + 1e-6f;
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            const float d = std::hypot(x - cx, y - cy) / max_d;
            const float f = 1.0f - clamp01(amount) * smoothstep(radius, 1.0f, d);
            for (int c = 0; c < 3; ++c) out.at(x, y, c) *= f;
        }
    return out;
}

// --------------------------------------------------------------- particles --
struct Particle {
    Vec2 pos, vel;
    float age = 0.0f, life = 1.0f, size = 4.0f;
};
struct ParticleParams {
    Vec2 emitter{0, 0};
    float rate = 60.0f;          // particles per second
    float speed = 60.0f;         // px/s, randomised 0.5x..1.0x per particle
    float angle = -kPi / 2.0f;   // emission direction (up by default)
    float spread = 0.6f;         // radians, full cone width
    Vec2 gravity{0, 120.0f};     // px/s^2
    float turbulence = 0.0f;     // px/s^2 of noise-driven acceleration
    float life = 1.5f;           // seconds, randomised 0.5x..1.0x
    float size = 5.0f;           // sprite radius in px
    float fade = 0.35f;          // fraction of life spent fading out
    Color color{1, 1, 1, 1};
    std::size_t max_particles = 10000;
    std::uint64_t seed = 1;
};

struct ParticleSystem {
    ParticleParams p;
    std::vector<Particle> particles;
    Rng rng;
    float accumulator = 0.0f;
    float time = 0.0f;

    explicit ParticleSystem(const ParticleParams& params = {})
        : p(params), rng(params.seed) {}

    std::size_t alive() const { return particles.size(); }

    void step(float dt) {
        if (dt <= 0.0f) return;
        time += dt;
        // Integrate + cull.
        std::vector<Particle> kept;
        kept.reserve(particles.size());
        for (Particle pt : particles) {
            pt.age += dt;
            if (pt.age >= pt.life) continue;
            Vec2 acc = p.gravity;
            if (p.turbulence != 0.0f) {
                const float s = 0.02f;  // noise domain scale (per px)
                acc.x += (value_noise(pt.pos.x * s, pt.pos.y * s + time * 0.7f,
                                      static_cast<std::uint32_t>(p.seed)) - 0.5f) *
                         2.0f * p.turbulence;
                acc.y += (value_noise(pt.pos.x * s + 31.7f, pt.pos.y * s - time * 0.7f,
                                      static_cast<std::uint32_t>(p.seed) + 7u) - 0.5f) *
                         2.0f * p.turbulence;
            }
            pt.vel.x += acc.x * dt;
            pt.vel.y += acc.y * dt;
            pt.pos.x += pt.vel.x * dt;
            pt.pos.y += pt.vel.y * dt;
            kept.push_back(pt);
        }
        particles.swap(kept);
        // Emit (fractional remainder carries over: exact long-run rate).
        accumulator += p.rate * dt;
        int to_spawn = static_cast<int>(accumulator);
        accumulator -= static_cast<float>(to_spawn);
        while (to_spawn-- > 0 && particles.size() < p.max_particles) {
            const float a = p.angle + (rng.next01() - 0.5f) * p.spread;
            const float sp = p.speed * (0.5f + 0.5f * rng.next01());
            Particle pt;
            pt.pos = p.emitter;
            pt.vel = {std::cos(a) * sp, std::sin(a) * sp};
            pt.life = std::max(0.01f, p.life * (0.5f + 0.5f * rng.next01()));
            pt.size = p.size * (0.6f + 0.8f * rng.next01());
            particles.push_back(pt);
        }
    }

    // Additive soft radial sprites; alpha fades in fast, out over `fade`.
    void render(Image& img) const {
        require_valid(img, "ParticleSystem::render: invalid image");
        for (const Particle& pt : particles) {
            const float t = pt.life > 0 ? pt.age / pt.life : 1.0f;
            const float fade_in = smoothstep(0.0f, 0.1f, t);
            const float fade_out = 1.0f - smoothstep(1.0f - clamp01(p.fade), 1.0f, t);
            const float alpha = p.color[3] * fade_in * fade_out;
            if (alpha <= 0.0f) continue;
            const float r = std::max(0.5f, pt.size * (0.7f + 0.6f * t));
            const int x0 = std::max(0, static_cast<int>(std::floor(pt.pos.x - r)));
            const int x1 = std::min(img.w - 1, static_cast<int>(std::ceil(pt.pos.x + r)));
            const int y0 = std::max(0, static_cast<int>(std::floor(pt.pos.y - r)));
            const int y1 = std::min(img.h - 1, static_cast<int>(std::ceil(pt.pos.y + r)));
            for (int y = y0; y <= y1; ++y)
                for (int x = x0; x <= x1; ++x) {
                    const float d2 = ((x - pt.pos.x) * (x - pt.pos.x) +
                                      (y - pt.pos.y) * (y - pt.pos.y)) / (r * r);
                    if (d2 >= 1.0f) continue;
                    const float fall = (1.0f - d2) * (1.0f - d2);
                    for (int c = 0; c < 3; ++c)
                        img.at(x, y, c) += p.color[c] * alpha * fall;
                }
        }
        img.clamp_all();
    }
};

// ------------------------------------------------------- displacement / echo -
 // Map R/G channels (centred at 0.5) push the sample position by amount px.
inline Image displacement_map(const Image& src, const Image& map,
                              float amount_x, float amount_y) {
    require_same_size(src, map, "displacement_map: size mismatch");
    return warp(src, [&](float x, float y) {
        const Color m = map.pixel(static_cast<int>(x), static_cast<int>(y));
        return Vec2{x + (m[0] - 0.5f) * 2.0f * amount_x,
                    y + (m[1] - 0.5f) * 2.0f * amount_y};
    });
}

// One echo step: out = max-ish blend keeping decayed history under new frame.
inline Image echo_blend(const Image& history, const Image& frame, float decay) {
    require_same_size(history, frame, "echo_blend: size mismatch");
    Image out = frame;
    const float d = clamp01(decay);
    for (std::size_t i = 0; i < out.px.size(); i += 4)
        for (int c = 0; c < 3; ++c)
            out.px[i + c] = std::max(frame.px[i + c], history.px[i + c] * d);
    return out;
}
// Stateful motion trail: feed frames, get frame + decaying ghosts.
struct EchoTrail {
    Image accum;
    float decay = 0.8f;
    explicit EchoTrail(float decay_ = 0.8f) : decay(decay_) {}
    Image apply(const Image& frame) {
        require_valid(frame, "EchoTrail: invalid frame");
        if (!accum.valid() || accum.w != frame.w || accum.h != frame.h)
            accum = Image(frame.w, frame.h, {0, 0, 0, 1});
        accum = echo_blend(accum, frame, decay);
        return accum;
    }
    void reset() { accum = Image(); }
};

// Tiled offset: shift by (offset_x, offset_y) px, wrapping or mirroring.
inline Image motion_tile(const Image& src, float offset_x, float offset_y,
                         bool mirror = false) {
    require_valid(src, "motion_tile: invalid image");
    return warp(src,
                [&](float x, float y) { return Vec2{x - offset_x, y - offset_y}; },
                mirror ? Edge::Mirror : Edge::Wrap);
}

// --------------------------------------------------------- radial/zoom blur -
// Rotational blur: average samples along the arc around (cx, cy);
// `amount` is the total arc in radians.
inline Image radial_blur(const Image& src, float cx, float cy, float amount,
                         int samples = 16) {
    require_valid(src, "radial_blur: invalid image");
    if (amount == 0.0f || samples < 2) return src;
    Image out(src.w, src.h);
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            const float dx = x - cx, dy = y - cy;
            Color acc{0, 0, 0, 0};
            for (int s = 0; s < samples; ++s) {
                const float a = amount * (static_cast<float>(s) / (samples - 1) - 0.5f);
                const float ca = std::cos(a), sa = std::sin(a);
                const Color c = sample(src, cx + dx * ca - dy * sa,
                                       cy + dx * sa + dy * ca);
                for (int ch = 0; ch < 4; ++ch) acc[ch] += c[ch] / samples;
            }
            out.set_pixel(x, y, acc);
        }
    return out;
}
// Zoom blur: average samples scaled toward (cx, cy); amount 0..1 strength.
inline Image zoom_blur(const Image& src, float cx, float cy, float amount,
                       int samples = 16) {
    require_valid(src, "zoom_blur: invalid image");
    if (amount == 0.0f || samples < 2) return src;
    Image out(src.w, src.h);
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            Color acc{0, 0, 0, 0};
            for (int s = 0; s < samples; ++s) {
                const float t = 1.0f - amount * static_cast<float>(s) / (samples - 1);
                const Color c = sample(src, cx + (x - cx) * t, cy + (y - cy) * t);
                for (int ch = 0; ch < 4; ++ch) acc[ch] += c[ch] / samples;
            }
            out.set_pixel(x, y, acc);
        }
    return out;
}

// ----------------------------------------------------- light sweep and glow -
// Animated diagonal highlight band. position 0..1 sweeps it across the
// frame (outside that range it has left), width is relative to the diagonal.
inline Image light_sweep(const Image& src, float position, float width = 0.18f,
                         float intensity = 0.7f, float angle = 0.6f) {
    require_valid(src, "light_sweep: invalid image");
    Image out = src;
    const float diag = std::hypot(static_cast<float>(src.w), static_cast<float>(src.h));
    const float dirx = std::cos(angle), diry = std::sin(angle);
    const float half_w = std::max(1.0f, width * diag * 0.5f);
    // Project the four corners so position 0..1 spans the actual frame
    // (band fully off-frame at both ends), whatever the angle.
    float proj_min = 0.0f, proj_max = 0.0f;
    for (Vec2 corner : {Vec2{0, 0}, Vec2{src.w - 1.0f, 0}, Vec2{0, src.h - 1.0f},
                        Vec2{src.w - 1.0f, src.h - 1.0f}}) {
        const float p = corner.x * dirx + corner.y * diry;
        proj_min = std::min(proj_min, p);
        proj_max = std::max(proj_max, p);
    }
    const float centre = lerpf(proj_min - half_w, proj_max + half_w, position);
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            const float proj = x * dirx + y * diry;
            const float d = std::abs(proj - centre) / half_w;
            if (d >= 1.0f) continue;
            const float band = (1.0f - d * d) * (1.0f - d * d) * intensity;
            for (int c = 0; c < 3; ++c)  // screen blend toward white
                out.at(x, y, c) = 1.0f - (1.0f - out.at(x, y, c)) * (1.0f - clamp01(band));
        }
    return out;
}

// Threshold + separable Gaussian + screen composite.
inline Image glow(const Image& src, float threshold = 0.6f, float sigma = 6.0f,
                  float intensity = 1.0f) {
    require_valid(src, "glow: invalid image");
    Image bright(src.w, src.h, {0, 0, 0, 1});
    const float soft = 0.25f;
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            const Color c = src.pixel(x, y);
            const float k = smoothstep(threshold, threshold + soft, luminance(c));
            bright.set_pixel(x, y, {c[0] * k, c[1] * k, c[2] * k, 1});
        }
    const Image blurred = gaussian_blur(bright, sigma);
    Image out = src;
    for (std::size_t i = 0; i < out.px.size(); i += 4)
        for (int c = 0; c < 3; ++c) {
            const float g = clamp01(blurred.px[i + c] * intensity);
            out.px[i + c] = 1.0f - (1.0f - clamp01(out.px[i + c])) * (1.0f - g);
        }
    return out;
}

// ------------------------------------------- lens distortion / chromatic ---
// Radial polynomial distortion around (cx, cy): r' = r(1 + k1 r^2 + k2 r^4)
// in normalised radius. Positive k1 = pincushion, negative = barrel.
inline Image lens_distortion(const Image& src, float k1, float k2 = 0.0f,
                             float cx = -1.0f, float cy = -1.0f) {
    require_valid(src, "lens_distortion: invalid image");
    if (cx < 0) cx = (src.w - 1) * 0.5f;
    if (cy < 0) cy = (src.h - 1) * 0.5f;
    const float norm = std::max(1.0f, std::hypot(cx, cy));
    return warp(src, [&](float x, float y) {
        const float dx = (x - cx) / norm, dy = (y - cy) / norm;
        const float r2 = dx * dx + dy * dy;
        const float f = 1.0f + k1 * r2 + k2 * r2 * r2;
        return Vec2{cx + dx * f * norm, cy + dy * f * norm};
    });
}
// Radial chromatic aberration: R sampled outward, B inward, G untouched.
// `amount` is the shift in px at the frame corner.
inline Image chromatic_aberration(const Image& src, float amount,
                                  float cx = -1.0f, float cy = -1.0f) {
    require_valid(src, "chromatic_aberration: invalid image");
    if (amount == 0.0f) return src;
    if (cx < 0) cx = (src.w - 1) * 0.5f;
    if (cy < 0) cy = (src.h - 1) * 0.5f;
    const float norm = std::max(1.0f, std::hypot(cx, cy));
    Image out(src.w, src.h);
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            const float dx = (x - cx) / norm, dy = (y - cy) / norm;
            const float r = std::hypot(dx, dy);
            const float shift = amount * r;
            const float ux = r > 1e-6f ? dx / r : 0.0f;
            const float uy = r > 1e-6f ? dy / r : 0.0f;
            Color c = src.pixel(x, y);
            c[0] = sample(src, x + ux * shift, y + uy * shift)[0];
            c[2] = sample(src, x - ux * shift, y - uy * shift)[2];
            out.set_pixel(x, y, c);
        }
    return out;
}

// ---------------------------------------------------------------- liquify ---
enum class LiquifyMode { Push, Twirl, Pinch };
// Local warp around (cx, cy) with smooth (1-d^2)^2 falloff inside `radius`.
// Push drags pixels along (dx, dy)*strength; Twirl rotates by `strength`
// radians at the centre; Pinch pulls toward (>0) or away from (<0) centre.
inline Image liquify(const Image& src, float cx, float cy, float radius,
                     float strength, LiquifyMode mode, float dx = 0.0f,
                     float dy = 0.0f) {
    require_valid(src, "liquify: invalid image");
    if (strength == 0.0f || radius <= 0.0f) return src;
    return warp(src, [&](float x, float y) {
        const float vx = x - cx, vy = y - cy;
        const float d = std::hypot(vx, vy) / radius;
        if (d >= 1.0f) return Vec2{x, y};
        const float fall = (1.0f - d * d) * (1.0f - d * d);
        switch (mode) {
            case LiquifyMode::Push:
                return Vec2{x - dx * strength * fall, y - dy * strength * fall};
            case LiquifyMode::Twirl: {
                const float a = -strength * fall;  // inverse rotation
                const float ca = std::cos(a), sa = std::sin(a);
                return Vec2{cx + vx * ca - vy * sa, cy + vx * sa + vy * ca};
            }
            case LiquifyMode::Pinch: {
                const float f = 1.0f + strength * fall;
                return Vec2{cx + vx * f, cy + vy * f};
            }
        }
        return Vec2{x, y};
    });
}

// ------------------------------------------------------------- puppet warp --
struct Pin {
    Vec2 src, dst;  // material at `src` should end up at `dst`
};
// Inverse-distance-weighted displacement field over the pins: each output
// pixel samples src at p - disp(p), disp interpolated from pin offsets with
// weights 1/(dist^power + eps) measured to the destination pins. No pins or
// zero offsets = identity. This is a base warp, not a mesh solver: large
// opposing pins can fold, which is expected and documented.
inline Image puppet_warp(const Image& src, const std::vector<Pin>& pins,
                         float power = 2.0f) {
    require_valid(src, "puppet_warp: invalid image");
    if (pins.empty()) return src;
    return warp(src, [&](float x, float y) {
        float wsum = 0.0f;
        Vec2 disp{0, 0};
        for (const Pin& pin : pins) {
            const float ddx = x - pin.dst.x, ddy = y - pin.dst.y;
            const float dist2 = ddx * ddx + ddy * ddy;
            const float wgt = 1.0f / (std::pow(dist2, power * 0.5f) + 1.0f);
            disp.x += wgt * (pin.dst.x - pin.src.x);
            disp.y += wgt * (pin.dst.y - pin.src.y);
            wsum += wgt;
        }
        return Vec2{x - disp.x / wsum, y - disp.y / wsum};
    });
}

// -------------------------------------------------------- bezier roto mask --
struct Cubic {
    Vec2 p0, p1, p2, p3;
};
inline Vec2 cubic_at(const Cubic& c, float t) {
    const float u = 1.0f - t;
    const float a = u * u * u, b = 3 * u * u * t, d = 3 * u * t * t, e = t * t * t;
    return {a * c.p0.x + b * c.p1.x + d * c.p2.x + e * c.p3.x,
            a * c.p0.y + b * c.p1.y + d * c.p2.y + e * c.p3.y};
}
inline std::vector<Vec2> sample_path(const std::vector<Cubic>& path,
                                     int steps_per_segment = 24) {
    std::vector<Vec2> poly;
    for (const Cubic& c : path)
        for (int i = 0; i < steps_per_segment; ++i)
            poly.push_back(cubic_at(c, static_cast<float>(i) / steps_per_segment));
    return poly;  // implicitly closed back to poly[0]
}
inline bool point_in_polygon(Vec2 pt, const std::vector<Vec2>& poly) {
    bool inside = false;
    const std::size_t n = poly.size();
    for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
        const Vec2 a = poly[i], b = poly[j];
        if ((a.y > pt.y) != (b.y > pt.y) &&
            pt.x < (b.x - a.x) * (pt.y - a.y) / (b.y - a.y) + a.x)
            inside = !inside;
    }
    return inside;
}
inline float distance_to_polygon(Vec2 pt, const std::vector<Vec2>& poly) {
    float best = 1e30f;
    const std::size_t n = poly.size();
    for (std::size_t i = 0, j = n - 1; i < n; j = i++) {
        const Vec2 a = poly[j], b = poly[i];
        const float abx = b.x - a.x, aby = b.y - a.y;
        const float len2 = abx * abx + aby * aby;
        const float t = len2 > 0 ? clamp01(((pt.x - a.x) * abx + (pt.y - a.y) * aby) / len2) : 0.0f;
        best = std::min(best, std::hypot(pt.x - (a.x + abx * t), pt.y - (a.y + aby * t)));
    }
    return best;
}
// Closed cubic path -> alpha mask (white = inside), feathered by signed
// distance to the sampled polyline. feather in px; 0 = hard edge.
inline Image bezier_mask(int w, int h, const std::vector<Cubic>& path,
                         float feather = 0.0f, bool invert_mask = false) {
    Image out(w, h, {0, 0, 0, 1});
    if (path.empty()) return out;
    const std::vector<Vec2> poly = sample_path(path);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const Vec2 pt{static_cast<float>(x), static_cast<float>(y)};
            float a;
            if (feather <= 0.0f) {
                a = point_in_polygon(pt, poly) ? 1.0f : 0.0f;
            } else {
                const float signed_d = (point_in_polygon(pt, poly) ? 1.0f : -1.0f) *
                                       distance_to_polygon(pt, poly);
                a = clamp01(0.5f + signed_d / feather);
            }
            if (invert_mask) a = 1.0f - a;
            out.set_pixel(x, y, {a, a, a, a});
        }
    return out;
}
inline Image apply_mask(const Image& src, const Image& mask) {
    require_same_size(src, mask, "apply_mask: size mismatch");
    Image out = src;
    for (std::size_t i = 0; i < out.px.size(); i += 4)
        out.px[i + 3] *= clamp01(mask.px[i]);  // mask luminance in R
    return out;
}

// -------------------------------------------------------------- chroma key --
// Keylight-style keyer, original formulation: alpha from colour distance to
// the key colour (tolerance = fully keyed radius, softness = transition
// width), then spill suppression pulls the dominant key channel down toward
// the strongest other channel, desaturating the fringe.
inline Image chroma_key(const Image& src, Color key, float tolerance = 0.25f,
                        float softness = 0.25f, float spill = 0.8f) {
    require_valid(src, "chroma_key: invalid image");
    Image out = src;
    int key_ch = 0;
    if (key[1] > key[key_ch]) key_ch = 1;
    if (key[2] > key[key_ch]) key_ch = 2;
    for (std::size_t i = 0; i < out.px.size(); i += 4) {
        const float dr = out.px[i] - key[0], dg = out.px[i + 1] - key[1],
                    db = out.px[i + 2] - key[2];
        const float dist = std::sqrt(dr * dr + dg * dg + db * db);
        const float keep = smoothstep(tolerance, tolerance + std::max(softness, 1e-4f), dist);
        out.px[i + 3] *= keep;
        if (spill > 0.0f) {
            float other = 0.0f;
            for (int c = 0; c < 3; ++c)
                if (c != key_ch) other = std::max(other, out.px[i + c]);
            float& kc = out.px[i + key_ch];
            if (kc > other) kc = lerpf(kc, other, clamp01(spill) * (1.0f - keep * 0.5f));
        }
    }
    return out;
}

// ------------------------------------------------------------------- grain --
// Luminance-weighted grain: strongest in shadows/midtones, gentle in
// highlights, zero-mean per pixel hash so average brightness is preserved.
// Deterministic for a given seed (advance the seed per frame for animation).
inline Image grain(const Image& src, float amount = 0.08f,
                   std::uint32_t seed = 1) {
    require_valid(src, "grain: invalid image");
    if (amount == 0.0f) return src;
    Image out = src;
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            const float n = hash2i(x, y, seed) * 2.0f - 1.0f;
            const float lum = luminance(src.pixel(x, y));
            const float weight = 0.35f + 0.65f * (1.0f - lum);
            const float delta = n * amount * weight;
            for (int c = 0; c < 3; ++c)
                out.at(x, y, c) = clamp01(out.at(x, y, c) + delta);
        }
    return out;
}

// ------------------------------------------------------------ camera shake --
struct ShakePose {
    float dx = 0, dy = 0, rotation = 0;
};
// Smooth (noise-driven, not white jitter) shake pose at time t.
inline ShakePose shake_pose(float time_s, float amplitude_px, float rotation_rad,
                            float frequency = 6.0f, std::uint32_t seed = 1) {
    const float t = time_s * frequency;
    ShakePose pose;
    pose.dx = (value_noise(t, 3.7f, seed) - 0.5f) * 2.0f * amplitude_px;
    pose.dy = (value_noise(9.1f, t, seed + 13u) - 0.5f) * 2.0f * amplitude_px;
    pose.rotation = (value_noise(t * 0.83f, 21.3f, seed + 29u) - 0.5f) * 2.0f * rotation_rad;
    return pose;
}
inline Image camera_shake(const Image& src, float time_s, float amplitude_px,
                          float rotation_rad = 0.0f, float frequency = 6.0f,
                          std::uint32_t seed = 1) {
    require_valid(src, "camera_shake: invalid image");
    const ShakePose pose = shake_pose(time_s, amplitude_px, rotation_rad, frequency, seed);
    if (pose.dx == 0.0f && pose.dy == 0.0f && pose.rotation == 0.0f) return src;
    const float cx = (src.w - 1) * 0.5f, cy = (src.h - 1) * 0.5f;
    const float ca = std::cos(-pose.rotation), sa = std::sin(-pose.rotation);
    return warp(src, [&](float x, float y) {
        const float vx = x - cx - pose.dx, vy = y - cy - pose.dy;
        return Vec2{cx + vx * ca - vy * sa, cy + vx * sa + vy * ca};
    });
}

// ------------------------------------------------- time remap / frame blend -
inline Image blend_frames(const std::vector<Image>& frames,
                          const std::vector<float>& weights) {
    if (frames.empty() || frames.size() != weights.size())
        throw std::invalid_argument("blend_frames: frames/weights mismatch");
    float wsum = 0.0f;
    for (float w : weights) wsum += w;
    if (wsum == 0.0f) throw std::invalid_argument("blend_frames: zero weights");
    for (const Image& f : frames) require_same_size(frames[0], f, "blend_frames: size mismatch");
    Image out(frames[0].w, frames[0].h, {0, 0, 0, 0});
    for (std::size_t f = 0; f < frames.size(); ++f) {
        const float w = weights[f] / wsum;
        for (std::size_t i = 0; i < out.px.size(); ++i)
            out.px[i] += frames[f].px[i] * w;
    }
    out.clamp_all();
    return out;
}
inline Image frame_blend(const Image& a, const Image& b, float t) {
    return blend_frames({a, b}, {1.0f - clamp01(t), clamp01(t)});
}
// Sample a frame sequence at fractional position (time remapping with
// frame blending between neighbours); position clamps to the sequence.
inline Image time_remap(const std::vector<Image>& frames, float position) {
    if (frames.empty()) throw std::invalid_argument("time_remap: no frames");
    const float pos = std::clamp(position, 0.0f, static_cast<float>(frames.size() - 1));
    const int i0 = static_cast<int>(std::floor(pos));
    const int i1 = std::min(i0 + 1, static_cast<int>(frames.size()) - 1);
    if (i0 == i1) return frames[static_cast<std::size_t>(i0)];
    return frame_blend(frames[static_cast<std::size_t>(i0)],
                       frames[static_cast<std::size_t>(i1)], pos - i0);
}

// --------------------------------------------------------------- extrusion --
// Base shape/text extrusion: the alpha silhouette is stamped along an
// offset vector in shaded steps (the side wall), then the original face is
// composited on top. Works on any RGBA shape or glyph mask; it is a 2.5D
// stamp, not a 3D mesh, and says so.
inline Image extrude(const Image& src, float offset_x, float offset_y,
                     int steps = 16, float side_shade = 0.45f) {
    require_valid(src, "extrude: invalid image");
    steps = std::clamp(steps, 1, 256);
    Image out(src.w, src.h, {0, 0, 0, 0});
    auto stamp = [&](float ox, float oy, float shade, bool face) {
        for (int y = 0; y < src.h; ++y)
            for (int x = 0; x < src.w; ++x) {
                const Color c = sample(src, x - ox, y - oy, Edge::Transparent);
                if (c[3] <= 0.0f) continue;
                const std::size_t di = (static_cast<std::size_t>(y) * src.w + x) * 4;
                const float a = clamp01(c[3]);
                for (int ch = 0; ch < 3; ++ch) {
                    const float v = face ? c[ch] : c[ch] * shade;
                    out.px[di + ch] = v * a + out.px[di + ch] * (1.0f - a);
                }
                out.px[di + 3] = a + out.px[di + 3] * (1.0f - a);
            }
    };
    for (int s = steps; s >= 1; --s) {
        const float t = static_cast<float>(s) / steps;
        // Deeper steps darker: simple baked side shading.
        stamp(offset_x * t, offset_y * t, side_shade * (1.0f - 0.4f * t), false);
    }
    stamp(0.0f, 0.0f, 1.0f, true);
    out.clamp_all();
    return out;
}
// Glyph-placeholder mask: filled rectangles (e.g. measured glyph boxes from
// a text layout) as a white-on-transparent shape ready for extrude(). Real
// glyph outlines need a font rasteriser, which this header does not fake.
struct Rect { float x, y, w, h; };
inline Image glyph_rectangles_mask(int w, int h, const std::vector<Rect>& rects,
                                   Color fill = {1, 1, 1, 1}) {
    Image out(w, h, {0, 0, 0, 0});
    for (const Rect& r : rects) {
        const int x0 = std::max(0, static_cast<int>(std::floor(r.x)));
        const int y0 = std::max(0, static_cast<int>(std::floor(r.y)));
        const int x1 = std::min(w - 1, static_cast<int>(std::ceil(r.x + r.w)) - 1);
        const int y1 = std::min(h - 1, static_cast<int>(std::ceil(r.y + r.h)) - 1);
        for (int y = y0; y <= y1; ++y)
            for (int x = x0; x <= x1; ++x) out.set_pixel(x, y, fill);
    }
    return out;
}

// ------------------------------------------------------------------ lights --
enum class LightType { Ambient, Point, Spot };
struct Light {
    LightType type = LightType::Point;
    Vec2 pos{0, 0};        // px (point/spot)
    float z = 80.0f;       // height above the plane, px
    Color color{1, 1, 1, 1};
    float intensity = 1.0f;
    float range = 300.0f;  // falloff distance, px (point/spot)
    Vec2 direction{0, 1};  // spot aim on the plane, relative to pos
    float cone_angle = 0.6f;   // spot half-angle, radians
    float cone_softness = 0.25f;
};
// Diffuse shading over a heightfield derived from luminance: normals from
// the luminance gradient (height_scale in px), ambient + point/spot lights
// with inverse falloff and spot cone. Alpha is preserved.
inline Image apply_lights(const Image& src, const std::vector<Light>& lights,
                          float height_scale = 24.0f, float ambient = 0.25f) {
    require_valid(src, "apply_lights: invalid image");
    Image out = src;
    auto height_at = [&](int x, int y) {
        return luminance(src.pixel(edge_index(x, src.w, Edge::Clamp),
                                   edge_index(y, src.h, Edge::Clamp))) * height_scale;
    };
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            // Surface normal from height gradient.
            float nx = -(height_at(x + 1, y) - height_at(x - 1, y)) * 0.5f;
            float ny = -(height_at(x, y + 1) - height_at(x, y - 1)) * 0.5f;
            float nz = 1.0f;
            const float nl = std::sqrt(nx * nx + ny * ny + nz * nz);
            nx /= nl; ny /= nl; nz /= nl;
            Color light_rgb{ambient, ambient, ambient, 1};
            for (const Light& light : lights) {
                if (light.type == LightType::Ambient) {
                    for (int c = 0; c < 3; ++c)
                        light_rgb[c] += light.color[c] * light.intensity;
                    continue;
                }
                float lx = light.pos.x - x, ly = light.pos.y - y, lz = light.z;
                const float dist = std::sqrt(lx * lx + ly * ly + lz * lz);
                if (dist < 1e-6f) continue;
                lx /= dist; ly /= dist; lz /= dist;
                const float diffuse = std::max(0.0f, nx * lx + ny * ly + nz * lz);
                float falloff = clamp01(1.0f - dist / std::max(1.0f, light.range));
                falloff *= falloff;
                float cone = 1.0f;
                if (light.type == LightType::Spot) {
                    // Angle between spot axis (toward aim point on plane)
                    // and direction from light to this pixel.
                    float ax = light.direction.x, ay = light.direction.y, az = -light.z;
                    const float al = std::sqrt(ax * ax + ay * ay + az * az);
                    if (al < 1e-6f) continue;
                    ax /= al; ay /= al; az /= al;
                    const float cosang = -(lx * ax + ly * ay + lz * az);
                    const float ang = std::acos(std::clamp(cosang, -1.0f, 1.0f));
                    cone = 1.0f - smoothstep(light.cone_angle * (1.0f - clamp01(light.cone_softness)),
                                             light.cone_angle, ang);
                }
                const float k = diffuse * falloff * cone * light.intensity;
                for (int c = 0; c < 3; ++c) light_rgb[c] += light.color[c] * k;
            }
            for (int c = 0; c < 3; ++c)
                out.at(x, y, c) = clamp01(src.at(x, y, c) * light_rgb[c]);
        }
    return out;
}

// ------------------------------------------------------------------ shadow --
// Approximate drop shadow: blurred, offset copy of the alpha silhouette in
// black, composited behind the source. Same canvas size (shadow clips at
// the edges, as in most 2D compositors).
inline Image drop_shadow(const Image& src, float offset_x, float offset_y,
                         float blur_sigma = 4.0f, float opacity = 0.55f) {
    require_valid(src, "drop_shadow: invalid image");
    Image silhouette(src.w, src.h, {0, 0, 0, 0});
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            const Color c = sample(src, x - offset_x, y - offset_y, Edge::Transparent);
            silhouette.set_pixel(x, y, {0, 0, 0, clamp01(c[3]) * clamp01(opacity)});
        }
    Image out = gaussian_blur(silhouette, blur_sigma);
    for (std::size_t i = 0; i < out.px.size(); i += 4) {
        const float a = clamp01(src.px[i + 3]);
        for (int c = 0; c < 3; ++c)
            out.px[i + c] = src.px[i + c] * a + out.px[i + c] * (1.0f - a);
        out.px[i + 3] = a + out.px[i + 3] * (1.0f - a);
    }
    out.clamp_all();
    return out;
}

// ------------------------------------------------------------ depth of field -
// Variable blur from a depth map (R channel, 0 = near, 1 = far): pixels at
// `focus` stay sharp, circle of confusion grows with |depth-focus|/range.
// Approximation: sharp and fully-blurred plates mixed per pixel (documented
// honestly; a gather/scatter bokeh would be a bigger, separate pass).
inline Image depth_of_field(const Image& src, const Image& depth, float focus,
                            float range = 0.35f, float max_sigma = 6.0f) {
    require_same_size(src, depth, "depth_of_field: size mismatch");
    if (max_sigma <= 0.0f) return src;
    const Image blurred = gaussian_blur(src, max_sigma);
    Image out = src;
    for (int y = 0; y < src.h; ++y)
        for (int x = 0; x < src.w; ++x) {
            const float coc = clamp01(std::abs(depth.at(x, y, 0) - focus) /
                                      std::max(range, 1e-4f));
            for (int c = 0; c < 4; ++c)
                out.at(x, y, c) = lerpf(src.at(x, y, c), blurred.at(x, y, c), coc);
        }
    return out;
}
// Convenience: linear depth gradient (tilt-shift style), focus at focus_y.
inline Image depth_of_field_gradient(const Image& src, float focus_y,
                                     float range_px = 60.0f, float max_sigma = 6.0f) {
    require_valid(src, "depth_of_field_gradient: invalid image");
    Image depth(src.w, src.h);
    for (int y = 0; y < src.h; ++y) {
        const float d = clamp01(0.5f + (y - focus_y) / std::max(1.0f, range_px * 2.0f));
        for (int x = 0; x < src.w; ++x) depth.set_pixel(x, y, {d, d, d, 1});
    }
    return depth_of_field(src, depth, 0.5f, 0.5f, max_sigma);
}

}  // namespace vtool::fx
