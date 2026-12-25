// FX core + FFI tests: plain checks, no framework. Exit != 0 on failure.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "vtool_ffi.h"
#include "vtool_fx.hpp"

using namespace vtool::fx;

static int failures = 0;
static int checks = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        ++checks;                                                       \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)
#define CHECK_NEAR(a, b, eps) CHECK(std::abs((a) - (b)) <= (eps))

static Image solid(int w, int h, Color c) { return Image(w, h, c); }
static double mean_lum(const Image& img) {
    double s = 0;
    for (int y = 0; y < img.h; ++y)
        for (int x = 0; x < img.w; ++x) s += luminance(img.pixel(x, y));
    return s / (img.w * img.h);
}
static bool same_pixels(const Image& a, const Image& b) {
    return a.w == b.w && a.h == b.h && a.px == b.px;
}
// Left black / right white vertical edge.
static Image edge_image(int w = 32, int h = 32) {
    Image img(w, h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const float v = x >= w / 2 ? 1.0f : 0.0f;
            img.set_pixel(x, y, {v, v, v, 1});
        }
    return img;
}

int main() {
    // ---- Image + uint8 conversion round-trip -----------------------------
    {
        std::vector<std::uint8_t> raw = {255, 0, 128, 255, 10, 20, 30, 40};
        Image img = from_rgba8(raw.data(), 2, 1);
        CHECK(img.w == 2 && img.h == 1 && img.px.size() == 8);
        CHECK_NEAR(img.at(0, 0, 0), 1.0f, 1e-6f);
        CHECK_NEAR(img.at(0, 0, 2), 128 / 255.0f, 1e-6f);
        CHECK(to_rgba8(img) == raw);
        bool threw = false;
        try { (void)from_rgba8(nullptr, 2, 1); }
        catch (const std::invalid_argument&) { threw = true; }
        CHECK(threw);
    }

    // ---- Noise / fractal --------------------------------------------------
    {
        Image a = generate_fractal(64, 48, 4.0f, 5, 42, 0.0f);
        Image b = generate_fractal(64, 48, 4.0f, 5, 42, 0.0f);
        Image c = generate_fractal(64, 48, 4.0f, 5, 43, 0.0f);
        Image evolved = generate_fractal(64, 48, 4.0f, 5, 42, 1.5f);
        CHECK(a.w == 64 && a.h == 48);
        CHECK(same_pixels(a, b));                 // seed determinism
        CHECK(!same_pixels(a, c));                // seed matters
        CHECK(!same_pixels(a, evolved));          // evolution moves domain
        bool in_range = true;
        for (float v : a.px) in_range = in_range && v >= 0.0f && v <= 1.0f;
        CHECK(in_range);
        const double m = mean_lum(a);
        CHECK(m > 0.35 && m < 0.65);              // fbm centred near 0.5
        CHECK(value_noise(3.25f, 7.5f, 9) == value_noise(3.25f, 7.5f, 9));
        const float t = turbulence(1.3f, 2.9f, 5, 3);
        CHECK(t >= 0.0f && t <= 1.0f);
        // Higher contrast spreads values further from mid-grey.
        Image hi = generate_fractal(64, 48, 4.0f, 5, 42, 0.0f, 2.5f);
        double spread_a = 0, spread_hi = 0;
        for (std::size_t i = 0; i < a.px.size(); i += 4) {
            spread_a += std::abs(a.px[i] - 0.5f);
            spread_hi += std::abs(hi.px[i] - 0.5f);
        }
        CHECK(spread_hi > spread_a);
    }

    // ---- Particles ---------------------------------------------------------
    {
        ParticleParams pp;
        pp.emitter = {32, 32};
        pp.rate = 100.0f;
        pp.life = 2.0f;
        pp.gravity = {0, 0};
        pp.speed = 10.0f;
        pp.seed = 7;
        ParticleSystem ps(pp);
        ps.step(0.1f);
        CHECK(ps.alive() == 10);                  // rate * dt exactly
        ps.step(0.1f);
        CHECK(ps.alive() == 20);
        // Determinism: same seed -> identical particle state.
        ParticleSystem ps2(pp);
        ps2.step(0.1f);
        ps2.step(0.1f);
        CHECK(ps.particles[0].pos.x == ps2.particles[0].pos.x);
        CHECK(ps.particles[5].vel.y == ps2.particles[5].vel.y);
        // Gravity accelerates downward.
        ParticleParams pg = pp;
        pg.rate = 10.0f; pg.speed = 0.0f; pg.gravity = {0, 100.0f};
        ParticleSystem grav(pg);
        grav.step(0.1f);                          // spawn 1
        const float y0 = grav.particles[0].pos.y;
        grav.step(0.5f);
        CHECK(grav.particles[0].vel.y > 40.0f);
        CHECK(grav.particles[0].pos.y > y0);
        // Death after life expires (rate 0 after first spawn).
        ParticleParams pd = pp;
        pd.rate = 10.0f; pd.life = 0.2f;
        ParticleSystem dying(pd);
        dying.step(0.1f);
        CHECK(dying.alive() == 1);
        dying.p.rate = 0.0f;
        dying.step(0.5f);
        CHECK(dying.alive() == 0);
        // Render adds energy additively onto a black plate.
        Image plate = solid(64, 64, {0, 0, 0, 1});
        const double before = mean_lum(plate);
        ps.step(0.2f);                            // age so fade-in completes
        ps.render(plate);
        CHECK(mean_lum(plate) > before + 0.001);
        CHECK(plate.at(32, 32, 0) > 0.0f);
        // Turbulence changes trajectories vs still air.
        ParticleParams pt = pp;
        pt.turbulence = 300.0f;
        ParticleSystem turb(pt), calm(pp);
        for (int i = 0; i < 10; ++i) { turb.step(0.05f); calm.step(0.05f); }
        CHECK(std::abs(turb.particles[0].pos.x - calm.particles[0].pos.x) > 0.01f);
    }

    // ---- Displacement / echo / motion tile --------------------------------
    {
        Image src = edge_image();
        Image flat_map = solid(32, 32, {0.5f, 0.5f, 0, 1});
        CHECK(same_pixels(displacement_map(src, flat_map, 10, 10), src));
        CHECK(same_pixels(displacement_map(src, generate_fractal(32, 32), 0, 0), src));
        Image push_map = solid(32, 32, {1.0f, 0.5f, 0, 1});  // sample +x
        Image pushed = displacement_map(src, push_map, 8, 0);
        CHECK(pushed.at(10, 16, 0) > 0.9f);       // white pulled leftwards
        CHECK(src.at(10, 16, 0) == 0.0f);

        EchoTrail echo(0.5f);
        Image dot = solid(16, 16, {0, 0, 0, 1});
        dot.set_pixel(4, 8, {1, 1, 1, 1});
        Image f1 = echo.apply(dot);
        CHECK_NEAR(f1.at(4, 8, 0), 1.0f, 1e-6f);
        Image moved = solid(16, 16, {0, 0, 0, 1});
        moved.set_pixel(10, 8, {1, 1, 1, 1});
        Image f2 = echo.apply(moved);
        CHECK_NEAR(f2.at(10, 8, 0), 1.0f, 1e-6f);  // new frame full
        CHECK_NEAR(f2.at(4, 8, 0), 0.5f, 1e-6f);   // ghost decayed by half
        Image f3 = echo.apply(solid(16, 16, {0, 0, 0, 1}));
        CHECK_NEAR(f3.at(4, 8, 0), 0.25f, 1e-6f);

        Image tiled = motion_tile(src, 16, 0, false);  // wrap half width
        CHECK(tiled.at(0, 16, 0) > 0.9f);          // white wrapped to left
        CHECK(same_pixels(motion_tile(src, 0, 0), src));
        Image mirrored = motion_tile(src, 8, 0, true);
        CHECK(mirrored.w == 32 && !same_pixels(mirrored, src));
    }

    // ---- Radial / zoom blur, sweep, glow -----------------------------------
    {
        Image src = edge_image(64, 64);
        CHECK(same_pixels(radial_blur(src, 32, 32, 0.0f), src));
        CHECK(same_pixels(zoom_blur(src, 32, 32, 0.0f), src));
        Image dot = solid(64, 64, {0, 0, 0, 1});
        dot.set_pixel(48, 32, {1, 1, 1, 1});
        Image spun = radial_blur(dot, 32, 32, 0.8f, 24);
        CHECK(spun.at(48, 32, 0) < 1.0f);          // energy smeared along arc
        CHECK(spun.at(47, 38, 0) > 0.0f);          // ...to neighbouring angles
        Image zoomed = zoom_blur(dot, 32, 32, 0.5f, 24);
        CHECK(zoomed.at(56, 32, 0) > 0.0f);        // streak trails outward
        CHECK(zoomed.at(48, 32, 0) < 1.0f);
        CHECK(zoomed.at(40, 32, 0) == 0.0f);       // no streak inside radius

        Image grey = solid(64, 64, {0.2f, 0.2f, 0.2f, 1});
        Image swept = light_sweep(grey, 0.5f, 0.2f, 0.8f, 0.0f);
        CHECK(swept.at(32, 32, 0) > 0.5f);         // band centre brightened
        CHECK_NEAR(swept.at(2, 2, 0), 0.2f, 0.01f);  // far corner untouched-ish
        Image swept_early = light_sweep(grey, 0.05f, 0.2f, 0.8f, 0.0f);
        CHECK(swept_early.at(4, 32, 0) > swept_early.at(60, 32, 0));

        Image black = solid(32, 32, {0, 0, 0, 1});
        CHECK(mean_lum(glow(black, 0.6f, 4.0f, 1.0f)) < 1e-6);  // nothing to glow
        Image bright_dot = solid(32, 32, {0, 0, 0, 1});
        bright_dot.set_pixel(16, 16, {1, 1, 1, 1});
        Image glowed = glow(bright_dot, 0.6f, 3.0f, 1.0f);
        CHECK(glowed.at(19, 16, 0) > 0.01f);       // halo spreads
        CHECK(glowed.at(16, 16, 0) >= 0.99f);      // core stays
        Image dim = solid(32, 32, {0.3f, 0.3f, 0.3f, 1});
        CHECK_NEAR(glow(dim, 0.6f, 3.0f, 1.0f).at(16, 16, 0), 0.3f, 0.01f);
        // Gaussian blur of a constant is the constant; edge softens.
        CHECK_NEAR(gaussian_blur(dim, 2.0f).at(5, 5, 0), 0.3f, 1e-5f);
        Image soft_edge = gaussian_blur(edge_image(), 2.0f);
        CHECK(soft_edge.at(15, 16, 0) > 0.05f && soft_edge.at(15, 16, 0) < 0.5f);
    }

    // ---- Lens / chromatic ---------------------------------------------------
    {
        Image src = edge_image(64, 64);
        CHECK(same_pixels(lens_distortion(src, 0.0f, 0.0f), src));
        Image barrel = lens_distortion(src, -0.4f);
        CHECK(!same_pixels(barrel, src));
        CHECK_NEAR(barrel.at(32, 32, 0), src.at(32, 32, 0), 0.6f);  // centre ~stable
        CHECK(same_pixels(chromatic_aberration(src, 0.0f), src));
        Image white_dot = solid(64, 64, {0, 0, 0, 1});
        for (int y = 28; y < 36; ++y)
            for (int x = 52; x < 60; ++x) white_dot.set_pixel(x, y, {1, 1, 1, 1});
        Image ca = chromatic_aberration(white_dot, 6.0f);
        // R sampled outward, B inward: at the block's inner edge R arrives
        // before B; green (unshifted) matches the source.
        CHECK(ca.at(50, 32, 0) != ca.at(50, 32, 2));
        CHECK(ca.at(56, 32, 1) == 1.0f);
    }

    // ---- Liquify / puppet ---------------------------------------------------
    {
        Image src = edge_image(64, 64);
        CHECK(same_pixels(liquify(src, 32, 32, 20, 0.0f, LiquifyMode::Twirl), src));
        Image twirled = liquify(src, 32, 32, 24, 1.2f, LiquifyMode::Twirl);
        CHECK(!same_pixels(twirled, src));
        CHECK(twirled.at(2, 2, 0) == src.at(2, 2, 0));   // outside radius
        Image pinched = liquify(src, 32, 32, 24, 0.8f, LiquifyMode::Pinch);
        CHECK(!same_pixels(pinched, src));
        Image pushed = liquify(src, 32, 32, 24, 1.0f, LiquifyMode::Push, 10, 0);
        // Dragging +x moves the white edge right: a formerly white pixel
        // just right of the edge now samples the black side.
        CHECK(pushed.at(36, 32, 0) < src.at(36, 32, 0));
        CHECK(pushed.at(60, 32, 0) == src.at(60, 32, 0));  // outside falloff

        CHECK(same_pixels(puppet_warp(src, {}), src));
        CHECK(same_pixels(puppet_warp(src, {{{10, 10}, {10, 10}}}), src));
        // Single pin: white material at (48,32) moved to (20,32).
        Image warped = puppet_warp(src, {{{48, 32}, {20, 32}}});
        CHECK(warped.at(20, 32, 0) > 0.9f);
        CHECK(src.at(20, 32, 0) == 0.0f);
    }

    // ---- Bezier roto mask ---------------------------------------------------
    {
        // Rounded-square-ish closed path covering roughly [10..54]^2.
        auto line = [](Vec2 a, Vec2 b) {
            return Cubic{a,
                         {a.x + (b.x - a.x) / 3, a.y + (b.y - a.y) / 3},
                         {a.x + 2 * (b.x - a.x) / 3, a.y + 2 * (b.y - a.y) / 3},
                         b};
        };
        std::vector<Cubic> path = {line({10, 10}, {54, 10}), line({54, 10}, {54, 54}),
                                   line({54, 54}, {10, 54}), line({10, 54}, {10, 10})};
        Image mask = bezier_mask(64, 64, path, 0.0f);
        CHECK(mask.at(32, 32, 0) == 1.0f);
        CHECK(mask.at(2, 2, 0) == 0.0f);
        Image feathered = bezier_mask(64, 64, path, 8.0f);
        const float edge_v = feathered.at(10, 32, 0);
        CHECK(edge_v > 0.1f && edge_v < 0.9f);     // feather = mid value at edge
        CHECK(feathered.at(32, 32, 0) == 1.0f);
        Image inv = bezier_mask(64, 64, path, 0.0f, true);
        CHECK(inv.at(32, 32, 0) == 0.0f && inv.at(2, 2, 0) == 1.0f);
        Image masked = apply_mask(solid(64, 64, {1, 0, 0, 1}), mask);
        CHECK(masked.at(32, 32, 3) == 1.0f && masked.at(2, 2, 3) == 0.0f);
        // Curved path: circle-ish blob contains its centre.
        const float k = 0.5523f * 20.0f;
        std::vector<Cubic> blob = {
            {{32, 12}, {32 + k, 12}, {52, 32 - k}, {52, 32}},
            {{52, 32}, {52, 32 + k}, {32 + k, 52}, {32, 52}},
            {{32, 52}, {32 - k, 52}, {12, 32 + k}, {12, 32}},
            {{12, 32}, {12, 32 - k}, {32 - k, 12}, {32, 12}}};
        Image blob_mask = bezier_mask(64, 64, blob, 2.0f);
        CHECK(blob_mask.at(32, 32, 0) == 1.0f);
        CHECK(blob_mask.at(14, 14, 0) < 0.5f);     // corner outside the curve
    }

    // ---- Chroma key ----------------------------------------------------------
    {
        Image plate(4, 1);
        plate.set_pixel(0, 0, {0, 1, 0, 1});          // pure key green
        plate.set_pixel(1, 0, {1, 0, 0, 1});          // red subject
        plate.set_pixel(2, 0, {0.2f, 0.9f, 0.2f, 1}); // greenish fringe
        plate.set_pixel(3, 0, {0.5f, 0.5f, 0.5f, 1}); // neutral grey
        Image keyed = chroma_key(plate, {0, 1, 0, 1}, 0.25f, 0.35f, 0.9f);
        CHECK(keyed.at(0, 0, 3) < 0.01f);             // green removed
        CHECK(keyed.at(1, 0, 3) > 0.99f);             // red kept
        CHECK_NEAR(keyed.at(1, 0, 0), 1.0f, 1e-6f);
        CHECK(keyed.at(2, 0, 1) < 0.9f);              // spill suppressed
        CHECK(keyed.at(3, 0, 3) > 0.9f);              // grey mostly kept
    }

    // ---- Grain / shake / time ------------------------------------------------
    {
        Image grey = solid(64, 64, {0.5f, 0.5f, 0.5f, 1});
        Image g1 = grain(grey, 0.1f, 5);
        Image g2 = grain(grey, 0.1f, 5);
        Image g3 = grain(grey, 0.1f, 6);
        CHECK(same_pixels(g1, g2));                   // deterministic seed
        CHECK(!same_pixels(g1, g3));
        CHECK(std::abs(mean_lum(g1) - 0.5) < 0.01);   // zero-mean
        double var = 0;
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x) {
                const double d = g1.at(x, y, 0) - 0.5;
                var += d * d;
            }
        CHECK(var / (64 * 64) > 0.0005);              // real variance added
        CHECK(g1.at(10, 10, 3) == 1.0f);              // alpha untouched
        CHECK(same_pixels(grain(grey, 0.0f, 5), grey));

        ShakePose p1 = shake_pose(1.25f, 8.0f, 0.02f, 6.0f, 3);
        ShakePose p2 = shake_pose(1.25f, 8.0f, 0.02f, 6.0f, 3);
        CHECK(p1.dx == p2.dx && p1.dy == p2.dy && p1.rotation == p2.rotation);
        CHECK(std::abs(p1.dx) <= 8.0f && std::abs(p1.rotation) <= 0.02f);
        Image src = edge_image(64, 64);
        CHECK(same_pixels(camera_shake(src, 1.0f, 0.0f, 0.0f), src));
        CHECK(!same_pixels(camera_shake(src, 0.37f, 6.0f, 0.03f), src));
        // Smoothness: nearby times give nearby poses (not white jitter).
        ShakePose pa = shake_pose(2.0f, 8.0f, 0.0f);
        ShakePose pb = shake_pose(2.01f, 8.0f, 0.0f);
        CHECK(std::abs(pa.dx - pb.dx) < 1.0f);

        Image black = solid(8, 8, {0, 0, 0, 1});
        Image white = solid(8, 8, {1, 1, 1, 1});
        CHECK_NEAR(frame_blend(black, white, 0.25f).at(0, 0, 0), 0.25f, 1e-6f);
        CHECK_NEAR(blend_frames({black, white}, {3, 1}).at(0, 0, 0), 0.25f, 1e-6f);
        std::vector<Image> seq = {black, white, black};
        CHECK_NEAR(time_remap(seq, 0.5f).at(0, 0, 0), 0.5f, 1e-6f);
        CHECK_NEAR(time_remap(seq, 1.0f).at(0, 0, 0), 1.0f, 1e-6f);
        CHECK_NEAR(time_remap(seq, 99.0f).at(0, 0, 0), 0.0f, 1e-6f);  // clamped
    }

    // ---- Extrusion ------------------------------------------------------------
    {
        Image shape = glyph_rectangles_mask(64, 64, {{10, 10, 20, 20}});
        CHECK(shape.at(20, 20, 3) == 1.0f && shape.at(50, 50, 3) == 0.0f);
        Image ext = extrude(shape, 16, 12, 16, 0.45f);
        CHECK(ext.at(20, 20, 0) > 0.95f);             // front face bright
        CHECK(ext.at(40, 34, 3) > 0.5f);              // side wall reaches offset
        CHECK(ext.at(40, 34, 0) < ext.at(20, 20, 0)); // side shaded darker
        CHECK(ext.at(5, 5, 3) == 0.0f);               // nothing up-left
        Image flat = extrude(shape, 0, 0);
        CHECK_NEAR(flat.at(20, 20, 0), 1.0f, 0.01f);
    }

    // ---- Lights / shadow / DOF -------------------------------------------------
    {
        Image grey = solid(64, 64, {0.8f, 0.8f, 0.8f, 1});
        // Ambient only: uniform scale.
        Light amb; amb.type = LightType::Ambient; amb.intensity = 0.5f;
        Image lit_amb = apply_lights(grey, {amb}, 24.0f, 0.0f);
        CHECK_NEAR(lit_amb.at(10, 10, 0), 0.4f, 0.01f);
        CHECK_NEAR(lit_amb.at(50, 50, 0), 0.4f, 0.01f);
        // Point light: near brighter than far.
        Light point; point.type = LightType::Point;
        point.pos = {16, 32}; point.z = 40; point.range = 200; point.intensity = 1.6f;
        Image lit_point = apply_lights(grey, {point}, 24.0f, 0.05f);
        CHECK(lit_point.at(16, 32, 0) > lit_point.at(60, 32, 0) + 0.1f);
        // Spot aimed down-frame from top centre: inside cone brighter.
        Light spot; spot.type = LightType::Spot;
        spot.pos = {32, 4}; spot.z = 60; spot.range = 300;
        spot.direction = {0, 40}; spot.cone_angle = 0.35f; spot.intensity = 2.0f;
        Image lit_spot = apply_lights(grey, {spot}, 24.0f, 0.02f);
        CHECK(lit_spot.at(32, 44, 0) > lit_spot.at(4, 44, 0) + 0.05f);
        // Heightfield shading: a luminance step gets directional shading,
        // so the lit result is not just a uniform scale of the source.
        Image step_img = edge_image(64, 64);
        Light side; side.type = LightType::Point;
        side.pos = {8, 32}; side.z = 30; side.range = 300; side.intensity = 1.5f;
        Image shaded = apply_lights(step_img, {side}, 40.0f, 0.1f);
        CHECK(shaded.at(40, 32, 0) > 0.1f);           // white side lit
        CHECK(shaded.at(8, 32, 0) < 0.05f);           // black side stays dark

        Image block = glyph_rectangles_mask(64, 64, {{10, 10, 20, 20}},
                                            {1, 1, 1, 1});
        Image shadowed = drop_shadow(block, 10, 8, 2.0f, 0.6f);
        CHECK(shadowed.at(20, 20, 0) > 0.95f);        // subject preserved
        CHECK(shadowed.at(36, 32, 3) > 0.15f);        // shadow alpha offset
        CHECK(shadowed.at(36, 32, 0) < 0.2f);         // shadow is dark
        CHECK(shadowed.at(4, 4, 3) < 0.05f);          // no shadow up-left

        // Checkerboard: in-focus half keeps contrast, blurred half loses it.
        Image checker(64, 64);
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x) {
                const float v = ((x / 4) + (y / 4)) % 2 ? 1.0f : 0.0f;
                checker.set_pixel(x, y, {v, v, v, 1});
            }
        Image depth(64, 64);
        for (int y = 0; y < 64; ++y)
            for (int x = 0; x < 64; ++x) {
                const float d = x < 32 ? 0.5f : 1.0f;
                depth.set_pixel(x, y, {d, d, d, 1});
            }
        Image dof = depth_of_field(checker, depth, 0.5f, 0.4f, 4.0f);
        CHECK_NEAR(dof.at(10, 10, 0), checker.at(10, 10, 0), 1e-6f);  // sharp
        const float blur_contrast =
            std::abs(dof.at(50, 10, 0) - dof.at(54, 10, 0));
        const float sharp_contrast =
            std::abs(checker.at(50, 10, 0) - checker.at(54, 10, 0));
        CHECK(blur_contrast < sharp_contrast * 0.6f);
        Image tilt = depth_of_field_gradient(checker, 32.0f, 20.0f, 4.0f);
        CHECK_NEAR(tilt.at(32, 32, 0), checker.at(32, 32, 0), 0.05f);
    }

    // ---- Simple grades ---------------------------------------------------------
    {
        Image c = solid(4, 4, {0.25f, 0.5f, 1.0f, 0.7f});
        Image inv = invert(c);
        CHECK_NEAR(inv.at(0, 0, 0), 0.75f, 1e-6f);
        CHECK_NEAR(inv.at(0, 0, 3), 0.7f, 1e-6f);     // alpha preserved
        Image gs = grayscale(c);
        CHECK(gs.at(0, 0, 0) == gs.at(0, 0, 1) && gs.at(0, 0, 1) == gs.at(0, 0, 2));
        Image post = posterize(solid(2, 2, {0.3f, 0.6f, 0.9f, 1}), 2);
        CHECK(post.at(0, 0, 0) == 0.0f && post.at(0, 0, 2) == 1.0f);
        Image vig = vignette(solid(64, 64, {1, 1, 1, 1}), 0.9f);
        CHECK(vig.at(32, 32, 0) > vig.at(0, 0, 0) + 0.3f);
    }

    // ---- FFI -------------------------------------------------------------------
    {
        CHECK(std::string(vtool_ffi_version()) == "6.5.1.0");
        std::vector<std::uint8_t> buf(64 * 48 * 4, 0);
        CHECK(vtool_ffi_composite_demo(buf.data(), 64, 48, 0.0f) == 0);
        long energy = 0;
        bool alpha_ok = true;
        for (std::size_t i = 0; i < buf.size(); i += 4) {
            energy += buf[i];
            alpha_ok = alpha_ok && buf[i + 3] == 255;
            // Demo plate is black/white: channels stay equal.
            alpha_ok = alpha_ok && buf[i] == buf[i + 1] && buf[i + 1] == buf[i + 2];
        }
        CHECK(energy > 0);
        CHECK(alpha_ok);
        std::vector<std::uint8_t> buf2(64 * 48 * 4, 0);
        CHECK(vtool_ffi_composite_demo(buf2.data(), 64, 48, 2.0f) == 0);
        CHECK(buf != buf2);                            // time animates scene
        CHECK(vtool_ffi_composite_demo(nullptr, 64, 48, 0.0f) == -1);
        CHECK(vtool_ffi_composite_demo(buf.data(), 0, 48, 0.0f) == -1);
        CHECK(vtool_ffi_composite_demo(buf.data(), -4, 48, 0.0f) == -1);

        auto one_px = [](std::uint8_t r, std::uint8_t g, std::uint8_t b) {
            return std::vector<std::uint8_t>{r, g, b, 255};
        };
        auto px = one_px(10, 200, 30);
        CHECK(vtool_ffi_fx_apply(px.data(), 1, 1, "invert", 1.0f) == 0);
        CHECK(px[0] == 245 && px[1] == 55 && px[2] == 225 && px[3] == 255);
        px = one_px(255, 0, 0);
        CHECK(vtool_ffi_fx_apply(px.data(), 1, 1, "grayscale", 1.0f) == 0);
        CHECK(px[0] == px[1] && px[1] == px[2] && px[0] > 40 && px[0] < 70);
        px = one_px(128, 128, 128);
        CHECK(vtool_ffi_fx_apply(px.data(), 1, 1, "posterize", 2.0f) == 0);
        CHECK(px[0] == 255);
        for (const char* name : {"vignette", "grain", "chromatic", "blur", "glow"}) {
            std::vector<std::uint8_t> img(16 * 16 * 4, 200);
            for (std::size_t i = 3; i < img.size(); i += 4) img[i] = 255;
            CHECK(vtool_ffi_fx_apply(img.data(), 16, 16, name, 0.5f) == 0);
        }
        px = one_px(1, 2, 3);
        const auto before = px;
        CHECK(vtool_ffi_fx_apply(px.data(), 1, 1, "does-not-exist", 1.0f) == -2);
        CHECK(px == before);                           // untouched on -2
        CHECK(vtool_ffi_fx_apply(nullptr, 1, 1, "invert", 1.0f) == -1);
        CHECK(vtool_ffi_fx_apply(px.data(), 1, 1, nullptr, 1.0f) == -1);

        // PSD header: build a real 26-byte header (3ch, 800x600, 8bit, RGB).
        std::vector<std::uint8_t> psd(26, 0);
        std::memcpy(psd.data(), "8BPS", 4);
        psd[5] = 1;                                    // version 1
        psd[13] = 3;                                   // channels
        psd[16] = 0x02; psd[17] = 0x58;                // height 600
        psd[20] = 0x03; psd[21] = 0x20;                // width 800
        psd[23] = 8;                                   // depth
        psd[25] = 3;                                   // color mode RGB
        char json[256];
        const int needed = vtool_ffi_psd_info(psd.data(), psd.size(), json, sizeof(json));
        CHECK(needed > 0 && needed == static_cast<int>(std::strlen(json)));
        const std::string js(json);
        CHECK(js.find("\"width\":800") != std::string::npos);
        CHECK(js.find("\"height\":600") != std::string::npos);
        CHECK(js.find("\"channels\":3") != std::string::npos);
        CHECK(js.find("\"depth\":8") != std::string::npos);
        CHECK(js.find("\"color_mode_name\":\"RGB\"") != std::string::npos);
        // Two-call sizing: NULL / tiny buffer returns needed, writes nothing.
        CHECK(vtool_ffi_psd_info(psd.data(), psd.size(), nullptr, 0) == needed);
        char tiny[8] = {'x', 'x', 'x', 'x', 'x', 'x', 'x', '\0'};
        CHECK(vtool_ffi_psd_info(psd.data(), psd.size(), tiny, sizeof(tiny)) == needed);
        CHECK(tiny[0] == 'x');
        // Rejects: bad signature, truncated, PSB version, absurd width.
        auto bad = psd; bad[0] = 'X';
        CHECK(vtool_ffi_psd_info(bad.data(), bad.size(), json, sizeof(json)) == -1);
        CHECK(vtool_ffi_psd_info(psd.data(), 20, json, sizeof(json)) == -1);
        bad = psd; bad[5] = 2;
        CHECK(vtool_ffi_psd_info(bad.data(), bad.size(), json, sizeof(json)) == -1);
        bad = psd; bad[18] = 0xFF; bad[19] = 0xFF; bad[20] = 0xFF; bad[21] = 0xFF;
        CHECK(vtool_ffi_psd_info(bad.data(), bad.size(), json, sizeof(json)) == -1);
        CHECK(vtool_ffi_psd_info(nullptr, 26, json, sizeof(json)) == -1);
    }

    std::printf("%d checks, %d failure(s)\n", checks, failures);
    if (!failures) std::printf("all fx tests passed\n");
    return failures ? 1 : 0;
}
