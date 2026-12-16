// Native core tests: plain asserts, no framework. Exit code = failures.
#include <cmath>
#include <cstdio>
#include <vector>

#include "vtool_native.hpp"
#include "vtool_extra.hpp"

using namespace vtool_native;

static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)

int main() {
    // Strictly decreasing rows: every dHash bit set. Increasing: none.
    std::vector<double> dec, inc;
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 9; ++x) {
            dec.push_back(200 - x * 20);
            inc.push_back(x * 20);
        }
    CHECK(dhash(dec, 9, 8) == 0xFFFFFFFFFFFFFFFFULL);
    CHECK(dhash(inc, 9, 8) == 0);
    CHECK(hamming(dhash(dec, 9, 8), dhash(inc, 9, 8)) == 64);
    CHECK(hamming(0b1010, 0b1001) == 2);

    // aHash: left half bright -> each row 11110000.
    std::vector<double> half;
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x) half.push_back(x < 4 ? 255 : 0);
    CHECK(ahash(half, 8, 8) == 0xF0F0F0F0F0F0F0F0ULL);
    // Uniform image: nothing above the mean.
    CHECK(ahash(std::vector<double>(64, 128), 8, 8) == 0);

    // Resize of a constant image stays constant at any size; smaller
    // hash_size packs fewer bits.
    CHECK(dhash(std::vector<double>(100 * 100, 7), 100, 100, 4) == 0);
    bool threw = false;
    try {
        (void)dhash(dec, 9, 8, 9);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);

    // Cosine: identical, orthogonal, opposite, zero vector.
    const std::vector<double> a{1, 0}, b{0, 1}, c{-1, 0}, z{0, 0};
    CHECK(std::abs(cosine(a, a) - 1.0) < 1e-12);
    CHECK(cosine(a, b) == 0.0);
    CHECK(std::abs(cosine(a, c) + 1.0) < 1e-12);
    CHECK(cosine(a, z) == 0.0);

    // Top-k: order, tie by lower index, k clamped to N.
    const std::vector<double> query{1, 0};
    const std::vector<double> vecs{1, 0, 0, 1, 1, 0, 2, 2};  // 4 rows
    const auto top = topk_cosine(query, vecs, 2, 3);
    CHECK(top.size() == 3);
    CHECK(top[0].index == 0 && top[1].index == 2);  // tie at 1.0
    CHECK(top[2].index == 3);
    CHECK(topk_cosine(query, vecs, 2, 99).size() == 4);
    CHECK(topk_cosine(query, vecs, 2, 0).empty());

    // Nearest hashes by Hamming distance.
    const std::vector<std::uint64_t> hashes{0xFF, 0xFE, 0x00, 0x0F};
    const auto near = nearest_hashes(0xFF, hashes, 2);
    CHECK(near.size() == 2);
    CHECK(near[0].first == 0 && near[0].second == 0);
    CHECK(near[1].first == 1 && near[1].second == 1);

    // Extra: audio features, palette, RRF, EMA, frame diff.
    const std::vector<double> wave{1,-1,1,-1};
    CHECK(std::abs(vtool_extra::rms(wave)-1.0)<1e-12);
    CHECK(vtool_extra::peak(wave)==1.0);
    CHECK(vtool_extra::zero_crossing_rate(wave)==1.0);
    CHECK(vtool_extra::frame_diff(wave,wave)==0.0);
    const std::vector<double> px{255,0,0, 250,10,10, 0,0,255, 10,10,250};
    CHECK(vtool_extra::palette_kmeans(px,2).size()==2);
    CHECK(vtool_extra::rrf_fuse({{1,2},{2,3}})[0].first==2);
    CHECK(vtool_extra::ema(wave,1.0).size()==4);
    std::printf(failures ? "%d failure(s)\n" : "all native tests passed\n",
                failures);
    return failures ? 1 : 0;
}
