// VTool native core: perceptual hashes + fast ranking. C++20, header-only.
//
// The Python fallback in vtool/native_bridge.py mirrors these algorithms
// exactly (same area-average resize, same tie-breaking), so results are
// identical with or without the compiled binary.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <queue>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vtool_native {

inline void check_hash_size(int hash_size) {
    if (hash_size < 1 || hash_size > 8)
        throw std::invalid_argument("hash_size must be in [1, 8]");
}

// Area-average resize of a grayscale image (row-major, any value range).
// Each output cell is the area-weighted mean of the source rectangle it
// covers; this is the reference definition shared with the Python port.
inline std::vector<double> resize_gray(std::span<const double> pixels,
                                       int width, int height,
                                       int out_w, int out_h) {
    if (width <= 0 || height <= 0 || out_w <= 0 || out_h <= 0)
        throw std::invalid_argument("dimensions must be positive");
    if (pixels.size() != static_cast<size_t>(width) * height)
        throw std::invalid_argument("pixels size != width*height");
    std::vector<double> out(static_cast<size_t>(out_w) * out_h, 0.0);
    for (int oy = 0; oy < out_h; ++oy) {
        const double y0 = static_cast<double>(oy) * height / out_h;
        const double y1 = static_cast<double>(oy + 1) * height / out_h;
        for (int ox = 0; ox < out_w; ++ox) {
            const double x0 = static_cast<double>(ox) * width / out_w;
            const double x1 = static_cast<double>(ox + 1) * width / out_w;
            double sum = 0.0;
            for (int y = static_cast<int>(y0); y < static_cast<int>(std::ceil(y1)); ++y) {
                const double wy = std::min(y1, y + 1.0) - std::max(y0, static_cast<double>(y));
                if (wy <= 0) continue;
                for (int x = static_cast<int>(x0); x < static_cast<int>(std::ceil(x1)); ++x) {
                    const double wx = std::min(x1, x + 1.0) - std::max(x0, static_cast<double>(x));
                    if (wx <= 0) continue;
                    sum += pixels[static_cast<size_t>(y) * width + x] * wx * wy;
                }
            }
            out[static_cast<size_t>(oy) * out_w + ox] = sum / ((x1 - x0) * (y1 - y0));
        }
    }
    return out;
}

// dHash: resize to (n+1) x n, bit = pixel brighter than right neighbour.
// Bits are packed MSB-first, row by row; n=8 gives the classic 64-bit hash.
inline std::uint64_t dhash(std::span<const double> pixels, int width,
                           int height, int hash_size = 8) {
    check_hash_size(hash_size);
    const auto small = resize_gray(pixels, width, height, hash_size + 1, hash_size);
    std::uint64_t hash = 0;
    for (int y = 0; y < hash_size; ++y)
        for (int x = 0; x < hash_size; ++x) {
            hash <<= 1;
            if (small[static_cast<size_t>(y) * (hash_size + 1) + x] >
                small[static_cast<size_t>(y) * (hash_size + 1) + x + 1])
                hash |= 1;
        }
    return hash;
}

// aHash: resize to n x n, bit = pixel brighter than the mean.
inline std::uint64_t ahash(std::span<const double> pixels, int width,
                           int height, int hash_size = 8) {
    check_hash_size(hash_size);
    const auto small = resize_gray(pixels, width, height, hash_size, hash_size);
    double mean = 0.0;
    for (double v : small) mean += v;
    mean /= static_cast<double>(small.size());
    std::uint64_t hash = 0;
    for (double v : small) {
        hash <<= 1;
        if (v > mean) hash |= 1;
    }
    return hash;
}

inline int hamming(std::uint64_t a, std::uint64_t b) {
    return std::popcount(a ^ b);
}

// Cosine similarity; 0.0 when either vector is zero (never NaN).
inline double cosine(std::span<const double> a, std::span<const double> b) {
    if (a.size() != b.size())
        throw std::invalid_argument("cosine: dimension mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

struct ScoredIndex {
    size_t index;
    double score;
};

// Top-k rows of `vectors` (flat, row-major, `dim` per row) by cosine with
// `query`. O(N*dim + N log k) via a bounded heap; ties keep the lower
// index first, matching the Python fallback.
inline std::vector<ScoredIndex> topk_cosine(std::span<const double> query,
                                            std::span<const double> vectors,
                                            size_t dim, size_t k) {
    if (dim == 0 || query.size() != dim || vectors.size() % dim != 0)
        throw std::invalid_argument("topk: dimension mismatch");
    const size_t n = vectors.size() / dim;
    k = std::min(k, n);
    if (k == 0) return {};
    // Min-heap by (score, -index): top is the worst kept element.
    using Node = std::pair<double, std::int64_t>;  // (score, -index)
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> heap;
    for (size_t i = 0; i < n; ++i) {
        const double s = cosine(query, vectors.subspan(i * dim, dim));
        const Node node{s, -static_cast<std::int64_t>(i)};
        if (heap.size() < k) {
            heap.push(node);
        } else if (node > heap.top()) {
            heap.pop();
            heap.push(node);
        }
    }
    std::vector<ScoredIndex> out;
    out.reserve(heap.size());
    while (!heap.empty()) {
        out.push_back({static_cast<size_t>(-heap.top().second), heap.top().first});
        heap.pop();
    }
    std::sort(out.begin(), out.end(), [](const ScoredIndex& a, const ScoredIndex& b) {
        return a.score != b.score ? a.score > b.score : a.index < b.index;
    });
    return out;
}

// k hashes closest to `target` by Hamming distance (near-duplicate search).
// Returns (index, distance), ascending distance, ties by lower index.
inline std::vector<std::pair<size_t, int>> nearest_hashes(
    std::uint64_t target, std::span<const std::uint64_t> hashes, size_t k) {
    k = std::min(k, hashes.size());
    std::vector<std::pair<size_t, int>> all;
    all.reserve(hashes.size());
    for (size_t i = 0; i < hashes.size(); ++i)
        all.emplace_back(i, hamming(target, hashes[i]));
    std::partial_sort(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(k),
                      all.end(), [](const auto& a, const auto& b) {
                          return a.second != b.second ? a.second < b.second
                                                       : a.first < b.first;
                      });
    all.resize(k);
    return all;
}

}  // namespace vtool_native
