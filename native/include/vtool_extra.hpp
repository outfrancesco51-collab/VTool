// VTool native extra: audio features, palette k-means, frame diff, ranking.
// Header-only C++20, deterministic, no third-party dependencies.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
namespace vtool_extra {
inline double rms(std::span<const double> x) {
  if (x.empty()) return 0.0;
  double s = 0; for (double v : x) s += v * v;
  return std::sqrt(s / static_cast<double>(x.size()));
}
inline double peak(std::span<const double> x) {
  double p = 0; for (double v : x) p = std::max(p, std::abs(v)); return p;
}
inline double zero_crossing_rate(std::span<const double> x) {
  if (x.size() < 2) return 0.0;
  size_t c = 0;
  for (size_t i = 1; i < x.size(); ++i) if ((x[i-1] < 0) != (x[i] < 0)) ++c;
  return static_cast<double>(c) / static_cast<double>(x.size() - 1);
}
// Mean absolute frame difference (scene-cut score), same-size frames.
inline double frame_diff(std::span<const double> a, std::span<const double> b) {
  if (a.size() != b.size() || a.empty()) throw std::invalid_argument("frame_diff size");
  double s = 0; for (size_t i = 0; i < a.size(); ++i) s += std::abs(a[i] - b[i]);
  return s / static_cast<double>(a.size());
}
struct Rgb { double r, g, b; };
// Deterministic k-means palette over RGB pixels (flat r,g,b triples 0..255).
inline std::vector<Rgb> palette_kmeans(std::span<const double> rgb, size_t k, int iters = 24) {
  if (rgb.size() % 3 != 0 || rgb.empty() || k == 0) throw std::invalid_argument("palette input");
  const size_t n = rgb.size() / 3; k = std::min(k, n);
  std::vector<Rgb> centers;
  for (size_t i = 0; i < k; ++i) {  // evenly spaced deterministic seeds
    const size_t idx = (i * n) / k;
    centers.push_back({rgb[idx*3], rgb[idx*3+1], rgb[idx*3+2]});
  }
  std::vector<size_t> assign(n, 0);
  for (int it = 0; it < iters; ++it) {
    for (size_t i = 0; i < n; ++i) {
      double best = 1e100;
      for (size_t c = 0; c < k; ++c) {
        const double dr = rgb[i*3]-centers[c].r, dg = rgb[i*3+1]-centers[c].g, db = rgb[i*3+2]-centers[c].b;
        const double d = dr*dr + dg*dg + db*db;
        if (d < best) { best = d; assign[i] = c; }
      }
    }
    std::vector<Rgb> sum(k, {0,0,0}); std::vector<size_t> cnt(k, 0);
    for (size_t i = 0; i < n; ++i) { auto& s = sum[assign[i]]; s.r += rgb[i*3]; s.g += rgb[i*3+1]; s.b += rgb[i*3+2]; ++cnt[assign[i]]; }
    for (size_t c = 0; c < k; ++c) if (cnt[c]) centers[c] = {sum[c].r/cnt[c], sum[c].g/cnt[c], sum[c].b/cnt[c]};
  }
  return centers;
}
// Reciprocal-rank fusion of ranked index lists (search result merging).
inline std::vector<std::pair<size_t,double>> rrf_fuse(
    const std::vector<std::vector<size_t>>& lists, double k = 60.0) {
  std::vector<std::pair<size_t,double>> out;
  for (const auto& list : lists)
    for (size_t rank = 0; rank < list.size(); ++rank) {
      const size_t id = list[rank]; const double add = 1.0 / (k + rank + 1);
      auto it = std::find_if(out.begin(), out.end(), [&](auto& p){ return p.first == id; });
      if (it == out.end()) out.emplace_back(id, add); else it->second += add;
    }
  std::sort(out.begin(), out.end(), [](auto& a, auto& b){
    return a.second != b.second ? a.second > b.second : a.first < b.first; });
  return out;
}
// Exponential moving average (watch-party sync / loudness smoothing).
inline std::vector<double> ema(std::span<const double> x, double alpha) {
  if (alpha <= 0 || alpha > 1) throw std::invalid_argument("alpha");
  std::vector<double> out; out.reserve(x.size()); double cur = 0; bool first = true;
  for (double v : x) { cur = first ? v : alpha * v + (1 - alpha) * cur; first = false; out.push_back(cur); }
  return out;
}
}  // namespace vtool_extra
