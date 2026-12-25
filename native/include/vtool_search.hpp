// VTool native search/ML core: tokenization, query expansion, BM25F
// inverted index, TF-IDF, hashing embeddings, rank fusion, MMR,
// near-duplicate clustering, provider bandit (UCB/Beta), LinUCB and
// IR metrics. Header-only C++20, deterministic, stdlib only.
//
// This mirrors the algorithms in vtool/scoring.py (same formulas and
// tie-breaking: higher score first, then lower index / lexicographic
// id). Hashing differs on purpose: FNV-1a here vs blake2b in Python,
// so embedding vectors are NOT interchangeable across the boundary;
// rankings within each engine are self-consistent.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstdio>
#include <functional>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vtool_search {

// ---------------------------------------------------------------------
// Tokenization / normalization
// ---------------------------------------------------------------------
// Lowercase + fold common Latin-1 accents (UTF-8 C3 xx sequences for
// à..ÿ) to ASCII, split on anything that is not [a-z0-9].
inline std::vector<std::string> tokenize(std::string_view text) {
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&] {
        if (!cur.empty()) { out.push_back(cur); cur.clear(); }
    };
    for (size_t i = 0; i < text.size(); ++i) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        char folded = 0;
        if (c == 0xC3 && i + 1 < text.size()) {  // à-ÿ in UTF-8
            const unsigned char d = static_cast<unsigned char>(text[i + 1]);
            if (d >= 0xA0 && d <= 0xA5) folded = 'a';
            else if (d == 0xA7) folded = 'c';
            else if (d >= 0xA8 && d <= 0xAB) folded = 'e';
            else if (d >= 0xAC && d <= 0xAF) folded = 'i';
            else if (d == 0xB1) folded = 'n';
            else if (d >= 0xB2 && d <= 0xB6) folded = 'o';
            else if (d >= 0xB9 && d <= 0xBC) folded = 'u';
            else if (d == 0xBD || d == 0xBF) folded = 'y';
            else if (d >= 0x80 && d <= 0x85) folded = 'a';
            else if (d == 0x87) folded = 'c';
            else if (d >= 0x88 && d <= 0x8B) folded = 'e';
            else if (d >= 0x8C && d <= 0x8F) folded = 'i';
            else if (d == 0x91) folded = 'n';
            else if (d >= 0x92 && d <= 0x96) folded = 'o';
            else if (d >= 0x99 && d <= 0x9C) folded = 'u';
            if (folded) { cur += folded; ++i; continue; }
        }
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9'))
            cur += static_cast<char>(c);
        else
            flush();
    }
    flush();
    return out;
}

inline const std::unordered_set<std::string>& stopwords() {
    static const std::unordered_set<std::string> words = {
        "il","lo","la","i","gli","le","un","uno","una","di","a","da","in",
        "con","su","per","tra","fra","e","o","ma","che","del","della","dei",
        "delle","nel","nella","al","alla","the","of","and","or","to","for",
        "with","on","at","by","an","is","are","be","this","that","it","as"};
    return words;
}

inline std::vector<std::string> content_tokens(std::string_view text) {
    auto toks = tokenize(text);
    std::vector<std::string> kept;
    for (auto& t : toks)
        if (!stopwords().count(t)) kept.push_back(t);
    return kept.empty() ? toks : kept;
}

// Light IT/EN stemming: strip one common suffix if >=3 chars remain.
inline std::string stem_lite(const std::string& token) {
    if (token.size() <= 4) return token;
    bool digits = true;
    for (char c : token) digits = digits && c >= '0' && c <= '9';
    if (digits) return token;
    static const char* suffixes[] = {"amente","azioni","azione","ando",
        "endo","are","ere","ire","ato","uto","ita","ito","ing","edly",
        "ed","es","s","a","e","i","o"};
    for (const char* suf : suffixes) {
        const size_t n = std::char_traits<char>::length(suf);
        if (token.size() > n && token.size() - n >= 3 &&
            token.compare(token.size() - n, n, suf) == 0)
            return token.substr(0, token.size() - n);
    }
    return token;
}

inline std::vector<std::string> char_ngrams(std::string_view text,
                                            size_t n = 3) {
    std::string joined = " ";
    const auto toks = tokenize(text);
    for (size_t i = 0; i < toks.size(); ++i) {
        if (i) joined += ' ';
        joined += toks[i];
    }
    joined += ' ';
    std::vector<std::string> out;
    if (n == 0 || joined.size() < n) return out;
    for (size_t i = 0; i + n <= joined.size(); ++i)
        out.push_back(joined.substr(i, n));
    return out;
}

inline int edit_distance(const std::string& a, const std::string& b) {
    std::vector<int> prev(b.size() + 1), cur(b.size() + 1);
    std::iota(prev.begin(), prev.end(), 0);
    for (size_t i = 1; i <= a.size(); ++i) {
        cur[0] = static_cast<int>(i);
        for (size_t j = 1; j <= b.size(); ++j)
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1,
                               prev[j - 1] + (a[i - 1] != b[j - 1] ? 1 : 0)});
        std::swap(prev, cur);
    }
    return prev[b.size()];
}

template <typename T>
double jaccard(const std::set<T>& a, const std::set<T>& b) {
    if (a.empty() && b.empty()) return 1.0;
    size_t inter = 0;
    for (const auto& x : a) inter += b.count(x) ? 1 : 0;
    return static_cast<double>(inter) /
           static_cast<double>(a.size() + b.size() - inter);
}

inline double token_jaccard(std::string_view a, std::string_view b) {
    const auto ta = content_tokens(a), tb = content_tokens(b);
    return jaccard(std::set<std::string>(ta.begin(), ta.end()),
                   std::set<std::string>(tb.begin(), tb.end()));
}

// ---------------------------------------------------------------------
// Query expansion (synonyms + stems + typo correction)
// ---------------------------------------------------------------------
inline const std::map<std::string, std::vector<std::string>>& synonyms() {
    static const std::map<std::string, std::vector<std::string>> table = {
        {"video", {"clip", "filmato"}}, {"clip", {"video"}},
        {"film", {"movie", "pellicola"}}, {"movie", {"film"}},
        {"canzone", {"song", "brano", "musica"}},
        {"song", {"canzone", "brano"}}, {"musica", {"music", "canzone"}},
        {"music", {"musica"}}, {"live", {"diretta", "streaming"}},
        {"diretta", {"live", "streaming"}},
        {"tutorial", {"guida", "howto", "lezione"}},
        {"guida", {"tutorial"}}, {"recensione", {"review", "prova"}},
        {"review", {"recensione"}}, {"gratis", {"free", "gratuito"}},
        {"free", {"gratis"}}, {"nuovo", {"new", "ultimo"}},
        {"new", {"nuovo"}}, {"migliore", {"best", "top"}},
        {"best", {"migliore", "top"}}, {"completo", {"full", "integrale"}},
        {"full", {"completo"}}, {"episodio", {"episode", "ep"}},
        {"episode", {"episodio", "ep"}}, {"stagione", {"season"}},
        {"season", {"stagione"}}, {"trailer", {"anteprima", "teaser"}},
        {"documentario", {"documentary"}}, {"gioco", {"game", "gameplay"}},
        {"game", {"gioco"}}, {"auto", {"car", "macchina"}},
        {"car", {"auto"}}, {"notizie", {"news", "novita"}},
        {"news", {"notizie"}}, {"scaricare", {"download"}},
        {"download", {"scaricare"}}, {"breve", {"short"}},
        {"short", {"breve", "shorts"}}, {"ricetta", {"recipe", "cucina"}},
        {"recipe", {"ricetta"}}, {"viaggio", {"travel", "tour"}},
        {"travel", {"viaggio"}}, {"calcio", {"football", "soccer"}},
        {"football", {"calcio"}}, {"codice", {"code"}},
        {"code", {"codice"}},
    };
    return table;
}

struct WeightedTerm { std::string term; double weight; std::string source; };

// Originals 1.0, typo corrections 0.8, synonyms 0.45, stems 0.3.
// Sorted by (-weight, term); truncated to max_terms.
inline std::vector<WeightedTerm> expand_query(
    std::string_view query,
    const std::vector<std::string>& vocabulary = {},
    size_t max_terms = 24) {
    std::map<std::string, WeightedTerm> best;
    auto add = [&](const std::string& term, double w, std::string why) {
        auto it = best.find(term);
        if (it == best.end() || it->second.weight < w)
            best[term] = {term, w, std::move(why)};
    };
    const auto toks = content_tokens(query);
    for (const auto& t : toks) add(t, 1.0, "originale");
    if (!vocabulary.empty()) {
        std::set<std::string> vocab(vocabulary.begin(), vocabulary.end());
        for (const auto& t : toks) {
            if (vocab.count(t) || t.size() <= 3) continue;
            std::string cand;
            int best_d = 3;
            for (const auto& v : vocab) {
                if (std::abs(static_cast<int>(v.size()) -
                             static_cast<int>(t.size())) > 2) continue;
                const int d = edit_distance(t, v);
                if (d < best_d) { best_d = d; cand = v; }
            }
            if (!cand.empty()) add(cand, 0.8, "correzione di '" + t + "'");
        }
    }
    for (const auto& t : toks) {
        const auto it = synonyms().find(t);
        if (it != synonyms().end())
            for (const auto& syn : it->second)
                add(syn, 0.45, "sinonimo di '" + t + "'");
        const std::string stem = stem_lite(t);
        if (stem != t) add(stem, 0.3, "stem di '" + t + "'");
    }
    std::vector<WeightedTerm> out;
    for (auto& [term, wt] : best) out.push_back(std::move(wt));
    std::sort(out.begin(), out.end(), [](const WeightedTerm& a,
                                         const WeightedTerm& b) {
        return a.weight != b.weight ? a.weight > b.weight
                                    : a.term < b.term;
    });
    if (out.size() > max_terms) out.resize(max_terms);
    return out;
}

// ---------------------------------------------------------------------
// Hashing embedding + cosine (dense and sparse)
// ---------------------------------------------------------------------
inline std::uint64_t fnv1a(std::string_view s) {
    std::uint64_t h = 1469598103934665603ULL;
    for (char c : s) {
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ULL;
    }
    return h;
}

// Unigrams + bigrams + stems + char trigrams, signed hashing, TF
// sublinear, L2 normalized. Empty text -> zero vector.
inline std::vector<double> hashing_embedding(std::string_view text,
                                             size_t dim = 512) {
    std::vector<double> vec(dim, 0.0);
    const auto toks = content_tokens(text);
    if (toks.empty() || dim == 0) return vec;
    std::map<std::string, double> feats;
    std::map<std::string, int> counts;
    for (const auto& t : toks) counts[t]++;
    for (const auto& [t, c] : counts) {
        feats["w:" + t] += c;
        feats["s:" + stem_lite(t)] += 0.5 * c;
    }
    for (size_t i = 0; i + 1 < toks.size(); ++i)
        feats["b:" + toks[i] + " " + toks[i + 1]] += 0.6;
    std::map<std::string, int> grams;
    for (const auto& g : char_ngrams(text, 3)) grams[g]++;
    for (const auto& [g, c] : grams) feats["c:" + g] += 0.25 * c;
    for (const auto& [feat, count] : feats) {
        const std::uint64_t h = fnv1a(feat);
        vec[h % dim] += ((h >> 63) ? 1.0 : -1.0) * (1.0 + std::log1p(count));
    }
    double norm = 0.0;
    for (double v : vec) norm += v * v;
    norm = std::sqrt(norm);
    if (norm > 0) for (double& v : vec) v /= norm;
    return vec;
}

inline double cosine(std::span<const double> a, std::span<const double> b) {
    if (a.size() != b.size())
        throw std::invalid_argument("cosine: dimension mismatch");
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i];
    }
    return (na == 0.0 || nb == 0.0) ? 0.0
                                     : dot / (std::sqrt(na) * std::sqrt(nb));
}

using SparseVec = std::map<std::string, double>;
inline double sparse_cosine(const SparseVec& a, const SparseVec& b) {
    if (a.empty() || b.empty()) return 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (const auto& [t, v] : a) {
        na += v * v;
        const auto it = b.find(t);
        if (it != b.end()) dot += v * it->second;
    }
    for (const auto& [t, v] : b) nb += v * v;
    return (na == 0.0 || nb == 0.0) ? 0.0
                                     : dot / (std::sqrt(na) * std::sqrt(nb));
}

struct ScoredIndex { size_t index; double score; };

// Generic top-k over precomputed scores: bounded heap, ties keep the
// lower index first (same contract as vtool_native::topk_cosine).
inline std::vector<ScoredIndex> topk_scores(std::span<const double> scores,
                                            size_t k) {
    k = std::min(k, scores.size());
    if (k == 0) return {};
    using Node = std::pair<double, std::int64_t>;
    std::priority_queue<Node, std::vector<Node>, std::greater<Node>> heap;
    for (size_t i = 0; i < scores.size(); ++i) {
        const Node node{scores[i], -static_cast<std::int64_t>(i)};
        if (heap.size() < k) heap.push(node);
        else if (node > heap.top()) { heap.pop(); heap.push(node); }
    }
    std::vector<ScoredIndex> out;
    while (!heap.empty()) {
        out.push_back({static_cast<size_t>(-heap.top().second),
                       heap.top().first});
        heap.pop();
    }
    std::sort(out.begin(), out.end(), [](const ScoredIndex& a,
                                         const ScoredIndex& b) {
        return a.score != b.score ? a.score > b.score : a.index < b.index;
    });
    return out;
}

inline std::vector<ScoredIndex> topk_cosine(
    std::span<const double> query, const std::vector<std::vector<double>>& docs,
    size_t k) {
    std::vector<double> scores;
    scores.reserve(docs.size());
    for (const auto& doc : docs) scores.push_back(cosine(query, doc));
    return topk_scores(scores, k);
}

// ---------------------------------------------------------------------
// BM25F inverted index + TF-IDF
// ---------------------------------------------------------------------
struct Document {
    std::string title;
    std::string channel;
    std::string description;
    std::string platform;
    std::string url;
    double views = 0.0;
    double duration = 0.0;
};

// Field weights: title 3.0, channel 1.6, description 1.0, platform 0.5
// (same as Python FIELD_WEIGHTS).
class SearchIndex {
  public:
    void add(Document doc) {
        docs_.push_back(std::move(doc));
        dirty_ = true;
    }
    void clear() { docs_.clear(); dirty_ = true; }
    size_t size() const { return docs_.size(); }
    const Document& doc(size_t i) const { return docs_.at(i); }

    // Robertson IDF, always positive.
    double idf(const std::string& term) {
        build();
        const auto it = idf_.find(term);
        if (it != idf_.end()) return it->second;
        return std::log(1.0 + static_cast<double>(docs_.size()));
    }

    // BM25F with BM25+ delta and weighted query terms. Only documents
    // in the postings of some query term are scored (inverted index),
    // the rest get exactly 0.
    std::vector<double> bm25f(const std::vector<WeightedTerm>& terms,
                              double k1 = 1.5, double b = 0.75,
                              double delta = 0.5) {
        build();
        std::vector<double> scores(docs_.size(), 0.0);
        for (const auto& qt : terms) {
            const auto postings = postings_.find(qt.term);
            if (postings == postings_.end()) continue;
            const double term_idf = idf(qt.term);
            for (const auto& [doc_idx, combined_tf] : postings->second) {
                const double sat =
                    combined_tf * (k1 + 1.0) / (combined_tf + k1);
                scores[doc_idx] += qt.weight * term_idf * (sat + delta);
            }
        }
        (void)b;  // length normalization is folded into combined_tf
        return scores;
    }

    std::vector<double> bm25f_query(std::string_view query,
                                    bool expand = true) {
        const auto terms = expand ? expand_query(query)
                                  : plain_terms(query);
        return bm25f(terms);
    }

    // TF-IDF cosine of the (optionally expanded) query vs every doc.
    std::vector<double> tfidf(std::string_view query, bool expand = true) {
        build();
        SparseVec qvec;
        const auto terms = expand ? expand_query(query)
                                  : plain_terms(query);
        for (const auto& t : terms) qvec[t.term] = t.weight * idf(t.term);
        std::vector<double> out;
        out.reserve(docs_.size());
        for (const auto& vec : tfidf_vecs_)
            out.push_back(std::max(0.0, sparse_cosine(qvec, vec)));
        return out;
    }

    std::vector<ScoredIndex> search(std::string_view query, size_t k = 10) {
        return topk_scores(bm25f_query(query), k);
    }

    std::vector<std::string> vocabulary() {
        build();
        std::vector<std::string> out;
        out.reserve(idf_.size());
        for (const auto& [term, _] : idf_) out.push_back(term);
        std::sort(out.begin(), out.end());
        return out;
    }

  private:
    static std::vector<WeightedTerm> plain_terms(std::string_view query) {
        std::vector<WeightedTerm> out;
        std::set<std::string> seen;
        for (const auto& t : content_tokens(query))
            if (seen.insert(t).second) out.push_back({t, 1.0, "originale"});
        return out;
    }

    void build() {
        if (!dirty_) return;
        dirty_ = false;
        postings_.clear();
        idf_.clear();
        tfidf_vecs_.assign(docs_.size(), {});
        struct FieldSpec { const std::string Document::*member; double w; };
        static const FieldSpec fields[] = {
            {&Document::title, 3.0}, {&Document::channel, 1.6},
            {&Document::description, 1.0}, {&Document::platform, 0.5}};
        // Pass 1: per-doc per-field tokens, document frequencies.
        std::vector<std::array<std::vector<std::string>, 4>> doc_fields(
            docs_.size());
        std::unordered_map<std::string, size_t> df;
        std::array<double, 4> avg_len = {0, 0, 0, 0};
        for (size_t i = 0; i < docs_.size(); ++i) {
            std::set<std::string> seen;
            for (size_t f = 0; f < 4; ++f) {
                doc_fields[i][f] = content_tokens(docs_[i].*fields[f].member);
                avg_len[f] += static_cast<double>(doc_fields[i][f].size());
                for (const auto& t : doc_fields[i][f]) seen.insert(t);
            }
            for (const auto& t : seen) df[t]++;
        }
        const double n = static_cast<double>(std::max<size_t>(docs_.size(), 1));
        for (auto& v : avg_len) v = docs_.empty() ? 1.0 : v / n;
        for (const auto& [term, count] : df)
            idf_[term] = std::log(1.0 + (n - count + 0.5) / (count + 0.5));
        // Pass 2: BM25F combined TF postings + TF-IDF vectors.
        const double b = 0.75;
        for (size_t i = 0; i < docs_.size(); ++i) {
            std::unordered_map<std::string, double> combined;
            std::unordered_map<std::string, int> raw_counts;
            for (size_t f = 0; f < 4; ++f) {
                std::unordered_map<std::string, int> tf;
                for (const auto& t : doc_fields[i][f]) {
                    tf[t]++;
                    raw_counts[t]++;
                }
                const double len = std::max<size_t>(doc_fields[i][f].size(), 1);
                const double norm =
                    std::max(0.05, 1.0 - b + b * len / std::max(avg_len[f], 1e-9));
                for (const auto& [term, count] : tf)
                    combined[term] += fields[f].w * count / norm;
            }
            for (const auto& [term, ctf] : combined)
                postings_[term].push_back({i, ctf});
            double norm = 0.0;
            for (const auto& [term, count] : raw_counts) {
                const double v = (1.0 + std::log(count)) * idf_[term];
                tfidf_vecs_[i][term] = v;
                norm += v * v;
            }
            norm = std::sqrt(norm);
            if (norm > 0)
                for (auto& [term, v] : tfidf_vecs_[i]) v /= norm;
        }
    }

    std::vector<Document> docs_;
    bool dirty_ = true;
    std::unordered_map<std::string,
                       std::vector<std::pair<size_t, double>>> postings_;
    std::unordered_map<std::string, double> idf_;
    std::vector<SparseVec> tfidf_vecs_;
};

// Free-function BM25F over an ad-hoc corpus (builds a temporary index).
inline std::vector<double> bm25f_scores(std::string_view query,
                                        const std::vector<Document>& docs,
                                        bool expand = true) {
    SearchIndex index;
    for (const auto& doc : docs) index.add(doc);
    return index.bm25f_query(query, expand);
}

// Phrase/proximity score: exact phrase in title 1.0, description 0.6,
// else half the fraction of adjacent query bigrams present.
inline double phrase_score(std::string_view query, const Document& doc) {
    const auto q = content_tokens(query);
    if (q.size() < 2) {
        const auto toks = content_tokens(doc.title + " " + doc.channel);
        return (!q.empty() &&
                std::find(toks.begin(), toks.end(), q[0]) != toks.end())
                   ? 1.0 : 0.0;
    }
    auto joined = [](const std::vector<std::string>& toks) {
        std::string s;
        for (size_t i = 0; i < toks.size(); ++i) {
            if (i) s += ' ';
            s += toks[i];
        }
        return s;
    };
    const std::string phrase = joined(q);
    if (joined(tokenize(doc.title)).find(phrase) != std::string::npos)
        return 1.0;
    if (joined(tokenize(doc.description)).find(phrase) != std::string::npos)
        return 0.6;
    const auto all = tokenize(doc.title + " " + doc.channel + " " +
                              doc.description);
    std::set<std::pair<std::string, std::string>> bigrams;
    for (size_t i = 0; i + 1 < all.size(); ++i)
        bigrams.insert({all[i], all[i + 1]});
    size_t hits = 0;
    for (size_t i = 0; i + 1 < q.size(); ++i)
        hits += bigrams.count({q[i], q[i + 1]}) ? 1 : 0;
    return 0.5 * static_cast<double>(hits) /
           static_cast<double>(q.size() - 1);
}

// ---------------------------------------------------------------------
// Rank fusion (RRF / CombMNZ / Borda) and MMR diversification
// ---------------------------------------------------------------------
using RankedIds = std::vector<size_t>;
using FusedIds = std::vector<std::pair<size_t, double>>;

inline FusedIds sort_fused(std::map<size_t, double> scores) {
    FusedIds out(scores.begin(), scores.end());
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
        return a.second != b.second ? a.second > b.second
                                    : a.first < b.first;
    });
    return out;
}

inline FusedIds rrf_fuse(const std::vector<RankedIds>& rankings,
                         const std::vector<double>& weights = {},
                         double k = 60.0) {
    std::map<size_t, double> scores;
    for (size_t r = 0; r < rankings.size(); ++r) {
        const double w = r < weights.size() ? weights[r] : 1.0;
        for (size_t rank = 0; rank < rankings[r].size(); ++rank)
            scores[rankings[r][rank]] +=
                w / (k + static_cast<double>(rank) + 1.0);
    }
    return sort_fused(std::move(scores));
}

inline FusedIds comb_fuse(
    const std::vector<std::vector<std::pair<size_t, double>>>& lists,
    bool mnz = true) {
    std::map<size_t, double> scores;
    std::map<size_t, size_t> hits;
    for (const auto& list : lists) {
        if (list.empty()) continue;
        double mx = 0.0;
        for (const auto& [id, s] : list) mx = std::max(mx, s);
        if (mx == 0.0) mx = 1.0;
        for (const auto& [id, s] : list) {
            scores[id] += std::max(0.0, s) / mx;
            hits[id]++;
        }
    }
    if (mnz)
        for (auto& [id, s] : scores) s *= static_cast<double>(hits[id]);
    return sort_fused(std::move(scores));
}

inline FusedIds borda_fuse(const std::vector<RankedIds>& rankings) {
    std::map<size_t, double> scores;
    for (const auto& ranking : rankings)
        for (size_t rank = 0; rank < ranking.size(); ++rank)
            scores[ranking[rank]] +=
                static_cast<double>(ranking.size() - rank);
    return sort_fused(std::move(scores));
}

// Maximal Marginal Relevance over hashing embeddings of title+desc.
inline std::vector<size_t> mmr_rerank(const std::vector<Document>& docs,
                                      std::span<const double> relevance,
                                      double lambda = 0.7,
                                      size_t top = SIZE_MAX) {
    if (docs.size() != relevance.size())
        throw std::invalid_argument("mmr: size mismatch");
    std::vector<std::vector<double>> embs;
    embs.reserve(docs.size());
    for (const auto& doc : docs)
        embs.push_back(hashing_embedding(doc.title + " " + doc.description));
    std::set<size_t> remaining;
    for (size_t i = 0; i < docs.size(); ++i) remaining.insert(i);
    std::vector<size_t> chosen;
    const size_t limit = std::min(top, docs.size());
    while (!remaining.empty() && chosen.size() < limit) {
        size_t best = *remaining.begin();
        double best_score = -1e100;
        for (size_t i : remaining) {
            double redundancy = 0.0;
            for (size_t j : chosen)
                redundancy = std::max(redundancy, cosine(embs[i], embs[j]));
            const double score = lambda * relevance[i] -
                                 (1.0 - lambda) * std::max(0.0, redundancy);
            if (score > best_score ||
                (score == best_score && relevance[i] > relevance[best])) {
                best = i;
                best_score = score;
            }
        }
        chosen.push_back(best);
        remaining.erase(best);
    }
    return chosen;
}

// ---------------------------------------------------------------------
// Dedup / clustering (canonical URL, SimHash, title Jaccard)
// ---------------------------------------------------------------------
inline std::string canonical_url(std::string_view url) {
    std::string raw(url);
    const size_t begin = raw.find_first_not_of(" \t\r\n");
    if (begin == std::string::npos) return "";
    raw = raw.substr(begin, raw.find_last_not_of(" \t\r\n") - begin + 1);
    const size_t scheme = raw.find("://");
    std::string rest = scheme == std::string::npos ? raw
                                                   : raw.substr(scheme + 3);
    const size_t hash_pos = rest.find('#');
    if (hash_pos != std::string::npos) rest = rest.substr(0, hash_pos);
    std::string host, path_query;
    const size_t slash = rest.find('/');
    host = slash == std::string::npos ? rest : rest.substr(0, slash);
    path_query = slash == std::string::npos ? "" : rest.substr(slash);
    std::transform(host.begin(), host.end(), host.begin(), [](char c) {
        return static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    });
    if (host.rfind("www.", 0) == 0) host = host.substr(4);
    std::string path = path_query, query;
    const size_t qpos = path_query.find('?');
    if (qpos != std::string::npos) {
        path = path_query.substr(0, qpos);
        query = path_query.substr(qpos + 1);
    }
    if (host == "youtu.be" && path.size() > 1) {
        std::string id = path.substr(1);
        const size_t cut = id.find('/');
        if (cut != std::string::npos) id = id.substr(0, cut);
        return "youtube.com/watch?v=" + id;
    }
    static const std::set<std::string> tracking = {
        "utm_source","utm_medium","utm_campaign","utm_term","utm_content",
        "fbclid","gclid","ref","si","feature"};
    std::vector<std::string> params;
    size_t pos = 0;
    while (pos <= query.size() && !query.empty()) {
        const size_t amp = query.find('&', pos);
        const std::string param = query.substr(
            pos, amp == std::string::npos ? std::string::npos : amp - pos);
        const std::string key = param.substr(0, param.find('='));
        if (!param.empty() && !tracking.count(key)) params.push_back(param);
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    std::sort(params.begin(), params.end());
    while (path.size() > 1 && path.back() == '/') path.pop_back();
    if (path.empty()) path = "/";
    std::string out = host + path;
    if (!params.empty()) {
        out += '?';
        for (size_t i = 0; i < params.size(); ++i) {
            if (i) out += '&';
            out += params[i];
        }
    }
    return out;
}

inline std::uint64_t simhash64(std::string_view text) {
    std::array<double, 64> weights{};
    weights.fill(0.0);
    std::map<std::string, int> counts;
    for (const auto& t : content_tokens(text)) counts[t]++;
    for (const auto& [tok, count] : counts) {
        const std::uint64_t h = fnv1a(tok);
        const double w = 1.0 + std::log(static_cast<double>(count));
        for (int bit = 0; bit < 64; ++bit)
            weights[bit] += ((h >> bit) & 1ULL) ? w : -w;
    }
    std::uint64_t out = 0;
    for (int bit = 0; bit < 64; ++bit)
        if (weights[bit] > 0) out |= 1ULL << bit;
    return out;
}

inline int hamming64(std::uint64_t a, std::uint64_t b) {
    return std::popcount(a ^ b);  // C++20 <bit>: portabile anche su MSVC
}

struct Cluster { size_t representative; std::vector<size_t> members; };

// Union-find near-duplicate clustering: same canonical URL, SimHash
// Hamming <= 6, or title token Jaccard >= threshold. Representative is
// the earliest member (best-ranked if input is ranked).
inline std::vector<Cluster> cluster_documents(
    const std::vector<Document>& docs, double threshold = 0.72) {
    const size_t n = docs.size();
    std::vector<size_t> parent(n);
    std::iota(parent.begin(), parent.end(), 0);
    std::function<size_t(size_t)> find = [&](size_t x) {
        return parent[x] == x ? x : parent[x] = find(parent[x]);
    };
    auto unite = [&](size_t a, size_t b) {
        const size_t ra = find(a), rb = find(b);
        if (ra != rb) parent[std::max(ra, rb)] = std::min(ra, rb);
    };
    std::vector<std::string> urls(n);
    std::vector<std::uint64_t> hashes(n);
    std::vector<std::set<std::string>> title_sets(n);
    for (size_t i = 0; i < n; ++i) {
        urls[i] = canonical_url(docs[i].url);
        hashes[i] = simhash64(docs[i].title);
        const auto toks = content_tokens(docs[i].title);
        title_sets[i] = {toks.begin(), toks.end()};
    }
    for (size_t i = 0; i < n; ++i)
        for (size_t j = i + 1; j < n; ++j) {
            if (!urls[i].empty() && urls[i] == urls[j]) unite(i, j);
            else if (!docs[i].title.empty() && !docs[j].title.empty() &&
                     (hamming64(hashes[i], hashes[j]) <= 6 ||
                      jaccard(title_sets[i], title_sets[j]) >= threshold))
                unite(i, j);
        }
    std::map<size_t, std::vector<size_t>> groups;
    for (size_t i = 0; i < n; ++i) groups[find(i)].push_back(i);
    std::vector<Cluster> out;
    for (auto& [root, members] : groups)
        out.push_back({members.front(), members});
    std::sort(out.begin(), out.end(), [](const Cluster& a, const Cluster& b) {
        return a.representative < b.representative;
    });
    return out;
}

// ---------------------------------------------------------------------
// Provider weighting bandit (Beta posterior + UCB, deterministic)
// ---------------------------------------------------------------------
struct ProviderStats {
    int pulls = 0;
    double reward_sum = 0.0;
    double successes = 1.0;  // Beta(1,1) prior
    double failures = 1.0;
    double latency_ms_sum = 0.0;
    int errors = 0;
    double beta_mean() const { return successes / (successes + failures); }
};

class ProviderWeighter {
  public:
    explicit ProviderWeighter(double exploration = 0.35)
        : exploration_(exploration) {}
    void add_provider(const std::string& name) { stats_[name]; }
    void update(const std::string& provider, double reward,
                double latency_ms = -1.0, bool error = false,
                double decay = 1.0) {
        auto& st = stats_[provider];
        if (decay < 1.0) {
            st.successes = 1.0 + (st.successes - 1.0) * decay;
            st.failures = 1.0 + (st.failures - 1.0) * decay;
            st.reward_sum *= decay;
            st.pulls = static_cast<int>(st.pulls * decay);
        }
        const double r = std::clamp(reward, 0.0, 1.0);
        st.pulls++;
        total_pulls_++;
        st.reward_sum += r;
        st.successes += r;
        st.failures += 1.0 - r;
        if (latency_ms >= 0) st.latency_ms_sum += latency_ms;
        if (error) st.errors++;
    }
    double ucb(const std::string& provider) const {
        const auto it = stats_.find(provider);
        if (it == stats_.end() || it->second.pulls == 0) return 1.0;
        const auto& st = it->second;
        const double bonus = exploration_ * std::sqrt(
            std::log(total_pulls_ + 1.0) / st.pulls);
        const double latency_pen =
            0.05 * std::min(1.0, (st.latency_ms_sum / st.pulls) / 5000.0);
        const double error_pen = 0.1 * st.errors / st.pulls;
        return std::clamp(st.beta_mean() + bonus - latency_pen - error_pen,
                          0.0, 1.5);
    }
    std::map<std::string, double> weights(
        const std::vector<std::string>& providers = {}) const {
        std::vector<std::string> names = providers;
        if (names.empty())
            for (const auto& [name, _] : stats_) names.push_back(name);
        std::map<std::string, double> out;
        double total = 0.0;
        for (const auto& name : names) { out[name] = ucb(name); total += out[name]; }
        if (total > 0)
            for (auto& [name, w] : out) w /= total;
        else if (!names.empty())
            for (auto& [name, w] : out) w = 1.0 / names.size();
        return out;
    }
    std::vector<std::string> ranking(
        const std::vector<std::string>& providers = {}) const {
        const auto w = weights(providers);
        std::vector<std::string> out;
        for (const auto& [name, _] : w) out.push_back(name);
        std::sort(out.begin(), out.end(), [&](const std::string& a,
                                               const std::string& b) {
            return w.at(a) != w.at(b) ? w.at(a) > w.at(b) : a < b;
        });
        return out;
    }
    const std::map<std::string, ProviderStats>& stats() const { return stats_; }
    int total_pulls() const { return total_pulls_; }

  private:
    double exploration_;
    int total_pulls_ = 0;
    std::map<std::string, ProviderStats> stats_;
};

// ---------------------------------------------------------------------
// LinUCB contextual bandit (small dense matrices, Gauss-Jordan inverse)
// ---------------------------------------------------------------------
inline std::vector<std::vector<double>> mat_inverse(
    std::vector<std::vector<double>> matrix) {
    const size_t n = matrix.size();
    std::vector<std::vector<double>> aug(n, std::vector<double>(2 * n, 0.0));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) aug[i][j] = matrix[i][j];
        aug[i][n + i] = 1.0;
    }
    for (size_t col = 0; col < n; ++col) {
        size_t pivot = col;
        for (size_t r = col + 1; r < n; ++r)
            if (std::abs(aug[r][col]) > std::abs(aug[pivot][col])) pivot = r;
        if (std::abs(aug[pivot][col]) < 1e-12)
            throw std::invalid_argument("singular matrix");
        std::swap(aug[col], aug[pivot]);
        const double div = aug[col][col];
        for (double& v : aug[col]) v /= div;
        for (size_t row = 0; row < n; ++row) {
            if (row == col || aug[row][col] == 0.0) continue;
            const double factor = aug[row][col];
            for (size_t j = 0; j < 2 * n; ++j)
                aug[row][j] -= factor * aug[col][j];
        }
    }
    std::vector<std::vector<double>> out(n, std::vector<double>(n));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) out[i][j] = aug[i][n + j];
    return out;
}

class LinUCBBandit {
  public:
    LinUCBBandit(size_t dim, double alpha = 1.0, double ridge = 1.0)
        : dim_(dim), alpha_(alpha), ridge_(ridge) {
        if (dim == 0) throw std::invalid_argument("dim must be positive");
    }
    struct ArmScore { std::string arm; double mean; double bonus; double ucb; };
    ArmScore score(const std::string& arm,
                   std::span<const double> x) {
        check(x);
        ensure(arm);
        const auto a_inv = mat_inverse(a_[arm]);
        std::vector<double> theta(dim_, 0.0);
        for (size_t i = 0; i < dim_; ++i)
            for (size_t j = 0; j < dim_; ++j)
                theta[i] += a_inv[i][j] * b_[arm][j];
        double mean = 0.0, var = 0.0;
        for (size_t i = 0; i < dim_; ++i) {
            mean += theta[i] * x[i];
            for (size_t j = 0; j < dim_; ++j)
                var += x[i] * a_inv[i][j] * x[j];
        }
        const double bonus = alpha_ * std::sqrt(std::max(0.0, var));
        return {arm, mean, bonus, mean + bonus};
    }
    ArmScore choose(const std::map<std::string, std::vector<double>>& contexts) {
        if (contexts.empty()) throw std::invalid_argument("no arms");
        ArmScore best{"", -1e100, 0.0, -1e100};
        for (const auto& [arm, x] : contexts) {
            const auto s = score(arm, x);
            if (s.ucb > best.ucb) best = s;
        }
        return best;
    }
    void update(const std::string& arm, std::span<const double> x,
                double reward) {
        check(x);
        ensure(arm);
        for (size_t i = 0; i < dim_; ++i) {
            for (size_t j = 0; j < dim_; ++j) a_[arm][i][j] += x[i] * x[j];
            b_[arm][i] += reward * x[i];
        }
        pulls_[arm]++;
    }
    int pulls(const std::string& arm) const {
        const auto it = pulls_.find(arm);
        return it == pulls_.end() ? 0 : it->second;
    }

  private:
    void check(std::span<const double> x) const {
        if (x.size() != dim_)
            throw std::invalid_argument("feature dim mismatch");
    }
    void ensure(const std::string& arm) {
        if (a_.count(arm)) return;
        a_[arm].assign(dim_, std::vector<double>(dim_, 0.0));
        for (size_t i = 0; i < dim_; ++i) a_[arm][i][i] = ridge_;
        b_[arm].assign(dim_, 0.0);
    }
    size_t dim_;
    double alpha_, ridge_;
    std::map<std::string, std::vector<std::vector<double>>> a_;
    std::map<std::string, std::vector<double>> b_;
    std::map<std::string, int> pulls_;
};

// ---------------------------------------------------------------------
// IR metrics
// ---------------------------------------------------------------------
inline double precision_at_k(std::span<const double> rel, size_t k) {
    if (k == 0) return 0.0;
    size_t hits = 0;
    for (size_t i = 0; i < std::min(k, rel.size()); ++i)
        hits += rel[i] > 0 ? 1 : 0;
    return static_cast<double>(hits) / static_cast<double>(k);
}
inline double recall_at_k(std::span<const double> rel, size_t k,
                          int total_relevant = -1) {
    size_t total = 0, hits = 0;
    for (size_t i = 0; i < rel.size(); ++i) {
        total += rel[i] > 0 ? 1 : 0;
        if (i < k) hits += rel[i] > 0 ? 1 : 0;
    }
    if (total_relevant >= 0) total = static_cast<size_t>(total_relevant);
    return total ? static_cast<double>(hits) / total : 0.0;
}
inline double mrr(std::span<const double> rel) {
    for (size_t i = 0; i < rel.size(); ++i)
        if (rel[i] > 0) return 1.0 / static_cast<double>(i + 1);
    return 0.0;
}
inline double average_precision(std::span<const double> rel) {
    size_t hits = 0;
    double total = 0.0;
    for (size_t i = 0; i < rel.size(); ++i)
        if (rel[i] > 0) { hits++; total += static_cast<double>(hits) / (i + 1); }
    return hits ? total / hits : 0.0;
}
inline double dcg(std::span<const double> rel, size_t k = SIZE_MAX) {
    double total = 0.0;
    for (size_t i = 0; i < std::min(k, rel.size()); ++i)
        total += (std::pow(2.0, rel[i]) - 1.0) / std::log2(i + 2.0);
    return total;
}
inline double ndcg(std::span<const double> rel, size_t k = SIZE_MAX) {
    std::vector<double> ideal(rel.begin(), rel.end());
    std::sort(ideal.begin(), ideal.end(), std::greater<>());
    const double denom = dcg(ideal, k);
    return denom ? dcg(rel, k) / denom : 0.0;
}

// ---------------------------------------------------------------------
// LTR features + linear score + explain + advanced pipeline
// ---------------------------------------------------------------------
struct LtrFeatures {
    double bm25f_norm = 0, tfidf = 0, embedding = 0, phrase = 0;
    double title_cover = 0, channel_cover = 0, desc_cover = 0;
    double popularity = 0, duration_fit = 0, provider_weight = 0.5;
    double bias = 1.0;
};

inline double cover_ratio(const std::set<std::string>& q,
                          const std::vector<std::string>& toks) {
    if (q.empty()) return 0.0;
    const std::set<std::string> doc(toks.begin(), toks.end());
    size_t hits = 0;
    for (const auto& t : q) hits += doc.count(t) ? 1 : 0;
    return static_cast<double>(hits) / q.size();
}

inline std::map<std::string, double> ltr_feature_map(const LtrFeatures& f) {
    return {{"bm25f_norm", f.bm25f_norm}, {"tfidf", f.tfidf},
            {"embedding", f.embedding}, {"phrase", f.phrase},
            {"title_cover", f.title_cover},
            {"channel_cover", f.channel_cover},
            {"desc_cover", f.desc_cover},
            {"popularity", f.popularity},
            {"duration_fit", f.duration_fit},
            {"provider_weight", f.provider_weight}, {"bias", f.bias}};
}

inline const std::map<std::string, double>& ltr_default_weights() {
    static const std::map<std::string, double> weights = {
        {"bm25f_norm", 0.28}, {"tfidf", 0.16}, {"embedding", 0.16},
        {"phrase", 0.10}, {"title_cover", 0.10}, {"channel_cover", 0.04},
        {"desc_cover", 0.04}, {"popularity", 0.04},
        {"duration_fit", 0.03}, {"provider_weight", 0.05}, {"bias", 0.0}};
    return weights;
}

struct ExplainedScore {
    double score;
    std::vector<std::pair<std::string, double>> contributions;  // desc |v|
    std::string text;
};

inline ExplainedScore explain_linear(
    const std::map<std::string, double>& features,
    const std::map<std::string, double>& weights = ltr_default_weights()) {
    ExplainedScore out{0.0, {}, ""};
    for (const auto& [name, value] : features) {
        const auto it = weights.find(name);
        const double contrib = (it == weights.end() ? 0.0 : it->second) * value;
        out.score += contrib;
        if (name != "bias" && std::abs(contrib) >= 0.005)
            out.contributions.push_back({name, contrib});
    }
    out.score = std::clamp(out.score, 0.0, 1.0);
    std::sort(out.contributions.begin(), out.contributions.end(),
              [](const auto& a, const auto& b) {
                  return std::abs(a.second) != std::abs(b.second)
                             ? std::abs(a.second) > std::abs(b.second)
                             : a.first < b.first;
              });
    for (size_t i = 0; i < out.contributions.size() && i < 5; ++i) {
        if (i) out.text += "; ";
        char buf[96];
        std::snprintf(buf, sizeof buf, "%s (%+.3f)",
                      out.contributions[i].first.c_str(),
                      out.contributions[i].second);
        out.text += buf;
    }
    if (out.text.empty()) out.text = "nessun segnale forte";
    return out;
}

struct RankedDocument {
    size_t index;
    double score;
    double rrf_norm;
    LtrFeatures features;
    std::string explain;
    size_t duplicate_count = 0;
};

// Full offline pipeline: expansion -> BM25F/TF-IDF/embedding -> linear
// LTR -> RRF fusion of sub-rankings -> dedup -> optional MMR.
inline std::vector<RankedDocument> advanced_rank(
    std::string_view query, const std::vector<Document>& docs,
    const ProviderWeighter* weighter = nullptr, double diversify = 0.0,
    bool dedupe = true) {
    if (docs.empty()) return {};
    SearchIndex index;
    for (const auto& doc : docs) index.add(doc);
    const auto terms = expand_query(query, index.vocabulary());
    const auto bm25f = index.bm25f(terms);
    const auto tfidf = index.tfidf(query);
    const auto q_emb = hashing_embedding(std::string(query));
    const auto q_toks = content_tokens(query);
    const std::set<std::string> q_set(q_toks.begin(), q_toks.end());
    std::map<std::string, double> pw;
    double max_pw = 1.0;
    if (weighter) {
        std::set<std::string> providers;
        for (const auto& doc : docs)
            providers.insert(doc.platform.empty() ? "other" : doc.platform);
        pw = weighter->weights({providers.begin(), providers.end()});
        for (const auto& [name, w] : pw) max_pw = std::max(max_pw, w);
    }
    struct Scored { size_t i; double linear; LtrFeatures f; std::string why; };
    std::vector<Scored> scored;
    for (size_t i = 0; i < docs.size(); ++i) {
        LtrFeatures f;
        f.bm25f_norm = bm25f[i] / (bm25f[i] + 3.0);
        f.tfidf = tfidf[i];
        f.embedding = std::max(0.0, cosine(
            q_emb, hashing_embedding(docs[i].title + " " + docs[i].channel +
                                     " " + docs[i].description)));
        f.phrase = phrase_score(query, docs[i]);
        f.title_cover = cover_ratio(q_set, content_tokens(docs[i].title));
        f.channel_cover = cover_ratio(q_set, content_tokens(docs[i].channel));
        f.desc_cover = cover_ratio(q_set, content_tokens(docs[i].description));
        f.popularity = std::min(1.0, std::log10(docs[i].views + 1.0) / 7.0);
        f.duration_fit = docs[i].duration > 0
            ? std::exp(-std::pow(std::log10(docs[i].duration + 1.0) -
                                 std::log10(601.0), 2) / 1.2)
            : 0.3;
        const std::string provider =
            docs[i].platform.empty() ? "other" : docs[i].platform;
        f.provider_weight = weighter ? pw[provider] / max_pw : 0.5;
        const auto explained = explain_linear(ltr_feature_map(f));
        scored.push_back({i, explained.score, f, explained.text});
    }
    auto ranking_by = [&](auto key) {
        std::vector<size_t> ids(docs.size());
        std::iota(ids.begin(), ids.end(), 0);
        std::sort(ids.begin(), ids.end(), [&](size_t a, size_t b) {
            const double ka = key(scored[a]), kb = key(scored[b]);
            return ka != kb ? ka > kb : a < b;
        });
        return ids;
    };
    const auto fused = rrf_fuse(
        {ranking_by([](const Scored& s) { return s.f.bm25f_norm; }),
         ranking_by([](const Scored& s) { return s.f.tfidf; }),
         ranking_by([](const Scored& s) { return s.f.embedding; }),
         ranking_by([](const Scored& s) { return s.linear; })},
        {1.2, 1.0, 1.0, 1.5});
    std::map<size_t, double> rrf;
    double max_rrf = 0.0;
    for (const auto& [id, s] : fused) { rrf[id] = s; max_rrf = std::max(max_rrf, s); }
    std::vector<RankedDocument> out;
    for (const auto& s : scored) {
        const double rrf_norm = max_rrf ? rrf[s.i] / max_rrf : 0.0;
        out.push_back({s.i,
                       std::clamp(0.75 * s.linear + 0.25 * rrf_norm, 0.0, 1.0),
                       rrf_norm, s.f, s.why, 0});
    }
    std::sort(out.begin(), out.end(),
              [&](const RankedDocument& a, const RankedDocument& b) {
                  if (a.score != b.score) return a.score > b.score;
                  if (docs[a.index].title != docs[b.index].title)
                      return docs[a.index].title < docs[b.index].title;
                  return a.index < b.index;
              });
    if (dedupe) {
        std::vector<Document> ordered_docs;
        for (const auto& r : out) ordered_docs.push_back(docs[r.index]);
        const auto clusters = cluster_documents(ordered_docs);
        std::set<size_t> keep;
        std::map<size_t, size_t> dup_count;
        for (const auto& cluster : clusters) {
            keep.insert(cluster.representative);
            dup_count[cluster.representative] = cluster.members.size() - 1;
        }
        std::vector<RankedDocument> deduped;
        for (size_t i = 0; i < out.size(); ++i)
            if (keep.count(i)) {
                out[i].duplicate_count = dup_count[i];
                deduped.push_back(out[i]);
            }
        out = std::move(deduped);
    }
    if (diversify > 0.0 && diversify < 1.0 && out.size() > 1) {
        std::vector<Document> ordered_docs;
        std::vector<double> relevance;
        for (const auto& r : out) {
            ordered_docs.push_back(docs[r.index]);
            relevance.push_back(r.score);
        }
        const auto order = mmr_rerank(ordered_docs, relevance, diversify);
        std::vector<RankedDocument> reranked;
        for (size_t i : order) reranked.push_back(out[i]);
        out = std::move(reranked);
    }
    return out;
}

}  // namespace vtool_search
