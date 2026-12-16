// Native search/ML tests: plain asserts, no framework.
// Build: g++ -std=c++20 -I native/include native/tests/test_search.cpp
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "vtool_search.hpp"

using namespace vtool_search;

static int failures = 0;
#define CHECK(cond)                                                     \
    do {                                                                \
        if (!(cond)) {                                                  \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++failures;                                                 \
        }                                                               \
    } while (0)
#define CHECK_NEAR(a, b, eps) CHECK(std::abs((a) - (b)) < (eps))

int main() {
    // Tokenization: accents folded, punctuation split, stopwords kept
    // by tokenize but dropped by content_tokens.
    CHECK(tokenize("Città, ep.3!") ==
          (std::vector<std::string>{"citta", "ep", "3"}));
    CHECK(content_tokens("il gatto e il cane") ==
          (std::vector<std::string>{"gatto", "cane"}));
    CHECK(stem_lite("canzoni") == "canzon");
    CHECK(stem_lite("re") == "re");
    CHECK(edit_distance("vidoe", "video") == 2);
    CHECK(edit_distance("gatto", "gatto") == 0);
    CHECK_NEAR(token_jaccard("gatto nero", "gatto bianco"), 1.0 / 3.0, 1e-9);
    CHECK(char_ngrams("ab", 3).size() == 2);

    // Expansion: originals first, synonyms/stems weighted, typo fix.
    const auto expanded = expand_query("canzone video", {"canzone", "video"});
    CHECK(expanded.front().weight == 1.0);
    bool has_synonym = false;
    for (const auto& t : expanded)
        has_synonym = has_synonym || t.term == "song";
    CHECK(has_synonym);
    const auto fixed = expand_query("gatto vidoe", {"gatto", "video"});
    bool has_correction = false;
    for (const auto& t : fixed)
        has_correction = has_correction ||
                         (t.term == "video" && t.weight == 0.8);
    CHECK(has_correction);

    // Embedding: deterministic, self-cosine 1, related > unrelated.
    const auto e1 = hashing_embedding("gatto video divertente");
    const auto e2 = hashing_embedding("gatto video divertente");
    CHECK(e1 == e2);
    CHECK_NEAR(cosine(e1, e1), 1.0, 1e-9);
    CHECK(cosine(e1, hashing_embedding("video gatto")) >
          cosine(e1, hashing_embedding("ricetta pasta pomodoro")));
    CHECK(cosine(e1, hashing_embedding("")) == 0.0);

    // Top-k: order, ties by lower index, k clamped.
    const std::vector<double> scores{0.5, 0.9, 0.9, 0.1};
    const auto top = topk_scores(scores, 3);
    CHECK(top.size() == 3 && top[0].index == 1 && top[1].index == 2 &&
          top[2].index == 0);
    CHECK(topk_scores(scores, 99).size() == 4);
    CHECK(topk_scores(scores, 0).empty());

    // BM25F index: title match beats description-only, no match = 0.
    std::vector<Document> docs = {
        {"Gatto video divertente", "Pets", "animali", "youtube",
         "https://youtu.be/abc", 1000, 300},
        {"Ricetta pasta", "Cucina", "gatto video in cucina", "other",
         "https://x.it/p", 10, 600},
        {"Calcio live", "Sport", "partita", "twitch", "https://x.it/c",
         5000, 0},
    };
    SearchIndex index;
    for (const auto& d : docs) index.add(d);
    const auto bm25 = index.bm25f_query("gatto video");
    CHECK(bm25[0] > bm25[1] && bm25[1] > 0 && bm25[2] == 0.0);
    const auto tfidf = index.tfidf("gatto video");
    CHECK(tfidf[0] > tfidf[2]);
    CHECK(index.search("gatto", 1).front().index == 0);
    CHECK(!index.vocabulary().empty());
    CHECK(phrase_score("gatto video", docs[0]) == 1.0);
    CHECK(phrase_score("video gatto", docs[0]) < 1.0);

    // Fusion: RRF/Comb/Borda agree the consensus item wins.
    CHECK(rrf_fuse({{1, 2}, {2, 3}}).front().first == 2);
    CHECK(rrf_fuse({{0, 1}, {1, 0}}, {2.0, 1.0}).front().first == 0);
    CHECK(comb_fuse({{{1, 10}, {2, 5}}, {{2, 8}, {3, 1}}}).front().first == 2);
    CHECK(borda_fuse({{1, 2}, {2, 1}, {2, 3}}).front().first == 2);

    // Canonical URL + clustering/dedup.
    CHECK(canonical_url("https://www.youtube.com/watch?v=abc&utm_source=x") ==
          "youtube.com/watch?v=abc");
    CHECK(canonical_url("https://youtu.be/abc") ==
          "youtube.com/watch?v=abc");
    CHECK(canonical_url("https://Example.com/a/?b=2&a=1#frag") ==
          "example.com/a?a=1&b=2");
    CHECK(canonical_url("") == "");
    std::vector<Document> dup_docs = docs;
    dup_docs.push_back({"Gatto video divertente HD", "Pets", "",
                        "youtube",
                        "https://www.youtube.com/watch?v=abc&utm_medium=z",
                        5, 300});
    const auto clusters = cluster_documents(dup_docs);
    CHECK(clusters.size() == 3);
    CHECK(clusters.front().members.size() == 2);
    CHECK(hamming64(simhash64("gatto video"), simhash64("gatto video")) == 0);

    // MMR: with low lambda the near-duplicate is pushed down.
    std::vector<Document> mmr_docs = {
        {"gatto video", "", "gatto", "", "", 0, 0},
        {"gatto video", "", "gatto", "", "", 0, 0},
        {"ricetta pasta", "", "pasta", "", "", 0, 0}};
    const std::vector<double> rel{0.9, 0.89, 0.5};
    const auto mmr = mmr_rerank(mmr_docs, rel, 0.3);
    CHECK(mmr[0] == 0 && mmr[1] == 2);

    // Provider bandit: rewarded provider eventually outranks, weights
    // normalize, unseen provider is explored (ucb 1.0).
    ProviderWeighter weighter;
    weighter.add_provider("brave");
    weighter.add_provider("tavily");
    CHECK(weighter.ucb("mai-visto") == 1.0);
    for (int i = 0; i < 20; ++i) {
        weighter.update("brave", 1.0, 200);
        weighter.update("tavily", 0.0, 200);
    }
    const auto weights = weighter.weights();
    CHECK(weights.at("brave") > weights.at("tavily"));
    CHECK_NEAR(weights.at("brave") + weights.at("tavily"), 1.0, 1e-9);
    CHECK(weighter.ranking().front() == "brave");

    // LinUCB: learns the rewarded arm/context, bonus shrinks with pulls.
    LinUCBBandit bandit(3);
    const std::vector<double> xa{1, 0, 0}, xb{0, 1, 0};
    const double bonus_before = bandit.score("a", xa).bonus;
    for (int i = 0; i < 10; ++i) bandit.update("a", xa, 1.0);
    CHECK(bandit.score("a", xa).bonus < bonus_before);
    CHECK(bandit.choose({{"a", xa}, {"b", xb}}).arm == "a");
    CHECK(bandit.pulls("a") == 10);
    bool threw = false;
    try { bandit.update("a", std::vector<double>{1, 2}, 1.0); }
    catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);

    // Metrics: known values.
    const std::vector<double> rels{2, 0, 1};
    CHECK_NEAR(precision_at_k(rels, 2), 0.5, 1e-9);
    CHECK_NEAR(recall_at_k(rels, 3), 1.0, 1e-9);
    CHECK_NEAR(mrr(rels), 1.0, 1e-9);
    CHECK_NEAR(ndcg(rels), dcg(rels) / dcg(std::vector<double>{2, 1, 0}),
               1e-9);
    CHECK(ndcg(std::vector<double>{0, 0}) == 0.0);
    CHECK(average_precision(std::vector<double>{1, 0, 1}) > 0.8);

    // Advanced pipeline: dedup, explain, deterministic order.
    const auto ranked = advanced_rank("gatto video", dup_docs, &weighter);
    CHECK(ranked.size() == 3);
    CHECK(ranked.front().index == 0);
    CHECK(ranked.front().duplicate_count == 1);
    CHECK(!ranked.front().explain.empty());
    CHECK(ranked.front().score >= ranked.back().score);
    const auto ranked2 = advanced_rank("gatto video", dup_docs, &weighter,
                                       0.7);
    CHECK(ranked2.size() == 3);
    CHECK(advanced_rank("x", {}).empty());

    std::printf(failures ? "%d failure(s)\n"
                         : "all native search tests passed\n",
                failures);
    return failures ? 1 : 0;
}
