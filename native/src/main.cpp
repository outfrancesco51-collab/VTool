// vtool_native CLI: one JSON request per stdin line, one JSON reply per line.
//
//   {"op":"dhash","width":9,"height":8,"pixels":[...],"hash_size":8}
//   {"op":"ahash","width":8,"height":8,"pixels":[...]}
//       -> {"hash":"0x0123456789abcdef"}
//   {"op":"hamming","a":"0x..","b":123}            -> {"distance":3}
//   {"op":"cosine","a":[1,0],"b":[1,1]}            -> {"score":0.7071...}
//   {"op":"topk","query":[...],"vectors":[[...]],"k":3}
//       -> {"indices":[0,2],"scores":[...]}
//   {"op":"nearest_hashes","hash":"0x..","hashes":["0x.."],"k":3}
//       -> {"indices":[1],"distances":[2]}
// Errors reply {"error":"..."} and processing continues with the next line.
// Hashes travel as hex strings: a 64-bit hash does not survive JSON numbers
// in every consumer. No third-party JSON library: the parser below covers
// exactly the value shapes of this protocol.
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

#include "vtool_native.hpp"

namespace {

struct Json;
using Array = std::vector<Json>;
using Object = std::map<std::string, Json>;
struct Json {
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> v;
    const Json& at(const std::string& key) const {
        const auto& obj = std::get<Object>(v);
        auto it = obj.find(key);
        if (it == obj.end()) throw std::invalid_argument("missing field: " + key);
        return it->second;
    }
    bool has(const std::string& key) const {
        return std::holds_alternative<Object>(v) &&
               std::get<Object>(v).count(key) > 0;
    }
    double num() const { return std::get<double>(v); }
    const std::string& str() const { return std::get<std::string>(v); }
    const Array& arr() const { return std::get<Array>(v); }
};

struct Parser {
    const char* p;
    void ws() { while (*p && std::isspace(static_cast<unsigned char>(*p))) ++p; }
    [[noreturn]] void fail() { throw std::invalid_argument("invalid JSON"); }
    Json value() {
        ws();
        if (*p == '{') {
            ++p;
            Object obj;
            ws();
            if (*p == '}') { ++p; return {obj}; }
            for (;;) {
                ws();
                std::string key = string();
                ws();
                if (*p++ != ':') fail();
                obj.emplace(std::move(key), value());
                ws();
                if (*p == ',') { ++p; continue; }
                if (*p++ == '}') break;
                fail();
            }
            return {obj};
        }
        if (*p == '[') {
            ++p;
            Array arr;
            ws();
            if (*p == ']') { ++p; return {arr}; }
            for (;;) {
                arr.push_back(value());
                ws();
                if (*p == ',') { ++p; continue; }
                if (*p++ == ']') break;
                fail();
            }
            return {arr};
        }
        if (*p == '"') return {string()};
        if (std::string(p, 4) == "true") { p += 4; return {true}; }
        if (std::string(p, 5) == "false") { p += 5; return {false}; }
        if (std::string(p, 4) == "null") { p += 4; return {nullptr}; }
        char* end = nullptr;
        const double d = std::strtod(p, &end);
        if (end == p) fail();
        p = end;
        return {d};
    }
    std::string string() {
        if (*p++ != '"') fail();
        std::string out;
        while (*p && *p != '"') {
            if (*p == '\\') {
                ++p;
                switch (*p) {
                    case 'n': out += '\n'; break;
                    case 't': out += '\t'; break;
                    case 'r': out += '\r'; break;
                    case 'u':  // protocol strings are ASCII; keep it simple
                        out += '?';
                        p += 4;
                        break;
                    default: out += *p;
                }
                ++p;
            } else {
                out += *p++;
            }
        }
        if (*p++ != '"') fail();
        return out;
    }
};

std::vector<double> numbers(const Json& j) {
    std::vector<double> out;
    out.reserve(j.arr().size());
    for (const Json& x : j.arr()) out.push_back(x.num());
    return out;
}

std::uint64_t parse_hash(const Json& j) {
    if (std::holds_alternative<std::string>(j.v))
        return std::stoull(j.str(), nullptr, 0);  // accepts 0x.. and decimal
    return static_cast<std::uint64_t>(j.num());
}

std::string hex_hash(std::uint64_t h) {
    char buf[19];
    std::snprintf(buf, sizeof buf, "0x%016llx",
                  static_cast<unsigned long long>(h));
    return buf;
}

std::string num_str(double d) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.17g", d);
    return buf;
}

template <typename T, typename F>
std::string join(const std::vector<T>& items, F fmt) {
    std::string out = "[";
    for (size_t i = 0; i < items.size(); ++i) {
        if (i) out += ",";
        out += fmt(items[i]);
    }
    return out + "]";
}

std::string handle(const Json& req) {
    using namespace vtool_native;
    const std::string op = req.at("op").str();
    if (op == "dhash" || op == "ahash") {
        const auto pixels = numbers(req.at("pixels"));
        const int w = static_cast<int>(req.at("width").num());
        const int h = static_cast<int>(req.at("height").num());
        const int n = req.has("hash_size")
                          ? static_cast<int>(req.at("hash_size").num()) : 8;
        const std::uint64_t hash =
            op == "dhash" ? dhash(pixels, w, h, n) : ahash(pixels, w, h, n);
        return "{\"hash\":\"" + hex_hash(hash) + "\"}";
    }
    if (op == "hamming") {
        const int d = hamming(parse_hash(req.at("a")), parse_hash(req.at("b")));
        return "{\"distance\":" + std::to_string(d) + "}";
    }
    if (op == "cosine") {
        const auto a = numbers(req.at("a"));
        const auto b = numbers(req.at("b"));
        return "{\"score\":" + num_str(cosine(a, b)) + "}";
    }
    if (op == "topk") {
        const auto query = numbers(req.at("query"));
        std::vector<double> flat;
        for (const Json& row : req.at("vectors").arr()) {
            const auto v = numbers(row);
            if (v.size() != query.size())
                throw std::invalid_argument("topk: dimension mismatch");
            flat.insert(flat.end(), v.begin(), v.end());
        }
        const size_t k = req.has("k")
                             ? static_cast<size_t>(req.at("k").num()) : 10;
        const auto top = topk_cosine(query, flat, query.size(), k);
        std::vector<size_t> idx;
        std::vector<double> scores;
        for (const auto& t : top) {
            idx.push_back(t.index);
            scores.push_back(t.score);
        }
        return "{\"indices\":" +
               join(idx, [](size_t i) { return std::to_string(i); }) +
               ",\"scores\":" + join(scores, num_str) + "}";
    }
    if (op == "nearest_hashes") {
        std::vector<std::uint64_t> hashes;
        for (const Json& h : req.at("hashes").arr()) hashes.push_back(parse_hash(h));
        const size_t k = req.has("k")
                             ? static_cast<size_t>(req.at("k").num()) : 10;
        const auto near = nearest_hashes(parse_hash(req.at("hash")), hashes, k);
        std::vector<size_t> idx;
        std::vector<int> dist;
        for (const auto& [i, d] : near) {
            idx.push_back(i);
            dist.push_back(d);
        }
        return "{\"indices\":" +
               join(idx, [](size_t i) { return std::to_string(i); }) +
               ",\"distances\":" +
               join(dist, [](int d) { return std::to_string(d); }) + "}";
    }
    throw std::invalid_argument("unknown op: " + op);
}

std::string escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        if (c != '\n' && c != '\r') out += c;
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        const std::string arg = argv[1];
        if (arg == "--version") {
            std::puts("vtool_native 1.0.0");
            return 0;
        }
        std::puts("usage: vtool_native [--version]  (JSON requests on stdin, "
                  "one per line; see src/main.cpp)");
        return arg == "--help" || arg == "-h" ? 0 : 2;
    }
    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        try {
            Parser parser{line.c_str()};
            std::cout << handle(parser.value()) << '\n' << std::flush;
        } catch (const std::exception& e) {
            std::cout << "{\"error\":\"" << escape(e.what()) << "\"}\n"
                      << std::flush;
        }
    }
    return 0;
}
