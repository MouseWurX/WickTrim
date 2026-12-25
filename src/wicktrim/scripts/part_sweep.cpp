// part_sweep.cpp: squeeze one part of a model at a time and measure what it does to the next-word odds, in llama.cpp itself.
//
//   part_sweep --ref REF.gguf --arms arms.tsv --out sweep.tsv --words wiki=FILE.words --words code=FILE.words [--ngl 99] [--threads N]
//              [--kv KEY=INT] [--cpu REGEX] [--noise] [--imatrix IM.gguf] [--cache DIR]
//   part_sweep --ref REF.gguf --words NAME=FILE.words                    the full model's own perplexity, no tests
//   part_sweep --ref REF.gguf --words NAME=FILE.words --base OUT.kld     its odds, as llama-perplexity --kl-divergence reads them
//
// The full model (BF16, F16 or F32) is loaded once. arms.tsv has a line a weight: ARM <tab> TENSOR <tab> @TYPE (or a finished
// GGUF to take the weight from). An arm is one test: its weights are squeezed as llama-quantize would with the same --imatrix, turned
// back to numbers and put in the place of the full ones, the texts are read, and the full weights go back. So a test costs one reading of the text and no file is written or loaded. A whole
// plan is an arm too: one line for every weight.
//
// The texts come cut in pieces of words (words.py: a chat model reads each inside a turn of its own), and which guesses count is written there: the
// KL divergence from the full model's odds. sweep.tsv: arm, text, mean KLD, its standard error, same top word (%), positions, seconds.
// sweep.tsv.pieces: arm, text, what each piece adds to the mean, and the share of the error that sits in the worst 1% of the words.
// An arm that is already in sweep.tsv is skipped, so a stopped sweep goes on where it was.
//
// --noise adds the arm "(again)": the unchanged model read in smaller batches. Some models' odds move when only the arithmetic's order
// changes (Hy4.1: 0.107 a word on wiki). A cost near that number can't be told from nothing.
//
// Models with experts: in the test of one part (an arm named "one|...") the model is held to the experts that the full model picked. Left free,
// any change at all flips some picks, and that same start-up error would be counted again in every part. Whole plans ("mixes") pick for
// themselves, as a finished file does. (again) is read the way the arms are. The line "expert picks" says which it was.
//
// Build it beside llama.cpp (part_sweep.py build does): it needs llama.cpp's own src/llama-model.h for the list of weights.

#include "llama.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <strings.h>

[[noreturn]] static void die(const std::string & s) { fprintf(stderr, "part_sweep: %s\n", s.c_str()); exit(1); }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <class F> static void parallel(int64_t n, int threads, F f) {
    std::vector<std::thread> t;
    const int k = (int) std::min<int64_t>(std::max(threads, 1), std::max<int64_t>(n, 1));
    for (int i = 0; i < k; i++) t.emplace_back([=] { f(n * i / k, n * (i + 1) / k); });
    for (auto & x : t) x.join();
}

using rows_fn = std::function<void(int64_t row, int64_t rows, const float * x)>;
static constexpr int64_t SLAB = 64 << 20;  // numbers in hand at once: a word table of 20 billion never sits in memory twice

struct file {
    std::string path;
    gguf_context * g = nullptr;
    ggml_context * c = nullptr;
    FILE * f = nullptr;
    explicit file(const std::string & p) : path(p) {
        gguf_init_params ip = { /*no_alloc*/ true, &c };
        g = gguf_init_from_file(p.c_str(), ip);
        f = fopen(p.c_str(), "rb");
        if (!g || !f) die("can't read " + p);
    }
    const ggml_tensor * find(const std::string & n) const { return gguf_find_tensor(g, n.c_str()) < 0 ? nullptr : ggml_get_tensor(c, n.c_str()); }
    // the weight as numbers, some rows at a time
    void each(const std::string & n, int threads, const rows_fn & fn) const {
        const ggml_tensor * t = find(n);
        if (!t) die(n + " is not in " + path);
        rows_of(f, (off_t) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, gguf_find_tensor(g, n.c_str()))), t->type, t->ne[0], ggml_nelements(t) / t->ne[0], threads, fn, path);
    }
    static void rows_of(FILE * f, off_t at, ggml_type type, int64_t w, int64_t rows, int threads, const rows_fn & fn, const std::string & who) {
        const size_t rs = ggml_row_size(type, w);
        const auto to = ggml_get_type_traits(type)->to_float;
        if (type != GGML_TYPE_F32 && !to) die(std::string("no way back from ") + ggml_type_name(type));
        const int64_t slab = std::max<int64_t>(1, SLAB / w);
        std::vector<uint8_t> raw; std::vector<float> x;
        if (fseeko(f, at, SEEK_SET)) die("seek in " + who);
        for (int64_t r0 = 0; r0 < rows; r0 += slab) {
            const int64_t k = std::min(slab, rows - r0);
            raw.resize(k * rs); x.resize(k * w);
            if (fread(raw.data(), 1, raw.size(), f) != raw.size()) die("short read in " + who);
            parallel(k, threads, [&](int64_t a, int64_t b) {
                for (int64_t r = a; r < b; r++) {
                    if (type == GGML_TYPE_F32) memcpy(&x[r * w], &raw[r * rs], rs);
                    else to(&raw[r * rs], &x[r * w], w);
                }
            });
            fn(r0, k, x.data());
        }
    }
    std::vector<float> all(const std::string & n) const { const ggml_tensor * t = find(n); std::vector<float> o(ggml_nelements(t)); each(n, 1, [&](int64_t r, int64_t k, const float * x) { memcpy(&o[r * t->ne[0]], x, k * t->ne[0] * 4); }); return o; }
};

// the importance numbers of one weight, as llama-quantize takes them from llama-imatrix's file: sums over counts, one set an expert
static std::vector<float> importance(const file * im, const ggml_tensor * t) {
    const std::string n = t->name;
    if (!im || !im->find(n + ".in_sum2") || !im->find(n + ".counts")) return {};
    std::vector<float> s = im->all(n + ".in_sum2"), c = im->all(n + ".counts");
    const int64_t w = t->ne[0], sets = (int64_t) c.size();
    if ((int64_t) s.size() != w * sets || sets != t->ne[2]) die(n + ": the importance matrix has another shape");
    for (int64_t j = 0; j < sets; j++) for (int64_t i = 0; i < w; i++) s[j * w + i] = c[j] > 0 ? s[j * w + i] / c[j] : 1;
    return s;
}

struct text { std::string name; std::vector<llama_token> ids; std::vector<uint8_t> count; int32_t ctx = 0, chunks = 0; std::vector<float> base; double loss = 0; };
struct item { std::string tensor, from; };
struct arm  { std::string name; std::vector<item> items; };

// rows of numbers into the engine's own weight (BF16 to 32-bit and back is exact, so the full weight comes back to the bit)
static void put(ggml_tensor * t, int64_t row, int64_t rows, const float * x, int threads) {
    const int64_t w = t->ne[0], n = rows * w; const size_t rs = ggml_row_size(t->type, w);
    if (t->type == GGML_TYPE_F32) { ggml_backend_tensor_set(t, x, row * rs, rows * rs); return; }
    if (t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_F16) die(std::string(t->name) + " is " + ggml_type_name(t->type) + " in the reference: it must be BF16, F16 or F32");
    static std::vector<uint16_t> y; y.resize(n);
    parallel(n, threads, [&](int64_t a, int64_t b) {
        if (t->type == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(x + a, (ggml_bf16_t *) &y[a], b - a);
        else ggml_fp32_to_fp16_row(x + a, (ggml_fp16_t *) &y[a], b - a);
    });
    ggml_backend_tensor_set(t, y.data(), row * rs, rows * rs);
}

static ggml_type type_of(const std::string & s) {
    for (int i = 0; i < GGML_TYPE_COUNT; i++) { const char * n = ggml_type_name((ggml_type) i); if (n && !strcasecmp(n, s.c_str())) return (ggml_type) i; }
    die("the engine has no type " + s);
}

struct shop {  // where an arm's weights come from
    file ref; std::unique_ptr<file> im; std::string cache; int threads; std::map<std::string, std::unique_ptr<file>> files;
    explicit shop(const std::string & r) : ref(r) {}
    std::string kept_as(const std::string & n, const std::string & from) const { return cache.empty() || from.size() < 2 || from[0] != '@' ? "" : cache + "/" + n + "." + ggml_type_name(type_of(from.substr(1))); }
    // from: "@TYPE" (squeezed here, exactly as llama-quantize does it), a finished GGUF, or "" for the full weight
    void move(const std::vector<ggml_tensor *> & to, const std::string & n, const std::string & from) {
        const auto into = [&](int64_t r, int64_t k, const float * x) { for (auto * t : to) put(t, r, k, x, threads); };
        const ggml_tensor * r = ref.find(n); if (!r) die(n + " is not in the reference");
        if (from.empty()) { ref.each(n, threads, into); return; }
        if (from[0] != '@') {
            const file & s = *files.at(from); const ggml_tensor * t = s.find(n); if (!t) die(n + " is not in " + from);
            for (int i = 0; i < 4; i++) if (t->ne[i] != r->ne[i]) die(n + " has another shape in " + from);
            s.each(n, threads, into); return;
        }
        const ggml_type ty = type_of(from.substr(1)); const int64_t w = r->ne[0], rows = ggml_nelements(r) / w; const size_t rs = ggml_row_size(ty, w);
        if (w % ggml_blck_size(ty)) die(n + ": rows of " + std::to_string(w) + " don't fit " + from);
        const std::string kept = kept_as(n, from);
        if (!kept.empty()) if (FILE * f = fopen(kept.c_str(), "rb")) { file::rows_of(f, 0, ty, w, rows, threads, into, kept); fclose(f); return; }
        const std::vector<float> imp = ggml_is_quantized(ty) ? importance(im.get(), r) : std::vector<float>();
        if (ggml_quantize_requires_imatrix(ty) && imp.empty()) die(n + " has no importance data, which " + from + " needs");
        FILE * f = kept.empty() ? nullptr : fopen((kept + ".part").c_str(), "wb"); std::vector<uint8_t> q; std::vector<float> y; const auto back = ggml_get_type_traits(ty)->to_float;
        ggml_quantize_init(ty);
        ref.each(n, threads, [&](int64_t r0, int64_t k, const float * x) {
            q.resize(k * rs); y.resize(k * w);
            parallel(k, threads, [&](int64_t a, int64_t b) {
                for (int64_t i = a; i < b; i++) {
                    ggml_quantize_chunk(ty, x + i * w, &q[i * rs], 0, 1, w, imp.empty() ? nullptr : &imp[(r0 + i) / r->ne[1] * w]);
                    back(&q[i * rs], &y[i * w], w);
                }
            });
            if (f && fwrite(q.data(), 1, q.size(), f) != q.size()) die("writing " + kept);
            into(r0, k, y.data());
        });
        if (f) { fclose(f); rename((kept + ".part").c_str(), kept.c_str()); }
    }
};

// Squeezing is processor work and slow (41 s a billion weights at IQ3_XXS with 14 threads), reading is card work: so the next arms are
// squeezed into the cache while the card reads this one. A squeezed weight is deleted after the last arm that wants it
struct helper {
    std::vector<const arm *> todo; shop * own = nullptr; size_t ahead = 4, made = 0, at = 0; std::map<std::string, int> uses;
    std::mutex mu; std::condition_variable cv; std::thread th; bool quit = false;
    void start() {
        for (auto * a : todo) for (auto & i : a->items) uses[own->kept_as(i.tensor, i.from)]++;
        th = std::thread([this] {
            for (size_t k = 0; k < todo.size(); k++) {
                { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return quit || k < at + ahead; }); if (quit) return; }
                for (auto & i : todo[k]->items) {
                    const std::string f = own->kept_as(i.tensor, i.from); if (f.empty()) continue;
                    if (FILE * h = fopen(f.c_str(), "rb")) { fclose(h); continue; }
                    own->move({}, i.tensor, i.from);
                }
                { std::lock_guard<std::mutex> l(mu); made = k + 1; } cv.notify_all();
            }
        });
    }
    double wait(size_t k) { const double t = now(); std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return made > k; }); return now() - t; }
    void finished(size_t k) {
        for (auto & i : todo[k]->items) { const std::string f = own->kept_as(i.tensor, i.from); if (!f.empty() && --uses[f] == 0) remove(f.c_str()); }
        { std::lock_guard<std::mutex> l(mu); at = k + 1; } cv.notify_all();
    }
    ~helper() { { std::lock_guard<std::mutex> l(mu); quit = true; } cv.notify_all(); if (th.joinable()) th.join(); }
};

static void log_softmax(const float * l, float * o, int n) {
    const float top = *std::max_element(l, l + n);
    double s = 0;
    for (int i = 0; i < n; i++) s += exp((double) (l[i] - top));
    const float z = top + (float) log(s);
    for (int i = 0; i < n; i++) o[i] = l[i] - z;
}

// The experts each word goes to, a list a layer and piece of text. The full model writes them down; a held test gets them back.
// The rows of a layer come in the order of the words whatever the batches are, so one list and a place in it are enough
struct picks {
    enum { FREE, WRITE, HOLD } mode = FREE;
    std::map<std::string, std::vector<int32_t>> kept; std::map<std::string, size_t> at; std::string where;
    void piece(const std::string & w) { where = w; at.clear(); }
    static bool is(const ggml_tensor * t) { const std::string n = t->name; return n.rfind("ffn_moe_topk-", 0) == 0 || n.rfind("v_moe_topk-", 0) == 0; }
    static bool seen(ggml_tensor * t, bool ask, void * me) {
        picks & p = *(picks *) me;
        if (p.mode == FREE || !is(t)) return false;
        if (ask) return true;
        if (t->type != GGML_TYPE_I32 || t->ne[2] != 1 || t->ne[3] != 1) die(std::string(t->name) + ": expert picks of a shape this program doesn't know");
        std::vector<int32_t> & k = p.kept[p.where + t->name]; size_t & a = p.at[t->name]; const size_t w = t->ne[0];
        for (int64_t r = 0; r < t->ne[1]; r++, a += w) {
            if (p.mode == WRITE) { k.resize(a + w); ggml_backend_tensor_get(t, &k[a], r * t->nb[1], w * 4); }
            else if (a + w > k.size()) die(std::string(t->name) + ": more expert picks than the full model made");
            else ggml_backend_tensor_set(t, &k[a], r * t->nb[1], w * 4);
        }
        return true;
    }
};

struct score {
    double sum = 0, sq = 0; int64_t n = 0, same = 0; std::vector<double> piece, all;
    double worst() { const size_t k = std::max<size_t>(1, all.size() / 100); std::partial_sort(all.begin(), all.begin() + k, all.end(), std::greater<double>()); double s = 0; for (size_t i = 0; i < k; i++) s += all[i]; return sum > 0 ? s / sum : 0; }
};

// reads the text; first time (base empty): keeps the odds. Afterwards: the divergence from them
static score read_text(llama_context * ctx, text & t, int batch, int nv, int threads, bool first, picks & pk) {
    score r; r.piece.resize(t.chunks);
    const int n_ctx = t.ctx; batch = std::min(batch, n_ctx);
    llama_batch b = llama_batch_init(batch, 0, 1);
    const size_t counted = std::count(t.count.begin(), t.count.end(), 1);
    if (first) t.base.resize(counted * nv);
    size_t before = 0;  // guesses in the pieces already read
    for (int c = 0; c < t.chunks; c++) {
        std::vector<int> at;
        for (int i = 0; i < n_ctx; i++) if (t.count[(size_t) c * n_ctx + i]) at.push_back(i);
        llama_memory_clear(llama_get_memory(ctx), true);
        pk.piece(t.name + " " + std::to_string(c) + " ");
        size_t k = 0;
        for (int s = 0; s < n_ctx; s += batch) {
            const int e = std::min(n_ctx, s + batch);
            b.n_tokens = e - s;
            const size_t k0 = k;
            for (int i = s; i < e; i++) {
                const int j = i - s;
                b.token[j] = t.ids[(size_t) c * n_ctx + i]; b.pos[j] = i; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0;
                b.logits[j] = k < at.size() && at[k] == i;
                if (b.logits[j]) k++;
            }
            if (llama_decode(ctx, b)) die("llama_decode failed (card memory? try fewer words: --ctx)");
            if (k == k0) { llama_synchronize(ctx); continue; }
            std::vector<const float *> l(k - k0);
            for (size_t q = k0; q < k; q++) if (!(l[q - k0] = llama_get_logits_ith(ctx, at[q] - s))) die("no odds came back");
            std::vector<double> kl(l.size()); std::vector<char> same(l.size());
            parallel((int64_t) l.size(), threads, [&](int64_t x, int64_t y) {
                std::vector<float> o(nv);
                for (int64_t q = x; q < y; q++) {
                    float * p = &t.base[(before + k0 + q) * nv];
                    if (first) { log_softmax(l[q], p, nv); continue; }
                    log_softmax(l[q], o.data(), nv);
                    double d = 0;
                    for (int i = 0; i < nv; i++) if (p[i] > -30) d += exp((double) p[i]) * ((double) p[i] - o[i]);
                    kl[q] = d;
                    same[q] = std::max_element(p, p + nv) - p == std::max_element(o.begin(), o.end()) - o.begin();
                }
            });
            // how well the full model itself guesses the text: a price measured on text it can't read says little
            if (first) for (size_t q = 0; q < l.size(); q++) t.loss -= t.base[(before + k0 + q) * nv + t.ids[(size_t) c * n_ctx + at[k0 + q] + 1]] / (double) counted;
            if (!first) for (size_t q = 0; q < l.size(); q++) {
                if (!std::isfinite(kl[q])) die("odds that are not numbers in " + t.name);
                r.sum += kl[q]; r.sq += kl[q] * kl[q]; r.n++; r.same += same[q]; r.piece[c] += kl[q]; r.all.push_back(kl[q]);
            }
        }
        before += at.size();
    }
    llama_batch_free(b);
    return r;
}

// A reader that is killed can leave half a line, or a score without its pieces. Only the tests that are whole in both files stay, before anything
// is added; the others are read again (part_sweep.py: mend). Returns "arm TAB text" of what is there
static std::set<std::string> mend(const std::string & path) {
    std::vector<std::pair<std::string, std::string>> rows[2]; std::set<std::string> have[2], both; std::string was[2];
    const std::string p[2] = { path, path + ".pieces" }; const int tabs[2] = { 6, 3 };
    for (int k = 0; k < 2; k++) {
        std::ifstream f(p[k], std::ios::binary); std::stringstream s; s << f.rdbuf(); was[k] = s.str();
        for (size_t a = 0, e; (e = was[k].find('\n', a)) != std::string::npos; a = e + 1) {
            const std::string l = was[k].substr(a, e - a);
            if (std::count(l.begin(), l.end(), '\t') != tabs[k]) continue;
            const std::string key = l.substr(0, l.find('\t', l.find('\t') + 1));
            if (have[k].insert(key).second) rows[k].push_back({ key, l });
        }
    }
    for (auto & x : have[0]) if (have[1].count(x)) both.insert(x);
    for (int k = 0; k < 2; k++) {
        std::string now; for (auto & r : rows[k]) if (both.count(r.first)) now += r.second + "\n";
        if (now == was[k]) continue;
        { std::ofstream f(p[k] + ".part", std::ios::binary); f << now; f.flush(); if (!f) die("can't write " + p[k]); }
        if (rename((p[k] + ".part").c_str(), p[k].c_str())) die("can't write " + p[k]);
    }
    return both;
}

// a .words file: see words.py
static text words_from(const std::string & name, const std::string & path) {
    text t; t.name = name; char m[8];
    FILE * f = fopen(path.c_str(), "rb"); if (!f) die("can't read " + path);
    if (fread(m, 1, 8, f) != 8 || memcmp(m, "WICKWORD", 8) || fread(&t.ctx, 4, 1, f) != 1 || fread(&t.chunks, 4, 1, f) != 1 || t.ctx < 8 || t.chunks < 1) die(path + " is not a .words file");
    const size_t n = (size_t) t.ctx * t.chunks; t.ids.resize(n); t.count.resize(n);
    if (fread(t.ids.data(), 4, n, f) != n || fread(t.count.data(), 1, n, f) != n) die(path + " is cut short");
    for (int c = 0; c < t.chunks; c++) if (t.count[(size_t) c * t.ctx + t.ctx - 1]) die(path + ": the last word of a piece has no next one to guess");
    fclose(f); return t;
}

// The full model's odds the way llama-perplexity saves them (tools/perplexity/perplexity.cpp, MIT): it reads the words from this file too, so the
// finished files are then scored by llama.cpp's own tool on exactly these words. It scores the second half of every piece. A guess that doesn't count
// (what a user or a function says) gets odds of e^-20 for every word: llama.cpp skips all below e^-16, so it adds nothing to the sum (words.py: scored)
static void save_base(llama_context * ctx, const text & t, int nv, int threads, const std::string & path) {
    std::ofstream o(path, std::ios::binary); const uint32_t n = t.ctx; const int first = t.ctx / 2, keep = t.ctx - 1 - first, w = 2 * ((nv + 1) / 2) + 4;
    o.write("_logits_", 8); o.write((const char *) &n, 4); o.write((const char *) &nv, 4); o.write((const char *) &t.chunks, 4); o.write((const char *) t.ids.data(), t.ids.size() * 4);
    llama_batch b = llama_batch_init(t.ctx, 0, 1); std::vector<uint16_t> row((size_t) keep * w); double loss = 0; int64_t guesses = 0;
    for (int c = 0; c < t.chunks; c++) {
        llama_memory_clear(llama_get_memory(ctx), true);
        b.n_tokens = t.ctx;
        for (int i = 0; i < t.ctx; i++) { b.token[i] = t.ids[(size_t) c * t.ctx + i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = i >= first && i < t.ctx - 1; }
        if (llama_decode(ctx, b)) die("llama_decode failed (card memory?)");
        std::vector<const float *> l(keep); for (int i = 0; i < keep; i++) if (!(l[i] = llama_get_logits_ith(ctx, first + i))) die("no odds came back");
        std::vector<double> lost(keep);
        const uint8_t * counts = &t.count[(size_t) c * t.ctx + first];
        parallel(keep, threads, [&](int64_t x, int64_t y) {
            for (int64_t q = x; q < y; q++) {
                if (!counts[q]) { const float none[2] = { 0, -20 }; uint16_t * r = &row[q * w]; memset(r, 0, w * 2); memcpy(r, none, 8); continue; }
                const float * p = l[q]; const float top = *std::max_element(p, p + nv), low = std::max(*std::min_element(p, p + nv), top - 16);
                double s = 0; for (int i = 0; i < nv; i++) s += expf(p[i] - top);
                const float z = (float) log(s), step = (top - low) / 65535.f, d[2] = { step, low - top - z };
                uint16_t * r = &row[q * w]; memset(r, 0, w * 2); memcpy(r, d, 8);
                if (step) for (int i = 0; i < nv; i++) r[4 + i] = p[i] > low ? (uint16_t) lrintf((p[i] - low) / step) : 0;
                lost[q] = top + z - p[t.ids[(size_t) c * t.ctx + first + q + 1]];
            }
        });
        for (double x : lost) loss += x;
        for (int q = 0; q < keep; q++) guesses += counts[q];
        o.write((const char *) row.data(), row.size() * 2); if (!o) die("writing " + path + ": is the disk full?");
    }
    llama_batch_free(b); o.close(); if (!o) die("writing " + path + ": is the disk full?");
    printf("part_sweep: the full model's own perplexity on %s: %.1f\n", t.name.c_str(), exp(loss / std::max<int64_t>(guesses, 1)));
}

int main(int argc, char ** argv) {
    std::string ref, arms_file, out, imatrix, cache, base; std::vector<std::pair<std::string, std::string>> tx; std::vector<llama_model_kv_override> kv; std::vector<std::string> cpu;
    int ngl = 99, n_ctx = 0, threads = 4; bool noise = false;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto v = [&]() -> std::string { if (++i >= argc) die(a + " needs a value"); return argv[i]; };
        auto pair = [&]() { const std::string s = v(); const size_t p = s.find('='); if (p == std::string::npos) die(a + " wants NAME=VALUE"); return std::make_pair(s.substr(0, p), s.substr(p + 1)); };
        if (a == "--ref") ref = v(); else if (a == "--arms") arms_file = v(); else if (a == "--out") out = v(); else if (a == "--imatrix") imatrix = v(); else if (a == "--cache") cache = v();
        else if (a == "--words") tx.push_back(pair()); else if (a == "--ngl") ngl = atoi(v().c_str()); else if (a == "--base") base = v();
        else if (a == "--threads") threads = atoi(v().c_str()); else if (a == "--noise") noise = true; else if (a == "--cpu") cpu.push_back(v());
        else if (a == "--kv") { auto p = pair(); llama_model_kv_override o = {}; o.tag = LLAMA_KV_OVERRIDE_TYPE_INT; snprintf(o.key, sizeof o.key, "%s", p.first.c_str()); o.val_i64 = atoll(p.second.c_str()); kv.push_back(o); }
        else die("what is " + a + "?");
    }
    if (ref.empty() || tx.empty() || arms_file.empty() != out.empty()) die("--ref, --words, --arms and --out are needed");
    if (!base.empty() && (tx.size() != 1 || !out.empty())) die("--base takes one text and no arms");
    std::vector<text> texts; for (auto & p : tx) { texts.push_back(words_from(p.first, p.second)); n_ctx = std::max(n_ctx, texts.back().ctx); }

    std::vector<arm> arms; std::set<std::string> files, seen_arm;
    if (!arms_file.empty()) { std::ifstream f(arms_file); if (!f) die("can't read " + arms_file); std::string l;
      while (std::getline(f, l)) {
          if (l.empty() || l[0] == '#') continue;
          std::stringstream s(l); std::string n, t, p;
          if (!std::getline(s, n, '\t') || !std::getline(s, t, '\t') || !std::getline(s, p, '\t')) die("a line of " + arms_file + " is not ARM, TENSOR, FILE: " + l);
          if (arms.empty() || arms.back().name != n) { if (!seen_arm.insert(n).second) die("arm " + n + " comes twice"); arms.push_back({n, {}}); }
          arms.back().items.push_back({t, p}); if (p[0] != '@') files.insert(p);
      } }
    std::set<std::string> done; if (!out.empty()) done = mend(out);

    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) fputs(s, stderr); }, nullptr);
    ggml_backend_load_all(); llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl; mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.use_extra_bufts = false;  // weights are written over, so no read-only file mapping and no repacked copies
    if (!kv.empty()) { kv.push_back({}); mp.kv_overrides = kv.data(); }
    std::vector<llama_model_tensor_buft_override> bo;
    for (auto & r : cpu) bo.push_back({ r.c_str(), ggml_backend_cpu_buffer_type() });
    if (!bo.empty()) { bo.push_back({ nullptr, nullptr }); mp.tensor_buft_overrides = bo.data(); }
    double t0 = now();
    llama_model * m = llama_model_load_from_file(ref.c_str(), mp);
    if (!m) die("the reference did not load");
    const llama_vocab * vo = llama_model_get_vocab(m); const int nv = llama_vocab_n_tokens(vo);
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = n_ctx; cp.n_seq_max = 1; cp.n_threads = cp.n_threads_batch = threads; cp.no_perf = true;
    // tests of single parts are held to the full model's picks, whole plans are not: the two can't share a list
    size_t alone = 0; for (auto & a : arms) alone += a.name.rfind("one|", 0) == 0;
    if (alone && alone != arms.size()) die("single parts and whole plans in one list");
    const auto meta = [&](const std::string & k) { char v[128]; return llama_model_meta_val_str(m, k.c_str(), v, sizeof v) > 0 ? std::string(v) : std::string(); };
    const bool experts = atoi(meta(meta("general.architecture") + ".expert_count").c_str()) > 0;
    picks pk; if (experts && alone) { pk.mode = picks::WRITE; cp.cb_eval = picks::seen; cp.cb_eval_user_data = &pk; }
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) die("no context: out of card memory?");
    printf("part_sweep: model loaded in %.0f s, %zu arms\n", now() - t0, arms.size()); fflush(stdout);

    std::map<std::string, std::vector<ggml_tensor *>> have;
    for (auto & p : llama_internal_get_tensor_map(m)) { auto & v = have[p.first]; if (std::find(v.begin(), v.end(), p.second) == v.end()) v.push_back(p.second); }
    shop src(ref); src.threads = threads; src.cache = cache; if (!imatrix.empty()) src.im = std::make_unique<file>(imatrix);
    for (auto & p : files) src.files[p] = std::make_unique<file>(p);

    // a weight of the file that the engine does not load for text (a drafter's, a picture reader's) can't be measured: it is written down as such
    std::set<std::string> missing;
    for (auto & a : arms) {
        for (auto & i : a.items) if (!have.count(i.tensor)) missing.insert(i.tensor);
        a.items.erase(std::remove_if(a.items.begin(), a.items.end(), [&](const item & i) { return !have.count(i.tensor); }), a.items.end());
    }
    arms.erase(std::remove_if(arms.begin(), arms.end(), [](const arm & a) { return a.items.empty(); }), arms.end());
    if (!out.empty()) if (FILE * f = fopen((out + ".missing").c_str(), "w")) { for (auto & n : missing) fprintf(f, "%s\n", n.c_str()); fclose(f); }

    for (auto & t : texts) {
        for (llama_token i : t.ids) if (i < 0 || i >= nv) die(t.name + " holds a word this model doesn't have");
        if (llama_vocab_get_add_bos(vo)) for (int c = 0; c < t.chunks; c++) t.ids[(size_t) c * t.ctx] = llama_vocab_bos(vo);  // as llama-perplexity does
    }
    if (!base.empty()) { save_base(ctx, texts[0], nv, threads, base); return 0; }
    t0 = now();
    for (auto & t : texts) { read_text(ctx, t, n_ctx, nv, threads, true, pk); if (out.empty()) std::vector<float>().swap(t.base); }  // 1 GB of odds a text: kept only for tests
    for (auto & t : texts) printf("part_sweep: the full model's own perplexity on %s: %.1f\n", t.name.c_str(), exp(t.loss));
    if (out.empty()) return 0;
    if (pk.mode == picks::WRITE) {
        if (pk.kept.empty()) die("this model has experts, and their picks could not be found: its parts can't be tested alone");
        pk.mode = picks::HOLD;
    }
    printf("part_sweep: expert picks: %s\n", pk.mode == picks::HOLD ? "held as the full model made them" : experts ? "free" : "the model has no experts");
    printf("part_sweep: the full model read %zu texts in %.1f s\n", texts.size(), now() - t0); fflush(stdout);

    FILE * o = fopen(out.c_str(), "a"), * op = fopen((out + ".pieces").c_str(), "a"); if (!o || !op) die("can't write " + out);
    auto run = [&](llama_context * c, const std::string & name, int batch) {
        std::string line; double worst = 0;
        for (auto & t : texts) {
            if (done.count(name + "\t" + t.name)) continue;
            const double a = now(); score r = read_text(c, t, batch, nv, threads, false, pk);
            const double mean = r.sum / r.n, se = sqrt(std::max(0.0, r.sq / r.n - mean * mean) / std::max<int64_t>(r.n - 1, 1)); worst = std::max(worst, mean);
            fprintf(o, "%s\t%s\t%.8g\t%.3g\t%.2f\t%lld\t%.1f\n", name.c_str(), t.name.c_str(), mean, se, 100.0 * r.same / r.n, (long long) r.n, now() - a);
            fprintf(op, "%s\t%s\t", name.c_str(), t.name.c_str()); for (double x : r.piece) fprintf(op, "%.6g ", x / r.n);
            fprintf(op, "\t%.3f\n", r.worst());
            char s[96]; snprintf(s, sizeof s, " %s %.6f", t.name.c_str(), mean); line += s;
        }
        fflush(o); fflush(op); return line;
    };
    // the same model, the same batches: this must be 0. If not, the odds change from run to run and nothing here can be trusted
    { score r = read_text(ctx, texts[0], n_ctx, nv, threads, false, pk); if (fabs(r.sum / r.n) > 1e-5) die("the unchanged model is " + std::to_string(r.sum / r.n) + " away from itself in the same batches"); }
    if (noise) {
        llama_context_params c2 = cp; c2.n_batch = c2.n_ubatch = std::max(32, n_ctx / 4);
        llama_context * x = llama_init_from_model(m, c2); if (!x) die("no second context for --noise");
        printf("part_sweep: (again)%s\n", run(x, "(again)", (int) c2.n_batch).c_str()); fflush(stdout); llama_free(x);
    }
    helper h; shop aside(ref);
    for (auto & a : arms) for (auto & t : texts) if (!done.count(a.name + "\t" + t.name)) { h.todo.push_back(&a); break; }
    if (!cache.empty()) {
        aside.threads = threads; aside.cache = cache; if (!imatrix.empty()) aside.im = std::make_unique<file>(imatrix);
        h.own = &aside; h.start();
    }
    // From one arm to the next only the weights that differ are written: an up/down test (a whole plan with one matrix moved) then costs what a test of one
    // part does. What the arm before had squeezed and this one doesn't name goes back to full first
    std::map<std::string, std::string> in;
    auto become = [&](const std::vector<item> & items) {
        std::map<std::string, std::string> to; for (auto & i : items) to[i.tensor] = i.from;
        for (auto & w : in) if (!to.count(w.first)) src.move(have[w.first], w.first, "");
        for (auto & w : to) { auto was = in.find(w.first); if (was == in.end() || was->second != w.second) src.move(have[w.first], w.first, w.second); }
        in.swap(to);
    };
    t0 = now(); double idle = 0;
    for (size_t k = 0; k < h.todo.size(); k++) {
        const arm & a = *h.todo[k]; const double s = now();
        if (h.own) idle += h.wait(k);
        become(a.items);
        const double s1 = now(); const std::string l = run(ctx, a.name, n_ctx); const double s2 = now();
        if (h.own) h.finished(k);
        printf("part_sweep: %zu/%zu %s:%s (%.1f s, %.1f of them reading text), about %.0f min left\n", k + 1, h.todo.size(), a.name.c_str(), l.c_str(), now() - s, s2 - s1, (now() - t0) / (k + 1) * (h.todo.size() - k - 1) / 60); fflush(stdout);
    }
    become({});
    // and at the end the full weights must be back
    { score r = read_text(ctx, texts[0], n_ctx, nv, threads, false, pk); if (fabs(r.sum / r.n) > 1e-5) die("the full weights did not come back: throw this sweep away"); }
    fclose(o); fclose(op); printf("part_sweep: done, %zu arms in %.0f s, %.0f of them waiting for squeezed weights\n", h.todo.size(), now() - t0, idle);
    llama_free(ctx); llama_model_free(m); llama_backend_free();
    return 0;
}
