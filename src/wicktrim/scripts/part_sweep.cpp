// part_sweep.cpp: squeeze one part of a model at a time and measure what it does to the next-word odds, in llama.cpp itself.
//
//   part_sweep --ref REF.gguf --arms arms.tsv --out sweep.tsv --words wiki=FILE.words --words code=FILE.words [--ngl 99] [--threads N]
//              [--kv KEY=INT] [--cpu REGEX] [--noise] [--imatrix IM.gguf] [--cache DIR] [--hold GB] [--together N] [--own-type]
//              [--mmproj EYE.gguf --pictures NAME=FILE.looks]            a model that can see: pictures with questions and answers (pictures.py), a text
//                                                                        like the others. A weight that sits in EYE.gguf can be tested as well
//   part_sweep --ref REF --mmproj EYE --pictures NAME=ASK.looks --answer OUT.looks [--most 128]    the model's own answers to questions about pictures
//   part_sweep --ref REF --mmproj EYE --pictures NAME=FILE.looks --eye-sums OUT.gguf        an importance matrix for EYE, for --eye-imatrix and llama-quantize
//   part_sweep --ref REF --mmproj EYE --pictures NAME=FILE.looks --keep-odds ODDS           the full model's odds, and then, for finished files:
//   part_sweep --ref FILE.gguf --mmproj ITS-EYE.gguf --pictures NAME=FILE.looks --against ODDS --as LABEL --out scores.tsv
//   part_sweep --ref REF.gguf --words NAME=FILE.words                    the full model's own perplexity, no tests
//   part_sweep --ref REF.gguf --words NAME=FILE.words --base OUT.kld     its odds, as llama-perplexity --kl-divergence reads them
//
// The full model (BF16, F16 or F32) is loaded once. arms.tsv has a line a weight: ARM <tab> TENSOR <tab> @TYPE (or a finished
// GGUF to take the weight from). An arm is one test: its weights are squeezed as llama-quantize would with the same --imatrix, turned
// back to numbers and put in the place of the full ones, the texts are read, and the full weights go back (--hold: memory for plans made ahead). So a test costs one reading of the text and no file is written or loaded. A whole
// plan is an arm too: one line for every weight.
//
// The texts come cut in pieces of words (words.py: a chat model reads each inside a turn of its own), and which guesses count is written there: the
// KL divergence from the full model's odds. sweep.tsv: arm, text, mean KLD, its standard error, same top word (%), positions, seconds.
// sweep.tsv.pieces: arm, text, what each piece adds to the mean, and the share of the error that sits in the worst 1% of the words.
// An arm that is already in sweep.tsv is skipped, so a stopped sweep goes on where it was.
//
// --together N reads N pieces of a text side by side, which gives a graphics card more to do at once. The full model is read the same way, so an unchanged
// model still scores 0. The other scores move by about as much as (again) does, so one sweep keeps to one N.
//
// --noise adds the arm "(again)": the unchanged model read in smaller batches. Some models' odds move when only the arithmetic's order
// changes (Hy4.1: 0.107 a word on wiki). A cost near that number can't be told from nothing.
//
// Models with experts: in the test of one part (an arm named "one|...") the model is held to the experts that the full model picked. Left free,
// any change at all flips some picks, and that same start-up error would be counted again in every part. Whole plans ("mixes") pick for
// themselves, as a finished file does. (again) is read the way the arms are. The line "expert picks" says which it was.
//
// A squeezed start (--ref is a Q8_0, Q6_K, Q5_K_M ... file), or --own-type with a full one: for a model whose full weights don't fit in this computer. The file
// stays on the drive and is mapped, so the system keeps in memory what it can. Nothing is written over it: a tested weight gets a place of its own and is
// put there in the tested type itself, so the engine multiplies it as it would in a finished file. The weight is squeezed from what the start holds, the scores
// are against the start's own odds, and experts are held to the start's picks. A size as fine as the start's or finer can't be told from the start this way:
// part_sweep.py puts those prices right.
//
// Build it beside llama.cpp (part_sweep.py build does): it needs llama.cpp's own src/llama-model.h for the list of weights.

#include "llama.h"
#include "llama-model.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <array>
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
#include <filesystem>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOGDI
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <strings.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#ifdef PICTURES   // part_sweep.py build --pictures: a model that can see
#include "mtmd.h"
#include "mtmd-helper.h"
#endif

[[noreturn]] static void die(const std::string & s) { fprintf(stderr, "part_sweep: %s\n", s.c_str()); exit(1); }

// what Windows does in its own way
#ifdef _WIN32
static bool same_word(const char * a, const char * b) { return !_stricmp(a, b); }
static bool go_to(FILE * f, int64_t at) { return !_fseeki64(f, at, SEEK_SET); }
static void tell(const char * name, const char * value, bool over) { if (over || !getenv(name)) _putenv_s(name, value); }
static void * map_file(const std::string & p, size_t & size) {   // a whole file to read from, in the system's hands: it brings in what is asked for
    HANDLE f = CreateFileA(p.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr); if (f == INVALID_HANDLE_VALUE) return nullptr;
    LARGE_INTEGER n; HANDLE m = GetFileSizeEx(f, &n) && n.QuadPart ? CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr; CloseHandle(f); if (!m) return nullptr;
    void * at = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0); CloseHandle(m); size = (size_t) n.QuadPart; return at;
}
static void unmap(void * at, size_t) { UnmapViewOfFile(at); }
#else
static bool same_word(const char * a, const char * b) { return !strcasecmp(a, b); }
static bool go_to(FILE * f, int64_t at) { return !fseeko(f, (off_t) at, SEEK_SET); }
static void tell(const char * name, const char * value, bool over) { setenv(name, value, over); }
static void * map_file(const std::string & p, size_t & size) {
    const int f = open(p.c_str(), O_RDONLY); if (f < 0) return nullptr;
    struct stat st; void * at = !fstat(f, &st) && st.st_size ? mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, f, 0) : MAP_FAILED; close(f);
    if (at == MAP_FAILED) return nullptr; size = st.st_size; return at;
}
static void unmap(void * at, size_t size) { munmap(at, size); }
#endif
static bool there(const std::string & p) { std::error_code e; return std::filesystem::exists(p, e); }
static void swap_in(const std::string & made, const std::string & p) { std::error_code e; std::filesystem::rename(made, p, e); if (e) die("can't write " + p + ": " + e.message()); }
// Windows doesn't delete a file that is still mapped, so those are tried again with the next one
static void drop(const std::string & p) {
    static std::vector<std::string> late; if (!p.empty()) late.push_back(p);
    late.erase(std::remove_if(late.begin(), late.end(), [](const std::string & x) { return !remove(x.c_str()) || !there(x); }), late.end());
}
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

template <class F> static void parallel(int64_t n, int threads, F f) {
    std::vector<std::thread> t;
    const int k = (int) std::min<int64_t>(std::max(threads, 1), std::max<int64_t>(n, 1));
    for (int i = 0; i < k; i++) t.emplace_back([=] { f(n * i / k, n * (i + 1) / k); });
    for (auto & x : t) x.join();
}

using rows_fn = std::function<void(int64_t row, int64_t rows, const float * x)>;
using bytes_fn = std::function<void(int64_t row, int64_t rows, const uint8_t * q)>;   // the same rows as a file holds them
static constexpr int64_t SLAB = 16 << 20;  // numbers in hand at once: a word table of 20 billion never sits in memory twice

// room for numbers that is kept from one weight to the next: asking the system for it each time, and having it wiped, took longer than the work
template <class T> struct room {
    std::unique_ptr<T[]> p; size_t n = 0;
    T * get(size_t k) { if (k > n) { p.reset(); p.reset(new T[k]); n = k; } return p.get(); }
};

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
    int64_t at(const std::string & n) const { return (int64_t) (gguf_get_data_offset(g) + gguf_get_tensor_offset(g, gguf_find_tensor(g, n.c_str()))); }
    static void rows_as_is(FILE * f, int64_t at, size_t rs, int64_t rows, const bytes_fn & fn, const std::string & who) {
        static thread_local room<uint8_t> raw_; const int64_t slab = std::max<int64_t>(1, (64 << 20) / rs); uint8_t * raw = raw_.get(std::min(slab, rows) * rs);
        if (!go_to(f, at)) die("seek in " + who);
        for (int64_t r = 0; r < rows; r += slab) { const int64_t k = std::min(slab, rows - r); if (fread(raw, 1, k * rs, f) != k * rs) die("short read in " + who); fn(r, k, raw); }
    }
    // the weight as numbers, some rows at a time
    void each(const std::string & n, int threads, const rows_fn & fn) const {
        const ggml_tensor * t = find(n);
        if (!t) die(n + " is not in " + path);
        rows_of(f, at(n), t->type, t->ne[0], ggml_nelements(t) / t->ne[0], threads, fn, path);
    }
    static void rows_of(FILE * f, int64_t at, ggml_type type, int64_t w, int64_t rows, int threads, const rows_fn & fn, const std::string & who) {
        const size_t rs = ggml_row_size(type, w);
        const auto to = ggml_get_type_traits(type)->to_float;
        if (type != GGML_TYPE_F32 && !to) die(std::string("no way back from ") + ggml_type_name(type));
        const int64_t slab = std::max<int64_t>(1, SLAB / w);
        static thread_local room<uint8_t> raw_; static thread_local room<float> x_;
        if (!go_to(f, at)) die("seek in " + who);
        for (int64_t r0 = 0; r0 < rows; r0 += slab) {
            const int64_t k = std::min(slab, rows - r0);
            uint8_t * raw = raw_.get(k * rs); float * x = x_.get(k * w);
            if (fread(raw, 1, k * rs, f) != k * rs) die("short read in " + who);
            parallel(k, threads, [&](int64_t a, int64_t b) {
                for (int64_t r = a; r < b; r++) {
                    if (type == GGML_TYPE_F32) memcpy(&x[r * w], &raw[r * rs], rs);
                    else to(&raw[r * rs], &x[r * w], w);
                }
            });
            fn(r0, k, x);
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

// a piece with a picture in it: what stands before the answer, and the answer, whose words are the guesses that count
struct look { std::string picture, prompt, answer; };
struct text { std::string name; std::vector<llama_token> ids; std::vector<uint8_t> count; int32_t ctx = 0, chunks = 0; std::vector<float> base; double loss = 0; std::vector<look> looks; };
struct item { std::string tensor, from; };
struct arm  { std::string name; std::vector<item> items, seen; };  // seen: the weights that sit in the picture reader's file

// rows of numbers into the engine's own weight (BF16 to 32-bit and back is exact, so the full weight comes back to the bit)
static void as_engine(const ggml_tensor * t, int64_t n, const float * x, void * y, int threads) {
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_F16) die(std::string(t->name) + " is " + ggml_type_name(t->type) + " in the reference: it must be BF16, F16 or F32");
    parallel(n, threads, [&](int64_t a, int64_t b) {
        if (t->type == GGML_TYPE_F32) memcpy((float *) y + a, x + a, (b - a) * 4);
        else if (t->type == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(x + a, (ggml_bf16_t *) y + a, b - a);
        else ggml_fp32_to_fp16_row(x + a, (ggml_fp16_t *) y + a, b - a);
    });
}
static void put(ggml_tensor * t, int64_t row, int64_t rows, const float * x, int threads) {
    const int64_t w = t->ne[0], n = rows * w; const size_t rs = ggml_row_size(t->type, w);
    if (t->type == GGML_TYPE_F32) { ggml_backend_tensor_set(t, x, row * rs, rows * rs); return; }
    static room<uint16_t> y_; uint16_t * y = y_.get(n);
    as_engine(t, n, x, y, threads);
    ggml_backend_tensor_set(t, y, row * rs, rows * rs);
}

static ggml_type type_of(const std::string & s) {
    for (int i = 0; i < GGML_TYPE_COUNT; i++) { const char * n = ggml_type_name((ggml_type) i); if (n && same_word(n, s.c_str())) return (ggml_type) i; }
    die("the engine has no type " + s);
}

struct shop {  // where an arm's weights come from
    file ref; std::unique_ptr<file> im; std::string cache; int threads; std::map<std::string, std::unique_ptr<file>> files;
    explicit shop(const std::string & r) : ref(r) {}
    std::string kept_as(const std::string & n, const std::string & from) const { return cache.empty() || from.size() < 2 || from[0] != '@' ? "" : cache + "/" + n + "." + ggml_type_name(type_of(from.substr(1))); }
    // from: "@TYPE" (squeezed here, exactly as llama-quantize does it), a finished GGUF, or "" for the full weight
    void move(const std::vector<ggml_tensor *> & to, const std::string & n, const std::string & from) {
        const ggml_tensor * r = from.empty() ? ref.find(n) : nullptr;
        if (r && std::all_of(to.begin(), to.end(), [&](const ggml_tensor * t) { return t->type == r->type; })) {   // the full weight, as it stands in the file
            const size_t all = ggml_nbytes(r), most = 64 << 20; static room<uint8_t> b_; uint8_t * b = b_.get(std::min(all, most));
            if (!go_to(ref.f, ref.at(n))) die("seek in " + ref.path);
            for (size_t at = 0; at < all; at += most) { const size_t k = std::min(most, all - at); if (fread(b, 1, k, ref.f) != k) die("short read in " + ref.path); for (auto * t : to) ggml_backend_tensor_set(t, b, at, k); }
            return;
        }
        move([&](int64_t r, int64_t k, const float * x) { for (auto * t : to) put(t, r, k, x, threads); }, n, from);
    }
    const ggml_tensor * finished(const std::string & n, const std::string & from) const {
        const ggml_tensor * t = files.at(from)->find(n), * r = ref.find(n); if (!t) die(n + " is not in " + from);
        for (int i = 0; i < 4; i++) if (t->ne[i] != r->ne[i]) die(n + " has another shape in " + from);
        return t;
    }
    ggml_type kind(const std::string & n, const std::string & from) const { return from[0] == '@' ? type_of(from.substr(1)) : finished(n, from)->type; }
    // into: the weight as numbers. as_is: as a finished file holds it. One of the two
    void move(const rows_fn & into, const std::string & n, const std::string & from, const bytes_fn & as_is = nullptr) {
        const ggml_tensor * r = ref.find(n); if (!r) die(n + " is not in the reference");
        if (from.empty()) { ref.each(n, threads, into); return; }
        if (from[0] != '@') {
            const file & s = *files.at(from); const ggml_tensor * t = finished(n, from);
            if (as_is) file::rows_as_is(s.f, s.at(n), ggml_row_size(t->type, t->ne[0]), ggml_nelements(t) / t->ne[0], as_is, from); else s.each(n, threads, into);
            return;
        }
        const ggml_type ty = type_of(from.substr(1)); const int64_t w = r->ne[0], rows = ggml_nelements(r) / w; const size_t rs = ggml_row_size(ty, w);
        if (w % ggml_blck_size(ty)) die(n + ": rows of " + std::to_string(w) + " don't fit " + from);
        const std::string kept = kept_as(n, from);
        if (!kept.empty()) if (FILE * f = fopen(kept.c_str(), "rb")) { if (as_is) file::rows_as_is(f, 0, rs, rows, as_is, kept); else file::rows_of(f, 0, ty, w, rows, threads, into, kept); fclose(f); return; }
        const std::vector<float> imp = ggml_is_quantized(ty) ? importance(im.get(), r) : std::vector<float>();
        if (ggml_quantize_requires_imatrix(ty) && imp.empty()) die(n + " has no importance data, which " + from + " needs");
        FILE * f = kept.empty() ? nullptr : fopen((kept + ".part").c_str(), "wb"); static thread_local room<uint8_t> q_; static thread_local room<float> y_; const auto back = ggml_get_type_traits(ty)->to_float;
        ggml_quantize_init(ty);
        ref.each(n, threads, [&](int64_t r0, int64_t k, const float * x) {
            uint8_t * q = q_.get(k * rs); float * y = as_is ? nullptr : y_.get(k * w);
            parallel(k, threads, [&](int64_t a, int64_t b) {
                for (int64_t i = a; i < b; i++) {
                    ggml_quantize_chunk(ty, x + i * w, &q[i * rs], 0, 1, w, imp.empty() ? nullptr : &imp[(r0 + i) / r->ne[1] * w]);
                    if (y) back(&q[i * rs], &y[i * w], w);
                }
            });
            if (f && fwrite(q, 1, k * rs, f) != k * rs) die("writing " + kept);
            if (as_is) as_is(r0, k, q); else into(r0, k, y);
        });
        if (f) { if (fclose(f)) die("writing " + kept); swap_in(kept + ".part", kept); }
    }
};

// Places of their own for tested weights, for a model that stays in its file (--own-type). On a card a smaller type goes where the start's own numbers are, and
// those come back from the file afterwards: a card that the start fills has no room for more. In main memory the squeezed weight is mapped from the cache, so even a
// word table bigger than the memory can be tested. A type that this card can't multiply is put there as numbers in 16 bits, which gives the same product
struct places {
    struct seat { ggml_tensor was; std::string name; ggml_backend_buffer_t own = nullptr; void * map = nullptr; size_t size = 0; };
    std::map<ggml_tensor *, seat> taken; shop & src; int as_numbers = 0;
    explicit places(shop & s) : src(s) {}
    static ggml_tensor shaped(const ggml_tensor & t, ggml_type ty) {
        ggml_tensor x = t; x.type = ty; x.nb[0] = ggml_type_size(ty); x.nb[1] = ggml_row_size(ty, t.ne[0]);
        for (int i = 2; i < GGML_MAX_DIMS; i++) x.nb[i] = x.nb[i - 1] * t.ne[i - 1];
        return x;
    }
    static bool can(const ggml_tensor & t, ggml_backend_buffer_type_t bt) {   // the way llama.cpp asks when it loads a file
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(bt); if (!dev || ggml_backend_buft_is_host(bt)) dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_context_ptr c { ggml_init({ ggml_tensor_overhead() * 8, nullptr, true }) }; ggml_backend_buffer_ptr none { ggml_backend_buft_alloc_buffer(bt, 0) };
        ggml_tensor * w = ggml_new_tensor(c.get(), t.type, GGML_MAX_DIMS, t.ne); w->buffer = none.get();
        const bool rows = strstr(t.name, "embd") != nullptr;
        ggml_tensor * op = t.ne[2] > 1 ? ggml_mul_mat_id(c.get(), w, ggml_new_tensor_3d(c.get(), GGML_TYPE_F32, t.ne[0], 1, 512), ggml_new_tensor_2d(c.get(), GGML_TYPE_I32, 1, 512))
                                       : ggml_mul_mat(c.get(), w, ggml_new_tensor_2d(c.get(), GGML_TYPE_F32, t.ne[0], 512));
        return ggml_backend_dev_supports_op(dev, op) && (!rows || ggml_backend_dev_supports_op(dev, ggml_get_rows(c.get(), w, ggml_new_tensor_1d(c.get(), GGML_TYPE_I32, 512))));
    }
    // alone: the only weight that moves. In the type it holds already nothing would change at all, and the test shows what the engine's own rounding makes of any
    // change (part_sweep.py takes that off the others), so it goes there as numbers
    void sit(ggml_tensor * t, const std::string & n, const std::string & from, bool alone) {
        const ggml_type ty = src.kind(n, from); const int64_t w = t->ne[0]; if (w % ggml_blck_size(ty)) die(n + ": rows of " + std::to_string(w) + " don't fit " + from);
        seat s; s.was = *t; s.name = n; ggml_backend_buffer_type_t bt = ggml_backend_buffer_get_type(t->buffer);
        ggml_tensor x = shaped(*t, ty); const bool able = can(x, bt), own = able && !(alone && ty == t->type); if (!own) x = shaped(*t, GGML_TYPE_BF16); as_numbers += !able;
        const bool host = ggml_backend_buffer_is_host(t->buffer); const std::string kept = src.kept_as(n, from);
        if (host && own && !kept.empty()) {
            if (!there(kept)) src.move([](int64_t, int64_t, const float *) {}, n, from, [](int64_t, int64_t, const uint8_t *) {});
            s.map = map_file(kept, s.size); if (!s.map) die("can't map " + kept);
            if (s.size != ggml_nbytes(&x)) die(kept + " has another size than it should");
            s.own = ggml_backend_cpu_buffer_from_ptr(s.map, s.size); x.data = s.map; x.buffer = s.own;
        } else if (host || ggml_backend_buft_get_alloc_size(bt, &x) > ggml_backend_buft_get_alloc_size(bt, &s.was)) {
            s.own = ggml_backend_buft_alloc_buffer(bt, ggml_backend_buft_get_alloc_size(bt, &x));
            if (!s.own) { bt = ggml_backend_cpu_buffer_type(); s.own = ggml_backend_buft_alloc_buffer(bt, ggml_backend_buft_get_alloc_size(bt, &x)); if (!s.own) die("no memory for " + n + " as " + from); }
            x.data = ggml_backend_buffer_get_base(s.own); x.buffer = s.own;
        }
        if (s.own) ggml_backend_buffer_set_usage(s.own, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        *t = x; taken[t] = s;
        if (s.map) return;
        ggml_backend_buffer_init_tensor(t->buffer, t); const size_t rs = t->nb[1]; const int threads = src.threads;
        if (own) src.move(nullptr, n, from, [&](int64_t r, int64_t k, const uint8_t * q) { ggml_backend_tensor_set(t, q, r * rs, k * rs); });
        else src.move([&](int64_t r, int64_t k, const float * y) { put(t, r, k, y, threads); }, n, from);
    }
    void leave(ggml_tensor * t) {
        const auto i = taken.find(t); if (i == taken.end()) return;
        const seat s = i->second; *t = s.was; taken.erase(i);
        if (s.own) { ggml_backend_buffer_free(s.own); if (s.map) unmap(s.map, s.size); return; }
        ggml_backend_buffer_init_tensor(t->buffer, t); src.move({ t }, s.name, "");
        if (src.ref.find(s.name)->type != t->type) die(s.name + " could not be put back");
    }
};

// how much memory is free for us, in bytes: a rented machine shows all of its memory, and what we may have stands elsewhere
static size_t free_memory() {
#ifdef _WIN32
    MEMORYSTATUSEX m; m.dwLength = sizeof m; return GlobalMemoryStatusEx(&m) ? (size_t) m.ullAvailPhys : 0;
#else
    double most = 0; std::ifstream f("/proc/meminfo"); std::string l;
    while (std::getline(f, l)) if (l.rfind("MemAvailable:", 0) == 0) most = atof(l.c_str() + 13) * 1024;
    // the newer way to limit a program (cgroup v2), and the older one, where no limit is a huge number
    for (auto [limit, use, held, shared] : { std::array<const char *, 4>{ "memory.max", "memory.stat", "anon", "shmem" }, std::array<const char *, 4>{ "memory/memory.limit_in_bytes", "memory/memory.stat", "total_rss", "total_shmem" } }) {
        const std::string at = "/sys/fs/cgroup/"; std::ifstream g(at + limit), s(at + use); std::string cap, k; double v, mine = 0;
        if (g >> cap && cap != "max") { while (s >> k >> v) if (k == held || k == shared) mine += v; most = std::min(most, std::max(0.0, atof(cap.c_str()) - mine)); }
    }
    return (size_t) most;
#endif
}

// Squeezing is processor work and slow (41 s a billion weights at IQ3_XXS with 14 threads), reading is card work: so the next arms are
// squeezed into the cache while the card reads this one. A squeezed weight is deleted after the last arm that wants it.
// A whole plan also takes long to turn back into numbers (Dory2: 32 of 37 s a plan, with the card idle), so that is done ahead too, in memory, as far as
// half of the free memory goes. A plan that doesn't fit there is turned back when its turn comes, as before
struct helper {
    std::vector<const arm *> todo; shop * own = nullptr; size_t ahead = 4, made = 0, at = 0, room_for = 0, held = 0; std::map<std::string, int> uses;
    std::map<std::string, std::vector<ggml_tensor *>> * have = nullptr;
    std::map<std::pair<size_t, std::string>, std::unique_ptr<uint8_t[]>> ready;   // (arm, weight): the numbers as the engine holds them
    std::mutex mu; std::condition_variable cv; std::thread th; bool quit = false;
    size_t bytes(size_t k) const { size_t s = 0; for (auto & i : todo[k]->items) s += ggml_nbytes(have->at(i.tensor)[0]); return s; }
    void start() {
        for (auto * a : todo) for (auto & i : a->items) uses[own->kept_as(i.tensor, i.from)]++;
        th = std::thread([this] {
            for (size_t k = 0; k < todo.size(); k++) {
                { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return quit || k < at + ahead; }); if (quit) return; }
                for (auto & i : todo[k]->items) {
                    const std::string f = own->kept_as(i.tensor, i.from); if (f.empty()) continue;
                    if (FILE * h = fopen(f.c_str(), "rb")) { fclose(h); continue; }
                    own->move(std::vector<ggml_tensor *>{}, i.tensor, i.from);
                }
                const size_t b = todo[k]->items.size() > 1 ? bytes(k) : 0;   // one weight alone is quick
                if (b && b <= room_for) {
                    { std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return quit || held + b <= room_for; }); if (quit) return; held += b; }
                    std::map<std::string, std::unique_ptr<uint8_t[]>> now;
                    for (auto & i : todo[k]->items) {
                        const auto & to = have->at(i.tensor); const ggml_tensor * t = to[0];
                        if (std::any_of(to.begin(), to.end(), [&](const ggml_tensor * x) { return x->type != t->type; })) continue;
                        std::unique_ptr<uint8_t[]> y(new uint8_t[ggml_nbytes(t)]); const size_t rs = ggml_row_size(t->type, t->ne[0]);
                        own->move([&](int64_t r, int64_t n, const float * x) { as_engine(t, n * t->ne[0], x, y.get() + r * rs, own->threads); }, i.tensor, i.from);
                        now[i.tensor] = std::move(y);
                    }
                    std::lock_guard<std::mutex> l(mu); for (auto & x : now) ready[{ k, x.first }] = std::move(x.second);
                }
                { std::lock_guard<std::mutex> l(mu); made = k + 1; } cv.notify_all();
            }
        });
    }
    double wait(size_t k) { const double t = now(); std::unique_lock<std::mutex> l(mu); cv.wait(l, [&] { return made > k; }); return now() - t; }
    // this weight's numbers for arm k, if they were made ahead
    std::unique_ptr<uint8_t[]> take(size_t k, const std::string & n) { std::lock_guard<std::mutex> l(mu); auto x = ready.find({ k, n }); if (x == ready.end()) return nullptr; auto y = std::move(x->second); ready.erase(x); return y; }
    void loaded(size_t k) { { std::lock_guard<std::mutex> l(mu); if (const size_t b = todo[k]->items.size() > 1 ? bytes(k) : 0) if (b <= room_for) { for (auto x = ready.begin(); x != ready.end();) x = x->first.first == k ? ready.erase(x) : std::next(x); held -= b; } } cv.notify_all(); }
    void finished(size_t k) {
        for (auto & i : todo[k]->items) { const std::string f = own->kept_as(i.tensor, i.from); if (!f.empty() && --uses[f] == 0) drop(f); }
        { std::lock_guard<std::mutex> l(mu); at = k + 1; } cv.notify_all();
    }
    ~helper() { { std::lock_guard<std::mutex> l(mu); quit = true; } cv.notify_all(); if (th.joinable()) th.join(); }
};

// The odds of a guess take e^x of every word in the vocabulary, twice: 1.4 billion words a test on Dory2, which was as slow as the card itself.
// So this is written for the compiler to do several at a time, and built for each kind of processor. e^x is right to about 1 part in 10^15
#if defined(__x86_64__) && defined(__linux__) && defined(__GNUC__) && !defined(__clang__)
#define WIDE __attribute__((target_clones("avx512f", "avx2", "default")))
#else
#define WIDE
#endif
static constexpr int LANE = 256;
static inline double small_exp(double x) {  // x at most about 0, or a little over
    x = x < -700 ? -700 : x;
    const double shift = 6755399441055744.0, k = x * 1.4426950408889634 + shift, n = k - shift, r = (x - n * 0.693147180369123816490) - n * 1.90821492927058770002e-10;
    double p = 1.0 / 6227020800.0;
    p = p * r + 1.0 / 479001600.0; p = p * r + 1.0 / 39916800.0; p = p * r + 1.0 / 3628800.0; p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0; p = p * r + 1.0 / 5040.0; p = p * r + 1.0 / 720.0; p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0; p = p * r + 1.0 / 6.0; p = p * r + 0.5; p = p * r + 1.0;
    p = p * r + 1.0;
    int64_t a, b; memcpy(&a, &k, 8); memcpy(&b, &shift, 8); a = (a - b + 1023) << 52; double two; memcpy(&two, &a, 8);
    return p * two;
}
WIDE static float highest(const float * l, int n) {
    float m[16]; int i = 0; for (float & x : m) x = l[0];
    for (; i + 16 <= n; i += 16) for (int j = 0; j < 16; j++) m[j] = l[i + j] > m[j] ? l[i + j] : m[j];
    float t = m[0]; for (float x : m) t = x > t ? x : t;
    for (; i < n; i++) t = l[i] > t ? l[i] : t;
    return t;
}
static double total(const double * y) { double s[8] = {}; for (int i = 0; i < LANE; i += 8) for (int j = 0; j < 8; j++) s[j] += y[i + j]; double t = 0; for (double x : s) t += x; return t; }
// what to take off every number of l so that they are the logs of odds
WIDE static float level(const float * l, int n) {
    const float top = highest(l, n); double s = 0, y[LANE];
    for (int i = 0; i < n; i += LANE) {
        const int k = std::min(LANE, n - i);
        for (int j = 0; j < k; j++) y[j] = small_exp((double) (l[i + j] - top));
        for (int j = k; j < LANE; j++) y[j] = 0;
        s += total(y);
    }
    return top + (float) log(s);
}
// the divergence of l from the full model's logs of odds p
WIDE static double away(const float * p, const float * l, float z, int n) {
    double s = 0, y[LANE];
    for (int i = 0; i < n; i += LANE) {
        const int k = std::min(LANE, n - i);
        for (int j = 0; j < k; j++) { const double a = p[i + j], d = a - (double) (float) (l[i + j] - z), e = small_exp(a); y[j] = a > -30 ? e * d : 0; }
        for (int j = k; j < LANE; j++) y[j] = 0;
        s += total(y);
    }
    return s;
}
WIDE static int first_at(const float * l, int n, float x) {
    int i = 0;
    for (; i + LANE <= n; i += LANE) { int hit = 0; for (int j = 0; j < LANE; j++) hit |= l[i + j] == x; if (hit) break; }
    for (; i < n; i++) if (l[i] == x) return i;
    return -1;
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

// the odds of some guesses against the full model's, or, the first time, into its place. l: a row of numbers a guess, next: the word that came
static void weigh(score & r, text & t, int c, size_t before, const std::vector<const float *> & l, const std::vector<llama_token> & next, size_t counted, int nv, int threads, bool first) {
    std::vector<double> kl(l.size()); std::vector<char> same(l.size());
    parallel((int64_t) l.size(), threads, [&](int64_t x, int64_t y) {
        for (int64_t q = x; q < y; q++) {
            float * p = &t.base[(before + q) * nv]; const float z = level(l[q], nv);
            if (first) { for (int i = 0; i < nv; i++) p[i] = l[q][i] - z; continue; }
            kl[q] = away(p, l[q], z, nv);
            same[q] = first_at(p, nv, highest(p, nv)) == first_at(l[q], nv, highest(l[q], nv));
        }
    });
    // how well the full model itself guesses the text: a price measured on text it can't read says little
    if (first) for (size_t q = 0; q < l.size(); q++) t.loss -= t.base[(before + q) * nv + next[q]] / (double) counted;
    if (!first) for (size_t q = 0; q < l.size(); q++) {
        if (!std::isfinite(kl[q])) die("odds that are not numbers in " + t.name);
        r.sum += kl[q]; r.sq += kl[q] * kl[q]; r.n++; r.same += same[q]; r.piece[c] += kl[q]; r.all.push_back(kl[q]);
    }
}

#ifdef PICTURES
// The part of the model that sees: its own file (mmproj), read by llama.cpp's own library. A test of one of its weights writes the squeezed numbers into a
// copy of that file, at their place and in their type, has the copy look at every picture, and puts the full numbers back.
static const int MOST_SEEN = 1024;   // room a picture may take, in words, on models that take pictures of any size. Every file is read with the same
struct eye {
    shop src; std::string copy; const llama_model * m; mtmd_context_params p = mtmd_context_params_default(); mtmd_context * full = nullptr; int n_embd;
    std::vector<mtmd_input_chunks *> cut;                 // a piece's words and picture, in turn
    std::vector<std::vector<llama_token>> answer;
    std::vector<std::vector<std::vector<float>>> plain, now;  // what the full and the tested file make of each picture
    bool tested = false;
    std::map<std::string, std::pair<std::vector<double>, int64_t>> in;   // of each weight: the squares of what goes into every column, summed, and how many rows that was
    static bool look_in(ggml_tensor * t, bool ask, void * me) {
        const ggml_tensor * w = t->src[0], * x = t->src[1];
        if (t->op != GGML_OP_MUL_MAT || !w || !x || x->type != GGML_TYPE_F32) return !ask;
        std::string n = w->name; const size_t a = n.find('#'); if (a != std::string::npos) { n = n.substr(a + 1); n = n.substr(0, n.find('#')); }   // a copy on a card is called CARD#name#0
        if (!((eye *) me)->has(n)) return !ask;
        if (ask) return true;
        auto & s = ((eye *) me)->in[n]; s.first.resize(x->ne[0]); std::vector<float> v(x->ne[0]);
        for (int64_t l = 0; l < x->ne[3]; l++) for (int64_t k = 0; k < x->ne[2]; k++) for (int64_t j = 0; j < x->ne[1]; j++) {
            ggml_backend_tensor_get(x, v.data(), l * x->nb[3] + k * x->nb[2] + j * x->nb[1], v.size() * sizeof(float));
            for (size_t i = 0; i < v.size(); i++) s.first[i] += (double) v[i] * v[i];
            s.second++;
        }
        return true;
    }
    // an importance matrix for the picture reader, the way llama-imatrix writes one: that program does not look at pictures
    void keep_sums(const std::string & to) const {
        if (in.empty()) die("nothing was seen going into the picture reader's weights");
        size_t need = 1 << 20; for (auto & i : in) need += i.second.first.size() * 4 + 2048;
        ggml_context * c = ggml_init({ need, nullptr, false }); gguf_context * g = gguf_init_empty(); const char * from = "pictures";
        gguf_set_val_str(g, "general.type", "imatrix"); gguf_set_arr_str(g, "imatrix.datasets", &from, 1); gguf_set_val_u32(g, "imatrix.chunk_count", (uint32_t) cut.size()); gguf_set_val_u32(g, "imatrix.chunk_size", 1);
        for (auto & i : in) {
            auto * s = ggml_new_tensor_2d(c, GGML_TYPE_F32, (int64_t) i.second.first.size(), 1), * k = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, 1);
            ggml_format_name(s, "%s.in_sum2", i.first.c_str()); ggml_format_name(k, "%s.counts", i.first.c_str());
            for (size_t j = 0; j < i.second.first.size(); j++) ((float *) s->data)[j] = (float) i.second.first[j];
            ((float *) k->data)[0] = (float) i.second.second; gguf_add_tensor(g, s); gguf_add_tensor(g, k);
        }
        if (!gguf_write_to_file(g, to.c_str(), false)) die("writing " + to);
        printf("part_sweep: what goes into %zu weights of the picture reader is in %s\n", in.size(), to.c_str()); gguf_free(g); ggml_free(c);
    }
    eye(const std::string & file, const std::string & copy, const llama_model * m, int threads, bool gpu, bool sums) : src(file), copy(copy), m(m), n_embd(llama_model_n_embd_inp(m)) {
        src.threads = threads; p.use_gpu = gpu; p.n_threads = threads; p.print_timings = false; p.warmup = false;
        p.image_max_tokens = MOST_SEEN; if (sums) { p.cb_eval = look_in; p.cb_eval_user_data = this; }
        full = open(file); if (!mtmd_support_vision(full)) die(file + " can't see");
    }
    mtmd_context * open(const std::string & f) { auto * c = mtmd_init_from_file(f.c_str(), m, p); if (!c) die(f + ": llama.cpp can't open it as this model's picture reader"); return c; }
    std::vector<std::vector<std::vector<float>>> see(mtmd_context * c) {
        std::vector<std::vector<std::vector<float>>> out(cut.size());
        for (size_t k = 0; k < cut.size(); k++) for (size_t i = 0; i < mtmd_input_chunks_size(cut[k]); i++) {
            auto * x = mtmd_input_chunks_get(cut[k], i); if (mtmd_input_chunk_get_type(x) == MTMD_INPUT_CHUNK_TYPE_TEXT) continue;
            if (mtmd_encode_chunk(c, x)) die("a picture could not be read");
            const float * e = mtmd_get_output_embd(c); out[k].emplace_back(e, e + (size_t) n_embd * mtmd_input_chunk_get_n_tokens(x));
        }
        return out;
    }
    // cuts the pieces into words; returns the room the longest needs
    int prepare(text & t, int write) {
        const llama_vocab * vo = llama_model_get_vocab(m); int room = 0;
        for (auto & l : t.looks) {
            auto b = mtmd_helper_bitmap_init_from_file(full, l.picture.c_str(), false, mtmd_helper_init_opt_default()); if (!b.bitmap) die("can't read the picture " + l.picture);
            mtmd_input_text it = {}; it.text = l.prompt.c_str(); it.text_len = l.prompt.size(); it.add_special = true; it.parse_special = true;
            auto * c = mtmd_input_chunks_init(); const mtmd_bitmap * one = b.bitmap;
            if (mtmd_tokenize(full, c, &it, &one, 1)) die("a piece with the picture " + l.picture + " could not be cut into words: it needs exactly one " + mtmd_default_marker());
            mtmd_bitmap_free(b.bitmap); cut.push_back(c);
            std::vector<llama_token> a(l.answer.size() + 8); const int n = llama_tokenize(vo, l.answer.c_str(), (int) l.answer.size(), a.data(), (int) a.size(), false, true);
            if (n < 2 && !write) die("an answer about " + l.picture + " has no words"); a.resize(write ? 0 : n); answer.push_back(a);
            if (!mtmd_input_chunks_size(c) || mtmd_input_chunk_get_type(mtmd_input_chunks_get(c, mtmd_input_chunks_size(c) - 1)) != MTMD_INPUT_CHUNK_TYPE_TEXT) die("nothing stands between the picture " + l.picture + " and its answer");
            room = std::max(room, (int) mtmd_helper_get_n_tokens(c) + std::max(n, write));
        }
        plain = see(full); return room;
    }
    bool has(const std::string & n) const { return src.ref.find(n) != nullptr; }
    void write(const std::string & n, const std::string & from) {
        const ggml_tensor * t = src.ref.find(n); const size_t rs = ggml_row_size(t->type, t->ne[0]); const int64_t w = t->ne[0];
        if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_F16) die(n + " is not at full size in the picture reader's file");
        FILE * f = fopen(copy.c_str(), "r+b"); if (!f) die("can't write " + copy);
        const int64_t at = (int64_t) (gguf_get_data_offset(src.ref.g) + gguf_get_tensor_offset(src.ref.g, gguf_find_tensor(src.ref.g, n.c_str())));
        std::vector<uint8_t> y;
        src.move([&](int64_t r, int64_t k, const float * x) {
            y.resize(k * rs);
            if (t->type == GGML_TYPE_F32) memcpy(y.data(), x, y.size()); else if (t->type == GGML_TYPE_BF16) ggml_fp32_to_bf16_row(x, (ggml_bf16_t *) y.data(), k * w); else ggml_fp32_to_fp16_row(x, (ggml_fp16_t *) y.data(), k * w);
            if (!go_to(f, at + r * (int64_t) rs) || fwrite(y.data(), 1, y.size(), f) != y.size()) die("writing " + copy);
        }, n, from);
        if (fclose(f)) die("writing " + copy);
    }
    void test(const std::vector<item> & items) {
        for (auto & i : items) write(i.tensor, i.from);
        auto * c = open(copy); now = see(c); mtmd_free(c); tested = true;
        for (auto & i : items) write(i.tensor, "");
    }
    void back() { now.clear(); tested = false; }
};
static eye * eyes = nullptr;

// the model answers by itself, as people use it (temperature 0.7, always the same draws): the pictures' answers are its own words, like those to your prompts
static void answer_looks(llama_context * ctx, text & t, int batch, int most) {
    const llama_vocab * vo = llama_model_get_vocab(eyes->m); std::vector<look> out;
    for (int c = 0; c < t.chunks; c++) {
        llama_memory_clear(llama_get_memory(ctx), true); llama_pos pos = 0; auto * cut = eyes->cut[c]; size_t seen = 0; std::string said; int n = 0;
        for (size_t i = 0; i < mtmd_input_chunks_size(cut); i++) {
            auto * x = mtmd_input_chunks_get(cut, i); const bool words = mtmd_input_chunk_get_type(x) == MTMD_INPUT_CHUNK_TYPE_TEXT;
            if (words ? mtmd_helper_eval_chunk_single(eyes->full, ctx, x, pos, 0, batch, i + 1 == mtmd_input_chunks_size(cut), &pos)
                      : mtmd_helper_decode_image_chunk(eyes->full, ctx, x, eyes->plain[c][seen++].data(), pos, 0, batch, &pos, nullptr, nullptr)) die("llama_decode failed on a picture (card memory?)");
        }
        llama_sampler * s = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(s, llama_sampler_init_top_p(0.95f, 1)); llama_sampler_chain_add(s, llama_sampler_init_temp(0.7f)); llama_sampler_chain_add(s, llama_sampler_init_dist(c + 1));
        for (; n < most; n++) {
            llama_token w = llama_sampler_sample(s, ctx, -1); char v[256]; const int k = llama_token_to_piece(vo, w, v, sizeof v, 0, true);
            if (k > 0) said.append(v, k);
            if (llama_vocab_is_eog(vo, w)) { n++; break; }
            llama_batch b = llama_batch_init(1, 0, 1); b.n_tokens = 1; b.token[0] = w; b.pos[0] = pos++; b.n_seq_id[0] = 1; b.seq_id[0][0] = 0; b.logits[0] = 1;
            if (llama_decode(ctx, b)) die("llama_decode failed (card memory?)");
            llama_batch_free(b);
        }
        llama_sampler_free(s); printf("part_sweep: answer %d of %d has %d words\n", c + 1, t.chunks, n); fflush(stdout);
        if (n > 3) out.push_back({ t.looks[c].picture, t.looks[c].prompt, said });   // a word or two says nothing
    }
    t.looks = out;
}

static score read_looks(llama_context * ctx, text & t, int batch, int nv, int threads, bool first, picks & pk) {
    score r; r.piece.resize(t.chunks); size_t counted = 0, before = 0; for (auto & a : eyes->answer) counted += a.size();
    if (first) t.base.resize(counted * nv);
    llama_batch b = llama_batch_init(batch, 0, 1);
    for (int c = 0; c < t.chunks; c++) {
        llama_memory_clear(llama_get_memory(ctx), true); pk.piece(t.name + " " + std::to_string(c) + " ");
        llama_pos pos = 0; auto * cut = eyes->cut[c]; const size_t parts = mtmd_input_chunks_size(cut); size_t seen = 0; const auto & a = eyes->answer[c]; size_t k = 0;
        for (size_t i = 0; i < parts; i++) {
            auto * x = mtmd_input_chunks_get(cut, i);
            if (mtmd_input_chunk_get_type(x) != MTMD_INPUT_CHUNK_TYPE_TEXT) {
                if (mtmd_helper_decode_image_chunk(eyes->full, ctx, x, (eyes->tested ? eyes->now : eyes->plain)[c][seen++].data(), pos, 0, batch, &pos, nullptr, nullptr)) die("llama_decode failed on a picture (card memory?)");
                continue;
            }
            size_t n; const llama_token * w = mtmd_input_chunk_get_tokens_text(x, &n); std::vector<llama_token> ids(w, w + n);
            const size_t ask = i + 1 == parts ? n - 1 : (size_t) -1;   // the last word of the question guesses the first of the answer
            if (i + 1 == parts) ids.insert(ids.end(), a.begin(), a.end() - 1);
            for (size_t s = 0; s < ids.size(); s += batch) {
                const size_t e = std::min(ids.size(), s + batch), k0 = k; b.n_tokens = (int) (e - s);
                for (size_t q = s; q < e; q++) { const size_t j = q - s; b.token[j] = ids[q]; b.pos[j] = pos++; b.n_seq_id[j] = 1; b.seq_id[j][0] = 0; b.logits[j] = q >= ask; k += q >= ask; }
                if (llama_decode(ctx, b)) die("llama_decode failed (card memory?)");
                if (k == k0) { llama_synchronize(ctx); continue; }
                std::vector<const float *> l(k - k0); std::vector<llama_token> next(k - k0);
                for (size_t q = k0; q < k; q++) { if (!(l[q - k0] = llama_get_logits_ith(ctx, (int) (ask + q - s)))) die("no odds came back"); next[q - k0] = a[q]; }
                weigh(r, t, c, before + k0, l, next, counted, nv, threads, first);
            }
        }
        before += a.size();
    }
    llama_batch_free(b); return r;
}
#endif

static int TOGETHER = 1;   // pieces of text read side by side (--together)

// reads the text; first time (base empty): keeps the odds. Afterwards: the divergence from them. side: pieces read side by side
static score read_text(llama_context * ctx, text & t, int batch, int nv, int threads, bool first, picks & pk, int side = TOGETHER) {
#ifdef PICTURES
    if (!t.looks.empty()) return read_looks(ctx, t, batch, nv, threads, first, pk);
#endif
    score r; r.piece.resize(t.chunks);
    const int n_ctx = t.ctx; batch = std::min(batch, n_ctx);
    llama_batch b = llama_batch_init(batch * side, 0, 1);
    const size_t counted = std::count(t.count.begin(), t.count.end(), 1);
    if (first) t.base.resize(counted * nv);
    struct piece { int c; size_t before, done = 0; std::vector<int> at; };   // before: guesses in the pieces ahead of it
    size_t before = 0;
    for (int c0 = 0; c0 < t.chunks; c0 += side) {
        std::vector<piece> now;
        for (int c = c0; c < std::min(t.chunks, c0 + side); c++) {
            piece p; p.c = c; p.before = before;
            for (int i = 0; i < n_ctx; i++) if (t.count[(size_t) c * n_ctx + i]) p.at.push_back(i);
            before += p.at.size(); now.push_back(std::move(p));
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        // the expert picks of pieces read side by side come piece after piece, as they do one by one: one list for all of them
        if (c0 % TOGETHER == 0) pk.piece(t.name + " " + std::to_string(c0) + " ");
        for (int s = 0; s < n_ctx; s += batch) {
            const int e = std::min(n_ctx, s + batch); bool any = false;
            std::vector<size_t> k0;
            b.n_tokens = 0;
            for (size_t q = 0; q < now.size(); q++) {
                piece & p = now[q]; k0.push_back(p.done);
                for (int i = s; i < e; i++) {
                    const int j = b.n_tokens++;
                    b.token[j] = t.ids[(size_t) p.c * n_ctx + i]; b.pos[j] = i; b.n_seq_id[j] = 1; b.seq_id[j][0] = (llama_seq_id) q;
                    b.logits[j] = p.done < p.at.size() && p.at[p.done] == i;
                    if (b.logits[j]) { p.done++; any = true; }
                }
            }
            if (llama_decode(ctx, b)) die("llama_decode failed (card memory? try fewer words: --ctx, or fewer pieces: --together)");
            if (!any) { llama_synchronize(ctx); continue; }
            for (size_t q = 0; q < now.size(); q++) {
                const piece & p = now[q]; const size_t n = p.done - k0[q]; if (!n) continue;
                std::vector<const float *> l(n); std::vector<llama_token> next(n);
                for (size_t x = 0; x < n; x++) {
                    const int i = p.at[k0[q] + x];
                    if (!(l[x] = llama_get_logits_ith(ctx, (int) q * (e - s) + i - s))) die("no odds came back");
                    next[x] = t.ids[(size_t) p.c * n_ctx + i + 1];
                }
                weigh(r, t, p.c, p.before + k0[q], l, next, counted, nv, threads, first);
            }
        }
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
        swap_in(p[k] + ".part", p[k]);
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

static void looks_to(const std::string & path, const std::vector<look> & L) {
    FILE * f = fopen(path.c_str(), "wb"); if (!f) die("can't write " + path);
    const uint32_t n = (uint32_t) L.size(); fwrite("WICKLOOK", 1, 8, f); fwrite(&n, 4, 1, f);
    for (auto & l : L) for (auto * x : { &l.picture, &l.prompt, &l.answer }) { const uint32_t w = (uint32_t) x->size(); fwrite(&w, 4, 1, f); fwrite(x->data(), 1, w, f); }
    if (fclose(f)) die("writing " + path);
}

// a .looks file: for each piece the picture's path, the prompt with one <__media__> in it, and the answer, each behind its length (pictures.py)
static text looks_from(const std::string & name, const std::string & path) {
    text t; t.name = name; char m[8]; uint32_t n = 0, w = 0;
    FILE * f = fopen(path.c_str(), "rb"); if (!f) die("can't read " + path);
    if (fread(m, 1, 8, f) != 8 || memcmp(m, "WICKLOOK", 8) || fread(&n, 4, 1, f) != 1 || !n) die(path + " is not a .looks file");
    for (uint32_t i = 0; i < n; i++) { std::string x[3]; for (auto & y : x) { if (fread(&w, 4, 1, f) != 1 || w > 1u << 24) die(path + " is cut short"); y.resize(w); if (fread(&y[0], 1, w, f) != w) die(path + " is cut short"); } t.looks.push_back({ x[0], x[1], x[2] }); }
    fclose(f); t.chunks = (int) n; return t;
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
#ifdef _WIN32
    if (!IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE)) die("this program needs a processor with AVX2");
#endif
#ifdef GGML_FROM   // windows/CMakeLists.txt: the engine's files stand beside the program and may be another version's
    { const std::string a = GGML_FROM, b = ggml_commit(); const size_t k = std::min(a.find_first_of("- "), std::min(a.size(), b.find_first_of("- ") == std::string::npos ? b.size() : b.find_first_of("- ")));
      if (a != "unknown" && b != "unknown" && a.compare(0, k, b, 0, k)) die("built for ggml " + a + ", but the files beside it are " + b + ". Take both from the same version"); }
#endif
    std::string ref, arms_file, out, imatrix, cache, base, mmproj, eye_im, sums, odds, against, as, said; std::vector<std::pair<std::string, std::string>> tx, px; std::vector<llama_model_kv_override> kv; std::vector<std::string> cpu;
    int ngl = 99, n_ctx = 0, threads = 4, most = 128; bool noise = false, own_type = false; double hold = -1;
    for (int i = 1; i < argc; i++) {
        const std::string a = argv[i];
        auto v = [&]() -> std::string { if (++i >= argc) die(a + " needs a value"); return argv[i]; };
        auto pair = [&]() { const std::string s = v(); const size_t p = s.find('='); if (p == std::string::npos) die(a + " wants NAME=VALUE"); return std::make_pair(s.substr(0, p), s.substr(p + 1)); };
        if (a == "--ref") ref = v(); else if (a == "--arms") arms_file = v(); else if (a == "--out") out = v(); else if (a == "--imatrix") imatrix = v(); else if (a == "--cache") cache = v();
        else if (a == "--words") tx.push_back(pair()); else if (a == "--pictures") px.push_back(pair()); else if (a == "--mmproj") mmproj = v();
        else if (a == "--eye-imatrix") eye_im = v(); else if (a == "--eye-sums") sums = v(); else if (a == "--keep-odds") odds = v(); else if (a == "--against") against = v(); else if (a == "--as") as = v(); else if (a == "--answer") said = v(); else if (a == "--most") most = atoi(v().c_str()); else if (a == "--ngl") ngl = atoi(v().c_str()); else if (a == "--base") base = v();
        else if (a == "--threads") threads = atoi(v().c_str()); else if (a == "--noise") noise = true; else if (a == "--own-type") own_type = true; else if (a == "--together") TOGETHER = std::max(1, atoi(v().c_str())); else if (a == "--hold") hold = atof(v().c_str()); else if (a == "--cpu") cpu.push_back(v());
        else if (a == "--kv") { auto p = pair(); llama_model_kv_override o = {}; o.tag = LLAMA_KV_OVERRIDE_TYPE_INT; snprintf(o.key, sizeof o.key, "%s", p.first.c_str()); o.val_i64 = atoll(p.second.c_str()); kv.push_back(o); }
        else die("what is " + a + "?");
    }
    if (ref.empty() || (tx.empty() && px.empty()) || px.size() > 1 || px.empty() != mmproj.empty() || (against.empty() ? arms_file.empty() != out.empty() : out.empty() || as.empty() || !arms_file.empty())) die("--ref, --words, --arms and --out are needed, and --mmproj with --pictures, which can be given once");
    if (!base.empty() && (tx.size() != 1 || !px.empty() || !out.empty())) die("--base takes one text and no arms");
    std::vector<text> texts; for (auto & p : tx) { texts.push_back(words_from(p.first, p.second)); n_ctx = std::max(n_ctx, texts.back().ctx); }
    for (auto & p : px) texts.push_back(looks_from(p.first, p.second));
    if (!(sums + odds + against + said).empty() && (px.empty() || !tx.empty())) die("--answer, --eye-sums, --keep-odds and --against take pictures, and no other text");
#ifndef PICTURES
    if (!px.empty()) die("built without pictures (part_sweep.py build --pictures)");
#endif

    std::vector<arm> arms; std::set<std::string> files, seen_arm;
    if (!arms_file.empty()) { std::ifstream f(arms_file); if (!f) die("can't read " + arms_file); std::string l;
      while (std::getline(f, l)) {
          if (l.empty() || l[0] == '#') continue;
          std::stringstream s(l); std::string n, t, p;
          if (!std::getline(s, n, '\t') || !std::getline(s, t, '\t') || !std::getline(s, p, '\t')) die("a line of " + arms_file + " is not ARM, TENSOR, FILE: " + l);
          if (arms.empty() || arms.back().name != n) { if (!seen_arm.insert(n).second) die("arm " + n + " comes twice"); arms.push_back({n, {}}); }
          arms.back().items.push_back({t, p}); if (p[0] != '@') files.insert(p);
      } }
    std::set<std::string> done; if (!arms_file.empty()) done = mend(out);
    {   // a start that is squeezed already can't take other numbers: its tests get places of their own
        const file f(ref); std::map<std::string, int> by; for (int64_t i = 0; i < gguf_get_n_tensors(f.g); i++) if (ggml_is_quantized(gguf_get_tensor_type(f.g, i))) by[ggml_type_name(gguf_get_tensor_type(f.g, i))]++;
        std::string l; for (auto & x : by) l += (l.empty() ? "" : ", ") + std::to_string(x.second) + " weights in " + x.first;
        if (!by.empty()) { own_type = true; printf("part_sweep: the start is squeezed already: %s. Every score is against this start, not against the full model\n", l.c_str()); }
    }
    if (own_type && !px.empty()) die("a model that can see is tested from its full weights only");
    if (!arms_file.empty()) {   // scores of one sweep are only compared with each other if the texts were read the same way
        const std::string how = out + ".together", mine = own_type ? "own-type" : "numbers"; int was = 1; std::string kind; { std::ifstream f(how); f >> was; if (!f) was = 1; else f >> kind; } if (kind.empty()) kind = "numbers";
        if (!done.empty() && was != TOGETHER) die(out + " was read with --together " + std::to_string(was) + ": go on with the same");
        if (!done.empty() && kind != mine) die(out + " was read " + (own_type ? "without" : "with") + " --own-type: go on the same way");
        std::ofstream(how) << TOGETHER << " " << mine << "\n";
    }
    // in a place of its own a weight changes type from test to test: llama.cpp must not take the last reading's graph again, nor Lamplight move experts by itself
    if (own_type) { tell("LLAMA_GRAPH_REUSE_DISABLE", "1", true); tell("LLAMA_GUPPI", "0", true); }
    // engines round what they multiply a squeezed weight with to 8 bits, and any change makes that fall differently; numbers in 16 bits do the same on
    // a smaller scale. Where a switch turns it off, it is off: Vulkan has both, and there a weight at Q8_0 then costs next to nothing, as it should. NVIDIA's cooperative matrices
    // add up in 16 bits whatever the 16-bit switch says (an RTX 3060: about 0.0004 under every score), so they are off too. A processor has none, and CUDA only when it is built (GGML_CUDA_FORCE_CUBLAS): there part_sweep.py takes it off the scores
    if (own_type) { tell("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT", "1", false); tell("GGML_VK_DISABLE_F16", "1", false); tell("GGML_VK_DISABLE_COOPMAT", "1", false); tell("GGML_VK_DISABLE_COOPMAT2", "1", false); tell("GGML_CUDA_CUBLAS_COMPUTE_TYPE", "f32", false); }

    llama_log_set([](ggml_log_level l, const char * s, void *) { if (l >= GGML_LOG_LEVEL_WARN && l != GGML_LOG_LEVEL_CONT) fputs(s, stderr); }, nullptr);
    ggml_backend_load_all(); llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl; mp.load_mode = own_type ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE; mp.use_extra_bufts = false;  // weights are written over, so no read-only file mapping (but for --own-type) and no repacked copies
    if (!kv.empty()) { kv.push_back({}); mp.kv_overrides = kv.data(); }
    std::vector<llama_model_tensor_buft_override> bo;
    for (auto & r : cpu) bo.push_back({ r.c_str(), ggml_backend_cpu_buffer_type() });
    if (!bo.empty()) { bo.push_back({ nullptr, nullptr }); mp.tensor_buft_overrides = bo.data(); }
    double t0 = now();
    llama_model * m = llama_model_load_from_file(ref.c_str(), mp);
    if (!m) die("the reference did not load");
    const llama_vocab * vo = llama_model_get_vocab(m); const int nv = llama_vocab_n_tokens(vo);
#ifdef PICTURES
    if (!px.empty()) {
        const std::string copy = (out.empty() ? mmproj : out) + ".mmproj";
        if (!arms_file.empty()) { std::ifstream i(mmproj, std::ios::binary); std::ofstream o(copy, std::ios::binary); o << i.rdbuf(); if (!i || !o) die("can't copy " + mmproj); }
        mtmd_helper_log_set([](ggml_log_level l, const char * s, void *) { if (l >= GGML_LOG_LEVEL_ERROR && l != GGML_LOG_LEVEL_CONT) fputs(s, stderr); }, nullptr);
        eyes = new eye(mmproj, copy, m, threads, ngl > 0, !sums.empty());
        if (!eye_im.empty()) eyes->src.im = std::make_unique<file>(eye_im);
        for (auto & p : files) eyes->src.files[p] = std::make_unique<file>(p);
        const double t1 = now(); n_ctx = std::max(n_ctx, eyes->prepare(texts.back(), said.empty() ? 0 : most));
        printf("part_sweep: the full model looked at %d pictures in %.1f s\n", texts.back().chunks, now() - t1);
        if (!sums.empty()) { eyes->keep_sums(sums); return 0; }
    }
#endif
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_ctx; cp.n_ubatch = n_ctx; cp.n_seq_max = 1; if (base.empty() && px.empty() && TOGETHER > 1) { cp.n_seq_max = TOGETHER; cp.n_ctx = cp.n_batch = cp.n_ubatch = n_ctx * TOGETHER; } else TOGETHER = 1;
    cp.n_threads = cp.n_threads_batch = threads; cp.no_perf = true;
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
#ifdef PICTURES
        if (eyes) for (auto & i : a.items) if (!have.count(i.tensor) && eyes->has(i.tensor)) a.seen.push_back(i);
#endif
        const auto known = [&](const item & i) { return std::any_of(a.seen.begin(), a.seen.end(), [&](const item & e) { return e.tensor == i.tensor; }); };
        for (auto & i : a.items) if (!have.count(i.tensor) && !known(i)) missing.insert(i.tensor);
        a.items.erase(std::remove_if(a.items.begin(), a.items.end(), [&](const item & i) { return !have.count(i.tensor); }), a.items.end());
    }
    arms.erase(std::remove_if(arms.begin(), arms.end(), [](const arm & a) { return a.items.empty() && a.seen.empty(); }), arms.end());
    if (!out.empty()) if (FILE * f = fopen((out + ".missing").c_str(), "w")) { for (auto & n : missing) fprintf(f, "%s\n", n.c_str()); fclose(f); }

    for (auto & t : texts) {
        for (llama_token i : t.ids) if (i < 0 || i >= nv) die(t.name + " holds a word this model doesn't have");
        if (llama_vocab_get_add_bos(vo)) for (int c = 0; c < t.chunks; c++) t.ids[(size_t) c * t.ctx] = llama_vocab_bos(vo);  // as llama-perplexity does
    }
    if (!base.empty()) { save_base(ctx, texts[0], nv, threads, base); return 0; }
#ifdef PICTURES
    if (!said.empty()) { answer_looks(ctx, texts[0], n_ctx, most); if (texts[0].looks.empty()) die("the model answered nothing about any picture"); looks_to(said, texts[0].looks); return 0; }
    // a finished file and its picture reader, against odds that the full pair left
    if (!against.empty()) {
        text & t = texts[0]; size_t n = 0; for (auto & a : eyes->answer) n += a.size();
        t.base.resize(n * nv); FILE * f = fopen(against.c_str(), "rb"); char more;
        if (!f || fread(t.base.data(), 4, t.base.size(), f) != t.base.size() || fread(&more, 1, 1, f)) die(against + " does not hold the odds of these answers in this vocabulary");
        fclose(f); const score r = read_text(ctx, t, n_ctx, nv, threads, false, pk); const double mean = r.sum / r.n;
        FILE * o = fopen(out.c_str(), "ab"); if (!o) die("can't write " + out);
        fprintf(o, "%s\t%s\t%.8g\t%.3g\t%.2f\t%lld\n", as.c_str(), t.name.c_str(), mean, sqrt(std::max(0.0, r.sq / r.n - mean * mean) / std::max<int64_t>(r.n - 1, 1)), 100.0 * r.same / r.n, (long long) r.n);
        if (fclose(o)) die("writing " + out);
        printf("part_sweep: %s on %s: %.6f\n", as.c_str(), t.name.c_str(), mean); return 0;
    }
#endif
    t0 = now();
    for (auto & t : texts) { read_text(ctx, t, n_ctx, nv, threads, true, pk);
        if (!odds.empty()) { FILE * f = fopen(odds.c_str(), "wb"); if (!f || fwrite(t.base.data(), 4, t.base.size(), f) != t.base.size() || fclose(f)) die("writing " + odds + " (disk full?)"); }
        if (out.empty()) std::vector<float>().swap(t.base); }  // 1 GB of odds a text: kept only for tests
    for (auto & t : texts) printf("part_sweep: the full model's own perplexity on %s: %.1f\n", t.name.c_str(), exp(t.loss));
    if (out.empty()) return 0;
    if (pk.mode == picks::WRITE) {
        if (pk.kept.empty()) die("this model has experts, and their picks could not be found: its parts can't be tested alone");
        pk.mode = picks::HOLD;
    }
    printf("part_sweep: expert picks: %s\n", pk.mode == picks::HOLD ? "held as the full model made them" : experts ? "free" : "the model has no experts");
    printf("part_sweep: the full model read %zu texts in %.1f s\n", texts.size(), now() - t0); fflush(stdout);

    FILE * o = fopen(out.c_str(), "ab"), * op = fopen((out + ".pieces").c_str(), "ab"); if (!o || !op) die("can't write " + out);
    auto run = [&](llama_context * c, const std::string & name, int batch, int side) {
        std::string line; double worst = 0;
        for (auto & t : texts) {
            if (done.count(name + "\t" + t.name)) continue;
            const double a = now(); score r = read_text(c, t, batch, nv, threads, false, pk, side);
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
        llama_context_params c2 = cp; c2.n_ctx = n_ctx; c2.n_seq_max = 1; c2.n_batch = c2.n_ubatch = std::max(32, n_ctx / 4);
#ifdef PICTURES
        // some models read a picture in both directions, which takes all of it at once
        if (eyes) for (auto * c : eyes->cut) for (size_t i = 0; i < mtmd_input_chunks_size(c); i++) { auto * x = mtmd_input_chunks_get(c, i); if (mtmd_decode_use_non_causal(eyes->full, x)) c2.n_batch = c2.n_ubatch = std::max<uint32_t>(c2.n_batch, (uint32_t) mtmd_input_chunk_get_n_tokens(x)); }
#endif

        llama_context * x = llama_init_from_model(m, c2); if (!x) die("no second context for --noise");
        printf("part_sweep: (again)%s\n", run(x, "(again)", (int) c2.n_batch, 1).c_str()); fflush(stdout); llama_free(x);
    }
    helper h; shop aside(ref);
    for (auto & a : arms) for (auto & t : texts) if (!done.count(a.name + "\t" + t.name)) { h.todo.push_back(&a); break; }
    if (!cache.empty()) {
        for (auto & p : files) aside.files[p] = std::make_unique<file>(p);   // a plan can take weights from a finished file. Its own: two threads can't read through one
        aside.threads = threads; aside.cache = cache; if (!imatrix.empty()) aside.im = std::make_unique<file>(imatrix);
        h.own = &aside; h.have = &have; h.room_for = own_type ? 0 : hold >= 0 ? (size_t) (hold * 1e9) : free_memory() / 2; h.start();
    }
    // what each weight holds now, if not its full numbers. A weight that the next arm changes too is not put back in between
    std::map<std::string, std::string> holds; places own(src);
    const auto put_back = [&](const arm * next) {
        std::set<std::string> stay; if (next) for (auto & i : next->items) stay.insert(i.tensor);
        for (auto x = holds.begin(); x != holds.end();) if (stay.count(x->first)) ++x; else { if (own_type) for (auto * t : have[x->first]) own.leave(t); else src.move(have[x->first], x->first, ""); x = holds.erase(x); }
    };
    t0 = now(); double idle = 0;
    for (size_t k = 0; k < h.todo.size(); k++) {
        const arm & a = *h.todo[k]; const double s = now();
        put_back(&a);
        if (h.own) idle += h.wait(k);
        for (auto & i : a.items) {
            const auto was = holds.find(i.tensor);
            if (was != holds.end() && was->second == i.from) continue;
            if (own_type) { for (auto * t : have[i.tensor]) { own.leave(t); own.sit(t, i.tensor, i.from, a.items.size() == 1); } holds[i.tensor] = i.from; continue; }
            const auto y = h.own ? h.take(k, i.tensor) : nullptr;
            if (y) for (auto * t : have[i.tensor]) ggml_backend_tensor_set(t, y.get(), 0, ggml_nbytes(t));
            else src.move(have[i.tensor], i.tensor, i.from);
            holds[i.tensor] = i.from;
        }
        if (h.own) h.loaded(k);
#ifdef PICTURES
        if (!a.seen.empty()) eyes->test(a.seen);
#endif
        const double s1 = now(); const std::string l = run(ctx, a.name, n_ctx, TOGETHER); const double s2 = now();
#ifdef PICTURES
        if (!a.seen.empty()) eyes->back();
#endif
        if (h.own) h.finished(k);
        printf("part_sweep: %zu/%zu %s:%s (%.1f s, %.1f of them reading text), about %.0f min left\n", k + 1, h.todo.size(), a.name.c_str(), l.c_str(), now() - s, s2 - s1, (now() - t0) / (k + 1) * (h.todo.size() - k - 1) / 60); fflush(stdout);
    }
    // and at the end the full weights must be back
    put_back(nullptr); drop("");
    { score r = read_text(ctx, texts[0], n_ctx, nv, threads, false, pk); if (fabs(r.sum / r.n) > 1e-5) die("the full weights did not come back: throw this sweep away"); }
    fclose(o); fclose(op); printf("part_sweep: done, %zu arms in %.0f s, %.0f of them waiting for squeezed weights\n", h.todo.size(), now() - t0, idle);
        if (own.as_numbers) printf("part_sweep: %d times a weight was put there as 16-bit numbers, because this device can't multiply its type\n", own.as_numbers);
#ifdef PICTURES
    if (eyes) { mtmd_free(eyes->full); remove(eyes->copy.c_str()); }
#endif
    llama_free(ctx); llama_model_free(m); llama_backend_free();
    return 0;
}
