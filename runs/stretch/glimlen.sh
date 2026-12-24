#!/usr/bin/env bash
# Does our learned rounding make a file worse by leaving every row a little too short? (study 47 in docs/studies.md, the Glimmer part). One A100 with 80 GB.
# Four finished files, and only their blocks' scales are changed (length.py: no new rounding, same types, bytes and speed), so that each row keeps
#   -plain  the length llama-quantize's own rounding keeps       -full  all of its length
#   O11  the 11.5 GB file of study 40, our rounding, before its forward tune     O14  the 14.1 GB file, our rounding
#   B11, B10  the 11.5 and 10.67 GB files of study 46, ordinary rounding: only -full, to see whether length alone is worth anything
# O11 and O14 are scored again as they are, so every comparison is piece by piece on the same card. known-glimmer.json (known.json when it ran) has the earlier scores and
# result-glimmer.json what came out. "Saved" means set aside: none of these files was published.
# Left out: put.py (the upload helper), and the helpers and texts that are elsewhere here: glimagain.py and the texts' sources and checksums in ../glimmer-why, glimask.py in
# ../glimmer-tuned, freshfetch.py in ../fresh-text. Nothing is rounded or tuned here.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/pub"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "GLIMMER LENGTH FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
N=Muse-Glimmer-1.5-30B; REPO=meta-models/$N; REV=4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa; REF=$W/ref-bf16.gguf; IM=$W/pub/work/glimmer-imatrix-big.parked
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; WT_SHA=${WT_SHA:-495e7efa173c3908ce1746efbe7bbb46f32d66e4}
export KLD_CTX=${KLD_CTX:-2048} KLD_CHUNKS=${CH:-32} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1 LLAMA_GUPPI=0
JOBS=$(kc_threads); TEXTS=(wiki-new code-c code-more); PAGE=${PAGE:-MouseWurX/$N-WickTrim-GGUF}
ALL=(O11-plain O11-full O14-plain O14-full B11-full B10-full)
declare -A SRC=([O11]="$PAGE 5260f595ab06f463581d3d24de93d0423a9bd650 work/glimmer-11.5gb-old-text.parked 11499582752 ea38ac5c55b8e1528ab77377f2229554f3b9c8d7b926a34a835cbc061a785748"
  [O14]="$PAGE 5260f595ab06f463581d3d24de93d0423a9bd650 work/glimmer-14.1gb.parked 14099948832 68590f136cb9a42e4ca5c3bb4131b3a7b397e55c98bf6fed46c00e83c682eaa4"
  [B11]="$PAGE fe662caa2c8c2e5c614bef811a32f18b1d568ff3 work/glimmer-11.5gb-plan2-our-matrix.parked 11501093664 12de2f133a58cdc4383577cb9948b19880caef273c8d6fdebb193b9d5eec67d6"
  [B10]="$PAGE 945443001e39f80ecba391f4ac664e1a1769bdd7 work/glimmer-10.7gb-plan2-our-matrix.parked 10673513248 6e0be578418a165ef4e74b94c8df60576cd46daaf2a177e4defcd8b650ed87fc"
  [IM]="$PAGE a9f67c93db30793a466606e037248915ad1839ec work/glimmer-imatrix-big.parked 26818304 d45cf26d406312555c8dce997bba9135a55e616bf5dbeed44fbadfec70071272")
get() { local d=$1; [ "${LOOK:-0}" != 1 ] || { KC_LOOK=1 python3 "$K/freshfetch.py" "$@"; return; }
  kc_download "$d" python3 "$K/freshfetch.py" "$@" >> "$OUT/download-$(basename "$d").txt" 2>&1 || { tail -4 "$OUT/download-$(basename "$d").txt"; return 1; }; }
look() ( LOOK=1; ok=0; t() { "$@" 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || ok=1; }; : > "$OUT/look.txt"
  t get "$W/hf" file "$REPO" "$REV" config.json 0; t get "$W/hf" file "$REPO" "$REV" model.safetensors.index.json 0
  for s in "${!SRC[@]}"; do set -- ${SRC[$s]}; t get "$W/pub" file "$1" "$2" "$3" "$4"; done
  t get "$W/x" commit MouseWurX/WickTrim "$WT_SHA"; t get "$W/x" commit MouseWurX/lamplight "$ENGINE_SHA"; exit $ok )
(cd "$K/texts" && sha256sum -c --quiet SHA256) || fail "the texts are not the ones this kit was built with"
[ "${LOOK_ONLY:-0}" != 1 ] || { look && echo "LOOK OK: every download is there" && exit 0; echo "LOOK FAILED"; exit 1; }
kc_plan tools=440 fetch=240 convert=400 base=200 files=1500
kc_plan_wrap keep=150 ask=240 report=10
say "Glimmer, the length our rounding loses: reference $REPO @ $REV, WickTrim $WT_SHA, Lamplight $ENGINE_SHA"
step "every download, asked for but not fetched"; look > /dev/null || { grep -v "^there" "$OUT/look.txt" | tee -a "$S"; fail "a download is not there (nothing was fetched)"; }

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ $(( $(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9) + $(du -s -BG "$W" | cut -f1 | tr -dc 0-9) )) -ge "${MIN_GB:-270}" ] || fail "under 270 GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
pip install -q -c "$W/pip-keep.txt" numpy "huggingface-hub>=2.4,<3" hf_xet sentencepiece protobuf safetensors "transformers==5.26.0" accelerate tiktoken blobfile >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
fetch() { local d="${W:?}/${1:?}"; [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD; }
fetch wt https://github.com/MouseWurX/WickTrim.git "$WT_SHA" || fail "fetch WickTrim"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$W/wt/src/wicktrim/scripts; L=$W/ll; B=$L/build/bin; [ -s "$P/kld_check.sh" ] || fail "WickTrim's scripts"
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$L/gguf-py:${PYTHONPATH:-}
bash "$P/ll_parse_special.sh" "$L" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
build() { [ -f "$W/built" ] && return 0
  cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$L/build" -j "$JOBS" --target llama-perplexity llama-server ggml-base >"$OUT/build.log" 2>&1 && touch "$W/built"; }
build || { tail -20 "$OUT/build.log"; fail build; }
park() { [ "${DRY:-0}" = 1 ] && { say "DRY: $2 not saved"; return 0; }; local i; for i in 1 2 3; do python3 "$K/put.py" "$PAGE" work "$1" "$2" 2>"$OUT/put.err" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] && return 0; sleep 20; done; tail -2 "$OUT/put.err"; say "NOT SAVED: $2"; return 1; }
[ -f "$W/can-write" ] || { park "$K/length.py" glimmer-length.py.txt && touch "$W/can-write"; } || fail "write to $PAGE"
kc_check_fit

step "the full model"; kc_begin fetch
# shellcheck disable=SC2086
have() { [ -f "$W/$1.ok" ] || { set -- "$1" ${SRC[$1]}; get "$W/pub" file "$2" "$3" "$4" "$5" && echo "$6  $W/pub/$4" | sha256sum -c --quiet && ln -sf "$W/pub/$4" "$F/$1.gguf" && touch "$W/$1.ok"; }; }
for s in IM O11 O14 B11 B10; do have "$s" || fail "download $s"; done
[ -f "$W/hf.ok" ] || { get "$W/hf" brain "$REPO" "$REV" && touch "$W/hf.ok"; } || fail "download the full model"
kc_begin convert
[ -s "$REF" ] || {
  python3 "$P/hf_verify.py" "$REPO" "$REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  python3 "$L/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF" || { tail -5 "$OUT/convert.log"; fail convert; }; }
[ "${DRY:-0}" = 1 ] || rm -rf "${W:?}/hf"
kld() { KLD_BASE="$W/base-$1.kld" bash "$P/kld_check.sh" "$REF" "$K/texts/$1.txt" "$OUT/$1" "$B/llama-perplexity" "${@:2}" >> "$OUT/$1.log" 2>&1; }
kc_begin base; step "the full model's odds on each text"
for t in "${TEXTS[@]}"; do [ -s "$W/base-$t.kld" ] && continue; echo "  $t"; kld "$t" && [ -s "$W/base-$t.kld" ] || { tail -5 "$OUT/$t/base.log" "$OUT/$t.log"; fail "the full model on $t"; }; done
[ "${DRY:-0}" = 1 ] || for t in "${TEXTS[@]}"; do python3 "$K/glimlen.py" ppl "$K/known.json" "$t" "$OUT/$t/base.log" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "not the same test as before, so nothing can be compared"; done
step "the changed files, on the processors, beside the card's work"; for n in "${ALL[@]}"; do rm -f "${F:?}/$n.bad"; done
LIB=$(find "$L/build" -name 'libggml-base.so' | head -1); [ -s "$LIB" ] || fail "no libggml-base.so"
( for n in "${ALL[@]}"; do [ ! -f "$F/$n.wait" ] || continue
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 "$K/length.py" "$REF" "$F/${n%-*}.gguf" "$F/$n.gguf" --to "${n#*-}" --im "$IM" --lib "$LIB" --threads "$(( JOBS > 12 ? 12 : JOBS ))" --report "$OUT/length-$n.json" >> "$OUT/length.log" 2>&1 && touch "$F/$n.wait" || { touch "$F/$n.bad"; break; }; done ) & WR=$!
score() {  # score NAME FILE TEXT...
  local n=$1 f=$2 t; shift 2
  for t in "$@"; do kld "$t" "$n=$f"; grep -q "^$n	" "$OUT/$t/kld.tsv" || { say "$n: no score on $t"; tail -3 "$OUT/$t/kld-$n.log" 2>/dev/null; return 1; }; done
  say "$n: $(for t in "$@"; do echo -n "$t $(awk -v n="$n" -F'\t' '$1 == n { print $2 " +-" $3 }' "$OUT/$t/kld.tsv")  "; done)"; }

ready() { while [ ! -f "$F/$1.wait" ]; do [ ! -f "$F/$1.bad" ] && kill -0 "$WR" 2>/dev/null || { [ -f "$F/$1.wait" ] && break; tail -4 "$OUT/length.log"; return 1; }; sleep 3; i=$(( ${i:-0} + 1 )); [ $(( i % 15 )) != 0 ] || tail -1 "$OUT/length.log"; done; }
kc_begin files; WON=()
for n in O11 O14; do step "$n as it is"; score "$n" "$F/$n.gguf" "${TEXTS[@]}" || fail "$n could not be scored"; done
[ "${DRY:-0}" = 1 ] || python3 "$K/glimlen.py" same "$OUT" "$K/known.json" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "O11 or O14 does not come back at its earlier score"
for n in "${ALL[@]}"; do step "$n"
  [ "$(kc_left)" -gt $(( 260 + $(kc_reserve) )) ] || { say "$n SKIPPED: not enough time left under the cap"; continue; }
  ready "$n" || { say "$n: not written"; continue; }
  grep "^length, to" "$OUT/length.log" | tail -1; python3 "$K/glimlen.py" alike "$F/${n%-*}.gguf" "$F/$n.gguf" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { say "$n: not the same types and size"; continue; }
  score "$n" "$F/$n.gguf" "${TEXTS[@]}" || { say "$n: NOT SCORED"; continue; }
  python3 "$K/glimlen.py" one "$OUT" "$K/known.json" "$n" | tee -a "$S"
done
kill "$WR" 2>/dev/null
grep "^length, to" "$OUT/length.log" >> "$S"
read -r -a WON <<< "$(python3 "$K/glimlen.py" won "$OUT" "$K/known.json")"
kc_begin keep; for n in "${WON[@]}"; do step "$n: save it"; g=$(python3 "$K/glimlen.py" name "$n"); park "$F/$n.gguf" "$g.parked" || say "KEEP THIS POD: $n is only here"; done
kc_begin ask; for n in "${WON[@]}"; do [ "$(kc_left)" -gt 240 ] || { say "$n: questions skipped, no time"; continue; }; step "$n: 10 questions and 4 long replies"; say "$n: $(python3 "$K/glimask.py" "$B/llama-server" "$F/$n.gguf" "$OUT/ask-$n.json" 2>&1 | tail -1)"; done
kc_begin report; python3 "$K/glimlen.py" report "$OUT" "$K/known.json" | tee "$OUT/report.txt"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
cat "$OUT/report.txt" >> "$S"; park "$OUT/result.json" glimmer-length.result.json || say "the scores are in result.json only"
kc_end; say "GLIMMER LENGTH DONE: clearly better after the change: ${WON[*]:-none}. Those are in work/ on the page as .parked files, nothing was published. This pod can go"
