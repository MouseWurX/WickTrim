#!/usr/bin/env bash
# New plans for Glimmer at 10.7, 11.5 and 14.1 GB, with llama.cpp's ordinary rounding (study 46 in docs/studies.md, first half). One A100 with 80 GB, $2.31.
# Unsloth's 11.5 GB file keeps its token table and output layer 0.53 GB smaller than ours did and spends that on the layers. Six files on the three fresh texts:
#   N-11               the plan of study 40 again: the same test?
#   O-11               the same layers with the small token table (Q3_K) and output layer (IQ3_S): what those cost alone
#   E-10, E-11, E-14   new plans, with the bytes saved there spent on the layers. ../glimmer-tuned/glimplan.py makes them
#   U-11               Unsloth's types for the layers, with our importance matrix
# known.json (here known-plans.json) has the forecast for each file and the rivals' scores. result-plans.json has what came out, forecasts beside it.
# A new plan that drifts less than every rival of its size on the average of the three texts is saved, asked 10 questions and timed.
# Left out: our learned rounding and the forward tune. The upload helper (put.py) and the texts are not here. Texts, sources and checksums: ../glimmer-why. The plan check is
# glimagain.py there, glimask.py and hintext.py are in ../glimmer-tuned, and freshfetch.py is in ../fresh-text (this run's copy also waited out "too many requests" and fetched
# wikitext-2's train part for the importance matrix).
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/pub"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "GLIMMER PLANS FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
N=Muse-Glimmer-1.5-30B; REPO=meta-models/$N; REV=4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa; REF=$W/ref-bf16.gguf; IM=$W/imatrix.gguf; PLANS=${PLANS:-$K/plans}
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; WT_SHA=${WT_SHA:-495e7efa173c3908ce1746efbe7bbb46f32d66e4}; TEXT_SHA=${TEXT_SHA:-2fac0c3c803a8dd91f8d777cdfebe03104600ad1}
export KLD_CTX=${KLD_CTX:-2048} KLD_CHUNKS=${CH:-32} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1 LLAMA_GUPPI=0
JOBS=$(kc_threads); TEXTS=(wiki-new code-c code-more); PAGE=${PAGE:-MouseWurX/$N-WickTrim-GGUF}
X="Xylolabs/$N-GGUF 1e119f343ecb771b26efdd376b0042cd8d99f3ed $N"; ALL=(N-11 O-11 E-11 E-10 E-14 U-11)
declare -A STK=([E-14]="$X-Q3_K_M.gguf 13680262464" [E-11]="$X-IQ3_XXS.gguf 11142329664" [E-10]="$X-IQ3_XXS.gguf 11142329664")  # the ordinary type nearest in size, for the speed
[ -z "${ANY_FILE:-}" ] || for s in "${!STK[@]}"; do STK[$s]=$ANY_FILE; done  # a dry run
sname() { [ "${ANY_FILE:-}" ] && { echo S-small; return; }; echo "S-$(sed 's/.*30B-\(.*\)\.gguf.*/\1/' <<< "${STK[$1]}")"; }
get() { local d=$1; [ "${LOOK:-0}" != 1 ] || { KC_LOOK=1 python3 "$K/freshfetch.py" "$@"; return; }
  kc_download "$d" python3 "$K/freshfetch.py" "$@" >> "$OUT/download-$(basename "$d").txt" 2>&1 || { tail -4 "$OUT/download-$(basename "$d").txt"; return 1; }; }
look() ( LOOK=1; ok=0; t() { "$@" 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || ok=1; }; : > "$OUT/look.txt"
  t get "$W/hf" file "$REPO" "$REV" config.json 0; t get "$W/hf" file "$REPO" "$REV" model.safetensors.index.json 0; t get "$W/wiki" wiki
  # shellcheck disable=SC2086
  for s in E-14 E-11; do t get "$W/pub" file ${STK[$s]}; done
  t get "$W/x" commit MouseWurX/WickTrim "$WT_SHA"; t get "$W/x" commit MouseWurX/lamplight "$ENGINE_SHA"; t get "$W/x" commit MouseWurX/Bob "$TEXT_SHA"; exit $ok )
(cd "$K/texts" && sha256sum -c --quiet SHA256) || fail "the texts are not the ones this kit was built with"
[ "${LOOK_ONLY:-0}" != 1 ] || { look && echo "LOOK OK: every download is there" && exit 0; echo "LOOK FAILED"; exit 1; }
kc_plan tools=400 fetch=90 convert=200 imatrix=430 base=390 first=540 plans=1800
kc_plan_wrap keep=200 ask=270 speed=420 report=10
say "Glimmer, better plans with ordinary rounding: reference $REPO @ $REV, WickTrim $WT_SHA, Lamplight $ENGINE_SHA"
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
fetch bobtext https://github.com/MouseWurX/Bob.git "$TEXT_SHA" || fail "fetch Bob's source for the importance matrix's text"
P=$W/wt/src/wicktrim/scripts; L=$W/ll; B=$L/build/bin; [ -s "$P/quant_many.py" ] || fail "WickTrim's scripts"
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$L/gguf-py:${PYTHONPATH:-}
bash "$P/ll_parse_special.sh" "$L" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
build() { [ -f "$W/built" ] && return 0
  cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$L/build" -j "$JOBS" --target llama-perplexity llama-imatrix llama-quantize llama-server llama-bench >"$OUT/build.log" 2>&1 && touch "$W/built"; }
build || { tail -20 "$OUT/build.log"; fail build; }
kc_quant_trial "$B/llama-quantize" "$L/gguf-py" IQ3_XXS || fail "could not time llama-quantize"
park() { [ "${DRY:-0}" = 1 ] && { say "DRY: $2 not saved"; return 0; }; local i; for i in 1 2 3; do python3 "$K/put.py" "$PAGE" work "$1" "$2" 2>"$OUT/put.err" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] && return 0; sleep 20; done; tail -2 "$OUT/put.err"; say "NOT SAVED: $2"; return 1; }
[ -f "$W/can-write" ] || { park "$PLANS/E-11.lines" glimmer-11.5gb-plan2.plan.txt && touch "$W/can-write"; } || fail "write to $PAGE"
kc_check_fit

step "the full model"; kc_begin fetch
get "$W/wiki" wiki || fail "download wikitext-2"
[ -f "$W/hf.ok" ] || { get "$W/hf" brain "$REPO" "$REV" && touch "$W/hf.ok"; } || fail "download the full model"
kc_begin convert
[ -s "$REF" ] || {
  python3 "$P/hf_verify.py" "$REPO" "$REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  python3 "$L/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF" || { tail -5 "$OUT/convert.log"; fail convert; }; }
kc_begin imatrix; step "importance matrix, on the text our finished file used"
[ -s "$W/hin.txt" ] || python3 "$K/hintext.py" "$W/wiki/wiki-train.txt" "$W/bobtext/app" "$W/hin.txt" | tee -a "$S"; [ -s "$W/hin.txt" ] || fail text
[ -s "$IM" ] || { "$B/llama-imatrix" -m "$REF" -f "$W/hin.txt" -c "$KLD_CTX" --chunks "${IM_CHUNKS:-64}" -ngl 99 -o "$IM.part" --output-format gguf > "$OUT/imatrix.log" 2>&1 && mv -f "$IM.part" "$IM"; } || { tail -5 "$OUT/imatrix.log"; fail imatrix; }
[ "${DRY:-0}" = 1 ] || { python3 "$K/glimplan.py" ppl "$K/known.json" imatrix "$OUT/imatrix.log" | tee -a "$S"; park "$IM" glimmer-imatrix.parked || say "the importance matrix is only on this pod"; }
[ "${DRY:-0}" = 1 ] || rm -rf "${W:?}/hf"
kld() { KLD_BASE="$W/base-$1.kld" bash "$P/kld_check.sh" "$REF" "$K/texts/$1.txt" "$OUT/$1" "$B/llama-perplexity" "${@:2}" >> "$OUT/$1.log" 2>&1; }
step "six files, on the processors, beside the card's work"
( M=(); for n in "${ALL[@]}"; do M+=(--file "$n=$PLANS/$n.lines"); [ ! -f "$F/$n.wait" ] || continue
    read -r e o <<< "$(python3 "$K/glimplan.py" ends "$K/known.json" "$n")"
    python3 "$P/quant_many.py" "$REF" "$IM" "$F" "$B/llama-quantize" "$KC_QUANT_THREADS" --extra "token-embedding-type=$e" "output-tensor-type=$o" "${M[@]}" >> "$OUT/quant_many.log" 2>&1 && touch "$F/$n.wait" || { touch "$F/$n.bad"; exit 1; }; done ) & WR=$!
# shellcheck disable=SC2086
pull() { [ -s "$F/$1.gguf" ] || { get "$W/pub" file $2 && ln -sf "$W/pub/$(cut -d' ' -f3 <<< "$2")" "$F/$1.gguf"; }; }
kc_begin base; step "the full model's odds on each text"
for t in "${TEXTS[@]}"; do [ -s "$W/base-$t.kld" ] && continue; echo "  $t"; kld "$t" && [ -s "$W/base-$t.kld" ] || { tail -5 "$OUT/$t/base.log" "$OUT/$t.log"; fail "the full model on $t"; }; done
[ "${DRY:-0}" = 1 ] || for t in "${TEXTS[@]}"; do python3 "$K/glimplan.py" ppl "$K/known.json" "$t" "$OUT/$t/base.log" | tee -a "$S"; done
score() {  # score NAME FILE TEXT...
  local n=$1 f=$2 t; shift 2
  for t in "$@"; do kld "$t" "$n=$f"; grep -q "^$n	" "$OUT/$t/kld.tsv" || { say "$n: no score on $t"; tail -3 "$OUT/$t/kld-$n.log" 2>/dev/null; return 1; }; done
  say "$n: $(for t in "$@"; do echo -n "$t $(awk -v n="$n" -F'\t' '$1 == n { print $2 " +-" $3 }' "$OUT/$t/kld.tsv")  "; done)"; }

types() { python3 "$K/glimagain.py" check "$PLANS/$1.lines" "$2" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ]; }
ready() { while [ ! -f "$F/$1.wait" ]; do [ ! -f "$F/$1.bad" ] && kill -0 "$WR" 2>/dev/null || { [ -f "$F/$1.wait" ] && break; tail -4 "$OUT/quant_many.log"; return 1; }; sleep 3; done; }
kc_begin first; step "the plan as it was: the same test?"
ready N-11 && types N-11 "$F/N-11.gguf" && score N-11 "$F/N-11.gguf" "${TEXTS[@]}" || fail "the plan as it was"
[ "${DRY:-0}" = 1 ] || { python3 "$K/glimplan.py" same "$OUT" "$K/known.json" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ]; } || fail "not the same test as before, so nothing can be compared"
kc_begin plans; WON=()
for n in "${ALL[@]:1}"; do step "$n"
  [ "$(kc_left)" -gt $(( 420 + $(kc_reserve) )) ] || { say "$n SKIPPED: not enough time left under the cap"; continue; }
  ready "$n" || { say "$n: not written"; continue; }
  types "$n" "$F/$n.gguf" && score "$n" "$F/$n.gguf" "${TEXTS[@]}" || { say "$n: NOT SCORED"; continue; }
  python3 "$K/glimplan.py" one "$OUT" "$K/known.json" "$n" | tee -a "$S"; [ "${PIPESTATUS[0]}" != 0 ] || WON+=("$n")
done
kill "$WR" 2>/dev/null
kc_begin keep; for n in "${WON[@]}"; do step "$n: save it"; g=$(python3 "$K/glimplan.py" name "$n"); park "$F/$n.gguf" "$g.parked" || say "KEEP THIS POD: $n is only here"; done
kc_begin ask; for n in "${WON[@]}"; do [ "$(kc_left)" -gt 240 ] || { say "$n: questions skipped, no time"; continue; }; step "$n: 10 questions and 4 long replies"; say "$n: $(python3 "$K/glimask.py" "$B/llama-server" "$F/$n.gguf" "$OUT/ask-$n.json" 2>&1 | tail -1)"; done
kc_begin speed
bench() { "$B/llama-bench" -m "$(readlink -f "$F/$1.gguf")" -p 512 -n 128 -ngl "${NGL:-99}" -fa 1 -r 3 -o csv > "$W/bench.csv" 2>"$OUT/bench.err" && mv -f "$W/bench.csv" "$OUT/$2" || { say "$1: llama-bench failed"; return 1; }; }
T=(); for n in "${WON[@]}"; do [ "$(kc_left)" -gt 300 ] || break; k=$(sname "$n"); T+=("$n"); echo "$k" > "$OUT/stock-$n.txt"; [[ " ${T[*]} " == *" $k "* ]] || { pull "$k" "${STK[$n]}" && T+=("$k") || say "$k: not downloaded"; }; done
[ ${#T[@]} = 0 ] || { step "write speed in turns with the ordinary type nearest in size"; for i in 1 2 3; do for x in "${T[@]}"; do [ "$(kc_left)" -gt 120 ] && bench "$x" "speed$i-$x.csv" || break 2; done; T=("${T[@]:1}" "${T[0]}"); done; }
kc_begin report; python3 "$K/glimplan.py" report "$OUT" "$K/known.json" | tee "$OUT/report.txt"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
cat "$OUT/report.txt" >> "$S"; park "$OUT/result.json" glimmer-plan2.result.json || say "the scores are in result.json only"
kc_end; say "GLIMMER PLANS DONE: beat every rival of its size on average: ${WON[*]:-none}. Those are in work/ on the page as .parked files, nothing was published. This pod can go"
