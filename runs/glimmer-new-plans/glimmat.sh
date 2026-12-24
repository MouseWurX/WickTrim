#!/usr/bin/env bash
# The plans of glimplan.sh with better importance matrices, and llama.cpp's ordinary rounding (study 46 in docs/studies.md, second half). One A100 with 80 GB.
# This run made the first 10.7 and 11.5 GB files with these plans, B-10 and B-11. They were replaced the same day by the ones of ../glimmer-two. In glimplan.sh Unsloth's own types with our matrix drifted 21% more than Unsloth's file.
# Our matrix had read 131,000 tokens and left out the output layer. Theirs read 819,000 and has it.
#   V-10, V-11, V-14   our plans with Unsloth's public matrix (Apache-2.0)
#   B-10, B-11, B-14   our plans with a bigger one of our own: 393,000 tokens of wikitext-2 train, Bob's source and code in 14 languages (round-coder.txt), output layer included
# The plans are E-10, E-11 and E-14 in plans/; this run read them under its own names. known.json (here known-matrix.json) has the forecasts and the rivals' scores,
# and result-matrix.json what came out. A file that drifts less than all of its rivals on average is saved, asked 10 questions and timed.
# Left out: our learned rounding and the forward tune. The upload helper (put.py) and the texts are not here. Texts, sources and checksums: ../glimmer-why. The plan check is
# glimagain.py there, glimask.py and hintext.py are in ../glimmer-tuned, and freshfetch.py is in ../fresh-text (this run's copy also waited out "too many requests" and fetched
# wikitext-2's train part for the importance matrix).
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/pub"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "GLIMMER MATRIX FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
N=Muse-Glimmer-1.5-30B; REPO=meta-models/$N; REV=4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa; REF=$W/ref-bf16.gguf; VIM=$W/pub/imatrix_unsloth.gguf_file; BIM=$W/imatrix-big.gguf; PLANS=${PLANS:-$K/plans}
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; WT_SHA=${WT_SHA:-495e7efa173c3908ce1746efbe7bbb46f32d66e4}; TEXT_SHA=${TEXT_SHA:-2fac0c3c803a8dd91f8d777cdfebe03104600ad1}
export KLD_CTX=${KLD_CTX:-2048} KLD_CHUNKS=${CH:-32} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1 LLAMA_GUPPI=0
JOBS=$(kc_threads); TEXTS=(wiki-new code-c code-more); PAGE=${PAGE:-MouseWurX/$N-WickTrim-GGUF}
X="Xylolabs/$N-GGUF 1e119f343ecb771b26efdd376b0042cd8d99f3ed $N"; ALL=(V-11 V-10 V-14 B-11 B-10 B-14)
UNS=(unsloth/$N-GGUF 3fd47b689ebdc2e160b537717cae869a85e1811a imatrix_unsloth.gguf_file 13422912)
declare -A STK=([14]="$X-Q3_K_M.gguf 13680262464" [11]="$X-IQ3_XXS.gguf 11142329664" [10]="$X-IQ3_XXS.gguf 11142329664")  # the ordinary type nearest in size, for the speed
[ -z "${ANY_FILE:-}" ] || for s in "${!STK[@]}"; do STK[$s]=$ANY_FILE; done  # a dry run
sname() { [ "${ANY_FILE:-}" ] && { echo S-small; return; }; echo "S-$(sed 's/.*30B-\(.*\)\.gguf.*/\1/' <<< "${STK[${1#*-}]}")"; }
get() { local d=$1; [ "${LOOK:-0}" != 1 ] || { KC_LOOK=1 python3 "$K/freshfetch.py" "$@"; return; }
  kc_download "$d" python3 "$K/freshfetch.py" "$@" >> "$OUT/download-$(basename "$d").txt" 2>&1 || { tail -4 "$OUT/download-$(basename "$d").txt"; return 1; }; }
look() ( LOOK=1; ok=0; t() { "$@" 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || ok=1; }; : > "$OUT/look.txt"
  t get "$W/hf" file "$REPO" "$REV" config.json 0; t get "$W/hf" file "$REPO" "$REV" model.safetensors.index.json 0; t get "$W/wiki" wiki
  # shellcheck disable=SC2086
  for s in 14 11; do t get "$W/pub" file ${STK[$s]}; done; t get "$W/pub" file "${UNS[@]}"
  t get "$W/x" commit MouseWurX/WickTrim "$WT_SHA"; t get "$W/x" commit MouseWurX/lamplight "$ENGINE_SHA"; t get "$W/x" commit MouseWurX/Bob "$TEXT_SHA"; exit $ok )
(cd "$K/texts" && sha256sum -c --quiet SHA256) || fail "the texts are not the ones this kit was built with"
[ "${LOOK_ONLY:-0}" != 1 ] || { look && echo "LOOK OK: every download is there" && exit 0; echo "LOOK FAILED"; exit 1; }
kc_plan tools=440 fetch=90 convert=400 base=200 imatrix=1800 plans=2000
kc_plan_wrap keep=150 ask=240 speed=480 report=10
say "Glimmer, the importance matrix, with ordinary rounding: reference $REPO @ $REV, WickTrim $WT_SHA, Lamplight $ENGINE_SHA"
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
[ -f "$W/can-write" ] || { park "$PLANS/V-10.lines" glimmer-10.7gb-plan2.plan.txt && touch "$W/can-write"; } || fail "write to $PAGE"
kc_check_fit

step "the full model"; kc_begin fetch
get "$W/wiki" wiki || fail "download wikitext-2"
[ -f "$W/hf.ok" ] || { get "$W/hf" brain "$REPO" "$REV" && touch "$W/hf.ok"; } || fail "download the full model"
kc_begin convert
[ -s "$REF" ] || {
  python3 "$P/hf_verify.py" "$REPO" "$REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  python3 "$L/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF" || { tail -5 "$OUT/convert.log"; fail convert; }; }
[ -z "${DRY_IM:-}" ] || VIM=$DRY_IM  # a dry run on another model
[ -s "$VIM" ] || get "$W/pub" file "${UNS[@]}" || fail "Unsloth's matrix"
[ -s "$W/hin.txt" ] || python3 "$K/hintext.py" "$W/wiki/wiki-train.txt" "$W/bobtext/app" "$W/hin.txt" | tee -a "$S"; [ -s "$W/hin.txt" ] || fail text
[ -s "$W/big.txt" ] || cat "$K/texts/round-coder.txt" "$W/hin.txt" > "$W/big.txt"
[ "${DRY:-0}" = 1 ] || rm -rf "${W:?}/hf"
kld() { KLD_BASE="$W/base-$1.kld" bash "$P/kld_check.sh" "$REF" "$K/texts/$1.txt" "$OUT/$1" "$B/llama-perplexity" "${@:2}" >> "$OUT/$1.log" 2>&1; }
# shellcheck disable=SC2086
pull() { [ -s "$F/$1.gguf" ] || { get "$W/pub" file $2 && ln -sf "$W/pub/$(cut -d' ' -f3 <<< "$2")" "$F/$1.gguf"; }; }
kc_begin base; step "the full model's odds on each text"
for t in "${TEXTS[@]}"; do [ -s "$W/base-$t.kld" ] && continue; echo "  $t"; kld "$t" && [ -s "$W/base-$t.kld" ] || { tail -5 "$OUT/$t/base.log" "$OUT/$t.log"; fail "the full model on $t"; }; done
[ "${DRY:-0}" = 1 ] || for t in "${TEXTS[@]}"; do python3 "$K/glimmat.py" ppl "$K/known.json" "$t" "$OUT/$t/base.log" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "not the same test as before, so nothing can be compared"; done
step "the files with Unsloth's matrix, on the processors, beside the card's work"; [ ! -f "$W/big.bad" ] || mv -f "$W/big.bad" "$W/big.bad.old"; for n in "${ALL[@]}"; do rm -f "${F:?}/$n.bad"; done
( for v in V B; do M=(); IM=$VIM; [ $v = V ] || { IM=$BIM; while [ ! -s "$BIM" ]; do [ ! -f "$W/big.bad" ] || exit 1; sleep 5; done; }
    for n in "${ALL[@]}"; do [ "${n%-*}" = $v ] || continue; M+=(--file "$n=$PLANS/$n.lines"); [ ! -f "$F/$n.wait" ] || continue
      read -r e o <<< "$(python3 "$K/glimmat.py" ends "$K/known.json" "$n")"
      python3 "$P/quant_many.py" "$REF" "$IM" "$F" "$B/llama-quantize" "$KC_QUANT_THREADS" --extra "token-embedding-type=$e" "output-tensor-type=$o" "${M[@]}" >> "$OUT/quant_many.log" 2>&1 && touch "$F/$n.wait" || { touch "$F/$n.bad"; break; }; done; done ) & WR=$!
kc_begin imatrix; step "our bigger importance matrix, output layer included"
[ -s "$BIM" ] || { "$B/llama-imatrix" -m "$REF" -f "$W/big.txt" -c "${IM_CTX:-4096}" -b 4096 -ub 2048 --chunks "${IM_CHUNKS:-96}" -ngl 99 --process-output -o "$BIM.part" --output-format gguf > "$OUT/imatrix.log" 2>&1 && mv -f "$BIM.part" "$BIM"; } || { tail -5 "$OUT/imatrix.log"; say "NO BIGGER MATRIX OF OUR OWN: only Unsloth's is tested"; touch "$W/big.bad"; }
[ ! -s "$BIM" ] || park "$BIM" glimmer-imatrix-big.parked || say "our bigger matrix is only on this pod"
score() {  # score NAME FILE TEXT...
  local n=$1 f=$2 t; shift 2
  for t in "$@"; do kld "$t" "$n=$f"; grep -q "^$n	" "$OUT/$t/kld.tsv" || { say "$n: no score on $t"; tail -3 "$OUT/$t/kld-$n.log" 2>/dev/null; return 1; }; done
  say "$n: $(for t in "$@"; do echo -n "$t $(awk -v n="$n" -F'\t' '$1 == n { print $2 " +-" $3 }' "$OUT/$t/kld.tsv")  "; done)"; }

types() { python3 "$K/glimagain.py" check "$PLANS/$1.lines" "$2" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ]; }
ready() { while [ ! -f "$F/$1.wait" ]; do [ ! -f "$F/$1.bad" ] && kill -0 "$WR" 2>/dev/null || { [ -f "$F/$1.wait" ] && break; tail -4 "$OUT/quant_many.log"; return 1; }; sleep 3; done; }
kc_begin plans; WON=()
for n in "${ALL[@]}"; do step "$n"
  [ "$(kc_left)" -gt $(( 420 + $(kc_reserve) )) ] || { say "$n SKIPPED: not enough time left under the cap"; continue; }
  ready "$n" || { say "$n: not written"; continue; }
  types "$n" "$F/$n.gguf" && score "$n" "$F/$n.gguf" "${TEXTS[@]}" || { say "$n: NOT SCORED"; continue; }
  python3 "$K/glimmat.py" one "$OUT" "$K/known.json" "$n" | tee -a "$S"; [ "${PIPESTATUS[0]}" != 0 ] || WON+=("$n")
done
kill "$WR" 2>/dev/null
kc_begin keep; for n in "${WON[@]}"; do step "$n: save it"; g=$(python3 "$K/glimmat.py" name "$n"); park "$F/$n.gguf" "$g.parked" || say "KEEP THIS POD: $n is only here"; done
kc_begin ask; for n in "${WON[@]}"; do [ "$(kc_left)" -gt 240 ] || { say "$n: questions skipped, no time"; continue; }; step "$n: 10 questions and 4 long replies"; say "$n: $(python3 "$K/glimask.py" "$B/llama-server" "$F/$n.gguf" "$OUT/ask-$n.json" 2>&1 | tail -1)"; done
kc_begin speed
bench() { "$B/llama-bench" -m "$(readlink -f "$F/$1.gguf")" -p 512 -n 128 -ngl "${NGL:-99}" -fa 1 -r 3 -o csv > "$W/bench.csv" 2>"$OUT/bench.err" && mv -f "$W/bench.csv" "$OUT/$2" || { say "$1: llama-bench failed"; return 1; }; }
T=(); for n in "${WON[@]}"; do [ "$(kc_left)" -gt 300 ] || break; k=$(sname "$n"); T+=("$n"); echo "$k" > "$OUT/stock-$n.txt"; [[ " ${T[*]} " == *" $k "* ]] || { pull "$k" "${STK[${n#*-}]}" && T+=("$k") || say "$k: not downloaded"; }; done
[ ${#T[@]} = 0 ] || { step "write speed in turns with the ordinary type nearest in size"; for i in 1 2 3; do for x in "${T[@]}"; do [ "$(kc_left)" -gt 120 ] && bench "$x" "speed$i-$x.csv" || break 2; done; T=("${T[@]:1}" "${T[0]}"); done; }
kc_begin report; python3 "$K/glimmat.py" report "$OUT" "$K/known.json" | tee "$OUT/report.txt"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
cat "$OUT/report.txt" >> "$S"; park "$OUT/result.json" glimmer-matrix.result.json || say "the scores are in result.json only"
kc_end; say "GLIMMER MATRIX DONE: beat every rival of its size on average: ${WON[*]:-none}. Those are in work/ on the page as .parked files, nothing was published. This pod can go"
