#!/usr/bin/env bash
# What each part of NemoChonk outside its experts costs at each type (parts.json; used by study 37). One A100 with 80 GB. It makes numbers, not a model file.
#   yardstick    the release with all of those parts at Mistral's own full size (BF16). The experts stay as Mistral ships them
#   test files   one part at one type, all else full; thirds of the mixing attention; everything together at three types
# Time ran out: six of the 28 test files were not scored (the back third, the routers, everything together), nor were the parts inside our 2-bit file.
# Not measured: how layers differ inside a part, our own rounding on these parts, and speed.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/flags"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "NEMO REST FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
REPO=${REPO:-ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF}; REV=${REV:-f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b}
FILE=${FILE:-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}; BYTES=${BYTES:-53382640032}; SRC=mistralai/NemoChonk-Nano-95B-A7B-Preview; SRC_REV=001e8a39c5a0559a4da5683056bcc5547f0a2a18
TWO_REPO=${TWO_REPO:-MouseWurX/NemoChonk-Nano-95B-A7B-Preview-WickTrim-work}; TWO=${TWO:-NemoChonk-Nano-95B-A7B-Preview-WICK-2-R-IQ2_XXS.gguf}
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; WT_SHA=${WT_SHA:-9a9548f21ce7e7c73c7c5aa61f6e8e1d112b4938}
export KLD_CHUNKS=${KLD_CHUNKS:-16} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1 LLAMA_GUPPI=0
JOBS=$(kc_threads); REF=$W/brain/$FILE; NP=$K/nemorest.py; read -ra LEVELS <<< "${LEVELS:-Q6_K Q5_K IQ4_XS IQ3_XXS}"; P1=m-00001-of-00002.gguf; P2=m-00002-of-00002.gguf
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
get() {  # get DIR WHAT ...: nemofetch.py through kc_download; with LOOK=1 it only asks whether the file is there
  local d=$1; [ "${LOOK:-0}" != 1 ] || { KC_LOOK=1 python3 "$K/nemofetch.py" "$@"; return; }
  kc_download "$d" python3 "$K/nemofetch.py" "$@" >> "$OUT/download.txt" 2>&1 || { tail -4 "$OUT/download.txt"; return 1; }; }
rest() { local a=(--repo "$SRC" --rev "$SRC_REV"); [ -z "${REST_FROM:-}" ] || a=(--from "$REST_FROM"); python3 "$K/restsrc.py" "$REF" "$F/rest.gguf" "${a[@]}"; }  # REST_FROM: dry runs
look() (  # every download of this kit, through the same calls, asking only whether the file is there: seconds, no card time
  LOOK=1; ok=0; t() { "$@" 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || ok=1; }; : > "$OUT/look.txt"
  t get "$W/wiki" wiki; t get "$W/brain" file "$REPO" "$REV" "$FILE" "$BYTES"
  for x in params.json consolidated.safetensors.index.json; do t get "$W/x" file "$SRC" "$SRC_REV" "$x" 0; done
  t get "$W/x" commit MouseWurX/Bob "$BOB_SHA"; t get "$W/x" commit MouseWurX/lamplight "$ENGINE_SHA"; t get "$W/x" commit MouseWurX/WickTrim "$WT_SHA"
  get "$W/two" file "$TWO_REPO" main "$TWO" 0 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || echo "(our 2-bit file is not there yet: that part is skipped)" | tee -a "$OUT/look.txt"
  exit $ok )
[ "${LOOK_ONLY:-0}" != 1 ] || { look && echo "LOOK OK: every download is there" && exit 0; echo "LOOK FAILED"; exit 1; }
# seconds, from the A100 runs of Dec 22; a score is 42 s, a test file 5 GB
kc_plan tools=560 trial=60 fetch=520 base=190 imatrix=150 levels=600 arms=2700; kc_plan_extra two=600; kc_plan_wrap report=30
say "NemoChonk outside its experts: $REPO/$FILE @ $REV, scripts WickTrim $WT_SHA, Lamplight $ENGINE_SHA"
step "every download, asked for but not fetched"; look > /dev/null || { grep -v "^there" "$OUT/look.txt" | tee -a "$S"; fail "a download is not there (nothing was fetched)"; }

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ $(( $(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9) + $(du -s -BG "$W" | cut -f1 | tr -dc 0-9) )) -ge "${MIN_GB:-300}" ] || fail "under 300 GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
pip install -q numpy "huggingface-hub>=2.4,<3" hf_xet >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
fetch() {  # fetch NAME URL SHA: a shallow checkout at $W/NAME
  local d="${W:?}/${1:?}"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD
}
fetch bob https://github.com/MouseWurX/Bob.git "$BOB_SHA" || fail "fetch Bob"
fetch wt https://github.com/MouseWurX/WickTrim.git "$WT_SHA" || fail "fetch WickTrim"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$W/wt/src/wicktrim/scripts; U=$W/ll; B=$U/build/bin; [ -s "$P/gguf_mix.py" ] || fail "WickTrim's scripts"
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$U/gguf-py:${PYTHONPATH:-}
build() {
  [ -f "$W/built" ] && return 0
  cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$U/build" -j "$JOBS" --target llama-quantize llama-perplexity llama-imatrix >"$OUT/build.log" 2>&1 && touch "$W/built"
}
build || { tail -20 "$OUT/build.log"; fail build; }
kc_begin trial; kc_quant_trial "$B/llama-quantize" "$U/gguf-py" IQ4_XS || fail "could not time llama-quantize"
kc_measure levels $(( $(kc_quant_secs 20000000000) + 90 )); kc_check_fit

step downloads; kc_begin fetch; mkdir -p "$W/brain" "$W/wiki"
get "$W/wiki" wiki || fail "download wikitext-2"
[ -f "$W/flags/brain" ] || { get "$W/brain" file "$REPO" "$REV" "$FILE" "$BYTES" && touch "$W/flags/brain"; } || fail "download the brain"
[ -s "$F/rest.gguf" ] || rest > "$OUT/rest.log" 2>&1 || { tail -3 "$OUT/rest.log"; fail "Mistral's full-size parts"; }
tee -a "$S" < "$OUT/rest.log"
[ -f "$W/flags/split" ] || { python3 "$NP" split "$REF" "$W/now" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] && touch "$W/flags/split"; } || fail "split the release"
python3 "$NP" arms "$REF" "$OUT/arms.tsv" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the list of test files"
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
EVERY='^(output|token_embd)\.weight$|\.(attn_(q|k|v|output|gate)|ffn_(up|down)(_shexp)?|ffn_latent_(up|down)|ssm_(alpha|beta)|indexer\.(attn_k|attn_q_b|proj))\.weight$'
mix() {  # mix DIR BASE EXPERTS --take ...: a new first part beside the experts' file
  mkdir -p "$1" && python3 "$P/gguf_mix.py" "$2/$P1" "$1/$P1" "${@:4}" >> "$OUT/mix.log" 2>&1 && ln -sf "$3/$P2" "$1/$P2" || { tail -3 "$OUT/mix.log"; return 1; }; }
FULL=$W/full; [ -s "$FULL/$P2" ] || mix "$FULL" "$W/now" "$W/now" --take "$F/rest.gguf=$EVERY" || fail "the yardstick"

kld() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$FULL/$P1" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
score() {  # score NAME DIR
  kld "$W/wiki/wiki-test.txt" kld "$1=$2/$P1"; kld "$W/code.txt" kld-code "$1=$2/$P1"; local t
  for t in kld kld-code; do grep -q "^$1	" "$OUT/$t/kld.tsv" || { say "$1: no score ($t.log)"; tail -3 "$OUT/$t/kld-$1.log" 2>/dev/null; return 1; }; done
  echo "$1 ${3:-}: wiki $(awk -v n="$1" '$1 == n { print $2 }' "$OUT/kld/kld.tsv"), code $(awk -v n="$1" '$1 == n { print $2 }' "$OUT/kld-code/kld.tsv")" | tee -a "$S"
}
step "the yardstick's odds on both texts, and the release against it"; kc_begin base
kld "$W/wiki/wiki-test.txt" kld && kld "$W/code.txt" kld-code || { tail -5 "$OUT/kld/base.log" "$OUT/kld-code/base.log"; fail "the yardstick in Lamplight"; }
score NOW "$W/now" "as shipped" || fail "score the release"

step "importance matrix, half wikitext-2 train, half Bob's source"; kc_begin imatrix
[ -s "$W/text.txt" ] || python3 "$K/regtext.py" "$W/wiki/wiki-train.txt" "$W/bob/app" "$W/text.txt" | tee -a "$S"; [ -s "$W/text.txt" ] || fail text
[ -s "$W/im.gguf" ] || { "$B/llama-imatrix" -m "$FULL/$P1" -f "$W/text.txt" -o "$W/im.part.gguf" --process-output --chunks "${IMCH:-256}" -c 512 -b 2048 -ngl 99 > "$OUT/imatrix.log" 2>&1 && mv -f "$W/im.part.gguf" "$W/im.gguf"; } || { tail -5 "$OUT/imatrix.log"; fail imatrix; }
step "those parts at ${LEVELS[*]}"; kc_begin levels
for T in "${LEVELS[@]}"; do [ -s "$F/$T.gguf" ] && continue
  python3 "$NP" types "$F/rest.gguf" "$T" "$OUT/types-$T.txt" && "$B/llama-quantize" --allow-requantize --imatrix "$W/im.gguf" --tensor-type-file "$OUT/types-$T.txt" "$F/rest.gguf" "$F/$T.part" Q8_0 "$KC_QUANT_THREADS" > "$OUT/quant-$T.log" 2>&1 &&
    python3 "$NP" level "$F/$T.part" "$T" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] && [ -s "$F/$T.part" ] && mv -f "$F/$T.part" "$F/$T.gguf" || { tail -5 "$OUT/quant-$T.log"; fail "write $T"; }
done
for T in Q8_0 Q4_0; do [ -s "$F/router-$T.gguf" ] || python3 "$NP" router "$REF" "$F/router-$T.gguf" "$T" | tee -a "$S"; [ -s "$F/router-$T.gguf" ] || fail routers; done

kc_begin arms; step "$(wc -l < "$OUT/arms.tsv") test files"; T1=$(date +%s); n=0; N=$(wc -l < "$OUT/arms.tsv"); LEFT=0
while IFS=$'\t' read -r a part T rx <&3; do
  grep -qs "^$a	" "$OUT/kld-code/kld.tsv" && continue
  [ "$(kc_left)" -gt $(( $(kc_reserve) + 150 )) ] || { LEFT=$((LEFT + 1)); continue; }
  f=$F/$T.gguf; [ "$part" != routers ] || f=$F/router-$T.gguf
  mix "$W/arm" "$FULL" "$W/now" --take "$f=$rx" && score "$a" "$W/arm" "$part at $T" || fail "test file $a"
  n=$((n + 1)); [ $n = 3 ] && kc_measure arms $(( ($(date +%s) - T1) * N / 3 ))
done 3< "$OUT/arms.tsv"
[ "$LEFT" = 0 ] || say "OUT OF TIME: $LEFT test files not scored"

two() {
  get "$W/two" file "$TWO_REPO" main "$TWO" 0 || return 1
  python3 "$NP" split "$W/two/$TWO" "$W/small" > "$OUT/two.log" 2>&1 || return 1
  mix "$W/arm" "$FULL" "$W/small" --take "$F/rest.gguf=$EVERY" && score TWO-FULL "$W/arm" "our 2-bit file, these parts at full size" || return 1
  score TWO-NOW "$W/small" "our 2-bit file as it is" || return 1
  for T in Q5_K IQ4_XS; do mix "$W/arm" "$FULL" "$W/small" --take "$F/$T.gguf=$EVERY" && score "TWO-$T" "$W/arm" "our 2-bit file, these parts at $T" || return 1; done
}
if grep -q "^there: $TWO_REPO" "$OUT/look.txt"; then kc_begin two; step "the same parts inside our 2-bit file"; kc_opt two 600 two || say "inside our 2-bit file: not scored"; else say "our 2-bit file was not in the work repo: that part is skipped"; fi
kc_begin report; python3 "$NP" report "$REF" "$OUT" "$OUT/arms.tsv" "$F/rest.gguf" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
kc_end; say "NEMO REST DONE. This pod can go"
