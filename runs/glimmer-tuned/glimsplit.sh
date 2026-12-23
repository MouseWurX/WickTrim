#!/usr/bin/env bash
# Where do our Glimmer prices go wrong? (study 39)
# Xylolabs' 11.48 GB file drifted less than our 11.50 GB one. Its header shows 0.35 GB moved from attention and the output layer into the feed-forward
# matrices, a mix our prices call 12% worse. We had only ever measured whole layers, never attention against feed-forward. One A100 with 80 GB, $3.53:
#   1. our types (PLAN-3) and Xylolabs' types (XYLO), both with llama.cpp's rounding: is it the types or their rounding? HEAD5: ours with the smaller output layer
#   2. twelve groups squeezed to IQ2_XXS one at a time, from XYLO: six by depth and half, six by kind of matrix. G2 is every matrix at IQ2_XXS
#   3. new mixes at our file's bytes from the measured prices (N1, N2, N3), scored the same way. N1 became the released file's plan
# Prices and scores both use wikitext-2's test part and llama.cpp's source, so these two texts flatter the new mixes. fresh.json has the fair scores.
# The first run's price tables are in ../prices/glimmer, probe-kld.tsv in ../glimmer-3bit, regfetch.py in ../shared. Uploads nothing.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "GLIMMER SPLIT FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-meta-models/Muse-Glimmer-1.5-30B}; HF_REV=${HF_REV:-4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa}
WORK_REPO=${WORK_REPO:-MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-work}
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; TEXT_SHA=${TEXT_SHA:-2fac0c3c803a8dd91f8d777cdfebe03104600ad1}  # Bob's source as the first 3-bit run read it
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1
JOBS=$(kc_threads); REF=$W/ref-bf16.gguf; IM=$W/imatrix.gguf
BUDGET=${BUDGET:-9799831808}   # the 416 planned tensors: 9621221376 bytes in our file, plus the 178610432 that a Q5_K output layer frees
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
kc_plan tools=560 fetch=400 convert=330 imatrix=240 write=900 layout=240 depth=720 plan=30 mix=400; kc_plan_extra kinds=720 more=600; kc_plan_wrap report=20
say "Glimmer 1.5 30B, attention against feed-forward: $HF_MODEL @ $HF_REV"
get() { local d=$1; kc_download "$d" python3 "$K/regfetch.py" "$2" "$d" "${@:3}" >> "$OUT/download-$2.txt" 2>&1 || { tail -4 "$OUT/download-$2.txt"; return 1; }; }

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ "$(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9)" -ge "${MIN_GB:-300}" ] || fail "under 300 GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
python3 -c 'import torch' || fail "no torch (the converter needs it)"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
pip install -q -c "$W/pip-keep.txt" numpy sentencepiece protobuf safetensors "transformers==5.26.0" accelerate "huggingface-hub>=2.4,<3" hf_xet tiktoken blobfile >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
step "Bob $BOB_SHA, Lamplight $ENGINE_SHA"
fetch() {  # fetch NAME URL SHA: a shallow checkout at $W/NAME
  local d="${W:?}/${1:?}"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD
}
fetch bob https://github.com/MouseWurX/Bob.git "$BOB_SHA" || fail "fetch Bob"
fetch bobtext https://github.com/MouseWurX/Bob.git "$TEXT_SHA" || fail "fetch Bob's source for the text"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$W/bob/app/model-lab/forge/pod; TP=$P/trellis; U=$W/ll; B=$U/build/bin
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$U/gguf-py:${PYTHONPATH:-} BITS_PICK_DIR=$P
bash "$TP/ll_parse_special.sh" "$U" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
build() {
  [ -f "$W/built" ] && return 0
  cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$U/build" -j "$JOBS" --target llama-quantize llama-imatrix llama-perplexity >"$OUT/build.log" 2>&1 && touch "$W/built"
}
build || { tail -20 "$OUT/build.log"; fail build; }
kc_quant_trial "$B/llama-quantize" "$U/gguf-py" IQ3_XXS || fail "could not time llama-quantize"
kc_measure write "$(( $(kc_quant_secs 57000000000) + 150 ))"; kc_measure mix "$(( $(kc_quant_secs 9000000000) + 240 ))"; kc_measure more "$(( $(kc_quant_secs 8000000000) + 440 ))"   # weights to quantize; what two files share is done once
kc_check_fit
step downloads; kc_begin fetch
get "$W/wiki" wiki || fail "download wikitext-2"; get "$W/hf" brain "$HF_MODEL" "$HF_REV" || fail "download the brain"
mkdir -p "$W/tables"
for t in err-0-26-1-27-2-28-3-29-4-30-5-31-6 err-13-39-14-40-15-41-16-42-17-43-18-44-19 err-32-7-33-8-34-9-35-10-36-11-37-12-38 err-45-20-46-21-47-22-48-23-49-24-50-25-51; do
  kc_have "$W/tables/$t.tsv" "$WORK_REPO" "files/$t.tsv" || fail "the first run's drift table $t"; done
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
python3 "$K/hintext.py" "$W/wiki/wiki-train.txt" "$W/bobtext/app" "$W/hin.txt" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail text
python3 "$TP/plain_correct.py" --err "$W"/tables/err-*.tsv --kld "$K/probe-kld.tsv" --out "$W/tables-real" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "correct the tables"
kc_begin convert; step "BF16 reference"
python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
python3 "$U/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF" > "$OUT/convert.log" 2>&1 || { tail -5 "$OUT/convert.log"; fail convert; }
rm -rf "${W:?}/hf"
kc_begin imatrix; step "importance matrix, as in the first 3-bit run"
"$B/llama-imatrix" -m "$REF" -f "$W/hin.txt" -c 2048 --chunks "${IM_CHUNKS:-64}" -ngl 99 -o "$IM" > "$OUT/imatrix.log" 2>&1 || { tail -5 "$OUT/imatrix.log"; fail imatrix; }

many() {  # many HEAD NAME=LINES...: the files, each tensor quantized once a type
  local h=$1 A=() x; shift; for x in "$@"; do A+=(--file "$x"); done
  nice -n 5 python3 "$TP/quant_many.py" "$REF" "$IM" "$F" "$B/llama-quantize" "$KC_QUANT_THREADS" --extra token-embedding-type=q4_K "output-tensor-type=$h" "${A[@]}" >> "$OUT/quant_many.log" 2>&1
}
T=$K/types; OLD=("XYLO=$T/XYLO.lines" "PLAN-3=$T/PLAN-3.lines" "G2=$T/G2.lines")
kld() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
score() {  # score NAME FILE
  kld "$W/wiki/wiki-test.txt" kld "$1=$2"; kld "$W/code.txt" kld-code "$1=$2"; local t
  for t in kld kld-code; do grep "^$1	" "$OUT/$t/kld.tsv" | sed "s/^/$([ $t = kld ] && echo wiki || echo code): /" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { say "$1: no score ($t.log)"; tail -3 "$OUT/$t/kld-$1.log" 2>/dev/null; return 1; }; done
}
check() { python3 "$K/glimsplit.py" check "$1" "$F/$2.gguf" "$3" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ]; }
probe() {  # probe NAME REGEX: XYLO with this group from G2
  python3 "$TP/gguf_mix.py" "$F/XYLO.gguf" "$W/probe-$1.gguf" --take "$F/G2.gguf=$2" >> "$OUT/mix.log" 2>&1 && score "$1" "$W/probe-$1.gguf"; local r=$?; rm -f "${W:?}/probe-${1:?}.gguf"; return $r
}
kc_begin write; step "Xylolabs' types, ours, and everything at IQ2_XXS, with llama.cpp's rounding"
many q5_K "${OLD[0]}" && many q6_K "${OLD[@]}" || { tail -4 "$OUT/quant_many.log"; fail "write the files"; }
check "$T/XYLO.lines" XYLO q5_k && check "$T/PLAN-3.lines" PLAN-3 q6_k && check "$T/G2.lines" G2 q6_k || fail "the types"
kc_begin layout; step "is it the layout or the rounding"
score PLAN-3 "$F/PLAN-3.gguf" && score XYLO "$F/XYLO.gguf" || fail "score the two layouts"
python3 "$TP/gguf_mix.py" "$F/PLAN-3.gguf" "$W/HEAD5.gguf" --take "$F/XYLO.gguf=^output\.weight$" >> "$OUT/mix.log" 2>&1 && score HEAD5 "$W/HEAD5.gguf" || fail "score HEAD5"; rm -f "${W:?}/HEAD5.gguf"
python3 "$K/glimsplit.py" probes > "$OUT/probes.txt" || fail probes
kc_begin depth; step "groups by depth and half"
while IFS=$'\t' read -r n rx; do probe "$n" "$rx" < /dev/null || fail "probe $n"; done < <(grep -E '^(front|mid|back)-' "$OUT/probes.txt")
kc_begin kinds; step "groups by kind"
while IFS=$'\t' read -r n rx; do kc_opt "$n" 130 probe "$n" "$rx" < /dev/null || say "$n: not measured"; done < <(grep -vE '^(front|mid|back)-' "$OUT/probes.txt")
kc_begin plan; step "new mixes from the measured prices"
python3 "$K/glimsplit.py" plan "$OUT" "$BUDGET" "$W"/tables-real/err-*.tsv 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail plan
kc_begin mix; DONE=()
for N in N1 N2 N3; do
  DONE+=("$N=$OUT/$N.lines"); one() { many q5_K "${OLD[@]}" "${DONE[@]}" && check "$OUT/$N.lines" "$N" q5_k && score "$N" "$F/$N.gguf"; }
  if [ "$N" = N1 ]; then one || fail "mix N1"; else kc_begin more; kc_opt "$N" "$(( $(kc_quant_secs 4000000000) + 220 ))" one || { say "$N: not scored"; break; }; fi
done
kc_begin report; python3 "$K/glimsplit.py" report "$OUT" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
kc_end; say "GLIMMER SPLIT DONE: nothing uploaded. This pod can go"
