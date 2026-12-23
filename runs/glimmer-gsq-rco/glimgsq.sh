#!/usr/bin/env bash
# Our 3-bit Glimmer 1.5 30B file beside eight public GSQ-RCO files of it (study 29 in docs/studies.md), on the same texts, BF16 reference
# and settings as our other Glimmer runs. It only scores: nothing is made or uploaded. Two of the eight are our size:
#   by what sits on the card   ISTA DASLab's IQ3_S: 10.75 GB beside our 10.74. They keep the word embeddings (2.69 GB) at BF16, which can
#                              stay in system memory; ours are Q4_K
#   by the whole file          Xylolabs' IQ2_XS: 11.48 GB beside our 11.50
# The rest of both makers' files, and our IQ4_XS, draw the line around them. Every file is pinned to a commit and a size below.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/pub"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "GLIMMER GSQ FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-meta-models/Muse-Glimmer-1.5-30B}; HF_REV=${HF_REV:-4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa}
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1
JOBS=$(kc_threads); REF=$W/ref-bf16.gguf
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
M=Muse-Glimmer-1.5-30B; I="ISTA-DASLab/$M-GSQ-RCO-GGUF d332e319c585a31e6fc90b5631b93f625c5537e7 $M-GSQ-RCO"; X="Xylolabs/$M-GSQ-RCO-GGUF 4a6278e3a8967f75f9729662764efd02e88b9bec $M-GSQ-RCO"
O="MouseWurX/$M-WickTrim-GGUF b6abf276b2108cf7130b0170bffe8c7334250113 $M-WICK"
PUB=("OURS-3 $O-3-R-IQ3_XXS.gguf 11499612704" "ISTA-IQ3_S $I-IQ3_S.gguf 13442362880" "XYLO-IQ2_XS $X-IQ2_XS.gguf 11481985312" "ISTA-IQ2_S $I-IQ2_S.gguf 11805729024" "ISTA-IQ3_XXS $I-IQ3_XXS.gguf 12627774976"
     "XYLO-IQ3_XXS $X-IQ3_XXS.gguf 12421972256" "XYLO-Q3_K_XL $X-Q3_K_XL.gguf 14101733664" "OURS-4 $O-4-R-IQ4_XS.gguf 15260372512" "ISTA-IQ2_XS $I-IQ2_XS.gguf 10989277440" "XYLO-IQ2_XXS $X-IQ2_XXS.gguf 10672003360")
kc_plan tools=560 fetch=400 convert=330 public=1500; kc_plan_extra speed=400; kc_plan_wrap report=20
say "Glimmer 1.5 30B, ours beside the public GSQ-RCO files: $HF_MODEL @ $HF_REV"
get() { local d=$1; kc_download "$d" python3 "$K/regfetch.py" "$2" "$d" "${@:3}" >> "$OUT/download-$2.txt" 2>&1 || { tail -4 "$OUT/download-$2.txt"; return 1; }; }

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ "$(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9)" -ge "${MIN_GB:-300}" ] || fail "under 300 GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
python3 -c 'import torch; assert torch.cuda.is_available()' || fail "torch does not see the card"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
pip install -q -c "$W/pip-keep.txt" numpy sentencepiece protobuf safetensors "transformers==5.26.0" accelerate "huggingface-hub>=2.4,<3" hf_xet tiktoken blobfile >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
step "Bob $BOB_SHA, Lamplight $ENGINE_SHA"
fetch() {  # fetch NAME URL SHA: a shallow checkout at $W/NAME
  local d="${W:?}/${1:?}"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD
}
fetch bob https://github.com/MouseWurX/Bob.git "$BOB_SHA" || fail "fetch Bob"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$W/bob/app/model-lab/forge/pod; TP=$P/trellis; U=$W/ll; B=$U/build/bin
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$U/gguf-py:${PYTHONPATH:-}
bash "$TP/ll_parse_special.sh" "$U" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
build() {
  [ -f "$W/built" ] && return 0
  cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$U/build" -j "$JOBS" --target llama-perplexity llama-bench >"$OUT/build.log" 2>&1 && touch "$W/built"
}
build || { tail -20 "$OUT/build.log"; fail build; }
kc_check_fit
step downloads; kc_begin fetch
get "$W/wiki" wiki || fail "download wikitext-2"; get "$W/hf" brain "$HF_MODEL" "$HF_REV" || fail "download the brain"
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
# the public files come in while the reference is made
( for x in "${PUB[@]}"; do read -r n r v f b <<< "$x"; get "$W/pub/$n" file "$r" "$v" "$f" "$b" && mv -f "$W/pub/$n/$f" "$F/$n.gguf" || exit 1; done ) & DP=$!
kc_begin convert; step "BF16 reference"
python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
python3 "$U/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF" > "$OUT/convert.log" 2>&1 || { tail -5 "$OUT/convert.log"; fail convert; }
rm -rf "${W:?}/hf"
kld() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
score() {
  kld "$W/wiki/wiki-test.txt" kld "$1=$F/$1.gguf"; kld "$W/code.txt" kld-code "$1=$F/$1.gguf"; local t
  for t in kld kld-code; do grep "^$1	" "$OUT/$t/kld.tsv" | sed "s/^/$([ $t = kld ] && echo wiki || echo code): /" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { say "$1: no score ($t.log)"; tail -3 "$OUT/$t/kld-$1.log" 2>/dev/null; return 1; }; done
}
kc_begin public; step "the public files"; wait "$DP" || fail "download the public files"
KEEP=" OURS-3 ISTA-IQ3_S XYLO-IQ2_XS "
for x in "${PUB[@]}"; do n=${x%% *}; python3 "$K/glimgsqreport.py" size "$n" "$F/$n.gguf" "$OUT/sizes.tsv" && score "$n" || fail "score $n"; [[ "$KEEP" = *" $n "* ]] || rm -f "${F:?}/${n:?}.gguf"; done
kc_begin speed; step "write speed in turns"
bench() { "$B/llama-bench" -m "$F/$1.gguf" -p 512 -n 128 -ngl 99 -fa 1 -r 5 -o csv > "$W/bench.csv" 2>"$OUT/$2.err" && mv -f "$W/bench.csv" "$OUT/$2"; }
speed() { local i x; local Q=(OURS-3 ISTA-IQ3_S XYLO-IQ2_XS); for i in 1 2 3 4 5; do for x in "${Q[@]}"; do bench "$x" "speed$i-$x.csv" || return 1; done; Q=("${Q[@]:1}" "${Q[0]}"); done; }
kc_opt speed 300 speed || say "speed: not finished"
kc_begin report; python3 "$K/glimgsqreport.py" table "$OUT" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
kc_end; say "GLIMMER GSQ DONE: nothing uploaded. This pod can go"
