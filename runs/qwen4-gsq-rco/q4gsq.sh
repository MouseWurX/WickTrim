#!/usr/bin/env bash
# Our Qwen 4 files beside the public GSQ-RCO files closest to them in size (study 30 in docs/studies.md), on the texts, BF16 reference, engine
# and kind of card of ../qwen4-joining. It only scores: nothing is made for release or uploaded.
#   OURS-3   our 3-bit file exactly as published: must come back at 0.1097 on wikitext and 0.1342 on code, or nothing here compares
#   the rest every file with one word table (n-gram table), ISTA DASLab's at Q8_0, so only the models themselves differ
# Sizes without that table: ours 14.57, 19.55 and 22.22 GB; ISTA DASLab's 14.46 (two files), 15.54, 18.77 and 20.92; Xylolabs' 14.46 and 15.54.
# q4gsqreport.py also gives what sits on the card: without the word table, the word embeddings (they can stay in system memory) and the draft
# layer (loaded only for drafting). Every file is pinned to a commit and a size below.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
mkdir -p "$OUT" "$W/files"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "QWEN4 GSQ FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-Qwen/Qwen4-35B-A3B}; HF_REV=${HF_REV:-c93e56b88723044caa5fb44d752795e41f7a0cc8}
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1
F=$W/files; REF=$W/ref-bf16.gguf; T8=$F/table.gguf
Q=Qwen4-35B-A3B; O="MouseWurX/$Q-WickTrim-GGUF 73037308c847d9b17dfb6e7b09d579352be6da64 $Q-WICK"; I="ISTA-DASLab/$Q-GSQ-RCO-GGUF 5b8788d17dd22efd7ba0b78c05ac2d02ce35a121"; X="Xylolabs/$Q-GSQ-RCO-GGUF ec3075dfd97891115025819b598a5a5b23066167 $Q-GSQ-RCO"
PUB=("table $I ngram/$Q-ngram-Q8_0.gguf 21760487616" "OURS-3 $O-3-R-IQ3_XXS.gguf 26092482656" "ISTA-IQ3_XXS $I $Q-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf 15537914144" "ISTA-Q2_K_XL $I $Q-GSQ-RCO-Q2_K_XL-00001-of-00002.gguf 14462927136"
     "ISTA-Q3_K_XXS $I $Q-GSQ-RCO-Q3_K_XXS-00001-of-00002.gguf 14460526880" "XYLO-IQ3_XXS $X-IQ3_XXS.gguf 15537062144" "OURS-4 $O-4-R-IQ4_XS.gguf 31071809632" "ISTA-Q4_K_S $I $Q-GSQ-RCO-Q4_K_S-00001-of-00002.gguf 20924383520"
     "ISTA-Q3_K_XL $I $Q-GSQ-RCO-Q3_K_XL-00001-of-00002.gguf 18772705568" "XYLO-Q2_K_XL $X-Q2_K_XL.gguf 14462206208" "OURS-4K $O-4-R-Q4_K_M.gguf 33738911840")
MUST="OURS-3 ISTA-IQ3_XXS ISTA-Q2_K_XL OURS-4 ISTA-Q4_K_S"; EXTRA="ISTA-Q3_K_XXS XYLO-IQ3_XXS ISTA-Q3_K_XL XYLO-Q2_K_XL OURS-4K"
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
get() { local d=$1; kc_download "$d" python3 "$K/regfetch.py" "$2" "$d" "${@:3}" >> "$OUT/download-$2.txt" 2>&1 || { tail -4 "$OUT/download-$2.txt"; return 1; }; }
fetch() {  # fetch NAME URL SHA: a shallow checkout at $W/NAME
  local d="${W:?}/${1:?}"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD
}
kc_plan tools=560 fetch=750 convert=700 base=420 must=1500; for n in $EXTRA; do kc_plan_extra "x$n=220"; done; kc_plan_extra speed=400; kc_plan_wrap report=30
say "Qwen 4, ours beside the public GSQ-RCO files: $HF_MODEL @ $HF_REV"

step tools; kc_begin tools; JOBS=$(kc_threads)
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ "$(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9)" -ge "${MIN_GB:-540}" ] || fail "under 540 GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
python3 -c 'import torch; assert torch.cuda.is_available()' || fail "torch does not see the card"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
pip install -q -c "$W/pip-keep.txt" numpy sentencepiece protobuf safetensors "transformers==5.26.0" accelerate "huggingface-hub>=2.4,<3" hf_xet tiktoken blobfile >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
step "Bob $BOB_SHA, Lamplight $ENGINE_SHA"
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
get "$W/wiki" wiki || fail "download wikitext-2"
[ -s "$REF" ] || get "$W/hf" brain "$HF_MODEL" "$HF_REV" || fail "download the brain"
link() {  # link NAME FILE: ISTA's model files are part 1 of 2, and the engine finds part 2, the word table, beside them under its own name
  case $1 in ISTA-*) mkdir -p "$F/$1"; mv -f "$F/$1.part" "$F/$1/$2"; ln -sf "$T8" "$F/$1/${2/00001-of/00002-of}"; ln -sf "$F/$1/$2" "$F/$1.gguf";; *) mv -f "$F/$1.part" "$F/$1.gguf";; esac; }
# the public files come while the card is busy with the reference
( for x in "${PUB[@]}"; do read -r n r v f b <<< "$x"; get "$W/pub/$n" file "$r" "$v" "$f" "$b" && mv -f "$W/pub/$n/$f" "$F/$n.part" && link "$n" "$f" || { touch "$W/get-failed"; exit 1; }; done ) & GET=$!
wait_file() { while [ ! -e "$F/$1.gguf" ]; do [ ! -e "$W/get-failed" ] && kill -0 "$GET" 2>/dev/null || { [ -e "$F/$1.gguf" ] && return 0; return 1; }; sleep 5; done; }
step "BF16 GGUF, the reference"; kc_begin convert
if [ ! -s "$REF" ]; then
  python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  { python3 "$U/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF"; } || { tail -5 "$OUT/convert.log"; fail convert; }
fi
rm -rf "${W:?}/hf"
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
kld() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
bench() { "$B/llama-bench" -m "$(readlink -f "$F/$1.gguf")" -p 512 -n 128 -ngl 99 -fa 1 -r 5 -o csv > "$W/bench.csv" 2>"$OUT/$2.err" && mv -f "$W/bench.csv" "$OUT/$2"; }
score() {  # score NAME FILE [table]: both texts. "table": the shared table goes in with --ple, by its environment key, and the log must say it was used
  local N=$1 f t; f=$(readlink -f "$2"); [ -z "${3:-}" ] || export LLAMA_ARG_SHARD=$T8 LLAMA_ARG_LOG_VERBOSITY=4
  kld "$W/wiki/wiki-test.txt" kld "$N=$f" && kld "$W/code.txt" kld-code "$N=$f"; unset LLAMA_ARG_SHARD LLAMA_ARG_LOG_VERBOSITY
  for t in kld kld-code; do
    grep -q "^$N	" "$OUT/$t/kld.tsv" || { say "$N: no score ($t.log)"; tail -3 "$OUT/$t/kld-$N.log" 2>/dev/null; return 1; }
    [ -z "${3:-}" ] || grep -qE "per_layer_token_embd.weight' overridden by|appended extra GGUF shard" "$OUT/$t/kld-$N.log" || { say "$N: the engine did not take the table"; return 1; }
    grep "^$N	" "$OUT/$t/kld.tsv" | sed "s/^/$([ $t = kld ] && echo wiki || echo code): /" | tee -a "$S"
  done
}
arm() {  # arm NAME: its size, then its scores with the shared table
  python3 "$K/q4gsqreport.py" size "$1" "$(readlink -f "$F/$1.gguf")" "$OUT/sizes.tsv" || return 1
  case $1 in ISTA-*) score "$1" "$F/$1.gguf";; *) score "$1-T8" "$F/$1.gguf" table;; esac; }
step "the reference's odds on both texts"; kc_begin base
kld "$W/wiki/wiki-test.txt" kld && kld "$W/code.txt" kld-code || { tail -5 "$OUT/kld/base.log"; fail "the reference in Lamplight"; }
kc_begin must; wait_file table || fail "download the word table"
for n in $MUST; do step "$n"; wait_file "$n" || fail "download $n"
  [ "$n" != OURS-3 ] || score OURS-3 "$F/OURS-3.gguf" || fail "score OURS-3"
  arm "$n" || fail "score $n"; done
for n in $EXTRA; do kc_begin "x$n"; step "$n, if it fits"; wait_file "$n" || { say "$n: not downloaded"; continue; }
  kc_opt "x$n" 220 arm "$n" || say "$n was not scored"; rm -rf "${F:?}/${n:?}" "${F:?}/${n:?}.gguf"; done
kc_begin speed; step "write speed in turns"
speed() { local i x; local Q=($MUST); for i in 1 2 3 4 5; do for x in "${Q[@]}"; do bench "$x" "speed$i-$x.csv" || return 1; done; Q=("${Q[@]:1}" "${Q[0]}"); done; }
kc_opt speed 400 speed || say "speed: not finished"
kc_begin report; python3 "$K/q4gsqreport.py" table "$OUT" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
kc_end; say "QWEN4 GSQ DONE: nothing uploaded. This pod can go"
