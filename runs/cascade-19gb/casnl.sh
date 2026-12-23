#!/usr/bin/env bash
# The 18.9 GB Cascade file: every expert at IQ4_NL, everything else Q8_0, with learned rounding (study 28 in docs/studies.md).
# It was a test first: is our 18 GB file the best choice near its size? Same texts, same BF16 reference and same settings as
# ../cascade-18-23gb, so the scores can be set beside each other. The files it scores:
#   OURS-18      our published 18 GB file again; if its scores do not come back the same, nothing here compares
#   MRADER-XS    mradermacher's i1 IQ4_XS, 17.97 GB
#   XYLO-XS      Xylolabs' IQ4_XS, 17.94 GB: 36 expert weights at IQ4_NL, 10 at Q2_0
#   XYLO-NLM     Xylolabs' IQ4_NL_M, 18.90 GB: experts at IQ4_NL, the rest Q8_0
#   STOCK-NL     the same types as XYLO-NLM, written here by llama.cpp
#   R-NL         STOCK-NL with our rounding. This is the file we published afterwards
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/pub"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "CASCADE IQ4_NL FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-nvidia/Nemotron-Labs-Cascade-3-30B-A3B}; HF_REV=${HF_REV:-69f8b672dd1512d2c3025183798d2276ef400c52}
WORK_REPO=${WORK_REPO:-MouseWurX/Nemotron-Cascade3-30B-WickTrim-work}; NAME=Nemotron-Labs-Cascade-3-30B-A3B-WICK-19GB-R-IQ4_NL
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1
JOBS=$(kc_threads); REF=$W/ref-bf16.gguf; IM=$W/imatrix.gguf; HS=$W/hess; NEXP=${NEXP:-46}; RX='^blk\.[0-9]+\.ffn_(up|down)_exps\.weight$'; RSECS=${RSECS:-3100}
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
C3=Nemotron-Labs-Cascade-3-30B-A3B
PUB=("OURS-18 MouseWurX/$C3-WickTrim-GGUF e245cc9bb9c7498bca57f0e3f097ed4bc4b90d46 $C3-WICK-18GB-R-MXFP4.gguf 17980128864"
     "MRADER-XS mradermacher/$C3-i1-GGUF 5f6c4dfb26a4bbc4b443187c8ad2c08d86123e21 $C3.i1-IQ4_XS.gguf 17967148736"
     "XYLO-NLM Xylolabs/$C3-GGUF 0e1d1280da58c88e3e4ea4125b7f35b1fc5baacd $C3-IQ4_NL_M.gguf 18898099392"
     "XYLO-XS Xylolabs/$C3-GGUF 0e1d1280da58c88e3e4ea4125b7f35b1fc5baacd $C3-IQ4_XS.gguf 17936709312")
kc_plan tools=560 fetch=330 convert=330 hin=440 public=620 stock=200 round="$RSECS"; kc_plan_extra speed=240; kc_plan_wrap score=100 save=240 report=20
say "Cascade 3 30B, IQ4_NL against our 18 GB file: $HF_MODEL @ $HF_REV"
get() { local d=$1; kc_download "$d" python3 "$K/regfetch.py" "$2" "$d" "${@:3}" >> "$OUT/download-$2.txt" 2>&1 || { tail -4 "$OUT/download-$2.txt"; return 1; }; }

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ "$(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9)" -ge "${MIN_GB:-330}" ] || fail "under 330 GB of free disk"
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
    cmake --build "$U/build" -j "$JOBS" --target llama-quantize llama-perplexity llama-bench >"$OUT/build.log" 2>&1 && touch "$W/built"
}
build || { tail -20 "$OUT/build.log"; fail build; }
kc_quant_trial "$B/llama-quantize" "$U/gguf-py" IQ4_NL || fail "could not time llama-quantize"
q=$(( $(kc_quant_secs 31600000000) - 500 )); [ "$q" -le 200 ] || kc_measure stock "$q"  # it writes behind the public files' scores; only what is left after them is waited for
kc_check_fit
step downloads; kc_begin fetch
get "$W/wiki" wiki || fail "download wikitext-2"; get "$W/hf" brain "$HF_MODEL" "$HF_REV" || fail "download the brain"
python3 "$K/regtext.py" "$W/wiki/wiki-train.txt" "$W/bob/app" "$W/text.txt" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail text
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
# the public files come in while the reference is made and the sums are read
( for x in "${PUB[@]}"; do read -r n r v f b <<< "$x"; get "$W/pub/$n" file "$r" "$v" "$f" "$b" && mv -f "$W/pub/$n/$f" "$F/$n.gguf" || exit 1; done ) & DP=$!
kc_begin convert; step "BF16 reference"
python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
python3 "$U/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF" > "$OUT/convert.log" 2>&1 || { tail -5 "$OUT/convert.log"; fail convert; }
kc_begin hin; step "input sums of the experts"; mkdir -p "$HS"
python3 "$TP/hess_hf.py" --model "$W/hf" --text "$W/text.txt" --out "$HS" --chunks "${HIN_CHUNKS:-256}" --ctx 2048 --devices 1 --no-out --by-layer "${HIN_ROWS:-8}" --match-gguf "$REF" --only "$RX" > "$OUT/hess.log" 2>&1 || { tail -8 "$OUT/hess.log"; fail "input sums"; }
[ "$(find "$HS" -name '*_exps.weight.pt' | wc -l)" = "$NEXP" ] || fail "the input sums do not hold $NEXP expert tensors"
rm -rf "${W:?}/hf"
python3 "$TP/hess_imatrix.py" "$HS" "$IM" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "importance matrix"
( nice -n 5 "$B/llama-quantize" --imatrix "$IM" --tensor-type "ffn_(up|down)_exps=iq4_nl" "$REF" "$W/nl.part" Q8_0 "$KC_QUANT_THREADS" > "$OUT/quant.log" 2>&1 && mv -f "$W/nl.part" "$F/STOCK-NL.gguf" ) & QP=$!
kld() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
score() {
  kld "$W/wiki/wiki-test.txt" kld "$1=$F/$1.gguf"; kld "$W/code.txt" kld-code "$1=$F/$1.gguf"; local t
  for t in kld kld-code; do grep "^$1	" "$OUT/$t/kld.tsv" | sed "s/^/$([ $t = kld ] && echo wiki || echo code): /" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { say "$1: no score ($t.log)"; tail -3 "$OUT/$t/kld-$1.log" 2>/dev/null; return 1; }; done
}
kc_begin public; step "the public files"; wait "$DP" || fail "download the public files"
for x in "${PUB[@]}"; do n=${x%% *}; score "$n" || fail "score $n"; [ "$n" = OURS-18 ] || rm -f "${F:?}/${n:?}.gguf"; done
kc_begin stock; step "IQ4_NL with llama.cpp's rounding"; wait "$QP" || { tail -4 "$OUT/quant.log"; fail "write IQ4_NL"; }
python3 "$K/casnlreport.py" types "$F/STOCK-NL.gguf" "$NEXP" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the types"
score STOCK-NL || fail "score STOCK-NL"
kc_begin round; SW=$(awk -v l=$(( $(kc_left) - $(kc_reserve) - 60 )) -v r="$RSECS" 'BEGIN { s = int(4 * l / r); if (s > 4) s = 4; print s }')
step "our rounding, $SW sweeps at most"; R=0
if [ "$SW" -ge 2 ]; then
  kc_opt round $(( RSECS * SW / 4 )) python3 "$TP/iq_round.py" --ref "$REF" --file "$F/STOCK-NL.gguf" --hess "$HS" --out "$F/R-NL.gguf" --match "$RX" --sweeps "$SW" --batch 32 --report "$OUT/round.json" > "$OUT/round.log" 2>&1 && R=1
  [ $R = 1 ] && tail -1 "$OUT/round.log" | tee -a "$S"
fi
[ $R = 1 ] || { say "IQ4_NL with our rounding was not finished (round.log)"; tail -3 "$OUT/round.log" 2>/dev/null; }
if [ $R = 1 ]; then
  kc_begin score; score R-NL || fail "score R-NL"
  kc_begin save; if [ "${DRY:-0}" = 1 ]; then say "DRY: not saved"; else ln -sf "$F/R-NL.gguf" "$W/$NAME.gguf"; python3 "$K/put.py" "$WORK_REPO" sizes "$W/$NAME.gguf" 2>"$OUT/put.err" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { tail -3 "$OUT/put.err"; say "R-NL NOT SAVED"; }; fi
  kc_begin speed; step "write speed in turns"
  bench() { "$B/llama-bench" -m "$F/$1.gguf" -p 512 -n 128 -ngl 99 -fa 1 -r 5 -o csv > "$W/bench.csv" 2>"$OUT/$2.err" && mv -f "$W/bench.csv" "$OUT/$2"; }
  speed() { local i O x; for i in 1 2 3 4 5; do O="R-NL OURS-18"; [ $((i % 2)) = 0 ] && O="OURS-18 R-NL"; for x in $O; do bench "$x" "speed$i-$x.csv" || return 1; done; done; }
  kc_opt speed 200 speed || say "speed: not finished"
fi
kc_begin report; python3 "$K/casnlreport.py" table "$OUT" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
kc_end; say "CASCADE IQ4_NL DONE: the page is as it was. This pod can go"
