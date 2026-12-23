#!/usr/bin/env bash
# The IQ4_XS Glimmer file. The first try had 37% less drift than stock but wrote 55 words a second against 62: on that card IQ4_XS
# is the fastest type (0.64 ms a billion weights; IQ2 and IQ3 0.79, Q5_K and Q6_K 0.87, fitted on eight files), and the plan had
# moved 45% of the weights to slower ones. So here the plan pays for time too (plan_speed.py): mixes F1 to F4 keep 92 to 97% of
# the weights at IQ4_XS, at stock's exact bytes.
#   STAGE=make     writes stock and the mixes, times them, takes the one with the least planned drift that keeps SPEED_PICK (97.5%)
#                  of stock's speed, rounds it, scores it, checks it and publishes it if it passes
#   STAGE=publish  only if publishing failed: from what the first stage left in the work repository
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
mkdir -p "$OUT" "$W/files" "$W/making"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "GLIMMER FAST FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-meta-models/Muse-Glimmer-1.5-30B}; HF_REV=${HF_REV:-4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa}
WORK_REPO=${WORK_REPO:-MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-work}; FOLDER=${FOLDER:-fast4}
REL_REPO=${REL_REPO:-MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF}   # the page; never created here
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=${KLD_REF_ON_CARD:-1} HF_HUB_ENABLE_HF_TRANSFER=1
JOBS=$(kc_threads); F=$W/files; REF=$W/ref-bf16.gguf; IM=$W/imatrix.gguf; NAME=Muse-Glimmer-1.5-30B-WICK-4-R-IQ4_XS.gguf; MIXES="F1 F2 F3 F4"
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
case "${STAGE:-}" in
  make) kc_plan tools=600 rehearse=300 fetch=500 convert=300 imatrix=300 hin=1400 write=900 time=700 round=9500; kc_plan_wrap score=1100 save=400;;
  publish) kc_plan fetch=200; kc_plan_wrap publish=200;;
  *) fail "STAGE is make or publish";;
esac
say "Glimmer 1.5 30B, a fast IQ4_XS, stage $STAGE: $HF_MODEL @ $HF_REV"
get() { local d=$1; kc_download "$d" python3 "$K/regfetch.py" "$2" "$d" "${@:3}" >> "$OUT/download-$2.txt" 2>&1 || { tail -4 "$OUT/download-$2.txt"; return 1; }; }
put() { python3 "$K/put.py" "$WORK_REPO" "$1" "${@:2}" 2>"$OUT/put.err" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { tail -3 "$OUT/put.err"; fail "save to the work repo"; }; }

if [ "$STAGE" = publish ]; then
  kc_begin fetch; pip install -q "huggingface-hub>=2.4,<3" hf_transfer hf_xet > "$OUT/pip.log" 2>&1 || fail pip
  for f in fast.json "$NAME"; do kc_have "$W/$f" "$WORK_REPO" "$FOLDER/$f" || fail "no $f in $WORK_REPO/$FOLDER (the make stage saves it)"; done
  [ "$(sha256sum "$W/$NAME" | cut -d' ' -f1)" = "$(python3 -c "import json; print(json.load(open('$W/fast.json'))['sha256'])")" ] || fail "$NAME is not the file that was measured"
  kc_begin publish; python3 "$K/fastpublish.py" "$REL_REPO" "$W/fast.json" "$W/$NAME" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail publish
  cp "$W/README-final.md" "$OUT/"; kc_end; say "GLIMMER FAST DONE: published on $REL_REPO"; exit 0
fi

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
python3 -c 'import torch' 2>/dev/null || pip install -q torch --index-url https://download.pytorch.org/whl/cpu >"$OUT/pip-torch.log" 2>&1 || fail "torch (the converter needs it)"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
pip install -q -c "$W/pip-keep.txt" numpy sentencepiece protobuf safetensors "transformers==5.26.0" accelerate "huggingface-hub>=2.4,<3" hf_transfer hf_xet tiktoken blobfile >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
step "Bob $BOB_SHA, Lamplight $ENGINE_SHA"
fetch() {  # fetch NAME URL SHA: a shallow checkout at $W/NAME
  local d="${W:?}/${1:?}"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "$d"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD
}
fetch bob https://github.com/MouseWurX/Bob.git "$BOB_SHA" || fail "fetch Bob"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$W/bob/app/model-lab/forge/pod; TP=$P/trellis; U=$W/ll; B=$U/build/bin
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$U/gguf-py:${PYTHONPATH:-}
bash "$TP/ll_parse_special.sh" "$U" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
build() {  # build TARGETS... with this stage's options
  [ -f "$W/built" ] && return 0
  local gpu=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. '))
  cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF "${gpu[@]}" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$U/build" -j "$JOBS" --target "$@" >"$OUT/build.log" 2>&1 && touch "$W/built"
}
convert() {
  [ -s "$REF" ] && return 0
  python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  [ -s "$REF" ] || { python3 "$U/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF"; } || { tail -5 "$OUT/convert.log"; fail convert; }
}
text() { python3 "$K/regtext.py" "$W/wiki/wiki-train.txt" "$W/bob/app" "$W/text.txt" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail text; }

# is the page there, and does its card still have the lines this run changes? Asked before anything big is paid for
python3 "$K/fastpublish.py" "$REL_REPO" --page 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the page"
build llama-quantize llama-imatrix llama-perplexity llama-bench llama-completion || { tail -20 "$OUT/build.log"; fail build; }
kc_begin rehearse
RP=${ROUND_PROCS:-2}   # the rounding steps through columns, thousands of small steps on the card, so two at a time finish sooner; the plan counts one
if [ ! -f "$W/rehearsed" ]; then
  step "rehearsal: how long will the input sums and the rounding take on this card"
  get "$W/small" small "$HF_MODEL" "$HF_REV" || fail "small downloads"
  BYTES=$(python3 -c "import json; print(json.load(open('$W/small/model.safetensors.index.json'))['metadata']['total_size'])") || fail "brain size"
  # up to 4 sweeps, fewer when that is more than the cap leaves
  MH=$(awk -v l="$(kc_left)" -v n="$(kc_need wrap)" 'BEGIN { x = (l - 150 - n - 3300) / 3600; printf "%.2f", x < 0.1 ? 0.1 : x }')
  python3 "$TP/hess_rehearse.py" "$W/small/config.json" "$BYTES" "$W/small" "$W/rehearse" --chunks "${HIN_CHUNKS:-128}" --rows "${HIN_ROWS:-8}" --round-times 1 --max-hours "$MH" --kind IQ4_XS > "$OUT/rehearse.log" 2>&1; rc=$?
  rm -rf "${W:?}/rehearse"; grep -E "^rehearsal|^REHEARSAL" "$OUT/rehearse.log" | tee -a "$S"; [ $rc = 0 ] || { tail -8 "$OUT/rehearse.log"; fail "rehearsal (nothing big was downloaded)"; }
  read -r HI RO <<< "$(sed -n 's/^rehearsal: H_in [0-9.]* s a layer, \([0-9.]*\) h for .*, \([0-9.]*\) h for the brain$/\1 \2/p' "$OUT/rehearse.log" | tail -1)"
  [ -n "${RO:-}" ] || fail "the rehearsal gave no times"
  kc_measure hin "$(awk -v h="$HI" 'BEGIN { print h * 3600 + 120 }')"; kc_measure round "$(awk -v h="$RO" 'BEGIN { print h * 3600 + 120 }')"
  sed -n "s/^REHEARSAL OK sweeps //p" "$OUT/rehearse.log" > "$W/rehearsed"
fi
SW=${ROUND_SWEEPS:-$(cat "$W/rehearsed")}; kc_check_fit
step downloads; kc_begin fetch
get "$W/hf" brain "$HF_MODEL" "$HF_REV" || fail "download the brain"; get "$W/wiki" wiki || fail "download wikitext-2"; text
kc_quant_trial "$B/llama-quantize" "$U/gguf-py" IQ4_XS || fail "could not time llama-quantize"
step "BF16 GGUF"; kc_begin convert; convert
step "importance matrix"; kc_begin imatrix
[ -s "$IM" ] || { "$B/llama-imatrix" --parse-special -m "$REF" -f "$W/text.txt" -c 2048 --chunks "${IM_CHUNKS:-64}" -ngl 99 -o "$IM.part" --output-format gguf > "$OUT/imatrix.log" 2>&1 && mv -f "$IM.part" "$IM"; } || { tail -5 "$OUT/imatrix.log"; fail imatrix; }
# the processors write stock's file and the mixes beside the input sums; tensors two files share are quantized once
writer() {
  local A=() N; for N in STOCK-IQ4_XS $MIXES; do python3 "$K/regtypes.py" lines "$K/types/$N.txt" "$W/$N.lines" > /dev/null && A+=(--file "$N=$W/$N.lines") || return 1; done
  nice -n 5 python3 "$TP/quant_many.py" "$REF" "$IM" "$W/making" "$B/llama-quantize" "$KC_QUANT_THREADS" --extra token-embedding-type=q4_K output-tensor-type=q6_K "${A[@]}" > "$OUT/quant_many.log" 2>&1 || return 1
  for N in STOCK-IQ4_XS $MIXES; do python3 "$K/regtypes.py" check "$K/types/$N.txt" "$W/making/$N.gguf" >> "$OUT/quant_many.log" 2>&1 || return 1; ln -sf "$W/making/$N.gguf" "$F/$N.gguf"; done
}
step "write the files on the processors, beside the input sums"; writer & WR=$!
RX='^blk\.[0-9]+\.(attn_(gate|k|output|q|v)|ffn_(down|gate|up))\.weight$'; HS=$W/hess
kc_begin hin
if [ ! -f "$W/hess-done" ]; then
  step "input sums of every planned tensor (forward only, the whole text once, layer by layer)"
  rm -rf "${W:?}/hess"; mkdir -p "$HS"
  python3 "$TP/hess_hf.py" --model "$W/hf" --text "$W/text.txt" --out "$HS" --chunks "${HIN_CHUNKS:-128}" --ctx 2048 --devices 1 --no-out --by-layer "${HIN_ROWS:-8}" --match-gguf "$REF" --only "$RX" > "$OUT/hess.log" 2>&1 || { tail -8 "$OUT/hess.log"; fail "input sums"; }
  touch "$W/hess-done"; grep "chunks of 2048" "$OUT/hess.log" | tail -1 | tee -a "$S"; say "input sums: $(ls "$HS"/*.pt | wc -l) tensors"
fi
rm -rf "${W:?}/hf"
kc_begin write; wait "$WR" || { tail -4 "$OUT/quant_many.log"; fail "write the files"; }; grep "^quant_many" "$OUT/quant_many.log" | tee -a "$S"

kc_begin time; step "write speed of stock and the mixes, three rounds, with nothing else running"
bench() { "$B/llama-bench" -m "$F/$1.gguf" -p 512 -n 128 -ngl 99 -fa 1 -r 5 -o csv > "$OUT/$2" 2>"$OUT/$2.err" || { say "$1: llama-bench failed"; return 1; }; }
for i in 1 2 3; do for N in STOCK-IQ4_XS $MIXES; do bench "$N" "time$i-$N.csv" || fail "speed of $N"; done; done
python3 "$K/fastreport.py" pick "$OUT" "$K/types" "${SPEED_PICK:-0.975}" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail pick
PICK=$(cat "$OUT/pick.txt"); [ -s "$F/$PICK.gguf" ] || fail "pick $PICK"
for N in $MIXES; do [ "$N" = "$PICK" ] || rm -f "${W:?}/making/$N.gguf" "${F:?}/$N.gguf"; done

kc_begin round; step "round $PICK (same types, same bytes), $RP at a time"
one() { python3 "$TP/iq_round.py" --ref "$REF" --file "$F/$PICK.gguf" --hess "$HS" --out "$1" --match "$2" --sweeps "$SW" --report "$OUT/round-$3.json" > "$OUT/round-$3.log" 2>&1 || { tail -5 "$OUT/round-$3.log"; return 1; }; }
if [ "$RP" = 2 ]; then
  one "$W/R-even.gguf" "${RX/\[0-9]+/[0-9]*[02468]}" even & E=$!; one "$W/R-odd.gguf" "${RX/\[0-9]+/[0-9]*[13579]}" odd & O=$!
  wait "$E"; a=$?; wait "$O"; b=$?; [ $a = 0 ] && [ $b = 0 ] || fail "round $PICK"
  python3 "$TP/gguf_mix.py" "$W/R-even.gguf" "$F/R-4.gguf" --take "$W/R-odd.gguf=${RX/\[0-9]+/[0-9]*[13579]}" > "$OUT/mix.log" 2>&1 || { tail -3 "$OUT/mix.log"; fail "join the two halves"; }
  rm -f "${W:?}/R-even.gguf" "${W:?}/R-odd.gguf"
else one "$F/R-4.gguf" "$RX" all || fail "round $PICK"; fi
tail -qn1 "$OUT"/round-*.log | tee -a "$S"
rm -rf "${W:?}/hess"
base() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
score() {  # score NAME...: both texts, speed and answers, a file at a time, so whatever is finished counts
  local N q; for N in "$@"; do
    base "$W/wiki/wiki-test.txt" kld "$N=$F/$N.gguf" && base "$W/code.txt" kld-code "$N=$F/$N.gguf" || { say "$N: no KLD"; tail -2 "$OUT/kld.log"; return 1; }
    "$B/llama-bench" -m "$F/$N.gguf" -p 512 -n 128 -ngl 99 -fa 1 -r 5 -o csv > "$OUT/bench-$N.csv" 2>"$OUT/bench-$N.err" || { rm -f "$OUT/bench-$N.csv"; say "$N: llama-bench failed"; }
    for q in "The capital of France is" "Two plus two equals"; do
      printf '%s\t%s\n' "$q" "$("$B/llama-completion" -m "$F/$N.gguf" -c 4096 -p "$q" -n 12 --temp 0 -no-cnv --no-display-prompt -ngl 99 2>/dev/null | tr '\n\t' '  ' | head -c 120)"
    done > "$OUT/complete-$N.txt"; sed "s/^/$N: /" "$OUT/complete-$N.txt" | tee -a "$S"
    grep "^$N	" "$OUT/kld/kld.tsv" | tee -a "$S"; grep "^$N	" "$OUT/kld-code/kld.tsv" | sed 's/^/code: /' | tee -a "$S"
  done; }
kc_begin score; step score
for N in R-4 STOCK-IQ4_XS "$PICK"; do [ -s "$OUT/bench-$N.csv" ] || score "$N" || fail "score $N"; done
# one llama-bench run moves by up to 5% between runs on the same card (seen on Qwen 4), more than the 3% the gate allows: ours and stock take turns,
# and the gate reads the middle one of the round-by-round ratios
step "write speed for the gate: ours and stock in turns, 7 rounds"
for i in 1 2 3 4 5 6 7; do O="R-4 STOCK-IQ4_XS"; [ $((i % 2)) = 0 ] && O="STOCK-IQ4_XS R-4"; for N in $O; do bench "$N" "gate$i-$N.csv" || fail "speed of $N"; done; done
kc_begin save; step gate
python3 "$K/fastreport.py" gate "$OUT" "$F" "$PICK" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail gate
[ "${DRY:-0}" = 1 ] && { kc_end; say "GLIMMER FAST DRY: nothing saved"; exit 0; }
ln -sf "$(readlink -f "$F/R-4.gguf")" "$W/$NAME"
if [ "$(python3 -c "import json; print(json.load(open('$OUT/fast.json'))['verdict'])")" != pass ]; then
  put "$FOLDER" "$W/$NAME" "$OUT/fast.json"; kc_end; say "GLIMMER FAST: did not pass, page as it was; the rounded file is in $WORK_REPO/$FOLDER. This pod can go"; exit 0
fi
step "on the page"
if python3 "$K/fastpublish.py" "$REL_REPO" "$OUT/fast.json" "$W/$NAME" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ]; then cp "$W/README-final.md" "$OUT/"; kc_end; say "GLIMMER FAST DONE: published on $REL_REPO"; exit 0; fi
say "the page was not updated; saving the file and the numbers in the work repo for STAGE=publish"
put "$FOLDER" "$W/$NAME" "$OUT/fast.json"; kc_end; say "GLIMMER FAST, NOT PUBLISHED: run STAGE=publish on the cheapest pod. This pod can go"
