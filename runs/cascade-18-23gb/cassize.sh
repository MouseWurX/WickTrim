#!/usr/bin/env bash
# The 18 GB and 22.6 GB Cascade files: every expert at one type (MXFP4 or Q5_0), everything else Q8_0, with learned rounding.
# There is nothing to plan. Each file is measured against the same types with llama.cpp's own rounding and importance matrix.
#   STAGE=make     stock files, the experts' input statistics, rounding, KLD on wikitext-2 and code, questions, speed, checks,
#                  and publishing if the checks pass
#   STAGE=publish  only if publishing failed: from what the first stage left in the work repository
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
mkdir -p "$OUT" "$W/files" "$W/making"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "CASCADE FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-nvidia/Nemotron-Labs-Cascade-3-30B-A3B}; HF_REV=${HF_REV:-69f8b672dd1512d2c3025183798d2276ef400c52}
WORK_REPO=${WORK_REPO:-MouseWurX/Nemotron-Cascade3-30B-WickTrim-work}; FOLDER=${FOLDER:-sizes}
REL_REPO=${REL_REPO:-MouseWurX/Nemotron-Labs-Cascade-3-30B-A3B-WickTrim-GGUF}   # the page; never created here
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=${KLD_REF_ON_CARD:-1} HF_HUB_ENABLE_HF_TRANSFER=1
AGAIN=(); JOBS=$(kc_threads); F=$W/files; REF=$W/ref-bf16.gguf; IM=$W/imatrix.gguf; SIZES=${SIZES:-18 23}; NEXP=${NEXP:-46}
type_of() { case $1 in 18) echo MXFP4;; 23) echo Q5_0;; *) return 1;; esac; }
name_of() { echo "Nemotron-Labs-Cascade-3-30B-A3B-WICK-$1GB-R-$(type_of "$1").gguf"; }
for s in $SIZES; do type_of "$s" > /dev/null || fail "SIZES: $s is not 18 or 23"; done; NS=$(wc -w <<< "$SIZES")
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
case "${STAGE:-}" in
  make) kc_plan tools=600 rehearse=300 fetch=600 convert=500 imatrix=400 hin=700 write=900 round=$((NS * 3600)); kc_plan_wrap score=$((NS * 1100)) save=$((200 + NS * 200));;
  publish) kc_plan fetch=400; kc_plan_wrap publish=200;;
  *) fail "STAGE is make or publish";;
esac
say "Cascade 3 30B, sizes $SIZES, stage $STAGE: $HF_MODEL @ $HF_REV"
get() { local d=$1; kc_download "$d" python3 "$K/regfetch.py" "$2" "$d" "${@:3}" >> "$OUT/download-$2.txt" 2>&1 || { tail -4 "$OUT/download-$2.txt"; return 1; }; }
put() { python3 "$K/put.py" "$WORK_REPO" "$1" "${@:2}" 2>"$OUT/put.err" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { tail -3 "$OUT/put.err"; fail "save to the work repo"; }; }

if [ "$STAGE" = publish ]; then
  kc_begin fetch; pip install -q "huggingface-hub>=2.4,<3" hf_transfer hf_xet > "$OUT/pip.log" 2>&1 || fail pip
  kc_have "$W/sizes.json" "$WORK_REPO" "$FOLDER/sizes.json" || fail "no sizes.json in $WORK_REPO/$FOLDER (the make stage saves it)"
  while read -r n h; do kc_have "$W/$n" "$WORK_REPO" "$FOLDER/$n" || fail "no $n in $WORK_REPO/$FOLDER"
    [ "$(sha256sum "$W/$n" | cut -d' ' -f1)" = "$h" ] || fail "$n is not the file that was measured"; done < <(python3 -c "import json; [print(f['name'], f['sha256']) for f in json.load(open('$W/sizes.json'))['files'].values() if f['verdict'] == 'pass']")
  kc_begin publish; python3 "$K/cassizepublish.py" "$REL_REPO" "$W/sizes.json" "$W" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail publish
  cp "$W/README-final.md" "$OUT/"; kc_end; say "CASCADE DONE: published on $REL_REPO"; exit 0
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
python3 "$K/cassizepublish.py" "$REL_REPO" --page 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the page"
build llama-quantize llama-imatrix llama-perplexity llama-bench llama-server || { tail -20 "$OUT/build.log"; fail build; }
kc_begin rehearse
RB=${ROUND_BATCH:-32}   # experts at a time through the rounding
if [ ! -f "$W/rehearsed" ]; then
  step "rehearsal: how long will the input sums and the rounding take on this card"
  get "$W/small" small "$HF_MODEL" "$HF_REV" || fail "small downloads"
  BYTES=$(python3 -c "import json; print(json.load(open('$W/small/model.safetensors.index.json'))['metadata']['total_size'])") || fail "brain size"
  # up to 4 sweeps, fewer when that is more than the cap leaves
  MH=$(awk -v l="$(kc_left)" -v n="$(kc_need wrap)" 'BEGIN { x = (l - 150 - n - 3400) / 3600; printf "%.2f", x < 0.1 ? 0.1 : x }')
  python3 "$TP/hess_rehearse.py" "$W/small/config.json" "$BYTES" "$W/small" "$W/rehearse" --chunks "${HIN_CHUNKS:-256}" --rows "${HIN_ROWS:-8}" --round-batch "$RB" --moe-layers 23 --round-times "$NS" --max-hours "$MH" --kind MXFP4 > "$OUT/rehearse.log" 2>&1; rc=$?
  rm -rf "${W:?}/rehearse"; grep -E "^rehearsal|^REHEARSAL" "$OUT/rehearse.log" | tee -a "$S"; [ $rc = 0 ] || { tail -8 "$OUT/rehearse.log"; fail "rehearsal (nothing big was downloaded)"; }
  read -r HI RO <<< "$(sed -n 's/^rehearsal: H_in [0-9.]* s a layer, \([0-9.]*\) h for .*, \([0-9.]*\) h for the brain$/\1 \2/p' "$OUT/rehearse.log" | tail -1)"
  [ -n "${RO:-}" ] || fail "the rehearsal gave no times"
  kc_measure hin "$(awk -v h="$HI" 'BEGIN { print h * 3600 + 120 }')"; kc_measure round "$(awk -v h="$RO" 'BEGIN { print h * 3600 + 120 }')"
  sed -n "s/^REHEARSAL OK sweeps //p" "$OUT/rehearse.log" > "$W/rehearsed"
fi
SW=${ROUND_SWEEPS:-$(cat "$W/rehearsed")}; kc_check_fit
step downloads; kc_begin fetch
get "$W/hf" brain "$HF_MODEL" "$HF_REV" || fail "download the brain"; get "$W/wiki" wiki || fail "download wikitext-2"; text
kc_quant_trial "$B/llama-quantize" "$U/gguf-py" Q5_0 || fail "could not time llama-quantize"
step "BF16 GGUF"; kc_begin convert; convert
step "importance matrix"; kc_begin imatrix
[ -s "$IM" ] || { "$B/llama-imatrix" --parse-special -m "$REF" -f "$W/text.txt" -c 2048 --chunks "${IM_CHUNKS:-64}" -ngl 99 -o "$IM.part" --output-format gguf > "$OUT/imatrix.log" 2>&1 && mv -f "$IM.part" "$IM"; } || { tail -5 "$OUT/imatrix.log"; fail imatrix; }
# the processors write the two stock files beside the input sums: the experts at one type, everything else Q8_0
RX='^blk\.[0-9]+\.ffn_(up|down)_exps\.weight$'; HS=$W/hess
writer() {
  local s T; for s in $SIZES; do T=$(type_of "$s"); [ -s "$F/STOCK-$s.gguf" ] && continue
    nice -n 5 "$B/llama-quantize" --imatrix "$IM" --tensor-type "ffn_(up|down)_exps=${T,,}" "$REF" "$W/making/STOCK-$s.gguf" Q8_0 "$KC_QUANT_THREADS" > "$OUT/quant-$s.log" 2>&1 || return 1
    python3 "$K/cassizereport.py" types "$W/making/STOCK-$s.gguf" "$T" "$NEXP" >> "$OUT/writer.log" 2>&1 && mv -f "$W/making/STOCK-$s.gguf" "$F/STOCK-$s.gguf" || return 1
  done
}
step "write the files on the processors, beside the input sums"; writer & WR=$!
kc_begin hin
if [ ! -f "$W/hess-done" ]; then
  step "input sums of the experts (forward only, the whole text once, layer by layer)"
  rm -rf "${W:?}/hess"; mkdir -p "$HS"
  python3 "$TP/hess_hf.py" --model "$W/hf" --text "$W/text.txt" --out "$HS" --chunks "${HIN_CHUNKS:-256}" --ctx 2048 --devices 1 --no-out --by-layer "${HIN_ROWS:-8}" --match-gguf "$REF" --only "$RX" > "$OUT/hess.log" 2>&1 || { tail -8 "$OUT/hess.log"; fail "input sums"; }
  [ "$(ls "$HS"/*_exps.weight.pt | wc -l)" = "$NEXP" ] || fail "the input sums do not hold $NEXP expert tensors"
  touch "$W/hess-done"; grep "chunks of 2048" "$OUT/hess.log" | tail -1 | tee -a "$S"; say "input sums: $(ls "$HS"/*.pt | wc -l) tensors"
fi
rm -rf "${W:?}/hf"
kc_begin write; wait "$WR" || { tail -4 "$OUT"/quant-*.log "$OUT/writer.log"; fail "write the files"; }; tee -a "$S" < "$OUT/writer.log"

bench() { "$B/llama-bench" -m "$F/$1.gguf" -p 512 -n 128 -ngl 99 -fa 1 -r 5 -o csv > "$OUT/$2" 2>"$OUT/$2.err" || { say "$1: llama-bench failed"; return 1; }; }
kc_begin round; step "round every expert, same types and bytes: sizes $SIZES, side by side on the card"
one() { [ -s "$F/R-$1.gguf" ] || python3 "$TP/iq_round.py" --ref "$REF" --file "$F/STOCK-$1.gguf" --hess "$HS" --out "$F/R-$1.gguf" --match "$RX" --sweeps "$SW" --batch "$RB" --report "$OUT/round-$1.json" > "$OUT/round-$1.log" 2>&1; }
# the rounding takes thousands of small steps on the card, so two at a time should finish sooner than one after the other; the plan counts them one by one
PIDS=(); for s in $SIZES; do one "$s" & PIDS+=("$!:$s"); done
for p in "${PIDS[@]}"; do s=${p#*:}; wait "${p%%:*}" || { say "size $s: the two side by side did not both finish, once more alone"; tail -3 "$OUT/round-$s.log"; AGAIN+=("$s"); }; done
for s in ${AGAIN[@]+"${AGAIN[@]}"}; do one "$s" || { tail -5 "$OUT/round-$s.log"; fail "round size $s"; }; done
tail -qn1 "$OUT"/round-*.log | tee -a "$S"
rm -rf "${W:?}/hess"
base() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
score() {  # score NAME...: both texts, speed and answers, a file at a time, so whatever is finished counts
  local N q; for N in "$@"; do
    base "$W/wiki/wiki-test.txt" kld "$N=$F/$N.gguf" && base "$W/code.txt" kld-code "$N=$F/$N.gguf" || { say "$N: no KLD"; tail -2 "$OUT/kld.log"; return 1; }
    python3 "$K/casask.py" "$B/llama-server" "$F/$N.gguf" "$OUT/complete-$N.txt" "$OUT/ask-$N.json" | sed "s/^/$N: /" | tee -a "$S"; [ -s "$OUT/ask-$N.json" ] || { say "$N: no answers"; return 1; }
    grep "^$N	" "$OUT/kld/kld.tsv" | tee -a "$S"; grep "^$N	" "$OUT/kld-code/kld.tsv" | sed 's/^/code: /' | tee -a "$S"
  done; }
kc_begin score; step score
# a size at a time, ours and stock's, so a run short of time still has a whole size
for s in $SIZES; do
  for N in "R-$s" "STOCK-$s"; do [ -s "$OUT/ask-$N.json" ] || score "$N" || fail "score $N"; done
  # one llama-bench run moves by up to 5% between runs on the same card (seen on Qwen 4), more than the 3% the gate allows: ours and stock take
  # turns, and the gate reads the middle one of the round-by-round ratios
  for i in 1 2 3 4 5 6 7; do O="R-$s STOCK-$s"; [ $((i % 2)) = 0 ] && O="STOCK-$s R-$s"; for N in $O; do bench "$N" "gate$i-$N.csv" || fail "speed of $N"; done; done
done
kc_begin save; step gate
python3 "$K/cassizereport.py" gate "$OUT" "$F" $SIZES | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail gate
[ "${DRY:-0}" = 1 ] && { kc_end; say "CASCADE DRY: nothing saved"; exit 0; }
GOOD=(); BAD=(); while read -r s v; do n=$(name_of "$s"); ln -sf "$(readlink -f "$F/R-$s.gguf")" "$W/$n"; if [ "$v" = pass ]; then GOOD+=("$W/$n"); else BAD+=("$W/$n"); fi
done < <(python3 -c "import json; [print(k, v['verdict'].split()[0]) for k, v in json.load(open('$OUT/sizes.json'))['files'].items()]")
if [ ${#GOOD[@]} -gt 0 ]; then
  step "on the page"
  if python3 "$K/cassizepublish.py" "$REL_REPO" "$OUT/sizes.json" "$W" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ]; then cp "$W/README-final.md" "$OUT/"; END="CASCADE DONE: published on $REL_REPO: ${GOOD[*]##*/}"
  else BAD+=("${GOOD[@]}"); END="CASCADE, NOT PUBLISHED: run STAGE=publish on the cheapest pod"; fi
else END="CASCADE: no file passed, page as it was"; fi
if [ ${#BAD[@]} -gt 0 ]; then step "save what is not on the page"; put "$FOLDER" "$OUT/sizes.json" "${BAD[@]}"; END="$END; in $WORK_REPO/$FOLDER: ${BAD[*]##*/}"; fi
kc_end; say "$END. This pod can go"
