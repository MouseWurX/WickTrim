#!/usr/bin/env bash
# The four Qwen 4 files, with learned rounding. The IQ3_XXS and IQ4_XS plans are those of the earlier Uncensored files; Q4_K_M and
# Q5_K_M are planned from the same price tables at the bytes of those stock files. The type lists are in types/. The prices were
# measured on the Uncensored version: Qwen's own weights differ from it in 78 weights, by about 5% each in the layers looked at.
#   STAGE=make     BF16 GGUF, importance matrix, then stock and our file at every size (quant_many.py)
#   STAGE=round    one H200: input statistics, learned rounding, KLD on wikitext-2 and code beside stock and beside ISTA DASLab's
#                  GSQ-RCO file ("IST" below), speed, short prompts, checks. What passes is published
#   STAGE=publish  only if publishing failed: from what the round stage left in the work repository
# Afterwards ../qwen4-joining replaced the small joining matrices in all four files.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"   # kc_plan, kc_opt, kc_download ... (kc_safety_start ran in the pod script)
mkdir -p "$OUT" "$W/files"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "QWEN4 FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-Qwen/Qwen4-35B-A3B}; HF_REV=${HF_REV:-c93e56b88723044caa5fb44d752795e41f7a0cc8}
IST=${IST:-ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF}; IST_REV=${IST_REV:-38e9fe264223145a2c0b52e77d569da0a1161e9f}; ID=IQ3_XXS
WORK_REPO=${WORK_REPO:-MouseWurX/Qwen4-35B-A3B-WickTrim-work}; FOLDER=${FOLDER:-regular}   # the repo is public; "regular" = Qwen's own model
REL_REPO=${REL_REPO:-MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF}   # the Uncensored page's new name; never created here
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=${KLD_REF_ON_CARD:-1} HF_HUB_ENABLE_HF_TRANSFER=1
JOBS=$(kc_threads); WEIGHTS=35000000000; F=$W/files; REF=$W/ref-bf16.gguf; IM=$W/imatrix.gguf
SIZES=${SIZES:-3 4 4K 5}; FILES=
type_of() { case $1 in 3) echo IQ3_XXS;; 4) echo IQ4_XS;; 4K) echo Q4_K_M;; 5) echo Q5_K_M;; *) return 1;; esac; }
for s in $SIZES; do T=$(type_of "$s") || fail "SIZES: $s is not 3, 4, 4K or 5"; FILES="$FILES STOCK-$T WICK-$s-$T"; done
NS=$(wc -w <<< "$SIZES"); FIRST=${SIZES%% *}; MORE=${SIZES#"$FIRST"}
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
# seconds. make: the quantizing numbers are replaced by this pod's own in the first minutes. round: the rehearsal replaces hin and the roundings
case "${STAGE:-}" in
  make) kc_plan tools=900 fetch=400 convert=700 imatrix=2400 write=5000; kc_plan_wrap save=300;;
  round) kc_plan tools=200 rehearse=300 fetch=900 convert=600 beside=1800 hin=1900 round$FIRST=2600; for s in $MORE; do kc_plan_extra "round$s=2600"; done; kc_plan_wrap score=$((NS * 800 - 500)) late=500 save=$((200 + NS * 150));;
  publish) kc_plan fetch=300; kc_plan_wrap publish=300;;
  *) fail "STAGE is make, round or publish";;
esac
say "Qwen 4 35B-A3B, Qwen's own weights, stage $STAGE: $HF_MODEL @ $HF_REV"
get() { local d=$1; kc_download "$d" python3 "$K/regfetch.py" "$2" "$d" "${@:3}" >> "$OUT/download-$2.txt" 2>&1 || { tail -4 "$OUT/download-$2.txt"; return 1; }; }
put() { python3 "$K/put.py" "$WORK_REPO" "$1" "${@:2}" 2>"$OUT/put.err" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { tail -3 "$OUT/put.err"; fail "save to the work repo"; }; }

if [ "$STAGE" = publish ]; then
  kc_begin fetch; pip install -q "huggingface-hub>=2.4,<3" hf_transfer hf_xet > "$OUT/pip.log" 2>&1 || fail pip
  R=$W/release; mkdir -p "$R"
  for f in files.json README.md qwen4-wikitext.svg; do kc_have "$R/$f" "$WORK_REPO" "$FOLDER/release/$f" || fail "no $f in $WORK_REPO/$FOLDER/release (the round stage saves it when a file passes)"; done
  python3 "$K/regpublish.py" "$REL_REPO" "$R" --dry 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "publish (nothing was uploaded)"
  while read -r n h; do kc_have "$R/$n" "$WORK_REPO" "$FOLDER/release/$n" || fail "$n from the work repo"
    [ "$(sha256sum "$R/$n" | cut -d' ' -f1)" = "$h" ] || fail "$n is not the file that was measured"; done < <(python3 -c "import json; [print(p['name'], p['sha256']) for p in json.load(open('$R/files.json'))]")
  [ "${DRY:-0}" = 1 ] && { say "QWEN4 DRY: nothing uploaded"; exit 0; }
  kc_begin publish; python3 "$K/regpublish.py" "$REL_REPO" "$R" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail publish
  cp "$R/README-final.md" "$OUT/"; kc_end; say "QWEN4 DONE: published on $REL_REPO"; exit 0
fi

step tools; kc_begin tools
# the make stage takes a pod with or without a card; a card only speeds up the importance matrix
CARD=; [ $STAGE != make ] || ! command -v nvcc >/dev/null || ! nvidia-smi -L >/dev/null 2>&1 || CARD=1
[ $STAGE = make ] || { nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
[ $STAGE = make ] || command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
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
  local gpu=(); [ $STAGE = make ] && [ -z "$CARD" ] || gpu=(-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. '))
  cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF "${gpu[@]}" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$U/build" -j "$JOBS" --target "$@" >"$OUT/build.log" 2>&1 && touch "$W/built"
}
convert() {
  [ -s "$REF" ] && return 0
  python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  [ -s "$REF" ] || { python3 "$U/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF"; } || { tail -5 "$OUT/convert.log"; fail convert; }
}
text() { python3 "$K/regtext.py" "$W/wiki/wiki-train.txt" "$W/bob/app" "$W/text.txt" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail text; }

if [ "$STAGE" = make ]; then
  build llama-quantize llama-imatrix || { tail -20 "$OUT/build.log"; fail build; }
  # how long will quantizing take HERE, before anything big is downloaded. The tensors a file shares with an earlier one are not made again
  kc_quant_trial "$B/llama-quantize" "$U/gguf-py" IQ3_XXS || fail "could not time llama-quantize"
  # a size's own stock file is all new, its WickTrim file shares about half. Timed at IQ3_XXS, the slowest type here; the others count for a third of it
  kc_measure write "$(kc_quant_secs $((WEIGHTS * (16 + (NS - 1) * 5) / 10)))"
  kc_check_fit
  step downloads; kc_begin fetch; get "$W/hf" brain "$HF_MODEL" "$HF_REV" || fail "download the brain"; get "$W/wiki" wiki || fail "download wikitext-2"; text
  step "BF16 GGUF"; kc_begin convert; convert; rm -rf "${W:?}/hf"
  step "importance matrix${CARD:+, with the card}"; kc_begin imatrix
  if ! { [ -s "$IM" ] || kc_have "$IM" "$WORK_REPO" "$FOLDER/imatrix.gguf"; }; then
    # it saves itself every 10 pieces, so on slow processors it may stop early and leave the time to the files. 40 pieces at least
    # with a card: the experts stay in the pod's memory, the rest is on the card, and big batches of expert work go over to it
    imx() { T=$(( $(kc_left) - $(kc_need must) + 2400 - 300 )); timeout -s KILL "$T" "$B/llama-imatrix" --parse-special -m "$REF" -f "$W/text.txt" -c 2048 --chunks "${IM_CHUNKS:-96}" --output-frequency 10 -t "$JOBS" "$@" -o "$IM" > "$OUT/imatrix.log" 2>&1; }
    rc=1; [ -z "$CARD" ] || { imx -ngl 99 --n-cpu-moe 999; rc=$?; }
    if [ $rc != 0 ] && [ $rc != 137 ]; then
      [ -z "$CARD" ] || { cp "$OUT/imatrix.log" "$OUT/imatrix-card.log"; say "imatrix: the card could not do it (imatrix-card.log); on the processors now"; rm -f "$IM"; }
      imx -ngl 0; rc=$?
    fi
    if [ $rc = 137 ] && [ -s "$IM" ]; then
      N=$(python3 -c "import gguf, sys; print(int(gguf.GGUFReader(sys.argv[1]).fields['imatrix.chunk_count'].contents()))" "$IM") || fail "imatrix (cut off while it was saving)"
      [ "$N" -ge "${IM_MIN:-40}" ] || fail "imatrix: only $N pieces in $((T / 60)) minutes"
      say "imatrix: stopped for time after $N of ${IM_CHUNKS:-96} pieces"
    elif [ $rc != 0 ]; then tail -5 "$OUT/imatrix.log"; fail imatrix; fi
    put "$FOLDER" "$IM"
  fi
  A=(); UP=; LAST=()
  kc_begin write
  for s in $SIZES; do
    # room: the files of the last two sizes are enough to copy tensors from; older ones go once they are uploaded
    if [ ${#LAST[@]} -ge 4 ]; then
      { [ -z "$UP" ] || wait "$UP"; } || fail "an upload"; UP=
      rm -f "${F:?}/${LAST[0]}.gguf" "${F:?}/${LAST[1]}.gguf"; LAST=("${LAST[@]:2}"); A=("${A[@]:4}")
    fi
    for N in "STOCK-$(type_of "$s")" "WICK-$s-$(type_of "$s")"; do step "write $N"
      python3 "$K/regtypes.py" lines "$K/types/$N.txt" "$W/$N.lines" && A+=(--file "$N=$W/$N.lines")
      python3 "$TP/quant_many.py" "$REF" "$IM" "$F" "$B/llama-quantize" "$KC_QUANT_THREADS" --extra token-embedding-type=q4_0 output-tensor-type=q6_K "${A[@]}" > "$OUT/quant_many-$N.log" 2>&1 || { tail -3 "$OUT/quant_many-$N.log"; fail "write $N"; }
      tail -1 "$OUT/quant_many-$N.log" | tee -a "$S"; cp "$F"/quant-*.log "$OUT/" 2>/dev/null
      python3 "$K/regtypes.py" check "$K/types/$N.txt" "$F/$N.gguf" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "types of $N"
      [ -z "$UP" ] || wait "$UP" || fail "an upload"   # the last file goes up while the next is written
      ( put "$FOLDER" "$F/$N.gguf" ) & UP=$!; LAST+=("$N"); du -sm "$W" 2>/dev/null | sed 's/\t.*/ MB in the work folder/' >> "$OUT/disk.txt"
    done
  done
  kc_begin save; wait "$UP" || fail "an upload"
  kc_end; say "QWEN4 MADE: files in $WORK_REPO/$FOLDER"; exit 0
fi

# STAGE=round. Are the make stage's files there? Asked before anything is paid for
python3 - "$WORK_REPO" "$FOLDER" $FILES <<'PY' || fail "the make stage's files are not all in the work repo"
import sys
from huggingface_hub import HfApi
have = {s.rfilename for s in HfApi().model_info(sys.argv[1]).siblings}; miss = [n for n in sys.argv[3:] if f"{sys.argv[2]}/{n}.gguf.sha256" not in have]
sys.exit(f"missing: {miss}" if miss else 0)
PY
RB=${ROUND_BATCH:-64}
( build llama-perplexity llama-bench llama-completion ) & BUILD=$!
kc_begin rehearse
if [ ! -f "$W/rehearsed" ]; then
  step "rehearsal: how long will the input sums and the rounding take on this card"
  get "$W/small" small "$HF_MODEL" "$HF_REV" || fail "small downloads"
  BYTES=$(python3 -c "import json; print(json.load(open('$W/small/model.safetensors.index.json'))['metadata']['total_size'])") || fail "brain size"
  ok=0
  for T in $(seq "$NS" -1 1); do   # as many rounded sizes as the cap allows, the first size at least
    MH=$(awk -v l="$(kc_left)" -v n="$(kc_need wrap)" -v t=$T 'BEGIN { x = (l - 150 - n - 1900) / 3600; m = 0.6 + 0.85 * t; printf "%.2f", (x > m ? m : x < 0.1 ? 0.1 : x) }')
    PYTHONPATH=$U/gguf-py python3 "$TP/hess_rehearse.py" "$W/small/config.json" "$BYTES" "$W/small" "$W/rehearse" --chunks "${HIN_CHUNKS:-128}" --rows "${HIN_ROWS:-8}" --round-batch "$RB" --round-times $T --max-hours "$MH" --also IQ4_XS,Q5_K > "$OUT/rehearse-$T.log" 2>&1 && ok=1
    cp "$W/rehearse/hess.log" "$OUT/rehearse-hess.log" 2>/dev/null; rm -rf "${W:?}/rehearse"; grep -E "^rehearsal|^REHEARSAL" "$OUT/rehearse-$T.log" | tee -a "$S"
    [ $ok = 1 ] && break; grep -q "is over --max-hours" "$OUT/rehearse-$T.log" || break   # anything but time does not get better with fewer sizes
  done
  [ $ok = 1 ] || { tail -8 "$OUT/rehearse-$T.log"; fail "rehearsal (nothing big was downloaded)"; }
  read -r HI RO <<< "$(sed -n 's/^rehearsal: H_in [0-9.]* s a layer, \([0-9.]*\) h for .*, \([0-9.]*\) h for the brain$/\1 \2/p' "$OUT/rehearse-$T.log" | tail -1)"
  [ -n "${RO:-}" ] || fail "the rehearsal gave no times"
  kc_measure hin "$(awk -v h="$HI" 'BEGIN { print h * 3600 + 120 }')"
  took() { local h; h=$(sed -n "s/^rehearsal: $1 rounds in \([0-9.]*\) h.*/\1/p" "$OUT/rehearse-$T.log"); awk -v h="${h:-0}" -v r="$RO" -v t="$T" 'BEGIN { x = r / t; print (h > 0 ? h : x) * 3600 + 60 }'; }
  for s in $SIZES; do case $s in 3) k=IQ3_XXS;; 5) k=Q5_K;; *) k=IQ4_XS;; esac; kc_measure "round$s" "$(took $k)"; done
  sed -n "s/^REHEARSAL OK sweeps //p" "$OUT/rehearse-$T.log" > "$W/rehearsed"
fi
SW=${ROUND_SWEEPS:-$(cat "$W/rehearsed")}
kc_check_fit
step "downloads"; kc_begin fetch
get "$W/hf" brain "$HF_MODEL" "$HF_REV" || fail "download the brain"; get "$W/wiki" wiki || fail "download wikitext-2"; text
for N in $FILES; do kc_have "$F/$N.gguf" "$WORK_REPO" "$FOLDER/$N.gguf" || fail "$N from the work repo"; done
for s in $SIZES; do ln -sf "WICK-$s-$(type_of "$s").gguf" "$F/WICK-$s.gguf"; done
get "$W/ist" ist "$IST" "$IST_REV" "$ID" & ISTP=$!   # beside the conversion; the run does not need it
wait $BUILD || { tail -20 "$OUT/build.log"; fail build; }
step "BF16 GGUF"; kc_begin convert; convert
base() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
score() {  # score NAME...: both texts, speed and answers, a file at a time, so whatever is finished counts
  local N q; for N in "$@"; do
    base "$W/wiki/wiki-test.txt" kld "$N=$F/$N.gguf" && base "$W/code.txt" kld-code "$N=$F/$N.gguf" || { say "$N: no KLD"; tail -2 "$OUT/kld.log"; return 1; }
    "$B/llama-bench" -m "$F/$N.gguf" -p 512 -n 128 -ngl 99 -fa 1 -r 3 -o csv > "$OUT/bench-$N.csv" 2>"$OUT/bench-$N.err" || { rm -f "$OUT/bench-$N.csv"; say "$N: llama-bench failed"; }
    for q in "The capital of France is" "Two plus two equals"; do
      printf '%s\t%s\n' "$q" "$("$B/llama-completion" -m "$F/$N.gguf" -c 4096 -p "$q" -n 12 --temp 0 -no-cnv --no-display-prompt -ngl 99 2>/dev/null | tr '\n\t' '  ' | head -c 120)"
    done > "$OUT/complete-$N.txt"; sed "s/^/$N: /" "$OUT/complete-$N.txt" | tee -a "$S"
    grep "^$N	" "$OUT/kld/kld.tsv" | tee -a "$S"; grep "^$N	" "$OUT/kld-code/kld.tsv" | sed 's/^/code: /' | tee -a "$S"
  done; }
CODED='(attn_qkv_gate|attn_q|attn_k|attn_v|attn_output|ssm_out|ffn_(gate|up|down)_(exps|shexp))'
NL=$(python3 -c "import json; c = json.load(open('$W/hf/config.json')); print(c.get('text_config', c)['num_hidden_layers'])") || fail layers
RX="^blk\\.($(seq -s '|' 0 $((NL - 1))))\\.$CODED\\.weight\$"
beside() {  # their file as published, then their layers with our word tables and head, so that only the layers differ
  wait_ist || return 1
  local I=$W/ist/Qwen4-35B-A3B-GSQ-RCO-$ID-00001-of-00002.gguf
  ln -sf "$W/ist/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" "$W/ist/Qwen4-35B-A3B-GSQ-RCO-$ID-00002-of-00002.gguf"
  # llama.cpp finds the second part by the first one's own name, so the link stays beside it
  base "$W/wiki/wiki-test.txt" kld "IST=$I" && base "$W/code.txt" kld-code "IST=$I" || return 1
  "$B/llama-bench" -m "$I" -p 512 -n 128 -ngl 99 -fa 1 -r 3 -o csv > "$OUT/bench-IST.csv" 2>/dev/null
  python3 "$TP/gguf_mix.py" "$F/WICK-3-IQ3_XXS.gguf" "$F/IST-SAME-REST.gguf" --take "$I=$RX" > "$OUT/ist-mix.log" 2>&1 && score IST-SAME-REST || say "WARNING: IST's layers could not go beside our tables (ist-mix.log)"
}
wait_ist() { while kill -0 $ISTP 2>/dev/null; do sleep 3; done; [ -s "$W/ist/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf" ]; }
# WICK-AT-IST: our plan at the exact size of IST's file, ordinary rounding, left by an earlier run and still on its way up to the work repo when this
# starts. Something looks for it every few minutes and fetches it beside the card's work; between steps late_ist scores it once it is here. Nothing
# waits for the upload; the time for its score is kept free (step late) until it is scored
LATE=WICK-AT-IST; LATE_AT=$FOLDER/WICK-AT-IST-IQ3_XXS.gguf
late_there() { python3 -c "import sys; from huggingface_hub import HfApi; a = HfApi(); sys.exit(not all(a.file_exists(sys.argv[1], sys.argv[2] + x) for x in ('', '.sha256')))" "$WORK_REPO" "$LATE_AT" 2>/dev/null; }
late_get() {  # nothing waits for this one, so when it is slow it is dropped after 30 minutes; kc_download would stop the whole run
  local d=$F/.late rc; date -u +%FT%TZ > "$W/late-coming"; mkdir -p "$d"
  timeout 1800 python3 "$KC/have.py" "$d" "$WORK_REPO" "$LATE_AT" >> "$OUT/have.log" 2>&1 && mv -f "$d/$LATE_AT" "$F/$LATE.gguf"; rc=$?
  rm -rf "${d:?}"; rm -f "$W/late-coming"; return $rc
}
late_look() {
  local try=0; while [ $try -lt 3 ]; do
    if late_there; then late_get && return 0; try=$((try + 1)); fi
    sleep "${LATE_TICK:-180}"
  done; echo "$LATE: three downloads failed (have.log)"
}
late_stop() { local k; for k in $(kc_descendants "$LATEP") "$LATEP"; do kill "$k" 2>/dev/null; done; }
late_ist() {  # late_ist [last]: score it if it is here. At the last call a download that has begun, or can begin now, gets up to 15 minutes, if the cap allows
  local t; [ ! -e "$W/late-done" ] || return 0
  if [ "${1:-}" = last ]; then
    if [ ! -s "$F/$LATE.gguf" ] && [ ! -e "$W/late-coming" ] && late_there; then late_stop; late_get & LATEP=$!; sleep 1; fi
    t=$(( $(date +%s) + ${LATE_WAIT:-900} ))
    while [ -e "$W/late-coming" ] && kill -0 "$LATEP" 2>/dev/null && [ "$(date +%s)" -lt $t ] && [ "$(kc_left)" -gt $(( $(kc_need wrap) + 300 )) ]; do sleep 5; done
    late_stop
  fi
  if [ -s "$F/$LATE.gguf" ]; then
    kc_begin late; step "score $LATE, which is here now"; score "$LATE" || say "WARNING: $LATE was not fully scored"; kc_end; touch "$W/late-done"
  elif [ "${1:-}" = last ]; then kc_begin late; kc_end; say "$LATE did not come to $WORK_REPO/$LATE_AT in time; the card compares without it"; fi
}
# first of all, on the card at once: IST's file, then the stock and unrounded files of the size it is compared with. None of it needs the rounding, and
# all of it has to be scored anyway, so no later trouble can lose the comparison (a head-to-head run spent its whole cap before its first score)
kc_begin beside; step "score IST's file, and the first size before rounding"
late_look & LATEP=$!
beside || say "WARNING: IST's file was not fully scored (kld.log, ist-mix.log)"
score "STOCK-$(type_of "$FIRST")" "WICK-$FIRST" || fail "score the first size"
late_ist
HS=$W/hess
kc_begin hin
if [ ! -f "$W/hess-done" ]; then
  step "input sums of every planned tensor (forward only, the whole text once, layer by layer)"
  rm -rf "${W:?}/hess"; mkdir -p "$HS"
  python3 "$TP/hess_hf.py" --model "$W/hf" --text "$W/text.txt" --out "$HS" --chunks "${HIN_CHUNKS:-128}" --ctx 2048 --devices 1 --no-out --by-layer "${HIN_ROWS:-8}" --match-gguf "$REF" --only "$RX" > "$OUT/hess.log" 2>&1 || { tail -8 "$OUT/hess.log"; fail "input sums"; }
  touch "$W/hess-done"; grep "chunks of 2048" "$OUT/hess.log" | tail -1 | tee -a "$S"; say "input sums: $(ls "$HS"/*.pt | wc -l) tensors"
fi
rm -rf "${W:?}/hf"
same_size() { [ "$(stat -Lc %s "$F/R-$1.gguf")" = "$(stat -Lc %s "$F/WICK-$1.gguf")" ]; }
rnd() { [ -s "$F/R-$1.gguf" ] || python3 "$TP/iq_round.py" --ref "$REF" --file "$F/WICK-$1.gguf" --hess "$HS" --out "$F/R-$1.gguf" --match "$RX" --batch "$RB" --sweeps "$SW" --report "$OUT/round-$1.json" > "$OUT/round-$1.log" 2>&1; }
kc_begin "round$FIRST"; step "round WICK-$FIRST (same types, same bytes)"; rnd "$FIRST" || { tail -8 "$OUT/round-$FIRST.log"; fail "round WICK-$FIRST"; }
tail -1 "$OUT/round-$FIRST.log" | tee -a "$S"; same_size "$FIRST" || fail "R-$FIRST is not the size of WICK-$FIRST"
score "R-$FIRST" || fail "score R-$FIRST"
late_ist
# the other sizes' rounding is extra: without it a size is published as llama-quantize wrote it, if it passes
for s in $MORE; do
  late_ist; kc_begin "round$s"; step "round WICK-$s, if there is time"
  kc_opt "round$s" "$(awk -F'\t' -v n="round$s" '$1 == n { print $2 }' "$KC_STEPS")" rnd "$s" && same_size "$s"; rc=$?
  if [ $rc = 0 ]; then tail -1 "$OUT/round-$s.log" | tee -a "$S"; else rm -f "$F/R-$s.gguf" "$F/R-$s.gguf.part"; say "WICK-$s keeps ordinary rounding ($([ $rc = 75 ] && echo "no time" || echo "rounding failed, round-$s.log"))"; fi
done
rm -rf "${W:?}/hess"
late_ist
kc_begin score
for s in $MORE; do step "score size $s"
  score $([ -s "$F/R-$s.gguf" ] && echo "R-$s") "STOCK-$(type_of "$s")" "WICK-$s" || say "size $s was not fully scored"
done
kc_end; late_ist last
kc_begin save; step gate
  python3 - "IST=$W/ist/Qwen4-35B-A3B-GSQ-RCO-$ID-00001-of-00002.gguf" "IST-SAME-REST=$F/IST-SAME-REST.gguf" "WICK-AT-IST=$F/WICK-AT-IST.gguf" "R-3=$F/R-3.gguf" "WICK-3=$F/WICK-3.gguf" <<'PY' | tee "$OUT/bytes.tsv"
import os, sys
import gguf
for a in sys.argv[1:]:
    n, p = a.split("=", 1)
    if os.path.exists(p): print(f"{n}\t{sum(int(t.n_bytes) for t in gguf.GGUFReader(p).tensors if not t.name.startswith('per_layer_token_embd'))}")
PY
python3 "$K/reggate.py" "$OUT" "$F" "$TP" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail gate
[ "$(cat "$OUT/release.json")" != "{}" ] || { kc_end; say "QWEN4 DONE: nothing passed, nothing to publish"; exit 0; }
python3 "$K/regcard.py" "$OUT" "$F" "$TP" "$K" "$ENGINE_SHA" "$HF_REV" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail card
[ "${DRY:-0}" = 1 ] && { kc_end; say "QWEN4 DRY: card made, nothing saved"; exit 0; }
step "publish what passed: the page's new name, files, graph and card"; R=$W/release; mkdir -p "$R"; cp "$OUT"/release/* "$R/"
while read -r a n; do ln -sf "$(readlink -f "$F/$a")" "$R/$n"; done < <(python3 -c "import json; [print(p['from'], p['name']) for p in json.load(open('$OUT/release/files.json'))]")
if python3 "$K/regpublish.py" "$REL_REPO" "$R" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ]; then cp "$R/README-final.md" "$OUT/"; kc_end; say "QWEN4 DONE: published on $REL_REPO"; exit 0; fi
say "the page was not updated; saving the files and the card in the work repo for STAGE=publish"
put "$FOLDER/release" "$R"/*.gguf "$R/README.md" "$R/qwen4-wikitext.svg" "$R/panel.json" "$R/files.json"
kc_end; say "QWEN4 ROUNDED, NOT PUBLISHED: run STAGE=publish on the cheapest pod. This pod can go"
