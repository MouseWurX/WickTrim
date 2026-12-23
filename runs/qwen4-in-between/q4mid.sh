#!/usr/bin/env bash
# Four sizes of Qwen 4 between our 3- and 4-bit files: 24.08, 25.09, 27.24 and 29.40 GB (study 35 in docs/studies.md), on one H200. All have learned rounding,
# and the joining matrices of study 24. The upload helpers (put.py, midpublish.py) are left out. The "word table" is the n-gram table.
#   budget   the planned matrices get exactly the bytes ISTA DASLab spend on them in IQ2_S, Q2_K_XL, IQ3_S and Q3_K_XL
#   pieces   what our published IQ3_XXS and IQ4_XS files already hold rounded is taken from them; 63 billion weights at four more types are written by
#            llama-quantize and rounded here, each piece (a type, 8 layers) once for every size that uses it, and saved in the work repo as it is finished
#   score    wikitext-2 and code against BF16, beside stock files of about the same size with the same joining matrices, and the GSQ-RCO files of those sizes
#            with one word table; 10 questions and 4 long replies, kept; write speed in turns with stock
#   gate     midreport.py. What passes goes on the page; what does not is kept in the work repo with its scores and replies. Nothing is deleted
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
mkdir -p "$OUT" "$W/files"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "QWEN4 MID FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-Qwen/Qwen4-35B-A3B}; HF_REV=${HF_REV:-c93e56b88723044caa5fb44d752795e41f7a0cc8}
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
WORK_REPO=${WORK_REPO:-MouseWurX/Qwen4-35B-A3B-WickTrim-work}; FOLDER=${FOLDER:-middle}; PAGE=${PAGE:-MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF}
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1
F=$W/files; REF=$W/ref-bf16.gguf; IM=$W/imatrix.gguf; T8=$F/table.gguf; HS=$W/hess; SIZES="29 27 25 24"
Q=Qwen4-35B-A3B; O="MouseWurX/$Q-WickTrim-GGUF fbda0628824f06604d59759d27618efe899931c0 $Q-WICK"; I="ISTA-DASLab/$Q-GSQ-RCO-GGUF 5b8788d17dd22efd7ba0b78c05ac2d02ce35a121"; X="Xylolabs/$Q-GSQ-RCO-GGUF ec3075dfd97891115025819b598a5a5b23066167 $Q-GSQ-RCO"
# their Q2_K_XL and Q3_K_XL files were scored the same way on Dec 22 (q4gsq-kit); rivals.tsv has those numbers
PUB=("PAGE-4 $O-4-R-IQ4_XS.gguf 31071809632" "table $I ngram/$Q-ngram-Q8_0.gguf 21760487616" "ISTA-IQ3_S $I $Q-GSQ-RCO-IQ3_S-00001-of-00002.gguf 16613949728" "ISTA-IQ2_S $I $Q-GSQ-RCO-IQ2_S-00001-of-00002.gguf 13386391840"
     "XYLO-IQ3_S $X-IQ3_S.gguf 16613163264" "XYLO-IQ2_S $X-IQ2_S.gguf 13385580800")
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
get() { local d=$1; kc_download "$d" python3 "$K/regfetch.py" "$2" "$d" "${@:3}" >> "$OUT/download-$2.txt" 2>&1 || { tail -4 "$OUT/download-$2.txt"; return 1; }; }
fetch() {  # fetch NAME URL SHA: a shallow checkout at $W/NAME
  local d="${W:?}/${1:?}"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD
}
put() { python3 "$K/put.py" "$WORK_REPO" "$FOLDER" "$@" 2>>"$OUT/put.err" | tee -a "$OUT/saved.txt"; [ "${PIPESTATUS[0]}" = 0 ]; }
kc_plan tools=460 rehearse=420 fetch=800 convert=600 base=420 hin=620 round=6200
kc_plan_extra table=520 rivals=560 before=150
kc_plan_wrap files=1250 stock=900 speed=700 save=900
say "Qwen 4, four sizes between IQ2 and Q4: $HF_MODEL @ $HF_REV"

step tools; kc_begin tools; JOBS=$(kc_threads)
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-140000}" ] || fail "the card is not an H200: the input sums need 130 GB"
[ $(( $(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9) + $(du -s -BG "$W" | cut -f1 | tr -dc 0-9) )) -ge "${MIN_GB:-800}" ] || fail "under 800 GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
python3 -c 'import torch; assert torch.cuda.is_available()' || [ "${NO_CUDA_OK:-0}" = 1 ] || fail "torch does not see the card"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
pip install -q -c "$W/pip-keep.txt" numpy sentencepiece protobuf safetensors "transformers==5.26.0" accelerate "huggingface-hub>=2.4,<3" hf_xet tiktoken blobfile "jinja2>=3.1.6" >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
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
    cmake --build "$U/build" -j "$JOBS" --target llama-quantize llama-perplexity llama-bench llama-server >"$OUT/build.log" 2>&1 && touch "$W/built"
}
build || { tail -20 "$OUT/build.log"; fail build; }
# the page as it is now, and that its card can take the new rows, before anything is paid for
python3 "$K/midpublish.py" "$PAGE" look 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the page's card"

kc_begin rehearse; step "rehearsal: how long the input sums, the rounding and llama-quantize take on this pod"
kc_quant_trial "$B/llama-quantize" "$U/gguf-py" IQ3_S || fail "could not time llama-quantize"
RB=${ROUND_BATCH:-64}
if [ ! -f "$W/rehearsed" ]; then
  get "$W/small" small "$HF_MODEL" "$HF_REV" || fail "small downloads"
  BYTES=$(python3 -c "import json; print(json.load(open('$W/small/model.safetensors.index.json'))['metadata']['total_size'])") || fail "brain size"
  MH=$(awk -v l="$(kc_left)" -v n="$(kc_need wrap)" 'BEGIN { x = (l - 150 - n - 2000) / 3600; printf "%.2f", (x > 3 ? 3 : x < 0.1 ? 0.1 : x) }')
  # 62.8 billion weights, 1.87 times the brain's planned ones
  python3 "$TP/hess_rehearse.py" "$W/small/config.json" "$BYTES" "$W/small" "$W/rehearse" --chunks "${HIN_CHUNKS:-128}" --rows "${HIN_ROWS:-8}" --round-batch "$RB" --round-times 1.87 --max-hours "$MH" --also IQ2_S,IQ3_S,IQ2_XXS > "$OUT/rehearse.log" 2>&1; rc=$?
  cp "$W/rehearse/hess.log" "$OUT/rehearse-hess.log" 2>/dev/null; rm -rf "${W:?}/rehearse"; grep -E "^rehearsal|^REHEARSAL" "$OUT/rehearse.log" | tee -a "$S"
  [ $rc = 0 ] || { tail -8 "$OUT/rehearse.log"; fail "rehearsal (nothing big was downloaded)"; }
  sed -n "s/^REHEARSAL OK sweeps //p" "$OUT/rehearse.log" > "$W/rehearsed"
fi
if [ -s "$OUT/rehearse.log" ]; then
  took() { sed -n "s/^rehearsal: $1 rounds in \([0-9.]*\) h.*/\1/p" "$OUT/rehearse.log" | tail -1; }
  R3=$(sed -n 's/^rehearsal: H_in .*, \([0-9.]*\) h for the brain$/\1/p' "$OUT/rehearse.log" | tail -1); HI=$(sed -n 's/^rehearsal: H_in [0-9.]* s a layer, \([0-9.]*\) h for .*/\1/p' "$OUT/rehearse.log" | tail -1)
  kc_measure hin "$(awk -v h="$HI" 'BEGIN { print h * 3600 + 120 }')"
  kc_measure round "$(awk -v a="$R3" -v b="$(took IQ2_S)" -v c="$(took IQ3_S)" -v d="$(took IQ2_XXS)" 'BEGIN { print 3600 * (a / 1.87 * 17.7 + b * 14.8 + c * 18.3 + d * 12.1) / 33.6 + 400 }')"
fi
SW=${ROUND_SWEEPS:-$(cat "$W/rehearsed")}
# llama-quantize works beside the card: the new pieces (63 billion weights) while the reference and the sums run, then stock's (134 billion, half at quick types)
say "llama-quantize beside the card's work: about $(( $(kc_quant_secs 63000000000) / 60 )) min for the new pieces, $(( $(kc_quant_secs 85000000000) / 60 )) for the stock files"
kc_check_fit

step downloads; kc_begin fetch
get "$W/wiki" wiki || fail "download wikitext-2"
python3 "$K/regtext.py" "$W/wiki/wiki-train.txt" "$W/bob/app" "$W/text.txt" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail text
kc_have "$IM" "$WORK_REPO" regular/imatrix.gguf || fail "the importance matrix from $WORK_REPO"
get "$W/hf" brain "$HF_MODEL" "$HF_REV" || fail "download the brain"
link() {  # ISTA's model files are part 1 of 2, and the engine finds part 2, the word table, beside them under its own name
  case $1 in ISTA-*) mkdir -p "$F/$1"; mv -f "$F/$1.part" "$F/$1/$2"; ln -sf "$T8" "$F/$1/${2/00001-of/00002-of}"; ln -sf "$F/$1/$2" "$F/$1.gguf";; *) mv -f "$F/$1.part" "$F/$1.gguf";; esac; }
rm -f "$W/get-failed"; pub() { read -r n r v f b <<< "$1"; [ -e "$F/$n.gguf" ] && return 0; get "$W/pub/$n" file "$r" "$v" "$f" && mv -f "$W/pub/$n/$f" "$F/$n.part" && [ "$(stat -c %s "$F/$n.part")" = "$b" -o "${DRY:-0}" = 2 ] && link "$n" "$f"; }
pub "PAGE-3 $O-3-R-IQ3_XXS.gguf 26092482656" || fail "download our 3-bit file"
( for x in "${PUB[@]}"; do pub "$x" || { touch "$W/get-failed"; exit 1; }; done ) & GET=$!
wait_file() { while [ ! -e "$F/$1.gguf" ]; do [ ! -e "$W/get-failed" ] && kill -0 "$GET" 2>/dev/null || { [ -e "$F/$1.gguf" ] && return 0; return 1; }; sleep 5; done; }
step "BF16 GGUF, the reference"; kc_begin convert
if [ ! -s "$REF" ]; then
  python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  { python3 "$U/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF"; } || { tail -5 "$OUT/convert.log"; fail convert; }
fi
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
piece() {  # piece JOB OUT: its tensors as llama-quantize writes them
  local n=$W/slice-$1; [ -s "$2" ] && return 0
  python3 "$K/mid.py" names "$1" "$n.lines" && python3 "$K/mid.py" slice "$REF" "$n.gguf" "$n.lines" &&
    nice -n 5 "$B/llama-quantize" --imatrix "$IM" --tensor-type-file "$n.lines" "$n.gguf" "$2.part" Q8_0 "$KC_QUANT_THREADS" >> "$OUT/quant.log" 2>&1 && mv -f "$2.part" "$2"; local rc=$?
  rm -f "$n.gguf" "$n.lines"; return $rc
}
mapfile -t POOL < <(python3 "$K/mid.py" jobs); [ ${#POOL[@]} -ge 15 ] || fail "the plans"
rm -f "$W/write-failed"
( for j in "${POOL[@]}"; do [ -s "$F/R-$j.gguf" ] || kc_have "$F/R-$j.gguf" "$WORK_REPO" "$FOLDER/R-$j.gguf" >/dev/null || piece "$j" "$F/P-$j.gguf" || { echo "$j" > "$W/write-failed"; exit 1; }; touch "$W/ready-$j"; done
  for s in $SIZES; do for b in 0 1 2 3 4; do piece "stock-$s-$b" "$F/stock-$s-$b.gguf" || { echo "stock-$s-$b" > "$W/write-failed"; exit 1; }; done; touch "$W/ready-stock-$s"; done ) & WR=$!
wait_piece() { while [ ! -e "$W/ready-$1" ]; do [ ! -e "$W/write-failed" ] && kill -0 "$WR" 2>/dev/null || { [ -e "$W/ready-$1" ] && return 0; tail -3 "$OUT/quant.log"; return 1; }; sleep 3; done; }

kld() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
score() {  # score NAME FILE [table]: both texts. "table": with ISTA's 8-bit word table, and the log must say it was used
  local N=$1 f t; f=$(readlink -f "$2"); [ -z "${3:-}" ] || export LLAMA_ARG_SHARD=$T8 LLAMA_ARG_LOG_VERBOSITY=4
  kld "$W/wiki/wiki-test.txt" kld "$N=$f" && kld "$W/code.txt" kld-code "$N=$f"; unset LLAMA_ARG_SHARD LLAMA_ARG_LOG_VERBOSITY
  for t in kld kld-code; do
    grep -q "^$N	" "$OUT/$t/kld.tsv" || { say "$N: no score ($t.log)"; tail -3 "$OUT/$t/kld-$N.log" 2>/dev/null; return 1; }
    [ -z "${3:-}" ] || grep -qE "per_layer_token_embd.weight' overridden by|appended extra GGUF shard" "$OUT/$t/kld-$N.log" || { say "$N: the engine did not take the table"; return 1; }
    grep "^$N	" "$OUT/$t/kld.tsv" | sed "s/^/$([ $t = kld ] && echo wiki || echo code): /" | tee -a "$S"
  done
}
ask() { python3 "$K/q4ask.py" "$B/llama-server" "$F/$1.gguf" "$OUT/ask-$1.json" 2>"$OUT/ask-$1.err" | sed "s/^/$1: /" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { say "$1: the questions did not run"; tail -2 "$OUT/ask-$1.err"; return 1; }; }
build_file() {  # build_file NAME PLAN: our published 3-bit file with this plan's matrices put in, so word tables, joining matrices, head and routers are the same everywhere
  local t; mapfile -t t < <(python3 "$K/mid.py" takes "$2" "$F"); [ ${#t[@]} -gt 1 ] || return 1
  [ -s "$F/$1.gguf" ] || python3 "$TP/gguf_mix.py" "$F/PAGE-3.gguf" "$F/$1.gguf" "${t[@]}" >> "$OUT/mix.log" 2>&1 || { tail -3 "$OUT/mix.log"; return 1; }
  local z; z=$(python3 "$K/mid.py" check "$2" "$F/$1.gguf" "$F/PAGE-3.gguf") || return 1; { grep -v "^$1	" "$OUT/sizes.tsv" 2>/dev/null; printf '%s\t%s\n' "$1" "$z"; } > "$W/sizes.new"; mv -f "$W/sizes.new" "$OUT/sizes.tsv"
}
step "the reference's odds on both texts, and our 3-bit file as a control"; kc_begin base
kld "$W/wiki/wiki-test.txt" kld && kld "$W/code.txt" kld-code || { tail -5 "$OUT/kld/base.log"; fail "the reference in Lamplight"; }
score PAGE-3 "$F/PAGE-3.gguf" || fail "score our 3-bit file"
python3 "$K/midreport.py" control "$OUT" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || [ "${DRY:-0}" = 2 ] || fail "the control: nothing here would compare with the page"

kc_begin hin
if [ ! -f "$W/hess-done" ]; then
  step "input sums of every planned matrix"; rm -rf "${W:?}/hess"; mkdir -p "$HS"
  NL=$(python3 -c "import json; c = json.load(open('$W/hf/config.json')); print(c.get('text_config', c)['num_hidden_layers'])") || fail layers
  RX="^blk\\.($(seq -s '|' 0 $((NL - 1))))\\.(attn_qkv_gate|attn_q|attn_k|attn_v|attn_output|ssm_out|ffn_(gate|up|down)_(exps|shexp))\\.weight\$"
  python3 "$TP/hess_hf.py" --model "$W/hf" --text "$W/text.txt" --out "$HS" --chunks "${HIN_CHUNKS:-128}" --ctx 2048 --devices 1 --no-out --by-layer "${HIN_ROWS:-8}" --match-gguf "$REF" --only "$RX" > "$OUT/hess.log" 2>&1 || { tail -8 "$OUT/hess.log"; fail "input sums"; }
  touch "$W/hess-done"; say "input sums: $(ls "$HS"/*.pt | wc -l) matrices"
fi
rm -rf "${W:?}/hf"

kc_begin round; step "our rounding, ${#POOL[@]} pieces"; T1=$(date +%s); n=0; SECS=400; LEFT=""; UP=
for j in "${POOL[@]}"; do
  wait_piece "$j" || fail "write piece $j"
  [ -s "$F/R-$j.gguf" ] && { say "piece $j: rounded before, taken from the work repo"; continue; }
  [ $(( SECS + $(kc_reserve) )) -le "$(kc_left)" ] || { LEFT="$LEFT $j"; continue; }
  python3 "$TP/iq_round.py" --ref "$REF" --file "$F/P-$j.gguf" --hess "$HS" --out "$F/R-$j.gguf" --batch "$RB" --sweeps "$SW" --report "$OUT/round-$j.json" > "$OUT/round-$j.log" 2>&1 || { tail -5 "$OUT/round-$j.log"; fail "round piece $j"; }
  echo "piece $j: $(tail -1 "$OUT/round-$j.log")" | tee -a "$S"; n=$((n + 1)); SECS=$(( ($(date +%s) - T1) / n * 14 / 10 ))
  [ "${DRY:-0}" != 0 ] || { [ -z "$UP" ] || wait "$UP" || say "WARNING: a rounded piece was not saved (put.err)"; put "$F/R-$j.gguf" >/dev/null & UP=$!; }
  [ $n = 5 ] && kc_measure round $(( ($(date +%s) - T1) * ${#POOL[@]} / 5 ))
done
[ -z "$LEFT" ] || say "OUT OF TIME: pieces$LEFT keep the ordinary rounding"
rm -rf "${W:?}/hess"

kc_begin files; step "the four files"; wait_file PAGE-4 || fail "download our 4-bit file"
sed -i "/^OURS-/d" "$OUT"/kld/kld.tsv "$OUT"/kld-code/kld.tsv; rm -f "$F"/OURS-*.gguf
for s in $SIZES; do build_file "OURS-$s" "$s" && score "OURS-$s" "$F/OURS-$s.gguf" || fail "size $s"; ask "OURS-$s" || true; done
kc_begin stock; step "stock files of about the same size, with the same joining matrices"
for s in $SIZES; do
  wait_piece "stock-$s" && build_file "STOCK-$s" "stock-$s" && score "STOCK-$s" "$F/STOCK-$s.gguf" || { say "stock $s was not scored"; continue; }; rm -f "$F/stock-$s"-*.gguf
  [ "$s" != 24 ] || ask "STOCK-$s" || true
done
kc_begin speed; step "write speed in turns with stock"; { [ -z "$UP" ] || wait "$UP"; } || say "WARNING: a rounded piece was not saved (put.err)"; wait "$GET" || true
bench() { "$B/llama-bench" -m "$F/$1.gguf" -p 512 -n 128 -ngl 99 -fa 1 -r 3 -o csv > "$W/bench.csv" 2>"$OUT/bench.err" && mv -f "$W/bench.csv" "$OUT/speed$2-$1.csv"; }
for i in 1 2 3 4 5; do for s in $SIZES; do [ -s "$F/STOCK-$s.gguf" ] && { [ $((i % 2)) = 1 ] && T="OURS STOCK" || T="STOCK OURS"; for x in $T; do bench "$x-$s" "$i" || say "speed of $x-$s: round $i failed"; done; }; done; done
python3 "$K/midreport.py" table "$OUT" "$K" > "$OUT/table-first.txt" 2>&1 || { tail -3 "$OUT/table-first.txt"; fail report; }
kc_begin table; step "our files with the GSQ-RCO files' word table"
if wait_file table; then for s in $SIZES; do kc_opt table 130 score "OURS-$s-T8" "$F/OURS-$s.gguf" table || say "OURS-$s with that table was not scored"; done; else say "the word table did not come"; fi
kc_begin rivals; step "the GSQ-RCO files of those sizes"
for n in ISTA-IQ2_S XYLO-IQ2_S ISTA-IQ3_S XYLO-IQ3_S; do wait_file "$n" || { say "$n: not downloaded"; continue; }
  case $n in ISTA-*) kc_opt rivals 140 score "$n" "$F/$n.gguf";; *) kc_opt rivals 140 score "$n-T8" "$F/$n.gguf" table;; esac || say "$n was not scored"; done
kc_begin before; step "the smallest file before our rounding, if it fits"
before() { mkdir -p "$F/plain"; for j in "${POOL[@]}"; do [ ! -s "$F/P-$j.gguf" ] || ln -sf "$F/P-$j.gguf" "$F/plain/"; done; ln -sf "$F"/PAGE-*.gguf "$F/plain/"; local t; mapfile -t t < <(python3 "$K/mid.py" takes 24 "$F/plain"); [ ${#t[@]} -gt 1 ] || return 1
  python3 "$TP/gguf_mix.py" "$F/PAGE-3.gguf" "$F/BEFORE-24.gguf" "${t[@]}" >> "$OUT/mix.log" 2>&1 && score BEFORE-24 "$F/BEFORE-24.gguf"; }
kc_opt before 150 before || say "the smallest file before rounding was not scored"; rm -f "$F/BEFORE-24.gguf"

kc_begin save; step "gate, page and work repo"
python3 "$K/midreport.py" table "$OUT" "$K" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
name_of() { case $1 in 24) echo "$Q-WICK-24GB-R-IQ2_M";; 25) echo "$Q-WICK-25GB-R-Q2_K";; 27) echo "$Q-WICK-27GB-R-IQ3_S";; 29) echo "$Q-WICK-29GB-R-Q3_K_M";; esac; }
mkdir -p "$W/new"; for s in $SIZES; do ln -sf "$F/OURS-$s.gguf" "$W/new/$(name_of "$s").gguf"; sha256sum "$F/OURS-$s.gguf" | sed "s| .*|  $(name_of "$s").gguf|"; done > "$OUT/sha256.txt"
PASS=$(python3 -c "import json; r = json.load(open('$OUT/result.json')); print(*[s for s in '$SIZES'.split() if r['sizes'][s]['verdict'] == 'pass'])") || fail result.json
MISS=$(for s in $SIZES; do [[ " $PASS " == *" $s "* ]] || echo "$s"; done)
if [ "${DRY:-0}" != 0 ]; then python3 "$K/midpublish.py" "$PAGE" dry "$OUT" "$W/new" $PASS 2>&1 | tee -a "$S"; kc_end; say "QWEN4 MID DRY: nothing saved, nothing published"; exit 0; fi
put "$OUT/result.json" "$OUT/sha256.txt" || say "WARNING: result.json was not saved in the work repo"
if [ -n "$PASS" ]; then
  python3 "$K/midpublish.py" "$PAGE" publish "$OUT" "$W/new" $PASS 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { say "the page was not updated; the files go to the work repo"; MISS=$SIZES; NOPAGE=1; }
fi
for s in $MISS; do put "$W/new/$(name_of "$s").gguf" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || say "WARNING: size $s was not saved in the work repo"; done
kc_end; [ -z "${NOPAGE:-}" ] || { say "QWEN4 MID SCORED, NOT PUBLISHED: files, pieces and scores are in $WORK_REPO/$FOLDER"; exit 1; }
say "QWEN4 MID DONE: on the page:$( [ -n "$PASS" ] && printf ' %s GB' $PASS || echo ' none'); kept in $WORK_REPO/$FOLDER:$( [ -n "$MISS" ] && printf ' %s GB' $MISS || echo ' none'). This pod can go"
