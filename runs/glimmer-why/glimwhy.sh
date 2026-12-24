#!/usr/bin/env bash
# Why is our 11.5 GB Glimmer file behind Xylolabs' on plain English, and does another rounding text help? (study 43 in docs/studies.md) One A100 with 80 GB.
#   1. plan: our plan and Xylolabs' types, both with llama.cpp's ordinary rounding, on the fresh texts. Both finished files have scores there already (known.json),
#      so the gap splits into the plan, our rounding and theirs
#   2. three layers (front, middle, back) with the rest of the model at full size: ordinary rounding, our rounding with the old text (taken from the finished file of
#      study 40) and with a new general text (60% prose, 40% code, 14 languages in equal shares)
#   3. the same pair of plans at 12.4 GB, and the three layers with a coder text (35% prose, 65% code)
# Makes no finished file. result.json has the scores. Our plans are in ../glimmer-tuned/plans, Xylolabs' types, read from their files, in plans/ (X-11, X-12).
# freshfetch.py is in ../fresh-text and hintext.py in ../glimmer-tuned. SOURCES.txt says where the texts come from, SHA256 which files they were.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/pub"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "GLIMMER WHY FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
N=Muse-Glimmer-1.5-30B; REPO=meta-models/$N; REV=4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa; REF=$W/ref-bf16.gguf; IM=$W/imatrix.gguf; PLANS=${PLANS:-$K/plans}
# WickTrim stays at the commit that rounded our finished file, so the old text's three layers are the same rounding
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; WT_SHA=${WT_SHA:-9a9548f21ce7e7c73c7c5aa61f6e8e1d112b4938}; TEXT_SHA=${TEXT_SHA:-2fac0c3c803a8dd91f8d777cdfebe03104600ad1}
export KLD_CTX=${KLD_CTX:-2048} KLD_CHUNKS=${CH:-32} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1 LLAMA_GUPPI=0
JOBS=$(kc_threads); TEXTS=(wiki-new code-c code-more); LAYERS=${LAYERS:-8 26 43}; RX="^blk\\.($(tr ' ' '|' <<< "$LAYERS"))\\.(attn_(gate|k|output|q|v)|ffn_(down|gate|up))\\.weight\$"
read -ra OURS <<< "${OURS_FILE:-MouseWurX/$N-WickTrim-work main remake/$N-WICK-3-R-IQ3_XXS.gguf 11499582752}"
get() { local d=$1; [ "${LOOK:-0}" != 1 ] || { KC_LOOK=1 python3 "$K/freshfetch.py" "$@"; return; }
  kc_download "$d" python3 "$K/freshfetch.py" "$@" >> "$OUT/download-$(basename "$d").txt" 2>&1 || { tail -4 "$OUT/download-$(basename "$d").txt"; return 1; }; }
look() ( LOOK=1; ok=0; t() { "$@" 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || ok=1; }; : > "$OUT/look.txt"
  t get "$W/hf" file "$REPO" "$REV" config.json 0; t get "$W/hf" file "$REPO" "$REV" model.safetensors.index.json 0; t get "$W/pub" file "${OURS[@]}"; t get "$W/wiki" wiki
  t get "$W/x" commit MouseWurX/WickTrim "$WT_SHA"; t get "$W/x" commit MouseWurX/lamplight "$ENGINE_SHA"; t get "$W/x" commit MouseWurX/Bob "$TEXT_SHA"; exit $ok )
(cd "$K/texts" && sha256sum -c --quiet SHA256) || fail "the texts are not the ones this kit was built with"
[ "${LOOK_ONLY:-0}" != 1 ] || { look && echo "LOOK OK: every download is there" && exit 0; echo "LOOK FAILED"; exit 1; }
PAIR=260 ARM=350 HIN=450 ROUND=480
kc_plan tools=620 fetch=420 convert=330 imatrix=240 base=250 control=60 hin=$HIN write=60 plan=$PAIR round=$ROUND arms=$((3 * ARM))
[ "${EXTRA:-1}" = 0 ] || kc_plan_extra pair12=$PAIR coder=$((HIN + ROUND + ARM)); kc_plan_wrap report=20
say "Glimmer, why it is behind on wiki: reference $REPO @ $REV, WickTrim $WT_SHA, Lamplight $ENGINE_SHA, layers $LAYERS"
step "every download, asked for but not fetched"; look > /dev/null || { grep -v "^there" "$OUT/look.txt" | tee -a "$S"; fail "a download is not there (nothing was fetched)"; }

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ $(( $(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9) + $(du -s -BG "$W" | cut -f1 | tr -dc 0-9) )) -ge "${MIN_GB:-370}" ] || fail "under 370 GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
pip install -q -c "$W/pip-keep.txt" numpy "huggingface-hub>=2.4,<3" hf_xet sentencepiece protobuf safetensors "transformers==5.26.0" accelerate tiktoken blobfile >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
fetch() { local d="${W:?}/${1:?}"; [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD; }
fetch wt https://github.com/MouseWurX/WickTrim.git "$WT_SHA" || fail "fetch WickTrim"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
fetch bobtext https://github.com/MouseWurX/Bob.git "$TEXT_SHA" || fail "fetch Bob's source for the importance matrix's text"
P=$W/wt/src/wicktrim/scripts; L=$W/ll; B=$L/build/bin; [ -s "$P/iq_round.py" ] || fail "WickTrim's scripts"
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$L/gguf-py:${PYTHONPATH:-}
bash "$P/ll_parse_special.sh" "$L" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
build() { [ -f "$W/built" ] && return 0
  cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$L/build" -j "$JOBS" --target llama-perplexity llama-imatrix llama-quantize >"$OUT/build.log" 2>&1 && touch "$W/built"; }
build || { tail -20 "$OUT/build.log"; fail build; }
kc_quant_trial "$B/llama-quantize" "$L/gguf-py" IQ3_XXS || fail "could not time llama-quantize"
kc_check_fit

step "the full model"; kc_begin fetch
( [ -f "$W/pub.ok" ] || { get "$W/pub" file "${OURS[@]}" && ln -sf "$W/pub/${OURS[2]}" "$F/R-11.gguf" && touch "$W/pub.ok"; } ) & DP=$!
get "$W/wiki" wiki || fail "download wikitext-2"
[ -f "$W/hf.ok" ] || { get "$W/hf" brain "$REPO" "$REV" && touch "$W/hf.ok"; } || fail "download the full model"
kc_begin convert
[ -s "$REF" ] || {
  python3 "$P/hf_verify.py" "$REPO" "$REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  python3 "$L/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF" || { tail -5 "$OUT/convert.log"; fail convert; }; }
kc_begin imatrix; step "importance matrix, on the text our finished file used"
[ -s "$W/hin.txt" ] || python3 "$K/hintext.py" "$W/wiki/wiki-train.txt" "$W/bobtext/app" "$W/hin.txt" | tee -a "$S"; [ -s "$W/hin.txt" ] || fail text
[ -s "$IM" ] || { "$B/llama-imatrix" -m "$REF" -f "$W/hin.txt" -c "$KLD_CTX" --chunks "${IM_CHUNKS:-64}" -ngl 99 -o "$IM.part" --output-format gguf > "$OUT/imatrix.log" 2>&1 && mv -f "$IM.part" "$IM"; } || { tail -5 "$OUT/imatrix.log"; fail imatrix; }

many() { local A=() x; for x in "$@"; do A+=(--file "$x"); done
  nice -n 5 python3 "$P/quant_many.py" "$REF" "$IM" "$F" "$B/llama-quantize" "$KC_QUANT_THREADS" --extra token-embedding-type=q4_K output-tensor-type=q5_K "${A[@]}" >> "$OUT/quant_many.log" 2>&1; }
step "both plans with ordinary rounding, on the processors, beside the card's work"
( many "N-11=$PLANS/11.lines" "X-11=$PLANS/X-11.lines" && touch "$W/pair11.ok"; [ "${EXTRA:-1}" = 0 ] || { many "N-12=$PLANS/12.lines" "X-12=$PLANS/X-12.lines" && touch "$W/pair12.ok"; } ) & WR=$!
kld() { KLD_BASE="$W/base-$1.kld" bash "$P/kld_check.sh" "$REF" "$K/texts/$1.txt" "$OUT/$1" "$B/llama-perplexity" "${@:2}" >> "$OUT/$1.log" 2>&1; }
kc_begin base; step "the full model's odds on each text"
for t in "${TEXTS[@]}"; do echo "  $t"; kld "$t" && [ -s "$W/base-$t.kld" ] || { tail -5 "$OUT/$t/base.log" "$OUT/$t.log"; fail "the full model on $t"; }; done
score() {  # score NAME FILE TEXT...
  local n=$1 f=$2 t; shift 2
  for t in "$@"; do kld "$t" "$n=$f"; grep -q "^$n	" "$OUT/$t/kld.tsv" || { say "$n: no score on $t"; tail -3 "$OUT/$t/kld-$n.log" 2>/dev/null; return 1; }; done
  say "$n: $(for t in "$@"; do echo -n "$t $(awk -v n="$n" -F'\t' '$1 == n { print $2 " +-" $3 }' "$OUT/$t/kld.tsv")  "; done)"; }
kc_begin control; step "our finished file: the same score as this morning?"
wait "$DP"; [ -f "$W/pub.ok" ] || fail "download our finished file"
score R-11 "$F/R-11.gguf" wiki-new || fail "score our finished file"
python3 "$K/glimwhy.py" same "$OUT" "$K/known.json" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || [ "${DRY:-0}" = 1 ] || fail "not the same test as this morning"

sums() {  # sums NAME: the input sums of the three layers on texts/round-NAME.txt
  [ -f "$W/hess-$1.ok" ] && return 0; rm -rf "${W:?}/hess-${1:?}"; mkdir -p "$W/hess-$1"
  python3 "$P/hess_hf.py" --model "$W/hf" --text "$K/texts/round-$1.txt" --out "$W/hess-$1" --chunks "${HIN_CHUNKS:-160}" --ctx "$KLD_CTX" --devices 1 --no-out --by-layer "${HIN_ROWS:-8}" --match-gguf "$REF" --only "$RX" > "$OUT/hess-$1.log" 2>&1 || { tail -8 "$OUT/hess-$1.log"; return 1; }
  say "input sums, $1 text: $(find "$W/hess-$1" -name '*.pt' | wc -l) tensors"; touch "$W/hess-$1.ok"; }
rounded() {  # rounded NAME: the three layers of our plan rounded with that text
  [ -s "$F/R-$1.gguf" ] || { python3 "$P/iq_round.py" --ref "$REF" --file "$F/N-11.gguf" --hess "$W/hess-$1" --out "$F/R-$1.part" --match "$RX" --sweeps 4 --report "$OUT/round-$1.json" 2>&1 | tee "$OUT/round-$1.log" | grep -v "^ " ; [ "${PIPESTATUS[0]}" = 0 ] && mv -f "$F/R-$1.part" "$F/R-$1.gguf" || { tail -5 "$OUT/round-$1.log"; return 1; }; tail -1 "$OUT/round-$1.log" >> "$S"; }; }
arm() {  # arm NAME FILE: the full model with FILE's three layers
  python3 "$P/gguf_mix.py" "$REF" "$W/arm.gguf" --take "$2=$RX" > "$OUT/mix-$1.log" 2>&1 || { tail -3 "$OUT/mix-$1.log"; return 1; }
  score "$1" "$W/arm.gguf" "${TEXTS[@]}"; local r=$?; rm -f "${W:?}/arm.gguf"; return $r; }
kc_begin hin; step "input sums of layers $LAYERS on the general text"; T0=$(date +%s); sums gen || fail "input sums"; HIN=$(( $(date +%s) - T0 + 30 ))
kc_begin write; until [ -f "$W/pair11.ok" ]; do kill -0 "$WR" 2>/dev/null || { [ -f "$W/pair11.ok" ] && break; tail -4 "$OUT/quant_many.log"; fail "write the two plans"; }; sleep 5; done
for x in "11 N-11" "X-11 X-11"; do read -r p n <<< "$x"; python3 "$K/glimwhy.py" check "$PLANS/$p.lines" "$F/$n.gguf" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the types of $n"; done
kc_begin plan; step "our plan against Xylolabs' types, both with ordinary rounding"
score N-11 "$F/N-11.gguf" "${TEXTS[@]}" && score X-11 "$F/X-11.gguf" "${TEXTS[@]}" || fail "score the two plans"
python3 "$K/glimwhy.py" plan "$OUT" "$K/known.json" | tee -a "$S"
kc_begin round; step "our rounding of three layers, general text"; T0=$(date +%s); rounded gen || fail "round three layers"; ROUND=$(( $(date +%s) - T0 + 30 ))
kc_begin arms; step "three layers alone: ordinary rounding, old text, general text"; T0=$(date +%s)
arm ORDINARY "$F/N-11.gguf" && arm OLD-TEXT "$F/R-11.gguf" && arm GENERAL "$F/R-gen.gguf" || fail "score the three layers"; ARM=$(( ($(date +%s) - T0) / 3 + 30 ))
python3 "$K/glimwhy.py" layers "$OUT" "$K/known.json" | tee -a "$S"
if [ "${EXTRA:-1}" != 0 ]; then
  pair12() { until [ -f "$W/pair12.ok" ]; do kill -0 "$WR" 2>/dev/null || { [ -f "$W/pair12.ok" ] && break; return 1; }; sleep 5; done
    python3 "$K/glimwhy.py" check "$PLANS/12.lines" "$F/N-12.gguf" && python3 "$K/glimwhy.py" check "$PLANS/X-12.lines" "$F/X-12.gguf" && score N-12 "$F/N-12.gguf" "${TEXTS[@]}" && score X-12 "$F/X-12.gguf" "${TEXTS[@]}"; }
  kc_begin pair12; step "the same pair at 12.4 GB"; kc_opt pair12 $PAIR pair12 || say "12.4 GB PAIR NOT FINISHED"
  coder() { sums coder && rounded coder && arm CODER "$F/R-coder.gguf"; }
  kc_begin coder; step "three layers with the coder text"; kc_opt coder $((HIN + ROUND + ARM)) coder || say "CODER TEXT NOT FINISHED"
fi
kill "$WR" 2>/dev/null
kc_begin report; python3 "$K/glimwhy.py" report "$OUT" "$K/known.json" | tee "$OUT/report.txt"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
cat "$OUT/report.txt" >> "$S"; kc_end; say "GLIMMER WHY DONE: nothing saved or published. This pod can go"
