#!/usr/bin/env bash
# Glimmer's 11.5 GB file, the same plan rounded again with the coder text (study 44 in docs/studies.md). It stopped after step 2. One A100 with 80 GB.
# Three layers alone had promised a gain once before and the whole file did not keep it (study 43), so this run checks the real file on the way:
#   1. ordinary rounding of the plan: the same score as in study 43?
#   2. a quarter of the layers rounded, in the real 11.5 GB file; beside it the old rounding of the same layers. Further off than ordinary rounding on any text, or
#      no closer than the old rounding on Wikipedia: stop
#   3. half of the layers, the same check. Then the rest, three fresh texts, 14 languages, 10 questions and 4 long replies
# Left out: the output side of the backward pass (H_out), as in every Glimmer rounding so far, and the forward tune.
# again.json has the scores. The upload helper (put.py) is not here. Its known.json was the one beside this file plus the language scores in ../glimmer-tuned/fresh.json.
# glimask.py and hintext.py are in ../glimmer-tuned, freshfetch.py in ../fresh-text.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/pub"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "GLIMMER AGAIN FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
N=Muse-Glimmer-1.5-30B; REPO=meta-models/$N; REV=4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa; REF=$W/ref-bf16.gguf; IM=$W/imatrix.gguf; PLANS=${PLANS:-$K/plans}
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; WT_SHA=${WT_SHA:-495e7efa173c3908ce1746efbe7bbb46f32d66e4}; TEXT_SHA=${TEXT_SHA:-2fac0c3c803a8dd91f8d777cdfebe03104600ad1}
export KLD_CTX=${KLD_CTX:-2048} KLD_CHUNKS=${CH:-32} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1 LLAMA_GUPPI=0
JOBS=$(kc_threads); TEXTS=(wiki-new code-c code-more); PAGE=${PAGE:-MouseWurX/$N-WickTrim-GGUF}; PARK=glimmer-11.5gb-coder-text; LCH=${LCH:-112}
OURS=($PAGE main work/glimmer-11.5gb-old-text.parked 11499582752)   # our old 11.5 GB file, for the checks on the way
get() { local d=$1; [ "${LOOK:-0}" != 1 ] || { KC_LOOK=1 python3 "$K/freshfetch.py" "$@"; return; }
  kc_download "$d" python3 "$K/freshfetch.py" "$@" >> "$OUT/download-$(basename "$d").txt" 2>&1 || { tail -4 "$OUT/download-$(basename "$d").txt"; return 1; }; }
look() ( LOOK=1; ok=0; t() { "$@" 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || ok=1; }; : > "$OUT/look.txt"
  t get "$W/hf" file "$REPO" "$REV" config.json 0; t get "$W/hf" file "$REPO" "$REV" model.safetensors.index.json 0; t get "$W/pub" file "${OURS[@]}"; t get "$W/wiki" wiki
  t get "$W/x" commit MouseWurX/WickTrim "$WT_SHA"; t get "$W/x" commit MouseWurX/lamplight "$ENGINE_SHA"; t get "$W/x" commit MouseWurX/Bob "$TEXT_SHA"; exit $ok )
[ -z "${OURS_FILE:-}" ] || read -ra OURS <<< "$OURS_FILE"
(cd "$K/texts" && sha256sum -c --quiet SHA256) || fail "the texts are not the ones this kit was built with"
[ "${LOOK_ONLY:-0}" != 1 ] || { look && echo "LOOK OK: every download is there" && exit 0; echo "LOOK FAILED"; exit 1; }
kc_plan tools=560 fetch=300 convert=330 imatrix=600 base=420 hin=1950 write=300 plain=220 quarter=1350 check1=420 half=1350 check2=420 rest=2650 keep=240
kc_plan_wrap score=330 ask=150 report=20
say "Glimmer 11.5 GB, rounded again with the coder text: reference $REPO @ $REV, WickTrim $WT_SHA, Lamplight $ENGINE_SHA"
step "every download, asked for but not fetched"; look > /dev/null || { grep -v "^there" "$OUT/look.txt" | tee -a "$S"; fail "a download is not there (nothing was fetched)"; }

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ $(( $(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9) + $(du -s -BG "$W" | cut -f1 | tr -dc 0-9) )) -ge "${MIN_GB:-340}" ] || fail "under 340 GB of free disk"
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
    cmake --build "$L/build" -j "$JOBS" --target llama-perplexity llama-imatrix llama-quantize llama-server >"$OUT/build.log" 2>&1 && touch "$W/built"; }
build || { tail -20 "$OUT/build.log"; fail build; }
kc_quant_trial "$B/llama-quantize" "$L/gguf-py" IQ3_XXS || fail "could not time llama-quantize"
# can this token write to the page's work folder? Asked before anything big is paid for
park() { [ "${DRY:-0}" = 1 ] && { say "DRY: $2 not saved"; return 0; }; local i; for i in 1 2 3; do python3 "$K/put.py" "$PAGE" work "$1" "$2" 2>"$OUT/put.err" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] && return 0; sleep 20; done; tail -2 "$OUT/put.err"; say "NOT SAVED: $2"; return 1; }
[ -f "$W/can-write" ] || { park "$PLANS/11.lines" "$PARK.plan.txt" && touch "$W/can-write"; } || fail "write to $PAGE (nothing big was downloaded)"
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

step "the plan with ordinary rounding, on the processors, beside the card's work"
( python3 "$P/quant_many.py" "$REF" "$IM" "$F" "$B/llama-quantize" "$KC_QUANT_THREADS" --extra token-embedding-type=q4_K output-tensor-type=q5_K --file "N-11=$PLANS/11.lines" >> "$OUT/quant_many.log" 2>&1 && touch "$W/plan.ok" ) & WR=$!
kld() { KLD_CHUNKS=$([ "$1" = langs ] && echo "$LCH" || echo "$KLD_CHUNKS") KLD_BASE="$W/base-$1.kld" bash "$P/kld_check.sh" "$REF" "$K/texts/$1.txt" "$OUT/$1" "$B/llama-perplexity" "${@:2}" >> "$OUT/$1.log" 2>&1; }
kc_begin base; step "the full model's odds on each text"
for t in "${TEXTS[@]}" langs; do echo "  $t"; kld "$t" && [ -s "$W/base-$t.kld" ] || { tail -5 "$OUT/$t/base.log" "$OUT/$t.log"; fail "the full model on $t"; }; done
score() {  # score NAME FILE TEXT...
  local n=$1 f=$2 t; shift 2
  for t in "$@"; do kld "$t" "$n=$f"; grep -q "^$n	" "$OUT/$t/kld.tsv" || { say "$n: no score on $t"; tail -3 "$OUT/$t/kld-$n.log" 2>/dev/null; return 1; }; done
  say "$n: $(for t in "$@"; do echo -n "$t $(awk -v n="$n" -F'\t' '$1 == n { print $2 " +-" $3 }' "$OUT/$t/kld.tsv")  "; done)"; }

kc_begin hin; HS=$W/hess; step "input sums of every planned matrix, on the coder text"
[ -f "$W/hess.ok" ] || { rm -rf "${W:?}/hess"; mkdir -p "$HS"
  python3 "$P/hess_hf.py" --model "$W/hf" --text "$K/texts/round-coder.txt" --out "$HS" --chunks "${HIN_CHUNKS:-160}" --ctx "$KLD_CTX" --devices 1 --no-out --by-layer "${HIN_ROWS:-8}" --match-gguf "$REF" --only "$(python3 "$K/glimagain.py" layers "$PLANS/11.lines" all both)" > "$OUT/hess.log" 2>&1 || { tail -8 "$OUT/hess.log"; fail "input sums"; }
  touch "$W/hess.ok"; }
[ "${DRY:-0}" = 1 ] || rm -rf "${W:?}/hf"
say "input sums: $(find "$HS" -name '*.pt' | wc -l) tensors"
kc_begin write; until [ -f "$W/plan.ok" ]; do kill -0 "$WR" 2>/dev/null || { [ -f "$W/plan.ok" ] && break; tail -4 "$OUT/quant_many.log"; fail "write the plan"; }; sleep 5; done
wait "$DP"; [ -f "$W/pub.ok" ] || fail "download our old file"
types() { python3 "$K/glimagain.py" check "$PLANS/11.lines" "$1" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ]; }
types "$F/N-11.gguf" || fail "the types of the plan"; [ "${DRY:-0}" = 1 ] || types "$F/R-11.gguf" || fail "the types of our old file"; ln -sf "$(readlink -f "$F/R-11.gguf")" "$F/OLD.gguf"
kc_begin plain; step "the plan with ordinary rounding: the same score as on Dec 23?"; score N-11 "$F/N-11.gguf" "${TEXTS[@]}" || fail "score the plan"
python3 "$K/glimagain.py" same "$OUT" "$K/known.json" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || [ "${DRY:-0}" = 1 ] || fail "not the same test as on Dec 23"

rounded() {  # rounded PART FROM TO: that part of the layers rounded, two programs side by side, put into FROM
  local h pp=() ok=0 TK=(); [ -s "$3" ] && return 0
  for h in 0 1; do ( [ -s "$W/$1-$h.gguf" ] || python3 "$P/iq_round.py" --ref "$REF" --file "$F/N-11.gguf" --hess "$HS" --out "$W/$1-$h.gguf" --match "$(python3 "$K/glimagain.py" layers "$PLANS/11.lines" "$1" "$h")" --sweeps "${SWEEPS:-4}" --report "$OUT/round-$1-$h.json" > "$OUT/round-$1-$h.log" 2>&1 ) & pp+=($!); done
  for h in "${pp[@]}"; do wait "$h" || ok=1; done; [ $ok = 0 ] || { tail -n 4 "$OUT/round-$1-0.log" "$OUT/round-$1-1.log"; return 1; }
  tail -qn1 "$OUT/round-$1-0.log" "$OUT/round-$1-1.log" | tee -a "$S"
  for h in 0 1; do TK+=(--take "$W/$1-$h.gguf=$(python3 "$K/glimagain.py" layers "$PLANS/11.lines" "$1" "$h")"); done
  python3 "$P/gguf_mix.py" "$2" "$3.tmp" "${TK[@]}" > "$OUT/mix-$1.log" 2>&1 && mv -f "$3.tmp" "$3" || { tail -3 "$OUT/mix-$1.log"; return 1; }
  rm -f "${W:?}/$1-0.gguf" "${W:?}/$1-1.gguf"; }
old() {  # old NAME FROM PART: the old rounding of the same layers, on wiki alone
  grep -qs "^$1	" "$OUT/wiki-new/kld.tsv" && return 0
  [ -s "$F/$1.gguf" ] || { python3 "$P/gguf_mix.py" "$2" "$F/$1.tmp" --take "$F/OLD.gguf=$(python3 "$K/glimagain.py" layers "$PLANS/11.lines" "$3" both)" > "$OUT/mix-$1.log" 2>&1 && mv -f "$F/$1.tmp" "$F/$1.gguf"; } || { tail -3 "$OUT/mix-$1.log"; return 1; }
  score "$1" "$F/$1.gguf" wiki-new; }
stage() {  # stage NEW OLD WORDS: go on, or save what there is and stop
  python3 "$K/glimagain.py" stage "$OUT" "$1" "$2" | tee -a "$S"; local rc=${PIPESTATUS[0]}
  [ "$rc" = 0 ] && return 0; [ "$rc" = 3 ] || fail "the check after $3"
  [ -z "${GO_ON:-}" ] || { say "going on because of GO_ON: $GO_ON"; return 0; }
  park "$F/$1.gguf" "$PARK-$3.parked" || fail "SAVE: the part that was rounded is only on this pod, keep it"
  kc_end; say "GLIMMER AGAIN STOPPED after $3 of the layers: the new rounding is not good enough to pay for the rest. Nothing published. This pod can go"; exit 0; }
kc_begin quarter; step "a quarter of the layers"; rounded quarter "$F/N-11.gguf" "$F/NEW-QUARTER.gguf" || fail "round a quarter"
kc_begin check1; step "check after a quarter"; score NEW-QUARTER "$F/NEW-QUARTER.gguf" "${TEXTS[@]}" && old OLD-QUARTER "$F/N-11.gguf" quarter || fail "score a quarter"; stage NEW-QUARTER OLD-QUARTER a-quarter
kc_begin half; step "half of the layers"; rounded second "$F/NEW-QUARTER.gguf" "$F/NEW-HALF.gguf" || fail "round half"
kc_begin check2; step "check after half"; score NEW-HALF "$F/NEW-HALF.gguf" "${TEXTS[@]}" && old OLD-HALF "$F/OLD-QUARTER.gguf" second || fail "score half"; stage NEW-HALF OLD-HALF half
kc_begin rest; step "the other half"; rounded rest "$F/NEW-HALF.gguf" "$F/NEW.gguf" || fail "round the rest"; types "$F/NEW.gguf" || fail "the types of the finished file"
kc_begin keep; step "save it before it is scored"; UNS=; [ -f "$W/kept" ] || { park "$F/NEW.gguf" "$PARK.parked" && touch "$W/kept"; } || UNS=1
kc_begin score; step "the finished file"; score R-11 "$F/NEW.gguf" "${TEXTS[@]}" || fail "score the finished file"; score R-11 "$F/NEW.gguf" langs || say "LANGUAGES NOT SCORED"
kc_begin ask; step "10 questions and 4 long replies"; say "the new file: $(python3 "$K/glimask.py" "$B/llama-server" "$F/NEW.gguf" "$OUT/ask.json" 2>&1 | tail -1)"
kc_begin report; python3 "$K/glimagain.py" report "$OUT" "$K/known.json" | tee "$OUT/report.txt"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
cat "$OUT/report.txt" >> "$S"; park "$OUT/result.json" "$PARK.result.json" || say "the scores are in result.json only"
[ -z "$UNS" ] || fail "SAVE: the finished file is only on this pod, keep it"
kc_end; say "GLIMMER AGAIN DONE: the new file is in work/ on the page as $PARK.parked, the page's own file is as it was. This pod can go"
