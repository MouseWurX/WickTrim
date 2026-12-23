#!/usr/bin/env bash
# The Q4_K_M and Q5_K_M Glimmer files (and a first IQ4_XS that was too slow to publish). Each is planned at the bytes of the stock
# file of that size, from the same corrected price tables as the 3-bit file, then rounded. The type lists are in types/.
#   STAGE=ladder   input statistics, learned rounding, KLD on wikitext-2 and code, speed, short prompts, checks, publishing
#   STAGE=publish  only if publishing failed: from what the first stage left in the work repository
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"   # kc_plan, kc_opt, kc_download ... (kc_safety_start ran in the pod script)
mkdir -p "$OUT" "$W/files"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "GLIMMER FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-meta-models/Muse-Glimmer-1.5-30B}; HF_REV=${HF_REV:-4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa}
WORK_REPO=${WORK_REPO:-MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-work}; FOLDER=${FOLDER:-ladder}
REL_REPO=${REL_REPO:-MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF}   # the page with our 3-bit file; never created here
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=${KLD_REF_ON_CARD:-1} HF_HUB_ENABLE_HF_TRANSFER=1
JOBS=$(kc_threads); F=$W/files; REF=$W/ref-bf16.gguf; IM=$W/imatrix.gguf
SIZES=${SIZES:-4 4K 5}
type_of() { case $1 in 4) echo IQ4_XS;; 4K) echo Q4_K_M;; 5) echo Q5_K_M;; *) return 1;; esac; }
for s in $SIZES; do T=$(type_of "$s") || fail "SIZES: $s is not 4, 4K or 5"; done
NS=$(wc -w <<< "$SIZES"); FIRST=${SIZES%% *}; MORE=${SIZES#"$FIRST"}
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
# seconds; the rehearsal replaces hin and the roundings, write is the wait for the first file after the input sums
case "${STAGE:-}" in
  ladder) kc_plan tools=600 rehearse=400 fetch=600 convert=400 imatrix=400 hin=1500 write=600 round$FIRST=5700; for s in $MORE; do kc_plan_extra "round$s=5700"; done; kc_plan_wrap score=$((NS * 700)) save=$((200 + NS * 200));;
  publish) kc_plan fetch=300; kc_plan_wrap publish=300;;
  *) fail "STAGE is ladder or publish";;
esac
say "Glimmer 1.5 30B, sizes $SIZES, stage $STAGE: $HF_MODEL @ $HF_REV"
get() { local d=$1; kc_download "$d" python3 "$K/regfetch.py" "$2" "$d" "${@:3}" >> "$OUT/download-$2.txt" 2>&1 || { tail -4 "$OUT/download-$2.txt"; return 1; }; }
put() { python3 "$K/put.py" "$WORK_REPO" "$1" "${@:2}" 2>"$OUT/put.err" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { tail -3 "$OUT/put.err"; fail "save to the work repo"; }; }

if [ "$STAGE" = publish ]; then
  kc_begin fetch; pip install -q "huggingface-hub>=2.4,<3" hf_transfer hf_xet > "$OUT/pip.log" 2>&1 || fail pip
  R=$W/release; mkdir -p "$R"
  for f in files.json edit.json glimmer-wikitext.svg; do kc_have "$R/$f" "$WORK_REPO" "$FOLDER/release/$f" || fail "no $f in $WORK_REPO/$FOLDER/release (the ladder stage saves it when a file passes)"; done
  python3 "$K/gladpublish.py" "$REL_REPO" "$R" --dry 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "publish (nothing was uploaded)"
  while read -r n h; do kc_have "$R/$n" "$WORK_REPO" "$FOLDER/release/$n" || fail "$n from the work repo"
    [ "$(sha256sum "$R/$n" | cut -d' ' -f1)" = "$h" ] || fail "$n is not the file that was measured"; done < <(python3 -c "import json; [print(p['name'], p['sha256']) for p in json.load(open('$R/files.json'))]")
  [ "${DRY:-0}" = 1 ] && { say "GLIMMER DRY: nothing uploaded"; exit 0; }
  kc_begin publish; python3 "$K/gladpublish.py" "$REL_REPO" "$R" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail publish
  cp "$R/README-final.md" "$OUT/"; kc_end; say "GLIMMER DONE: published on $REL_REPO"; exit 0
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
python3 "$K/gladpublish.py" "$REL_REPO" "" --page 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the page"
build llama-quantize llama-imatrix llama-perplexity llama-bench llama-completion || { tail -20 "$OUT/build.log"; fail build; }
kc_begin rehearse
if [ ! -f "$W/rehearsed" ]; then
  step "rehearsal: how long will the input sums and the rounding take on this card"
  get "$W/small" small "$HF_MODEL" "$HF_REV" || fail "small downloads"
  BYTES=$(python3 -c "import json; print(json.load(open('$W/small/model.safetensors.index.json'))['metadata']['total_size'])") || fail "brain size"
  # up to 4 sweeps, fewer when that would take over MAX_HOURS or more than the cap leaves; with too little time for every size the first ones count
  ok=0
  for T in $(seq "$NS" -1 1); do
    MH=$(awk -v l="$(kc_left)" -v n="$(kc_need wrap)" -v m="${MAX_HOURS:-1.8}" -v t=$T 'BEGIN { x = (l - 150 - n - 2400) / 3600; m = m * t + 0.4; printf "%.2f", (x > m ? m : x < 0.1 ? 0.1 : x) }')
    PYTHONPATH=$U/gguf-py python3 "$TP/hess_rehearse.py" "$W/small/config.json" "$BYTES" "$W/small" "$W/rehearse" --chunks "${HIN_CHUNKS:-128}" --rows "${HIN_ROWS:-8}" --round-times $T --max-hours "$MH" --kind IQ4_XS --also Q5_K,Q6_K > "$OUT/rehearse-$T.log" 2>&1 && ok=1
    cp "$W/rehearse/hess.log" "$OUT/rehearse-hess.log" 2>/dev/null; rm -rf "${W:?}/rehearse"; grep -E "^rehearsal|^REHEARSAL" "$OUT/rehearse-$T.log" | tee -a "$S"
    [ $ok = 1 ] && break; grep -q "is over --max-hours" "$OUT/rehearse-$T.log" || break   # anything but time does not get better with fewer sizes
  done
  [ $ok = 1 ] || { tail -8 "$OUT/rehearse-$T.log"; fail "rehearsal (nothing big was downloaded)"; }
  read -r HI RO <<< "$(sed -n 's/^rehearsal: H_in [0-9.]* s a layer, \([0-9.]*\) h for .*, \([0-9.]*\) h for the brain$/\1 \2/p' "$OUT/rehearse-$T.log" | tail -1)"
  [ -n "${RO:-}" ] || fail "the rehearsal gave no times"
  kc_measure hin "$(awk -v h="$HI" 'BEGIN { print h * 3600 + 120 }')"
  k5=$(sed -n "s/^rehearsal: Q5_K rounds in \([0-9.]*\) h.*/\1/p" "$OUT/rehearse-$T.log"); k6=$(sed -n "s/^rehearsal: Q6_K rounds in \([0-9.]*\) h.*/\1/p" "$OUT/rehearse-$T.log")
  for s in $SIZES; do  # by the share of the weights each plan has at 3-4 bits, 5 and 6
    case $s in 4) x="0.79 0.20 0.01";; 4K) x="0.60 0.33 0.07";; 5) x="0.17 0.52 0.31";; esac
    kc_measure "round$s" "$(awk -v a="$RO" -v t="$T" -v b="${k5:-0}" -v c="${k6:-0}" -v x="$x" 'BEGIN { split(x, w, " "); a /= t; print (w[1] * a + w[2] * (b ? b : a) + w[3] * (c ? c : a)) * 3600 + 120 }')"
  done
  sed -n "s/^REHEARSAL OK sweeps //p" "$OUT/rehearse-$T.log" > "$W/rehearsed"
fi
SW=${ROUND_SWEEPS:-$(cat "$W/rehearsed")}
kc_check_fit
step downloads; kc_begin fetch
get "$W/hf" brain "$HF_MODEL" "$HF_REV" || fail "download the brain"; get "$W/wiki" wiki || fail "download wikitext-2"; text
[[ " $SIZES " != *" 4 "* ]] || kc_have "$F/STOCK-IQ4_XS.gguf" "$WORK_REPO" files/STOCK-IQ4_XS.gguf || fail "the stock IQ4_XS file from the work repo"
[ ! -s "$F/STOCK-IQ4_XS.gguf" ] || python3 "$K/regtypes.py" check "$K/types/STOCK-IQ4_XS.txt" "$F/STOCK-IQ4_XS.gguf" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "types of STOCK-IQ4_XS"
kc_quant_trial "$B/llama-quantize" "$U/gguf-py" IQ4_XS || fail "could not time llama-quantize"
step "BF16 GGUF"; kc_begin convert; convert
step "importance matrix"; kc_begin imatrix
[ -s "$IM" ] || { "$B/llama-imatrix" --parse-special -m "$REF" -f "$W/text.txt" -c 2048 --chunks "${IM_CHUNKS:-64}" -ngl 99 -o "$IM.part" --output-format gguf > "$OUT/imatrix.log" 2>&1 && mv -f "$IM.part" "$IM"; } || { tail -5 "$OUT/imatrix.log"; fail imatrix; }
# the processors write the files, one after the other, while the card works on. Tensors two files share are quantized once
writer() {
  local A=() s T N e
  for s in $SIZES; do T=$(type_of "$s"); e=q4_K; [ "$s" != 5 ] || e=q5_K
    for N in "WICK-$s-$T" "STOCK-$T"; do
      [ "$N" != STOCK-IQ4_XS ] || continue   # the first run's file, made with another importance matrix: not copied from
      python3 "$K/regtypes.py" lines "$K/types/$N.txt" "$W/$N.lines" > /dev/null && A+=(--file "$N=$W/$N.lines")
      nice -n 5 python3 "$TP/quant_many.py" "$REF" "$IM" "$W/making" "$B/llama-quantize" "$KC_QUANT_THREADS" --extra token-embedding-type=$e output-tensor-type=q6_K "${A[@]}" > "$OUT/quant_many-$N.log" 2>&1 &&
        python3 "$K/regtypes.py" check "$K/types/$N.txt" "$W/making/$N.gguf" >> "$OUT/quant_many-$N.log" 2>&1 || { echo "$N" > "$W/writer-failed"; return 1; }
      cp "$W"/making/quant-*.log "$OUT/" 2>/dev/null; ln -sf "$W/making/$N.gguf" "$F/$N.gguf"; [[ $N = STOCK* ]] || ln -sf "$W/making/$N.gguf" "$F/WICK-$s.gguf"
    done
  done
}
have_file() { while [ ! -s "$F/$1.gguf" ]; do [ ! -e "$W/writer-failed" ] || { echo "writing $(cat "$W/writer-failed") failed"; return 1; }; sleep "${POLL:-5}"; done; }
mkdir -p "$W/making"; rm -f "$W/writer-failed"; step "write the files on the processors, beside the next steps"; writer &
RX='^blk\.[0-9]+\.(attn_(gate|k|output|q|v)|ffn_(down|gate|up))\.weight$'; HS=$W/hess
kc_begin hin
if [ ! -f "$W/hess-done" ]; then
  step "input sums of every planned tensor (forward only, the whole text once, layer by layer)"
  rm -rf "${W:?}/hess"; mkdir -p "$HS"
  python3 "$TP/hess_hf.py" --model "$W/hf" --text "$W/text.txt" --out "$HS" --chunks "${HIN_CHUNKS:-128}" --ctx 2048 --devices 1 --no-out --by-layer "${HIN_ROWS:-8}" --match-gguf "$REF" --only "$RX" > "$OUT/hess.log" 2>&1 || { tail -8 "$OUT/hess.log"; fail "input sums"; }
  touch "$W/hess-done"; grep "chunks of 2048" "$OUT/hess.log" | tail -1 | tee -a "$S"; say "input sums: $(ls "$HS"/*.pt | wc -l) tensors"
fi
rm -rf "${W:?}/hf"
rnd() { [ -s "$F/R-$1.gguf" ] || { have_file "WICK-$1" && python3 "$TP/iq_round.py" --ref "$REF" --file "$F/WICK-$1.gguf" --hess "$HS" --out "$F/R-$1.gguf" --match "$RX" --sweeps "$SW" --report "$OUT/round-$1.json" > "$OUT/round-$1.log" 2>&1; }; }
kc_begin write; have_file "WICK-$FIRST" || fail "write the first file"; tail -2 "$OUT/quant_many-WICK-$FIRST-$(type_of "$FIRST").log" | tee -a "$S"
kc_begin "round$FIRST"; step "round WICK-$FIRST (same types, same bytes)"; rnd "$FIRST" || { tail -8 "$OUT/round-$FIRST.log"; fail "round WICK-$FIRST"; }
tail -1 "$OUT/round-$FIRST.log" | tee -a "$S"
base() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
score() {  # score NAME...: both texts, speed and answers, a file at a time, so whatever is finished counts
  local N q; for N in "$@"; do have_file "$N" || return 1
    base "$W/wiki/wiki-test.txt" kld "$N=$F/$N.gguf" && base "$W/code.txt" kld-code "$N=$F/$N.gguf" || { say "$N: no KLD"; tail -2 "$OUT/kld.log"; return 1; }
    "$B/llama-bench" -m "$F/$N.gguf" -p 512 -n 128 -ngl 99 -fa 1 -r 3 -o csv > "$OUT/bench-$N.csv" 2>"$OUT/bench-$N.err" || { rm -f "$OUT/bench-$N.csv"; say "$N: llama-bench failed"; }
    for q in "The capital of France is" "Two plus two equals"; do
      printf '%s\t%s\n' "$q" "$("$B/llama-completion" -m "$F/$N.gguf" -c 4096 -p "$q" -n 12 --temp 0 -no-cnv --no-display-prompt -ngl 99 2>/dev/null | tr '\n\t' '  ' | head -c 120)"
    done > "$OUT/complete-$N.txt"; sed "s/^/$N: /" "$OUT/complete-$N.txt" | tee -a "$S"
    grep "^$N	" "$OUT/kld/kld.tsv" | tee -a "$S"; grep "^$N	" "$OUT/kld-code/kld.tsv" | sed 's/^/code: /' | tee -a "$S"
  done; }
# the other sizes' rounding is extra: without it a size is published as llama-quantize wrote it, if it passes
for s in $MORE; do
  kc_begin "round$s"; step "round WICK-$s, if there is time"
  kc_opt "round$s" "$(awk -F'\t' -v n="round$s" '$1 == n { print $2 }' "$KC_STEPS")" rnd "$s"; rc=$?
  if [ $rc = 0 ]; then tail -1 "$OUT/round-$s.log" | tee -a "$S"; else rm -f "$F/R-$s.gguf" "$F/R-$s.gguf.part"; say "WICK-$s keeps ordinary rounding ($([ $rc = 75 ] && echo "no time" || echo "rounding failed, round-$s.log"))"; fi
done
rm -rf "${W:?}/hess"
kc_begin score
for s in $SIZES; do step "score size $s"
  score $([ -s "$F/R-$s.gguf" ] && echo "R-$s") "STOCK-$(type_of "$s")" "WICK-$s" || { [ "$s" != "$FIRST" ] || fail "score the first size"; say "size $s was not fully scored"; }
done
kc_begin save; step gate
python3 "$K/reggate.py" "$OUT" "$F" "$TP" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail gate
[ "$(cat "$OUT/release.json")" != "{}" ] || { kc_end; say "GLIMMER DONE: nothing passed, nothing to publish"; exit 0; }
python3 "$K/gladcard.py" "$OUT" "$F" "$K" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail card
[ "${DRY:-0}" = 1 ] && { kc_end; say "GLIMMER DRY: card made, nothing saved"; exit 0; }
step "publish what passed: files, graph and card"; R=$W/release; mkdir -p "$R"; cp "$OUT"/release/* "$R/"
while read -r a n; do ln -sf "$(readlink -f "$F/$a")" "$R/$n"; done < <(python3 -c "import json; [print(p['from'], p['name']) for p in json.load(open('$OUT/release/files.json'))]")
if python3 "$K/gladpublish.py" "$REL_REPO" "$R" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ]; then cp "$R/README-final.md" "$OUT/"; kc_end; say "GLIMMER DONE: published on $REL_REPO"; exit 0; fi
say "the page was not updated; saving the files and the card in the work repo for STAGE=publish"
put "$FOLDER/release" "$R"/*.gguf "$R/edit.json" "$R/glimmer-wikitext.svg" "$R/files.json"
kc_end; say "GLIMMER LADDER, NOT PUBLISHED: run STAGE=publish on the cheapest pod. This pod can go"
