#!/usr/bin/env bash
# The 2-bit NemoChonk file, second half (study 33 in docs/studies.md), on one A100 with 80 GB. The first half is nemomjf.sh.
#   1. every expert layer: the inputs its experts read (x_dump), their sums (x_to_hess.py), and the layer at IQ2_XXS
#   2. the price of each type for each weight, on every 8th expert (../prices/nemochonk/err-experts.tsv); eight layers squeezed alone show the
#      real cost (probe-kld.tsv) and put the prices on that scale (plain_correct.py); a sample shows what our rounding takes away (gain.json)
#   3. the plan (plain_plan.py): the experts get the bytes that Xylolabs' experts take, 24.36 GB. All of them at IQ2_XXS would be 23.25 GB, so
#      1.1 GB goes to the weights that need it. Everything outside the experts stays as Mistral ships it (Q8_0)
#   4. learned rounding (iq_round.py), the costliest layer first; KLD on wikitext-2 test and on C and C++ code, speed in turns, questions
# The eight layers of step 2 were scored on the same two texts as the finished file. ../fresh-text has scores on texts that nothing here read.
# calib.txt, calib-test.txt and the replies they hold are private. The upload helper (nemosave.py) is left out.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; H=$W/hess; mkdir -p "$OUT" "$F" "$H" "$W/flags"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "NEMO TRIM FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
REPO=${REPO:-ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF}; REV=${REV:-f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b}
FILE=${FILE:-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf}; BYTES=${BYTES:-53382640032}; SRC=mistralai/NemoChonk-Nano-95B-A7B-Preview; SRC_REV=001e8a39c5a0559a4da5683056bcc5547f0a2a18
WORK_REPO=${WORK_REPO:-MouseWurX/NemoChonk-Nano-95B-A7B-Preview-WickTrim-work}; NAME=${NAME:-NemoChonk-Nano-95B-A7B-Preview-WICK-2-R-IQ2_XXS}
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export KLD_CHUNKS=${KLD_CHUNKS:-16} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=1 HF_HUB_ENABLE_HF_TRANSFER=1 LLAMA_GUPPI=0
BASE=IQ2_XXS; UP=${UP:-IQ2_XS IQ2_S IQ3_XXS}; BUDGET=${BUDGET:-24360517632}; XCH=${XCH:-192}; XROWS=${XROWS:-8192}; BATCH=${BATCH:-16}; NPROBE=${NPROBE:-8}
JOBS=$(kc_threads); REF=$W/brain/$FILE; M=${MJF_DIR:-/workspace/nemomjf-out}; NP=$K/nemopart.py
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
# seconds, from the two A100 checks (Dec 22): inputs 209 for 128 chunks (192 here), sums 152 beside them, rounding 515 a layer, 42 a score, 53 GB written in about 70
kc_plan tools=560 trial=60 fetch=300 base=150 inputs=8700 stock=260 price=700 probes=1350 plan=500 round=15100; kc_plan_extra jobs=240; kc_plan_wrap score=220 save=480 speed=720 ask=420
say "NemoChonk WickTrim at 2 bits, second half: $REPO/$FILE @ $REV, scripts $BOB_SHA, Lamplight $ENGINE_SHA"
for x in calib.txt calib-test.txt mjf.gguf; do
  s=$(grep -hE "^[0-9a-f]{64}  $x\$" "$M/summary.txt" 2>/dev/null | tail -1 | cut -c1-64); [ -s "$M/$x" ] && [ -n "$s" ] && [ "$(sha256sum "$M/$x" | cut -c1-64)" = "$s" ] || fail "the first half's $x is missing in $M, or is not the file its summary.txt names"
done

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ $(( $(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9) + $(du -s -BG "$W" | cut -f1 | tr -dc 0-9) )) -ge "${MIN_GB:-900}" ] || fail "under 900 GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
python3 -c 'import torch; assert torch.cuda.is_available()' || fail "torch does not see the card"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
pip install -q -c "$W/pip-keep.txt" numpy "huggingface-hub>=2.4,<3" hf_transfer hf_xet >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
# the work repo is made now, so a token that can't write shows before anything is paid for
if [ "${DRY:-0}" != 1 ]; then python3 "$K/nemosave.py" ready "$WORK_REPO" "$SRC" "$SRC_REV" 2>&1 | tail -1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the work repo"; fi
step "Bob $BOB_SHA, Lamplight $ENGINE_SHA"
fetch() {  # fetch NAME URL SHA: a shallow checkout at $W/NAME
  local d="${W:?}/${1:?}"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD
}
fetch bob https://github.com/MouseWurX/Bob.git "$BOB_SHA" || fail "fetch Bob"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$W/bob/app/model-lab/forge/pod; export TP=$P/trellis; U=$W/ll; B=$U/build/bin
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$U/gguf-py:${PYTHONPATH:-}
bash "$TP/ll_parse_special.sh" "$U" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
build() {
  [ -f "$W/built" ] && return 0
  cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$U/build" -j "$JOBS" --target llama-quantize llama-perplexity llama-bench llama-server >"$OUT/build.log" 2>&1 &&
    bash "$P/gsq/build.sh" "$U" "$U/build" > "$OUT/x_dump-build.txt" 2>&1 && touch "$W/built"
}
get() { local d=$1; kc_download "$d" python3 "$K/nemofetch.py" "$d" "${@:2}" >> "$OUT/download.txt" 2>&1 || { tail -4 "$OUT/download.txt"; return 1; }; }
build || { tail -20 "$OUT/build.log"; tail -5 "$OUT/x_dump-build.txt"; fail build; }
kc_begin trial; kc_quant_trial "$B/llama-quantize" "$U/gguf-py" "$BASE" || fail "could not time llama-quantize"
kc_check_fit

step downloads; kc_begin fetch; mkdir -p "$W/brain" "$W/wiki"
get "$W/wiki" wiki || fail "download wikitext-2"
[ -f "$W/flags/brain" ] || { get "$W/brain" "$REPO" "$REV" "$FILE" "$BYTES" && touch "$W/flags/brain"; } || fail "download the brain"
python3 "$NP" check "$M/mjf.gguf" "$REF" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "mjf.gguf"
[ -s "$W/text.txt" ] || python3 "$NP" text "$M/calib.txt" "$W/bob/app" "$W/text.txt" "$XCH" 2048 | tee -a "$S"; [ -s "$W/text.txt" ] || fail text
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
read -ra LAYERS <<< "$(python3 "$NP" list "$REF")"; N=${#LAYERS[@]}; [ "$N" -ge 3 ] || fail "expert layers"
kld() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
score() {  # score NAME: both texts
  kld "$W/wiki/wiki-test.txt" kld "$1=$F/$1.gguf"; kld "$W/code.txt" kld-code "$1=$F/$1.gguf"; local t
  for t in kld kld-code; do grep "^$1	" "$OUT/$t/kld.tsv" | sed "s/^/$([ $t = kld ] && echo wiki || echo code): /" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { say "$1: no score ($t.log)"; tail -3 "$OUT/$t/kld-$1.log" 2>/dev/null; return 1; }; done
}
only() { echo "^blk\\.$1\\.ffn_(up|down)_exps\\.weight\$"; }
mix() { local n=$1; shift; [ -s "$F/$n.gguf" ] || python3 "$TP/gguf_mix.py" "$REF" "$F/$n.gguf" "$@" > "$OUT/mix-$n.log" 2>&1 || { tail -3 "$OUT/mix-$n.log"; return 1; }; }
step "the release's odds on both texts"; kc_begin base
kld "$W/wiki/wiki-test.txt" kld && kld "$W/code.txt" kld-code || { tail -5 "$OUT/kld/base.log"; fail "the release in Lamplight"; }

# three lines of work side by side: the card reads a layer's inputs, sums up the layer before it, and the processors write the layer before that
QT=$(( KC_QUANT_THREADS > 6 ? KC_QUANT_THREADS - 3 : KC_QUANT_THREADS ))
waitfor() { while [ ! -f "$W/flags/$1" ]; do [ -f "$W/flags/failed" ] && return 1; sleep 2; done; }
bad() { echo "$*" > "$W/flags/failed"; return 1; }
sums() {
  local L; for L in "${LAYERS[@]}"; do [ -f "$W/flags/h$L" ] && continue
    waitfor "x$L" || return 1; rm -rf "${W:?}/hs-${L:?}"
    python3 "$TP/x_to_hess.py" --x "$W/x-$L" --out "$W/hs-$L" --bf16 --grads "$M/mjf.gguf" > "$OUT/sums-$L.log" 2>&1 || { bad "input sums of layer $L"; return 1; }
    mv -f "$W/hs-$L"/*.pt "$H/" && mv -f "$W/hs-$L/info.json" "$H/info.json" || { bad "save the sums of layer $L"; return 1; }
    touch "$W/flags/h$L"; rm -rf "${W:?}/x-${L:?}" "${W:?}/hs-${L:?}"
  done; }
quant() { nice -n 5 "$B/llama-quantize" --allow-requantize --imatrix "$1" --tensor-type "_exps=${3,,}" "$2" "$4.part" Q8_0 "$QT" >> "$OUT/quant.log" 2>&1 && mv -f "$4.part" "$4"; }
write() {
  local L T; for L in "${LAYERS[@]}"; do [ -f "$W/flags/q$L" ] && continue
    waitfor "h$L" || return 1
    python3 "$NP" slice "$REF" "$L" "$F/w-$L.gguf" && python3 "$NP" imatrix "$H" "$L" "$F/im-$L.gguf" && quant "$F/im-$L.gguf" "$F/w-$L.gguf" "$BASE" "$F/L-$L.gguf" &&
      python3 "$NP" slice "$REF" "$L" "$F/w-$L.gguf" "${EVERY:-8}" && python3 "$NP" imatrix "$H" "$L" "$F/ims-$L.gguf" "${EVERY:-8}" || { bad "write layer $L"; return 1; }
    for T in $BASE $UP; do quant "$F/ims-$L.gguf" "$F/w-$L.gguf" "$T" "$F/S-$L-$T.gguf" || { bad "write layer $L at $T"; return 1; }; done
    rm -f "${F:?}/w-${L:?}.gguf" "${F:?}/ims-${L:?}.gguf"; touch "$W/flags/q$L"
  done; }
step "the inputs of $N expert layers, their sums, and the layers at 2 bits"; kc_begin inputs; rm -f "${W:?}/flags/failed"
sums & SP=$!; write & WP=$!; T1=$(date +%s); n=0
for L in "${LAYERS[@]}"; do
  [ -f "$W/flags/x$L" ] && continue
  while [ "$(find "$W" -maxdepth 1 -name 'x-*' | wc -l)" -ge 3 ]; do [ -f "$W/flags/failed" ] && break; sleep 3; done  # a layer's inputs are about 33 GB
  [ -f "$W/flags/failed" ] && break
  mkdir -p "$W/x-$L"
  "$B/x_dump" -m "$REF" --x-text "$W/text.txt" --x-match "^blk\.$L\.ffn_(up|down)_exps\.weight" --x-out "$W/x-$L" --x-chunks "$XCH" --x-rows "$XROWS" -c 2048 -ngl 99 > "$OUT/x_dump-$L.log" 2>&1 && [ -s "$W/x-$L/info.json" ] || { tail -5 "$OUT/x_dump-$L.log"; bad "x_dump layer $L"; break; }
  touch "$W/flags/x$L"; n=$((n + 1))
  [ $n = 3 ] && { kc_measure inputs $(( ($(date +%s) - T1) * N / 3 + 500 )); kc_check_fit; }
done
wait "$SP"; wait "$WP"; [ -f "$W/flags/failed" ] && { tail -5 "$OUT/quant.log"; fail "$(cat "$W/flags/failed")"; }
cat "$OUT"/sums-*.log | awk '/^x_to_hess:/ { t++; n += $(NF - 2) } END { printf "input sums: %d tensors, %d expert matrices that no word reached\n", t, n }' | tee -a "$S"

kc_begin stock; step "every expert at $BASE, ordinary rounding"
O=(); for L in "${LAYERS[@]}"; do O+=(--take "$F/L-$L.gguf=$(only "$L")"); done
mix STOCK "${O[@]}" && score STOCK || fail "the ordinary file"
kc_begin price; step "what each type costs each tensor"
# shellcheck disable=SC2086
[ -s "$OUT/cost-raw.tsv" ] || python3 "$NP" drift "$REF" "$H" "$F" "$OUT/cost-raw.tsv" $BASE $UP > "$OUT/drift.log" 2>&1 || { tail -5 "$OUT/drift.log"; fail "price the types"; }
PR=$(python3 "$TP/plain_probe.py" --pick "$NPROBE" --err "$OUT/cost-raw.tsv") || fail "pick the probe layers"
[ -s "$OUT/gain.json" ] || python3 "$NP" gain "$REF" "$H" "$F" "$PR" "$OUT/gain.json" $BASE $UP > "$OUT/gain.log" 2>&1 || { tail -5 "$OUT/gain.log"; fail "rounding on a sample"; }
tail -1 "$OUT/gain.log" | tee -a "$S"
kc_begin probes; step "layers $PR squeezed alone"
for L in $PR; do
  grep -qs "^PROBE-$L	" "$OUT/kld-code/kld.tsv" && grep -qs "^PROBE-$L	" "$OUT/kld/kld.tsv" && continue
  mix "PROBE-$L" --take "$F/L-$L.gguf=$(only "$L")" && score "PROBE-$L" || fail "layer $L alone"
  rm -f "${F:?}/PROBE-${L:?}.gguf"
done
kc_begin plan; step "the plan"
python3 "$NP" probes "$OUT/probes.tsv" "$OUT/kld/kld.tsv" "$OUT/kld-code/kld.tsv" && mkdir -p "$W/cost" || fail "the probe table"
python3 "$TP/plain_probe.py" --err "$OUT/cost-raw.tsv" --kld "$OUT/probes.tsv" --type "$BASE" --layers "$PR" --out "$OUT/probe.txt" | tee -a "$S"  # a wide spread is what the next line corrects
python3 "$TP/plain_correct.py" --err "$OUT/cost-raw.tsv" --kld "$OUT/probes.tsv" --type "$BASE" --out "$W/cost" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "put the costs on the measured scale"
python3 "$NP" adjust "$W/cost/cost-raw.tsv" "$OUT/gain.json" "$OUT/cost.tsv" || fail "the costs after our rounding"
python3 "$TP/plain_plan.py" --err "$OUT/cost.tsv" --budget-bytes "$BUDGET" --out "$OUT/types.txt" --report "$OUT/plan.json" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail plan
ORDER=$(python3 "$NP" order "$OUT/plan.json" "$OUT/cost.tsv" "$BASE") || fail "the order of the layers"
say "layers, costliest first (+: holds a tensor above $BASE): $ORDER"
O=()
for x in $ORDER; do L=${x%+}
  if [ "$x" = "$L" ]; then ln -sf "$F/L-$L.gguf" "$F/P-$L.gguf"
  elif [ ! -s "$F/P-$L.gguf" ]; then
    python3 "$NP" slice "$REF" "$L" "$F/w-$L.gguf" && "$B/llama-quantize" --allow-requantize --imatrix "$F/im-$L.gguf" --tensor-type-file "$OUT/types.txt" "$F/w-$L.gguf" "$F/P-$L.part" Q8_0 "$KC_QUANT_THREADS" >> "$OUT/quant.log" 2>&1 && mv -f "$F/P-$L.part" "$F/P-$L.gguf" || { tail -5 "$OUT/quant.log"; fail "write layer $L"; }
    rm -f "${F:?}/w-${L:?}.gguf"
  fi
  O+=(--take "$F/P-$L.gguf=$(only "$L")")
done
mix PLAN "${O[@]}" && score PLAN || fail "the planned file"

kc_begin round; step "our rounding, layer by layer"; T1=$(date +%s); n=0; SECS=${LAYER_SECS:-540}; LEFT=""
for x in $ORDER; do L=${x%+}; [ -s "$F/R-$L.gguf" ] && continue
  [ $(( SECS + $(kc_reserve) )) -le "$(kc_left)" ] || { LEFT="$LEFT $L"; continue; }
  python3 "$TP/iq_round.py" --ref "$REF" --file "$F/P-$L.gguf" --hess "$H" --out "$F/R-$L.gguf" --match "$(only "$L")" --batch "$BATCH" --report "$OUT/round-$L.json" > "$OUT/round-$L.log" 2>&1 || { tail -5 "$OUT/round-$L.log"; fail "round layer $L"; }
  echo "layer $L: $(tail -1 "$OUT/round-$L.log")" | tee -a "$S"; n=$((n + 1)); SECS=$(( ($(date +%s) - T1) / n + 30 ))
  [ $n = 2 ] && kc_measure round $(( SECS * N ))
done
[ -z "$LEFT" ] || say "OUT OF TIME: layers$LEFT keep the ordinary rounding"
kc_begin score; O=(); for x in $ORDER; do L=${x%+}; f=$F/R-$L.gguf; [ -s "$f" ] || f=$F/P-$L.gguf; O+=(--take "$f=$(only "$L")"); done
step "the finished file"; for t in kld kld-code kld-jobs; do [ ! -f "$OUT/$t/kld.tsv" ] || sed -i "/^WICK-R\t/d" "$OUT/$t/kld.tsv"; done  # started again, the file may hold more rounded layers
rm -f "${F:?}/WICK-R.gguf"; mix WICK-R "${O[@]}" && python3 "$NP" stamp "$F/WICK-R.gguf" && score WICK-R || fail "score the finished file"
kc_begin save; step "save it before anything else can go wrong"
if [ "${DRY:-0}" = 1 ]; then say "DRY: not saved"; else python3 "$K/nemosave.py" file "$WORK_REPO" "$F/WICK-R.gguf" "$NAME.gguf" 2>&1 | tail -2 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || say "NOT SAVED YET: tried again at the end"; fi
kc_begin speed; step "write speed, ours and the ordinary file in turns"
bench() { "$B/llama-bench" -m "$F/$1.gguf" -p 512 -n 128 -ngl 99 -fa 1 -r 5 -o csv > "$W/bench.csv" 2>"$OUT/$2.err" && mv -f "$W/bench.csv" "$OUT/$2" || { say "$1: llama-bench failed"; return 1; }; }
for i in 1 2 3 4 5 6 7; do O="WICK-R STOCK"; [ $((i % 2)) = 0 ] && O="STOCK WICK-R"; for x in $O; do bench "$x" "speed$i-$x.csv" || break 2; done; done
kc_begin ask; step questions
for x in WICK-R STOCK; do python3 "$K/nemoask.py" "$B/llama-server" "$F/$x.gguf" "$OUT/ask-$x.json" 2>&1 | tail -1 | sed "s/^/$x: /" | tee -a "$S"; done
kc_begin jobs; step "held-out job text"
heldout() { kld "$M/calib-test.txt" kld-jobs WICK-R="$F/WICK-R.gguf" STOCK="$F/STOCK.gguf"; }
kc_opt jobs 240 heldout || say "held-out job text: not scored"
kc_end; python3 "$K/nemoreport.py" "$OUT" "$F" "$NAME.gguf" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
[ "${DRY:-0}" = 1 ] && { say "NEMO TRIM DRY DONE"; exit 0; }
python3 "$K/nemosave.py" file "$WORK_REPO" "$F/WICK-R.gguf" "$NAME.gguf" "$OUT/result.json" "$OUT/types.txt" 2>&1 | tail -2 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "SAVE: the file is only on this pod, keep it"
say "NEMO TRIM DONE: $NAME.gguf is in $WORK_REPO. This pod can go"
