#!/usr/bin/env bash
# Glimmer again at 11.50 GB with the plan glimsplit.sh found, and at 12.42 and 14.10 GB, the sizes of Xylolabs' next two files (study 40). One A100 with 80 GB, $11.19.
#   1. the plans in plans/ (glimplan.py makes them) and llama.cpp's own files are written with ordinary rounding and scored
#   2. our learned rounding, K types too. A third of its text is now C and C++ (text3.py). A tensor that two sizes hold at the same type is rounded once
#   3. scores, speed in turns with llama.cpp's file, 10 questions and 4 long replies (glimask.py)
#   4. new plans for the Q4_K_M and Q5_K_M sizes, with ordinary rounding, scored only: not worth a run
# Only 11.50 GB was released, after the forward tune in glimcode.sh. The other two are on hold.
# regfetch.py is in ../shared. The upload helper (put.py) and the stage that copied files to the model page are left out.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "GLIMMER REMAKE FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-meta-models/Muse-Glimmer-1.5-30B}; HF_REV=${HF_REV:-4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa}
WORK_REPO=${WORK_REPO:-MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-work}; PAGE=${PAGE:-MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF}; FOLDER=remake
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; WICK_SHA=${WICK_SHA:-9a9548f21ce7e7c73c7c5aa61f6e8e1d112b4938}
TEXT_SHA=${TEXT_SHA:-2fac0c3c803a8dd91f8d777cdfebe03104600ad1}   # Bob's source as the first 3-bit run read it
CURL_SHA=${CURL_SHA:-11b991232fbcaa88e2b1faecac224416b0001e35}; FMT_SHA=${FMT_SHA:-123913715afeb8a437e6388b4473fcc4753e1c9a}   # curl 8.16.0, fmt 11.1.4
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1
JOBS=$(kc_threads); REF=$W/ref-bf16.gguf; IM=$W/imatrix.gguf; SIZES=${SIZES:-11 12 14}; C=${HIN_CHUNKS:-160}
name_of() { python3 -c "import sys; sys.path.insert(0, '$K'); import glimre; print(glimre.NAME['$1'])"; }

[ "${STAGE:-}" = make ] || fail "STAGE is make"
[ "$(awk '{ print $1 }' <<< "$SIZES")" = 11 ] || fail "SIZES starts with 11"
# billions of weights to round for each size, counting what an earlier size already gave
declare -A BW=([11]=25.2 [12]=13.4 [14]=20.8); [[ " $SIZES " == *" 12 "* ]] || BW[14]=25.2
n=0; TOT=0; for s in $SIZES; do [ -s "$K/plans/$s.lines" ] || fail "no plan for size $s"; n=$((n + 1)); TOT=$(awk -v a="$TOT" -v b="${BW[$s]}" 'BEGIN { print a + b }'); done
kc_plan tools=600 rehearse=330 fetch=450 convert=330 imatrix=240 hin=1800 write=600 plain=$((n * 220))
for s in $SIZES; do kc_plan "round$s=$(awk -v b="${BW[$s]}" 'BEGIN { printf "%d", b * 320 }')" "keep$s=300"; done
kc_plan_extra replan=750; kc_plan_wrap speed=$((n * 260)) ask=$((n * 200)) report=60
say "Glimmer 1.5 30B, sizes $SIZES from the measured prices: $HF_MODEL @ $HF_REV"
get() { local d=$1; kc_download "$d" python3 "$K/regfetch.py" "$2" "$d" "${@:3}" >> "$OUT/download-$2.txt" 2>&1 || { tail -4 "$OUT/download-$2.txt"; return 1; }; }

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ $(( $(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9) + $(du -s -BG "$W" | cut -f1 | tr -dc 0-9) )) -ge "${MIN_GB:-430}" ] || fail "under 430 GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
python3 -c 'import torch; assert torch.cuda.is_available()' || fail "torch does not see the card"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
pip install -q -c "$W/pip-keep.txt" numpy sentencepiece protobuf safetensors "transformers==5.26.0" accelerate "huggingface-hub>=2.4,<3" hf_xet tiktoken blobfile >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
step "WickTrim $WICK_SHA, Lamplight $ENGINE_SHA"
fetch() {  # fetch NAME URL SHA: a shallow checkout at $W/NAME
  local d="${W:?}/${1:?}"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD
}
fetch wick https://github.com/MouseWurX/WickTrim.git "$WICK_SHA" || fail "fetch WickTrim"
fetch bobtext https://github.com/MouseWurX/Bob.git "$TEXT_SHA" || fail "fetch Bob's source for the text"
fetch curl https://github.com/curl/curl.git "$CURL_SHA" && fetch fmt https://github.com/fmtlib/fmt.git "$FMT_SHA" || fail "fetch the C and C++ for the text"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
TP=$W/wick/src/wicktrim/scripts; U=$W/ll; B=$U/build/bin
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$U/gguf-py:${PYTHONPATH:-}
bash "$TP/ll_parse_special.sh" "$U" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
# can this token write? Asked before anything is paid for
[ "${DRY:-0}" = 1 ] || { cp "$K/plans/11.lines" "$W/plan-11.lines"; python3 "$K/put.py" "$WORK_REPO" "$FOLDER" "$W/plan-11.lines" > "$OUT/put.log" 2>&1 || { tail -3 "$OUT/put.log"; fail "write to the work repo"; }; }
build() {
  [ -f "$W/built" ] && return 0
  cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$U/build" -j "$JOBS" --target llama-quantize llama-imatrix llama-perplexity llama-bench llama-server >"$OUT/build.log" 2>&1 && touch "$W/built"
}
build || { tail -20 "$OUT/build.log"; fail build; }
kc_begin rehearse
if [ ! -f "$W/rehearsed" ]; then
  step "rehearsal: how long will the input sums and the rounding take on this card"
  get "$W/small" small "$HF_MODEL" "$HF_REV" || fail "small downloads"
  BYTES=$(python3 -c "import json; print(json.load(open('$W/small/model.safetensors.index.json'))['metadata']['total_size'])") || fail "brain size"
  # hours the whole model may take at 4 sweeps, so that all the sizes fit under the cap; fewer sweeps when it is more
  MH=$(awk -v l="$(kc_left)" -v n="$(kc_need wrap)" -v t="$TOT" -v k="$n" 'BEGIN { x = (l - n - 3900 - k * 520) / 3600 / (t / 25.2); printf "%.2f", x < 0.1 ? 0.1 : x }')
  python3 "$TP/hess_rehearse.py" "$W/small/config.json" "$BYTES" "$W/small" "$W/rehearse" --chunks "$C" --rows "${HIN_ROWS:-8}" --round-times 1 --max-hours "$MH" --kind IQ3_XXS > "$OUT/rehearse.log" 2>&1; rc=$?
  rm -rf "${W:?}/rehearse"; grep -E "^rehearsal|^REHEARSAL" "$OUT/rehearse.log" | tee -a "$S"; [ $rc = 0 ] || { tail -8 "$OUT/rehearse.log"; fail "rehearsal (nothing big was downloaded)"; }
  read -r HI RO <<< "$(sed -n 's/^rehearsal: H_in [0-9.]* s a layer, \([0-9.]*\) h for .*, \([0-9.]*\) h for .*$/\1 \2/p' "$OUT/rehearse.log" | tail -1)"
  [ -n "${RO:-}" ] || fail "the rehearsal gave no times"
  kc_measure hin "$(awk -v h="$HI" 'BEGIN { print h * 3600 + 200 }')"; for s in $SIZES; do kc_measure "round$s" "$(awk -v h="$RO" -v b="${BW[$s]}" 'BEGIN { print h * 3600 * b / 25.2 + 120 }')"; done
  sed -n "s/^REHEARSAL OK sweeps //p" "$OUT/rehearse.log" > "$W/rehearsed"
fi
SW=${ROUND_SWEEPS:-$(cat "$W/rehearsed")}
kc_quant_trial "$B/llama-quantize" "$U/gguf-py" IQ3_XXS || fail "could not time llama-quantize"
# the processors write beside the input sums, so only what is left of it counts
HS_S=$(awk -F'\t' '$1 == "hin" { print $2 }' "$KC_STEPS"); WR_S=$(( $(kc_quant_secs "$(awk -v t="$TOT" -v n="$n" 'BEGIN { printf "%.0f", (t + n * 25.2) * 1e9 }')") + n * 200 - HS_S )); kc_measure write "$(( WR_S > 60 ? WR_S : 60 ))"
kc_check_fit
step downloads; kc_begin fetch
get "$W/wiki" wiki || fail "download wikitext-2"; [ -s "$REF" ] && [ -f "$W/hess-done" ] || get "$W/hf" brain "$HF_MODEL" "$HF_REV" || fail "download the brain"
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
python3 "$K/hintext.py" "$W/wiki/wiki-train.txt" "$W/bobtext/app" "$W/hin.txt" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail text
python3 "$K/text3.py" "$W/wiki/wiki-train.txt" "$W/bobtext/app" "$W/text3.txt" "$W/curl" "$W/fmt" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "rounding text"
kc_begin convert; step "BF16 reference"
[ -s "$REF" ] || {
  python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  python3 "$U/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF" || { tail -5 "$OUT/convert.log"; fail convert; }
}
kc_begin imatrix; step "importance matrix, on the text the prices were measured with"
[ -s "$IM" ] || { "$B/llama-imatrix" -m "$REF" -f "$W/hin.txt" -c 2048 --chunks "${IM_CHUNKS:-64}" -ngl 99 -o "$IM.part" --output-format gguf > "$OUT/imatrix.log" 2>&1 && mv -f "$IM.part" "$IM"; } || { tail -5 "$OUT/imatrix.log"; fail imatrix; }

many() {  # many EMBEDDINGS OUTPUT-LAYER NAME=LINES...: the files with ordinary rounding, each tensor quantized once a type
  local e=$1 h=$2 A=() x; shift 2; for x in "$@"; do A+=(--file "$x"); done
  nice -n 5 python3 "$TP/quant_many.py" "$REF" "$IM" "$F" "$B/llama-quantize" "$KC_QUANT_THREADS" --extra "token-embedding-type=$e" "output-tensor-type=$h" "${A[@]}" >> "$OUT/quant_many.log" 2>&1
}
check() { python3 "$K/glimre.py" check "$1" "$F/$2.gguf" "$3" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ]; }
stock_of() { case $1 in 11) echo IQ3_XXS;; 12) echo IQ3_S;; 14) echo Q3_K_M;; esac; }
PL=(); for s in $SIZES; do PL+=("N-$s=$K/plans/$s.lines"); done
writer() {  # on the processors, beside the input sums
  many q4_K q5_K "${PL[@]}" || return 1; local s t
  for s in $SIZES; do t=$(stock_of "$s"); [ -s "$F/STOCK-$t.gguf" ] && continue
    nice -n 5 "$B/llama-quantize" --imatrix "$IM" --token-embedding-type q4_K --output-tensor-type q6_K "$REF" "$F/STOCK-$t.part" "$t" "$KC_QUANT_THREADS" >> "$OUT/quant_many.log" 2>&1 && mv -f "$F/STOCK-$t.part" "$F/STOCK-$t.gguf" || return 1
  done; }
step "the plans and the stock files, on the processors, beside the input sums"; writer & WR=$!
RX='^blk\.[0-9]+\.(attn_(gate|k|output|q|v)|ffn_(down|gate|up))\.weight$'; HS=$W/hess; kc_begin hin
if [ ! -f "$W/hess-done" ]; then
  step "input sums of every planned tensor, on the new text"
  rm -rf "${W:?}/hess"; mkdir -p "$HS"
  python3 "$TP/hess_hf.py" --model "$W/hf" --text "$W/text3.txt" --out "$HS" --chunks "$C" --ctx 2048 --devices 1 --no-out --by-layer "${HIN_ROWS:-8}" --match-gguf "$REF" --only "$RX" > "$OUT/hess.log" 2>&1 || { tail -8 "$OUT/hess.log"; fail "input sums"; }
  touch "$W/hess-done"; grep "chunks of 2048" "$OUT/hess.log" | tail -1 | tee -a "$S"; say "input sums: $(find "$HS" -name '*.pt' | wc -l) tensors"
fi
[ "${DRY:-0}" = 1 ] || rm -rf "${W:?}/hf"
kc_begin write; wait "$WR" || { tail -4 "$OUT/quant_many.log"; fail "write the files"; }
for s in $SIZES; do check "$K/plans/$s.lines" "N-$s" q5_k || fail "the types of size $s"; done

kld() { KLD_BASE="$W/base-$2.kld" bash "$TP/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
score() {  # score NAME: both texts
  kld "$W/wiki/wiki-test.txt" kld "$1=$F/$1.gguf"; kld "$W/code.txt" kld-code "$1=$F/$1.gguf"; local t
  for t in kld kld-code; do grep "^$1	" "$OUT/$t/kld.tsv" | sed "s/^/$([ $t = kld ] && echo wiki || echo code): /" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { say "$1: no score ($t.log)"; tail -3 "$OUT/$t/kld-$1.log" 2>/dev/null; return 1; }; done
}
kc_begin plain; step "the plans with ordinary rounding, and stock: the plan of size 11 should come back at 0.0689 and 0.0465"
for s in $SIZES; do score "N-$s" && score "STOCK-$(stock_of "$s")" || fail "score size $s"; done

UNSAVED=""
keep() { [ "${DRY:-0}" = 1 ] && { say "DRY: $1 not saved"; return 0; }; local i; for i in 1 2 3; do python3 "$K/put.py" "$WORK_REPO" "$FOLDER" "$2" 2>"$OUT/put.err" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] && return 0; sleep 20; done; UNSAVED="$UNSAVED $1"; tail -2 "$OUT/put.err"; say "NOT SAVED: $1"; }
DONE=(); MADE=""
for s in $SIZES; do
  kc_begin "round$s"; step "our rounding, size $s"
  if [ ! -s "$F/R-$s.gguf" ]; then
    [ "$(( $(awk -F'\t' -v n="round$s" '$1 == n { print $2 }' "$KC_STEPS") * 85 / 100 + $(kc_reserve) ))" -le "$(kc_left)" ] || { say "SIZE $s SKIPPED: the time left under the cap is too short for its rounding"; break; }
    python3 "$K/glimre.py" split "$K/plans/$s.lines" "$W" ${DONE[@]+"${DONE[@]}"} | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "what to round for size $s"
    one() { [ -s "$W/$1.rx" ] || { cp "$F/N-$s.gguf" "$W/R-$1.gguf"; return; }; python3 "$TP/iq_round.py" --ref "$REF" --file "$F/N-$s.gguf" --hess "$HS" --out "$W/R-$1.gguf" --match "$(cat "$W/$1.rx")" --sweeps "$SW" --report "$OUT/round-$s-$1.json" > "$OUT/round-$s-$1.log" 2>&1 || { tail -5 "$OUT/round-$s-$1.log"; return 1; }; }
    one even & E=$!; one odd & O=$!; wait "$E"; a=$?; wait "$O"; b=$?; [ $a = 0 ] && [ $b = 0 ] || fail "round size $s"
    tail -qn1 "$OUT/round-$s-even.log" "$OUT/round-$s-odd.log" 2>/dev/null | tee -a "$S"
    TK=(); [ -s "$W/odd.rx" ] && TK+=(--take "$W/R-odd.gguf=$(cat "$W/odd.rx")"); while IFS= read -r l; do TK+=(--take "$l"); done < "$W/takes.txt"
    python3 "$TP/gguf_mix.py" "$W/R-even.gguf" "$F/R-$s.gguf.part" ${TK[@]+"${TK[@]}"} > "$OUT/mix-$s.log" 2>&1 && mv -f "$F/R-$s.gguf.part" "$F/R-$s.gguf" || { tail -3 "$OUT/mix-$s.log"; fail "join size $s"; }
    rm -f "${W:?}/R-even.gguf" "${W:?}/R-odd.gguf"
  fi
  check "$K/plans/$s.lines" "R-$s" q5_k || fail "the types of rounded size $s"; DONE+=("$F/R-$s.gguf=$K/plans/$s.lines")
  kc_begin "keep$s"; score "R-$s" || fail "score size $s"; MADE="$MADE $s"; ln -sf "$F/R-$s.gguf" "$W/$(name_of "$s")"; keep "$s" "$W/$(name_of "$s")"
done

kc_begin replan; step "new plans for Q4_K_M and Q5_K_M, unrounded, scored only"
again() { many "$2" q6_K "$1=$K/plans/$1.lines" && check "$K/plans/$1.lines" "$1" q6_k && score "$1"; }
for x in "RE-4K q4_K" "RE-5 q5_K"; do read -r n4 e <<< "$x"; kc_opt "$n4" "$(( $(kc_quant_secs 25200000000) + 190 ))" again "$n4" "$e" || say "$n4: not scored"; done

kc_begin speed; step "write speed in turns with stock, 5 rounds"
bench() { "$B/llama-bench" -m "$F/$1.gguf" -p 512 -n 128 -ngl "${NGL:-99}" -fa 1 -r "${BENCH_R:-3}" -o csv > "$W/bench.csv" 2>"$OUT/bench.err" && mv -f "$W/bench.csv" "$OUT/$2" || { say "$1: llama-bench failed"; return 1; }; }
T=(); for s in $MADE; do T+=("R-$s" "STOCK-$(stock_of "$s")"); done
for i in 1 2 3 4 5; do for x in "${T[@]}"; do bench "$x" "speed$i-$x.csv" || break 2; done; T=("${T[@]:1}" "${T[0]}"); done
kc_begin ask; step "10 questions and 4 long replies"
for s in $MADE; do for x in "R-$s" "STOCK-$(stock_of "$s")"; do say "$x: $(python3 "$K/glimask.py" "$B/llama-server" "$F/$x.gguf" "$OUT/ask-$x.json" 2>&1 | tail -1)"; done; done
# shellcheck disable=SC2086
kc_begin report; step report; python3 "$K/glimre.py" report "$OUT" "$F" $SIZES | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
keep result "$OUT/result.json"
[ -z "$UNSAVED" ] || fail "SAVE:$UNSAVED only on this pod, keep it"
kc_end; say "GLIMMER REMAKE DONE:$MADE made and saved in $WORK_REPO/$FOLDER, the page is as it was. This pod can go"
