#!/usr/bin/env bash
# Cascade 3 at 15.19, 16.00 and 17.00 GB, between our 14.31 and 17.98 GB files, and a mix at 17.98 GB (studies 31 and 32 in docs/studies.md).
# Nothing is quantized or rounded here: every expert weight is copied from one of our finished files, which hold them already rounded at
# Q2_0 (OURS-14), MXFP4 (OURS-18) and IQ4_NL (OURS-19). casplan.py made the choice (plans.json), casmix.py applies it.
#   1. our 17.98 GB file is scored again; if its score does not come back the same, nothing here compares
#   2. the four mixes: written (gguf_mix.py), types checked, scored on wikitext-2 and code, 10 questions and 4 long replies
#   3. the four public files we found between 13.8 and 17.2 GB, scored the same way
#   4. write speed in turns with our 17.98 GB file, the checks (casmix.py table), and the mixes saved to the work repository
# The texts, the BF16 reference and the settings are those of ../cascade-19gb. The upload helper put.py is left out.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/pub"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "CASCADE MIX FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-nvidia/Nemotron-Labs-Cascade-3-30B-A3B}; HF_REV=${HF_REV:-69f8b672dd1512d2c3025183798d2276ef400c52}
WORK_REPO=${WORK_REPO:-MouseWurX/Nemotron-Cascade3-30B-WickTrim-work}; NAME=Nemotron-Labs-Cascade-3-30B-A3B-WICK
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1
JOBS=$(kc_threads); REF=$W/ref-bf16.gguf; SIZES="16 17 15 18"
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
C3=Nemotron-Labs-Cascade-3-30B-A3B
PAGE="MouseWurX/$C3-WickTrim-GGUF 21800519d6a310e2e7229b201bb50dacbda26513 $C3-WICK"; NP="netprojects/$C3-GGUF 93edfed384a4b83720302025f1719c81708f06d5 $C3-LayerFit"
OWN=("OURS-18 $PAGE-18GB-R-MXFP4.gguf 17980128864" "OURS-14 $PAGE-14GB-R-MXFP4.gguf 14308277888" "OURS-19 $PAGE-19GB-R-IQ4_NL.gguf 18898091648")
PUB=("NETP-L $NP-Q2_0_L.gguf 16001510528" "XYLO-Q3 Xylolabs/$C3-GGUF 0e1d1280da58c88e3e4ea4125b7f35b1fc5baacd $C3-Q3_M.gguf 17038702272"
     "FISKQ 0xref/$C3-FiskQ-GGUF fd6b1029c9f1d49ffa9c830bfe806ebef840be0e $C3-FiskQ-MXFP4.gguf 17118098464" "NETP-M $NP-Q2_0_M.gguf 13846293632")
kc_plan tools=560 fetch=380 convert=330 base=260; kc_plan_extra public=440; kc_plan_wrap mixes=900 speed=420 save=300 report=20
say "Cascade 3 30B, sizes between 14.3 and 18 GB, mixed from our rounded files: $HF_MODEL @ $HF_REV"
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
    cmake --build "$U/build" -j "$JOBS" --target llama-perplexity llama-bench llama-server >"$OUT/build.log" 2>&1 && touch "$W/built"
}
build || { tail -20 "$OUT/build.log"; fail build; }
kc_check_fit
step downloads; kc_begin fetch
get "$W/wiki" wiki || fail "download wikitext-2"; get "$W/hf" brain "$HF_MODEL" "$HF_REV" || fail "download the brain"
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
pull() { local x n r v f b; for x in "$@"; do read -r n r v f b <<< "$x"; [ -s "$F/$n.gguf" ] || { get "$W/pub/$n" file "$r" "$v" "$f" "$b" && mv -f "$W/pub/$n/$f" "$F/$n.gguf"; } || return 1; done; }
( pull "${OWN[@]}" || exit 1; pull "${PUB[@]}" ) & DP=$!
wait_file() { while [ ! -s "$F/$1.gguf" ]; do kill -0 "$DP" 2>/dev/null || { [ -s "$F/$1.gguf" ] && return 0; return 1; }; sleep 3; done; }
kc_begin convert; step "BF16 reference"
if [ ! -s "$REF" ]; then
  python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  python3 "$U/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF" || { tail -5 "$OUT/convert.log"; fail convert; }
fi
rm -rf "${W:?}/hf"
kld() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
score() {
  kld "$W/wiki/wiki-test.txt" kld "$1=$F/$1.gguf"; kld "$W/code.txt" kld-code "$1=$F/$1.gguf"; local t
  for t in kld kld-code; do grep "^$1	" "$OUT/$t/kld.tsv" | sed "s/^/$([ $t = kld ] && echo wiki || echo code): /" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { say "$1: no score ($t.log)"; tail -3 "$OUT/$t/kld-$1.log" 2>/dev/null; return 1; }; done
}
ask() { python3 "$K/casask.py" "$B/llama-server" "$F/$1.gguf" "$OUT/complete-$1.txt" "$OUT/ask-$1.json" | sed "s/^/$1: /" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { say "$1: the questions did not run"; tail -2 "$OUT/ask-$1.json.log"; }; }
kc_begin base; step "the reference, and our 17.98 GB file again: 0.0526 on wiki, or nothing here compares"
for n in OURS-18 OURS-14 OURS-19; do wait_file $n || fail "download $n"; done
score OURS-18 || fail "score OURS-18"
[ "${DRY:-0}" = 2 ] || awk -F'\t' '$1 == "OURS-18" { d = $2 - 0.052595; exit !(d < 0.002 && d > -0.002) }' "$OUT/kld/kld.tsv" || fail "the control: our 17.98 GB file does not score what its page says"
score OURS-14 || true
kc_begin mixes; step "the mixes"
for s in $SIZES; do
  mapfile -t t < <(python3 "$K/casmix.py" takes "$s" "$F"); [ ${#t[@]} = 4 ] || fail "plan $s"
  [ -s "$F/MIX-$s.gguf" ] || python3 "$TP/gguf_mix.py" "$F/OURS-18.gguf" "$F/MIX-$s.gguf" "${t[@]}" >> "$OUT/mix.log" 2>&1 || { tail -3 "$OUT/mix.log"; fail "mix $s"; }
  echo "MIX-$s $(python3 "$K/casmix.py" check "$s" "$F/MIX-$s.gguf")" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] && grep -q "^MIX-$s [0-9]" "$S" || fail "the types of mix $s"
  score "MIX-$s" || fail "score mix $s"; ask "MIX-$s"
done
kc_begin public; step "the public files of those sizes"
for x in "${PUB[@]}"; do n=${x%% *}; wait_file "$n" || { say "$n: not downloaded"; continue; }; kc_opt public 110 score "$n" || say "$n was not scored"; done
kc_begin speed; step "write speed in turns with our 17.98 GB file"; wait "$DP" || true
bench() { "$B/llama-bench" -m "$F/$1.gguf" -p 512 -n 128 -ngl 99 -fa 1 -r 3 -o csv > "$W/bench.csv" 2>"$OUT/bench.err" && mv -f "$W/bench.csv" "$OUT/speed$2-$1.csv"; }
T=(OURS-18); for s in $SIZES; do T+=("MIX-$s"); done
for i in 1 2 3 4 5; do for x in "${T[@]}"; do bench "$x" "$i" || say "speed of $x: round $i failed"; done; T=("${T[@]:1}" "${T[0]}"); done
kc_begin report; python3 "$K/casmix.py" table "$OUT" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
kc_begin save
name_of() { [ "$1" = 18 ] && echo "$NAME-18GB-R2-MXFP4" || echo "$NAME-$1GB-R-MXFP4"; }
for s in $SIZES; do ln -sf "$F/MIX-$s.gguf" "$W/$(name_of "$s").gguf"; [ "${DRY:-0}" = 0 ] || continue
  python3 "$K/put.py" "$WORK_REPO" sizes "$W/$(name_of "$s").gguf" 2>"$OUT/put.err" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { tail -3 "$OUT/put.err"; say "MIX-$s NOT SAVED: keep the pod"; }; done
kc_end; say "CASCADE MIX DONE: the page is as it was. This pod can go"
