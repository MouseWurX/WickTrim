#!/usr/bin/env bash
# The 27.3 GB NemoChonk file (study 37), and the fresh-text scores, questions and speeds of all five sizes (study 38). One A100 with 80 GB.
# Our 29.8 GB file keeps everything outside its experts at Q8_0. Here those parts go to 3 to 5 bits, where nemorest.sh had measured that it costs least:
#   S1 27.86 GB   output, shared experts, dense layers, mixing attention at Q5_K, embeddings at IQ3_XXS
#   S2 27.56 GB   the same with mixing attention at IQ4_XS
#   S3 27.32 GB   and shared experts and dense layers at IQ4_XS, plain attention at Q5_K. This one was published
# The experts keep our learned rounding, untouched. The other parts are written from Mistral's own BF16 weights with llama.cpp's ordinary rounding.
# The smallest mix that beats Xylolabs' 28.2 GB file by 2% on all three fresh texts was chosen, so for the choice of this one file the fresh texts are not fresh.
# round1.json is ../fresh-text/nemochonk.json: the rivals' scores, used only if our 29.8 GB file scores the same as it did there. The texts are in ../fresh-text/SOURCES.txt.
# Speed is compared with our 40 GB file, which has llama.cpp's own IQ3_XXS types in every expert. The bar is 90%.
# Not tried: our learned rounding on these parts. The routers (0.18 GB) and the joining matrices stay as they are. The upload helper (nemosave.py) is left out.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/pub" "$W/flags"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "NEMO SMALL FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
N=NemoChonk-Nano-95B-A7B-Preview; WK=${WORK_REPO:-MouseWurX/$N-WickTrim-work}
REPO=${REPO:-ggml-org/$N-GGUF}; REV=${REV:-f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b}; FILE=${FILE:-$N-MXFP4.gguf}; BYTES=${BYTES:-53382640032}; REF=$W/brain/$FILE
SRC=mistralai/$N; SRC_REV=001e8a39c5a0559a4da5683056bcc5547f0a2a18
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; WT_SHA=${WT_SHA:-9a9548f21ce7e7c73c7c5aa61f6e8e1d112b4938}
export KLD_CTX=${KLD_CTX:-2048} KLD_CHUNKS=${CH:-32} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1 LLAMA_GUPPI=0
JOBS=$(kc_threads); TEXTS=(wiki-new code-c code-more); MIXES=(S1 S2 S3); LEVELS=(Q5_K IQ4_XS IQ3_XXS); SP=$K/nemosmall.py; NP=$K/nemorest.py; EACH=210
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
read -ra OURS <<< "${OURS_FILE:-MouseWurX/$N-WickTrim-GGUF main $N-WICK-2-R-IQ2_XXS.gguf 29827428320}"; BASE=$W/pub/OURS-29.8/${OURS[2]}
PUB=(); [ "${SET:-all}" = small ] || PUB=("OURS-34 $WK main $N-WICK-34GB-R-IQ2_M.gguf 0" "OURS-40 $WK main $N-WICK-40GB-R-IQ3_XXS.gguf 39994421216" "OURS-46 $WK main $N-WICK-46GB-R-IQ3_M.gguf 45920972992")
[ -z "${PUB_FILE:-}" ] || mapfile -t PUB < "$PUB_FILE"   # dry runs
get() {  # get DIR WHAT ...: nemofetch.py through kc_download; with LOOK=1 it only asks whether the file is there
  local d=$1; [ "${LOOK:-0}" != 1 ] || { KC_LOOK=1 python3 "$K/nemofetch.py" "$@"; return; }
  kc_download "$d" python3 "$K/nemofetch.py" "$@" >> "$OUT/download-$(basename "$d").txt" 2>&1 || { tail -4 "$OUT/download-$(basename "$d").txt"; return 1; }; }
rest() { local a=(--repo "$SRC" --rev "$SRC_REV"); [ -z "${REST_FROM:-}" ] || a=(--from "$REST_FROM"); python3 "$K/restsrc.py" "$REF" "$F/rest.gguf" "${a[@]}"; }  # REST_FROM: dry runs
look() (  # every download of this kit, asked for but not fetched
  LOOK=1; ok=0; t() { "$@" 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || ok=1; }; : > "$OUT/look.txt"
  t get "$W/wiki" wiki; t get "$W/brain" file "$REPO" "$REV" "$FILE" "$BYTES"; t get "$W/x" file "${OURS[@]}"
  for x in ${PUB[@]+"${PUB[@]}"}; do read -r n r v f b <<< "$x"; t get "$W/pub/$n" file "$r" "$v" "$f" "$b"; done
  for x in params.json consolidated.safetensors.index.json; do t get "$W/x" file "$SRC" "$SRC_REV" "$x" 0; done
  t get "$W/x" commit MouseWurX/Bob "$BOB_SHA"; t get "$W/x" commit MouseWurX/lamplight "$ENGINE_SHA"; t get "$W/x" commit MouseWurX/WickTrim "$WT_SHA"; exit $ok )
(cd "$K/texts" && sha256sum -c --quiet SHA256) || fail "the texts are not the ones round one used"
[ "${LOOK_ONLY:-0}" != 1 ] || { look && echo "LOOK OK: every download is there" && exit 0; echo "LOOK FAILED"; exit 1; }
# seconds, from nemorest-kit and round one on the same card
kc_plan tools=560 trial=60 fetch=400 base=330 ours=$EACH imatrix=150 parts=300 levels=420 mixes=$((3 * EACH + 420)); kc_plan_extra ladder=$((${#PUB[@]} * (EACH + 150) + 1)) speed=$((${#PUB[@]} * 150 + 200)); kc_plan_wrap ask=150 save=420 report=20
say "NemoChonk, a smaller 2-bit file: reference $REPO @ $REV, scripts WickTrim $WT_SHA, Lamplight $ENGINE_SHA"
step "every download, asked for but not fetched"; look > /dev/null || { grep -v "^there" "$OUT/look.txt" | tee -a "$S"; fail "a download is not there (nothing was fetched)"; }

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ $(( $(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9) + $(du -s -BG "$W" | cut -f1 | tr -dc 0-9) )) -ge "${MIN_GB:-320}" ] || fail "under 320 GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
pip install -q numpy "huggingface-hub>=2.4,<3" hf_xet >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
fetch() {  # fetch NAME URL SHA: a shallow checkout at $W/NAME
  local d="${W:?}/${1:?}"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD
}
fetch bob https://github.com/MouseWurX/Bob.git "$BOB_SHA" || fail "fetch Bob"
fetch wt https://github.com/MouseWurX/WickTrim.git "$WT_SHA" || fail "fetch WickTrim"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$W/wt/src/wicktrim/scripts; U=$W/ll; B=$U/build/bin; [ -s "$P/gguf_mix.py" ] || fail "WickTrim's scripts"
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$U/gguf-py:${PYTHONPATH:-}
bash "$P/ll_parse_special.sh" "$U" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"   # as in round one
build() {
  [ -f "$W/built" ] && return 0
  cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$U/build" -j "$JOBS" --target llama-quantize llama-perplexity llama-imatrix llama-bench llama-server >"$OUT/build.log" 2>&1 && touch "$W/built"
}
build || { tail -20 "$OUT/build.log"; fail build; }
kc_begin trial; kc_quant_trial "$B/llama-quantize" "$U/gguf-py" IQ4_XS || fail "could not time llama-quantize"
kc_measure levels $(( $(kc_quant_secs 15000000000) + 60 )); kc_check_fit
# can this token write? Asked before anything big is fetched
[ "${DRY:-0}" = 1 ] || { python3 "$K/nemosave.py" ready "$WK" "$SRC" "$SRC_REV" > "$OUT/save.log" 2>&1 || { tail -3 "$OUT/save.log"; fail "the work repo"; }; }

step downloads; kc_begin fetch
get "$W/wiki" wiki || fail "download wikitext-2"
[ -f "$W/flags/brain" ] || { get "$W/brain" file "$REPO" "$REV" "$FILE" "$BYTES" && touch "$W/flags/brain"; } || fail "download the full model"
[ -f "$W/flags/ours" ] || { get "$W/pub/OURS-29.8" file "${OURS[@]}" && touch "$W/flags/ours"; } || fail "download our 29.8 GB file"
( [ -f "$W/flags/rest" ] || { rest > "$OUT/rest.log" 2>&1 && touch "$W/flags/rest"; } ) & RP=$!   # beside the scoring: it is all network
kld() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
kc_begin base; step "the full model's odds on each text"
for t in "${TEXTS[@]}"; do kld "$K/texts/$t.txt" "$t" && [ -s "$W/base-$t.kld" ] || { tail -5 "$OUT/$t/base.log" "$OUT/$t.log"; fail "the full model on $t"; }; done
score() {  # score NAME FILE BYTES
  local t; grep -qs "^$1	" "$OUT/sizes.tsv" || printf '%s\t%s\n' "$1" "$3" >> "$OUT/sizes.tsv"
  for t in "${TEXTS[@]}"; do kld "$K/texts/$t.txt" "$t" "$1=$2"; grep -q "^$1	" "$OUT/$t/kld.tsv" || { say "$1: no score on $t"; tail -3 "$OUT/$t/kld-$1.log" 2>/dev/null; return 1; }; done
  say "$1: $(for t in "${TEXTS[@]}"; do echo -n "$t $(awk -v n="$1" -F'\t' '$1 == n { print $2 " +-" $3 }' "$OUT/$t/kld.tsv")  "; done)"
}
kc_begin ours; step "our 29.8 GB file: the same as in round one?"; score OURS-29.8 "$BASE" "$(stat -Lc %s "$BASE")" || fail "score our 29.8 GB file"

step "importance matrix, half wikitext-2 train, half Bob's source"; kc_begin imatrix
[ -s "$W/text.txt" ] || python3 "$K/regtext.py" "$W/wiki/wiki-train.txt" "$W/bob/app" "$W/text.txt" | tee -a "$S"; [ -s "$W/text.txt" ] || fail text
[ -s "$W/im.gguf" ] || { "$B/llama-imatrix" -m "$REF" -f "$W/text.txt" -o "$W/im.part.gguf" --process-output --chunks "${IMCH:-256}" -c 512 -b 2048 -ngl 99 > "$OUT/imatrix.log" 2>&1 && mv -f "$W/im.part.gguf" "$W/im.gguf"; } || { tail -5 "$OUT/imatrix.log"; fail imatrix; }
kc_begin parts; step "Mistral's full-size parts"; while kill -0 "$RP" 2>/dev/null; do tail -1 "$OUT/rest.log"; sleep 10; done
[ -f "$W/flags/rest" ] || { tail -3 "$OUT/rest.log"; fail "Mistral's full-size parts"; }
grep -E "^rest:" "$OUT/rest.log" >> "$S"
step "those parts at ${LEVELS[*]}"; kc_begin levels
for T in "${LEVELS[@]}"; do [ -s "$F/$T.gguf" ] && continue
  python3 "$NP" types "$F/rest.gguf" "$T" "$OUT/types-$T.txt" && "$B/llama-quantize" --allow-requantize --imatrix "$W/im.gguf" --tensor-type-file "$OUT/types-$T.txt" "$F/rest.gguf" "$F/$T.part" Q8_0 "$KC_QUANT_THREADS" > "$OUT/quant-$T.log" 2>&1 &&
    python3 "$NP" level "$F/$T.part" "$T" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] && [ -s "$F/$T.part" ] && mv -f "$F/$T.part" "$F/$T.gguf" || { tail -5 "$OUT/quant-$T.log"; fail "write $T"; }
done
kc_begin mixes; step "three smaller mixes"
python3 "$SP" mixes "$REF" "$BASE" "$F" "$P" "${MIXES[@]}" 2>&1 | tee "$OUT/mix.log"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the mixes (mix.log)"; grep "tensors changed" "$OUT/mix.log" >> "$S"
for m in "${MIXES[@]}"; do score "$m" "$F/$m.gguf" "$(stat -c %s "$F/$m.gguf")" || fail "mix $m"; done
PICK=$(python3 "$SP" choose "$OUT" "$K/round1.json" "${MIXES[@]}"); rc=$?
case $rc in 0) say "chosen: $PICK, the smallest that beats Xylolabs' 28.2 GB file on every text";; 4) say "none of the mixes beats Xylolabs' 28.2 GB file on every text${PICK:+ ($PICK)}: nothing is saved"; PICK=;; *) fail "choose a mix";; esac
for m in "${MIXES[@]}"; do [ "$m" = "$PICK" ] || rm -f "${F:?}/${m:?}.gguf"; done
asked() { python3 "$K/nemoask.py" "$B/llama-server" "$2" "$OUT/ask-$1.json" 2>&1 | tail -1 | sed "s/^/$1: /" | tee -a "$S"; [ -s "$OUT/ask-$1.json" ]; }
if [ -n "$PICK" ]; then
  kc_begin ask; step questions; asked "$PICK" "$F/$PICK.gguf"
  kc_begin save; step "save $PICK in the work repo"
  NAME=$N-WICK-$(python3 -c "import os; print(round(os.path.getsize('$F/$PICK.gguf') / 1e9))")GB-R-IQ2_XXS.gguf; SAVED=0
  python3 "$KC/hf_names.py" check "$NAME" || fail "the file name"
  if [ "${DRY:-0}" = 1 ]; then say "DRY: $NAME not saved"; SAVED=1; else for i in 1 2 3; do python3 "$K/nemosave.py" file "$WK" "$F/$PICK.gguf" "$NAME" 2>&1 | tail -1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] && { SAVED=1; break; }; sleep 20; done; fi
fi
LEFT=
[ ${#PUB[@]} = 0 ] || { kc_begin ladder; step "our bigger sizes: fresh text and questions"
  one() { local n=$1; get "$W/pub/$n" file "${@:2}" && score "$n" "$W/pub/$n/$4" "$(stat -Lc %s "$W/pub/$n/$4")" && asked "$n" "$W/pub/$n/$4"; }
  for x in "${PUB[@]}"; do read -r n r v f b <<< "$x"; [ -s "$OUT/ask-$n.json" ] && [ -s "$W/pub/$n/$f" ] && continue; kc_opt "$n" $((EACH + 150)) one "$n" "$r" "$v" "$f" "$b" || LEFT="$LEFT $n"; done
  [ -z "$LEFT" ] || say "NOT FINISHED:$LEFT"; }
speeds() {
  local T=("OURS-29.8 $BASE") x n f v i; [ -z "$PICK" ] || T+=("$PICK $F/$PICK.gguf")
  for x in ${PUB[@]+"${PUB[@]}"}; do read -r n _ _ f _ <<< "$x"; [ -s "$W/pub/$n/$f" ] && T+=("$n $W/pub/$n/$f"); done
  [ ${#T[@]} -ge 2 ] || return 0; rm -f "$OUT/speed.tsv"
  for i in 1 2 3; do for x in "${T[@]}"; do read -r n f <<< "$x"
    v=$("$B/llama-bench" -m "$f" -p 512 -n 128 -ngl 99 -fa 1 -r "${REPS:-3}" -o json 2>"$OUT/bench.err" | python3 -c 'import json, sys; d = json.load(sys.stdin); print(next(x["avg_ts"] for x in d if x["n_gen"]), next(x["avg_ts"] for x in d if x["n_prompt"]))') || { tail -3 "$OUT/bench.err"; say "speed: llama-bench failed on $n"; return 1; }
    printf '%s\t%s\t%s\n' "$i" "$n" "$v" | tee -a "$OUT/speed.tsv"; done; T=("${T[@]:1}" "${T[0]}"); done
}
kc_begin speed; step "write speed, in turns"; kc_opt speed $((${#PUB[@]} * 150 + 200)) speeds || say "SPEED NOT FINISHED (speed.tsv holds what there is)"
[ ! -s "$OUT/speed.tsv" ] || python3 "$SP" speed "$OUT/speed.tsv" | tee -a "$S"
kc_begin report; python3 "$SP" report "$OUT" "$K/round1.json" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
[ -z "$PICK" ] || [ "$SAVED" = 1 ] || fail "SAVE: $NAME is only on this pod, keep it"
kc_end; say "NEMO SMALL DONE: ${PICK:+$PICK saved in $WK, }nothing published. This pod can go"
