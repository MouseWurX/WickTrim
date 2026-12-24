#!/usr/bin/env bash
# Do our published 2- and 3-bit files drift less once each row gets its full length back? (study 47 in docs/studies.md). One A100 with 80 GB for each model.
#   MODEL=nemochonk  27.3, 29.8, 34, 40 and 46 GB on three fresh texts, against Mistral's release as shipped
#   MODEL=qwen4      24.1, 25.1, 26.1, 27.2 and 29.4 GB on wikitext-2 test and llama.cpp's own code, against BF16, every file with the same 8-bit word table
#   MODEL=cascade    14.3, 15.2, 16 and 17 GB on the same two texts, against BF16
# Every file is scored as it is and stretched (-S), on the same card, so each comparison is piece by piece. All of them are in scores.tsv. None of the stretched files was published.
# stretch.py is in ../glimmer-two. This run's copy had no --part and always put all of the length back. known.json has the earlier scores.
# Left out: put.py (the upload helper), and the helpers and texts that are elsewhere here: glimagain.py and the texts' sources and checksums in ../glimmer-why, glimask.py in
# ../glimmer-tuned, freshfetch.py in ../fresh-text.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}" "${MODEL:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/pub"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "STRETCH FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; WT_SHA=${WT_SHA:-495e7efa173c3908ce1746efbe7bbb46f32d66e4}
export KLD_CTX=${KLD_CTX:-2048} KLD_CHUNKS=${CH:-32} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1 LLAMA_GUPPI=0
JOBS=$(kc_threads); T8=$F/table.gguf; PAGE=; REF=$W/ref-bf16.gguf; TEXTS=(wiki-new code-c code-more); TABLE=
# name, who, how, repo, revision, path, bytes. How: whole = as it is; t8 = its own word table is swapped for the shared one; part1 = part 1 of 2, the shared table is part 2
case $MODEL in
  nemochonk)
    N=NemoChonk-Nano-95B-A7B-Preview; REPO=ggml-org/$N-GGUF; REV=f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b; FILE=$N-MXFP4.gguf; BYTES=53382640032; REF=$W/brain/$FILE; PLAN="fetch=600 base=300"; EACH=255; NEED=${MIN_GB:-420}
    P0=MouseWurX/$N-WickTrim-GGUF; O="$P0 3ebbc73dc453ee0669c9e8b4198305f0120e1460 $N-WICK"
    PUB=("OURS-27.3 $O-27GB-R-IQ2_XXS.gguf 27320278976" "OURS-29.8 $O-2-R-IQ2_XXS.gguf 29827428320" "OURS-34 $O-34GB-R-IQ2_M.gguf 33992372192" "OURS-40 $O-40GB-R-IQ3_XXS.gguf 39994421216" "OURS-46 $O-46GB-R-IQ3_M.gguf 45920972992");;
  qwen4)
    N=Qwen4-35B-A3B; REPO=Qwen/$N; REV=c93e56b88723044caa5fb44d752795e41f7a0cc8; PLAN="fetch=750 convert=800 base=300"; EACH=200; NEED=${MIN_GB:-480}; TEXTS=(wiki code)
    TABLE="ISTA-DASLab/$N-GSQ-RCO-GGUF 5b8788d17dd22efd7ba0b78c05ac2d02ce35a121 ngram/$N-ngram-Q8_0.gguf 21760487616"; P0=MouseWurX/$N-WickTrim-GGUF; O="$P0 89fb8defe086829913dbccdc8e0a0230ca7eb004 $N-WICK"
    PUB=("OURS-3 $O-3-R-IQ3_XXS.gguf 26092482656" "OURS-24 $O-24GB-R-IQ2_M.gguf 24080109664" "OURS-25 $O-25GB-R-Q2_K.gguf 25089101920" "OURS-27 $O-27GB-R-IQ3_S.gguf 27240124512" "OURS-29 $O-29GB-R-Q3_K_M.gguf 29398945888");;
  cascade)
    N=Nemotron-Labs-Cascade-3-30B-A3B; REPO=nvidia/$N; REV=69f8b672dd1512d2c3025183798d2276ef400c52; PLAN="fetch=420 convert=420 base=240"; EACH=170; NEED=${MIN_GB:-300}; TEXTS=(wiki code)
    P0=MouseWurX/$N-WickTrim-GGUF; O="$P0 68bb844bfb75413fef01e6168278d0f4cb79fa48 $N-WICK"
    PUB=("OURS-14 $O-14GB-R-MXFP4.gguf 14308277888" "OURS-15 $O-15GB-R-MXFP4.gguf 15186329184" "OURS-16 $O-16GB-R-MXFP4.gguf 16004513376" "OURS-17 $O-17GB-R-MXFP4.gguf 17002298976");;
  *) fail "MODEL is nemochonk, qwen4 or cascade";;
esac
PAGE=${PAGE:-$P0}
[ -z "${PUB_FILE:-}" ] || mapfile -t PUB < "$PUB_FILE"  # another list of files, for a dry run
[ -z "${TABLE_FILE:-}" ] || TABLE=$TABLE_FILE
get() { local d=$1; [ "${LOOK:-0}" != 1 ] || { KC_LOOK=1 python3 "$K/freshfetch.py" "$@"; return; }
  kc_download "$d" python3 "$K/freshfetch.py" "$@" >> "$OUT/download-$(basename "$d").txt" 2>&1 || { tail -4 "$OUT/download-$(basename "$d").txt"; return 1; }; }
look() ( LOOK=1; ok=0; t() { "$@" 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || ok=1; }; : > "$OUT/look.txt"
  if [ "$MODEL" = nemochonk ]; then t get "$W/brain" file "$REPO" "$REV" "$FILE" "$BYTES"; else t get "$W/hf" file "$REPO" "$REV" config.json 0; t get "$W/hf" file "$REPO" "$REV" model.safetensors.index.json 0; fi
  # shellcheck disable=SC2086
  [ -z "$TABLE" ] || { t get "$W/table" file $TABLE; true; }; [ "$MODEL" = nemochonk ] || t get "$W/wiki" wiki
  for x in "${PUB[@]}"; do read -r n r v f b <<< "$x"; t get "$W/pub/$n" file "$r" "$v" "$f" "$b"; done
  t get "$W/x" commit MouseWurX/WickTrim "$WT_SHA"; t get "$W/x" commit MouseWurX/lamplight "$ENGINE_SHA"; exit $ok )
(cd "$K/texts" && sha256sum -c --quiet SHA256) || fail "the texts are not the ones this kit was built with"
[ "${LOOK_ONLY:-0}" != 1 ] || { look && echo "LOOK OK: every download is there" && exit 0; echo "LOOK FAILED"; exit 1; }
NF=${#PUB[@]}
# shellcheck disable=SC2086
kc_plan tools=440 $PLAN first=$((EACH * 2 + 60)); kc_plan_extra more=$((EACH * 2 * (NF - 1) + 40 * NF)); kc_plan_wrap keep=420 report=20
say "$MODEL, our files stretched back to length: reference $REPO @ $REV, WickTrim $WT_SHA, Lamplight $ENGINE_SHA, $KLD_CHUNKS pieces of $KLD_CTX tokens a text"
echo "${TEXTS[@]}" > "$OUT/texts.txt"; printf '%s\n' "${PUB[@]}" > "$OUT/files.txt"
step "every download, asked for but not fetched"; look > /dev/null || { grep -v "^there" "$OUT/look.txt" | tee -a "$S"; fail "a download is not there (nothing was fetched)"; }

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ $(( $(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9) + $(du -s -BG "$W" | cut -f1 | tr -dc 0-9) )) -ge "$NEED" ] || fail "under $NEED GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
PK=(numpy "huggingface-hub>=2.4,<3" hf_xet); [ "$MODEL" = nemochonk ] || PK+=(sentencepiece protobuf safetensors "transformers==5.26.0" accelerate tiktoken blobfile)
pip install -q -c "$W/pip-keep.txt" "${PK[@]}" >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
fetch() { local d="${W:?}/${1:?}"; [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD; }
fetch wt https://github.com/MouseWurX/WickTrim.git "$WT_SHA" || fail "fetch WickTrim"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$W/wt/src/wicktrim/scripts; L=$W/ll; B=$L/build/bin; [ -s "$P/kld_check.sh" ] || fail "WickTrim's scripts"
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$L/gguf-py:${PYTHONPATH:-}
code() { [ -s "$W/code.txt" ] || cat "$L"/common/*.cpp "$L"/ggml/src/*.c > "$W/code.txt" || fail "llama.cpp's code"; }
[ "$MODEL" != qwen4 ] || code  # its earlier scores read the code before the patch below, Cascade's after it
bash "$P/ll_parse_special.sh" "$L" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
[ "$MODEL" != cascade ] || code
build() { [ -f "$W/built" ] && return 0
  cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$L/build" -j "$JOBS" --target llama-perplexity llama-server ggml-base >"$OUT/build.log" 2>&1 && touch "$W/built"; }
build || { tail -20 "$OUT/build.log"; fail build; }
park() { [ "${DRY:-0}" = 1 ] && { say "DRY: $2 not saved"; return 0; }; local i; for i in 1 2 3; do python3 "$K/put.py" "$PAGE" work "$1" "$2" 2>"$OUT/put-$2.err" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] && return 0; sleep 20; done; tail -2 "$OUT/put-$2.err"; say "NOT SAVED: $2"; return 1; }
[ -f "$W/can-write" ] || { park "$K/stretch.py" stretch.py.txt && touch "$W/can-write"; } || fail "write to $PAGE"
LIB=$(find "$L/build" -name 'libggml-base.so' | head -1); [ -s "$LIB" ] || fail "no libggml-base.so"
kc_check_fit

step "the full model"; kc_begin fetch
if [ "$MODEL" = nemochonk ]; then [ -f "$W/ref-ok" ] || { get "$W/brain" file "$REPO" "$REV" "$FILE" "$BYTES" && touch "$W/ref-ok"; } || fail "download the full model"
elif [ ! -s "$REF" ]; then
  get "$W/hf" brain "$REPO" "$REV" || fail "download the full model"; kc_begin convert
  python3 "$P/hf_verify.py" "$REPO" "$REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  python3 "$L/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF" || { tail -5 "$OUT/convert.log"; fail convert; }
  rm -rf "${W:?}/hf"
fi
# the files come in while the card works, and each is stretched on the processors as soon as it is whole
rm -f "$W"/pub/*.bad
( # shellcheck disable=SC2086
  [ -z "$TABLE" ] || [ -s "$T8" ] || { get "$W/table" file $TABLE && ln -f "$W/table/$(cut -d' ' -f3 <<< "$TABLE")" "$T8"; } || { touch "$W/pub/${PUB[0]%% *}.bad"; exit 1; }
  for x in "${PUB[@]}"; do read -r n r v f b <<< "$x"; [ -f "$OUT/done-$n-S" ] || [ -f "$W/pub/$n.ok" ] && continue
    get "$W/pub/$n" file "$r" "$v" "$f" "$b" || { touch "$W/pub/$n.bad"; continue; }
    ln -sf "$W/pub/$n/$f" "$F/$n.gguf" && touch "$W/pub/$n.ok"; done ) & DP=$!
( for x in "${PUB[@]}"; do n=${x%% *}; [ -f "$OUT/done-$n-S" ] || [ -f "$W/pub/$n-S.ok" ] && continue
    until [ -f "$W/pub/$n.ok" ]; do [ ! -f "$W/pub/$n.bad" ] || break; sleep 2; done; [ -f "$W/pub/$n.ok" ] || { touch "$W/pub/$n-S.bad"; continue; }
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 "$K/stretch.py" "$REF" "$F/$n.gguf" "$F/$n-S.gguf" --lib "$LIB" --threads "$(( JOBS > 14 ? 14 : JOBS ))" --report "$OUT/stretch-$n.json" >> "$OUT/stretch.log" 2>&1 && touch "$W/pub/$n-S.ok" || touch "$W/pub/$n-S.bad"; done ) & SP=$!
if [ "$MODEL" != nemochonk ]; then get "$W/wiki" wiki || fail "download wikitext-2"; ln -sf "$W/wiki/wiki-test.txt" "$W/wiki.txt"; else for t in "${TEXTS[@]}"; do ln -sf "$K/texts/$t.txt" "$W/$t.txt"; done; fi
kld() { KLD_BASE="$W/base-$1.kld" bash "$P/kld_check.sh" "$REF" "$W/$1.txt" "$OUT/$1" "$B/llama-perplexity" "${@:2}" >> "$OUT/$1.log" 2>&1; }
kc_begin base; step "the full model's odds on each text"
for t in "${TEXTS[@]}"; do echo "  $t"; kld "$t" && [ -s "$W/base-$t.kld" ] || { tail -5 "$OUT/$t/base.log" "$OUT/$t.log"; fail "the full model on $t"; }; done
score() {  # score NAME: a file as it is, or NAME-S, the same one stretched
  local n=$1 t i=0; [ -f "$OUT/done-$n" ] && return 0
  while [ ! -f "$W/pub/$n.ok" ]; do
    if [ -f "$W/pub/$n.bad" ] || ! kill -0 "$SP" 2>/dev/null; then sleep 1; [ -f "$W/pub/$n.ok" ] && break; say "$n: not there"; tail -3 "$OUT/stretch.log" 2>/dev/null; return 1; fi
    sleep 2; i=$((i + 1)); [ $((i % 20)) != 0 ] || echo "  waiting for $n: $(tail -1 "$OUT/stretch.log" 2>/dev/null)"; done
  step "$n"; [ -z "$TABLE" ] || export LLAMA_ARG_SHARD=$T8 LLAMA_ARG_LOG_VERBOSITY=4
  for t in "${TEXTS[@]}"; do kld "$t" "$n=$(readlink -f "$F/$n.gguf")"; done; unset LLAMA_ARG_SHARD LLAMA_ARG_LOG_VERBOSITY
  for t in "${TEXTS[@]}"; do
    grep -q "^$n	" "$OUT/$t/kld.tsv" || { say "$n: no score on $t"; tail -3 "$OUT/$t/kld-$n.log" 2>/dev/null; return 1; }
    [ -z "$TABLE" ] || [ "${DRY:-0}" = 1 ] || grep -qE "per_layer_token_embd.weight' overridden by|appended extra GGUF shard" "$OUT/$t/kld-$n.log" || { say "$n: the engine did not take the shared word table"; sed -i "/^$n	/d" "$OUT/$t/kld.tsv"; return 1; }
  done
  touch "$OUT/done-$n"; say "$n: $(for t in "${TEXTS[@]}"; do echo -n "$t $(awk -v n="$n" -F'\t' '$1 == n { print $2 " +-" $3 }' "$OUT/$t/kld.tsv")  "; done)"; }
WON=(); PP=()
pair() {  # one file, as it is and stretched; a better one is asked and sent up beside the next file's scores
  local n=$1; score "$n" || return 1; score "$n-S" || return 1
  python3 "$K/stretchreport.py" one "$OUT" "$n" | tee -a "$S"
  if [ "${PIPESTATUS[0]}" = 0 ]; then WON+=("$n")
    [ "$(kc_left)" -le $(( $(kc_reserve) + 60 )) ] || say "$n-S: $(python3 "$K/glimask.py" "$B/llama-server" "$F/$n-S.gguf" "$OUT/ask-$n-S.json" 2>&1 | tail -1)"
    while [ "$(jobs -rp | grep -cvxE "$DP|$SP")" -ge 2 ]; do sleep 3; done
    ( park "$F/$n-S.gguf" "$MODEL-${n#OURS-}gb-stretched.parked" && rm -f "${F:?}/${n:?}-S.gguf" || say "KEEP THIS POD: $n-S is only here" ) & PP+=($!)
  else rm -f "${F:?}/${n:?}-S.gguf"; fi
  rm -rf "${W:?}/pub/${n:?}"; }
kc_begin first; LEFT=; A=${PUB[0]%% *}; pair "$A" || fail "score $A"
python3 "$K/stretchreport.py" same "$OUT" "$K/known.json" "$MODEL" "$A" | tee -a "$S"
kc_begin more; for x in "${PUB[@]:1}"; do n=${x%% *}; [ "$(kc_left)" -gt $(( $(kc_reserve) + EACH * 2 + 60 )) ] || { LEFT="$LEFT $n"; continue; }; pair "$n" || LEFT="$LEFT $n"; done
kill "$DP" "$SP" 2>/dev/null; kc_begin keep; [ ${#PP[@]} = 0 ] || { echo "sending up what is left"; while [ -n "$(jobs -rp)" ]; do sleep 15; echo "  still sending, $(kc_left) s left under the cap"; [ "$(kc_left)" -gt 60 ] || { say "KEEP THIS POD: a file is still on its way up"; break; }; done; }
kc_begin report; grep "billion weights" "$OUT/stretch.log" >> "$S"
python3 "$K/stretchreport.py" report "$OUT" "$K/known.json" "$MODEL" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
park "$OUT/result.json" "$MODEL-stretch.result.json" || say "the scores are in result.json only"
kc_end; [ -z "$LEFT" ] || say "NOT SCORED:$LEFT"
say "STRETCH DONE, $MODEL: clearly better once stretched: ${WON[*]:-none}. Those are in work/ on the page as .parked files, nothing was published. This pod can go unless a line above says KEEP"
