#!/usr/bin/env bash
# Every maker's files of one model on one test, so that they can stand in one graph (study 42 in docs/studies.md). One A100 with 80 GB.
#   MODEL=glimmer    19 files on the three fresh texts (wiki-new, code-c, code-more), against the BF16 model
#   MODEL=nemochonk  9 files on the same three texts, against Mistral's release as shipped (MXFP4)
#   MODEL=qwen4      18 files on wikitext-2 test and llama.cpp's own code, every file with the same 8-bit word table (study 45)
# First it scores a file that has a score already. If that does not come back within 1%, the run stops, because old and new could not share a graph.
# STOCK-*, called "llama.cpp" below, are Xylolabs' regular files: their own mix of llama.cpp's types, their importance matrix, no learned rounding. They are not llama.cpp's recipe.
# Scoring only: no speed, no questions, no long replies. Uploads nothing.
# known.json has the scores from earlier runs; glimmer.json, nemochonk.json and qwen4.json have old and new together. freshfetch.py is in ../fresh-text, and so are the
# texts' sources and checksums. The texts themselves are not in this repository.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}" "${MODEL:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/pub"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "CHART SCORES FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; WT_SHA=${WT_SHA:-495e7efa173c3908ce1746efbe7bbb46f32d66e4}
export KLD_CTX=${KLD_CTX:-2048} KLD_CHUNKS=${CH:-32} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1 LLAMA_GUPPI=0
JOBS=$(kc_threads); T8=$F/table.gguf; REF=$W/ref-bf16.gguf; TEXTS=(wiki-new code-c code-more); TABLE=
# name, who, how, repo, revision, path, bytes. How: whole = as it is; t8 = its own word table is swapped for the shared one; part1 = part 1 of 2, the shared table is part 2
case $MODEL in
  glimmer)
    N=Muse-Glimmer-1.5-30B; REPO=meta-models/$N; REV=4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa; PLAN="fetch=300 convert=330 base=330"; EACH=215; NEED=${MIN_GB:-300}
    U="Unsloth whole unsloth/$N-GGUF 3fd47b689ebdc2e160b537717cae869a85e1811a $N-UD"; T="llama.cpp whole Xylolabs/$N-GGUF 1e119f343ecb771b26efdd376b0042cd8d99f3ed $N"
    O="ours whole MouseWurX/$N-WickTrim-GGUF 5260f595ab06f463581d3d24de93d0423a9bd650 $N-WICK"; I="ISTA whole ISTA-DASLab/$N-GSQ-RCO-GGUF 910b6e20c9764098ef08b708df2e2be98a3c8394 $N-GSQ-RCO"
    PUB=("OURS-11.5 $O-3-RT-IQ3_XXS.gguf 11499582752" "OURS-15.3 $O-4-R-IQ4_XS.gguf 15260372512" "OURS-16.9 $O-4-R-Q4_K_M.gguf 16935208480" "OURS-19.8 $O-5-R-Q5_K_M.gguf 19811292704"
         "STOCK-IQ3_XXS $T-IQ3_XXS.gguf 11142329664" "UNSLOTH-IQ2_XS $U-IQ2_XS.gguf 11508309792" "STOCK-IQ4_XS $T-IQ4_XS.gguf 15218304320" "UNSLOTH-IQ4_XS $U-IQ4_XS.gguf 15678766368" "STOCK-Q4_K_M $T-Q4_K_M.gguf 16934713664"
         "STOCK-Q5_K_M $T-Q5_K_M.gguf 19194239296" "UNSLOTH-Q5_K_M $U-Q5_K_M.gguf 19194299168" "UNSLOTH-IQ2_M $U-IQ2_M.gguf 12251578656" "UNSLOTH-Q3_K_XL $U-Q3_K_XL.gguf 14115152160" "ISTA-IQ2_S $I-IQ2_S.gguf 11805729024"
         "ISTA-IQ2_XS $I-IQ2_XS.gguf 10989277440" "STOCK-IQ3_S $T-IQ3_S.gguf 12512121152" "STOCK-Q3_K_M $T-Q3_K_M.gguf 13680262464" "UNSLOTH-IQ2_XXS $U-IQ2_XXS.gguf 10740580128"
         "XYLO-IQ2_XXS Xylolabs whole Xylolabs/$N-GSQ-RCO-GGUF 33e0a364f7cdeb4b52e1f46f383b8b83b8915ab6 $N-GSQ-RCO-IQ2_XXS.gguf 10672003360"); WAS=(0.097491 0.071981 0.090977);;
  nemochonk)
    N=NemoChonk-Nano-95B-A7B-Preview; REPO=ggml-org/$N-GGUF; REV=f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b; FILE=$N-MXFP4.gguf; BYTES=53382640032; REF=$W/brain/$FILE; PLAN="fetch=400 base=330"; EACH=280; NEED=${MIN_GB:-330}
    U="Unsloth whole unsloth/$N-GGUF 230bd63684ec5070de38c6feecec8ce2767de429 $N-UD"; T="llama.cpp whole Xylolabs/$N-GGUF b5934745f45742fb36fc3c7e94808189468c585f $N"; X="Xylolabs whole Xylolabs/$N-GSQ-RCO-GGUF a5d40d8d26114d1bf9d9bea889b43b304bcf4bc0 $N-GSQ-RCO"
    PUB=("OURS-27.3 ours whole MouseWurX/$N-WickTrim-GGUF b4195442ed5e9c2999ea3c1bbda891fc2bda819d $N-WICK-27GB-R-IQ2_XXS.gguf 27320278976" "XYLO-IQ2_XS $X-IQ2_XS.gguf 32437297664" "XYLO-IQ3_S $X-IQ3_S.gguf 44179220416"
         "STOCK-IQ2_XXS $T-IQ2_XXS.gguf 28211233216" "STOCK-IQ3_XXS $T-IQ3_XXS.gguf 40598237632" "XYLO-IQ2_M $X-IQ2_M.gguf 37031019008" "UNSLOTH-Q2_K_XL $U-Q2_K_XL.gguf 38325811744" "XYLO-Q3_K_XL $X-Q3_K_XL.gguf 49795131328"
         "UNSLOTH-Q3_K_XL $U-Q3_K_XL.gguf 49906151968"); WAS=();;
  qwen4)
    N=Qwen4-35B-A3B; REPO=Qwen/$N; REV=c93e56b88723044caa5fb44d752795e41f7a0cc8; PLAN="fetch=750 convert=700 base=420"; EACH=220; NEED=${MIN_GB:-480}; TEXTS=(wiki code)
    TABLE="ISTA-DASLab/$N-GSQ-RCO-GGUF 5b8788d17dd22efd7ba0b78c05ac2d02ce35a121 ngram/$N-ngram-Q8_0.gguf 21760487616"
    T="llama.cpp t8 Xylolabs/$N-GGUF d5cc3487333fe36f94ce6e5efdd4c3af72dba6d6 $N"; O="ours t8 MouseWurX/$N-WickTrim-GGUF 877c943cdd8730398eaabe086af852fc1f976361 $N-WICK"
    ud() { echo "UNSLOTH-$1 Unsloth part1 unsloth/$N-GGUF 3260a77d6f04ad2a5b227b1915b6a1d148140fad UD-$1/$N-UD-$1-00001-of-00002.gguf $2"; }
    PUB=("OURS-3 $O-3-R-IQ3_XXS.gguf 26092482656" "STOCK-IQ3_XXS $T-IQ3_XXS.gguf 29284508192" "$(ud IQ2_M 15092736096)" "$(ud IQ2_S 14020075616)" "$(ud IQ3_XXS 17214963808)" "OURS-5K $O-5-R-Q5_K_M.gguf 36966396000" "STOCK-IQ4_XS $T-IQ4_XS.gguf 32543744544"
         "$(ud IQ4_XS 20516282464)" "$(ud IQ3_S 18288935008)" "STOCK-IQ3_S $T-IQ3_S.gguf 30358479392" "STOCK-Q4_K_M $T-Q4_K_M.gguf 35763094048" "$(ud Q4_K_M 23664328800)" "STOCK-IQ2_M $T-IQ2_M.gguf 27168571936" "STOCK-Q2_K $T-Q2_K.gguf 28235276832"
         "$(ud IQ2_XS 12954108000)" "$(ud IQ2_XXS 11876524128)" "STOCK-Q3_K_M $T-Q3_K_M.gguf 31440773664" "STOCK-Q5_K_M $T-Q5_K_M.gguf 42955805216"); WAS=(0.107301 0.131310);;
  *) fail "MODEL is glimmer, nemochonk or qwen4";;
esac
[ "$MODEL" != nemochonk ] || read -ra WAS <<< "$(python3 -c 'import json, sys; r = json.load(open(sys.argv[1]))["nemochonk"]["OURS-27.3"]; print(*(r[t]["kld"] for t in sys.argv[2:]))' "$K/known.json" "${TEXTS[@]}")"
[ -z "${PUB_FILE:-}" ] || mapfile -t PUB < "$PUB_FILE"  # another list of files, for a dry run
[ -z "${TABLE_FILE:-}" ] || TABLE=$TABLE_FILE
get() { local d=$1; [ "${LOOK:-0}" != 1 ] || { KC_LOOK=1 python3 "$K/freshfetch.py" "$@"; return; }
  kc_download "$d" python3 "$K/freshfetch.py" "$@" >> "$OUT/download-$(basename "$d").txt" 2>&1 || { tail -4 "$OUT/download-$(basename "$d").txt"; return 1; }; }
look() ( LOOK=1; ok=0; t() { "$@" 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || ok=1; }; : > "$OUT/look.txt"
  if [ "$MODEL" = nemochonk ]; then t get "$W/brain" file "$REPO" "$REV" "$FILE" "$BYTES"; else t get "$W/hf" file "$REPO" "$REV" config.json 0; t get "$W/hf" file "$REPO" "$REV" model.safetensors.index.json 0; fi
  # shellcheck disable=SC2086
  [ -z "$TABLE" ] || { t get "$W/table" file $TABLE; t get "$W/wiki" wiki; }
  for x in "${PUB[@]}"; do read -r n who how r v f b <<< "$x"; t get "$W/pub/$n" file "$r" "$v" "$f" "$b"; done
  t get "$W/x" commit MouseWurX/WickTrim "$WT_SHA"; t get "$W/x" commit MouseWurX/lamplight "$ENGINE_SHA"; exit $ok )
(cd "$K/texts" && sha256sum -c --quiet SHA256) || fail "the texts are not the ones this kit was built with"
[ "${LOOK_ONLY:-0}" != 1 ] || { look && echo "LOOK OK: every download is there" && exit 0; echo "LOOK FAILED"; exit 1; }
M0=4  # these must be scored; the rest follow, most useful first, while the cap allows
# shellcheck disable=SC2086
kc_plan tools=560 $PLAN first=$((EACH * M0 + 60)); kc_plan_extra more=$((EACH * (${#PUB[@]} - M0) + 1)); kc_plan_wrap report=20
say "$MODEL, scores for the charts: reference $REPO @ $REV, WickTrim $WT_SHA, Lamplight $ENGINE_SHA, $KLD_CHUNKS pieces of $KLD_CTX tokens a text"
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
[ "$MODEL" != qwen4 ] || [ -s "$W/code.txt" ] || cat "$L"/common/*.cpp "$L"/ggml/src/*.c > "$W/code.txt" || fail "llama.cpp's code"  # before the patch below touches it
bash "$P/ll_parse_special.sh" "$L" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
build() { [ -f "$W/built" ] && return 0
  cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$L/build" -j "$JOBS" --target llama-perplexity >"$OUT/build.log" 2>&1 && touch "$W/built"; }
build || { tail -20 "$OUT/build.log"; fail build; }
kc_check_fit

step "the full model"; kc_begin fetch
if [ "$MODEL" = nemochonk ]; then [ -f "$W/ref-ok" ] || { get "$W/brain" file "$REPO" "$REV" "$FILE" "$BYTES" && touch "$W/ref-ok"; } || fail "download the full model"
elif [ ! -s "$REF" ]; then
  get "$W/hf" brain "$REPO" "$REV" || fail "download the full model"; kc_begin convert
  python3 "$P/hf_verify.py" "$REPO" "$REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  python3 "$L/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF" || { tail -5 "$OUT/convert.log"; fail convert; }
  rm -rf "${W:?}/hf"
fi
# the files come in while the card works, at most three ahead of it; a flag beside each says it is whole
ahead() { local n=0 x; for x in "$W"/pub/*.ok; do [ -f "$x" ] || continue; x=$(basename "$x" .ok); [ -f "$OUT/done-$x" ] || n=$((n + 1)); done; echo $n; }
( # shellcheck disable=SC2086
  [ -z "$TABLE" ] || [ -s "$T8" ] || { get "$W/table" file $TABLE && ln -f "$W/table/$(cut -d' ' -f3 <<< "$TABLE")" "$T8"; } || { touch "$W/pub/${PUB[0]%% *}.bad"; exit 1; }
  for x in "${PUB[@]}"; do read -r n who how r v f b <<< "$x"; [ -f "$OUT/done-$n" ] || [ -f "$W/pub/$n.ok" ] && continue
    while [ "$(ahead)" -ge 3 ]; do sleep 5; done
    get "$W/pub/$n" file "$r" "$v" "$f" "$b" || { touch "$W/pub/$n.bad"; continue; }
    [ "$how" != part1 ] || ln -sf "$T8" "$W/pub/$n/${f/00001-of/00002-of}"  # the engine finds part 2, the word table, beside part 1 under its own name
    ln -sf "$W/pub/$n/$f" "$F/$n.gguf" && touch "$W/pub/$n.ok"; done ) & DP=$!
if [ "$MODEL" = qwen4 ]; then get "$W/wiki" wiki || fail "download wikitext-2"; ln -sf "$W/wiki/wiki-test.txt" "$W/wiki.txt"; else for t in "${TEXTS[@]}"; do ln -sf "$K/texts/$t.txt" "$W/$t.txt"; done; fi
kld() { KLD_BASE="$W/base-$1.kld" bash "$P/kld_check.sh" "$REF" "$W/$1.txt" "$OUT/$1" "$B/llama-perplexity" "${@:2}" >> "$OUT/$1.log" 2>&1; }
kc_begin base; step "the full model's odds on each text"
for t in "${TEXTS[@]}"; do echo "  $t"; kld "$t" && [ -s "$W/base-$t.kld" ] || { tail -5 "$OUT/$t/base.log" "$OUT/$t.log"; fail "the full model on $t"; }; done
score() {  # score "LINE of PUB"
  local n who how rest t f; read -r n who how rest <<< "$1"; [ -f "$OUT/done-$n" ] && return 0
  until [ -f "$W/pub/$n.ok" ]; do [ ! -f "$W/pub/$n.bad" ] && kill -0 "$DP" 2>/dev/null || { [ -f "$W/pub/$n.ok" ] && break; say "$n: download failed"; return 1; }; sleep 2; done
  f=$(readlink -f "$F/$n.gguf"); step "$n"
  if [ "$how" = t8 ]; then python3 -c 'import gguf, os, sys; print(sys.argv[1], os.path.getsize(sys.argv[2]) - sum(int(t.n_bytes) for t in gguf.GGUFReader(sys.argv[2]).tensors if t.name.startswith("per_layer_token_embd")), sep="\t")' "$n" "$f"; else stat -Lc "$n	%s" "$f"; fi >> "$OUT/sizes.tsv" || return 1
  [ "$how" != t8 ] || export LLAMA_ARG_SHARD=$T8 LLAMA_ARG_LOG_VERBOSITY=4
  for t in "${TEXTS[@]}"; do kld "$t" "$n=$f"; done; unset LLAMA_ARG_SHARD LLAMA_ARG_LOG_VERBOSITY
  for t in "${TEXTS[@]}"; do
    grep -q "^$n	" "$OUT/$t/kld.tsv" || { say "$n: no score on $t"; tail -3 "$OUT/$t/kld-$n.log" 2>/dev/null; return 1; }
    [ "$how" != t8 ] || grep -qE "per_layer_token_embd.weight' overridden by|appended extra GGUF shard" "$OUT/$t/kld-$n.log" || { say "$n: the engine did not take the shared word table"; sed -i "/^$n	/d" "$OUT/$t/kld.tsv"; return 1; }
  done
  touch "$OUT/done-$n"; rm -f "${F:?}/${n:?}.gguf"; rm -rf "${W:?}/pub/${n:?}"
  say "$n: $(for t in "${TEXTS[@]}"; do echo -n "$t $(awk -v n="$n" -F'\t' '$1 == n { print $2 " +-" $3 }' "$OUT/$t/kld.tsv")  "; done)"; }
kc_begin first; A0=${PUB[0]%% *}; step "$A0 again: the same test as before?"; score "${PUB[0]}" || fail "score $A0"
python3 "$K/chartsreport.py" check "$OUT" "$A0" "${WAS[@]}" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || [ "${DRY:-0}" = 1 ] || fail "not the same test as before, so the new scores could not go on the same chart"
LEFT=; for x in "${PUB[@]:1:$((M0 - 1))}"; do score "$x" || LEFT="$LEFT ${x%% *}"; done
kc_begin more; step "the other files"
for x in "${PUB[@]:$M0}"; do [ "$(kc_left)" -gt $(( $(kc_reserve) + EACH + 60 )) ] || { LEFT="$LEFT ${x%% *}"; continue; }; score "$x" || LEFT="$LEFT ${x%% *}"; done
kill "$DP" 2>/dev/null; kc_begin report
python3 "$K/chartsreport.py" "$OUT" "$K/known.json" "$MODEL" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
kc_end; [ -z "$LEFT" ] || say "NOT SCORED:$LEFT"
say "CHART SCORES DONE, $MODEL: nothing uploaded. This pod can go"
