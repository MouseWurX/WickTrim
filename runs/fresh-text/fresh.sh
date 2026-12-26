#!/usr/bin/env bash
# Our files and public GSQ-RCO and Unsloth ones, scored on text that no price, plan or rounding of ours has read (study 34 in docs/studies.md).
#   MODEL=nemochonk   against Mistral's release as shipped (MXFP4)
#   MODEL=glimmer     against the BF16 model
#   SET=now           what was run here: files already published. The later sizes named below had not been made yet
# The texts are wiki-new, code-c and code-more, 32 pieces of 2,048 tokens each. SOURCES.txt says where they come from and SHA256 which files they
# were. The first file is also scored on the old wikitext at the old settings, so a changed test would show. Scoring only: uploads nothing.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}" "${MODEL:?}"
source "${KC:?}/safety.sh"
F=$W/files; TD=${TOOLS_DIR:-$W}; mkdir -p "$OUT" "$F" "$W/pub" "$TD"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "FRESH TEXT FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; REUSE=${REUSE:-}
export KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1 LLAMA_GUPPI=0; CH=${CH:-32}
JOBS=$(kc_threads); TEXTS=(wiki-new code-c code-more)
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
# name, who, repo, revision, path, bytes (0: not known yet, taken as it is)
case $MODEL in
  nemochonk)
    N=NemoChonk-Nano-95B-A7B-Preview; WK=MouseWurX/$N-WickTrim-work; X="Xylolabs/$N-GSQ-RCO-GGUF 7af50846c73c04eba71bde97e966ff45d59c5c38 $N-GSQ-RCO"; U="unsloth/$N-GGUF 230bd63684ec5070de38c6feecec8ce2767de429 $N-UD"
    REPO=ggml-org/$N-GGUF; REV=f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b; FILE=$N-MXFP4.gguf; BYTES=53382640032; REF=$W/brain/$FILE; OLD_CH=16; OLD=0.0944
    PUB=("OURS-29.8 ours MouseWurX/$N-WickTrim-GGUF ebd93be916f4a0f0818fb3f0a43a28044b0af329 $N-WICK-2-R-IQ2_XXS.gguf 29827428320" "XYLO-IQ2_XXS Xylolabs $X-IQ2_XXS.gguf 28206656000" "UNSLOTH-IQ2_XXS Unsloth $U-IQ2_XXS.gguf 26760020512"
         "OURS-41.4 ours $WK main $N-WICK-41GB-R-IQ3_XXS.gguf 0" "XYLO-IQ3_XXS Xylolabs $X-IQ3_XXS.gguf 41378514880" "UNSLOTH-IQ3_XXS Unsloth $U-IQ3_XXS.gguf 41400149536"
         "OURS-34 ours $WK main $N-WICK-34GB-R-IQ2_M.gguf 0" "OURS-46 ours $WK main $N-WICK-46GB-R-IQ3_M.gguf 0"); PLAN="fetch=400 base=330"; EACH=210; NEED=${MIN_GB:-420};;
  glimmer)
    N=Muse-Glimmer-1.5-30B; WK=MouseWurX/$N-WickTrim-work; X="Xylolabs/$N-GSQ-RCO-GGUF 4a6278e3a8967f75f9729662764efd02e88b9bec $N-GSQ-RCO"; I="ISTA-DASLab/$N-GSQ-RCO-GGUF d332e319c585a31e6fc90b5631b93f625c5537e7 $N-GSQ-RCO"
    REPO=meta-models/$N; REV=4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa; REF=${REUSE:+$REUSE/ref-bf16.gguf}; REF=${REF:-$W/ref-bf16.gguf}; OLD_CH=32; OLD=0.0683
    PUB=("OURS-NOW ours MouseWurX/$N-WickTrim-GGUF b6abf276b2108cf7130b0170bffe8c7334250113 $N-WICK-3-R-IQ3_XXS.gguf 11499612704" "OURS-11.5 ours $WK main remake/@11 0" "XYLO-IQ2_XS Xylolabs $X-IQ2_XS.gguf 11481985312" "ISTA-IQ3_S ISTA $I-IQ3_S.gguf 13442362880"
         "OURS-12.4 ours $WK main remake/@12 0" "XYLO-IQ3_XXS Xylolabs $X-IQ3_XXS.gguf 12421972256" "ISTA-IQ3_XXS ISTA $I-IQ3_XXS.gguf 12627774976" "OURS-14.1 ours $WK main remake/@14 0" "XYLO-Q3_K_XL Xylolabs $X-Q3_K_XL.gguf 14101733664"); PLAN="fetch=420 convert=330 base=330"; EACH=140; NEED=${MIN_GB:-330}
    [ -z "$REUSE" ] || { PLAN="base=330"; NEED=${MIN_GB:-150}; }
    for i in "${!PUB[@]}"; do for s in 11 12 14; do PUB[i]=${PUB[i]//@$s/$(python3 "$K/freshfetch.py" "$W" name "$s")}; done; done;;
  *) fail "MODEL is nemochonk or glimmer";;
esac
case ${SET:-all}-$MODEL in  # two rounds: "now" is every file already published, "later" the new sizes, with the first file again so that both rounds are known to be one test
  all-*) ;;
  now-nemochonk) ONLY="OURS-29.8 XYLO-IQ2_XXS UNSLOTH-IQ2_XXS XYLO-IQ3_XXS UNSLOTH-IQ3_XXS";;
  later-nemochonk) ONLY="OURS-29.8 OURS-41.4 OURS-34 OURS-46";;
  now-glimmer) ONLY="OURS-NOW XYLO-IQ2_XS ISTA-IQ3_S XYLO-IQ3_XXS ISTA-IQ3_XXS XYLO-Q3_K_XL";;
  later-glimmer) ONLY="OURS-NOW OURS-11.5 OURS-12.4 OURS-14.1";;
  *) fail "SET is now, later or all";;
esac
[ -z "${ONLY:-}" ] || { A=("${PUB[@]}"); PUB=(); for x in "${A[@]}"; do [[ " $ONLY " != *" ${x%% *} "* ]] || PUB+=("$x"); done; }
get() {  # get DIR WHAT ...: freshfetch.py through kc_download; with LOOK=1 it only asks whether the file is there
  local d=$1; [ "${LOOK:-0}" != 1 ] || { KC_LOOK=1 python3 "$K/freshfetch.py" "$@"; return; }
  kc_download "$d" python3 "$K/freshfetch.py" "$@" >> "$OUT/download-$(basename "$d").txt" 2>&1 || { tail -4 "$OUT/download-$(basename "$d").txt"; return 1; }; }
look() (  # every download of this kit, asked for but not fetched
  LOOK=1; ok=0; t() { "$@" 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || ok=1; }; : > "$OUT/look.txt"
  t get "$W/wiki" wiki; if [ "$MODEL" = nemochonk ]; then t get "$W/brain" file "$REPO" "$REV" "$FILE" "$BYTES"; elif [ -z "$REUSE" ]; then t get "$W/hf" file "$REPO" "$REV" config.json 0; t get "$W/hf" file "$REPO" "$REV" model.safetensors.index.json 0; fi
  for x in "${PUB[@]}"; do read -r n who r v f b <<< "$x"; t get "$W/pub/$n" file "$r" "$v" "$f" "$b"; done
  t get "$W/x" commit MouseWurX/Bob "$BOB_SHA"; t get "$W/x" commit MouseWurX/lamplight "$ENGINE_SHA"; exit $ok )
(cd "$K/texts" && sha256sum -c --quiet SHA256) || fail "the texts are not the ones this kit was built with"
[ "${LOOK_ONLY:-0}" != 1 ] || { look && echo "LOOK OK: every download is there" && exit 0; echo "LOOK FAILED"; exit 1; }
M0=3; # the first three files must be scored; the rest follow while the cap allows
# shellcheck disable=SC2086
kc_plan tools=560 $PLAN first=$((EACH * M0 + 120)); kc_plan_extra more=$((EACH * (${#PUB[@]} - M0) + 1)); kc_plan_wrap report=20
say "$MODEL on fresh text: reference $REPO @ $REV, Lamplight $ENGINE_SHA, $CH pieces of $KLD_CTX tokens a text"
[ -z "$REUSE" ] || { [ -s "$REF" ] && say "reference taken from $REUSE"; } || fail "no ref-bf16.gguf in $REUSE"
step "every download, asked for but not fetched"; look > /dev/null || { grep -v "^there" "$OUT/look.txt" | tee -a "$S"; fail "a download is not there (nothing was fetched)"; }

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ $(( $(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9) + $(du -s -BG "$W" | cut -f1 | tr -dc 0-9) )) -ge "$NEED" ] || fail "under $NEED GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
PK=(numpy "huggingface-hub>=2.4,<3" hf_xet); [ "$MODEL" != glimmer ] || [ -n "$REUSE" ] || PK+=(sentencepiece protobuf safetensors "transformers==5.26.0" accelerate tiktoken blobfile)
pip install -q -c "$W/pip-keep.txt" "${PK[@]}" >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
fetch() {  # fetch NAME URL SHA: a shallow checkout at $TD/NAME
  local d="${TD:?}/${1:?}"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${TD:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD
}
fetch bob https://github.com/MouseWurX/Bob.git "$BOB_SHA" || fail "fetch Bob"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$TD/bob/app/model-lab/forge/pod; TP=$P/trellis; L=$TD/ll; B=$L/build/bin
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$L/gguf-py:${PYTHONPATH:-}
bash "$TP/ll_parse_special.sh" "$L" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
build() {
  [ -f "$TD/built" ] && return 0
  cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$L/build" -j "$JOBS" --target llama-perplexity >"$OUT/build.log" 2>&1 && touch "$TD/built"
}
build || { tail -20 "$OUT/build.log"; fail build; }
kc_check_fit

step "the full model"; get "$W/wiki" wiki || fail "download wikitext-2"
if [ "$MODEL" = nemochonk ]; then kc_begin fetch; [ -f "$W/ref-ok" ] || { get "$W/brain" file "$REPO" "$REV" "$FILE" "$BYTES" && touch "$W/ref-ok"; } || fail "download the full model"
elif [ -z "$REUSE" ] && [ ! -s "$REF" ]; then
  kc_begin fetch; get "$W/hf" brain "$REPO" "$REV" || fail "download the full model"; kc_begin convert
  python3 "$TP/hf_verify.py" "$REPO" "$REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  python3 "$L/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF" || { tail -5 "$OUT/convert.log"; fail convert; }
  rm -rf "${W:?}/hf"
fi
# the files come in while the card works; a flag beside each says it is whole
( for x in "${PUB[@]}"; do read -r n who r v f b <<< "$x"; [ -f "$OUT/done-$n" ] && continue; [ -f "$W/pub/$n.ok" ] && continue
    if [ -n "$REUSE" ] && [ "$r" = "$WK" ] && [ -s "$REUSE/$(basename "$f")" ]; then ln -sf "$(readlink -f "$REUSE/$(basename "$f")")" "$F/$n.gguf" && touch "$W/pub/$n.ok"; continue; fi
    get "$W/pub/$n" file "$r" "$v" "$f" "$b" && ln -sf "$W/pub/$n/$f" "$F/$n.gguf" && touch "$W/pub/$n.ok" || { touch "$W/pub/$n.bad"; exit 1; }; done ) & DP=$!
kld() { KLD_CHUNKS=$1 KLD_BASE="$W/base-$3.kld" bash "$P/kld_check.sh" "$REF" "$2" "$OUT/$3" "$B/llama-perplexity" "${@:4}" >> "$OUT/$3.log" 2>&1; }
kc_begin base; step "the full model's odds on each text"
for t in "${TEXTS[@]}"; do kld "$CH" "$K/texts/$t.txt" "$t" && [ -s "$W/base-$t.kld" ] || { tail -5 "$OUT/$t/base.log" "$OUT/$t.log"; fail "the full model on $t"; }; done
kld "$OLD_CH" "$W/wiki/wiki-test.txt" old && [ -s "$W/base-old.kld" ] || fail "the full model on the old text"
score() {  # score "LINE of PUB"
  local n t; n=${1%% *}; [ -f "$OUT/done-$n" ] && return 0
  until [ -f "$W/pub/$n.ok" ]; do [ ! -f "$W/pub/$n.bad" ] && kill -0 "$DP" 2>/dev/null || { [ -f "$W/pub/$n.ok" ] && break; say "$n: download failed"; return 1; }; sleep 2; done
  stat -Lc "$n	%s" "$F/$n.gguf" >> "$OUT/sizes.tsv"
  for t in "${TEXTS[@]}"; do kld "$CH" "$K/texts/$t.txt" "$t" "$n=$F/$n.gguf"; grep -q "^$n	" "$OUT/$t/kld.tsv" || { say "$n: no score on $t"; tail -3 "$OUT/$t/kld-$n.log" 2>/dev/null; return 1; }; done
  touch "$OUT/done-$n"; rm -f "${F:?}/${n:?}.gguf"; rm -rf "${W:?}/pub/${n:?}"
  say "$n: $(for t in "${TEXTS[@]}"; do echo -n "$t $(awk -v n="$n" -F'\t' '$1 == n { print $2 " +-" $3 }' "$OUT/$t/kld.tsv")  "; done)"
}
A0=${PUB[0]%% *}; kc_begin first; step "the first files"
if [ ! -f "$OUT/done-$A0" ]; then
  until [ -f "$W/pub/$A0.ok" ]; do [ ! -f "$W/pub/$A0.bad" ] && kill -0 "$DP" 2>/dev/null || { [ -f "$W/pub/$A0.ok" ] && break; fail "download $A0"; }; sleep 2; done
  kld "$OLD_CH" "$W/wiki/wiki-test.txt" old "$A0=$F/$A0.gguf"; V=$(awk -v n="$A0" -F'\t' '$1 == n { print $2 }' "$OUT/old/kld.tsv")
  awk -v v="${V:-9}" -v o="$OLD" 'BEGIN { d = v / o - 1; exit !(d < .01 && d > -.01) }' && say "same test as before: $A0 comes back at $V on the old wiki text (was $OLD)" || { say "NOT THE SAME TEST: $A0 comes back at ${V:-nothing} on the old wiki text, was $OLD"; [ "${DRY:-0}" = 1 ] || fail "same test"; }
fi
for x in "${PUB[@]:0:$M0}"; do score "$x" || fail "score ${x%% *}"; done
kc_begin more; step "the other files"; T1=$(date +%s); LEFT=
for x in "${PUB[@]:$M0}"; do [ "$(kc_left)" -gt $(( $(kc_reserve) + EACH + 60 )) ] || { LEFT="$LEFT ${x%% *}"; continue; }; score "$x" || LEFT="$LEFT ${x%% *}"; done
[ -z "$LEFT" ] || { say "NOT SCORED:$LEFT"; kill "$DP" 2>/dev/null; }
kc_begin report; printf '%s\n' "${PUB[@]}" > "$OUT/files.txt"
python3 "$K/freshreport.py" "$OUT" "${TEXTS[@]}" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
kc_end; say "FRESH TEXT DONE: nothing uploaded. This pod can go"
