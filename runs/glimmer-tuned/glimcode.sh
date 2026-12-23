#!/usr/bin/env bash
# Glimmer's remade files on fresh text and 14 programming languages, and the forward tune of the 11.50 GB one (study 41). One A100 with 80 GB, $3.18.
#   1. fresh text: our remade 11.5, 12.4 and 14.1 GB files on the three texts of ../fresh-text. round1.json is ../fresh-text/glimmer.json: the rivals' scores,
#      used only if our first file scores the same as it did there
#   2. 14 programming languages one by one: the 11.5 and 12.4 GB files against Xylolabs' files of those sizes
#   3. the forward tune of the 11.5 GB file, on text of its own (tune-calib.txt, tune-check.txt). A round is kept only if drift on tune-check.txt falls.
#      The tuned file is kept only if it drifts less on all three fresh texts. It has the same bytes and speed
# lab_fwtune.py is now ../../src/wicktrim/scripts/forward_tune.py; the parts that this run did not use were taken out of it.
# SOURCES.txt says where the texts come from; the texts are not in this repository. freshfetch.py is in ../fresh-text. The upload helper (put.py) is left out.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/pub"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "GLIMMER CODE FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
N=Muse-Glimmer-1.5-30B; WK=MouseWurX/$N-WickTrim-work; X="Xylolabs/$N-GSQ-RCO-GGUF 4a6278e3a8967f75f9729662764efd02e88b9bec $N-GSQ-RCO"
REPO=meta-models/$N; REV=4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa; REF=$W/ref-bf16.gguf
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; WT_SHA=${WT_SHA:-9a9548f21ce7e7c73c7c5aa61f6e8e1d112b4938}
export KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1 LLAMA_GUPPI=0; CH=${CH:-32} LCH=${LCH:-112}
JOBS=$(kc_threads); TEXTS=(wiki-new code-c code-more); EACH=130 LANG_S=150
nm() { python3 "$K/freshfetch.py" "$W" name "$1"; }
# name, repo, revision, path, bytes (0: not known yet), texts: all, or langs alone
PUB=("OURS-NOW MouseWurX/$N-WickTrim-GGUF b6abf276b2108cf7130b0170bffe8c7334250113 $N-WICK-3-R-IQ3_XXS.gguf 11499612704 fresh" "OURS-11.5 $WK main remake/$(nm 11) 11499582752 all" "XYLO-IQ2_XS $X-IQ2_XS.gguf 11481985312 langs"
     "OURS-12.4 $WK main remake/$(nm 12) 12419974432 all" "XYLO-IQ3_XXS $X-IQ3_XXS.gguf 12421972256 langs" "OURS-14.1 $WK main remake/$(nm 14) 0 fresh")
[ -z "${PUB_FILE:-}" ] || mapfile -t PUB < "$PUB_FILE"   # dry runs
get() { local d=$1; [ "${LOOK:-0}" != 1 ] || { KC_LOOK=1 python3 "$K/freshfetch.py" "$@"; return; }
  kc_download "$d" python3 "$K/freshfetch.py" "$@" >> "$OUT/download-$(basename "$d").txt" 2>&1 || { tail -4 "$OUT/download-$(basename "$d").txt"; return 1; }; }
look() ( LOOK=1; ok=0; t() { "$@" 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || ok=1; }; : > "$OUT/look.txt"
  t get "$W/hf" file "$REPO" "$REV" config.json 0; t get "$W/hf" file "$REPO" "$REV" model.safetensors.index.json 0
  for x in "${PUB[@]}"; do read -r n r v f b _ <<< "$x"; t get "$W/pub/$n" file "$r" "$v" "$f" "$b"; done
  t get "$W/x" commit MouseWurX/WickTrim "$WT_SHA"; t get "$W/x" commit MouseWurX/lamplight "$ENGINE_SHA"; exit $ok )
(cd "$K/texts" && sha256sum -c --quiet SHA256) || fail "the texts are not the ones this kit was built with"
[ "${LOOK_ONLY:-0}" != 1 ] || { look && echo "LOOK OK: every download is there" && exit 0; echo "LOOK FAILED"; exit 1; }
kc_plan tools=560 fetch=420 convert=330 base=$((250 + LANG_S)) control=$EACH first=$((EACH + 2 * LANG_S)); [ "${TUNE:-1}" = 0 ] || kc_plan tune=1500 tuned=$((EACH + LANG_S)); kc_plan_extra more=$((2 * EACH + 2 * LANG_S + 1)); kc_plan_wrap save=120 report=20
say "Glimmer on fresh text and 14 languages: reference $REPO @ $REV, WickTrim $WT_SHA, Lamplight $ENGINE_SHA"
step "every download, asked for but not fetched"; look > /dev/null || { grep -v "^there" "$OUT/look.txt" | tee -a "$S"; fail "a download is not there (nothing was fetched)"; }

step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ $(( $(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9) + $(du -s -BG "$W" | cut -f1 | tr -dc 0-9) )) -ge "${MIN_GB:-350}" ] || fail "under 350 GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
pip install -q -c "$W/pip-keep.txt" numpy "huggingface-hub>=2.4,<3" hf_xet sentencepiece protobuf safetensors "transformers==5.26.0" accelerate tiktoken blobfile >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
fetch() { local d="${W:?}/${1:?}"; [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD; }
fetch wt https://github.com/MouseWurX/WickTrim.git "$WT_SHA" || fail "fetch WickTrim"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$W/wt/src/wicktrim/scripts; L=$W/ll; B=$L/build/bin; [ -s "$P/kld_check.sh" ] || fail "WickTrim's scripts"
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$L/gguf-py:${PYTHONPATH:-}
bash "$P/ll_parse_special.sh" "$L" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
build() { [ -f "$W/built" ] && return 0
  cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$L/build" -j "$JOBS" --target llama-perplexity llama-imatrix llama-bench llama-quantize >"$OUT/build.log" 2>&1 && touch "$W/built"; }
build || { tail -20 "$OUT/build.log"; fail build; }
kc_check_fit

step "the full model"; kc_begin fetch
[ -s "$REF" ] || {
  get "$W/hf" brain "$REPO" "$REV" || fail "download the full model"; kc_begin convert
  python3 "$P/hf_verify.py" "$REPO" "$REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  python3 "$L/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF" || { tail -5 "$OUT/convert.log"; fail convert; }
  rm -rf "${W:?}/hf"; }
( for x in "${PUB[@]}"; do read -r n r v f b _ <<< "$x"; [ -f "$W/pub/$n.ok" ] || { get "$W/pub/$n" file "$r" "$v" "$f" "$b" && ln -sf "$W/pub/$n/$f" "$F/$n.gguf" && touch "$W/pub/$n.ok"; } || { touch "$W/pub/$n.bad"; exit 1; }; done ) & DP=$!
pieces() { [ "$1" = langs ] && echo "$LCH" || echo "$CH"; }
kld() { KLD_CHUNKS=$(pieces "$1") KLD_BASE="$W/base-$1.kld" bash "$P/kld_check.sh" "$REF" "$K/texts/$1.txt" "$OUT/$1" "$B/llama-perplexity" "${@:2}" >> "$OUT/$1.log" 2>&1; }
kc_begin base; step "the full model's odds on each text"
for t in "${TEXTS[@]}" langs; do echo "  $t"; kld "$t" && [ -s "$W/base-$t.kld" ] || { tail -5 "$OUT/$t/base.log" "$OUT/$t.log"; fail "the full model on $t"; }; done
score() {  # score NAME TEXT...
  local n=$1 t; shift; [ -f "$F/$n.gguf" ] || until [ -f "$W/pub/$n.ok" ]; do [ ! -f "$W/pub/$n.bad" ] && kill -0 "$DP" 2>/dev/null || { [ -f "$W/pub/$n.ok" ] && break; say "$n: download failed"; return 1; }; sleep 2; done
  grep -qs "^$n	" "$OUT/sizes.tsv" || stat -Lc "$n	%s" "$F/$n.gguf" >> "$OUT/sizes.tsv"
  for t in "$@"; do kld "$t" "$n=$F/$n.gguf"; grep -q "^$n	" "$OUT/$t/kld.tsv" || { say "$n: no score on $t"; tail -3 "$OUT/$t/kld-$n.log" 2>/dev/null; return 1; }; done
  say "$n: $(for t in "$@"; do echo -n "$t $(awk -v n="$n" -F'\t' '$1 == n { print $2 " +-" $3 }' "$OUT/$t/kld.tsv")  "; done)"
}
texts_of() { case $1 in all) echo "${TEXTS[*]} langs";; langs) echo langs;; *) echo "${TEXTS[*]}";; esac; }
item() { local n w; read -r n _ _ _ _ w <<< "$1"; score "$n" $(texts_of "$w"); }
kc_begin control; step "our old file: the same as in round one?"; item "${PUB[0]}" || fail "score ${PUB[0]%% *}"
python3 "$K/glimcode.py" same "$OUT" "$K/round1.json" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || [ "${DRY:-0}" = 1 ] || fail "not the same test as round one"
kc_begin first; step "11.5 GB: ours against Xylolabs'"; for x in "${PUB[@]:1:2}"; do item "$x" || fail "score ${x%% *}"; done
if [ "${TUNE:-1}" != 0 ]; then
  kc_begin tune; step "forward tune of the 11.5 GB file"
  tune() { python3 "$K/lab_fwtune.py" --bin "$B" --gguf-py "$L/gguf-py" --full "$REF" --squeezed "$F/OURS-11.5.gguf" --calib "$K/texts/tune-calib.txt" --check "$K/texts/tune-check.txt" --wiki "$K/texts/wiki-new.txt" --wiki-base "$W/base-wiki-new.kld" \
    --work "$W/tune" --out "$F/TUNED-11.5.gguf" --report "$OUT/tune.json" --rounds "${ROUNDS:-3}" --chunks "${PCH:-192}" --fit-ngl 99 --kld-ctx "$KLD_CTX" --kld-chunks "$CH" --bench-reps 3 ${TUNE_ARGS:-}; }
  if [ ! -s "$OUT/tune.json" ]; then mkdir -p "$W/tune"; tune 2>&1 | tee "$OUT/tune.log"; [ "${PIPESTATUS[0]}" = 0 ] || say "the forward tune stopped: $(tail -1 "$OUT/tune.log")"; fi
  cp "$W"/tune/kld-*.log "$OUT/" 2>/dev/null; grep -E "check KLD|POST:|speed:" "$OUT/tune.log" | cut -c1-260 >> "$S"
  kc_begin tuned
  if [ -s "$F/TUNED-11.5.gguf" ]; then score TUNED-11.5 "${TEXTS[@]}" langs || say "the tuned file has no score"; else say "FORWARD TUNE: no round lowered drift on the check text, so there is no tuned file"; fi
fi
kc_begin more; step "the bigger sizes"; LEFT=
for x in "${PUB[@]:3}"; do [ "$(kc_left)" -gt $(( $(kc_reserve) + EACH + LANG_S + 30 )) ] || { LEFT="$LEFT ${x%% *}"; continue; }; item "$x" || LEFT="$LEFT ${x%% *}"; done
[ -z "$LEFT" ] || { say "NOT SCORED:$LEFT"; kill "$DP" 2>/dev/null; }
kc_begin report; python3 "$K/glimcode.py" report "$OUT" "$K/round1.json" "$K/texts/langs.json" "$LCH" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
kc_begin save; UNS=
if [ -s "$OUT/tuned-better" ] && [ "${DRY:-0}" != 1 ]; then NAME=$N-WICK-3-RT-IQ3_XXS.gguf; ln -f "$F/TUNED-11.5.gguf" "$W/$NAME"; UNS=1
  for i in 1 2 3; do python3 "$K/put.py" "$WK" remake "$W/$NAME" 2>&1 | tail -1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] && { UNS=; break; }; sleep 20; done; fi
[ -z "$UNS" ] || fail "SAVE: the tuned file is only on this pod, keep it"
kc_end; say "GLIMMER CODE DONE: nothing published. This pod can go"
