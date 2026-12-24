#!/usr/bin/env bash
# Our learned rounding on the plans of ../glimmer-new-plans, E-10 and E-11 (study 48 in docs/studies.md). One A100 with 80 GB.
# This run made the released 10.7 and 11.5 GB files: S-10 and S-11. The files it starts from (N-10, N-11) have the same plans, bytes and types with llama.cpp's ordinary rounding.
#   1. input sums on 328,000 tokens of the coder text (35% prose, 65% code in 14 languages). 160 pieces is the most that an 80 GB card held in this step; 224 ran out
#   2. a quarter of the layers of the 11.5 GB file, with no stretch (Q0), half of it (Q5) and all of it (Q1). stretch.py puts back the length our rounding takes from each row.
#      It helped one older Glimmer file and made Cascade worse (../stretch, study 47), so it is a question here and not a step. The best of the three is used for the rest.
#      Not clearly less drift on average than the file with ordinary rounding, or clearly more on any text: stop
#   3. the rest of the 11.5 GB file, scored without (R-11) and with the stretch (S-11); the better one is kept
#   4. the 10.7 GB file: what it shares with the 11.5 GB one is taken over, and only the matrices whose type differs are rounded again
# known.json has the earlier scores of the files we started from and of the other makers', result.json what came out.
# plans/11.lines and 10.lines are E-11 and E-10 in ../glimmer-new-plans/plans. The run's copies of helpers that are here already, and the texts, are left out: glimagain.py, the texts'
# sources and checksums are in ../glimmer-why, glimask.py and hintext.py in ../glimmer-tuned, and freshfetch.py in ../fresh-text.
# Left out against the full method: the output side of the backward pass (H_out), the forward tune and the speed (same types and bytes as the files that were timed).
# kc-no-gate: both plans had been built and scored in full, with ordinary rounding, against every maker's file of their size; the check after a quarter replaces the trial.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/pub"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "GLIMMER TWO FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
N=Muse-Glimmer-1.5-30B; REPO=meta-models/$N; REV=4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa; REF=$W/ref-bf16.gguf; PLANS=${PLANS:-$K/plans}
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; WT_SHA=${WT_SHA:-495e7efa173c3908ce1746efbe7bbb46f32d66e4}; TEXT_SHA=${TEXT_SHA:-2fac0c3c803a8dd91f8d777cdfebe03104600ad1}
export KLD_CTX=${KLD_CTX:-2048} KLD_CHUNKS=${CH:-32} KLD_REF_ON_CARD=1 HF_XET_HIGH_PERFORMANCE=1 LLAMA_GUPPI=0
JOBS=$(kc_threads); TEXTS=(wiki-new code-c code-more); PAGE=${PAGE:-MouseWurX/$N-WickTrim-GGUF}; SWEEPS=${SWEEPS:-4}
declare -A SRC=([11]="$PAGE 48069249dfec4dc109bdbb86d5de4dd08d576fc6 $N-WICK-11.5GB-IQ3_XXS.gguf 11501093664 12de2f133a58cdc4383577cb9948b19880caef273c8d6fdebb193b9d5eec67d6"
  [10]="$PAGE 48069249dfec4dc109bdbb86d5de4dd08d576fc6 $N-WICK-10.7GB-IQ2_XXS.gguf 10673513248 6e0be578418a165ef4e74b94c8df60576cd46daaf2a177e4defcd8b650ed87fc")
declare -A PARK=([11]=glimmer-11.5gb-plan2-rounded.gguf [10]=glimmer-10.7gb-plan2-rounded.gguf); KEEP=${KEEP:?set KEEP, a folder on the rented drive}
get() { local d=$1; [ "${LOOK:-0}" != 1 ] || { KC_LOOK=1 python3 "$K/freshfetch.py" "$@"; return; }
  kc_download "$d" python3 "$K/freshfetch.py" "$@" >> "$OUT/download-$(basename "$d").txt" 2>&1 || { tail -4 "$OUT/download-$(basename "$d").txt"; return 1; }; }
look() ( LOOK=1; ok=0; t() { "$@" 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || ok=1; }; : > "$OUT/look.txt"
  t get "$W/hf" file "$REPO" "$REV" config.json 0; t get "$W/hf" file "$REPO" "$REV" model.safetensors.index.json 0; t get "$W/wiki" wiki
  for s in 11 10; do read -r r v f b h <<< "${SRC[$s]}"; t get "$W/pub" file "$r" "$v" "$f" "$b"; done
  t get "$W/x" commit MouseWurX/WickTrim "$WT_SHA"; t get "$W/x" commit MouseWurX/lamplight "$ENGINE_SHA"; t get "$W/x" commit MouseWurX/Bob "$TEXT_SHA"; exit $ok )
(cd "$K/texts" && sha256sum -c --quiet SHA256) || fail "the texts are not the ones this kit was built with"
[ "${LOOK_ONLY:-0}" != 1 ] || { look && echo "LOOK OK: every download is there" && exit 0; echo "LOOK FAILED"; exit 1; }
kc_plan tools=500 fetch=420 convert=330 base=270 hin=2600 quarter=1200 check=960 rest=3200 finish11=760 round10=2100
kc_plan_wrap finish10=760 ask=180 report=20
say "Glimmer 11.5 and 10.67 GB, rounded and stretched: reference $REPO @ $REV, WickTrim $WT_SHA, Lamplight $ENGINE_SHA"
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
fetch bobtext https://github.com/MouseWurX/Bob.git "$TEXT_SHA" || fail "fetch Bob's source for the text"
P=$W/wt/src/wicktrim/scripts; L=$W/ll; B=$L/build/bin; [ -s "$P/iq_round.py" ] || fail "WickTrim's scripts"
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$L/gguf-py:${PYTHONPATH:-}
bash "$P/ll_parse_special.sh" "$L" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
build() { [ -f "$W/built" ] && return 0
  cmake -S "$L" -B "$L/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$L/build" -j "$JOBS" --target llama-perplexity llama-server ggml-base >"$OUT/build.log" 2>&1 && touch "$W/built"; }
build || { tail -20 "$OUT/build.log"; fail build; }
LIB=$(find "$L/build" -name "libggml-base.so" | head -1); [ -s "$LIB" ] || fail "no libggml-base.so"
# the rented drive: is there room, and can it be written to? Asked before anything big is paid for
park() {  # park FILE NAME: a copy on the drive, read back; a copy with the same sum is already there after a restart
  local d="$KEEP/$2" h; h=$(sha256sum < "$1" | cut -d' ' -f1); [ -s "$d" ] && [ "$(cut -d' ' -f1 "$d.sha256" 2>/dev/null)" = "$h" ] && return 0
  cp -f "$1" "$d.part" && [ "$(sha256sum < "$d.part" | cut -d' ' -f1)" = "$h" ] && mv -f "$d.part" "$d" && echo "$h  $2" > "$d.sha256" && say "kept $d, $(stat -c %s "$d") bytes, sha256 $h" && return 0
  say "NOT KEPT: $2"; return 1; }
mkdir -p "$KEEP" && [ "$(df -BG --output=avail "$KEEP" | tail -1 | tr -dc 0-9)" -ge "${KEEP_GB:-50}" ] || fail "KEEP needs 50 GB free: $KEEP"
[ "$(stat -c %d "$KEEP")" != "$(stat -c %d "$W")" ] || [ "${DRY:-0}" = 1 ] || fail "KEEP ($KEEP) is on the pod's own disk, not on the rented drive"
park "$PLANS/11.lines" "glimmer-11.5gb-plan2.plan.txt" && park "$PLANS/10.lines" "glimmer-10.7gb-plan2.plan.txt" || fail "write to the drive (nothing big was downloaded)"
kc_check_fit

step "the full model"; kc_begin fetch
( for s in 11 10; do read -r r v f b h <<< "${SRC[$s]}"; [ -f "$W/pub$s.ok" ] || { get "$W/pub" file "$r" "$v" "$f" "$b" && echo "$h  $W/pub/$f" | sha256sum -c --quiet && ln -sf "$W/pub/$f" "$F/N-$s.gguf" && touch "$W/pub$s.ok"; } || exit 1; done ) & DP=$!
get "$W/wiki" wiki || fail "download wikitext-2"
[ -f "$W/hf.ok" ] || { get "$W/hf" brain "$REPO" "$REV" && touch "$W/hf.ok"; } || fail "download the full model"
kc_begin convert
[ -s "$REF" ] || {
  python3 "$P/hf_verify.py" "$REPO" "$REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  python3 "$L/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF" || { tail -5 "$OUT/convert.log"; fail convert; }; }
[ -s "$W/hin.txt" ] || python3 "$K/hintext.py" "$W/wiki/wiki-train.txt" "$W/bobtext/app" "$W/hin.txt" | tee -a "$S"; [ -s "$W/hin.txt" ] || fail text
[ -s "$W/round.txt" ] || cat "$K/texts/round-coder.txt" "$W/hin.txt" > "$W/round.txt"
kld() { KLD_BASE="$W/base-$1.kld" bash "$P/kld_check.sh" "$REF" "$K/texts/$1.txt" "$OUT/$1" "$B/llama-perplexity" "${@:2}" >> "$OUT/$1.log" 2>&1; }
kc_begin base; step "the full model's odds on each text"
for t in "${TEXTS[@]}"; do echo "  $t"; kld "$t" && [ -s "$W/base-$t.kld" ] || { tail -5 "$OUT/$t/base.log" "$OUT/$t.log"; fail "the full model on $t"; }; done
[ "${DRY:-0}" = 1 ] || for t in "${TEXTS[@]}"; do python3 "$K/glimtwo.py" ppl "$K/known.json" "$t" "$OUT/$t/base.log" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "not the same test as before"; done
score() {  # score NAME FILE TEXT...
  local n=$1 f=$2 t; shift 2
  for t in "$@"; do kld "$t" "$n=$f"; grep -q "^$n	" "$OUT/$t/kld.tsv" || { say "$n: no score on $t"; tail -3 "$OUT/$t/kld-$n.log" 2>/dev/null; return 1; }; done
  say "$n: $(for t in "$@"; do echo -n "$t $(awk -v n="$n" -F'\t' '$1 == n { print $2 " +-" $3 }' "$OUT/$t/kld.tsv")  "; done)"; }

kc_begin hin; HS=$W/hess; step "input sums of every planned matrix, on the coder text, wikitext-2 train and Bob's source"
[ -f "$W/hess.ok" ] || { rm -rf "${W:?}/hess"; mkdir -p "$HS"
  python3 "$P/hess_hf.py" --model "$W/hf" --text "$W/round.txt" --out "$HS" --chunks "${HIN_CHUNKS:-160}" --ctx "$KLD_CTX" --devices 1 --no-out --by-layer "${HIN_ROWS:-8}" --match-gguf "$REF" --only "$(python3 "$K/glimagain.py" layers "$PLANS/11.lines" all both)" > "$OUT/hess.log" 2>&1 || { tail -8 "$OUT/hess.log"; fail "input sums"; }
  touch "$W/hess.ok"; }
[ "${DRY:-0}" = 1 ] || rm -rf "${W:?}/hf"
say "input sums: $(find "$HS" -name '*.pt' | wc -l) tensors"
wait "$DP" || fail "download our two files"; [ -f "$W/pub10.ok" ] || fail "download our two files"
types() { python3 "$K/glimagain.py" check "$PLANS/$1.lines" "$2" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ]; }
[ "${DRY:-0}" = 1 ] || { types 11 "$F/N-11.gguf" && types 10 "$F/N-10.gguf"; } || fail "the types of our two files"

rounded() {  # rounded NAME START FROM TO REGEX0 REGEX1: START's matrices of the two regexes rounded by two programs side by side, put into FROM
  local h pp=() ok=0 RX=("$5" "$6"); [ -s "$4" ] && return 0
  for h in 0 1; do ( [ -s "$W/$1-$h.gguf" ] || { python3 "$P/iq_round.py" --ref "$REF" --file "$2" --hess "$HS" --out "$W/$1-$h.part" --match "${RX[$h]}" --sweeps "$SWEEPS" --report "$OUT/round-$1-$h.json" > "$OUT/round-$1-$h.log" 2>&1 && mv -f "$W/$1-$h.part" "$W/$1-$h.gguf"; } ) & pp+=($!); done
  for h in "${pp[@]}"; do wait "$h" || ok=1; done; [ $ok = 0 ] || { tail -n 4 "$OUT/round-$1-0.log" "$OUT/round-$1-1.log"; return 1; }
  tail -qn1 "$OUT/round-$1-0.log" "$OUT/round-$1-1.log" | tee -a "$S"
  python3 "$P/gguf_mix.py" "$3" "$4.tmp" --take "$W/$1-0.gguf=${RX[0]}" --take "$W/$1-1.gguf=${RX[1]}" > "$OUT/mix-$1.log" 2>&1 && mv -f "$4.tmp" "$4" || { tail -3 "$OUT/mix-$1.log"; return 1; }
  rm -f "${W:?}/$1-0.gguf" "${W:?}/$1-1.gguf"; }
stretch() { [ -s "$2" ] || { OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 "$K/stretch.py" "$REF" "$1" "$2.tmp" --lib "$LIB" --part "$3" --threads "$(( JOBS > 14 ? 14 : JOBS ))" > "$OUT/stretch-$(basename "$2" .gguf).log" 2>&1 && mv -f "$2.tmp" "$2"; } || { tail -3 "$OUT/stretch-$(basename "$2" .gguf).log"; return 1; }
  tail -n 1 "$OUT/stretch-$(basename "$2" .gguf).log" | tee -a "$S"; }  # stretch IN OUT PART
lay() { python3 "$K/glimagain.py" layers "$PLANS/11.lines" "$1" "$2"; }
kc_begin quarter; step "a quarter of the layers"; rounded quarter "$F/N-11.gguf" "$F/N-11.gguf" "$F/Q-11.gguf" "$(lay quarter 0)" "$(lay quarter 1)" || fail "round a quarter"
kc_begin check; step "check after a quarter: no stretch, half of it, all of it"; score Q0 "$F/Q-11.gguf" "${TEXTS[@]}" || fail "score a quarter"
for p in 0.5 1; do n=Q${p#0.}; [ "$p" = 1 ] && n=Q1
  # only the rounded quarter is stretched: ordinary rows have their length already
  [ -s "$F/$n.gguf" ] || { stretch "$F/Q-11.gguf" "$F/ALL.gguf" $p && python3 "$P/gguf_mix.py" "$F/N-11.gguf" "$F/$n.tmp" --take "$F/ALL.gguf=$(lay quarter both)" > "$OUT/mix-$n.log" 2>&1 && mv -f "$F/$n.tmp" "$F/$n.gguf"; } || { tail -3 "$OUT/mix-$n.log"; fail "stretch a quarter"; }
  rm -f "${F:?}/ALL.gguf"; score $n "$F/$n.gguf" "${TEXTS[@]}" || fail "score a quarter"; done
BEST=$(python3 "$K/glimtwo.py" best "$OUT" Q0 Q5 Q1) || fail "compare the quarters"; case $BEST in Q5) PART=0.5;; Q1) PART=1;; *) PART=0;; esac; say "best after a quarter: $BEST, so the stretch is $PART of the full one"
python3 "$K/glimtwo.py" gate "$OUT" "$K/known.json" "$BEST" 11 | tee -a "$S"; rc=${PIPESTATUS[0]}
[ "$rc" = 0 ] || { [ "$rc" = 3 ] || fail "the check after a quarter"
  if [ -n "${GO_ON:-}" ]; then say "going on because of GO_ON: $GO_ON"; else
    park "$F/$([ $BEST = Q0 ] && echo Q-11 || echo $BEST).gguf" glimmer-11.5gb-plan2-a-quarter-rounded.gguf || fail "KEEP: the quarter is only on this pod, keep it"
    kc_end; say "GLIMMER TWO STOPPED after a quarter of the layers: not enough gain to pay for the rest. Nothing published. This pod can go"; exit 0; fi; }
rm -f "${F:?}/Q5.gguf" "${F:?}/Q1.gguf"
kc_begin rest; step "the other three quarters"; rounded second "$F/N-11.gguf" "$F/Q-11.gguf" "$F/H-11.gguf" "$(lay second 0)" "$(lay second 1)" && rounded rest "$F/N-11.gguf" "$F/H-11.gguf" "$F/R-11.gguf" "$(lay rest 0)" "$(lay rest 1)" || fail "round the rest"
declare -A WON; UNS=
finish() {  # finish SIZE: keep it before it is scored, score it with and without the stretch, keep the better one
  local s=$1 w=R-$1; kc_begin "finish$s"; step "$s: the finished file, with and without the stretch"
  types "$s" "$F/R-$s.gguf" || [ "${DRY:-0}" = 1 ] || fail "the types of $s"
  park "$F/R-$s.gguf" "${PARK[$s]}" || UNS="$UNS $s"
  score "R-$s" "$F/R-$s.gguf" "${TEXTS[@]}" || fail "score $s"
  if [ "$PART" != 0 ]; then stretch "$F/R-$s.gguf" "$F/S-$s.gguf" "$PART" || fail "stretch $s"
    types "$s" "$F/S-$s.gguf" || [ "${DRY:-0}" = 1 ] || fail "the types of $s"
    score "S-$s" "$F/S-$s.gguf" "${TEXTS[@]}" || fail "score $s"; w=$(python3 "$K/glimtwo.py" best "$OUT" "R-$s" "S-$s") || fail "compare $s"
    [ "$w" != "S-$s" ] || park "$F/S-$s.gguf" "${PARK[$s]%.gguf}-stretched.gguf" || UNS="$UNS $s"; fi
  WON[$s]=$w; say "$s: $w is the better one"; python3 "$K/glimtwo.py" gate "$OUT" "$K/known.json" "$w" "$s" | tee -a "$S"; }
finish 11; T10=
if [ "$(kc_left)" -gt $(( $(python3 "$K/glimtwo.py" need "$OUT") + 960 )) ]; then
  kc_begin round10; step "10.67 GB: what it shares with 11.5 GB is taken over, the rest is rounded"
  mapfile -t RX < <(python3 "$K/glimtwo.py" split "$PLANS/11.lines" "$PLANS/10.lines"); [ ${#RX[@]} = 3 ] || fail "split the plans"
  [ -s "$F/A-10.gguf" ] || { python3 "$P/gguf_mix.py" "$F/N-10.gguf" "$F/A-10.tmp" --take "$F/R-11.gguf=${RX[0]}" > "$OUT/mix-a10.log" 2>&1 && mv -f "$F/A-10.tmp" "$F/A-10.gguf"; } || { tail -3 "$OUT/mix-a10.log"; fail "take over from 11.5 GB"; }
  rounded ten "$F/N-10.gguf" "$F/A-10.gguf" "$F/R-10.gguf" "${RX[1]}" "${RX[2]}" || fail "round 10.67 GB"; finish 10; T10=10
else say "10.67 GB SKIPPED: not enough time left under the cap"; fi
kc_begin ask; for s in 11 $T10; do step "$s: 10 questions and 4 long replies"; say "${WON[$s]}: $(python3 "$K/glimask.py" "$B/llama-server" "$F/${WON[$s]}.gguf" "$OUT/ask-$s.json" 2>&1 | tail -1)"; done
kc_begin report; python3 "$K/glimtwo.py" report "$OUT" "$K/known.json" "${WON[@]}" | tee "$OUT/report.txt"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
cat "$OUT/report.txt" >> "$S"; park "$OUT/result.json" glimmer-two.result.json || say "the scores are in result.json only"
[ -z "$UNS" ] || fail "KEEP: only on this pod, keep it:$UNS"
kc_end; say "GLIMMER TWO DONE: the new files are on the rented drive in $KEEP (${WON[*]} are the better ones), nothing was published, the public files are as they were. This pod can go, the drive stays"
