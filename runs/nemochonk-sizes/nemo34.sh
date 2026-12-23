#!/usr/bin/env bash
# The 34 GB NemoChonk file (study 38), joined from finished pieces by the plan nemoladder.sh had made (plan-34.json): experts from our 29.8 and 40 GB files, and one matrix as
# Mistral ships it. Nothing is rounded again, so it needs no graphics card. Every tensor is compared with its source. Its scores come from nemosmall.sh.
# takes-34.txt is not kept here: it says the same as plan-34.json. The upload helper (nemosave.py) is left out.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
F=$W/files; mkdir -p "$OUT" "$F" "$W/flags"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "NEMO 34 FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
N=NemoChonk-Nano-95B-A7B-Preview; WK=${WORK_REPO:-MouseWurX/$N-WickTrim-work}; NAME=$N-WICK-34GB-R-IQ2_M.gguf
WK_REV=${WK_REV:-de3320a077759d8d1da388418d28d72aee71856f}
SRC=mistralai/$N; SRC_REV=001e8a39c5a0559a4da5683056bcc5547f0a2a18
WT_SHA=${WT_SHA:-9a9548f21ce7e7c73c7c5aa61f6e8e1d112b4938}; ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export HF_XET_HIGH_PERFORMANCE=1
FILES=("REF ggml-org/$N-GGUF f3fb9c7ea5b4f026692ac12c81666e7692a6ed2b $N-MXFP4.gguf 53382640032"
  "TWO $WK $WK_REV $N-WICK-2-R-IQ2_XXS.gguf 29827428320" "POOL3 $WK $WK_REV $N-WICK-40GB-R-IQ3_XXS.gguf 39994421216")
[ -z "${FILES_FILE:-}" ] || mapfile -t FILES < "$FILES_FILE"   # dry runs
get() { local d=$1; [ "${LOOK:-0}" != 1 ] || { KC_LOOK=1 python3 "$K/nemofetch.py" "$@"; return; }
  kc_download "$d" python3 "$K/nemofetch.py" "$@" >> "$OUT/download-$(basename "$d").txt" 2>&1 || { tail -4 "$OUT/download-$(basename "$d").txt"; return 1; }; }
look() ( LOOK=1; ok=0; t() { "$@" 2>&1 | tee -a "$OUT/look.txt"; [ "${PIPESTATUS[0]}" = 0 ] || ok=1; }; : > "$OUT/look.txt"
  for x in "${FILES[@]}"; do read -r n r v f b <<< "$x"; t get "$W/x" file "$r" "$v" "$f" "$b"; done
  t get "$W/x" commit MouseWurX/WickTrim "$WT_SHA"; t get "$W/x" commit MouseWurX/lamplight "$ENGINE_SHA"; exit $ok )
[ "${LOOK_ONLY:-0}" != 1 ] || { look && echo "LOOK OK: every download is there" && exit 0; echo "LOOK FAILED"; exit 1; }
kc_plan tools=120 fetch=900 join=420; kc_plan_wrap save=420
step "every download, asked for but not fetched"; look > /dev/null || { grep -v "^there" "$OUT/look.txt" | tee -a "$S"; fail "a download is not there (nothing was fetched)"; }
[ $(( $(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9) + $(du -s -BG "$W" | cut -f1 | tr -dc 0-9) )) -ge "${MIN_GB:-165}" ] || fail "under 165 GB of free disk"
kc_begin tools; step tools; command -v git > /dev/null || { apt-get update -qq && apt-get install -y -qq git > "$OUT/apt.log" 2>&1; } || fail tools
pip install -q numpy "huggingface-hub>=2.4,<3" hf_xet > "$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
fetch() { local d="${W:?}/${1:?}"; [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD; }
fetch wt https://github.com/MouseWurX/WickTrim.git "$WT_SHA" || fail "fetch WickTrim"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$W/wt/src/wicktrim/scripts; [ -s "$P/gguf_mix.py" ] || fail "WickTrim's scripts"; export PYTHONPATH=$W/ll/gguf-py:${PYTHONPATH:-}
python3 -c 'import gguf; gguf.GGUFReader' || fail "the GGUF reader"
[ "${DRY:-0}" = 1 ] || { python3 "$K/nemosave.py" ready "$WK" "$SRC" "$SRC_REV" > "$OUT/save.log" 2>&1 || { tail -3 "$OUT/save.log"; fail "the work repo (can this token write?)"; }; }
kc_check_fit
kc_begin fetch; step "three finished files, 123 GB"
for x in "${FILES[@]}"; do read -r n r v f b <<< "$x"; [ -s "$F/$n.gguf" ] || { get "$W/dl-$n" file "$r" "$v" "$f" "$b" && mv -f "$(readlink -f "$W/dl-$n/$f")" "$F/$n.gguf"; } || fail "download $f"; echo "have $n"; done
kc_begin join; step "join"; O34=$F/$NAME
[ -f "$W/flags/joined" ] || { rm -f "$O34"; python3 "$K/join.py" "$F/REF.gguf" "$O34" "$K/takes-34.txt" "${PLAN:-$K/plan-34.json}" "$F" "$P" 2>&1 | tee "$OUT/join.log"; [ "${PIPESTATUS[0]}" = 0 ] || fail "join (join.log)"; tail -1 "$OUT/join.log" >> "$S"
  python3 "$K/nemopart.py" stamp "$O34" IQ2_M || fail stamp; touch "$W/flags/joined"; }
kc_begin save; step "save"; python3 "$KC/hf_names.py" check "$NAME" || fail "the file name"
if [ "${DRY:-0}" = 1 ]; then say "DRY: $NAME not saved"; else ok=0
  for i in 1 2 3; do ( while sleep 60; do echo "still sending"; done ) & BP=$!; python3 "$K/nemosave.py" file "$WK" "$O34" "$NAME" "$K/plan-34.json" 2>&1 | tail -1 | tee -a "$S"; r=${PIPESTATUS[0]}; kill "$BP" 2>/dev/null; [ "$r" = 0 ] && { ok=1; break; }; sleep 20; done
  [ $ok = 1 ] || fail "SAVE: $NAME is only on this pod, keep it"; fi
kc_end; say "NEMO 34 DONE: $NAME saved in $WK. This pod can go"
