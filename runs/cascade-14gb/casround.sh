#!/usr/bin/env bash
# The 14.3 GB Cascade file, for 16 GB cards. The experts are 2688 x 1856, so only types with 32- and 64-wide blocks fit: 23 of
# the 46 expert weights go to Q2_0, 23 stay at MXFP4, and everything else is Q8_0.
#   1. from the first run (../prices): its two stock files (all experts MXFP4, all experts Q2_0) and its price tables
#   2. the experts' input statistics (hess_hf.py --by-layer), then learned rounding of the Q2_0 file (iq_round.py)
#   3. each expert layer alone at rounded Q2_0 in the MXFP4 file: its real KLD on wikitext-2's validation part (plain_correct.py)
#   4. the plan (plain_plan.py), mixed from the two files (gguf_mix.py), then learned rounding of its MXFP4 half: WICK
#   5. against it, at the same bytes: two plain mixes of the stock files. The better one is the yardstick
#   6. KLD on wikitext-2 test and on C/C++ code, speed, questions and loops (casgate.py). A pass is published
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"   # kc_plan, kc_opt, kc_download ... (kc_safety_start ran in the pod script)
mkdir -p "$OUT" "$W"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "CASCADE FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-nvidia/Nemotron-Labs-Cascade-3-30B-A3B}; HF_REV=${HF_REV:-69f8b672dd1512d2c3025183798d2276ef400c52}
WORK_REPO=${WORK_REPO:-MouseWurX/Nemotron-Cascade3-30B-WickTrim-work}; REL_REPO=${REL_REPO:-MouseWurX/Nemotron-Labs-Cascade-3-30B-A3B-WickTrim-GGUF}
NAME=${NAME:-Nemotron-Labs-Cascade-3-30B-A3B-WICK-14GB-R-MXFP4.gguf}
BUDGET=${BUDGET:-11933515776}   # 23 expert tensors at MXFP4 (339,247,104 bytes each), 23 at Q2_0 (179,601,408)
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export ENGINE_SHA KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=${KLD_REF_ON_CARD:-1}
JOBS=$(kc_threads)
# seconds, from the Glimmer and head-to-head runs; the rehearsal replaces the two big ones with timings from this pod
kc_plan tools=150 rehearse=300 fetch=700 convert=600 hin=700 round_q2=1800 probe=1200; kc_plan_extra round_mxfp4=900
kc_plan_wrap mix=300 score=1500 publish=240
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
say "Cascade 14.3 GB for 16 GB cards, plan from measured layer costs + learned rounding; brain $HF_MODEL @ $HF_REV"
step tools; kc_begin tools
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$S" || fail "no card"
command -v cmake >/dev/null && command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
python3 -c 'import torch' 2>/dev/null || fail "torch missing (PyTorch image; the converter needs it)"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
pip install -q -c "$W/pip-keep.txt" numpy sentencepiece protobuf safetensors "transformers==5.26.0" accelerate "huggingface-hub>=2.4,<3" hf_transfer hf_xet tiktoken blobfile >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
step "Bob $BOB_SHA, Lamplight $ENGINE_SHA"
fetch() {  # fetch NAME URL SHA: a shallow checkout at $W/NAME
  local d="${W:?}/${1:?}"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "$d"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD
}
fetch bob https://github.com/MouseWurX/Bob.git "$BOB_SHA" || fail "fetch Bob"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$W/bob/app/model-lab/forge/pod; TP=$P/trellis; U=$W/ll; B=$U/build/bin
RB=${ROUND_BATCH:-32}   # experts at a time through the rounding
# the first try spent 31 minutes on downloads and conversion, then the H_in step said it would not fit (Qwen 4). So the real
# pass and the real rounding run first, on random weights of this model's widths (4 layers), on this card
kc_begin rehearse
if [ ! -f "$W/rehearsed" ]; then
  step "rehearsal: does the H_in pass fit this card, and how long will it and the rounding take"
  kc_download "$W/small" python3 "$K/casfetch.py" small "$HF_MODEL" "$HF_REV" "$W/small" > "$OUT/small.txt" 2>&1 || { tail -3 "$OUT/small.txt"; fail "small downloads"; }
  BYTES=$(python3 -c "import json; print(json.load(open('$W/small/model.safetensors.index.json'))['metadata']['total_size'])") || fail "brain size"
  # the time the cap leaves for the two steps the rehearsal times
  MH=$(awk -v l="$(kc_left)" -v n="$(kc_need all)" 'BEGIN { x = (l - 150 - n + 700 + 1800 + 900) / 3600; printf "%.2f", (x > 2.2 ? 2.2 : x < 0.1 ? 0.1 : x) }')
  PYTHONPATH=$U/gguf-py python3 "$TP/hess_rehearse.py" "$W/small/config.json" "$BYTES" "$W/small" "$W/rehearse" --chunks "${HIN_CHUNKS:-256}" --rows "${HIN_ROWS:-8}" \
    --kind Q2_0 --round-batch "$RB" --moe-layers 23 --round-times 1.5 --max-hours "$MH" > "$OUT/rehearse.log" 2>&1; rc=$?
  cp "$W/rehearse/hess.log" "$OUT/rehearse-hess.log" 2>/dev/null
  grep -E "^rehearsal|^REHEARSAL" "$OUT/rehearse.log" | tee -a "$S"
  [ $rc = 0 ] || { tail -12 "$OUT/rehearse.log"; fail "rehearsal (nothing big was downloaded)"; }
  read -r HI RO <<< "$(sed -n 's/^rehearsal: H_in [0-9.]* s a layer, \([0-9.]*\) h for .*, \([0-9.]*\) h for the brain$/\1 \2/p' "$OUT/rehearse.log" | tail -1)"
  [ -n "${RO:-}" ] || fail "the rehearsal gave no times"
  kc_measure hin "$(awk -v h="$HI" 'BEGIN { print h * 3600 + 120 }')"; kc_measure round_q2 "$(awk -v h="$RO" 'BEGIN { print h * 2400 }')"; kc_measure round_mxfp4 "$(awk -v h="$RO" 'BEGIN { print h * 1200 }')"
  rm -rf "${W:?}/rehearse"; sed -n "s/^REHEARSAL OK sweeps //p" "$OUT/rehearse.log" > "$W/rehearsed"
fi
kc_check_fit
kc_begin fetch
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
bash "$TP/ll_parse_special.sh" "$U" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
# the build and the downloads don't get in each other's way, so they run at the same time
( [ -x "$B/llama-bench" ] || { cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$ARCH >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$U/build" -j "$JOBS" --target llama-perplexity llama-bench llama-server >"$OUT/build.log" 2>&1; } ) & BUILD=$!
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$U/gguf-py:${PYTHONPATH:-}
step "downloads: the brain, the first run's drift tables and stock files, wikitext-2"
export HF_HUB_ENABLE_HF_TRANSFER=1
kc_download "$W" python3 "$K/casfetch.py" big "$HF_MODEL" "$HF_REV" "$W/hf" "$WORK_REPO" "$W/tables" "$W/wiki" > "$OUT/download.txt" 2>&1 || { tail -5 "$OUT/download.txt"; fail download; }
tail -1 "$OUT/download.txt" | tee -a "$S"
mkdir -p "$W/files"; for n in STOCK-MXFP4E STOCK-Q2_0E; do kc_have "$W/files/$n.gguf" "$WORK_REPO" "files/$n.gguf" | tee -a "$S"; [ -s "$W/files/$n.gguf" ] || fail "stock file $n"; done
python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
wait "$BUILD" || { tail -20 "$OUT/build.log"; fail build; }
kc_begin convert
step "BF16 GGUF"
REF=$W/ref-bf16.gguf
[ -s "$REF" ] || python3 "$U/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF" > "$OUT/convert.log" 2>&1 || { tail -5 "$OUT/convert.log"; fail convert; }
TE=$W/wiki/wiki-test.txt; CODE=$W/code-test.txt
# H_in's text: half wikitext-2 train, half Bob's source (JavaScript, Python, shell, notes). The code test is Lamplight's C and
# C++, which nothing here reads
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$CODE"
python3 - "$W/wiki/wiki-train.txt" "$W/bob/app" "$W/hin.txt" <<'PY' || fail "text"
import os, sys
wiki = open(sys.argv[1]).read(); code = []
for d, _, fs in os.walk(sys.argv[2]):
    if any(x in d for x in ("node_modules", "/docs/changelog", "/.git")): continue
    for f in sorted(fs):
        if f.endswith((".js", ".mjs", ".py", ".sh", ".md", ".html")):
            t = open(os.path.join(d, f), encoding="utf-8", errors="replace").read()
            if len(t) < 200000: code.append(t)
code = "\n\n".join(code); n = 60000; w = [wiki[i:i + n] for i in range(0, len(wiki), n)]; c = [code[i:i + n] for i in range(0, len(code), n)]
k = min(len(w), len(c), 24)
if k < 12: sys.exit(f"only {k} pieces of each text")
open(sys.argv[3], "w").write("\n\n".join(x for p in zip(w, c) for x in p)); print(f"H_in text: {k} pieces each of wikitext-2 train and Bob's source")
PY
RX='^blk\.[0-9]+\.ffn_(up|down)_exps\.weight$'; HS=$W/hess; F=$W/files; MX=$F/STOCK-MXFP4E.gguf; Q2=$F/STOCK-Q2_0E.gguf
kc_begin hin
if [ ! -f "$W/hess-done" ]; then
  step "H_in of the experts (forward only, the whole text once, layer by layer)"
  rm -rf "${W:?}/hess"; mkdir -p "$HS"
  python3 "$TP/hess_hf.py" --model "$W/hf" --text "$W/hin.txt" --out "$HS" --chunks "${HIN_CHUNKS:-256}" --ctx 2048 --devices 1 --no-out --by-layer "${HIN_ROWS:-8}" \
    --match-gguf "$REF" --only "$RX" > "$OUT/hess.log" 2>&1 || { tail -8 "$OUT/hess.log"; fail "H_in"; }
  [ "$(ls "$HS"/*_exps.weight.pt | wc -l)" = 46 ] || fail "H_in does not hold 46 expert tensors"
  touch "$W/hess-done"; grep "chunks of 2048" "$OUT/hess.log" | tail -1 | tee -a "$S"
fi
rm -rf "${W:?}/hf"; SW=${ROUND_SWEEPS:-$(cat "$W/rehearsed")}
rnd() {  # rnd FILE OUT MATCH LABEL
  [ -s "$2" ] && return 0
  python3 "$TP/iq_round.py" --ref "$REF" --file "$1" --hess "$HS" --out "$2" --match "$3" --sweeps "$SW" --batch "$RB" --report "$OUT/round-$4.json" > "$OUT/round-$4.log" 2>&1 || { tail -8 "$OUT/round-$4.log"; fail "round $4"; }
  tail -1 "$OUT/round-$4.log" | tee -a "$S"
}
mix() { [ -s "$2" ] || python3 "$TP/gguf_mix.py" "$1" "$2" "${@:3}" >> "$OUT/mix.log" 2>&1 || { tail -3 "$OUT/mix.log"; return 1; }; }
kc_begin round_q2; step "round every expert tensor at Q2_0"
rnd "$Q2" "$F/R-Q2_0E.gguf" "$RX" q2
kc_begin probe; step "probe: each expert layer alone at rounded Q2_0, real KLD on wikitext-2 valid"
probe() { KLD_CHUNKS=${PROBE_CHUNKS:-12} KLD_BASE="$W/kld-base-probe.kld" bash "$P/kld_check.sh" "$REF" "$W/wiki/wiki-valid.txt" "$OUT/probe" "$B/llama-perplexity" "$@" >> "$OUT/probe.log" 2>&1 || fail probe; }
probe "FRAME=$MX"
LS=$(cut -f1 "$W"/tables/err-*.tsv | sed -n 's/^blk\.\([0-9]*\)\..*/\1/p' | sort -nu); [ "$(wc -w <<< "$LS")" = 23 ] || fail "the tables do not cover 23 layers"
# spread over the model, so a run short of time still has layers from front to back; plain_correct.py fills in the rest
ORDER=$(awk '{ a[NR] = $1 } END { for (k = 1; k <= 6; k++) for (i = k; i <= NR; i += 6) print a[i] }' <<< "$LS")
for g in $(xargs -n 4 <<< "$ORDER" | tr ' ' ,); do
  [ "$(grep -c '^PROBE-' "$OUT/probe/kld.tsv")" -lt 8 ] || ! kc_wrap_now || { say "probes stopped for time"; break; }
  A=(); PIDS=()
  for l in ${g//,/ }; do
    grep -q "^PROBE-$l	" "$OUT/probe/kld.tsv" && continue
    mix "$MX" "$W/probe-$l.gguf" --take "$F/R-Q2_0E.gguf=^blk\.$l\.ffn_(up|down)_exps\.weight\$" & PIDS+=($!); A+=("PROBE-$l=$W/probe-$l.gguf")
  done
  for p in ${PIDS[@]+"${PIDS[@]}"}; do wait "$p" || fail "mix a probe"; done
  [ ${#A[@]} = 0 ] || probe "${A[@]}"
  rm -f "$W"/probe-*.gguf
done
[ "$(grep -c '^PROBE-' "$OUT/probe/kld.tsv")" -ge 8 ] || fail "too few probes were measured"
sed 's/^/probe: /' "$OUT/probe/kld.tsv" | tee -a "$S"
kc_begin mix; step "plan: $BUDGET bytes of experts"
python3 "$K/castables.py" "$OUT/round-q2.json" "$W/err-gain.tsv" "$W"/tables/err-*.tsv | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail tables
python3 "$TP/plain_correct.py" --err "$W/err-gain.tsv" --kld "$OUT/probe/kld.tsv" --type Q2_0 --out "$W/tables-real" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "correct the tables"
cp "$W/tables-real/err-gain.tsv" "$OUT/gain.tsv"
python3 "$TP/plain_plan.py" --err "$W/tables-real/err-gain.tsv" --budget-bytes "$BUDGET" --out "$OUT/types.txt" --report "$OUT/plan.json" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail plan
[ "$(grep -c '=q2_0$' "$OUT/types.txt")" = 23 ] && [ "$(grep -c '=mxfp4$' "$OUT/types.txt")" = 23 ] || fail "the plan is not 23 tensors at each type"
one() { sed -n "s/=$1\$//p" "$OUT/types.txt" | paste -sd'|'; }   # one regex for the tensors at a type
PQ=$(one q2_0) PM=$(one mxfp4)
step "write the plan, its rounded form and the two plain mixes"
mix "$MX" "$F/PLAN.gguf" --take "$Q2=$PQ" && mix "$MX" "$W/half.gguf" --take "$F/R-Q2_0E.gguf=$PQ" || fail "mix the plan"
EVEN=$(awk 'NR % 2' <<< "$LS" | paste -sd'|'); LAST=$(tail -1 <<< "$LS")   # Q2_0 on 12 of the 23 layers, but the last one's up stays: 23 tensors
mix "$MX" "$F/MIX-UPDOWN.gguf" --take "$Q2=^blk\.[0-9]+\.ffn_down_exps\.weight\$" && mix "$MX" "$F/MIX-LAYERS.gguf" --take "$Q2=^blk\.($EVEN)\.ffn_(up|down)_exps\.weight\$" --take "$MX=^blk\.$LAST\.ffn_up_exps\.weight\$" || fail "mix the yardsticks"
kc_begin round_mxfp4
if [ ! -s "$F/WICK.gguf" ]; then
  # extra work: without it the Q2_0 half is rounded and the MXFP4 half is stock's
  kc_opt round_mxfp4 "$(awk -F'\t' '$1 == "round_mxfp4" { print $2 }' "$KC_STEPS")" python3 "$TP/iq_round.py" --ref "$REF" --file "$W/half.gguf" --hess "$HS" --out "$F/WICK.gguf" --match "$PM" --sweeps "$SW" --batch "$RB" --report "$OUT/round-mxfp4.json" > "$OUT/round-mxfp4.log" 2>&1; rc=$?
  if [ $rc = 75 ]; then rm -f "$F/WICK.gguf.part"; mv -f "$W/half.gguf" "$F/WICK.gguf"; say "WICK: no time to round the MXFP4 half; it keeps stock's rounding there"
  elif [ $rc != 0 ]; then tail -8 "$OUT/round-mxfp4.log"; fail "round mxfp4"; else tail -1 "$OUT/round-mxfp4.log" | tee -a "$S"; fi
fi
rm -f "$W/half.gguf"
python3 - "$F"/{PLAN,WICK,MIX-UPDOWN,MIX-LAYERS}.gguf <<'PY' | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the files are not one size"
import collections, os, sys
import gguf
z = {os.path.getsize(p) for p in sys.argv[1:]}
for p in sys.argv[1:]:
    c = collections.Counter(t.tensor_type.name for t in gguf.GGUFReader(p).tensors); print(os.path.basename(p), os.path.getsize(p), dict(c))
    if (c["Q2_0"], c["MXFP4"]) != (23, 23): sys.exit(f"{p}: not 23 tensors at each type")
if len(z) != 1: sys.exit(f"sizes differ: {z}")
PY
rm -rf "${W:?}/hess"
kc_begin score; step "measure: KLD on wikitext-2 test and code, speed, questions"
ROWS=("WICK=$F/WICK.gguf" "MIX-UPDOWN=$F/MIX-UPDOWN.gguf" "MIX-LAYERS=$F/MIX-LAYERS.gguf" "PLAN=$F/PLAN.gguf" "R-Q2_0E=$F/R-Q2_0E.gguf" "STOCK-MXFP4E=$MX")
KLD_BASE="$W/kld-base-wiki.kld" bash "$P/kld_check.sh" "$REF" "$TE" "$OUT/kld" "$B/llama-perplexity" "${ROWS[@]}" > "$OUT/kld.log" 2>&1 || fail kld
tee -a "$S" < "$OUT/kld/kld.tsv"
KLD_BASE="$W/kld-base-code.kld" bash "$P/kld_check.sh" "$REF" "$CODE" "$OUT/kld-code" "$B/llama-perplexity" "${ROWS[@]}" > "$OUT/kld-code.log" 2>&1 || fail "kld on code"
sed 's/^/code: /' "$OUT/kld-code/kld.tsv" | tee -a "$S"
for nf in "${ROWS[@]}"; do N=${nf%%=*} G=${nf#*=}
  "$B/llama-bench" -m "$G" -p 512 -n 128 -ngl 99 -fa 1 -r 3 -o csv > "$OUT/bench-$N.csv" 2>/dev/null || say "$N: llama-bench failed"
  python3 "$K/casask.py" "$B/llama-server" "$G" "$OUT/complete-$N.txt" "$OUT/ask-$N.json" | sed "s/^/$N: /" | tee -a "$S"
done
step "gate: WICK against the better plain mix"
python3 "$K/casgate.py" "$OUT" "$W" "$TP" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail gate
[ "$(cat "$OUT/pass.txt")" = pass ] || { say "CASCADE DONE: WICK did not pass; nothing published"; exit 0; }
python3 "$K/caspublish.py" "$REL_REPO" "$NAME" "$OUT" "$W" --card-only 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail card
[ "${DRY:-0}" = 1 ] && { say "CASCADE DRY: would publish WICK; nothing uploaded"; exit 0; }
kc_begin publish; step "publish: file and card section in one commit"
python3 "$K/caspublish.py" "$REL_REPO" "$NAME" "$OUT" "$W" 2>"$OUT/upload.log" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { tail -3 "$OUT/upload.log"; fail upload; }
kc_end; say "CASCADE DONE: published WICK"
