#!/usr/bin/env bash
# The small matrices that join Qwen 4's layers are squeezed to the file's main type by stock files, and were by ours: it cost our
# 3-bit file a third of its drift. Here all four files get them at 8 bits or more (joinparts.py), 0.15 to 0.27 GB a file. The
# planned weights and their learned rounding are copied byte for byte: nothing is rounded again.
#   STAGE=score    for each size, on one card, with the same texts, reference and engine:
#                  OLD the file as it was, NEW the same with the new joining matrices, and stock's speed
#                  extras: SJ, stock with the same joining matrices, so the comparison is fair; NEWE, 8-bit word embeddings too
#   STAGE=publish  builds the files again, checks each is byte for byte the one that was measured, and publishes them
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
mkdir -p "$OUT" "$W/files" "$W/new"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "QWEN4 JOIN FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-Qwen/Qwen4-35B-A3B}; HF_REV=${HF_REV:-c93e56b88723044caa5fb44d752795e41f7a0cc8}
PAGE=${PAGE:-MouseWurX/Qwen4-35B-A3B-WickTrim-GGUF}; WORK_REPO=${WORK_REPO:-MouseWurX/Qwen4-35B-A3B-WickTrim-work}; FOLDER=${FOLDER:-joining}
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=1 HF_HUB_ENABLE_HF_TRANSFER=1
F=$W/files; REF=$W/ref-bf16.gguf; PARTS=$W/parts.gguf; SIZES=${SIZES:-3 4 4K 5}
type_of() { case $1 in 3) echo IQ3_XXS;; 4) echo IQ4_XS;; 4K) echo Q4_K_M;; 5) echo Q5_K_M;; *) return 1;; esac; }
name_of() { local t; t=$(type_of "$1") || return 1; echo "Qwen4-35B-A3B-WICK-${1:0:1}-R-$t.gguf"; }
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
# the layers that run (0 to 39); the draft layer after them (MTP) keeps what it has
JOIN='^(blk\.([0-9]|[1-3][0-9])\.(hc_(attn|ffn)_(down|up|inject|down_inject)|ple_key|ple_value|ssm_beta_alpha)|output_hc_(up|down))\.weight$'; EMB='^token_embd\.weight$'
get() { local d=$1; kc_download "$d" python3 "$K/regfetch.py" "$2" "$d" "${@:3}" >> "$OUT/download-$2.txt" 2>&1 || { tail -4 "$OUT/download-$2.txt"; return 1; }; }
fetch() {  # fetch NAME URL SHA: a shallow checkout at $W/NAME
  local d="${W:?}/${1:?}"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD
}
mix() { python3 "$TP/gguf_mix.py" "$1" "$2" --take "$PARTS=$3" > "$OUT/mix-$(basename "$2").log" 2>&1 || { tail -3 "$OUT/mix-$(basename "$2").log"; return 1; }; }  # mix BASE OUT REGEX
NS=$(wc -w <<< "$SIZES")
case "${STAGE:-}" in
  score) kc_plan tools=560 fetch=750 convert=700 base=420; for s in $SIZES; do type_of "$s" >/dev/null || fail "SIZES: $s"; kc_plan "core$s=450"; done; kc_plan speed=$((NS * 150))
    for s in $SIZES; do kc_plan_extra "sj$s=260"; done; for s in $SIZES; do case $s in 4K|5) kc_plan_extra "newe$s=300";; esac; done; kc_plan_wrap report=60;;
  publish) [ -n "${PUBLISH:-}" ] || fail 'PUBLISH: the sizes to publish, such as "3 4 4K 5"'; for s in $PUBLISH; do type_of "$s" >/dev/null || fail "PUBLISH: $s"; done
    kc_plan tools=120 build=$(( $(wc -w <<< "$PUBLISH") * 700 )); kc_plan_wrap publish=900;;
  *) fail "STAGE is score or publish";;
esac
say "Qwen 4 joining matrices, stage $STAGE: $PAGE"

if [ "$STAGE" = publish ]; then
  step tools; kc_begin tools
  command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq git >"$OUT/apt.log" 2>&1; } || fail git
  pip install -q numpy gguf "huggingface-hub>=2.4,<3" hf_transfer hf_xet >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
  fetch bob https://github.com/MouseWurX/Bob.git "$BOB_SHA" || fail "fetch Bob"; TP=$W/bob/app/model-lab/forge/pod/trellis
  for f in result.json parts.gguf; do kc_have "$W/$f" "$WORK_REPO" "$FOLDER/$f" || fail "no $f in $WORK_REPO/$FOLDER (the score stage saves it)"; done
  python3 "$K/joinpublish.py" "$PAGE" "$W/result.json" "$W/new" "$PUBLISH" --dry 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "publish check (nothing was changed)"
  kc_begin build
  for s in $PUBLISH; do n=$(name_of "$s"); step "build $n"
    read -r how old new rev < <(python3 -c "import json,sys; r = json.load(open('$W/result.json')); f = r['files']['$s']; print(f['pick'], f['old_sha256'], f['new_sha256'], r['page_rev'])") || fail "result.json"
    get "$W/old" file "$PAGE" "$n" "$rev" || fail "download $n"
    [ "$(sha256sum "$W/old/$n" | cut -d' ' -f1)" = "$old" ] || fail "$n is not the file that was measured"
    rx=$JOIN; [ "$how" = NEW ] || rx="$JOIN|$EMB"
    mix "$W/old/$n" "$W/new/$n" "$rx" || fail "build $n"; rm -f "${W:?}/old/$n"
    [ "$(sha256sum "$W/new/$n" | cut -d' ' -f1)" = "$new" ] || fail "$n came out different from the file that was measured"; say "$n is byte for byte the file that was measured"
  done
  kc_begin publish
  [ "${DRY:-0}" = 1 ] && { kc_end; say "QWEN4 JOIN DRY: files built, page not touched"; exit 0; }
  python3 "$K/joinpublish.py" "$PAGE" "$W/result.json" "$W/new" "$PUBLISH" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail publish
  cp "$W/new/README-final.md" "$OUT/"; kc_end; say "QWEN4 JOIN DONE: published on $PAGE"; exit 0
fi

step tools; kc_begin tools; JOBS=$(kc_threads)
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-78000}" ] || fail "the card is under 80 GB"
[ "$(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9)" -ge "${MIN_GB:-540}" ] || fail "under 540 GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
python3 -c 'import torch; assert torch.cuda.is_available()' || [ "${NO_CUDA_OK:-0}" = 1 ] || fail "torch does not see the card"
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
pip install -q -c "$W/pip-keep.txt" numpy sentencepiece protobuf safetensors "transformers==5.26.0" accelerate "huggingface-hub>=2.4,<3" hf_transfer hf_xet tiktoken blobfile >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
step "Bob $BOB_SHA, Lamplight $ENGINE_SHA"
fetch bob https://github.com/MouseWurX/Bob.git "$BOB_SHA" || fail "fetch Bob"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$W/bob/app/model-lab/forge/pod; TP=$P/trellis; U=$W/ll; B=$U/build/bin
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$U/gguf-py:${PYTHONPATH:-}
bash "$TP/ll_parse_special.sh" "$U" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
build() {
  [ -f "$W/built" ] && return 0
  cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$U/build" -j "$JOBS" --target llama-perplexity llama-bench llama-completion >"$OUT/build.log" 2>&1 && touch "$W/built"
}
build || { tail -20 "$OUT/build.log"; fail build; }
kc_check_fit
# the page as it is now, and that every file this run wants is there, before anything big
python3 "$K/joinpublish.py" "$PAGE" "$OUT/page.json" "$WORK_REPO" "$SIZES" --look 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the page or the stock files"
REV=$(python3 -c "import json; print(json.load(open('$OUT/page.json'))['page_rev'])") || fail page.json

step downloads; kc_begin fetch
get "$W/wiki" wiki || fail "download wikitext-2"
[ -s "$REF" ] || get "$W/hf" brain "$HF_MODEL" "$HF_REV" || fail "download the brain"
# our files and stock's come while the card is busy with the reference
( for s in $SIZES; do n=$(name_of "$s"); t=STOCK-$(type_of "$s")
    get "$W/old" file "$PAGE" "$n" "$REV" && mv -f "$W/old/$n" "$F/OLD-$s.gguf" && get "$W/stock" file "$WORK_REPO" "regular/$t.gguf" && mv -f "$W/stock/regular/$t.gguf" "$F/STOCK-$s.gguf" || { touch "$W/get-failed"; exit 1; }
  done ) & GET=$!
wait_file() { while [ ! -s "$F/$1.gguf" ]; do [ ! -e "$W/get-failed" ] && kill -0 "$GET" 2>/dev/null || { [ -s "$F/$1.gguf" ] && return 0; return 1; }; sleep 5; done; }
step "BF16 GGUF, the reference"; kc_begin convert
if [ ! -s "$REF" ]; then
  python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
  { python3 "$U/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF.part" > "$OUT/convert.log" 2>&1 && mv -f "$REF.part" "$REF"; } || { tail -5 "$OUT/convert.log"; fail convert; }
fi
rm -rf "${W:?}/hf"
python3 "$K/joinparts.py" "$REF" "$PARTS" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the new parts"
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
kld() { KLD_BASE="$W/base-$2.kld" bash "$P/kld_check.sh" "$REF" "$1" "$OUT/$2" "$B/llama-perplexity" "${@:3}" >> "$OUT/$2.log" 2>&1; }
bench() { "$B/llama-bench" -m "$F/$1.gguf" -p 512 -n 128 -ngl 99 -fa 1 -r 5 -o csv > "$OUT/bench-$1.csv" 2>"$OUT/bench-$1.err" || { rm -f "$OUT/bench-$1.csv"; say "$1: llama-bench failed"; return 1; }; }
score() {  # score NAME: both texts
  local N=$1 t; kld "$W/wiki/wiki-test.txt" kld "$N=$F/$N.gguf" && kld "$W/code.txt" kld-code "$N=$F/$N.gguf"
  for t in kld kld-code; do grep -q "^$N	" "$OUT/$t/kld.tsv" || { say "$N: no score ($t.log)"; tail -3 "$OUT/$t/kld-$N.log" 2>/dev/null; return 1; }
    grep "^$N	" "$OUT/$t/kld.tsv" | sed "s/^/$([ $t = kld ] && echo wiki || echo code): /" | tee -a "$S"; done
}
ask() { local q; for q in "The capital of France is" "Two plus two equals"; do
  printf '%s\t%s\n' "$q" "$("$B/llama-completion" -m "$F/$1.gguf" -c 4096 -p "$q" -n 12 --temp 0 -no-cnv --no-display-prompt -ngl 99 2>/dev/null | tr '\n\t' '  ' | head -c 120)"; done > "$OUT/complete-$1.txt"; sed "s/^/$1: /" "$OUT/complete-$1.txt" | tee -a "$S"; }
sha() { ( sha256sum "$F/$1.gguf" | cut -d' ' -f1 > "$OUT/sha-$1.txt.part" && mv -f "$OUT/sha-$1.txt.part" "$OUT/sha-$1.txt" ) & }
step "the reference's odds on both texts"; kc_begin base
kld "$W/wiki/wiki-test.txt" kld && kld "$W/code.txt" kld-code || { tail -5 "$OUT/kld/base.log"; fail "the reference in Lamplight"; }
report() { python3 "$K/joinreport.py" "$OUT" "$F" "$K/stock.tsv" "$SIZES"; }
for s in $SIZES; do
  kc_begin "core$s"; step "size $s: the file on the page, and with the new joining matrices"
  wait_file "OLD-$s" || fail "download $(name_of "$s")"
  mix "$F/OLD-$s.gguf" "$F/NEW-$s.gguf" "$JOIN" || fail "mix size $s"; sha "OLD-$s"; A=$!; sha "NEW-$s"; wait "$A" "$!"  # not while the card is timed
  score "NEW-$s" || fail "score NEW-$s"; score "OLD-$s" || fail "score OLD-$s"; ask "NEW-$s"
done
kc_begin speed; step "write speed: every size, new, old and stock, one after the other, with nothing else running"
wait "$GET" || fail "download the stock files"
for s in $SIZES; do for n in STOCK NEW OLD; do bench "$n-$s" || fail "speed of $n-$s"; done; done
report > "$OUT/report-core.txt" 2>&1 || { tail -3 "$OUT/report-core.txt"; fail report; }
for s in $SIZES; do
  sj() { mix "$F/STOCK-$s.gguf" "$F/SJ-$s.gguf" "$JOIN" && score "SJ-$s" && bench "SJ-$s"; local rc=$?; rm -f "${F:?}/SJ-$s.gguf"; return $rc; }
  kc_begin "sj$s"; step "stock size $s with the same joining matrices, if it fits"; kc_opt "sj$s" 260 sj || say "SJ-$s was not scored"
  rm -f "${F:?}/SJ-$s.gguf" "${F:?}/STOCK-$s.gguf"
done
for s in $SIZES; do case $s in 4K|5) ;; *) continue;; esac
  newe() { mix "$F/NEW-$s.gguf" "$F/NEWE-$s.gguf" "$EMB" && { sha "NEWE-$s"; wait $!; score "NEWE-$s" && bench "NEWE-$s" && ask "NEWE-$s"; }; }
  kc_begin "newe$s"; step "size $s with 8-bit word embeddings too, if it fits"; kc_opt "newe$s" 300 newe || say "NEWE-$s was not scored"
done
kc_begin report; step report
report | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail report
if [ "${DRY:-0}" != 1 ]; then
  python3 "$K/put.py" "$WORK_REPO" "$FOLDER" "$PARTS" "$OUT/result.json" 2>"$OUT/put.err" | tee -a "$S"
  [ "${PIPESTATUS[0]}" = 0 ] || { tail -3 "$OUT/put.err"; fail "save the parts in the work repo"; }
fi
kc_end; say "QWEN4 JOIN SCORED: the page is as it was. This pod can go. Publishing is STAGE=publish"
