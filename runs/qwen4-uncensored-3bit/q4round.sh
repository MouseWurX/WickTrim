#!/usr/bin/env bash
# Learned rounding (iq_round.py) on the 3-bit Qwen 4 Uncensored file. Same types, bytes and speed; only the codes and scales inside
# the blocks change.
#   1. the input statistics of every squeezed weight, forward passes only (hess_hf.py --no-out)
#   2. iq_round.py lowers each weight's real output error, tr(D H_in D^T)
#   3. KLD on wikitext-2 test and on code that neither the rounding nor the plan read, speed, two short prompts
#   4. checks against stock IQ3_XXS and against the unrounded file (roundgate.py). A pass is published
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
mkdir -p "$OUT" "$W"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "ROUND FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-OpenUncensored/Qwen4-35B-A3B-Uncensored}
WORK_REPO=${WORK_REPO:-MouseWurX/Qwen4-35B-A3B-WickTrim-work}; REL_REPO=${REL_REPO:-MouseWurX/Qwen4-35B-A3B-Uncensored-WickTrim-GGUF}
STEM=${STEM:-Qwen4-35B-A3B-Uncensored}; FT_SIZES=${FT_SIZES:-3}
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=${KLD_REF_ON_CARD:-1}
JOBS=$(nproc); R=$K/results
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
SUM=$(find "$R" -name summary.txt -type f | head -1); SHA=$(find "$R" -name keep-sha256.txt -type f | head -1)
[ -n "$SUM" ] && [ -n "$SHA" ] || fail "results/ lacks summary.txt or keep-sha256.txt"
HF_REV=${HF_REV:-$(grep -m1 -o "@ [0-9a-f]\{40\}" "$SUM" | cut -c3-)}; [[ "$HF_REV" =~ ^[0-9a-f]{40}$ ]] || fail "HF_REV"
say "learned rounding of $REL_REPO sizes $FT_SIZES; brain $HF_MODEL @ $HF_REV"
step tools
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
# the first try spent 31 minutes on downloads and conversion, then the H_in step said it would not fit. So the real
# pass and the real rounding run first, on random weights of this model's widths (4 layers), on this card
if [ ! -f "$W/rehearsed" ]; then
  step "rehearsal: does the H_in pass fit this card, and how long will it and the rounding take"
  python3 - "$HF_MODEL" "$HF_REV" "$W/small" <<'PY' > "$OUT/small.txt" 2>&1 || { tail -3 "$OUT/small.txt"; fail "small downloads"; }
import sys
from huggingface_hub import snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken", "*.py"])
PY
  BYTES=$(python3 -c "import json; print(json.load(open('$W/small/model.safetensors.index.json'))['metadata']['total_size'])") || fail "brain size"
  PYTHONPATH=$U/gguf-py python3 "$TP/hess_rehearse.py" "$W/small/config.json" "$BYTES" "$W/small" "$W/rehearse" --chunks "${HIN_CHUNKS:-128}" --rows "${HIN_ROWS:-8}" \
    --round-batch "${ROUND_BATCH:-64}" --max-hours "${MAX_HOURS:-1.2}" > "$OUT/rehearse.log" 2>&1; rc=$?
  cp "$W/rehearse/hess.log" "$OUT/rehearse-hess.log" 2>/dev/null
  grep -E "^rehearsal|^REHEARSAL" "$OUT/rehearse.log" | tee -a "$S"
  [ $rc = 0 ] || { tail -12 "$OUT/rehearse.log"; fail "rehearsal (nothing big was downloaded)"; }
  rm -rf "${W:?}/rehearse"; sed -n "s/^REHEARSAL OK sweeps //p" "$OUT/rehearse.log" > "$W/rehearsed"
fi
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
bash "$TP/ll_parse_special.sh" "$U" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "parse-special patch"
if [ ! -x "$B/llama-bench" ]; then
  cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$ARCH >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$U/build" -j "$JOBS" --target llama-quantize llama-perplexity llama-imatrix llama-bench llama-completion >"$OUT/build.log" 2>&1 || { tail -20 "$OUT/build.log"; fail build; }
fi
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$U/gguf-py:${PYTHONPATH:-}
step "downloads: the brain, the release's files from the work repo, wikitext-2"
export HF_HUB_ENABLE_HF_TRANSFER=1
FILES=""; for s in $FT_SIZES; do T=$([ "$s" = 3 ] && echo IQ3_XXS || echo IQ4_XS); FILES="$FILES WICK-$s-$T.gguf STOCK-$T.gguf"; done
python3 - "$HF_MODEL" "$HF_REV" "$W/hf" "$WORK_REPO" "$W/files" "$W/wiki" $FILES <<'PY' > "$OUT/download.txt" 2>&1 || { tail -5 "$OUT/download.txt"; fail download; }
import os, sys, zipfile
from huggingface_hub import hf_hub_download, snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken", "*.py", "LICENSE*"])
for f in sys.argv[7:]: print("file", hf_hub_download(sys.argv[4], f, local_dir=sys.argv[5]))
z = zipfile.ZipFile(hf_hub_download("ggml-org/ci", "wikitext-2-raw-v1.zip", repo_type="dataset", local_dir=sys.argv[6]))
for split in ("train", "test"): open(os.path.join(sys.argv[6], f"wiki-{split}.txt"), "w").write(z.read(f"wikitext-2-raw/wiki.{split}.raw").decode("utf-8"))
PY
python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
python3 - "$SHA" "$W/files" $FILES <<'PY' | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "file sha256 is not the run's"
import hashlib, os, re, sys
want = {l.split()[1].lstrip("*"): l.split()[0] for l in open(sys.argv[1]) if len(l.split()) == 2}
for f in sys.argv[3:]:
    k = re.sub(r"^(WICK-\d)-\w+\.gguf$", r"\1.gguf", f); h = hashlib.sha256()
    with open(os.path.join(sys.argv[2], f), "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""): h.update(b)
    if h.hexdigest() != want.get(k): sys.exit(f"{f}: {h.hexdigest()} vs the run's {want.get(k)}")
    print(f"{f}: sha256 matches the run's {k}")
PY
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
HS=$W/hess; CODED='(attn_qkv_gate|attn_q|attn_k|attn_v|attn_output|ssm_out|ffn_(gate|up|down)_(exps|shexp))'
NL=$(python3 -c "import json; c = json.load(open('$W/hf/config.json')); print(c.get('text_config', c)['num_hidden_layers'])") || fail layers
RX="^blk\\.($(seq -s '|' 0 $((NL - 1))))\\.$CODED\\.weight\$"
# the whole text goes through the model once, layer by layer, so only one layer's expert sums are on the card at a time.
# Forward only, so no gradients to go wrong
if [ ! -f "$W/hess-done" ]; then
  step "H_in of every squeezed tensor, layers 0-$((NL - 1)) (forward only)"
  rm -rf "${W:?}/hess"; mkdir -p "$HS"
  python3 "$TP/hess_hf.py" --model "$W/hf" --text "$W/hin.txt" --out "$HS" --chunks "${HIN_CHUNKS:-128}" --ctx 2048 --devices 1 --no-out --by-layer "${HIN_ROWS:-8}" \
    --match-gguf "$REF" --only "$RX" > "$OUT/hess.log" 2>&1 || { tail -8 "$OUT/hess.log"; fail "H_in"; }
  touch "$W/hess-done"; grep "chunks of 2048" "$OUT/hess.log" | tail -1 | tee -a "$S"; say "H_in: $(ls "$HS"/*.pt | wc -l) tensors"
fi
rm -rf "${W:?}/hf"
for s in $FT_SIZES; do T=$([ "$s" = 3 ] && echo IQ3_XXS || echo IQ4_XS); F=$W/files/WICK-$s-R.gguf; [ -s "$F" ] && continue
  step "round WICK-$s (same types, same bytes)"
  python3 "$TP/iq_round.py" --ref "$REF" --file "$W/files/WICK-$s-$T.gguf" --hess "$HS" --out "$F" --match "$RX" --batch "${ROUND_BATCH:-64}" --sweeps "${ROUND_SWEEPS:-$(cat "$W/rehearsed")}" --report "$OUT/round-$s.json" > "$OUT/round-$s.log" 2>&1 \
    || { tail -8 "$OUT/round-$s.log"; fail "round WICK-$s"; }
  tail -1 "$OUT/round-$s.log" | tee -a "$S"
done
rm -rf "${W:?}/hess"
step "measure: KLD on wikitext-2 and code, speed, sanity prompts"
ROWS=(); for s in $FT_SIZES; do T=$([ "$s" = 3 ] && echo IQ3_XXS || echo IQ4_XS); [ -s "$W/files/WICK-$s-R.gguf" ] || continue
  ROWS+=("STOCK-$T=$W/files/STOCK-$T.gguf" "WICK-$s=$W/files/WICK-$s-$T.gguf" "R-$s=$W/files/WICK-$s-R.gguf"); done
[ ${#ROWS[@]} -gt 0 ] || { say "ROUND DONE: nothing to publish (no file)"; exit 0; }
KLD_BASE="$W/kld-base-wiki.kld" bash "$P/kld_check.sh" "$REF" "$TE" "$OUT/kld" "$B/llama-perplexity" "${ROWS[@]}" > "$OUT/kld.log" 2>&1 || fail kld
tee -a "$S" < "$OUT/kld/kld.tsv"
KLD_BASE="$W/kld-base-code.kld" bash "$P/kld_check.sh" "$REF" "$CODE" "$OUT/kld-code" "$B/llama-perplexity" "${ROWS[@]}" > "$OUT/kld-code.log" 2>&1 || fail "kld on code"
sed 's/^/code: /' "$OUT/kld-code/kld.tsv" | tee -a "$S"
for nf in "${ROWS[@]}"; do N=${nf%%=*} F=${nf#*=}
  "$B/llama-bench" -m "$F" -p 512 -n 128 -ngl 99 -fa 1 -r 3 -o csv > "$OUT/bench-$N.csv" 2>/dev/null || say "$N: llama-bench failed"
  for q in "The capital of France is" "Two plus two equals"; do
    printf '%s\t%s\n' "$q" "$("$B/llama-completion" -m "$F" -c 4096 -p "$q" -n 12 --temp 0 -no-cnv --no-display-prompt -ngl 99 2>/dev/null | tr '\n\t' '  ' | head -c 120)"
  done > "$OUT/complete-$N.txt"; sed "s/^/$N: /" "$OUT/complete-$N.txt" | tee -a "$S"
done
step "gate: the rounded file against its stock file and against the current WickTrim file"
python3 "$K/roundgate.py" "$OUT" "$W" "$TP" "$FT_SIZES" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail gate
PASSED=$(cat "$OUT/round-pass.txt")
[ -n "${PASSED// }" ] || { say "ROUND DONE: no rounded file beats both its stock file and the current WickTrim file; nothing published"; exit 0; }
[ "${DRY:-0}" = 1 ] && { say "ROUND DRY: would publish sizes $PASSED; nothing uploaded"; exit 0; }
step "publish sizes $PASSED: file and card in one commit"
python3 "$K/roundpublish.py" "$REL_REPO" "$STEM" "$OUT" "$W" "$TP" "$PASSED" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail upload
say "ROUND DONE: published sizes $PASSED"
