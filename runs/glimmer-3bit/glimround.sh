#!/usr/bin/env bash
# The 3-bit Glimmer file.
#   1. the price tables of the first run (../prices), put on the scale of the six layers measured for real (plain_correct.py)
#   2. plain_plan.py: one type a weight at stock IQ3_XXS's exact bytes; llama-quantize writes the file (PLAN-3)
#   3. learned rounding on top (iq_round.py): R-3, the same types, bytes and speed
#   4. KLD on wikitext-2 test and on C/C++ code, speed and two short prompts, for stock, PLAN-3 and R-3
#   5. the checks against stock (glimgate.py); the code KLD must beat stock's too. A pass is published
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
mkdir -p "$OUT" "$W"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "GLIMMER FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-meta-models/Muse-Glimmer-1.5-30B}; HF_REV=${HF_REV:-4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa}
WORK_REPO=${WORK_REPO:-MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-work}; REL_REPO=${REL_REPO:-MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-GGUF}
STEM=${STEM:-Muse-Glimmer-1.5-30B}; BUDGET=${BUDGET:-9621221376}   # stock IQ3_XXS's bytes on the 416 planned tensors (first run)
EMB_TYPE=${EMB_TYPE:-q4_k}; HEAD_TYPE=${HEAD_TYPE:-q6_k}   # as in the stock file
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
export ENGINE_SHA KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=${KLD_REF_ON_CARD:-1}
JOBS=$(nproc)
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
[ -s "$K/probe-kld.tsv" ] || fail "probe-kld.tsv is missing from the kit"
say "Glimmer 3-bit, plan from measured layer costs + learned rounding; brain $HF_MODEL @ $HF_REV"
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
# the first try spent 31 minutes on downloads and conversion, then the H_in step said it would not fit (Qwen 4). So the real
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
    --max-hours "${MAX_HOURS:-2.0}" > "$OUT/rehearse.log" 2>&1; rc=$?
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
step "downloads: the brain, the first run's drift tables and stock file, wikitext-2"
export HF_HUB_ENABLE_HF_TRANSFER=1
python3 - "$HF_MODEL" "$HF_REV" "$W/hf" "$WORK_REPO" "$W/files" "$W/tables" "$W/wiki" <<'PY' > "$OUT/download.txt" 2>&1 || { tail -5 "$OUT/download.txt"; fail download; }
import hashlib, os, shutil, sys, zipfile
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
model, rev, hf, work, files, tables, wiki = sys.argv[1:8]
snapshot_download(model, revision=rev, local_dir=hf, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "*.tiktoken", "*.py", "LICENSE*"])
os.makedirs(tables, exist_ok=True); os.makedirs(files, exist_ok=True)
sha = lambda p: (lambda h, f: ([h.update(b) for b in iter(lambda: f.read(1 << 24), b"")], h.hexdigest())[1])(hashlib.sha256(), open(p, "rb"))
for s in HfApi().model_info(work).siblings:
    f = s.rfilename
    if (f.startswith("files/err-") and f.endswith(".tsv")) or f == "files/STOCK-IQ3_XXS.gguf":
        p = hf_hub_download(work, f, local_dir=wiki + "-t"); want = open(hf_hub_download(work, f + ".sha256", local_dir=wiki + "-t")).read().split()[0]
        if sha(p) != want: sys.exit(f"{f}: sha256 is not the first run's")
        shutil.move(p, os.path.join(files if f.endswith(".gguf") else tables, os.path.basename(f)))
z = zipfile.ZipFile(hf_hub_download("ggml-org/ci", "wikitext-2-raw-v1.zip", repo_type="dataset", local_dir=wiki))
for split in ("train", "test"): open(os.path.join(wiki, f"wiki-{split}.txt"), "w").write(z.read(f"wikitext-2-raw/wiki.{split}.raw").decode("utf-8"))
print("tables", len(os.listdir(tables)), "stock file sha256 matches the first run's")
PY
tail -1 "$OUT/download.txt" | tee -a "$S"; [ -s "$W/files/STOCK-IQ3_XXS.gguf" ] || fail "stock file"
python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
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
RX='^blk\.[0-9]+\.(attn_(gate|k|output|q|v)|ffn_(down|gate|up))\.weight$'; HS=$W/hess
step "plan: the first run's tables on the scale of the measured layers, $BUDGET bytes"
python3 "$TP/plain_correct.py" --err "$W"/tables/err-*.tsv --kld "$K/probe-kld.tsv" --out "$W/tables-real" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "correct the tables"
ER=(); for f in "$W"/tables-real/err-*.tsv; do ER+=(--err "$f"); done
python3 "$TP/plain_plan.py" "${ER[@]}" --budget-bytes "$BUDGET" --out "$OUT/types-3.txt" --report "$OUT/plan-3.json" 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail plan
[ "$(wc -l < "$OUT/types-3.txt")" = 416 ] || fail "the plan does not hold 416 tensors"
IM=$W/imatrix.gguf
[ -s "$IM" ] || "$B/llama-imatrix" -m "$REF" -f "$W/hin.txt" -c 2048 --chunks 64 -ngl 99 -o "$IM" > "$OUT/imatrix.log" 2>&1 || { tail -5 "$OUT/imatrix.log"; fail imatrix; }
PLAN=$W/files/PLAN-3.gguf
[ -s "$PLAN" ] || { "$B/llama-quantize" --imatrix "$IM" --tensor-type-file "$OUT/types-3.txt" --token-embedding-type "$EMB_TYPE" --output-tensor-type "$HEAD_TYPE" "$REF" "$PLAN.part" IQ3_XXS "$JOBS" > "$OUT/quant-3.log" 2>&1 && mv "$PLAN.part" "$PLAN"; } || { tail -5 "$OUT/quant-3.log"; fail "write PLAN-3"; }
python3 - "$PLAN" "$W/files/STOCK-IQ3_XXS.gguf" "$OUT/types-3.txt" <<'PY' | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "PLAN-3 is not what was planned"
import os, re, sys
import gguf
p, s = ({t.name: t for t in gguf.GGUFReader(f).tensors} for f in sys.argv[1:3])
want = {l.split("=")[0].strip("^$").replace("\\.", ".").replace("\\", ""): l.strip().split("=")[1].lower() for l in open(sys.argv[3]) if "=" in l}
norm = lambda t: re.sub(r"^(q\d_k)_[sml]$", r"\1", t.lower())
bad = [n for n, t in want.items() if n not in p or norm(p[n].tensor_type.name) != norm(t)] + [n for n in s if n not in want and (n not in p or p[n].tensor_type != s[n].tensor_type)]
a, b = os.path.getsize(sys.argv[1]), os.path.getsize(sys.argv[2])
if bad or len(want) != 416: sys.exit(f"{len(bad)} tensors at another type than asked, e.g. {bad[:3]} ({len(want)} planned)")
if a > b * 1.001: sys.exit(f"{a} bytes, over stock's {b}")
print(f"PLAN-3: {a} bytes, stock IQ3_XXS {b}; every tensor at its planned type")
PY
# the whole text goes through the model once, layer by layer, so only one layer's expert sums are on the card at a time.
# Forward only, so no gradients to go wrong
if [ ! -f "$W/hess-done" ]; then
  step "H_in of every planned tensor (forward only)"
  rm -rf "${W:?}/hess"; mkdir -p "$HS"
  python3 "$TP/hess_hf.py" --model "$W/hf" --text "$W/hin.txt" --out "$HS" --chunks "${HIN_CHUNKS:-128}" --ctx 2048 --devices 1 --no-out --by-layer "${HIN_ROWS:-8}" \
    --match-gguf "$REF" --only "$RX" > "$OUT/hess.log" 2>&1 || { tail -8 "$OUT/hess.log"; fail "H_in"; }
  touch "$W/hess-done"; grep "chunks of 2048" "$OUT/hess.log" | tail -1 | tee -a "$S"; say "H_in: $(ls "$HS"/*.pt | wc -l) tensors"
fi
rm -rf "${W:?}/hf"
RF=$W/files/R-3.gguf
if [ ! -s "$RF" ]; then
  step "round (same types, same bytes)"
  python3 "$TP/iq_round.py" --ref "$REF" --file "$PLAN" --hess "$HS" --out "$RF" --match "$RX" --sweeps "${ROUND_SWEEPS:-$(cat "$W/rehearsed")}" --report "$OUT/round-3.json" > "$OUT/round-3.log" 2>&1 \
    || { tail -8 "$OUT/round-3.log"; fail "round"; }
  tail -1 "$OUT/round-3.log" | tee -a "$S"
fi
rm -rf "${W:?}/hess"
step "measure: KLD on wikitext-2 and code, speed, sanity prompts"
ROWS=("STOCK-IQ3_XXS=$W/files/STOCK-IQ3_XXS.gguf" "PLAN-3=$PLAN" "R-3=$RF")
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
step "gate: R-3, and the plan alone, against stock IQ3_XXS"
python3 "$K/glimgate.py" "$OUT" "$W" "$TP" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail gate
[ "$(cat "$OUT/pass.txt")" = pass ] || { say "GLIMMER DONE: R-3 does not beat stock IQ3_XXS; nothing published"; exit 0; }
python3 "$K/glimpublish.py" "$REL_REPO" "$STEM" "$OUT" "$W" "$TP" "$K/card.md" --card-only 2>&1 | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail card
[ "${DRY:-0}" = 1 ] && { say "GLIMMER DRY: would publish R-3; nothing uploaded"; exit 0; }
step "publish: file and card in one commit"
python3 "$K/glimpublish.py" "$REL_REPO" "$STEM" "$OUT" "$W" "$TP" "$K/card.md" 2>"$OUT/upload.log" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || { tail -3 "$OUT/upload.log"; fail upload; }
say "GLIMMER DONE: published R-3"
