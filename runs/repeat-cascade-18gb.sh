#!/usr/bin/env bash
# Make our 18.0 GB Cascade file again from public parts, and score it beside a stock file of the same size.
#
#   bash runs/repeat-cascade-18gb.sh WORK_DIR
#
# It is the simplest of our files to repeat: every expert is stored as MXFP4 and everything else as Q8_0, so there is no plan and
# nothing private in it. The only difference from the stock file is the learned rounding. ./cascade-18-23gb/cassize.sh is the script
# that made the published one; this does the same steps with the same settings, without the rental, upload and speed parts.
#
# Needs: Linux, one NVIDIA card with 80 GB (we used an A100), the CUDA compiler (nvcc), cmake, git, Python 3.11 or newer with
# PyTorch for CUDA, 128 GB of memory, 400 GB of disk. About an hour and a half on that card, by our estimate. Nothing is uploaded and no account is needed.
# If it stops, run it again: finished steps are kept.
#
# docs/reproduce.md has the scores to expect and what may differ.
set -euo pipefail
W=$(realpath -m "${1:?usage: repeat-cascade-18gb.sh WORK_DIR}")
HERE=$(cd "$(dirname "$0")" && pwd)
S=$HERE/../src/wicktrim/scripts

# everything is pinned to what the published file was made with
MODEL=nvidia/Nemotron-Labs-Cascade-3-30B-A3B
MODEL_REV=69f8b672dd1512d2c3025183798d2276ef400c52
ENGINE=57d81b408243b808358ccfc7cb0db289322abdc4  # github.com/MouseWurX/lamplight, our llama.cpp
BOB=2e7aca3b2f95c60098d73b50f1986bff7f8f3cbd     # github.com/MouseWurX/Bob: its source is half of the rounding text
TEXT_SHA=5897cc165570ec960fcfcdfc21a7053f1a04a80e227625701bfe912881d8a23c
TYPE=MXFP4
EXPERTS='^blk\.[0-9]+\.ffn_(up|down)_exps\.weight$'

mkdir -p "$W/logs"
step() { echo "$(date +%H:%M:%S)  $*"; }
# run NAME COMMAND...: the output goes to logs/NAME.log; its last lines are shown if the command fails
run() {
  local log=$W/logs/$1.log
  "${@:2}" > "$log" 2>&1 || { tail -15 "$log"; echo "stopped at: $1 (all of it: $log)"; exit 1; }
}
checkout() { # checkout DIR URL COMMIT
  [ "$(git -C "$1" rev-parse HEAD 2>/dev/null)" = "$3" ] && return
  rm -rf "$1"
  git init -q "$1" && git -C "$1" remote add origin "$2" && git -C "$1" fetch -q --depth 1 origin "$3" && git -C "$1" checkout -q FETCH_HEAD
}

step "Python packages"
run pip python3 -m pip install numpy sentencepiece protobuf safetensors "transformers==5.26.0" accelerate "huggingface-hub>=2.4,<3" tiktoken

step "the engine, built for this card"
U=$W/engine
B=$U/build/bin
if [ ! -f "$U/built" ]; then
  checkout "$U" https://github.com/MouseWurX/lamplight.git "$ENGINE"
  run markers bash "$S/ll_parse_special.sh" "$U"
  run cmake cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
  run build cmake --build "$U/build" -j "$(nproc)" --target llama-quantize llama-imatrix llama-perplexity llama-completion
  touch "$U/built"
fi
export PYTHONPATH=$U/gguf-py LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-}

step "the model and the texts"
[ -f "$W/fetched" ] || {
  run model python3 "$HERE/shared/regfetch.py" brain "$W/model" "$MODEL" "$MODEL_REV"
  run model-check python3 "$S/hf_verify.py" "$MODEL" "$MODEL_REV" "$W/model"
  run wikitext python3 "$HERE/shared/regfetch.py" wiki "$W/wiki"
  touch "$W/fetched"
}
checkout "$W/bob" https://github.com/MouseWurX/Bob.git "$BOB"
run text python3 "$HERE/shared/regtext.py" "$W/wiki/wiki-train.txt" "$W/bob/app" "$W/text.txt"
echo "$TEXT_SHA  $W/text.txt" | sha256sum --check --quiet || { echo "the rounding text is not the one we used"; exit 1; }

step "the full model as a BF16 GGUF: the reference for everything below"
REF=$W/ref-bf16.gguf
[ -s "$REF" ] || { run convert python3 "$U/convert_hf_to_gguf.py" "$W/model" --outtype bf16 --outfile "$REF.part"; mv "$REF.part" "$REF"; }

step "the importance matrix, and the stock file"
IM=$W/imatrix.gguf
[ -s "$IM" ] || { run imatrix "$B/llama-imatrix" --parse-special -m "$REF" -f "$W/text.txt" -c 2048 --chunks 64 -ngl 99 -o "$IM.part" --output-format gguf; mv "$IM.part" "$IM"; }
STOCK=$W/stock-18gb-$TYPE.gguf
[ -s "$STOCK" ] || { run quantize "$B/llama-quantize" --imatrix "$IM" --tensor-type "ffn_(up|down)_exps=${TYPE,,}" "$REF" "$STOCK.part" Q8_0 "$(nproc)"; mv "$STOCK.part" "$STOCK"; }

step "what goes into each expert (H_in), 256 pieces of 2048 words"
[ -f "$W/stats-done" ] || {
  run stats python3 "$S/hess_hf.py" --model "$W/model" --text "$W/text.txt" --out "$W/stats" --chunks 256 --ctx 2048 --devices 1 --no-out --by-layer 8 --match-gguf "$REF" --only "$EXPERTS"
  touch "$W/stats-done"
}

step "learned rounding: the same types and bytes, better codes (the long step)"
OURS=$W/ours-18gb-$TYPE.gguf
[ -s "$OURS" ] || run round python3 "$S/iq_round.py" --ref "$REF" --file "$STOCK" --hess "$W/stats" --out "$OURS" --match "$EXPERTS" --sweeps 4 --batch 32 --report "$W/rounding.json"
tail -1 "$W/logs/round.log" 2>/dev/null || true

step "scores on text none of the steps above has read"
cat "$U"/common/*.cpp "$U"/ggml/src/*.c > "$W/code.txt"
export KLD_CHUNKS=32 KLD_CTX=2048 KLD_REF_ON_CARD=1
KLD_BASE=$W/ref-wiki.kld run score-wiki bash "$S/kld_check.sh" "$REF" "$W/wiki/wiki-test.txt" "$W/scores/wiki" "$B/llama-perplexity" "ours=$OURS" "stock=$STOCK"
KLD_BASE=$W/ref-code.kld run score-code bash "$S/kld_check.sh" "$REF" "$W/code.txt" "$W/scores/code" "$B/llama-perplexity" "ours=$OURS" "stock=$STOCK"
echo
echo "KL divergence from the full model, lower is better       here                 our run"
python3 - "$W/scores" "$HERE/scores/cascade-18-23gb" <<'PY'
import sys

here, then = sys.argv[1:]
rows = lambda path: {f[0]: f for f in (line.split("\t") for line in open(path)) if f[0][0] != "#"}
for text in ("wiki", "code"):
    a, b = rows(f"{here}/{text}/kld.tsv"), rows(f"{then}-{text}.tsv")
    for name, old in (("ours", "R-18"), ("stock", "STOCK-18")):
        (x, dx), (y, dy) = ([float(v) for v in t[n][1:3]] for t, n in ((a, name), (b, old)))
        near = "same within the error" if abs(x - y) <= dx + dy else "DIFFERENT"
        print(f"  {text}  {name:6} {x:.4f} +- {dx:.4f}    {y:.4f} +- {dy:.4f}    {near}")
PY
ls -l "$OURS" "$STOCK" | awk '{print "  " $5 " bytes  " $NF}'
sha256sum "$OURS" | awk '{print "  sha256 " $1 "  (published: 9273ecbf2d3d54aa4cb90cdadae14cecf9bfb7556c290c3fc7c7ffaa66dc8e48; another card may round a few codes differently)"}'
