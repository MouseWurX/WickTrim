#!/usr/bin/env bash
# How the price tables beside this file were made: the parts of the run script that matter, in order, with the settings it used.
#
# This is a shortened copy for reading. The script that ran (wick-moe.sh in MouseWurX/Bob, at the commits in ../README.md) also had
# an older method, rental checks, uploads and page writing in it, and was fixed while it ran. This copy has not been run as it stands.
# It can't be repeated exactly by others: the text it reads (calib.txt) holds private jobs. See docs/reproduce.md.
#
#   MODEL_NAME=qwen4|glimmer|cascade  W=work folder  B=llama.cpp's programs  S=src/wicktrim/scripts
set -euo pipefail
CHUNKS=192 CTX=2048 NGPU=$(nvidia-smi -L | wc -l)
case $MODEL_NAME in
  qwen4) # OpenUncensored/Qwen4-35B-A3B-Uncensored, four H200
    PLANNED='attn_(q|k|v|qkv|output|gate|qkv_gate)|ssm_out|ffn_(gate|up|down)(_exps|_shexp)?'
    TYPES="IQ2_XXS IQ2_S IQ3_XXS IQ3_S IQ4_XS Q5_K Q6_K Q8_0" EMBEDDINGS=q4_0 HEAD=q6_K LAYERS_AT_ONCE=8;;
  glimmer) # meta-models/Muse-Glimmer-1.5-30B @ 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa, two H200
    PLANNED='attn_(q|k|v|output|gate)|ffn_(gate|up|down)'
    TYPES="IQ2_XXS IQ2_S IQ3_XXS IQ3_S IQ4_XS Q5_K Q6_K Q8_0" EMBEDDINGS=q4_K HEAD=q6_K LAYERS_AT_ONCE=13;;
  cascade) # nvidia/Nemotron-Labs-Cascade-3-30B-A3B @ 69f8b672dd1512d2c3025183798d2276ef400c52, two H200. Experts only: their rows
    # are 2688 and 1856 long, which only types with blocks of 32 or 64 fit
    PLANNED='ffn_(up|down)_exps'
    TYPES="Q2_0 MXFP4 IQ4_NL Q5_0 Q8_0" EMBEDDINGS=q8_0 HEAD=q8_0 LAYERS_AT_ONCE=8;;
esac
REF=$W/ref-bf16.gguf

# 1. The text. The model itself, at 8 bits, answers the tuning jobs (goal_chats.py for single questions; Bob's own loop for work with
#    tools). calib_text.py writes the chats down, half and half with wikitext-2's train part, and notes which words the model wrote.
"$B/llama-quantize" --token-embedding-type $EMBEDDINGS --output-tensor-type $HEAD "$REF" "$W/frame.gguf" Q8_0
#    ... -> $W/calib.txt and $W/calib.spans.json

# 2. The importance matrix, for llama-quantize
"$B/llama-imatrix" --parse-special -m "$W/frame.gguf" -f "$W/calib.txt" -c $CTX --chunks $CHUNKS -ngl 99 -o "$W/imatrix.gguf"
mapfile -t GAPS < <(python3 "$S/imatrix_gaps.py" --model "$REF" --imatrix "$W/imatrix.gguf")

# 3. The whole model once at every type, written by llama-quantize itself, so what is priced is what would ship
for t in $TYPES; do
  "$B/llama-quantize" --imatrix "$W/imatrix.gguf" "${GAPS[@]}" --tensor-type "^blk\.[0-9]+\.($PLANNED)\.weight\$=${t,,}" "$REF" "$W/types/$t.gguf" Q8_0 "$(nproc)"
done

# 4. For a few layers at a time: the two statistics of every planned weight, counted only on words the model wrote (--spans), then the
#    price of every weight at every type. The table is named after its layers.
for group in $(python3 -c "import sys; n, k = map(int, sys.argv[1:]); print(*('|'.join(map(str, range(i, min(i + k, n)))) for i in range(0, n, k)))" "$LAYERS" $LAYERS_AT_ONCE); do
  python3 "$S/hess_hf.py" --model "$W/hf" --text "$W/calib.txt" --spans "$W/calib.spans.json" --out "$W/stats" --chunks $CHUNKS --ctx $CTX \
    --devices "$NGPU" --match-gguf "$REF" --min-ctx 1024 --only "^blk\.($group)\.($PLANNED)\.weight\$"
  python3 "$S/plain_drift.py" --ref "$REF" --hess "$W/stats" $(for t in $TYPES; do echo --type "$W/types/$t.gguf"; done) --devices "$NGPU" \
    --match "^blk\.($group)\.($PLANNED)\.weight\$" --out "$W/prices/err-${group//|/-}.tsv"
  rm -rf "$W/stats"
done

# 5. The plan: one type a weight, at the bytes the stock file spends on the same weights (tools/rebuild_plans.py repeats this step)
python3 "$S/plain_plan.py" $(for f in "$W"/prices/err-*.tsv; do echo --err "$f"; done) --budget-bytes "$BUDGET" --out "$W/types.txt" --report "$W/plan.json"
"$B/llama-quantize" --imatrix "$W/imatrix.gguf" "${GAPS[@]}" --tensor-type-file "$W/types.txt" --token-embedding-type $EMBEDDINGS --output-tensor-type $HEAD \
  "$REF" "$W/planned.gguf" "$STOCK_TYPE" "$(nproc)"
