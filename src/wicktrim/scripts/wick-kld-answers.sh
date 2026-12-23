#!/usr/bin/env bash
# KLD on the model's own answers. kld_check.sh scores every word of a text; in a chat most of those are prompts, tool lists and
# pasted output, which the model only reads. This reads the same text at the same positions and scores only the assistant's turns.
#
#   LP=.../llama-perplexity TEXT=chats.txt REF=ref-bf16.gguf OUT=out/kld-answers bash wick-kld-answers.sh NAME=file.gguf [...]
#
# BASE     the reference's odds for TEXT, if kld_check.sh already saved them with the same settings; otherwise made from REF
# VOCAB    any GGUF of the model, for its word list (default REF)
# KLD_CHUNKS (32), KLD_CTX (2048), KLD_REF_ON_CARD (1 keeps the reference's experts on the card)
#
# Each candidate's odds take about 2 bytes for every word in the vocabulary at every scored position (16 GB for Qwen 4 at
# 32 x 2048) and are deleted once scored. Writes OUT/answers.tsv, and OUT/all.tsv for every position, which should agree with
# kld_check.sh: a check that the files were read right.
set -uo pipefail
TP=$(cd "$(dirname "$0")" && pwd)
: "${LP:?LP=llama-perplexity}" "${TEXT:?TEXT=calib-test.txt}" "${OUT:?OUT=dir}"
CH=${KLD_CHUNKS:-32} CTX=${KLD_CTX:-2048}
mkdir -p "$OUT"; LDP="$(dirname "$LP"):${LD_LIBRARY_PATH:-}"
BASE=${BASE:-$OUT/base.kld}; VOCAB=${VOCAB:-${REF:-}}
[ -n "$VOCAB" ] || { echo "answers: VOCAB or REF needed (any GGUF of the model)"; exit 1; }
python3 -c "import gguf" 2>/dev/null || pip install -q gguf >/dev/null 2>&1 || { echo "answers: no gguf python package"; exit 1; }
if [ ! -s "$BASE" ]; then
  : "${REF:?no BASE logit file and no REF to make one}"
  LD_LIBRARY_PATH="$LDP" "$LP" -m "$REF" -f "$TEXT" -c "$CTX" --chunks "$CH" -ngl 999 $( [ "${KLD_REF_ON_CARD:-0}" = 1 ] || echo --n-cpu-moe 999 ) \
    --kl-divergence-base "$BASE.part" > "$OUT/base.log" 2>&1 && mv -f "$BASE.part" "$BASE" || { echo "answers: reference run failed"; tail -3 "$OUT/base.log"; exit 1; }
fi
rc=0
for nc in "$@"; do
  N=${nc%%=*} F=${nc#*=}
  grep -q "^$N	" "$OUT/answers.tsv" 2>/dev/null && { echo "answers: $N already measured"; continue; }
  L=$OUT/cand-$N.kld
  LD_LIBRARY_PATH="$LDP" "$LP" -m "$F" -f "$TEXT" -c "$CTX" --chunks "$CH" -ngl 999 --kl-divergence-base "$L" > "$OUT/cand-$N.log" 2>&1 \
    || { echo "answers: $N logits failed (cand-$N.log)"; tail -3 "$OUT/cand-$N.log"; rm -f "$L"; rc=1; continue; }
  python3 "$TP/wick_kld_answers.py" --vocab "$VOCAB" --base "$BASE" --cand "$N=$L" --out "$OUT/answers.tsv" --all-out "$OUT/all.tsv" 2>&1 | tee -a "$OUT/answers.log" || rc=1
  rm -f "$L"
done
exit $rc
