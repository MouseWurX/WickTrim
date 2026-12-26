#!/usr/bin/env bash
# How far is a squeezed file from the full model? Lower is closer; 0 is the same model.
#
#   kld_check.sh REFERENCE.gguf TEXT OUT_DIR LLAMA_PERPLEXITY NAME=file.gguf [NAME=file.gguf ...]
#
# llama-perplexity reads TEXT with the reference (use the BF16 file) and saves its next-word odds once. Each candidate then
# reads the same text at the same positions, and the KL divergence between the two sets of odds is averaged over them.
# Writes OUT_DIR/kld.tsv: name, mean KLD, its +-, how often both pick the same top word (%), and the perplexity ratio.
# Score only on text that was used for nothing else: here wikitext-2's test part.
#
# Settings: KLD_CHUNKS (24) and KLD_CTX (512), our published numbers use 32 and 2048; KLD_BASE, where the reference's odds
# go (16 GB and up at 2048 x 32); KLD_REF_ON_CARD=1 keeps the reference's experts on the card too; KLD_TIMEOUT, seconds;
# KLD_EXTRA, more llama-perplexity options for every file, e.g. '--override-kv dory2.num_loops=int:2'.
REF=$1 TXT=$2 OUT=$3 LP=$4; shift 4
CH=${KLD_CHUNKS:-24} CTX=${KLD_CTX:-512}
BASE=${KLD_BASE:-$OUT/base.kld}; mkdir -p "$(dirname "$BASE")"
[ -x "$LP" ] || { echo "kld: no llama-perplexity at $LP; KLD skipped"; exit 0; }
mkdir -p "$OUT"; TSV=$OUT/kld.tsv; [ -f "$TSV" ] || printf '# name\tmean_kld\tkld_pm\tsame_top_pct\tppl_ratio\n' > "$TSV"
LDP="$(dirname "$LP"):${LD_LIBRARY_PATH:-}"
if [ ! -s "$BASE" ]; then
  # by default a mixture model's experts stay in system memory, since the reference is often bigger than the card
  LD_LIBRARY_PATH="$LDP" timeout "${KLD_TIMEOUT:-0}" "$LP" -m "$REF" -f "$TXT" -c $CTX --chunks $CH -ngl 999 $( [ "${KLD_REF_ON_CARD:-0}" = 1 ] || echo --n-cpu-moe 999 ) ${KLD_EXTRA:-} \
    --kl-divergence-base "$BASE.part" > "$OUT/base.log" 2>&1 && mv -f "$BASE.part" "$BASE" \
    || { echo "kld: the reference run failed (see $OUT/base.log)"; tail -3 "$OUT/base.log"; exit 1; }
fi
for nc in "$@"; do
  N=${nc%%=*} F=${nc#*=}
  grep -q "^$N	" "$TSV" && { echo "kld: $N already measured"; continue; }
  # llama-perplexity can end before its log thread has written the last lines, so a log without "Mean KLD" gets one more run
  for try in 1 2; do
    LD_LIBRARY_PATH="$LDP" timeout "${KLD_TIMEOUT:-0}" "$LP" -m "$F" -c $CTX --chunks $CH -ngl 999 ${KLD_EXTRA:-} --kl-divergence-base "$BASE" \
      --kl-divergence > "$OUT/kld-$N.log" 2>&1 || { echo "kld: $N failed (see $OUT/kld-$N.log)"; continue 2; }
    grep -Eq "Mean +KLD:" "$OUT/kld-$N.log" && break
  done
  python3 - "$OUT/kld-$N.log" "$N" >> "$TSV" <<'PY'
import re, sys
t = open(sys.argv[1], errors="replace").read()
k = re.search(r"Mean\s+KLD:\s+(-?[\d.]+)\s+±\s+([\d.]+)", t); s = re.search(r"Same top p:\s+([\d.]+)", t)
r = re.search(r"Mean PPL\(Q\)/PPL\(base\)\s+:\s+([\d.]+)", t)
if not k: sys.exit(f"{sys.argv[2]}: no Mean KLD line")
print("\t".join([sys.argv[2], k.group(1), k.group(2), s.group(1) if s else "", r.group(1) if r else ""]))
PY
  tail -1 "$TSV"
done
