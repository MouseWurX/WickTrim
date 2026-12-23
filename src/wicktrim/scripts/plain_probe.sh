# Check the prices on real layers. Source this file from a run script, then call
#
#   plain_probe SOURCE.gguf FRAME.gguf [llama-quantize options...]
#
# It writes PROBE_N copies of the frame (the full model at Q8_0) with one layer each at PROBE_TYPE, measures each one's real
# KLD, and asks plain_probe.py whether the price tables put those layers in the same order. If not, the run stops.
# From the caller: the variables B (llama.cpp's programs) IM (importance matrix) GAPS W OUT TP and P (this folder) REF TE (the
# text) JOBS KLD_PROBE_BASE, and the functions say, step and fail. PROBE=0 skips the check; PROBE_FORCE=1 only notes a mismatch.
plain_probe() {
  local src=$1 frame=$2; shift 2
  [ "${PROBE:-1}" = 0 ] && { say "probe: skipped (PROBE=0)"; return 0; }
  local t=${PROBE_TYPE:-IQ2_XXS} L ls rx po=$OUT/probe pf
  ls=$(python3 "$TP/plain_probe.py" --pick "${PROBE_N:-4}" --err "$W"/plain/err-*.tsv) || fail "probe: pick layers"
  step "probe: real KLD of single layers at $t ($ls) against the drift tables"
  mkdir -p "$po"
  KLD_BASE="$KLD_PROBE_BASE" bash "$P/kld_check.sh" "$REF" "$TE" "$po" "$B/llama-perplexity" "FRAME=$frame" > "$OUT/probe-kld.log" 2>&1 || fail "probe: frame KLD"
  for L in $ls; do
    grep -q "^PROBE-$L	" "$po/kld.tsv" 2>/dev/null && continue
    pf=$W/probe-$L.gguf
    rx=$(python3 "$TP/plain_probe.py" --regex "$L" --err "$W"/plain/err-*.tsv) || fail "probe: layer $L pattern"
    "$B/llama-quantize" --allow-requantize --imatrix "$IM" "${GAPS[@]}" --tensor-type "$rx=${t,,}" "$@" "$src" "$pf" Q8_0 "$JOBS" > "$OUT/probe-quant-$L.log" 2>&1 || fail "probe: quantize layer $L"
    KLD_BASE="$KLD_PROBE_BASE" bash "$P/kld_check.sh" "$REF" "$TE" "$po" "$B/llama-perplexity" "PROBE-$L=$pf" >> "$OUT/probe-kld.log" 2>&1 || fail "probe: KLD layer $L"
    rm -f "$pf"
  done
  python3 "$TP/plain_probe.py" --err "$W"/plain/err-*.tsv --kld "$po/kld.tsv" --type "$t" --layers "$ls" --limit "${PROBE_LIMIT:-8}" --out "$OUT/probe.txt" | tee -a "$S"
  case ${PIPESTATUS[0]} in
    0) return 0;;
    2) [ "${PROBE_FORCE:-0}" = 1 ] && { say "probe: mismatch recorded, going on (PROBE_FORCE=1)"; return 0; }; fail "probe: the drift tables put the layers in the wrong order (probe.txt)";;
    *) fail "probe: check";;
  esac
}
