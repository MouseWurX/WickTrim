#!/usr/bin/env bash
# Make Lamplight's llama-perplexity and llama-grad-stats read chat markers (<|im_start|>, [INST]) as the model's own marker
# tokens instead of plain letters. Without this, a score on chats finds no assistant turns. Run it before the build; it can be
# run twice, and it stops if the lines it changes are not there. Wikitext holds no markers, so its scores don't change.
#
#   ll_parse_special.sh LAMPLIGHT_DIR
set -euo pipefail
L=${1:?Lamplight checkout}
p=$L/tools/perplexity/perplexity.cpp g=$L/tools/grad-stats/grad-stats.cpp
if grep -q "common_tokenize(ctx, params.prompt, true);" "$p"; then
  n=$(grep -c "common_tokenize(ctx, params.prompt, true);" "$p"); [ "$n" = 2 ] || { echo "ll_parse_special: $n prompt tokenizations in perplexity.cpp, 2 expected"; exit 1; }
  sed -i 's/common_tokenize(ctx, params.prompt, true);/common_tokenize(ctx, params.prompt, true, true);/' "$p"
fi
grep -c "common_tokenize(ctx, params.prompt, true, true);" "$p" | grep -qx 2 || { echo "ll_parse_special: perplexity.cpp not patched"; exit 1; }
if [ -f "$g" ]; then
  sed -i 's/common_tokenize(ctx, text.substr(pos, end - pos), first, false)/common_tokenize(ctx, text.substr(pos, end - pos), first, true)/' "$g"
  grep -q "common_tokenize(ctx, text.substr(pos, end - pos), first, true)" "$g" || { echo "ll_parse_special: grad-stats.cpp not patched"; exit 1; }
fi
echo "ll_parse_special: llama-perplexity$([ -f "$g" ] && echo " and llama-grad-stats") read special tokens"
