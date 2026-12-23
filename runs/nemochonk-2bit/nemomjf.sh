#!/usr/bin/env bash
# The 2-bit NemoChonk file, first half, on one H200. The second half is nemotrim.sh.
#   1. NemoChonk itself, from the GGUF as shipped, answers the calibration jobs at low reasoning effort; calib_text.py mixes its replies half
#      and half with wikitext-2 train
#   2. nemochonk_mjf.py reads that text once, backwards too: which output rows of every expert matter (MJF, the Masked Job Fisher)
# The jobs (goal-dev.jsonl) and the text made from them are private, so this half can be read but not run again as it was. The small helpers
# that order and time the replies are left out.
set -uo pipefail
K=$(cd "$(dirname "$0")" && pwd)
: "${OUT:?}" "${W:?}"
source "${KC:?}/safety.sh"
mkdir -p "$OUT" "$W"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "NEMO MJF FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}; CTX=${CTX:-2048}; CHUNKS=${CHUNKS:-192}; MIN_CHUNKS=${MIN_CHUNKS:-64}
CALIB_SECS=${CALIB_SECS:-2400}; MJF_SECS=${MJF_SECS:-1200}; NODE_V=v22.23.5  # replies: at most 40 min, and never into the backward pass's 20
export HF_HUB_ENABLE_HF_TRANSFER=1 LLAMA_GUPPI=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
JOBS=$(kc_threads); T=$OUT/times.tsv; : > "$T"
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] && [[ "${CLASS_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail "BOB_SHA or CLASS_SHA"
kc_plan tools=540 replies=1800 mjf="$MJF_SECS"; kc_plan_wrap report=60
timed() { local n=$1 t0 rc; shift; t0=$(date +%s.%N); "$@"; rc=$?; printf '%s\t%s\n' "$n" "$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')" >> "$T"; return $rc; }
[ -s "$K/goal-dev.jsonl" ] || fail "no goal prompts in the kit"
say "NemoChonk replies + MJF: class $CLASS_SHA, scripts $BOB_SHA, Lamplight $ENGINE_SHA"

chmod +x "$K/llama-server-low"
step tools; kc_begin tools
{ nvidia-smi --query-gpu=name,memory.total --format=csv,noheader > "$OUT/gpu.txt" && tee -a "$S" < "$OUT/gpu.txt"; } || fail "no card"
[ "$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)" -ge "${MIN_MIB:-138000}" ] || fail "the card is under 141 GB"
[ "$(df -BG --output=avail "$W" | tail -1 | tr -dc 0-9)" -ge "${MIN_GB:-280}" ] || fail "under 280 GB of free disk"
command -v cmake >/dev/null && command -v git >/dev/null && command -v g++ >/dev/null && command -v curl >/dev/null && command -v xz >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential curl xz-utils >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a PyTorch CUDA devel image)"
python3 -c 'import torch; assert torch.cuda.is_available()' || fail "torch does not see the card"
if ! python3 -c 'import torch; v = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]); assert v >= (2, 9) and hasattr(torch, "_grouped_mm")' 2>/dev/null; then
  say "the image's torch $(python3 -c 'import torch; print(torch.__version__)') is too old, installing a newer one"
  pip install -q -U torch > "$OUT/pip-torch.log" 2>&1; pip uninstall -q -y torchvision torchaudio >/dev/null 2>&1; python3 -c 'import torch; assert torch.cuda.is_available() and hasattr(torch, "_grouped_mm")' || fail "a newer torch does not run on this pod's driver"
fi
fetch() {  # fetch NAME URL SHA: a shallow checkout at $W/NAME
  local d="${W:?}/${1:?}"
  [ "$(git -C "$d" rev-parse HEAD 2>/dev/null)" = "$3" ] && return 0
  rm -rf "${W:?}/${1:?}"; git init -q "$d" && git -C "$d" remote add origin "$2" && git -C "$d" fetch -q --depth 1 origin "$3" && git -C "$d" checkout -q FETCH_HEAD
}
fetch bob https://github.com/MouseWurX/Bob.git "$BOB_SHA" && fetch class https://github.com/MouseWurX/Bob.git "$CLASS_SHA" || fail "fetch Bob"
fetch ll https://github.com/MouseWurX/lamplight.git "$ENGINE_SHA" || fail "fetch Lamplight"
P=$W/bob/app/model-lab/forge/pod; NC=$W/class/app/model-lab/forge/pod; U=$W/ll; B=$U/build/bin; N=$W/native; G=$W/brain/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf
pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > "$W/pip-keep.txt"
PIN=$(sed -n 's/^TRANSFORMERS_PIN = "\([0-9a-f]\{40\}\)"$/\1/p' "$NC/nemochonk.py"); [ -n "$PIN" ] || fail "no transformers pin in nemochonk.py"
pip install -q -c "$W/pip-keep.txt" numpy accelerate hf_transfer hf_xet mistral-common tiktoken "git+https://github.com/huggingface/transformers@$PIN" >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
pip install -q -c "$W/pip-keep.txt" triton einops > "$OUT/pip-fla.log" 2>&1 && pip install -q --no-deps --target "$W/fla" fla-core >> "$OUT/pip-fla.log" 2>&1 || fail "fast kernels"  # a third less card memory in the backward pass
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-} PYTHONPATH=$W/fla:$NC:$U/gguf-py:${PYTHONPATH:-}
python3 -c 'import torch, transformers, gguf; from transformers import Mistral5NemochonkForCausalLM; print("torch", torch.__version__, "transformers", transformers.__version__)' | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the class does not import"
# both downloads (117 GB) run while Lamplight builds
get() { mkdir -p "$1"; kc_download "$1" python3 "$K/nemofetch.py" "$1" "$2" >> "$OUT/download-$2.txt" 2>&1; }
( timed fetch-gguf get "$W/brain" gguf && touch "$W/got-gguf" ) & D1=$!; ( timed fetch-native get "$N" native && touch "$W/got-native" ) & D2=$!
get "$W/wiki" wiki || fail "download wikitext-2"
timed cardtest python3 "$K/cardtest.py" "$OUT/cardtest.json" > "$OUT/cardtest.log" 2>&1; rc=$?; tail -1 "$OUT/cardtest.log" | tee -a "$S"; [ $rc = 0 ] || [ $rc = 3 ] || fail "the card test (cardtest.log)"
# this kit's order and clock for the replies, and the tool-list fix for NemoChonk's template (on its way into Bob PR 512)
TP=$P/trellis; grep -q with_tools "$TP/calib_text.py" || cp "$K/calib_text.py" "$TP/calib_text.py"
python3 "$K/calibedit.py" "$TP" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "calib-make.sh has changed (calibedit.py)"
# Node, Blender's Python and LibreOffice go in while Lamplight builds, so the card doesn't wait for them later
prep() {
  if [ "$(node --version 2>/dev/null)" != "$NODE_V" ] && [ ! -x "$W/node-$NODE_V-linux-x64/bin/node" ]; then
    curl -fsSL "https://nodejs.org/dist/$NODE_V/node-$NODE_V-linux-x64.tar.xz" -o "$W/node.tar.xz" && tar -xJf "$W/node.tar.xz" -C "$W" || return 1  # kc-small-download
  fi
  [ -x "$W/bpy/bin/python" ] || { pip install -q uv && python3 -m uv venv -q -p 3.13 "$W/bpy" && python3 -m uv pip install -q -p "$W/bpy/bin/python" bpy==5.3.0; } || return 1
  apt-get update -qq; DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends libxrender1 libxi6 libxxf86vm1 libxfixes3 libxkbcommon0 libsm6 libice6 libgl1 libegl1 libglu1-mesa libreoffice-writer libreoffice-calc libreoffice-impress python3-uno
  "$W/bpy/bin/python" -c 'import bpy'
}
( timed prep prep > "$OUT/prep.log" 2>&1 && touch "$W/prepped" ) & D3=$!
build() {
  [ -f "$W/built" ] && return 0
  cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')" >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$U/build" -j "$JOBS" --target llama-server >"$OUT/build.log" 2>&1 && touch "$W/built"
}
timed build build || { tail -20 "$OUT/build.log"; fail build; }
wait $D1; wait $D2; [ -f "$W/got-gguf" ] && [ -f "$W/got-native" ] || { tail -3 "$OUT"/download-*.txt; fail "download the brain"; }
wait $D3; [ -f "$W/prepped" ] || { tail -5 "$OUT/prep.log"; fail "Node or Blender's Python (prep.log)"; }
[ -d "$W/node-$NODE_V-linux-x64" ] && export PATH="$W/node-$NODE_V-linux-x64/bin:$PATH"
python3 "$NC/nemochonk.py" --prepare "$N" --gguf "$G" > "$OUT/prepare.log" 2>&1 && python3 "$K/lowtext.py" "$N" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] && grep -q "default('low', true)" "$N/tokenizer_config.json" || { tail -3 "$OUT/prepare.log"; fail "NemoChonk's chat template"; }
kc_check_fit

step "NemoChonk's own replies"; kc_begin replies
STOP=$(( $(date +%s) + CALIB_SECS )); LATEST=$(( KC_CAP_AT - MJF_SECS - $(kc_reserve) - 60 )); [ "$STOP" -le "$LATEST" ] || STOP=$LATEST
say "replies: $(( (STOP - $(date +%s)) / 60 )) min at most"
if [ ! -s "$OUT/calib.txt" ]; then
  REAL_SERVER="$B/llama-server" SERVER="$K/llama-server-low" CALIB_STOP_AT=$STOP CALIB_EFFORT=low GOAL_EFFORT=low GOAL_JOBS="$K/goal-dev.jsonl" GOAL_ROUNDS=2 ULTRA_N="${ULTRA_N:-4}" ULTRA_MAX_TOKENS=2048 \
    GGUF="$G" TOKENIZER="$N" PLAIN="$W/wiki/wiki-train.txt" TOKENS=$((CHUNKS * CTX)) TOOL_SHARE=0.5 OUT="$OUT" W="$W" BPY="$W/bpy/bin/python" N_BLENDER="${N_BLENDER:-12}" N_UNREAL=0 N_WEB="${N_WEB:-6}" \
    DEV_SETS="${DEV_SETS-mail office repo}" DEV_N="${DEV_N:-3}" UNREAL=off SPANS=1 PARALLEL="${CALIB_PARALLEL:-8}" EMPTY_SCENE=1 timed replies bash "$TP/calib/calib-make.sh" > "$OUT/calib-make.log" 2>&1
  grep "^calib" "$OUT/calib-make.log" | tee -a "$S"
  cp "$W/calib-chats.jsonl" "$OUT/" 2>/dev/null
  grep -q "^CALIB DONE" "$OUT/calib-make.log" && [ -s "$OUT/calib.txt" ] && [ -s "$OUT/calib.spans.json" ] || { mv "$OUT/calib.txt" "$OUT/calib-failed.txt" 2>/dev/null; tail -8 "$OUT/calib-make.log"; fail "the replies (calib-make.log)"; }
fi
python3 "$K/mix.py" "$OUT/calib.txt" "$OUT/calib.spans.json" | tee -a "$S"; [ "${PIPESTATUS[0]}" = 0 ] || fail "the calibration text"
kc_job_saved "$OUT" replies

step "MJF: which output rows matter"; kc_begin mjf
PYTHONPATH=$TP:$PYTHONPATH timed mjf python3 "$NC/nemochonk_mjf.py" --model "$N" --text "$OUT/calib.txt" --spans "$OUT/calib.spans.json" --chunks "$CHUNKS" --ctx "$CTX" --stop-at $(( KC_CAP_AT - $(kc_reserve) - 60 )) --out "$OUT/mjf.gguf" > "$OUT/mjf.log" 2>&1; rc=$?
grep '^mjf:' "$OUT/mjf.log" | tail -4 | tee -a "$S"; [ $rc = 0 ] && [ -s "$OUT/mjf.gguf" ] || { tail -12 "$OUT/mjf.log"; fail "the backward pass (mjf.log)"; }
grep -q "gated_delta_rule. is falling back" "$OUT/mjf.log" && say "the fast kernels were not used"
DONE=$(sed -n 's/^mjf: [0-9]* expert layers, \([0-9]*\) chunks.*/\1/p' "$OUT/mjf.log"); [ "${DONE:-0}" -ge "$MIN_CHUNKS" ] || say "WARNING: only ${DONE:-0} chunks were read, fewer than $MIN_CHUNKS"
kc_begin report; step report; tr '\n' ';' < "$T" | sed 's/\t/ /g; s/^/seconds: /' | tee -a "$S"; echo >> "$S"
( cd "$OUT" && sha256sum calib.txt calib.spans.json calib-test.txt mjf.gguf ) | tee -a "$S"
kc_end; say "NEMO MJF DONE: nothing uploaded. This pod can go"
