#!/usr/bin/env bash
# Why the first Glimmer plan broke. Its price tables rated IQ2_XXS on layers 27 to 51 about 100 times below layer 15, so the plan
# put those layers at 2 bits, and the file came out at KLD 0.345 against stock IQ3_XXS's 0.105. This writes single layers at
# IQ2_XXS (everything else Q8_0), measures each one's real KLD, and compares with the tables (plain_probe.py).
# The numbers it gave are ../glimmer-3bit/probe-kld.tsv, which every later Glimmer plan is corrected with.
set -uo pipefail
mkdir -p "$OUT" "$W"; S="$OUT/summary.txt"; : > "$S"
say() { echo "$*" | tee -a "$S"; }
fail() { say "PROBE FAILED $1"; exit 1; }
step() { echo "=== $(date -u +%H:%M:%S) $*" | tee -a "$OUT/steps.log"; }
HF_MODEL=${HF_MODEL:-meta-models/Muse-Glimmer-1.5-30B}; HF_REV=${HF_REV:-4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa}
WORK_REPO=${WORK_REPO:-MouseWurX/Muse-Glimmer-1.5-30B-WickTrim-work}
ENGINE_SHA=${ENGINE_SHA:-57d81b408243b808358ccfc7cb0db289322abdc4}
EMB_TYPE=${EMB_TYPE:-q4_0}; HEAD_TYPE=${HEAD_TYPE:-q6_K}; JOBS=$(nproc)
export KLD_CHUNKS=${KLD_CHUNKS:-32} KLD_CTX=${KLD_CTX:-2048} KLD_REF_ON_CARD=${KLD_REF_ON_CARD:-1} PROBE_N=${PROBE_N:-6}
[[ "${BOB_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail BOB_SHA
step tools
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee -a "$S" || fail "no card"
command -v cmake >/dev/null && command -v git >/dev/null || { apt-get update -qq && apt-get install -y -qq cmake git build-essential >"$OUT/apt.log" 2>&1; } || fail tools
command -v nvcc >/dev/null || fail "no nvcc (use a CUDA devel image)"
python3 -c 'import torch' 2>/dev/null || fail "torch missing (use a PyTorch CUDA devel image; the converter needs it)"
# the converter reads Glimmer's tokenizer through transformers (the full run's version)
pip install -q numpy sentencepiece protobuf safetensors "transformers==5.26.0" "huggingface-hub>=0.30" hf_transfer hf_xet >"$OUT/pip.log" 2>&1 || { tail -5 "$OUT/pip.log"; fail pip; }
step "Bob $BOB_SHA + Lamplight $ENGINE_SHA"
for r in "bob https://github.com/MouseWurX/Bob.git $BOB_SHA" "ll https://github.com/MouseWurX/lamplight.git $ENGINE_SHA"; do set -- $r
  [ "$(git -C "$W/$1" rev-parse HEAD 2>/dev/null)" = "$3" ] && continue
  rm -rf "$W/$1"; git init -q "$W/$1" && git -C "$W/$1" remote add origin "$2" && git -C "$W/$1" fetch -q --depth 1 origin "$3" && git -C "$W/$1" checkout -q FETCH_HEAD || fail "fetch $1"
done
P=$W/bob/app/model-lab/forge/pod; TP=$P/trellis; U=$W/ll; B=$U/build/bin
ARCH=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
if [ ! -x "$B/llama-perplexity" ]; then
  cmake -S "$U" -B "$U/build" -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF \
    -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=$ARCH >"$OUT/cmake.log" 2>&1 &&
    cmake --build "$U/build" -j "$JOBS" --target llama-quantize llama-perplexity llama-imatrix >"$OUT/build.log" 2>&1 || { tail -20 "$OUT/build.log"; fail build; }
fi
export LD_LIBRARY_PATH=$B:${LD_LIBRARY_PATH:-}
step "download $HF_MODEL @ $HF_REV, the drift tables and wikitext-2"
export HF_HUB_ENABLE_HF_TRANSFER=1
python3 - "$HF_MODEL" "$HF_REV" "$W/hf" "$WORK_REPO" "$W/plain" "$W/wiki" <<'PY' > "$OUT/download.txt" 2>&1 || { tail -5 "$OUT/download.txt"; fail download; }
import os, shutil, sys, zipfile
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja", "LICENSE*"])
os.makedirs(sys.argv[5], exist_ok=True)
for s in HfApi().model_info(sys.argv[4]).siblings:
    if s.rfilename.startswith("files/err-") and s.rfilename.endswith(".tsv"):
        shutil.copy(hf_hub_download(sys.argv[4], s.rfilename, local_dir=sys.argv[6] + "-t"), os.path.join(sys.argv[5], os.path.basename(s.rfilename)))
z = zipfile.ZipFile(hf_hub_download("ggml-org/ci", "wikitext-2-raw-v1.zip", repo_type="dataset", local_dir=sys.argv[6]))
for split in ("train", "test"): open(os.path.join(sys.argv[6], f"wiki-{split}.txt"), "w").write(z.read(f"wikitext-2-raw/wiki.{split}.raw").decode("utf-8"))
print("tables:", sorted(os.listdir(sys.argv[5])))
PY
tail -1 "$OUT/download.txt" | tee -a "$S"
python3 "$TP/hf_verify.py" "$HF_MODEL" "$HF_REV" "$W/hf" > "$OUT/download-check.txt" 2>&1 || { tail -3 "$OUT/download-check.txt"; fail "download checksum"; }
step "BF16 GGUF, Q8_0 frame, imatrix"
REF=$W/ref-bf16.gguf
[ -s "$REF" ] || PYTHONPATH=$U/gguf-py python3 "$U/convert_hf_to_gguf.py" "$W/hf" --outtype bf16 --outfile "$REF" > "$OUT/convert.log" 2>&1 || { tail -5 "$OUT/convert.log"; fail convert; }
rm -rf "$W/hf"   # the safetensors are not needed past here (disk)
FRAME=$W/frame.gguf
[ -s "$FRAME" ] || "$B/llama-quantize" --token-embedding-type "$EMB_TYPE" --output-tensor-type "$HEAD_TYPE" "$REF" "$FRAME" Q8_0 "$JOBS" > "$OUT/frame.log" 2>&1 || fail frame
TE=$W/wiki/wiki-test.txt; IM=$W/imatrix.gguf
# the full run's imatrix read its own calibration (tool work and wikitext); this one reads wikitext-2 train only. Both
# the frame and every probe use it, so the comparison between layers is fair
[ -s "$IM" ] || "$B/llama-imatrix" -m "$REF" -f "$W/wiki/wiki-train.txt" -c 2048 --chunks 64 -ngl 99 -o "$IM" > "$OUT/imatrix.log" 2>&1 || { tail -5 "$OUT/imatrix.log"; fail imatrix; }
GAPS=(); mapfile -t GAPS < <(PYTHONPATH=$U/gguf-py python3 "$P/imatrix_gaps.py" --model "$REF" --imatrix "$IM" 2>"$OUT/imatrix-gaps.txt") || fail "imatrix gaps"
step "BF16 reference odds ($KLD_CHUNKS x $KLD_CTX tokens of wikitext-2 test)"
KLD_BASE="$W/kld-base.kld" bash "$P/kld_check.sh" "$REF" "$TE" "$OUT/kld-ref" "$B/llama-perplexity" > "$OUT/kld-ref.log" 2>&1 && [ -s "$W/kld-base.kld" ] || { tail -5 "$OUT/kld-ref.log"; fail "BF16 reference"; }
source "$TP/plain_probe.sh"
PROBE_FORCE=1 KLD_PROBE_BASE="$W/kld-base.kld" plain_probe "$REF" "$FRAME" --token-embedding-type "$EMB_TYPE" --output-tensor-type "$HEAD_TYPE"
say "PROBE DONE (verdict in probe.txt)"
