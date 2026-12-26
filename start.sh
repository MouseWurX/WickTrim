#!/usr/bin/env bash
# WickTrim from one line, on a rented machine or your own:
#
#   curl -fsSL https://raw.githubusercontent.com/MouseWurX/WickTrim/main/start.sh | bash -s -- Qwen/Qwen3-0.6B
#
# It looks at the model first and stops there if it can't work. Then it sets up what is missing, in one folder, and runs `wicktrim make`. The same line
# again goes on where a stopped run was. Everything after the model's name goes to `wicktrim make`, for example --size 14GB, --max-hours 5, --save me/my-model.
#
# Its own options:
#   --folder DIR   where everything goes (default: /workspace/wicktrim if there is a /workspace, else ~/wicktrim)
#   --stay-on      leave a rented RunPod or Vast.ai machine running when it is done. Without this it is switched off, if the result is safe
#   --look         only look at the model
#   --update       go on with the newest WickTrim. Without this, a run that has begun keeps the one it began with, because a newer one may test parts again
set -u

WICKTRIM_FROM=${WICKTRIM_FROM:-https://github.com/MouseWurX/WickTrim}
WICKTRIM_REF=${WICKTRIM_REF:-main}
LLAMA_FROM=${LLAMA_FROM:-https://github.com/ggml-org/llama.cpp}
LLAMA_REF=${LLAMA_REF:-de66854b32405bd7a174e32a4b7f6782cc960ed9}   # the one WickTrim was tried with. Its reader is built against llama.cpp's own source

say() { echo "start: $*"; }
# how a run ended also goes into its own log, which outlives the machine if the folder does
note() { say "$*"; echo "start: $(date -u '+%Y-%m-%d %H:%M UTC'): $*" >>"$OUT.log"; }
# a rented machine that can't start is switched off too: it costs the same as one that works
die() { say "$*"; [ "${RENTED:-0}" = 1 ] && RENTED=0 && switch_off; exit 1; }

# a rented machine's line drops now and then: try a download again before giving up. 5 tries, about 5 minutes
again() {
  local wait
  for wait in 10 30 60 180; do
    "$@" && return 0
    say "that didn't work. Trying again in $wait seconds"
    sleep "${WICKTRIM_WAIT:-$wait}"
  done
  "$@"
}

# one commit of a repository into a folder, without its history
fetch() {
  [ -e "$3/.git" ] || git init -q "$3" || return 1
  git -C "$3" fetch -q --depth 1 "$1" "$2" </dev/null && git -C "$3" checkout -q --force --detach FETCH_HEAD
}

get_tools() {   # $1: sudo, or nothing
  $1 apt-get update -qq </dev/null >/dev/null && $1 env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git cmake make g++ curl ca-certificates python3 python3-venv </dev/null >/dev/null
}

tools() {
  local gone="" t root=""
  for t in git cmake make g++ curl; do command -v $t >/dev/null || gone="$gone $t"; done
  python3 -c 'import sys, venv, ensurepip; sys.exit(sys.version_info < (3, 10))' 2>/dev/null || gone="$gone python3-venv"
  [ -z "$gone" ] && return 0
  [ "$(id -u)" = 0 ] || root="sudo"
  if ! command -v apt-get >/dev/null || { [ -n "$root" ] && ! sudo -n true 2>/dev/null; }; then
    die "missing:$gone. Install these (Python 3.10 or newer) and paste the line again."
  fi
  say "installing$gone"
  again get_tools $root || die "apt-get couldn't install$gone"
  python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' || die "Python 3.10 or newer is needed. Rent an image with a newer Ubuntu (22.04 or later)."
}

has_card() { command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; }

find_nvcc() {   # some images have it, but not on the path
  local d
  command -v nvcc >/dev/null && return 0
  for d in /usr/local/cuda /usr/local/cuda-*; do [ -x "$d/bin/nvcc" ] && export PATH="$d/bin:$PATH" && return 0; done
  return 1
}

build_llama() {
  local kind=cpu flags="" jobs mem
  # a rented machine names all cores of the computer it is on. One job needs up to 2 GB of memory
  read -r jobs mem < <(python3 "$HOME_DIR/WickTrim/src/wicktrim/scripts/cores.py")
  [ "${mem:-0}" -gt 0 ] && [ "$jobs" -gt $((mem / 2)) ] && jobs=$((mem / 2 > 0 ? mem / 2 : 1))
  jobs=${jobs:-2}
  if has_card; then
    find_nvcc || die "there is an NVIDIA card but no CUDA compiler (nvcc). Rent an image that has it: on RunPod any runpod/pytorch image, elsewhere a pytorch/pytorch image whose name ends in -devel. On your own computer, install the CUDA toolkit."
    kind=cuda; flags="-DGGML_CUDA=ON"
  fi
  [ "$(cat "$HOME_DIR/llama.built" 2>/dev/null)" = "$LLAMA_REF $kind" ] && return 0
  say "building llama.cpp ($kind). This takes a while, once"
  rm -f "$HOME_DIR/llama.built"
  again fetch "$LLAMA_FROM" "$LLAMA_REF" "$HOME_DIR/llama.cpp" || die "couldn't get llama.cpp"
  { cmake -S "$HOME_DIR/llama.cpp" -B "$HOME_DIR/llama.cpp/build" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF $flags &&
    cmake --build "$HOME_DIR/llama.cpp/build" --config Release -j "$jobs" --target llama-quantize llama-imatrix llama-perplexity llama-bench llama-completion llama-server mtmd; } </dev/null >"$HOME_DIR/llama-build.log" 2>&1 ||
    { tail -15 "$HOME_DIR/llama-build.log"; die "llama.cpp didn't build. The whole log is $HOME_DIR/llama-build.log"; }
  echo "$LLAMA_REF $kind" >"$HOME_DIR/llama.built"
}

python_side() {
  local own=""
  python3 -c 'import torch' 2>/dev/null && own="--system-site-packages"   # the image has a PyTorch that fits its card: use that one
  [ -x "$VENV/bin/python" ] || python3 -m venv $own "$VENV" || die "couldn't make a Python environment in $VENV"
  if ! "$VENV/bin/python" -c 'import torch' 2>/dev/null; then
    say "installing PyTorch"
    if has_card; then again "$VENV/bin/pip" install -q torch </dev/null; else again "$VENV/bin/pip" install -q torch --index-url https://download.pytorch.org/whl/cpu </dev/null; fi || die "couldn't install PyTorch"
  fi
  again "$VENV/bin/pip" install -q "$HOME_DIR/WickTrim" "$HOME_DIR/llama.cpp/gguf-py" </dev/null || die "couldn't install WickTrim"
  if has_card && ! "$VENV/bin/python" -c 'import sys, torch; sys.exit(not torch.cuda.is_available())'; then
    die "PyTorch can't use this machine's card. Its driver may be too old for the newest PyTorch: use an image that comes with PyTorch, or a machine with a newer driver."
  fi
}

# is what we made still there when this machine is off? RunPod wipes everything outside its volume
safe() {
  [ "$SAVED" = 1 ] && return 0
  if [ -n "${RUNPOD_POD_ID:-}" ]; then mountpoint -q /workspace && case "$HOME_DIR" in /workspace/*) return 0 ;; esac; return 1; fi
  return 0
}

runpod_api() { curl -fsS -X POST "https://api.runpod.io/v2/pods/$RUNPOD_POD_ID/action" -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" -H "Content-Type: application/json" -d "{\"action\":\"$1\"}"; }

# is everything on a RunPod network volume? It outlives the pod, and any other pod can open it. RunPod may only let such a pod be deleted, not stopped
on_network() {
  [ -n "${RUNPOD_VOLUME_ID:-}" ] && mountpoint -q /workspace && case "$HOME_DIR" in /workspace/*) return 0 ;; esac
  return 1
}

switch_off() {
  local where=""
  if [ -n "${RUNPOD_POD_ID:-}" ]; then where=RunPod; elif [ -n "${CONTAINER_ID:-}" ] && [ -n "${CONTAINER_API_KEY:-}" ]; then where=Vast.ai; else return 0; fi
  if [ "$STAY" = 1 ]; then say "this $where machine stays on, and you keep paying for it, until you stop it"; return 0; fi
  if ! safe; then
    if ls "$OUT"/*-WickTrim-*.gguf >/dev/null 2>&1; then
      say "NOT switching this $where machine off: your finished file would be lost. Copy $OUT away, then stop it yourself. YOU PAY UNTIL YOU DO"
      hold; return 0
    fi
    say "no file is finished, and this machine has no volume that would keep the tests. It is switched off all the same, so that it doesn't go on costing you"
  fi
  local wait=${WICKTRIM_GRACE:-120} file
  file=$(ls "$OUT"/*-WickTrim-*.gguf 2>/dev/null | grep -v '/mmproj-' | head -1)
  if [ -n "$file" ] && [ "$SAVED" = 0 ]; then   # time to fetch it, so that the machine needn't be started again for that
    wait=${WICKTRIM_GRACE:-900}
    say "your file is $file. Fetch it now, before this machine is off"
    [ "$where" = RunPod ] && say "open a second terminal on this pod and run: runpodctl send $file. It prints the line that fetches the file, to paste on your own computer (needs runpodctl there too)"
  fi
  say "switching this $where machine off in $((wait / 60)) minutes. Ctrl+C keeps it on"
  sleep "$wait"
  say "switching off now"
  if [ "$where" = RunPod ]; then
    # the runpodctl on RunPod's own images is an older one, with its words the other way round. What the ways say that don't work is only of use if none does
    local said
    said=$({ runpodctl stop pod "$RUNPOD_POD_ID" || runpodctl pod stop "$RUNPOD_POD_ID" || runpod_api stop ||
      { on_network && { runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl pod delete "$RUNPOD_POD_ID" || runpod_api terminate; }; }; } 2>&1) || { echo "$said"; false; }
  else
    command -v vastai >/dev/null || "$VENV/bin/pip" install -q vastai </dev/null
    PATH="$VENV/bin:$PATH" vastai stop instance "$CONTAINER_ID" --api-key "$CONTAINER_API_KEY"
  fi || say "COULDN'T SWITCH IT OFF. Stop this machine yourself on the $where page: you pay until you do"
  hold
}

# as a pod's start command, ending would start the pod, and this script, all over again
hold() { if [ "$$" = 1 ] || [ "$PPID" = 1 ]; then sleep infinity; fi; }

# over ssh, a rented machine's own settings are often missing: they were given to its first process only
first_env() {
  local n v
  for n in RUNPOD_POD_ID RUNPOD_API_KEY RUNPOD_VOLUME_ID CONTAINER_ID CONTAINER_API_KEY HF_TOKEN; do
    [ -n "${!n:-}" ] && continue
    v=$( { tr '\0' '\n' <"${WICKTRIM_FIRST_ENV:-/proc/1/environ}" | sed -n "s/^$n=//p" | head -1; } 2>/dev/null )
    [ -n "$v" ] && export "$n=$v"
  done
  return 0
}

main() {
  first_env
  MODEL="" STAY=0 SAVED=0 LOOK=0 HOME_DIR="" RENTED=0
  local more=() saves=0 beats=0 update=0 code
  while [ $# -gt 0 ]; do
    case "$1" in
      --stay-on) STAY=1 ;;
      --look) LOOK=1 ;;
      --update) update=1 ;;
      --folder) [ $# -gt 1 ] || die "--folder wants a folder"; HOME_DIR=$2; shift ;;
      --out | --llama) die "$1 is set by this script. Use --folder for the place of everything" ;;
      --beat | --beat=*) beats=1; more+=("$1") ;;
      --save | --save=*) saves=1; more+=("$1") ;;
      *) if [ -z "$MODEL" ] && [ "${1#-}" = "$1" ]; then MODEL=$1; else more+=("$1"); fi ;;
    esac
    shift
  done
  [ -n "$MODEL" ] || die "name a model, like Qwen/Qwen3-0.6B"
  [ -n "$HOME_DIR" ] || { if [ -d /workspace ] && [ -w /workspace ]; then HOME_DIR=/workspace/wicktrim; else HOME_DIR=$HOME/wicktrim; fi; }
  mkdir -p "$HOME_DIR" && HOME_DIR=$(cd "$HOME_DIR" && pwd) || die "can't write to $HOME_DIR"
  [ $beats = 1 ] || more+=(--beat find)   # the best files that others have made of this model, near its size
  VENV=$HOME_DIR/python
  OUT=$HOME_DIR/$(basename "$MODEL" | tr -c 'A-Za-z0-9._\n-' '-')
  if [ -n "${HF_JOB_DISK_GB:-}" ] && [ $saves = 0 ] && [ $LOOK = 0 ]; then
    die "a Hugging Face job keeps nothing when it ends. Add --save yourname/my-model, and --secrets HF_TOKEN before the image's name"
  fi
  [ $LOOK = 1 ] || RENTED=1
  if [ $LOOK = 0 ] && ! safe && [ $STAY = 0 ]; then
    [ $saves = 1 ] || die "this pod has no volume at /workspace, so your file would be lost when it stops. Rent one with a volume of 50 GB or more, or add --save yourname/my-model. With --stay-on it runs as it is, and you stop the pod yourself"
    say "careful: this pod has no volume at /workspace. The finished file is saved to your page, but a run that stops before that has to start over"
  fi
  if [ $LOOK = 0 ] && [ $STAY = 0 ] && [ -n "${RUNPOD_POD_ID:-}" ] && [ -z "${RUNPOD_API_KEY:-}" ]; then
    say "careful: RunPod gave this pod no key of its own (RUNPOD_API_KEY), so it may not be able to switch itself off. Look at your pods page when it is done"
  fi
  if [ $LOOK = 0 ] && [ -n "${RUNPOD_POD_ID:-}" ] && ! on_network; then
    say "careful: this pod has no network volume. Once it is switched off, somebody else may rent its card, and then what is on its disk is hard to get at. A network volume opens on any pod"
  fi
  trap '' HUP   # a closed browser tab or terminal doesn't end the run

  tools
  if [ $update = 0 ] && [ -s "$OUT.began" ]; then
    read -r WICKTRIM_REF LLAMA_REF <"$OUT.began"
    say "this run goes on with the WickTrim it began with (${WICKTRIM_REF:0:7}). --update takes the newest, which may test parts again"
  fi
  again fetch "$WICKTRIM_FROM" "$WICKTRIM_REF" "$HOME_DIR/WickTrim" || die "couldn't get WickTrim"
  # before anything big: can this model work, and is this machine big enough? A run that has started already has its files on the disk
  local here=(--here "$HOME_DIR")
  [ -e "$OUT/work/steps.json" ] || [ "$LOOK" = 1 ] && here=()
  PYTHONPATH=$HOME_DIR/WickTrim/src python3 -m wicktrim look "$MODEL" ${here[@]+"${here[@]}"} </dev/null
  code=$?
  if [ $code != 0 ]; then [ "$LOOK" = 1 ] || switch_off; exit $code; fi
  [ "$LOOK" = 1 ] && exit 0

  code=$(git -C "$HOME_DIR/WickTrim" rev-parse HEAD) && [ -n "$code" ] && echo "$code $LLAMA_REF" >"$OUT.began"
  build_llama
  python_side
  say "everything is in $HOME_DIR. The run's own log is $OUT.log"
  code=$(python3 "$HOME_DIR/WickTrim/src/wicktrim/scripts/cores.py") && code=${code%% *} && [ -n "$code" ] && export OMP_NUM_THREADS="$code" LLAMA_ARG_THREADS="$code"
  "$VENV/bin/wicktrim" make "$MODEL" --out "$OUT" --llama "$HOME_DIR/llama.cpp" ${more[@]+"${more[@]}"} </dev/null >"$OUT.log" 2>&1 &
  local run=$!
  trap 'kill $run 2>/dev/null; wait $run; say "stopped. The same line goes on from here"; exit 130' INT TERM
  tail -n +1 -F --pid=$run "$OUT.log" 2>/dev/null
  wait $run
  code=$?
  trap - INT TERM
  # the full model's saved odds: gigabytes that are of no more use. On a full disk, how it ended could not be written down without this
  find "$OUT/work" -name 'base.kld*' -type f -delete 2>/dev/null
  case $code in
    0) note "done: $OUT"; [ $saves = 1 ] && SAVED=1 ;;
    3) note "ended without a file worth using. The reason is above" ;;
    5) note "stopped at the time limit. The same line with a higher --max-hours goes on from here" ;;
    *) note "the run failed. The reason is above. The same line tries again from there" ;;
  esac
  switch_off
  exit $code
}

main "$@"
