"""The command line: wicktrim check, wicktrim make, wicktrim compare."""
import argparse
import importlib.util
import os
import sys
import tempfile

from . import __version__


def check(a):
    from . import core
    from .llama import Llama
    ok = True
    def row(good, what, fix=""):
        nonlocal ok
        ok = ok and good
        if a.progress:
            return core.tell(check=what, ok=good, fix="" if good else fix.replace("\n        ", "\n"))
        print(f"{'ok     ' if good else 'MISSING'} {what}" + (f"\n        {fix}" if fix and not good else ""))
    row(sys.version_info >= (3, 10), f"Python {sys.version.split()[0]}", "Python 3.10 or newer is needed.")
    for m in ("torch", "transformers", "numpy", "safetensors", "huggingface_hub", "accelerate"):
        row(importlib.util.find_spec(m) is not None, m, f"pip install {m}")
    ll = Llama(a.llama)
    steps = ["git clone https://github.com/ggml-org/llama.cpp",
             "cmake -S llama.cpp -B llama.cpp/build -DCMAKE_BUILD_TYPE=Release",
             "cmake --build llama.cpp/build -j --config Release"]
    row(not ll.missing(), f"llama.cpp in {ll.root}", "\n        ".join([
        f"Not found: {', '.join(ll.missing())}. Get and build it (with an NVIDIA card, add -DGGML_CUDA=ON to the second line):",
        *steps, "Then choose its folder below." if a.progress else "Then name its folder with --llama."]))
    row(bool(core.folder()), "WickTrim's own scripts")
    gone = ll.compiler_missing()
    row(not gone, "a C++ compiler (g++) and llama.cpp's source, to test every part of the model", gone or "")
    if importlib.util.find_spec("torch"):
        from .make import cards, ram
        mem = cards()
        if a.progress:
            core.tell(room=(sum(mem) / 1.25 if mem else (ram() or 0) / 2.5), card=bool(mem))
        elif mem:
            print(f"        graphics memory: {', '.join(f'{x / 1e9:.0f} GB' for x in mem)}. Models up to about {sum(mem) / 1.25e9:.0f} GB on disk will fit.")
        else:
            print(f"        no graphics card PyTorch can use: this will run on the processor, for models up to about {(ram() or 0) / 2.5e9:.0f} GB on disk, slowly.")
    if not a.progress:
        print("Ready." if ok else "Fix the lines marked MISSING, then run this again.")
    return 0 if ok else 1


def look(a):
    from . import look as l
    info = l.model(a.model, a.llama or os.environ.get("LLAMA_CPP"), os.environ.get("HF_TOKEN"))
    try:
        machines = l.rentals(info) if not info["no"] else ()
    except (OSError, ValueError, KeyError):   # only a hint: the look is as good without it
        machines = ()
    print("\n".join(l.words(info, a.model, l.default_size(info["weights"]), machines)))
    if a.here and not info["no"]:
        import shutil
        from . import disk
        from .scripts.cores import memory
        gone = l.room(info, l.cards_here(), memory(), free := shutil.disk_usage(a.here).free)
        if free >= info["disk"] and not disk.takes(a.here, info["disk"]):
            gone.append(f"it needs {info['disk'] / 1e9:.0f} GB of free disk, and {a.here} can't take that much: its volume has a limit below what the system counts as free")
        print("This computer is big enough." if not gone else "This computer is too small:\n" + "\n".join(f"  - {x}" for x in gone))
        return 3 if gone else 0
    return 3 if info["no"] else 0


def make(a):
    """--save is checked before the run and used after it"""
    from . import save
    where = save.place(a.save)
    if where:
        from huggingface_hub import HfApi
        save.ready(where, api := HfApi())
    search = a.beat == ["find"]
    if not a.size and not a.beat or search:
        from . import look as l
        seen = l.model(a.model, a.llama or os.environ.get("LLAMA_CPP"), os.environ.get("HF_TOKEN"))
    if not a.size and (not a.beat or search):
        a.size = l.default_size(seen["weights"])
        if not a.progress:
            print(f"size: {a.size}{' bits' if len(a.size) == 1 else ''}, picked for you. --size sets another")
    if search:
        from . import rivals
        a.beat, say = None, (lambda *_: None) if a.progress else print
        if os.path.isdir(a.model) or seen["sees"]:   # which picture reader goes with a file can't be told from its page
            say("looking for files to beat works for models on Hugging Face that can't see. Only llama.cpp's own files are there to beat. Name others with --beat")
        elif found := rivals.find(a.model, a.size, seen["weights"], os.path.join(os.path.abspath(a.out), "work"), os.environ.get("HF_TOKEN"), say=say):
            a.beat, a.size, a.found_near = found, None, a.size
    info = {}
    code = run(a, info)
    if where and info:
        at = save.send(where, a.out, info, api)
        print(f"Saved to {at}. Only you can see it") if not a.progress else None
    return code


def run(a, info):
    from . import core
    from .gate import Stopped
    from .limit import OVER, Over
    from .make import make

    def go(*args, **kw):
        """a full disk also swallows the line that says so: make room first, then say why"""
        from . import disk
        work = os.path.join(os.path.abspath(a.out), "work")
        try:
            return make(*args, **kw)
        except (Stopped, Over):
            disk.clear(work)
            raise
        except (Exception, SystemExit) as e:
            full = not disk.takes(work, 2 ** 28) if os.path.isdir(work) else False
            disk.clear(work)
            if full:
                raise SystemExit(f"wicktrim: the disk is full. Everything measured so far is kept. Make room in {work}, or take a bigger volume, and run this again.\n{e}") from e
            raise
    if a.progress:
        core.stop_with_parent()
        try:
            info.update(go(a, say=lambda *_: None, tell=core.tell))
        except Stopped as e:
            core.tell(lost=str(e.code))
            return 3
        except Over as e:
            core.tell(failed=str(e.code))
            return OVER
        except SystemExit as e:
            core.tell(failed=str(e.code).removeprefix("wicktrim: "))
            return 1
        except Exception as e:
            import traceback
            traceback.print_exc()
            core.tell(failed=f"{type(e).__name__}: {e}")
            return 1
        core.tell(finished=True)
        return 0
    try:
        info.update(go(a))
        return 0 if info["verdict"] in ("better", "slower", "tie") else 3
    except Stopped as e:
        print(f"\n{e.code}")
        return 3
    except Over as e:
        print(f"\n{e.code}")
        return OVER


def compare(a):
    from . import measure, text
    from .llama import Llama
    ll = Llama(a.llama)
    names = {}
    for f in a.files:
        n = os.path.splitext(os.path.basename(f))[0]
        if n in names or not os.path.isfile(f):
            raise SystemExit(f"wicktrim: {'two files are named ' + n if n in names else 'no file ' + f}")
        names[n] = f
    # llama-perplexity needs a text of two windows at least; a word piece is under 6 letters in most languages
    size = os.path.getsize(a.text) if a.text and os.path.isfile(a.text) else None
    if a.text and (size or 0) < 6144:
        raise SystemExit(f"wicktrim: {a.text} is {'too short to test on: give 6 KB or more' if size is not None else 'not a file'}")
    ctx = 2048 if size is None or size >= 24576 else 512
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.out) as d:
        t = a.text or text.wikitext(os.path.join(d, "text"))["test"]
        r = measure.kld(ll, a.full, t, names, d, 32, ctx, "compare")
    print("KLD (lower is closer)   same next word   file")
    for n, v in sorted(r.items(), key=lambda x: x[1]["kld"]):
        print(f"{v['kld']:.4f} +- {v['pm']:.4f}        {v['same_top'] or 0:5.1f}%           {n}")
    return 0


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(errors="replace", line_buffering=True)
    p = argparse.ArgumentParser(prog="wicktrim", description="Squeeze a model to an exact size as a plain GGUF, spending the bytes where they matter most.")
    p.add_argument("--version", action="version", version=__version__)
    s = p.add_subparsers(dest="cmd", required=True)
    llama = dict(metavar="FOLDER", help="your built llama.cpp folder (default: the LLAMA_CPP variable, then ./llama.cpp)")
    c = s.add_parser("check", help="see whether this computer has what a run needs"); c.add_argument("--llama", **llama); c.set_defaults(fn=check)
    o = s.add_parser("look", help="see what a run on a model would need, before anything is downloaded")
    o.add_argument("model", help="a Hugging Face name or a folder"); o.add_argument("--here", metavar="FOLDER", help="also see whether this computer is big enough, with the work in FOLDER")
    o.add_argument("--llama", **llama); o.set_defaults(fn=look)
    m = s.add_parser("make", help="make a file from a Hugging Face model")
    m.add_argument("model", help="a Hugging Face name (Qwen/Qwen3-0.6B) or a folder with the original weights")
    m.add_argument("--size", help="bits (2, 3, 4, 5, 6), a file size (14GB) or a llama.cpp type (IQ3_XXS). Leave it out with --beat. Without either, the size that fits a 16 GB card, or 4 bits if that is smaller")
    m.add_argument("--out", required=True, help="folder for the file and its report")
    m.add_argument("--prompts", help="your own prompts, one a line (or .jsonl): the model answers them, and those answers count as much as each public text when every part is tested and priced. The rounding is fitted to them too")
    m.add_argument("--text", help="folder with wiki-train.txt, wiki-valid.txt, wiki-test.txt, the same three for code, medicine, science and math, and tools-train.json, long-train.json and so on, to use other text or work offline")
    m.add_argument("--beat", metavar="FILE.gguf", nargs="+", help="other makers' files of this model, all of one size, that yours has to beat, besides llama.cpp's own. Yours gets the same size. The run stops before the rounding if its plan does not beat it. The word find in place of files looks for up to three on Hugging Face, near --size")
    m.add_argument("--beat-eye", metavar="MMPROJ.gguf", nargs="+", help="for a model that can see: the picture reader (mmproj) that goes with each file in --beat, in the same order. They count for the size. Without this, those files are read with the full 16-bit one")
    m.add_argument("--max-hours", type=float, help="stop after this many hours, or sooner if the first tests show that it can't be done in that time. What is done is kept")
    m.add_argument("--price", type=float, metavar="DOLLARS", help="what this computer costs an hour, to say what the run will cost")
    m.add_argument("--save", metavar="NAME/REPO", help="copy the finished file and its report to this Hugging Face page of yours, made private. Needs your token in HF_TOKEN")
    m.add_argument("--llama", **llama); m.set_defaults(fn=make)
    k = s.add_parser("compare", help="measure how close GGUF files are to the full model")
    k.add_argument("full", help="the full model as a GGUF (BF16 or F16)"); k.add_argument("files", nargs="+")
    k.add_argument("--text", help="a text file to test on (default: wikitext-2's test part)")
    k.add_argument("--out", help="where to put temporary files: the full model's odds can take 10 GB or more"); k.add_argument("--llama", **llama); k.set_defaults(fn=compare)
    for x in (c, m):
        x.add_argument("--progress", action="store_true", help=argparse.SUPPRESS)   # one line of JSON for each thing that happens, for the desktop app
    a = p.parse_args(argv)
    if a.fn is make and a.beat_eye and (not a.beat or a.beat == ["find"]):
        m.error("--beat-eye goes with --beat")
    if a.fn is make and a.size and a.beat and a.beat != ["find"]:
        m.error("give --size or --beat, not both: the file to beat sets the size")
    from . import core
    core.stop_on_signals()
    return a.fn(a)
