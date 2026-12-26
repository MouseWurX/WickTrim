"""How much disk is really left, and what can go when it is not enough."""
import glob
import os
import shutil
import subprocess


def takes(folder, n):
    """can this folder hold n more bytes? Asked by holding them for a moment: a rented machine's volume can have a limit that the system's own count of
    free bytes doesn't show. Where a disk can't be asked that way, the count is all there is"""
    if shutil.disk_usage(folder).free < n:
        return False
    f = os.path.join(folder, ".wicktrim-room")
    try:
        r = subprocess.run(["fallocate", "-l", str(int(n)), f], capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"})
        return not (r.returncode and ("No space" in r.stderr or "quota" in r.stderr))
    except OSError:   # no such program: Windows, Mac
        return True
    finally:
        if os.path.exists(f):
            os.remove(f)


def odds(words, vocab):
    """bytes of the full model's odds for these .words files, the biggest of them: 2 for every word of the vocabulary, at the second half of every piece"""
    from .scripts.words import load
    return max(2 * (vocab + 4) * k * (n - 1 - n // 2) for k, n in (load(f)[0].shape for f in words))


def clear(work):
    """the full model's saved odds, 5 to 20 GB a text: they are made again when they are needed, and nothing else in the work folder is"""
    for d in ("kld-*", os.path.join("gate", "scores", "*")):
        for f in glob.glob(os.path.join(glob.escape(work), d, "base.kld*")):
            os.remove(f)
