"""Downloads that don't give up. On a rented machine the line drops, and many people share one address, so a server asks for patience (429). A run must not end over that."""
import http.client
import os
import time
import urllib.error
import urllib.request

WAITS = (5, 10, 20, 40, 60, 120, 240, 300, 300)   # seconds between tries, about 18 minutes in all
PASSING = (408, 425, 429, 500, 502, 503, 504)     # the server's answers that pass
OURS = (13, 28, 30, 122)                          # no right to write, disk full, read-only, over the quota: trying again doesn't help


def passes(e):
    """may the same download work a little later?"""
    code = getattr(e, "code", None) if isinstance(e, urllib.error.HTTPError) else getattr(getattr(e, "response", None), "status_code", None)
    if code is not None:
        return code in PASSING
    if getattr(e, "errno", None) in OURS or type(e).__name__ == "LocalTokenNotFoundError":
        return False
    return isinstance(e, (OSError, http.client.HTTPException)) or type(e).__module__.split(".")[0] in ("httpx", "httpcore", "requests", "urllib3")


def patience(e):
    """seconds that the server asks for"""
    h = getattr(e, "headers", None) or getattr(getattr(e, "response", None), "headers", None) or {}
    v = str(h.get("Retry-After") or "")
    return min(600, int(v)) if v.isdigit() else 0


def again(do, what="a download", say=print, sleep=None):
    """do(), again and again while its fault is one that passes"""
    for wait in (*WAITS, None):
        try:
            return do()
        except Exception as e:
            if wait is None or not passes(e):
                raise
            wait = max(wait, patience(e))
            say(f"  {what} stopped ({str(e).splitlines()[0][:160] if str(e) else type(e).__name__}). Trying again in {wait} seconds")
        (sleep or time.sleep)(wait)


def read(url, part=None, token=None, say=print):
    """the bytes of a file on the web, or of its `part` (first, last)"""
    def one():
        q = urllib.request.Request(url, headers={"User-Agent": "wicktrim", **({"Range": f"bytes={part[0]}-{part[1]}"} if part else {})})
        t = token or os.environ.get("HF_TOKEN")
        if t and url.startswith("https://huggingface.co/"):   # not to the address that it leads on to
            q.add_unredirected_header("Authorization", f"Bearer {t}")
        with urllib.request.urlopen(q, timeout=60) as r:
            if part and r.status != 206:
                raise ValueError(f"{url} doesn't answer with a part of the file")
            b = r.read()
            size = r.headers.get("Content-Length")
        if size and size.isdigit() and len(b) != int(size):
            raise OSError(f"{len(b)} of {size} bytes came")
        return b
    return again(one, url.split("?")[0].rsplit("/", 1)[-1], say)
