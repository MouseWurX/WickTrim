#!/usr/bin/env python3
"""Read a finished GGUF one matrix at a time, from disk or straight from the web.

    rival_gguf.py FILE_OR_LINK                              its matrices and their types
    rival_gguf.py FILE_OR_LINK --get NAME --out NAME.npy    one matrix, in its own bytes

Another maker's file can be far bigger than this computer's disk or memory. Only the header and the matrices somebody asks for
are read. A file in pieces is given by its first piece (...-00001-of-00003.gguf); the others are found beside it. A Hugging
Face link should name a commit (/resolve/<commit>/...), because makers put new files under old names.
"""

import argparse
import collections
import os
import re
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np

MAGIC = 0x46554747
PLAIN = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}  # how a setting is stored
TEXT, ARRAY = 8, 9
# type: (its number, weights in a block, bytes in a block), as in ggml.c
TYPES = {
    "F32": (0, 1, 4), "F16": (1, 1, 2), "Q4_0": (2, 32, 18), "Q4_1": (3, 32, 20), "Q5_0": (6, 32, 22), "Q5_1": (7, 32, 24),
    "Q8_0": (8, 32, 34), "Q2_K": (10, 256, 84), "Q3_K": (11, 256, 110), "Q4_K": (12, 256, 144), "Q5_K": (13, 256, 176),
    "Q6_K": (14, 256, 210), "IQ2_XXS": (16, 256, 66), "IQ2_XS": (17, 256, 74), "IQ3_XXS": (18, 256, 98),
    "IQ1_S": (19, 256, 50), "IQ4_NL": (20, 32, 18), "IQ3_S": (21, 256, 110), "IQ2_S": (22, 256, 82), "IQ4_XS": (23, 256, 136),
    "I8": (24, 1, 1), "I16": (25, 1, 2), "I32": (26, 1, 4), "I64": (27, 1, 8), "F64": (28, 1, 8), "IQ1_M": (29, 256, 56),
    "BF16": (30, 1, 2), "TQ1_0": (34, 256, 54), "TQ2_0": (35, 256, 66), "MXFP4": (39, 32, 17),
    "NVFP4": (40, 64, 36), "Q1_0": (41, 128, 18), "Q2_0": (42, 64, 18), "F8_E4M3": (43, 1, 1), "PTQ1_0": (143, 128, 28),
}  # fmt: skip
NAMES = {n: t for t, (n, _, _) in TYPES.items()}
PIECE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf(?=$|\?)")
Tensor = collections.namedtuple("Tensor", "name type shape file offset bytes")  # shape as in the header: the width of a row first


def row_bytes(kind, width):
    _, block, size = TYPES[kind]
    if width % block:
        raise ValueError(f"a row of {width} weights can't be {kind}: that takes blocks of {block}")
    return width // block * size


def tensor_bytes(kind, shape):
    return row_bytes(kind, shape[0]) * int(np.prod(shape[1:], dtype=np.int64))


class Disk:
    def __init__(self, path):
        self.path, self.size = path, os.path.getsize(path)

    def read(self, at, n):
        with open(self.path, "rb") as f:
            f.seek(at)
            b = f.read(n)
        if len(b) != n:
            raise OSError(f"{self.path} ends early")
        return b


class Web:
    """a file behind a link, read by ranges. The address a link leads to is kept for half an hour: Hugging Face counts how
    often a link is followed, and answers 429 to a reader that follows it for every range"""

    def __init__(self, link, tries=8, open_=urllib.request.urlopen, sleep=time.sleep):
        self.path, self.tries, self.open, self.sleep = link, tries, open_, sleep
        self.lock, self.to, self.since = threading.Lock(), None, 0.0
        self.size = None
        self.read(0, 4)

    def _get(self, url, at, n):
        with self.open(urllib.request.Request(url, headers={"Range": f"bytes={at}-{at + n - 1}"}), timeout=60) as r:
            if r.status != 206:
                raise OSError(f"{self.path}: the server sends whole files only (it answered {r.status})")
            b, size = r.read(), r.headers.get("Content-Range", "").rpartition("/")[2]
            return b, int(size) if size.isdigit() else None, r.geturl()

    def _first(self, at, n):
        """follow the link once, however many readers wait for it"""
        with self.lock:
            if self.to is None or time.time() - self.since > 1800:
                b, size, to = self._get(self.path, at, n)
                self.size, self.to, self.since = size or self.size, to, time.time()
                return b
        return None

    def read(self, at, n):
        if not n:
            return b""
        for k in range(self.tries):
            wait = min(60, 2**k)
            try:
                b = self._first(at, n)
                if b is None:
                    b = self._get(self.to, at, n)[0]
                if len(b) == n:
                    return b
                why = f"{len(b)} of {n} bytes came"
            except urllib.error.HTTPError as e:
                if e.code in (401, 404, 416):
                    raise OSError(f"{self.path}: the server answered {e.code}") from e
                why, after = f"the server answered {e.code}", e.headers.get("Retry-After", "") if e.headers else ""
                if e.code == 403:  # the address it led to has run out
                    self.to = None
                if after.isdigit():
                    wait = min(300, int(after) + 1)
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                why = str(e)
            except OSError as e:
                if "whole files only" in str(e):
                    raise
                why = str(e)
            if k + 1 < self.tries:
                self.sleep(wait)
        raise OSError(f"{self.path}: {why}, {self.tries} times")


def source(where):
    return Web(where) if re.match(r"https?://", where) else Disk(where)


class Header:
    """the front of a file, read in growing steps"""

    def __init__(self, src, step=1 << 20):
        self.src, self.step, self.b, self.at = src, step, b"", 0

    def take(self, n):
        while self.at + n > len(self.b):
            more = max(self.step, self.at + n - len(self.b))
            if self.src.size is not None:
                more = min(more, self.src.size - len(self.b))
            if more <= 0:
                raise OSError(f"{self.src.path} ends inside its header")
            self.b += self.src.read(len(self.b), more)
            self.step = min(self.step * 2, 16 << 20)
        self.at += n
        return self.b[self.at - n : self.at]

    def num(self, c):
        return struct.unpack("<" + c, self.take(struct.calcsize("<" + c)))[0]

    def text(self):
        return self.take(self.num("Q")).decode("utf-8", "surrogateescape")

    def value(self, kind):
        if kind == TEXT:
            return self.text()
        if kind != ARRAY:
            return self.num(PLAIN[kind])
        of, n = self.num("I"), self.num("Q")
        if of in (TEXT, ARRAY):
            return [self.value(of) for _ in range(n)]
        return list(struct.unpack(f"<{n}{PLAIN[of]}", self.take(n * struct.calcsize("<" + PLAIN[of]))))


def pieces(first):
    m = PIECE.search(first)
    if not m:
        return [first]
    if int(m[1]) != 1:
        raise SystemExit(f"rival_gguf: {first} is piece {int(m[1])}. Give the first piece")
    return [first[: m.start(1)] + f"{i + 1:05d}" + first[m.end(1) :] for i in range(int(m[2]))]


class Gguf:
    """.settings {key: value}, .stored {key: its bytes in the header}, .tensors {name: Tensor} in the file's own order

    missing_ok: a piece that isn't there is left out (its matrices too)"""

    def __init__(self, first, missing_ok=False):
        self.settings, self.stored, self.tensors, self.files, self.alignment = {}, {}, {}, [], 32
        for where in pieces(first):
            try:
                src = source(where)
            except OSError:
                if not missing_ok or not self.files:
                    raise
                continue
            self._read(src, len(self.files))
            self.files.append(src)
        n = self.settings.get("split.tensors.count")
        if n is not None and n != len(self.tensors) and not missing_ok:
            raise SystemExit(f"rival_gguf: {first} should have {n} matrices and has {len(self.tensors)}")

    def _read(self, src, nr):
        h = Header(src)
        if h.num("I") != MAGIC:
            raise SystemExit(f"rival_gguf: {src.path} is not a GGUF")
        version = h.num("I")
        if version not in (2, 3):
            raise SystemExit(f"rival_gguf: {src.path} has GGUF version {version}; this reads 2 and 3")
        nt, nk = h.num("Q"), h.num("Q")
        al, rows = 32, []
        for _ in range(nk):
            a = h.at
            k = h.text()
            v = h.value(h.num("I"))
            if k == "general.alignment":
                al = v
            if nr == 0:
                self.settings[k], self.stored[k] = v, h.b[a : h.at]
        for _ in range(nt):
            name, shape = h.text(), [h.num("Q") for _ in range(h.num("I"))]
            rows.append((name, shape, h.num("I"), h.num("Q")))
        if nr == 0:
            self.alignment = al
        data = -(-h.at // al) * al
        for name, shape, kind, off in rows:
            if kind not in NAMES:
                raise SystemExit(f"rival_gguf: {name} has type number {kind}, which this doesn't know")
            if name in self.tensors:
                raise SystemExit(f"rival_gguf: {name} is there twice")
            t = Tensor(name, NAMES[kind], tuple(shape), nr, data + off, tensor_bytes(NAMES[kind], shape))
            if src.size is not None and t.offset + t.bytes > src.size:
                raise SystemExit(f"rival_gguf: {src.path} ends before {name} does: the file is not whole")
            self.tensors[name] = t

    def chunks(self, name, size=32 << 20, readers=8):
        """a matrix's bytes in order, a few pieces of it in memory at a time"""
        t = self.tensors[name]
        src, at = self.files[t.file], range(0, t.bytes, size)
        get = lambda a: src.read(t.offset + a, min(size, t.bytes - a))
        if len(at) < 2 or isinstance(src, Disk):
            yield from map(get, at)
            return
        with ThreadPoolExecutor(readers) as pool:
            wait = collections.deque()
            for a in at:
                wait.append(pool.submit(get, a))
                if len(wait) >= readers:
                    yield wait.popleft().result()
            while wait:
                yield wait.popleft().result()

    def raw(self, name):
        """its bytes: uint8 [slowest dimension first, ..., bytes of a row]"""
        t = self.tensors[name]
        out, p = np.empty(t.bytes, np.uint8), 0
        for b in self.chunks(name):
            out[p : p + len(b)] = np.frombuffer(b, np.uint8)
            p += len(b)
        return out.reshape(*reversed(t.shape[1:]), -1)

    def rows(self, name, first, count):
        """some rows of it, counted through all the slower dimensions: uint8 [count, bytes of a row]"""
        t = self.tensors[name]
        n = row_bytes(t.type, t.shape[0])
        if first < 0 or (first + count) * n > t.bytes:
            raise IndexError(f"{name} has {t.bytes // n} rows")
        return np.frombuffer(self.files[t.file].read(t.offset + first * n, count * n), np.uint8).reshape(count, n)

    def values(self, name, first=0, count=None):
        """rows as float32, opened by gguf-py"""
        import gguf

        t = self.tensors[name]
        q = self.rows(name, first, t.bytes // row_bytes(t.type, t.shape[0]) - first if count is None else count)
        return gguf.quants.dequantize(q, gguf.GGMLQuantizationType[t.type])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file")
    ap.add_argument("--get", help="the matrix to fetch")
    ap.add_argument("--out", help="where to put it (.npy)")
    a = ap.parse_args()
    if bool(a.get) != bool(a.out):
        sys.exit("rival_gguf: --get and --out go together")
    g = Gguf(a.file)
    if a.get:
        if a.get not in g.tensors:
            sys.exit(f"rival_gguf: no matrix {a.get}")
        with open(a.out, "wb") as f:
            np.save(f, g.raw(a.get))
        return
    for t in g.tensors.values():
        print(t.name, t.type, "x".join(map(str, t.shape)), t.bytes, sep="\t")
    by = collections.Counter()
    for t in g.tensors.values():
        by[t.type] += t.bytes
    print(f"rival_gguf: {len(g.tensors)} matrices, " + ", ".join(f"{k} {v / 1e9:.2f} GB" for k, v in by.most_common()), file=sys.stderr)


if __name__ == "__main__":
    main()
