#!/usr/bin/env python3
"""List the type of every tensor in a GGUF file, on disk or on the web, without loading the weights.

    python tools/gguf_types.py model.gguf
    python tools/gguf_types.py https://huggingface.co/OWNER/REPO/resolve/COMMIT/model.gguf

Prints "name<tab>type" lines, like the lists in runs/*/types. For a web address only the first few megabytes are read."""

import struct
import sys
import urllib.request

# the type numbers in ggml.h
TYPES = {
    0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0", 10: "q2_k", 11: "q3_k", 12: "q4_k", 13: "q5_k",
    14: "q6_k", 16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs", 19: "iq1_s", 20: "iq4_nl", 21: "iq3_s", 22: "iq2_s", 23: "iq4_xs",
    24: "i8", 25: "i16", 26: "i32", 27: "i64", 28: "f64", 29: "iq1_m", 30: "bf16", 34: "tq1_0", 35: "tq2_0", 39: "mxfp4", 42: "q2_0",
}  # fmt: skip
PLAIN = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


class Reader:
    """the front of a file, read a piece at a time as far as it is needed"""

    def __init__(self, where):
        self.where, self.data, self.at = where, b"", 0
        self.file = None if where.startswith("https://") else open(where, "rb")

    def take(self, n):
        while len(self.data) < self.at + n:
            size = max(4 << 20, self.at + n - len(self.data))
            if self.file:
                more = self.file.read(size)
            else:
                first = len(self.data)
                ask = urllib.request.Request(self.where, headers={"Range": f"bytes={first}-{first + size - 1}"})
                with urllib.request.urlopen(ask) as r:
                    if r.status != 206:
                        sys.exit("gguf_types: this server does not send parts of a file")
                    more = r.read()
            if not more:
                sys.exit(f"gguf_types: {self.where} ends inside its header")
            self.data += more
        self.at += n
        return self.data[self.at - n : self.at]

    def number(self, kind):
        return struct.unpack("<" + kind, self.take(struct.calcsize(kind)))[0]

    def text(self):
        return self.take(self.number("Q")).decode("utf-8", "replace")

    def skip_value(self, kind):
        if kind == 8:
            self.take(self.number("Q"))
        elif kind == 9:
            inner, n = self.number("I"), self.number("Q")
            if inner in PLAIN:
                self.take(n * struct.calcsize(PLAIN[inner]))
            else:
                for _ in range(n):
                    self.skip_value(inner)
        else:
            self.take(struct.calcsize(PLAIN[kind]))


def tensor_types(where):
    """{tensor name: type name} for a path or an https address"""
    r = Reader(where)
    if r.take(4) != b"GGUF":
        sys.exit(f"gguf_types: {where} is not a GGUF file")
    r.number("I")  # version
    tensors, settings = r.number("Q"), r.number("Q")
    for _ in range(settings):
        r.text()
        r.skip_value(r.number("I"))
    out = {}
    for _ in range(tensors):
        name = r.text()
        for _ in range(r.number("I")):
            r.number("Q")  # sizes
        kind = r.number("I")
        r.number("Q")  # where its data starts
        out[name] = TYPES.get(kind, f"type {kind}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for name, kind in tensor_types(sys.argv[1]).items():
        print(f"{name}\t{kind}")
