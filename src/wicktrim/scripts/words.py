#!/usr/bin/env python3
"""Cut texts into pieces of words, once, so that every reader sees the same ones: the part tests, the whole plans and the finished files.

    words.py turn  --model HF_DIR --out turn.json
    words.py cut   --model HF_DIR --out DIR [--turn turn.json] NAME=FILE:WORDS:PIECES ...

A chat model is asked to answer in a turn of its own, and some read plain text outside of one as if it were noise: Hy4.1 flash guesses raw Wikipedia
with a perplexity of 32, and 6 to 11 inside a turn. There, the costs of single parts did not add up to what whole files cost, and inside a turn they
did better. So with --turn, every piece starts as the model's answer to "Say something.", as its own chat template writes it, with thinking off.

FILE is plain text, or a .json list of [prompt as the template writes it, the model's answer]: those are laid end to end, and only the answers count.
The pieces of a plain text are spread evenly over it and start at the start of a line. A piece's opening (the turn, and the first words after it, which
nothing before them helps to guess) is read but not counted.

A .words file: "WICKWORD", then as 32-bit whole numbers the words a piece, the pieces, and all words; then one byte a word: 1 when the guess made
after this word counts."""

import argparse, json, os, re, struct, sys

import numpy as np

WARM = 32  # words of a piece that are read before any guess counts
ASK = "Say something."


def save(path, ids, count):
    ids, count = np.asarray(ids, "<i4"), np.asarray(count, np.uint8)
    with open(path + ".part", "wb") as f:
        f.write(b"WICKWORD" + struct.pack("<ii", ids.shape[1], ids.shape[0]) + ids.tobytes() + count.tobytes())
    os.replace(path + ".part", path)


def load(path):
    """-> (ids, counted), a row a piece"""
    with open(path, "rb") as f:
        b = f.read()
    if b[:8] != b"WICKWORD":
        sys.exit(f"words: {path} is not a .words file")
    n, k = struct.unpack("<ii", b[8:16])
    ids = np.frombuffer(b, "<i4", n * k, 16).reshape(k, n)
    return ids, np.frombuffer(b, np.uint8, n * k, 16 + 4 * n * k).reshape(k, n).astype(bool)


def tokenizer(model):
    from transformers import AutoTokenizer

    if json.load(open(os.path.join(model, "config.json"), encoding="utf-8")).get("model_type") == "dory2":
        import dory2

        return dory2.tokenizer(model)
    return AutoTokenizer.from_pretrained(model)


def turn(tok):
    """{"before", "after"}: what the model's template writes around an answer to a plain question. None for a model without a template"""
    if not getattr(tok, "chat_template", None):
        return None
    ask = [{"role": "user", "content": ASK}]
    write = lambda m, **k: tok.apply_chat_template(m, tokenize=False, enable_thinking=False, **k)
    before = write(ask, add_generation_prompt=True)
    if m := re.search(r"<(\w*think\w*)>\s*$", before):  # it opens a thought whatever it is asked: close it
        before += f"\n</{m[1]}>\n\n"
    whole = write(ask + [{"role": "assistant", "content": "WICKTRIM"}])
    return {"before": before, "after": whole.split("WICKTRIM", 1)[1] if "WICKTRIM" in whole else ""}


def ids_of(tok, s):
    return list(tok(s, add_special_tokens=False).input_ids)


def opening(tok, t):
    if t:
        return ids_of(tok, t["before"])
    first = tok("a").input_ids
    return [tok.bos_token_id] if tok.bos_token_id is not None and first and first[0] == tok.bos_token_id else []


def plain(tok, text, n, pieces, start):
    """evenly spread pieces, each `start` and then text"""
    need = n - len(start)
    if need <= 2 * WARM:
        sys.exit("words: a piece is too short for the model's own chat turn")
    for k in range(pieces, 0, -1):
        rows = []
        for i in range(k):
            a, b = len(text) * i // k, len(text) * (i + 1) // k
            if i:
                a = text.find("\n", a, b) + 1 or a
            got = ids_of(tok, text[a : min(b, a + 16 * need)])
            if len(got) < need:
                break
            rows.append(start + got[:need])
        if len(rows) == k:
            count = np.zeros((k, n), bool)
            count[:, len(start) + WARM - 1 : n - 1] = True
            return rows, count
    sys.exit("words: the text is shorter than one piece")


def talks(tok, pairs, n, pieces):
    """prompts and answers end to end, cut into pieces. Only the words of the answers count"""
    ids, count = [], []
    for q, a in pairs:
        q, a = ids_of(tok, q), ids_of(tok, a)
        ids += q + a
        count += [False] * (len(q) - 1) + [True] * len(a) + [False]  # the guess of an answer's word is made at the word before it
    k = min(pieces, len(ids) // n)
    if k < 1:
        sys.exit("words: the answers are shorter than one piece")
    ids, count = np.array(ids[: k * n]).reshape(k, n), np.array(count[: k * n]).reshape(k, n)
    count[:, :WARM] = count[:, -1] = False
    return ids, count


def cut(tok, path, n, pieces, t):
    with open(path, encoding="utf-8") as f:
        return talks(tok, json.load(f), n, pieces) if path.endswith(".json") else plain(tok, f.read(), n, pieces, opening(tok, t))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest="cmd", required=True)
    P = {x: s.add_parser(x) for x in ("turn", "cut")}
    for p in P.values():
        p.add_argument("--model", required=True)
        p.add_argument("--out", required=True)
    P["cut"].add_argument("--turn")
    P["cut"].add_argument("text", nargs="+", metavar="NAME=FILE:WORDS:PIECES")
    a = ap.parse_args()
    tok = tokenizer(a.model)
    if a.cmd == "turn":
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(turn(tok), f)
        return
    t = json.load(open(a.turn, encoding="utf-8")) if a.turn else None
    os.makedirs(a.out, exist_ok=True)
    for x in a.text:
        name, rest = x.split("=", 1)
        path, n, k = rest.rsplit(":", 2)
        ids, count = cut(tok, path, int(n), int(k), t)
        save(os.path.join(a.out, name + ".words"), ids, count)
        print(f"words: {name}: {len(ids)} pieces of {n}, {int(np.sum(count)):,} words count" + (", inside the model's own chat turn" if t and not path.endswith(".json") else ""), flush=True)


if __name__ == "__main__":
    main()
