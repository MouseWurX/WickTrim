#!/usr/bin/env python3
"""Cut texts into pieces of words, once, so that every reader sees the same ones: the part tests, the whole plans and the finished files.

    words.py turn  --model HF_DIR --out turn.json
    words.py chats --model HF_DIR --out OUT.json CHATS.json        only written the way the model's template does: a list of [prompt, answer] for each
    words.py ask   --model HF_DIR --out OUT.looks ASK.json         questions about pictures, a list of [picture, question], as the model's template writes them
    words.py cut   --model HF_DIR --out DIR [--turn turn.json] NAME=FILE:WORDS:PIECES ...

A chat model is asked to answer in a turn of its own, and some read plain text outside of one as if it were noise: Hy4.1 flash guesses raw Wikipedia
with a perplexity of 32, and 6 to 11 inside a turn. There, the costs of single parts did not add up to what whole files cost, and inside a turn they
did better. So with --turn, every piece starts as the model's answer to "Say something.", as its own chat template writes it, with thinking off.

FILE is plain text, or a .json list of [prompt as the template writes it, the model's answer]: those are laid end to end, and only the answers count.
Or a .json list of {"messages", "tools"}: chats in which the assistant may call functions. The model's own template writes them, and only what the assistant says or calls counts.
The pieces of a plain text are spread evenly over it and start at the start of a line. A piece's opening (the turn, and the first words after it, which
nothing before them helps to guess) is read but not counted.

A .words file: "WICKWORD", then as 32-bit whole numbers the words a piece, the pieces, and all words; then one byte a word: 1 when the guess made
after this word counts.

A .looks file: "WICKLOOK", how many pieces, then for each the picture's path, the prompt with <__media__> where the picture goes, and the answer, each
behind its length. part_sweep.cpp fills in the answers and reads them."""

import argparse, json, os, re, shutil, struct, sys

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


def scored(path):
    """how many times more words llama-perplexity counts than it should: it takes the second half of every piece, and what part_sweep's odds file marks as
    not to be guessed adds nothing there, but is in its mean"""
    count = load(path)[1]
    half = count[:, count.shape[1] // 2 : -1]
    if not half.any():
        sys.exit(f"words: nothing counts in the second halves of {path}")
    return half.size / int(half.sum())


def make_room(base):
    """the full model's odds take 5 to 10 GB a text: they go when the disk has no room for the next ones, and are read again if they are asked for again"""
    if os.path.isfile(base) and shutil.disk_usage(os.path.dirname(base)).free < 2 * os.path.getsize(base):
        os.remove(base)


def tokenizer(model):
    from transformers import AutoTokenizer

    if json.load(open(os.path.join(model, "config.json"), encoding="utf-8")).get("model_type") == "dory2":
        import dory2

        return dory2.tokenizer(model)
    tok = AutoTokenizer.from_pretrained(model)
    p = os.path.join(model, "chat_template.json")   # some models that can see keep their template beside the tokenizer
    if not getattr(tok, "chat_template", None) and os.path.isfile(p):
        tok.chat_template = json.load(open(p, encoding="utf-8"))["chat_template"]
    return tok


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


def talks(tok, said, n, pieces):
    """prompts and answers end to end, cut into pieces. Only the words of the answers count"""
    ids, count = [], []
    for q, a in said:
        q, a = ids_of(tok, q), ids_of(tok, a)
        ids += q + a
        count += [False] * (len(q) - 1) + [True] * len(a) + [False]  # the guess of an answer's word is made at the word before it
    k = min(pieces, len(ids) // n)
    if k < 1:
        sys.exit("words: the answers are shorter than one piece")
    ids, count = np.array(ids[: k * n]).reshape(k, n), np.array(count[: k * n]).reshape(k, n)
    count[:, :WARM] = count[:, -1] = False
    return ids, count


def deep(tok, L, n, pieces):
    """the first n words of long chats, a chat a piece. Only what the assistant says in the second half counts: by then it has read n/2 words or more. The
    chats in which it says most there are taken"""
    rows = []
    for one in L:
        try:
            i, c = talks(tok, one, n, 1)
        except SystemExit:  # shorter than a piece
            continue
        c[:, : n // 2] = False
        rows.append((i[0], c[0]))
    rows = sorted((r for r in rows if r[1].any()), key=lambda r: -int(r[1].sum()))[:pieces]
    if not rows:
        sys.exit("words: no chat is long enough for one piece")
    return np.array([i for i, _ in rows]), np.array([c for _, c in rows])


SEEN = "<__media__>"   # llama.cpp's mark for a picture


def ask_about(tok, q):
    """a question about a picture as the model's template writes it, with thinking off. The picture goes in as a piece of text, as llama.cpp does it"""
    for say in ([{"type": "text", "text": SEEN}, {"type": "text", "text": q}], f"{SEEN}\n{q}"):
        try:
            p = tok.apply_chat_template([{"role": "user", "content": say}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:  # templates raise whatever they like
            continue
        if p.count(SEEN) == 1 and p.count(q) == 1:
            if m := re.search(r"<(\w*think\w*)>\s*$", p):
                p += f"\n</{m[1]}>\n\n"
            bos = getattr(tok, "bos_token", None)   # llama.cpp puts it there itself
            return p.removeprefix(bos) if bos else p
    return f"User: {SEEN}\n{q}\n\nAssistant:"


def save_looks(path, rows):
    """rows: (picture, prompt, answer)"""
    with open(path + ".part", "wb") as f:
        f.write(b"WICKLOOK" + struct.pack("<I", len(rows)))
        for x in (x.encode() for r in rows for x in r):
            f.write(struct.pack("<I", len(x)) + x)
    os.replace(path + ".part", path)


def load_looks(path):
    with open(path, "rb") as f:
        b = f.read()
    if b[:8] != b"WICKLOOK":
        sys.exit(f"words: {path} is not a .looks file")
    n, at, out = struct.unpack("<I", b[8:12])[0], 12, []
    for _ in range(3 * n):
        w = struct.unpack("<I", b[at : at + 4])[0]
        out.append(b[at + 4 : at + 4 + w].decode("utf-8", "replace"))
        at += 4 + w
    return [tuple(out[i : i + 3]) for i in range(0, 3 * n, 3)]


MARK = "WICKTRIM"
CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.S)
SAID = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def spoken(M):
    """messages as templates want them: every call and every answer apart from the words, and by the same number"""
    out, asked = [], []
    for m in M:
        if m["role"] == "assistant" and (calls := CALL.findall(m["content"])):
            asked = [f"call{len(out):02d}{k:03d}" for k in range(len(calls))]
            c = [{"id": i, "type": "function", "function": {k: json.loads(x)[k] for k in ("name", "arguments")}} for i, x in zip(asked, calls)]
            out.append({"role": "assistant", "content": CALL.sub("", m["content"]).strip(), "tool_calls": c})
        elif m["role"] == "tool":
            back = SAID.findall(m["content"]) or [m["content"]]
            back = back if len(back) <= len(asked) else ["\n".join(back)]
            out += [{"role": "tool", "tool_call_id": i, "content": x} for i, x in zip(asked or ["call00000"], back)]
        else:
            out.append(m)
    return out


def chat(tok, c):
    """a chat -> [(what stands before the assistant's words, its words)], as the model's template writes them"""
    write = lambda m, **k: tok.apply_chat_template(m, tools=c["tools"], tokenize=False, enable_thinking=False, **k)
    M, out, last = spoken(c["messages"]), [], None
    for k, m in enumerate(M):
        if m["role"] != "assistant":
            continue
        ask, told = write(M[:k], add_generation_prompt=True), "".join(q + a for q, a in out)
        if ask.startswith(told):  # what is new since the assistant last spoke
            q = ask[len(told) :]
        else:  # some templates write older turns differently: a mark then shows where its last words end
            q = write(M[:last] + [{"role": "assistant", "content": MARK}] + M[last + 1 : k], add_generation_prompt=True).rsplit(MARK, 1)[1]
        whole, blank = write(M[: k + 1]), write(M[:k] + [{"role": "assistant", "content": MARK}])
        a = whole[len(os.path.commonprefix([whole, ask])) :]
        after = blank.rsplit(MARK, 1)[1]
        a = a[: len(a) - len(after)] if after and a.endswith(after) else a
        if a.strip():
            out.append((q, a))
            last = k
    return out[:-1] + [(out[-1][0], out[-1][1] + after)] if out else out


def by_hand(c):
    """the same for a model without a template, or whose template has no place for functions"""
    out, q = [], "Functions you can call, by writing <tool_call>{...}</tool_call>:\n" + json.dumps(c["tools"]) + "\n\n"
    for m in c["messages"]:
        if m["role"] == "assistant":
            out.append((q + "Assistant: ", m["content"])); q = "\n\n"
        else:
            q += {"user": "User: ", "tool": ""}.get(m["role"], "") + m["content"] + "\n\n"
    return out


def written(tok, L):
    """chats -> for each, [(what stands before the assistant's words, its words)]"""
    out, plain = [], 0
    for c in L:
        try:
            one = chat(tok, c)
            # the template must have written the list of functions and the calls, or it left them out
            read, said = "".join(q for q, _ in one), "".join(a for _, a in one)
            called = [x["function"]["name"] for m in spoken(c["messages"]) for x in m.get("tool_calls", [])]
            if any(x["function"]["name"] not in read for x in c["tools"]) or any(n not in said for n in called):
                raise ValueError
        except Exception:  # templates raise whatever they like
            one, plain = by_hand(c), plain + 1
        out.append(one)
    if plain:
        print(f"words: {plain} of {len(L)} chats with tool calls are written plainly: the model's template has no place for them", flush=True)
    return out


def pairs(tok, L):
    return [p for one in written(tok, L) for p in one] if L and isinstance(L[0], dict) else L


def cut(tok, path, n, pieces, t):
    with open(path, encoding="utf-8") as f:
        if os.path.basename(path).startswith("long-"):
            return deep(tok, written(tok, json.load(f)), n, pieces)
        return talks(tok, pairs(tok, json.load(f)), n, pieces) if path.endswith(".json") else plain(tok, f.read(), n, pieces, opening(tok, t))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = ap.add_subparsers(dest="cmd", required=True)
    P = {x: s.add_parser(x) for x in ("turn", "chats", "ask", "cut")}
    for p in P.values():
        p.add_argument("--model", required=True)
        p.add_argument("--out", required=True)
    P["chats"].add_argument("chats")
    P["ask"].add_argument("asked")
    P["cut"].add_argument("--turn")
    P["cut"].add_argument("text", nargs="+", metavar="NAME=FILE:WORDS:PIECES")
    a = ap.parse_args()
    tok = tokenizer(a.model)
    if a.cmd == "turn":
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(turn(tok), f)
        return
    if a.cmd == "chats":
        with open(a.chats, encoding="utf-8") as f, open(a.out, "w", encoding="utf-8") as g:
            json.dump(written(tok, json.load(f)), g)
        return
    if a.cmd == "ask":
        with open(a.asked, encoding="utf-8") as f:
            save_looks(a.out, [(p, ask_about(tok, q), "") for p, q in json.load(f)])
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
