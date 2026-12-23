#!/usr/bin/env python3
"""KL divergence on the model's own answers only.

kld_check.sh scores every word of a text. In a chat, most words are the system prompt, the tool list, tool output and the
user's turns, which the model only reads. This scores the same positions llama-perplexity does, but keeps only the words
inside the model's own (assistant) turns.

    wick_kld_answers.py --vocab model.gguf --base base.kld --cand NAME=cand.kld [--cand ...] [--out answers.tsv]

base.kld and every cand.kld are llama-perplexity logit files of the same text, context and chunks (`llama-perplexity -m F -f
TEXT -c CTX --chunks N --kl-divergence-base F.kld`, without --kl-divergence, writes one). Turns are found by the chat markers
(see answer_mask). An empty <think></think> that the template forces is skipped; the marker that ends a turn counts, because the
model chose to stop.
Writes rows (name, mean KLD, +-, same top %, PPL ratio, words scored) for the answers, and with --all-out for all positions,
which should match kld_check.sh's number.
"""

import argparse, math, os, struct, sys
import numpy as np

HEADER = "# name\tmean_kld\tkld_pm\tsame_top_pct\tppl_ratio\ttokens\n"


class Logits:
    """A llama-perplexity logit file: _logits_, n_ctx u32, n_vocab i32, n_chunk i32, tokens, then per chunk the
    n_ctx - 1 - n_ctx/2 scored positions, each nv uint16 (scale f32, min_log_prob f32, n_vocab quantized log probs)."""

    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            if f.read(8) != b"_logits_":
                raise SystemExit(f"{path}: not a llama-perplexity logit file")
            self.n_ctx, self.n_vocab, self.n_chunk = struct.unpack("<Iii", f.read(12))
        self.first = self.n_ctx // 2
        self.per_chunk = self.n_ctx - 1 - self.first
        self.nv = 2 * ((self.n_vocab + 1) // 2) + 4
        off = 20
        self.tokens = np.memmap(path, dtype=np.int32, mode="r", offset=off, shape=(self.n_ctx * self.n_chunk,))
        off += 4 * self.n_ctx * self.n_chunk
        n_rec = (os.path.getsize(path) - off) // (2 * self.nv)
        self.n_rec = n_rec  # a run cut short leaves fewer chunks than its header says
        self.rec = np.memmap(path, dtype=np.uint16, mode="r", offset=off, shape=(n_rec, self.nv))

    def logp(self, i):
        r = self.rec[i]
        scale, mn = np.frombuffer(r[:4].tobytes(), dtype=np.float32)
        return scale * r[4 : 4 + self.n_vocab].astype(np.float32) + mn

    def target(self, i):
        c, k = divmod(i, self.per_chunk)
        return int(self.tokens[c * self.n_ctx + self.first + k + 1])


def vocab_pieces(path):
    if path.endswith(".json"):  # tests: a plain list of token pieces
        import json

        return json.load(open(path, encoding="utf-8"))
    import gguf

    rd = gguf.GGUFReader(path)
    fld = rd.fields["tokenizer.ggml.tokens"]
    return [bytes(fld.parts[j]).decode("utf-8", "replace") for j in fld.data]


def answer_mask(tokens, pieces):
    """1 on every token the model wrote, by the template's own markers (end marker included): ChatML (Qwen 4, Nemotron
    Cascade 3), Glimmer's <|start|>assistant ...<|message|> ... <|eom|>/<|eot|>, or Mistral's [/INST] ... </s>"""
    ids = {p: i for i, p in enumerate(pieces)}
    if "<|im_start|>" in ids and "<|im_end|>" in ids:
        return chatml_mask(tokens, pieces, ids)
    if all(k in ids for k in ("<|start|>", "<|message|>", "<|eot|>")):
        return glimmer_mask(tokens, pieces, ids)
    if all(k in ids for k in ("[INST]", "[/INST]", "</s>")):
        return mistral_mask(tokens, pieces, ids)
    raise SystemExit(
        "answers: no known chat markers in the vocabulary (ChatML, Glimmer or Mistral); add this template's here"
    )


def glimmer_mask(tokens, pieces, ids):
    """<|start|>assistant[ to=X]<|message|>words<|eom|> or <|eot|>. Every assistant message counts: its reasoning, tool calls and
    answer are all the model's words. The header is the template's.
    """
    st, msg, ends = ids["<|start|>"], ids["<|message|>"], {ids["<|eot|>"], ids.get("<|eom|>", -1)}
    m = np.zeros(len(tokens), dtype=bool)
    turns = 0
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i] != st:
            i += 1
            continue
        j = i + 1
        head = ""
        while j < n and tokens[j] not in (st, msg) and j - i < 24:
            head += pieces[tokens[j]]
            j += 1
        if j >= n or tokens[j] != msg or not head.replace("\u0120", " ").strip().startswith("assistant"):
            i = j
            continue
        j += 1
        k = j
        while k < n and tokens[k] not in ends and tokens[k] != st:
            k += 1
        if k < n and tokens[k] in ends:
            m[j : k + 1] = True
            turns += 1
        else:
            m[j:k] = True
        i = k
    return m, turns


def mistral_mask(tokens, pieces, ids):
    """Mistral's format: the model writes after [/INST] or [/TOOL_RESULTS], up to and including </s>, or until the next block the
    template writes. [THINK] blocks and [TOOL_CALLS] are its own words.
    """
    opens = {ids["[/INST]"]} | ({ids["[/TOOL_RESULTS]"]} if "[/TOOL_RESULTS]" in ids else set())
    stops = {ids[k] for k in ("[INST]", "[TOOL_RESULTS]", "[SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "<s>") if k in ids}
    eos = ids["</s>"]
    m = np.zeros(len(tokens), dtype=bool)
    turns = 0
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i] not in opens:
            i += 1
            continue
        j = i + 1
        k = j
        while k < n and tokens[k] != eos and tokens[k] not in stops:
            k += 1
        if k < n and tokens[k] == eos:
            m[j : k + 1] = True
            turns += 1
        else:
            m[j:k] = True
            if k > j:
                turns += 1
        i = k
    return m, turns


def chatml_mask(tokens, pieces, ids):
    """inside <|im_start|>assistant ... <|im_end|> (end marker included)"""
    st, en = ids["<|im_start|>"], ids["<|im_end|>"]
    think_open, think_close = ids.get("<think>"), ids.get("</think>")
    blank = lambda t: pieces[t].replace("\u010a", "\n").replace("\u0120", " ").strip() == ""
    m = np.zeros(len(tokens), dtype=bool)
    turns = 0
    i = 0
    n = len(tokens)
    while i < n:
        if tokens[i] != st:
            i += 1
            continue
        # role word(s) up to the first newline
        j = i + 1
        role = ""
        while (
            j < n and "\n" not in pieces[tokens[j]].replace("\u010a", "\n") and tokens[j] not in (st, en) and j - i < 8
        ):
            role += pieces[tokens[j]]
            j += 1
        if role.strip().lstrip("\u0120") != "assistant":
            i = j
            continue
        j += 1  # the newline after the role
        # a template-forced empty think block ("<think>\n\n</think>\n\n")
        if think_open is not None and j < n and tokens[j] == think_open:
            k = j + 1
            while k < n and k - j < 6 and blank(tokens[k]):
                k += 1
            if k < n and tokens[k] == think_close:
                k += 1
                while k < n and blank(tokens[k]) and tokens[k] != en:
                    k += 1
                j = k
        k = j
        while k < n and tokens[k] not in (st, en):
            k += 1
        if k < n and tokens[k] == en:
            m[j : k + 1] = True
            turns += 1
        else:
            m[j:k] = True
        i = k
    return m, turns


def score(base, cand, keep):
    """KLD(base || cand), same-top and PPL ratio over the scored positions whose target token is kept."""
    s = s2 = nb = nc = 0.0
    same = cnt = 0
    for i in range(min(base.n_rec, cand.n_rec)):
        t = base.target(i)
        if keep is not None and not keep[i]:
            continue
        lb, lc = base.logp(i), cand.logp(i)
        ok = lb > -16.0
        pb = np.exp(lb[ok])
        k = float(np.dot(pb, lb[ok] - lc[ok]))
        s += k
        s2 += k * k
        cnt += 1
        same += int(np.argmax(lb) == np.argmax(lc))
        nb -= float(lb[t])
        nc -= float(lc[t])
    if not cnt:
        return None
    mean = s / cnt
    var = s2 / cnt - mean * mean
    pm = math.sqrt(var / (cnt - 1)) if var > 0 and cnt > 10 else 0.0
    return mean, pm, 100.0 * same / cnt, math.exp((nc - nb) / cnt), cnt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", required=True, help="any GGUF of the model (only its vocabulary is read)")
    ap.add_argument("--base", required=True)
    ap.add_argument("--cand", action="append", default=[], help="NAME=file.kld")
    ap.add_argument("--out", default="answers.tsv")
    ap.add_argument("--all-out", default="")
    a = ap.parse_args()
    base = Logits(a.base)
    pieces = vocab_pieces(a.vocab)
    if len(pieces) != base.n_vocab:
        print(f"answers: vocabulary {len(pieces)} vs logits {base.n_vocab} (padded output is fine)", file=sys.stderr)
    m, turns = answer_mask([int(t) for t in base.tokens], pieces)
    keep = np.array(
        [m[c * base.n_ctx + base.first + k + 1] for c in range(base.n_chunk) for k in range(base.per_chunk)], dtype=bool
    )[: base.n_rec]
    print(
        f"answers: {turns} assistant turns, {int(keep.sum())} of {len(keep)} scored positions are the model's own words",
        file=sys.stderr,
    )
    if not keep.any():
        raise SystemExit("answers: no assistant words among the scored positions")
    for path in [a.out] + ([a.all_out] if a.all_out else []):
        if not os.path.exists(path):
            open(path, "w").write(HEADER)
    for nc in a.cand:
        name, f = nc.split("=", 1)
        cand = Logits(f)
        if cand.n_ctx != base.n_ctx or not np.array_equal(
            cand.tokens[: base.n_ctx * min(base.n_chunk, cand.n_chunk)],
            base.tokens[: base.n_ctx * min(base.n_chunk, cand.n_chunk)],
        ):
            raise SystemExit(f"answers: {name} was not run on the same text and context as the base")
        for path, kp in [(a.out, keep)] + ([(a.all_out, None)] if a.all_out else []):
            r = score(base, cand, kp)
            if r is None:
                continue
            line = f"{name}\t{r[0]:.6f}\t{r[1]:.6f}\t{r[2]:.3f}\t{r[3]:.4f}\t{r[4]}"
            open(path, "a").write(line + "\n")
            print(("answers: " if kp is not None else "all: ") + line)


if __name__ == "__main__":
    main()
