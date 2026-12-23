#!/usr/bin/env python3
r"""Mix chats and plain text into the text that hess_hf.py reads, and mark the words the model wrote itself.

A chat is written out with the model's own chat template, word for word: the prompt, the tool list, the request, the
model's thinking and calls, and the tools' answers. So the statistics see the same tokens the model reads and writes in
use. Plain text (wikitext) fills the rest. It is mixed in evenly, because hess_hf.py reads the first --chunks x --ctx
tokens and any start of the file should hold about the same share of chats.

  calib_text.py --tokenizer hf_dir --chats chats.jsonl[,more.jsonl] --plain wiki-train.txt --tokens 65536 \
      --tool-share 0.5 --out calib.txt --spans-out calib.spans.json [--report calib.json]

chats.jsonl: one job a line, {"id", "chats": [{"messages", "tools", "reply"}]}. `wicktrim make` has a simpler version of
this built in (chats.txt from your own prompts); this script is what the published files' prices were made with.
"""

import argparse, json, os, sys


def chats_in(paths):
    for p in paths:
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            for c in r.get("chats", []):
                yield r.get("id"), c


def as_template(messages):
    """OpenAI-shaped messages as chat templates take them: call arguments as objects, not JSON strings."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                f = dict(c.get("function") or {})
                a = f.get("arguments")
                if isinstance(a, str):
                    try:
                        f["arguments"] = json.loads(a or "{}")
                    except ValueError:
                        pass
                calls.append({**c, "type": c.get("type", "function"), "function": f})
            m["tool_calls"] = calls
        if isinstance(m.get("content"), list):  # parts: keep the words
            m["content"] = "".join(p.get("text", "") for p in m["content"] if isinstance(p, dict))
        out.append(m)
    return out


def render(tok, chat):
    reply = chat.get("reply") or {}
    msgs = as_template(chat["messages"]) + as_template(
        [
            {
                "role": "assistant",
                "content": reply.get("content", ""),
                **({"reasoning_content": reply["reasoning_content"]} if reply.get("reasoning_content") else {}),
                **({"tool_calls": reply["tool_calls"]} if reply.get("tool_calls") else {}),
            }
        ]
    )
    tools = chat.get("tools") or None
    full = tok.apply_chat_template(msgs, tools=tools, tokenize=False)
    prefix = tok.apply_chat_template(msgs[:-1], tools=tools, tokenize=False, add_generation_prompt=True)
    # The system prompt and tool list are most of every chat and nearly the same in each. hess_hf.py reads pieces of
    # --ctx tokens on their own anyway, so they are kept apart and only a share of them goes in (--head-share)
    k = next((i for i, m in enumerate(msgs) if m.get("role") != "system"), 0)
    head = head_of(lambda ms: tok.apply_chat_template(ms, tools=tools, tokenize=False), msgs[:k], full) if k else ""
    return full, with_tools(head, full, k), prefix


def with_tools(head, full, has_system):
    """Mistral's format puts the tool list after the system turns, in front of the first request. A head written from the
    system turns alone would lack it, and the whole list would stay in every chat.
    """
    end = "[/AVAILABLE_TOOLS]"
    at = full.find(end, len(head))
    return (
        full[: at + len(end)]
        if has_system and head and full.startswith(head + "[AVAILABLE_TOOLS]") and at > 0
        else head
    )


HEAD_MARK = "\u27e6calib-head\u27e7"


def head_of(write, system_msgs, full):
    """The system prompt and tool list as the template writes them. Some templates refuse a chat with only system turns
    (Qwen 3.5: "No user query found in messages."). Then a user turn holding a marker follows, and the text is cut at the
    marker, down to what the whole chat starts with.
    """
    try:
        return write(system_msgs)
    except Exception:
        t = write(list(system_msgs) + [{"role": "user", "content": HEAD_MARK}])
        t = t[: t.index(HEAD_MARK)]
        n = 0
        while n < min(len(t), len(full)) and t[n] == full[n]:
            n += 1
        return t[:n]


def render_server(url, chat):
    """The chat as the served model itself would write it: llama-server's /apply-template. Used when the Hugging Face template
    refuses a chat.
    """
    import urllib.request

    reply = chat.get("reply") or {}
    last = {"role": "assistant", "content": reply.get("content", "") or ""}
    if reply.get("reasoning_content"):
        last["reasoning_content"] = reply["reasoning_content"]
    if reply.get("tool_calls"):
        last["tool_calls"] = reply["tool_calls"]

    def ask(msgs, gen=True):
        body = {
            "messages": msgs,
            "add_generation_prompt": gen,
            **({"tools": chat["tools"]} if chat.get("tools") else {}),
        }
        q = urllib.request.Request(
            url.rstrip("/") + "/apply-template",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        with urllib.request.urlopen(q, timeout=120) as r:
            return json.loads(r.read())["prompt"]

    msgs = list(chat["messages"])
    # llama-server won't write a chat that ends on an assistant turn with tool calls, so a user turn holding a marker
    # follows the reply and the prompt is cut at the marker (a few tokens of that turn's opener stay)
    MARK = "\u27e6calib-cut\u27e7"
    p = ask(msgs + [last, {"role": "user", "content": MARK}], gen=False)
    full = p[: p.index(MARK)]
    k = next((i for i, m in enumerate(msgs) if m.get("role") != "system"), 0)
    head = head_of(lambda ms: ask(ms, gen=False), msgs[:k], full) if k else ""
    return full, with_tools(head, full, k), ask(msgs, gen=True)


class ServerTok:
    """--tokenizer server, for a model that ships no Hugging Face tokenizer: words are counted and cut by llama-server
    (/tokenize, /detokenize). It has no chat template here, so render_server writes every chat.
    """

    def __init__(self, url):
        self.url = url.rstrip("/")

    def _post(self, path, body):
        import urllib.request

        q = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"}
        )
        with urllib.request.urlopen(q, timeout=None) as r:
            return json.loads(r.read())  # no limit on the whole request

    def __call__(self, text, add_special_tokens=False):
        return {
            "input_ids": self._post("/tokenize", {"content": text, "add_special": bool(add_special_tokens)})["tokens"]
        }

    def decode(self, ids):
        return self._post("/detokenize", {"tokens": list(ids)})["content"]

    def apply_chat_template(self, *a, **k):
        raise NotImplementedError("no Hugging Face template: the server writes it")


def split(full, head, prefix=""):
    """(head, chat text, where the model's reply starts in the chat text or -1 if the template moved it)"""
    h, t = (head, full[len(head) :]) if head and full.startswith(head) else ("", full)
    start = len(prefix) - len(h) if prefix and full.startswith(prefix) else -1
    return h, t, start


SPANS_MODES = ("grammar", "reply")


def chat_spans(t, start, chat, mode="grammar"):
    """Weight 0 on what the model read, 1 on what it wrote, 0 on what a tool call's grammar forces (wick_mask.py). A reply the
    template moved keeps weight 1 on the whole chat. Mode "reply" leaves out the grammar's part, so every word the model
    wrote counts 1: that is NariQ's rule, and the grammar's part is what WickTrim adds.
    """
    if mode not in SPANS_MODES:
        raise ValueError(f"spans mode {mode!r}: one of {SPANS_MODES}")
    if start < 0:
        return [(0, len(t), 1.0)], 0, 0
    import wick_mask

    reply = chat.get("reply") or {}
    if mode == "reply":
        return wick_mask.weights(t, start, len(t), None, None)
    return wick_mask.weights(t, start, len(t), reply.get("tool_calls"), chat.get("tools"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--chats", required=True)
    ap.add_argument("--plain", required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--tool-share", type=float, default=0.5)
    ap.add_argument("--piece", type=int, default=1024, help="plain text is mixed in pieces of about this many tokens")
    ap.add_argument(
        "--head-share", type=float, default=0.25, help="share of the tool tokens that is system prompts and tool lists"
    )
    ap.add_argument("--no-head-once", action="store_true", help="keep the system prompt and tool list in every chat")
    ap.add_argument("--test-out", default=None, help="tool chats kept out of the calibration, for the KLD")
    ap.add_argument("--test-every", type=int, default=5)
    ap.add_argument(
        "--heal-check-out",
        default=None,
        help="another share of the tool chats kept out, for the heal's own checks (never the KLD text)",
    )
    ap.add_argument(
        "--heal-ids",
        default=None,
        help="job ids whose answers passed their check; only these go into --heal-out",
    )
    ap.add_argument(
        "--heal-out", default=None, help="the heal's text: the passed jobs' chats, round-robin, no plain text"
    )
    ap.add_argument(
        "--server",
        default=None,
        help="llama-server serving the model: its /apply-template writes any chat the HF template refuses",
    )
    ap.add_argument(
        "--spans-out", default=None, help="WickTrim: weight spans over --out (wick_mask.py) for hess_hf.py --spans"
    )
    ap.add_argument(
        "--spans-mode",
        default="grammar",
        choices=SPANS_MODES,
        help="grammar: the model's own words less what the grammar forces (WickTrim); reply: all the model's own words (NariQ's rule, arm R)",
    )
    ap.add_argument(
        "--spans-reply-out",
        default=None,
        help="also write reply-mode spans over the same --out (arm R from one calibration text)",
    )
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None)
    a = ap.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    if a.tokenizer == "server":  # a model with no Hugging Face tokenizer: the served model's own
        if not a.server:
            raise SystemExit("calib_text: --tokenizer server needs --server")
        tok = ServerTok(a.server)
    else:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(
            a.tokenizer,
            trust_remote_code=(os.environ.get("WICKTRIM_TRUST_TOKENIZER") or os.environ.get("BOB_TRC_TOK")) == "1",
        )  # only a tokenizer that ships its own code needs this, and only when you allow it
    n_tok = lambda t: len(tok(t, add_special_tokens=False)["input_ids"])

    docs, bad, seen, via_server, first_err = [], 0, set(), 0, ""
    heal_ids = set(l.strip() for l in open(a.heal_ids, encoding="utf-8") if l.strip()) if a.heal_ids else None
    heal_docs, heal_train = [], []
    span_of, span_r, mask_calls = (
        {},
        {},
        [0, 0, 0],
    )  # chat text -> its spans; calls masked, calls kept whole, replies moved
    heads, head_list = set(), []
    for jid, c in chats_in([p for p in a.chats.split(",") if p]):
        try:
            head, t, start = split(*render(tok, c))
        except (
            Exception
        ) as e:  # a chat the HF template can't write: the served model's own template, else kept out (counted)
            first_err = first_err or f"{type(e).__name__}: {str(e)[:300]}"
            try:
                if not a.server:
                    raise
                head, t, start = split(*render_server(a.server, c))
                via_server += 1
            except Exception as e2:
                bad += 1
                print(
                    f"calib_text: {jid}: not written ({type(e).__name__}: {str(e)[:200]}; server: {str(e2)[:120]})",
                    file=sys.stderr,
                )
                continue
        if a.no_head_once:
            t = head + t
            start = start + len(head) if start >= 0 else -1
        elif head and head not in heads:
            heads.add(head)
            head_list.append(head)
        if t in seen:
            continue
        seen.add(t)
        docs.append((jid, t, n_tok(t)))
        if a.spans_out:
            sp, f, m = chat_spans(t, start, c, a.spans_mode)
            span_of[t] = sp
            if a.spans_reply_out:
                span_r[t] = chat_spans(t, start, c, "reply")[0]
            mask_calls[0] += f
            mask_calls[1] += m
            mask_calls[2] += start < 0
    # every --test-every'th chat (by job) is kept out of the calibration as a tool-work test text for the KLD
    test_docs = []
    if a.test_out and a.test_every > 1:
        ids = sorted({j for j, _, _ in docs})
        out_ids = set(ids[a.test_every - 1 :: a.test_every])
        test_docs = [d for d in docs if d[0] in out_ids]
        docs = [d for d in docs if d[0] not in out_ids]
        open(a.test_out, "w", encoding="utf-8").write("\n\n".join(t for _, t, _ in test_docs))
        passed = [j for j in ids if j in heal_ids and j not in out_ids] if heal_ids is not None else None
        if a.heal_check_out:  # the heal checks itself on these (kept out of the calibration and of the KLD text)
            # with --heal-ids, every 4th passed job
            hc_ids = (
                (set(passed[3::4]) if passed is not None else set(ids[a.test_every - 3 :: a.test_every]) - out_ids)
                if a.test_every > 3
                else set()
            )
            heal_docs = [d for d in docs if d[0] in hc_ids]
            docs = [d for d in docs if d[0] not in hc_ids]
            open(a.heal_check_out, "w", encoding="utf-8").write("\n\n".join(t for _, t, _ in heal_docs))
        if (
            a.heal_out and passed is not None
        ):  # the passed jobs' chats (not the check's, not the KLD's), one job at a time in turn
            tq = [[d for d in docs if d[0] == j] for j in passed if j not in hc_ids]
            while any(tq):
                for q in tq:
                    if q:
                        heal_train.append(q.pop(0))
            open(a.heal_out, "w", encoding="utf-8").write("\n\n".join(t for _, t, _ in heal_train))
    # hess_hf.py reads the text in order and stops at --tokens, so the chats are dealt out in turn: one chat from each
    # job, the jobs themselves alternating kinds. A short read then still sees every kind of work
    kind = lambda j: str(j).split("-")[1] if str(j).startswith("calib-") else str(j).split("-")[0]
    by_job = {}
    for d in docs:
        by_job.setdefault(d[0], []).append(d)
    by_kind = {}
    for j in sorted(by_job):
        by_kind.setdefault(kind(j), []).append(j)
    job_order, lanes = [], [list(v) for _, v in sorted(by_kind.items())]
    while any(lanes):
        for ln in lanes:
            if ln:
                job_order.append(ln.pop(0))
    queues = [list(by_job[j]) for j in job_order]
    docs = []
    while any(queues):
        for q in queues:
            if q:
                docs.append(q.pop(0))
    plain = open(a.plain, encoding="utf-8").read()
    pids = tok(plain, add_special_tokens=False)["input_ids"]

    # System prompts and tool lists: up to --head-share of the tool tokens, a different one each time, each cut to
    # its last part if it is longer than what is left (the tool lists come last in it)
    head_room = int(a.tokens * a.tool_share * a.head_share)
    head_docs = []
    for h in head_list:
        if head_room <= 0:
            break
        ids = tok(h, add_special_tokens=False)["input_ids"][-head_room:]
        head_docs.append(("head", tok.decode(ids), len(ids)))
        head_room -= len(ids)
    # mixed through the chats so a short read still sees one
    step = max(1, len(docs) // max(1, len(head_docs)))
    for i, hd in enumerate(head_docs):
        docs.insert(min(len(docs), i * (step + 1)), hd)
    parts, part_kind, tool_t, plain_t, di, pi = [], [], 0, 0, 0, 0
    while tool_t + plain_t < a.tokens:
        total = tool_t + plain_t
        if di < len(docs) and (total == 0 or tool_t / total < a.tool_share):
            jid, t, n = docs[di]
            di += 1
            parts.append(t)
            part_kind.append(kind(jid))
            tool_t += n
        elif pi < len(pids):
            take = pids[pi : pi + a.piece]
            pi += a.piece
            parts.append(tok.decode(take))
            part_kind.append("plain")
            plain_t += len(take)
        elif di < len(docs):
            jid, t, n = docs[di]
            di += 1
            parts.append(t)
            part_kind.append(kind(jid))
            tool_t += n
        else:
            break
    open(a.out, "w", encoding="utf-8").write("\n\n".join(parts))

    def write_spans(
        path, spans_of, mode
    ):  # plain text weight 1, system prompts and tool lists 0 (the model only reads them), chats by their spans
        out, at, heads_t = [], 0, {t for _, t, _ in head_docs}
        for t in parts:
            sp = spans_of.get(t) or [(0, len(t), 0.0 if t in heads_t else 1.0)]
            out += [[at + s, at + e, w] for s, e, w in sp]
            at += len(t) + 2
        # each part's job type, so that hess_hf.py can also tally every expert by type
        names = sorted(set(part_kind))
        kinds, at2 = [], 0
        for t, k in zip(parts, part_kind):
            kinds.append([at2, at2 + len(t), names.index(k)])
            at2 += len(t) + 2
        json.dump({"chars": at - 2, "mode": mode, "spans": out, "kind_names": names, "kinds": kinds}, open(path, "w"))
        return sum((e - s) * w for s, e, w in out) / max(1, at - 2)

    share = {}
    if a.spans_out:
        share[a.spans_mode] = write_spans(a.spans_out, span_of, a.spans_mode)
    if a.spans_out and a.spans_reply_out:
        share["reply"] = write_spans(a.spans_reply_out, span_r, "reply")
    rep = {
        "tokens": tool_t + plain_t,
        "tool_tokens": tool_t,
        "plain_tokens": plain_t,
        "tool_share": round(tool_t / max(1, tool_t + plain_t), 3),
        "chats_used": di,
        "chats_written": len(docs),
        "chats_not_written": bad,
        "chats_via_server_template": via_server,
        "hf_template_error": first_err,
        "prompt_heads": len(head_list),
        "prompt_head_tokens": sum(n for _, _, n in head_docs),
        "heal_check_chats": len(heal_docs),
        "heal_jobs_passed": len(heal_ids) if heal_ids is not None else None,
        "heal_chats": len(heal_train),
        "heal_tokens": sum(n for _, _, n in heal_train),
        "test_chats": len(test_docs),
        "test_tokens": sum(n for _, _, n in test_docs),
        "asked_tokens": a.tokens,
        "asked_tool_share": a.tool_share,
    }
    if a.spans_out:
        rep.update(
            spans_mode=a.spans_mode,
            counted_char_share={k: round(v, 4) for k, v in share.items()},
            mask_calls_masked=mask_calls[0],
            mask_calls_kept_whole=mask_calls[1],
            mask_replies_moved=mask_calls[2],
        )
    if rep["tool_share"] < a.tool_share - 0.05:
        rep["note"] = "not enough tool chats for the share asked: the rest is plain text"
    print("calib_text: " + json.dumps(rep), flush=True)
    if a.report:
        json.dump(rep, open(a.report, "w"), indent=1)


if __name__ == "__main__":
    main()
