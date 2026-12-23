#!/usr/bin/env python3
"""Which words count? Only what the model could get wrong.

NariQ counts the drift only on the words the model wrote itself. WickTrim also leaves out the parts of a tool call that a
grammar-constrained engine writes for the model: the JSON around the call, the names of required arguments, and the rest of a
tool name or enum value once its first letters settle which one it is. The bits then go to the choices the model really makes:
which tool, which optional argument, what goes in each value, and all its other words.

This works on the text of the call and the tool list. It is a stand-in for replaying every reply through the engine's own
grammar. A call that can't be found in the reply's text keeps weight 1. What the grammar part adds over NariQ's rule is
unproven in our lab, as we have yet to test it on its own at full size.

weights(chat_text, reply_start, reply_end, tool_calls, tools) -> [(start, end, weight)] spans over chat_text: 0 before the reply
(the prompt, the request, tool answers), 1 in the reply, 0 on what the grammar forces. token_weights() turns spans into one weight
per token, which hess_hf.py --spans applies to each predicted word.
"""

import json


def unique_prefix(word, others):
    """letters of `word` the model must choose before no other option fits; the rest is forced"""
    others = [o for o in others if o != word]
    for i in range(1, len(word) + 1):
        if not any(o.startswith(word[:i]) for o in others):
            return i
    return len(word)


def _args(call):
    f = call.get("function") or {}
    a = f.get("arguments")
    if isinstance(a, str):
        try:
            a = json.loads(a or "{}")
        except ValueError:
            a = None
    return f.get("name") or "", a if isinstance(a, dict) else None


def _schema(tools, name):
    for t in tools or []:
        f = t.get("function") or t
        if f.get("name") == name:
            return f.get("parameters") or {}
    return None


def call_spans(text, lo, hi, call, tools):
    """forced spans [(start, end)] of one call inside text[lo:hi], and where the search ended (None: call not found)"""
    name, args = _args(call)
    schema = _schema(tools, name)
    names = [((t.get("function") or t).get("name") or "") for t in tools or []]
    at = text.find(name, lo, hi) if name else -1
    if at < 0 or args is None or schema is None:
        return [], None
    free = [(at, at + unique_prefix(name, names))]
    pos = at + len(name)
    props = schema.get("properties") or {}
    req = set(schema.get("required") or [])
    for k, v in args.items():
        kpos = text.find(k, pos, hi)
        if kpos < 0:
            return [], None
        if k not in req:
            free.append((kpos, kpos + len(k)))  # choosing to give an optional argument is a real choice
        pos = kpos + len(k)
        sv = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
        vpos = text.find(sv, pos, hi) if sv else pos
        if vpos < 0:  # the template may write the value another way (e.g. escaped): keep the call whole
            return [], None
        enum = (props.get(k) or {}).get("enum")
        cut = unique_prefix(sv, [str(e) for e in enum]) if enum and sv in [str(e) for e in enum] else len(sv)
        free.append((vpos, vpos + max(cut, 0)))
        pos = vpos + len(sv)
    # forced: from the name to the end of the last value, minus the free parts
    forced, cur = [], at
    for s, e in sorted(free):
        if s > cur:
            forced.append((cur, s))
        cur = max(cur, e)
    if pos > cur:
        forced.append((cur, pos))
    return forced, pos


def weights(text, reply_start, reply_end, tool_calls=None, tools=None):
    """spans over text: 0 outside the reply, 1 inside, 0 on the parts of tool calls the grammar forces.
    Returns (spans, calls found, calls not found)."""
    spans = []
    if reply_start > 0:
        spans.append((0, reply_start, 0.0))
    forced, found, missed, pos = [], 0, 0, reply_start
    for c in tool_calls or []:
        f, end = call_spans(text, pos, reply_end, c, tools)
        if end is None:
            missed += 1
            continue
        forced += f
        found += 1
        pos = end
    cur = reply_start
    for s, e in sorted(forced):
        if s > cur:
            spans.append((cur, s, 1.0))
        spans.append((s, e, 0.0))
        cur = e
    if reply_end > cur:
        spans.append((cur, reply_end, 1.0))
    if len(text) > reply_end:
        spans.append((reply_end, len(text), 0.0))
    return [s for s in spans if s[1] > s[0]], found, missed


def token_weights(offsets, spans, default=1.0):
    """per token weight from char spans: a token takes the weight of its last character (the one that decides it);
    offsets = [(start, end)] from a fast tokenizer's offset mapping. Characters in no span take `default`."""
    import bisect

    starts = [s for s, _, _ in spans]
    out = []
    for s, e in offsets:
        c = max(s, e - 1)
        i = bisect.bisect_right(starts, c) - 1
        out.append(spans[i][2] if i >= 0 and spans[i][0] <= c < spans[i][1] else default)
    return out
