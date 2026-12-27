"""Cutting texts into pieces, and the fast reader's arithmetic. No model here: a made-up vocabulary of one word a letter"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "wicktrim", "scripts"))
import words  # noqa: E402


class Letters:
    """a tokenizer: a letter is a word, and 1 starts a text"""
    bos_token_id, chat_template = 1, "yes"

    def __call__(self, s, add_special_tokens=True):
        return type("T", (), {"input_ids": [1] * add_special_tokens + [ord(c) for c in s]})

    def apply_chat_template(self, m, tokenize, enable_thinking, add_generation_prompt=False):
        assert not tokenize and not enable_thinking
        return "".join(f"[{x['role'][0]}]{x['content']}[/]" for x in m) + ("[a]" + self.opens if add_generation_prompt else "")
    opens = ""


LONG = "".join(f"line {i} of the text\n" for i in range(4000))


def test_the_turn_is_what_the_template_writes():
    t = Letters()
    assert words.turn(t) == {"before": "[u]Say something.[/][a]", "after": "[/]"}
    t.opens = "<think>\n"
    assert words.turn(t)["before"].endswith("[a]<think>\n\n</think>\n\n")
    t.chat_template = None
    assert words.turn(t) is None


@pytest.mark.parametrize("turn", [None, {"before": "[u]Say something.[/][a]", "after": "[/]"}])
def test_pieces_are_spread_over_the_text(turn, tmp_path):
    (tmp_path / "t.txt").write_text(LONG)
    start = words.opening(Letters(), turn)
    ids, count = words.cut(Letters(), str(tmp_path / "t.txt"), 200, 5, turn)
    ids = np.array(ids)
    assert ids.shape == count.shape == (5, 200) and all(list(r[: len(start)]) == start for r in ids)
    says = ["".join(map(chr, r[len(start):])) for r in ids]
    assert all(s.startswith("line ") and s in LONG for s in says)
    at = [LONG.index(s) for s in says]
    assert at == sorted(at) and at[-1] > 0.7 * len(LONG)
    # the opening and the first words after it don't count, and the last word has no next one
    assert not count[:, : len(start) + words.WARM - 1].any() and count[:, len(start) + words.WARM - 1 : -1].all() and not count[:, -1].any()


def test_a_short_text_gives_fewer_pieces_never_the_same_words_twice(tmp_path):
    (tmp_path / "t.txt").write_text(LONG[:700])
    ids, _ = words.cut(Letters(), str(tmp_path / "t.txt"), 200, 9, None)
    assert 1 <= len(ids) <= 3
    (tmp_path / "t.txt").write_text(LONG[:100])
    with pytest.raises(SystemExit):
        words.cut(Letters(), str(tmp_path / "t.txt"), 200, 9, None)


def test_only_the_answers_count(tmp_path):
    pairs = [["[u]question[/][a]", "ANSWER" * 9 + "[/]"]] * 12
    (tmp_path / "y.json").write_text(json.dumps(pairs))
    ids, count = words.cut(Letters(), str(tmp_path / "y.json"), 150, 4, None)
    line = "".join(q + a for q, a in pairs)
    assert "".join(map(chr, ids.reshape(-1))) == line[: ids.size]
    inside = [any(line.rfind("[a]", 0, i + 2) + 3 <= i + 1 < line.rfind("[a]", 0, i + 2) + 3 + 57 for _ in (0,)) for i in range(ids.size)]
    want = np.array(inside).reshape(ids.shape)
    want[:, : words.WARM] = want[:, -1] = False
    assert (count == want).all() and count.any()


def test_a_words_file_comes_back(tmp_path):
    p = str(tmp_path / "x.words")
    words.save(p, [[1, 2, 3], [4, 5, 70000]], [[0, 1, 0], [1, 1, 0]])
    ids, count = words.load(p)
    assert ids.tolist() == [[1, 2, 3], [4, 5, 70000]] and count.tolist() == [[False, True, False], [True, True, False]]
    (tmp_path / "y.words").write_bytes(b"something else")
    with pytest.raises(SystemExit):
        words.load(str(tmp_path / "y.words"))


# --- the fast reader ---------------------------------------------------------------------------------------------------------


def test_differences_in_16_bits_give_the_32_bit_answer():
    torch = pytest.importorskip("torch")
    import part_read as pr
    torch.manual_seed(0)
    lin = torch.nn.Linear(64, 48, bias=True)
    lin.weight = torch.nn.Parameter(lin.weight.data.to(torch.bfloat16).float())
    x0, w = torch.randn(4, 9, 64), lin.weight.data.clone()
    e = 1e-3 * torch.randn(48, 64)
    m = pr.Matrix(lin, True)
    m.full(x0)
    assert torch.equal(m(x0.clone()), m.y)          # nothing changed, nothing added
    x = x0 + 1e-3 * torch.randn_like(x0)
    m.e = e
    want = torch.nn.functional.linear(x, w + e, lin.bias)
    change = (want - m.y).abs().max()
    assert (m(x) - want).abs().max() < 0.02 * change
    whole = torch.nn.functional.linear(x.to(torch.bfloat16), (w + e).to(torch.bfloat16), lin.bias.to(torch.bfloat16)).float()
    assert (whole - want).abs().max() > (m(x) - want).abs().max() * 5   # which 16 bits all the way would not


def test_a_whole_plan_comes_down_to_what_was_moved():
    import part_read as pr
    plan = {"a": "Q4_K", "b": "Q2_K", "c": "BF16"}
    whole = {n: t for n, t in plan.items() if t != "BF16"}
    arm = lambda name, x: [[name, n, "@" + t] for n, t in x.items()]
    arms = arm("as planned", whole) + arm("near|a|Q8_0", {**whole, "a": "Q8_0"}) + arm("near|c|Q6_K", {**whole, "c": "Q6_K"})
    assert pr.moves(arms, plan) == [("as planned", None, None), ["near|a|Q8_0", "a", "@Q8_0"], ["near|c|Q6_K", "c", "@Q6_K"]]
    for wrong in (arm("two moved", {"a": "Q8_0", "b": "Q8_0"}), arm("one missing", {"a": "Q4_K"})):
        with pytest.raises(SystemExit, match="one matrix moved"):
            pr.moves(wrong, plan)


@pytest.mark.parametrize("small", [True, False])
@pytest.mark.parametrize("tied", [True, False])
def test_a_test_inside_a_plan_is_a_reading_of_that_whole_model(tmp_path, small, tied):
    torch, tf = pytest.importorskip("torch"), pytest.importorskip("transformers")
    import part_read as pr
    torch.manual_seed(0)
    torch.set_num_threads(1)   # tiny matrices: more threads only wait for each other
    with torch.no_grad():
        c = tf.LlamaConfig(vocab_size=60, hidden_size=32, intermediate_size=48, num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1, tie_word_embeddings=tied, attn_implementation="eager")
        full = tf.LlamaForCausalLM(c).float().eval()
        for p in full.parameters():
            p.data = (6 * p.data if p.dim() > 1 else p.data).to(torch.bfloat16).float()
        names = [n for n, p in full.named_parameters() if p.dim() > 1]
        off = {n: p.data * 0.2 * torch.randn_like(p) for n, p in full.named_parameters() if n in names}
        plan = {n: e.to(torch.bfloat16) for n, e in off.items() if n not in (names[1], names[5])}   # two matrices are at full size in this plan
        words.save(str(tmp_path / "x.words"), torch.randint(0, 60, (3, 20)).numpy(), np.arange(60).reshape(3, 20) % 20 % 19 > 4)

        def by_hand(put):
            m = tf.LlamaForCausalLM(c).float().eval()
            m.load_state_dict(full.state_dict())
            for n, p in m.named_parameters():
                if n in put:
                    p.data = p.data + put[n].float()
            x = pr.Text("x", str(tmp_path / "x.words"), "cpu")
            p, q = (torch.log_softmax(y(input_ids=x.ids, use_cache=False).logits[x.count].double(), -1) for y in (full, m))
            return float((p.exp() * (p - q)).sum(-1).mean())
        want = {n: by_hand({**plan, n: 1.5 * off[n]}) for n in names}
        asis = by_hand(plan)

        m = tf.LlamaForCausalLM(c).float().eval()
        m.load_state_dict(full.state_dict())
        ids = {n: id(p) for n, p in m.named_parameters()}
        R, x = pr.Reader(m, small, {ids[n] for n in names}), pr.Text("x", str(tmp_path / "x.words"), "cpu")
        R.plan = {ids[n]: e for n, e in plan.items()}
        x.full(R)
        score = lambda: float(x.score(R)[0].mean())
        assert score() == pytest.approx(asis, rel=1e-3) and asis > 0.01
        for n in names[::-1]:
            R.put(ids[n], 1.5 * off[n])
            assert score() == pytest.approx(want[n], rel=2e-3)
            R.put(ids[n], None)
            assert score() == pytest.approx(asis, rel=1e-3)


def test_a_long_text_is_read_in_full_where_differences_would_not_fit():
    torch = pytest.importorskip("torch")
    import part_read as pr
    torch.manual_seed(3)
    lin = torch.nn.Linear(64, 48, bias=False)
    lin.weight = torch.nn.Parameter(lin.weight.data.to(torch.bfloat16).float())
    w, e, x = lin.weight.data.clone(), 1e-3 * torch.randn(48, 64), torch.randn(4, 9, 64)
    m = pr.Matrix(lin, True)
    R = type("R", (), {"users": {1: m}, "head": None, "plan": {}})()
    need = 4 * 36 * (48 + 64)
    assert pr.Reader.room(R, 36, 2 * need) == (True, need) and m.small
    assert pr.Reader.room(R, 36, need) == (False, need) and not m.small
    assert torch.equal(m(x), torch.nn.functional.linear(x, w))      # in 32 bits, though the weight is kept in 16
    m.e = e
    assert torch.equal(m(x), torch.nn.functional.linear(x, w + e))
    R.plan = {1: e}   # inside a plan its weights are kept too
    assert pr.Reader.room(R, 36, 2 * need) == (False, need + 2 * 48 * 64)


def test_texts_share_a_card_as_far_as_they_fit(monkeypatch):
    torch = pytest.importorskip("torch")
    import part_read as pr
    used, peak, card = [0], [0], 100
    c = torch.cuda
    monkeypatch.setattr(c, "mem_get_info", lambda d: (card - used[0], card))
    monkeypatch.setattr(c, "memory_reserved", lambda d: used[0])
    monkeypatch.setattr(c, "memory_allocated", lambda d: used[0])
    monkeypatch.setattr(c, "max_memory_allocated", lambda d: peak[0])
    monkeypatch.setattr(c, "reset_peak_memory_stats", lambda d: None)
    monkeypatch.setattr(c, "empty_cache", lambda: None)

    class T:
        def __init__(self, keeps, needs):
            self.keeps, self.needs, self.held = keeps, needs, 0

        def forget(self):
            used[0] -= self.held
            self.held = 0

    def load(x):
        if used[0] + x.keeps + x.needs > card:
            raise c.OutOfMemoryError("full")
        used[0] += x.keeps
        x.held, peak[0] = x.keeps, used[0] + x.needs

    def read(texts, dev="cuda"):
        out = []
        for g in pr.groups(texts, load, dev, 5):
            assert g and (dev == "cpu" or used[0] + 1.3 * max(x.needs for x in g) + 5 <= card or len(g) == 1)
            out.append([texts.index(x) for x in g])
            for x in g:
                x.forget()
        assert used[0] == 0
        return out

    small = lambda: T(20, 10)
    assert read([small() for _ in range(4)]) == [[0, 1, 2, 3]]              # 80 kept, 18 to work in
    assert read([small() for _ in range(6)]) == [[0, 1, 2, 3], [4, 5]]
    assert read([small(), small(), T(20, 70), small()]) == [[0, 1], [2], [3]]   # the one that runs out of memory comes again, alone
    assert read([small(), small()], "cpu") == [[0], [1]]
    with pytest.raises(c.OutOfMemoryError):
        read([T(90, 20)])


def test_the_next_matrices_are_made_ahead_in_order_and_within_bounds():
    import part_read as pr
    made = []

    def make(n):
        made.append(n)
        return n * 10
    assert list(pr.ahead(range(5), make, 0, lambda n: 1)) == [(n, n * 10) for n in range(5)]
    made.clear()
    seen = []
    for n, x in pr.ahead(range(50), make, 4, lambda n: 1):
        assert x == n * 10 and len(made) <= n + 5
        seen.append(n)
    assert seen == made == list(range(50))
    assert [n for n, _ in pr.ahead(range(5), make, 4, lambda n: 100)] == list(range(5))   # each is over the bound: one at a time

    def fails(n):
        raise ValueError("no")
    with pytest.raises(ValueError):
        list(pr.ahead(range(5), fails, 4, lambda n: 1))


def test_the_divergence_from_changes_alone_is_the_divergence():
    torch = pytest.importorskip("torch")
    import part_read as pr
    torch.manual_seed(1)
    W, h, d = torch.randn(300, 16), torch.randn(11, 16), 0.3 * torch.randn(11, 16)
    p = torch.log_softmax(h @ W.T, -1)
    q = torch.log_softmax((h + d) @ W.T, -1)
    t = pr.Text.__new__(pr.Text)
    t.h, t.p, t.top, t.kept = h, [p.exp()], [p.argmax(-1)], {}
    head = type("H", (), {"w": W, "now": lambda self: None})()
    kl, same = t.score(type("R", (), {"head": head, "read": lambda self, x: h + d})())
    assert torch.allclose(kl.float(), (p.exp() * (p - q)).sum(-1), rtol=1e-3) and same == int((p.argmax(-1) == q.argmax(-1)).sum())


def test_rows_are_found_in_another_order(monkeypatch):
    torch = pytest.importorskip("torch")
    gguf = pytest.importorskip("gguf")
    import part_read as pr
    torch.manual_seed(2)
    m = torch.nn.Module(); m.layers = torch.nn.ModuleList([torch.nn.Linear(8, 6, bias=False) for _ in range(2)])
    for l in m.layers:
        l.weight.data = l.weight.data.to(torch.bfloat16).float()
    order = torch.tensor([3, 1, 5, 0, 2, 4])
    T = type("T", (), {"name": "blk.1.ffn_up.weight", "data": m.layers[1].weight.data[order].numpy(), "shape": [8, 6], "tensor_type": gguf.GGMLQuantizationType.F32})
    monkeypatch.setattr(gguf, "GGUFReader", lambda p: type("R", (), {"tensors": [T]}))
    values, p, rows = pr.match(m, "x", [T.name])[T.name]
    assert p is m.layers[1].weight and torch.equal(p.data[rows], torch.from_numpy(values()))
    m.layers[1].weight.data[0, 0] += 1
    with pytest.raises(SystemExit) as e:
        pr.match(m, "x", [T.name])
    assert e.value.code == pr.CANT


# --- a model that holds its word embeddings twice ------------------------------------------------------------------------------


@pytest.mark.parametrize("same", [True, False])
def test_a_copy_of_the_embeddings_is_left_out(tmp_path, same, monkeypatch, capsys):
    gguf = pytest.importorskip("gguf")
    import gguf_mix
    a, b = str(tmp_path / "a.gguf"), str(tmp_path / "b.gguf")
    w, rng = gguf.GGUFWriter(a, "llama"), np.random.default_rng(0)
    w.add_uint32("llama.block_count", 1)
    words_in, layer = rng.random((40, 32), np.float32), rng.random((32, 32), np.float32)
    w.add_tensor("token_embd.weight", words_in)
    w.add_tensor("output.weight", words_in if same else words_in + 1)
    w.add_tensor("blk.0.ffn_up.weight", layer)
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
    monkeypatch.setattr(sys, "argv", ["gguf_mix.py", a, b, "--one-output"])
    if not same:
        with pytest.raises(SystemExit) as e:
            gguf_mix.main()
        assert e.value.code == 4 and not os.path.exists(b)
        return
    gguf_mix.main()
    r = gguf.GGUFReader(b)
    T = {t.name: np.array(t.data) for t in r.tensors}
    assert set(T) == {"token_embd.weight", "blk.0.ffn_up.weight"} and np.array_equal(T["token_embd.weight"], words_in) and np.array_equal(T["blk.0.ffn_up.weight"], layer)
    assert int(r.fields["GGUF.tensor_count"].parts[0][0]) == 2 and "llama.block_count" in r.fields


CHAT = {"tools": [{"type": "function", "function": {"name": "weather"}}],
        "messages": [{"role": "user", "content": "Rain in Oslo and Rome?"},
                     {"role": "assistant", "content": '<tool_call>\n{"name": "weather", "arguments": {"city": "Oslo"}}\n</tool_call>\n<tool_call>\n{"name": "weather", "arguments": {"city": "Rome"}}\n</tool_call>'},
                     {"role": "tool", "content": "<tool_response>\nwet\n</tool_response>\n<tool_response>\ndry\n</tool_response>"},
                     {"role": "assistant", "content": "Oslo is wet, Rome is dry."}]}


class Caller(Letters):
    """a template that knows functions, and demands an answer to every call"""

    def apply_chat_template(self, m, tokenize, enable_thinking, tools=None, add_generation_prompt=False):
        out, open_calls = "{" + ",".join(x["function"]["name"] for x in tools) + "}", []
        for x in m:
            if x["role"] == "tool":
                assert x["tool_call_id"] == open_calls.pop(0)
            open_calls += [c["id"] for c in x.get("tool_calls", ())]
            out += f"[{x['role'][0]}]{x['content']}" + "".join(f"<{c['function']['name']} {c['function']['arguments']['city']}>" for c in x.get("tool_calls", ())) + "[/]"
        return out + ("[a]" if add_generation_prompt else "")


def test_a_chat_with_tool_calls_is_written_as_the_template_does():
    assert words.written(Caller(), [CHAT]) == [[("{weather}[u]Rain in Oslo and Rome?[/][a]", "<weather Oslo><weather Rome>"), ("[/][t]wet[/][t]dry[/][a]", "Oslo is wet, Rome is dry.[/]")]]


def test_a_template_without_functions_gets_them_written_plainly(capsys):
    (one,) = words.written(Letters(), [CHAT])   # its template takes no functions
    assert "1 of 1 chats" in capsys.readouterr().out
    assert '"weather"' in one[0][0] and one[0][1] == CHAT["messages"][1]["content"] and one[1][1] == "Oslo is wet, Rome is dry." and "wet\n</tool_response>" in one[1][0]


def test_a_template_that_drops_the_calls_is_noticed():
    class Deaf(Letters):
        def apply_chat_template(self, m, tools=None, **k):
            return Letters.apply_chat_template(self, m, **k)
    told = json.loads(json.dumps(CHAT))
    told["messages"][0]["content"] += " Ask weather."   # the name is there, the list and the calls are not
    assert '"weather"' in words.written(Deaf(), [told])[0][0][0]


def test_only_what_the_assistant_says_counts_in_a_score(tmp_path):
    p = str(tmp_path / "x.words")
    count = np.ones((2, 100), bool)
    count[:, -1] = False
    words.save(p, np.zeros((2, 100)), count)
    assert words.scored(p) == 1   # llama-perplexity counts these very words
    count[:, 50:] = False
    count[0, 60:67] = count[1, 70:77] = True
    words.save(p, np.zeros((2, 100)), count)
    assert words.scored(p) == 7
    count[:, 50:] = False
    words.save(p, np.zeros((2, 100)), count)
    with pytest.raises(SystemExit, match="nothing counts"):
        words.scored(p)


def test_in_long_chats_only_what_is_said_deep_in_them_counts():
    said = lambda k, a: [("q" * 10, "a" * a)] * k   # Letters: a letter a word
    ids, count = words.deep(Letters(), [said(2, 5), said(20, 5), said(20, 30)], 200, 2)   # the first is shorter than a piece
    assert ids.shape == (2, 200) and not count[:, :100].any() and not count[:, -1].any()
    assert count[0].sum() > count[1].sum() > 0   # the chat in which the assistant says most comes first
    with pytest.raises(SystemExit, match="long enough"):
        words.deep(Letters(), [said(2, 5)], 200, 1)
