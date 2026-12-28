"""The first look at a model, the time limit, the save step and the start script. Nothing is downloaded and no real computer is read."""
import json
import os
import shutil
import subprocess
import urllib.error

import pytest

from wicktrim import cli, limit, look, make, rivals, save
from wicktrim.scripts import cores

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIST = 'TEXT_MODEL_MAP: dict[str, str] = {\n    "Qwen3ForCausalLM": "qwen",\n    "Llama": "llama",\n}\n\nMMPROJ_MODEL_MAP: dict[str, str] = {\n    "Eye": "eye",\n}\n'
CONFIG = {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], "tie_word_embeddings": True}


def small(layers=28):
    """the weights of Qwen3 0.6B, as its file names them"""
    W = {"lm_head.weight": ("BF16", [151936, 1024]), "model.embed_tokens.weight": ("BF16", [151936, 1024]), "model.norm.weight": ("BF16", [1024])}
    for i in range(layers):
        for n, s in {"self_attn.q_proj": [2048, 1024], "self_attn.k_proj": [1024, 1024], "self_attn.v_proj": [1024, 1024], "self_attn.o_proj": [1024, 2048], "self_attn.q_norm": [128], "mlp.up_proj": [3072, 1024],
                     "mlp.gate_proj": [3072, 1024], "mlp.down_proj": [1024, 3072], "input_layernorm": [1024]}.items():
            W[f"model.layers.{i}.{n}.weight"] = ("BF16", s)
    return W


def seen(config=CONFIG, W=None, knows=lambda kind: True):
    return look.look(config, W or small(), look.known_designs(LIST), knows)


def test_the_count_is_the_real_one():
    """study 49 tested 197 parts of this model in 4,728 tests"""
    i = seen()
    assert (i["parts"], i["tests"], i["readings"], i["no"]) == (197, 4728, 33096, [])


def test_experts_of_a_layer_are_one_part():
    W = {f"model.layers.0.mlp.experts.{e}.up_proj.weight": ("BF16", [512, 1024]) for e in range(8)} | {"model.layers.0.mlp.gate.weight": ("BF16", [8, 1024])}
    i = seen(W=W)
    assert i["parts"] == 1 and i["experts"]


def test_models_that_cannot_work_are_named():
    assert "convert" in seen({**CONFIG, "architectures": ["New"]})["no"][0]
    assert "transformers" in seen(knows=lambda kind: False)["no"][0]
    assert not seen(knows=lambda kind: None)["no"]   # transformers isn't there to ask
    assert "squeezed already" in seen({**CONFIG, "quantization_config": {}})["no"][0]
    assert not seen({"model_type": "eye", "architectures": ["Eye"], "text_config": {"architectures": ["Llama"]}})["no"]
    assert "can't work" in "\n".join(look.words(seen({**CONFIG, "architectures": ["New"]}), "a/b", "4"))


@pytest.mark.parametrize("billions,want", [(0.6, "4"), (24, "4"), (32, "14GB"), (100, "3")])
def test_a_size_is_picked(billions, want):
    assert look.default_size(billions * 1e9) == want


def test_a_computer_that_is_too_small_is_told_why():
    i = seen()
    assert not look.room(i, [16e9], 1e9, 1e12) and not look.room(i, [], 16e9, 1e12)
    assert "graphics memory" in look.room(i, [1e9])[0] and "main memory" in look.room(i, [], 1e9)[0] and "disk" in look.room(i, [16e9], None, 1e9)[0]


def hub(files, config=CONFIG, code=None):
    head = json.dumps({"__metadata__": {}, "a.weight": {"dtype": "BF16", "shape": [2, 256], "data_offsets": [0, 1024]}}).encode()
    whole = len(head).to_bytes(8, "little") + head

    def fetch(url, token=None, part=None):
        if code:
            raise urllib.error.HTTPError(url, code, "no", {}, None)
        if "/api/models/" in url:
            return json.dumps({"siblings": [{"rfilename": f} for f in files]}).encode()
        return json.dumps(config).encode() if url.endswith("config.json") else whole[part[0]:part[1] + 1]
    return fetch


def test_a_model_on_hugging_face_is_read_from_its_first_bytes():
    assert look.of_hub("a/b", fetch=hub(["config.json", "model.safetensors"])) == (CONFIG, {"a.weight": ("BF16", [2, 256])})
    with pytest.raises(look.Cant, match="only has GGUF"):
        look.of_hub("a/b", fetch=hub(["x.gguf"]))
    for code, words in ((403, "accept"), (404, "no model"), (500, "500")):
        with pytest.raises(look.Cant, match=words):
            look.of_hub("a/b", fetch=hub([], code=code))


def test_one_card_comes_before_several():
    m = lambda n, k, mem, cost: {"name": n, "ephemeralStorage": "1000 GB", "unitCostUSD": cost, "accelerator": {"manufacturer": "Nvidia", "quantity": k, "vram": f"{mem} GB"}}
    fetch = lambda url: json.dumps([m("four", "4", 96, 0.01), m("big", "1", 96, 0.05), m("small", "1", 1, 0.001), {"name": "cpu", "ephemeralStorage": "9 GB", "unitCostUSD": 0, "accelerator": None}]).encode()
    assert [x[0] for x in look.rentals(seen(), fetch=fetch)] == ["big", "four"]


def test_the_limit_stops_a_run_that_can_not_make_it():
    t = [0]
    of = lambda hours, price=None: limit.Limit(hours, price, now=lambda: t[0])
    assert of(1).forecast(10, 600) is None   # too early to say
    L = of(5, 2.0)
    assert "about 2.0 hours more, $4.00" in L.forecast(50, 120) and L.forecast(60, 9999) is None   # said once
    with pytest.raises(limit.Over, match="over the limit of 5 hours"):
        of(5).forecast(50, 120, rounds_left=2, minutes_of_one=130)
    assert of(None).forecast(50, 9999) and of(None).watch() is None


def test_only_finished_files_are_saved(tmp_path):
    for f in ("m.gguf", "report.md", "other.gguf"):
        (tmp_path / f).write_text("x")
    assert save.finished(str(tmp_path), {"file": "m.gguf", "eye": None}) == ["m.gguf", "report.md"]
    assert save.place(None) is None and save.place("me/m") == "me/m"
    with pytest.raises(SystemExit, match="yourname/my-model"):
        save.place("https://huggingface.co/me/m")


@pytest.mark.parametrize("page,yes", [("bartowski/Qwen_Qwen3-4B-GGUF", True), ("m/Qwen3-4B-i1-GGUF", True), ("ISTA-DASLab/Qwen3-4B-GGUF-GSQ", True), ("a/Qwen3-4B-Q4_K_M-GGUF", True), ("a/Qwen3-4B-Uncensored-GGUF", False),
                                      ("a/Parable-Qwen3-4B-GGUF", False), ("a/Qwen3-4B-128K-GGUF", False), ("a/Qwen3-4B-qat-GGUF", False), ("a/Qwen3-4Bx-GGUF", False)])
def test_a_fine_tune_is_no_rival(page, yes):
    assert rivals.same_model(page, "Qwen/Qwen3-4B") == yes


def test_rivals_are_of_one_size_and_of_different_makers():
    F = [("a/m", 9, "x", 1000), ("a/m", 9, "y", 1002), ("b/m", 8, "x", 1005), ("c/m", 7, "x", 960), ("d/m", 6, "x", 1100), ("e/m", 5, "x", 1008), ("f/m", 4, "x", 1008)]
    got = rivals.pick(F, 1000)
    assert [f[0] for f in got] == ["a/m", "b/m", "e/m"] and max(f[3] for f in got) <= 1.01 * min(f[3] for f in got)
    assert all(f[3] <= 1000 for f in rivals.pick(F, 1000, most_bytes=1000))   # a size in GB is a limit
    assert rivals.pick(F, 5000) == []


def test_the_size_is_that_of_others_files_of_the_same_type():
    F = [("a/m", 9, "m.IQ4_XS.gguf", 450), ("b/m", 8, "m-IQ4_XS.gguf", 368), ("c/m", 7, "m-Q4_K_S.gguf", 340)]
    assert rivals.size_of(F, 335, "IQ4_XS") == 368 and rivals.size_of(F, 900, "IQ4_XS") == 900


def test_a_run_that_goes_on_has_the_same_rivals(tmp_path):
    def fetch(url, token=None):
        return json.dumps([{"path": "M-IQ4_XS.gguf", "size": 562500000}, {"path": "mmproj.gguf", "size": 562500000}] if "/tree/" in url else [{"id": "a/M-GGUF", "downloads": 3}, {"id": "a/M-WickTrim-GGUF"}]).encode()
    took = lambda r, n, to: (os.makedirs(to, exist_ok=True), open(os.path.join(to, n), "w").close(), os.path.join(to, n))[2]
    assert rivals.find("o/M", "4", 1e9, str(tmp_path), fetch=fetch, download=took, say=lambda *_: None) == [str(tmp_path / "rivals" / "a--M-GGUF" / "a--M-IQ4_XS.gguf")]
    assert rivals.find("o/M", "4", 1e9, str(tmp_path), fetch=None, download=took, say=lambda *_: None) == [str(tmp_path / "rivals" / "a--M-GGUF" / "a--M-IQ4_XS.gguf")]


def test_two_makers_with_the_same_file_are_one_rival(tmp_path):
    (tmp_path / "rivals.json").write_text(json.dumps([["a/M", "x.gguf"], ["b/M", "x.gguf"], ["c/M", "x.gguf"]]))
    def took(r, n, to):
        os.makedirs(to, exist_ok=True)
        with open(os.path.join(to, n), "w") as f:
            f.write("other" if r == "b/M" else "same")
        return os.path.join(to, n)
    said = []
    got = rivals.find("o/M", "4", 1e9, str(tmp_path), download=took, say=said.append)
    assert [os.path.basename(f) for f in got] == ["a--x.gguf", "b--x.gguf"] and "c/M's file is a copy of a/M's" in said[-1]


def test_files_that_are_found_go_in_as_if_they_were_named(monkeypatch, tmp_path):
    monkeypatch.setattr(look, "model", lambda *_: {"weights": 1e9, "sees": False})
    monkeypatch.setattr(rivals, "find", lambda model, size, *_, **__: [f"{size}.gguf"])
    monkeypatch.setattr(cli, "run", lambda a, info: got.append((a.size, a.beat)) or 0)
    got = []
    cli.main(["make", "o/M", "--out", str(tmp_path), "--beat", "find"]), cli.main(["make", "o/M", "--out", str(tmp_path), "--beat", "find", "--size", "3"])
    assert got == [(None, ["4.gguf"]), (None, ["3.gguf"])]


def test_files_of_one_name_are_refused(tmp_path):
    F = [tmp_path / d / "M.gguf" for d in "ab"]
    for f in F:
        f.parent.mkdir(), f.write_bytes(b"GGUF")
    with pytest.raises(SystemExit, match="both named M.gguf"):
        make.to_beat([str(f) for f in F])


def test_a_found_file_of_another_model_is_left_out(monkeypatch):
    ours = {f"blk.{i}.a.weight": ("F16", 1, [64, 64]) for i in range(4)}
    monkeypatch.setattr(make, "tensors", lambda f: ours if f == "good" else {n: ("Q4_K", 1, [32, 64]) for n in ours})
    said = []
    assert make.only_of(ours, ["bad", "good"], said.append) == ["good"] and "another shape" in said[0]


def test_a_rented_part_of_a_computer_is_not_the_whole_computer(tmp_path):
    (tmp_path / "cpu.max").write_text("100000 100000\n"), (tmp_path / "memory.max").write_text("5000000\n")
    assert cores.cores(str(tmp_path)) == 1 and cores.memory(str(tmp_path)) in (5000000, None)
    whole = cores.cores(str(tmp_path / "none"))
    (tmp_path / "cpu.max").write_text("max 100000\n"), (tmp_path / "memory.max").write_text("max\n")
    assert cores.cores(str(tmp_path)) == whole >= 1


@pytest.mark.parametrize("old", [False, True])
def test_free_memory_is_what_is_left_of_the_rent(tmp_path, old):
    d = tmp_path / "memory" if old else tmp_path
    d.mkdir(exist_ok=True)
    (tmp_path / "meminfo").write_text("MemTotal: 900000 kB\nMemAvailable: 500000 kB\n")
    assert cores.free(str(tmp_path), str(tmp_path / "meminfo")) == 512000000
    (d / ("memory.limit_in_bytes" if old else "memory.max")).write_text("9000000\n")
    (d / "memory.stat").write_text("cache 5\ntotal_rss 1000000\n" if old else "anon 1000000\nfile 7000000\n")
    assert cores.free(str(tmp_path), str(tmp_path / "meminfo")) == 8000000
    assert cores.free(str(tmp_path), str(tmp_path / "none")) is None


sh = pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="a Linux script")


def start(tmp_path, *args, code=0, **env):
    """start.sh with every program that it calls replaced by one that writes down how it was called"""
    b, home = tmp_path / "bin", tmp_path / "me"
    b.mkdir(exist_ok=True), home.mkdir(exist_ok=True)
    for t in ("git", "cmake", "make", "g++", "curl", "python3", "runpodctl", "vastai", "mountpoint"):
        rc = env.get("LOOK_CODE", 0) if t == "python3" else 0
        (b / t).write_text(f'#!/bin/sh\necho "{t} $*" >>"{tmp_path}/calls"\ncase "$*" in *wicktrim*) exit {rc};; esac\nexit {env.get("MOUNT", 1) if t == "mountpoint" else 0}\n')
        (b / t).chmod(0o755)
    (tmp_path / "fails").write_text("x\n" * env.pop("FAILS", 0))
    (b / "git").write_text(f'''#!/bin/sh
echo "git $*" >>"{tmp_path}/calls"
case "$*" in *fetch*) if [ -s "{tmp_path}/fails" ]; then tail -n +2 "{tmp_path}/fails" >"{tmp_path}/left"; mv "{tmp_path}/left" "{tmp_path}/fails"; exit 1; fi;; esac
''')
    v = home / "wicktrim" / "python" / "bin"
    v.mkdir(parents=True, exist_ok=True)
    for t in ("python", "pip", "vastai", "wicktrim"):
        (v / t).write_text(f'#!/bin/sh\necho "{t} $*" >>"{tmp_path}/calls"\nexit {code if t == "wicktrim" else 0}\n')
        (v / t).chmod(0o755)
    e = {"PATH": f"{b}:/usr/bin:/bin", "HOME": str(home), "WICKTRIM_GRACE": "0", "WICKTRIM_WAIT": "0", "WICKTRIM_FIRST_ENV": "/dev/null", **{k: str(x) for k, x in env.items()}}
    r = subprocess.run(["bash", os.path.join(HERE, "start.sh"), *args, "--folder", str(home / "wicktrim")], env=e, capture_output=True, text=True, timeout=60)
    calls = (tmp_path / "calls").read_text() if (tmp_path / "calls").exists() else ""
    return r.returncode, r.stdout + r.stderr, calls


@sh
def test_the_line_runs_the_program_with_what_it_was_given(tmp_path):
    code, said, calls = start(tmp_path, "a/My-Model", "--size", "14GB")
    assert code == 0, said
    assert f"wicktrim make a/My-Model --out {tmp_path}/me/wicktrim/My-Model --llama {tmp_path}/me/wicktrim/llama.cpp --size 14GB --beat find" in calls
    assert "stop" not in calls


@sh
def test_a_run_that_has_begun_keeps_its_program(tmp_path):
    began = tmp_path / "me" / "wicktrim" / "b.began"
    began.parent.mkdir(parents=True)
    began.write_text("abc123 def456\n")
    code, said, calls = start(tmp_path, "a/b")
    assert "WickTrim abc123" in calls and "llama.cpp def456" in calls and "--update" in said
    (tmp_path / "calls").unlink()
    code, said, calls = start(tmp_path, "a/b", "--update")
    assert "WickTrim main" in calls and "def456" not in calls and "--update" not in calls


@sh
def test_a_model_that_cannot_work_costs_nothing_more(tmp_path):
    code, said, calls = start(tmp_path, "a/b", LOOK_CODE=3)
    assert code == 3 and "cmake -S" not in calls and "wicktrim make" not in calls


@sh
@pytest.mark.parametrize("run_code", [0, 1, 3, 5])
def test_a_rented_machine_is_switched_off(tmp_path, run_code):
    code, said, calls = start(tmp_path, "a/b", code=run_code, CONTAINER_ID=7, CONTAINER_API_KEY="k")
    assert code == run_code and "vastai stop instance 7" in calls


@sh
def test_a_finished_file_can_be_fetched_before_the_machine_is_off(tmp_path):
    done = tmp_path / "me" / "wicktrim" / "b"
    done.mkdir(parents=True), (done / "Wicked-b-0.6B-0.37GB-IQ4_XS.gguf").touch(), (done / "mmproj-Wicked-b-0.6B-0.37GB-IQ4_XS.gguf").touch()
    code, said, calls = start(tmp_path, "a/b", CONTAINER_ID=7, CONTAINER_API_KEY="k")
    assert f"your file is {done}/Wicked-b-0.6B-0.37GB-IQ4_XS.gguf. Fetch it now" in said and "vastai stop instance 7" in calls


@sh
def test_a_rented_machine_stays_on_when_asked_or_when_the_file_would_be_lost(tmp_path):
    assert "stop" not in start(tmp_path, "a/b", "--stay-on", CONTAINER_ID=7, CONTAINER_API_KEY="k")[2]
    (tmp_path / "calls").unlink()
    code, said, calls = start(tmp_path, "a/b", RUNPOD_POD_ID="p")
    assert code == 1 and "no volume" in said and "wicktrim make" not in calls and "stop pod p" in calls   # before anything is paid for
    (tmp_path / "calls").unlink()
    code, said, calls = start(tmp_path, "a/b", "--save", "me/m", RUNPOD_POD_ID="p")
    assert "no key of its own" in said and "runpodctl stop pod p" in calls
    (tmp_path / "calls").unlink()
    code, said, calls = start(tmp_path, "a/b", "--save", "me/m", code=1, RUNPOD_POD_ID="p", RUNPOD_API_KEY="k")   # it failed: nothing is there to lose
    assert "no key" not in said and "stop pod p" in calls
    (tmp_path / "calls").unlink()
    done = tmp_path / "me" / "wicktrim" / "b"
    done.mkdir(), (done / "Wicked-b-1.2GB-IQ4_XS.gguf").touch()   # finished, but it couldn't be saved
    code, said, calls = start(tmp_path, "a/b", "--save", "me/m", code=1, RUNPOD_POD_ID="p")
    assert "NOT switching" in said and "stop pod" not in calls and "pod stop" not in calls


@sh
def test_why_a_run_ended_is_in_its_own_log(tmp_path):
    odds = tmp_path / "me" / "wicktrim" / "b" / "work" / "gate" / "scores" / "judge-wiki" / "base.kld"
    odds.parent.mkdir(parents=True), odds.touch()
    start(tmp_path, "a/b", code=3, CONTAINER_ID=7, CONTAINER_API_KEY="k")
    assert "ended without a file worth using" in (tmp_path / "me" / "wicktrim" / "b.log").read_text().splitlines()[-1]
    assert not odds.exists()   # gigabytes that could leave no room for that line


@sh
@pytest.mark.parametrize("volume, mount, folder, gone", [("v", 0, "/workspace/wicktrim", True), ("", 0, "/workspace/wicktrim", False), ("v", 1, "/workspace/wicktrim", False), ("v", 0, "/root/wicktrim", False)])
def test_a_pod_that_cannot_be_stopped_is_deleted_only_if_everything_is_on_its_network_volume(tmp_path, volume, mount, folder, gone):
    with open(os.path.join(HERE, "start.sh"), encoding="utf-8") as f:
        parts = f.read().rsplit("main ", 1)[0]   # its functions, without the run
    (tmp_path / "parts.sh").write_text(parts + f"""
runpodctl() {{ echo "runpodctl $*" >>{tmp_path}/said; [ "$2" = delete ]; }}
curl() {{ return 1; }}
mountpoint() {{ return {mount}; }}
STAY=0 SAVED=1 HOME_DIR={folder} OUT={tmp_path}/b
switch_off
""")
    e = {"PATH": "/usr/bin:/bin", "WICKTRIM_GRACE": "0", "RUNPOD_POD_ID": "p", "RUNPOD_VOLUME_ID": volume}
    said = subprocess.run(["bash", str(tmp_path / "parts.sh")], env=e, capture_output=True, text=True, timeout=60).stdout + (tmp_path / "said").read_text()
    assert ("pod delete p" in said) == gone and ("COULDN'T SWITCH IT OFF" in said) == (not gone)


@sh
def test_a_dropped_line_is_tried_again(tmp_path):
    code, said, calls = start(tmp_path, "a/b", FAILS=3)
    assert code == 0 and said.count("Trying again") == 3 and "wicktrim make" in calls
    (tmp_path / "calls").unlink()
    code, said, calls = start(tmp_path, "a/b", FAILS=99, CONTAINER_ID=7, CONTAINER_API_KEY="k")
    assert code == 1 and "couldn't get WickTrim" in said and "vastai stop instance 7" in calls


@sh
def test_a_rented_machine_is_known_over_ssh_too(tmp_path):
    (tmp_path / "environ").write_bytes(b"A=1\0CONTAINER_ID=7\0CONTAINER_API_KEY=k=\0")
    code, said, calls = start(tmp_path, "a/b", WICKTRIM_FIRST_ENV=tmp_path / "environ")
    assert "vastai stop instance 7 --api-key k=" in calls


@sh
def test_a_hugging_face_job_needs_a_place_to_save(tmp_path):
    code, said, calls = start(tmp_path, "a/b", HF_JOB_DISK_GB=50)
    assert code == 1 and "--save" in said and "wicktrim make" not in calls
