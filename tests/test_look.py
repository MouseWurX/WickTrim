"""The first look at a model, the time limit, the save step and the start script. Nothing is downloaded and no real computer is read."""
import json
import os
import shutil
import subprocess
import urllib.error

import pytest

from wicktrim import limit, look, save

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


sh = pytest.mark.skipif(os.name == "nt" or not shutil.which("bash"), reason="a Linux script")


def start(tmp_path, *args, code=0, **env):
    """start.sh with every program that it calls replaced by one that writes down how it was called"""
    b, home = tmp_path / "bin", tmp_path / "me"
    b.mkdir(exist_ok=True), home.mkdir(exist_ok=True)
    for t in ("git", "cmake", "make", "g++", "curl", "python3", "runpodctl", "vastai", "mountpoint"):
        rc = env.get("LOOK_CODE", 0) if t == "python3" else 1 if t == "mountpoint" else 0
        (b / t).write_text(f'#!/bin/sh\necho "{t} $*" >>"{tmp_path}/calls"\ncase "$*" in *wicktrim*) exit {rc};; esac\nexit {1 if t == "mountpoint" else 0}\n')
        (b / t).chmod(0o755)
    v = home / "wicktrim" / "python" / "bin"
    v.mkdir(parents=True, exist_ok=True)
    for t in ("python", "pip", "vastai", "wicktrim"):
        (v / t).write_text(f'#!/bin/sh\necho "{t} $*" >>"{tmp_path}/calls"\nexit {code if t == "wicktrim" else 0}\n')
        (v / t).chmod(0o755)
    e = {"PATH": f"{b}:/usr/bin:/bin", "HOME": str(home), "WICKTRIM_GRACE": "0", **{k: str(x) for k, x in env.items()}}
    r = subprocess.run(["bash", os.path.join(HERE, "start.sh"), *args, "--folder", str(home / "wicktrim")], env=e, capture_output=True, text=True, timeout=60)
    calls = (tmp_path / "calls").read_text() if (tmp_path / "calls").exists() else ""
    return r.returncode, r.stdout + r.stderr, calls


@sh
def test_the_line_runs_the_program_with_what_it_was_given(tmp_path):
    code, said, calls = start(tmp_path, "a/My-Model", "--size", "14GB")
    assert code == 0, said
    assert f"wicktrim make a/My-Model --out {tmp_path}/me/wicktrim/My-Model --llama {tmp_path}/me/wicktrim/llama.cpp --size 14GB" in calls
    assert "stop" not in calls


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
def test_a_rented_machine_stays_on_when_asked_or_when_the_file_would_be_lost(tmp_path):
    assert "stop" not in start(tmp_path, "a/b", "--stay-on", CONTAINER_ID=7, CONTAINER_API_KEY="k")[2]
    code, said, calls = start(tmp_path, "a/b", RUNPOD_POD_ID="p")
    assert "careful" in said and "NOT switching" in said and "pod stop" not in calls
    code, said, calls = start(tmp_path, "a/b", "--save", "me/m", RUNPOD_POD_ID="p")
    assert "runpodctl pod stop p" in calls


@sh
def test_a_hugging_face_job_needs_a_place_to_save(tmp_path):
    code, said, calls = start(tmp_path, "a/b", HF_JOB_DISK_GB=50)
    assert code == 1 and "--save" in said and "wicktrim make" not in calls
