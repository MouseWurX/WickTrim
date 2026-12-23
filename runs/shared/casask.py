#!/usr/bin/env python3
"""casask.py LLAMA_SERVER FILE.gguf complete.txt ask.json: does the file still answer? Two sanity prompts (wick_budget.py reads
complete.txt), 10 short questions and 4 longer replies in the model's own chat form (thinking off), checked for loops."""
import atexit, json, os, re, subprocess, sys, time, urllib.request

exe, f, comp, dst = sys.argv[1:5]; URL = "http://127.0.0.1:18080"
srv = subprocess.Popen([exe, "-m", f, "-c", "4096", "-np", "1", "-ngl", os.environ.get("NGL", "99"), "--host", "127.0.0.1", "--port", "18080"], stdout=subprocess.DEVNULL, stderr=open(dst + ".log", "w"))
atexit.register(srv.kill)
def ask(path, body=None):
    r = urllib.request.Request(URL + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    return json.load(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=600))
for i in range(600):
    if srv.poll() is not None: sys.exit(f"casask: llama-server stopped, see {dst}.log")
    try: ask("/health"); break
    except OSError: time.sleep(1)
else: sys.exit("casask: llama-server not ready in 10 minutes")
def run(p, n, **more): return ask("/completion", {"prompt": p, "n_predict": n, "temperature": 0, "cache_prompt": False, **more})["content"]
chat = lambda q: f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think></think>"
def loops(t):
    """a run of 8 words said three times or more"""
    w = t.split(); c = {}
    for i in range(len(w) - 7): k = " ".join(w[i:i + 8]); c[k] = c.get(k, 0) + 1
    return max(c.values(), default=0) >= 3
with open(comp, "w") as o:
    for q in ("The capital of France is", "Two plus two equals"): o.write(q + "\t" + re.sub(r"\s+", " ", run(q, 12))[:120] + "\n")
ASK = [("What is the chemical symbol for gold? Answer in one word.", r"\bAu\b"), ("What is the largest planet in our solar system?", r"Jupiter"), ("Who wrote Romeo and Juliet?", r"Shakespeare"),
       ("What is 17 + 25?", r"\b42\b"), ("What is 9 times 7?", r"\b63\b"), ("Which day comes after Wednesday?", r"Thursday"), ("What gas do plants take in from the air for photosynthesis?", r"carbon dioxide|CO2|CO₂"),
       ("What is the capital of Japan?", r"Tokyo"), ("How many legs does a spider have?", r"\b8\b|eight"), ("Write a Python expression that gives the length of a list called xs.", r"len\(xs\)")]
LONG = ["Explain how a bicycle stays upright, in three paragraphs.", "Write a Python function that checks whether a string is a palindrome, then explain it.",
        "Give me a packing list for a week of camping, grouped by kind.", "Write a bash script that finds the ten largest files under a folder, and explain each line."]
got = []
for q, rx in ASK: t = run(chat(q), 60); got.append({"q": q, "right": bool(re.search(rx, t, re.I if rx != r"\bAu\b" else 0)), "reply": t[:300]})
long = [{"q": q, "loops": loops(t), "reply": t} for q in LONG for t in [run(chat(q), 400, temperature=0.7, top_p=0.95, seed=7)]]
r = {"right": sum(g["right"] for g in got), "asked": len(got), "looped": sum(x["loops"] for x in long), "long": len(long), "short": got, "replies": long}
json.dump(r, open(dst, "w"), indent=1, ensure_ascii=False); print(f"{r['right']} of {r['asked']} questions right, {r['looped']} of {r['long']} long replies loop")
