#!/usr/bin/env python3
"""glimask.py LLAMA_SERVER FILE.gguf ask.json: does the file still answer? 10 short questions and 4 longer replies in the model's own chat form, least thinking (effort low), checked for loops."""
import atexit, json, os, re, subprocess, sys, time, urllib.error, urllib.request

exe, f, dst = sys.argv[1:4]; URL = "http://127.0.0.1:18080"
srv = subprocess.Popen([exe, "-m", f, "-c", "8192", "-np", "1", "-ngl", os.environ.get("NGL", "99"), "--jinja", "--chat-template-kwargs", '{"reasoning_effort":"low"}', "--host", "127.0.0.1", "--port", "18080"], stdout=subprocess.DEVNULL, stderr=open(dst + ".log", "w"))
atexit.register(lambda: (srv.kill(), srv.wait()))
def ask(path, body=None):
    r = urllib.request.Request(URL + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    return json.load(urllib.request.build_opener(urllib.request.ProxyHandler({})).open(r, timeout=900))
for i in range(600):
    if srv.poll() is not None: sys.exit(f"glimask: llama-server stopped, see {dst}.log")
    try: ask("/health"); break
    except OSError: time.sleep(1)
else: sys.exit("glimask: llama-server not ready in 10 minutes")
RAW = 0; LIM = int(os.environ.get("ASK_WORDS", "1200"))
def run(q, **more):
    msg = [{"role": "user", "content": q}]
    try: m = ask("/v1/chat/completions", {"messages": msg, "max_tokens": LIM, "temperature": 0, "cache_prompt": False, **more})["choices"][0]["message"]
    except urllib.error.HTTPError as e:  # the server could not read the reply's form: take the bare text
        if e.code != 500: raise
        global RAW; RAW += 1; return ask("/completion", {"prompt": ask("/apply-template", {"messages": msg})["prompt"], "n_predict": LIM, "temperature": 0, "cache_prompt": False, **more})["content"], ""
    return m.get("content") or "", m.get("reasoning_content") or ""
def loops(t):
    """a run of 8 words said four times or more"""
    w = t.split(); c = {}
    for i in range(len(w) - 7): k = " ".join(w[i:i + 8]); c[k] = c.get(k, 0) + 1
    return max(c.values(), default=0) >= 4
ASK = [("What is the chemical symbol for gold? Answer in one word.", r"\bAu\b"), ("What is the largest planet in our solar system?", r"Jupiter"), ("Who wrote Romeo and Juliet?", r"Shakespeare"),
       ("What is 17 + 25?", r"\b42\b"), ("What is 9 times 7?", r"\b63\b"), ("Which day comes after Wednesday?", r"Thursday"), ("What gas do plants take in from the air for photosynthesis?", r"carbon dioxide|CO2|CO₂"),
       ("What is the capital of Japan?", r"Tokyo"), ("How many legs does a spider have?", r"\b8\b|eight"), ("Write a Python expression that gives the length of a list called xs.", r"len\(xs\)")]
LONG = ["Explain how a bicycle stays upright, in three paragraphs.", "Write a Python function that checks whether a string is a palindrome, then explain it.",
        "Prove that the square root of 2 is irrational.", "Write a bash script that finds the ten largest files under a folder, and explain each line."]
short = []; long = []
for q, rx in ASK: a, th = run(q); short.append({"q": q, "right": bool(re.search(rx, a or th[-300:], 0 if "Au" in rx else re.I)), "reply": a[:300], "thought": len(th.split())})
for q in LONG: a, th = run(q, temperature=0.7, seed=7); long.append({"q": q, "loops": loops(th + "\n" + a), "reply": a, "thought": len(th.split())})
r = {"right": sum(g["right"] for g in short), "asked": len(short), "looped": sum(x["loops"] for x in long), "long": len(long), "short": short, "replies": long}
json.dump(r, open(dst, "w"), indent=1, ensure_ascii=False); print(f"{r['right']} of {r['asked']} questions right, {r['looped']} of {r['long']} long replies loop" + (f" ({RAW} read as bare text)" if RAW else ""))
