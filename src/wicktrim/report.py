"""report.md (which is also a start for a model card) and report.json."""
import json
import os

from .pictures import ALL_KINDS as KINDS

WORDS = {"better": "Closer to the full model than every other file it was tested against.",
         "slower": "Closer to the full model than every other file it was tested against, but it writes at under 90% of the speed of one of them.",
         "tie": "No clear difference from another file it was tested against. Use the stock file: it is the safer pick.",
         "worse": "Further from the full model than another file it was tested against. Use that one instead.",
         "broken": "Do not use this file. It fails a simple question the full model answers."}



def summary(i):
    return "\n".join([f"Result: {i['verdict'].upper()}. {WORDS[i['verdict']]}"] + [f"  - {w}" for w in i["why"]])


def table(res, i):
    speed = i["results"].get("speed") or {}
    out = ["| File | Size | KLD (lower is closer) | Same next word | Writing speed |", "|---|---|---|---|---|"]
    for k, r in res.items():
        top = f"{r['same_top']:.1f}%" if r["same_top"] is not None else "not measured"
        s = f"{speed[k]:.1f} t/s" if speed.get(k) else "not measured"
        out.append(f"| {k} | {i['bytes'][k] / 1e9:.2f} GB | {r['kld']:.4f} ± {r['pm']:.4f} | {top} | {s} |")
    return out


def write(folder, i):
    rd, t = i["rounding"], i["text"]
    L = [f"# {i['file']}", "", f"Made from `{i['model']}` with [WickTrim](https://github.com/MouseWurX/WickTrim), at the size of {i['beat'] or "llama.cpp's own " + i['size'] + ' file'}.",
         "", f"**{WORDS[i['verdict']]}**", ""] + [f"- {w[0].upper()}{w[1:]}" for w in i["why"]]
    if not i["beat"]:
        L += ["", "Only llama.cpp's own files were tested against. Whether it is closer than other makers' files is not known: name one with `--beat`."]
    L += ["", "Nothing below was read before the test: not for the importance matrix, not for the prices, not for the rounding. The check of the plan before the rounding did read it, as pass or fail.", "", "## Test: Wikipedia (wikitext-2)", "", *table(i["results"]["test"], i)]
    if i.get("eye"):
        L += ["", f"This model can see. Its picture reader is `{i['eye']}`, planned together with the model: sizes here are of both files. " + ("Other makers' files were read with their own picture readers, llama.cpp's with an 8-bit one." if i["rival_eyes"] else "llama.cpp's own files were read with an 8-bit picture reader, any other maker's with the full 16-bit one.") + " The picture reader itself has llama.cpp's ordinary rounding."]
    for n, said in KINDS.items():
        if i["results"].get(n):
            L += ["", f"## Test: {said}", "", *table(i["results"][n], i)]
    if i["results"].get("yours"):
        L += ["", "## Test: the model's own answers to prompts that were held back", "", *table(i["results"]["yours"], i)]
    L += ["", "KLD is how far the file's next-word odds are from the full model's. It does not say how well the file does a job; test that on your own work.",
          "", "## What was done", "",
          f"- Text read: {str(t['answers']) + ' of the model' + chr(39) + 's own answers, mixed with ' if t['answers'] else ''}text on {', '.join(said for n, said in KINDS.items() if n == 'wiki' or i['results'].get(n))}{", inside the model" + chr(39) + "s own chat turn, as is every text it was tested on" if t.get('turn') else ''}.",
          f"- {i['planned']} weights were planned: " + ", ".join(f"{n} at {k}" for k, n in sorted(i["types"].items(), key=lambda x: -x[1])) + "."]
    L += ["- Before the plan, every part of the model was squeezed alone at every size and tested:", "", *(f"  - {x}" for x in i["count"]), "",
          f"- Before the rounding, the plan was held against these finished files on new text of every kind, and was closer: {i['gate']['against']}."]
    L += [f"- The plan as a whole model, against what its parts foretold: {x}." for x in i.get("forecast", [])]
    if i.get("apart") is not None:
        L.append(f"- Planned from half of the test text, it would be {i['apart']:.1%} worse on the other half than a plan made for that.")
    L.append("- The full model's own perplexity on the texts behind the prices: " + ", ".join(f"{n} {p:.1f}" for n, p in i["perplexity"].items()) + ". Over 25 means that it reads them badly, as small models do.")
    L += [f"- Warning: {w}." for w in i["warnings"]]
    if rd["used"]:
        L.append(f"- Better rounding was used: KLD before and after: " + ", ".join(f"{KINDS[n]} {x['plan']['kld']:.4f} and {x['rounded']['kld']:.4f}" for n, x in rd["texts"].items()) + ".")
    else:
        L.append(f"- Better rounding was not used: {rd.get('why', 'it did not lower the KLD')}.")
    L += [f"- llama.cpp {i['llama_cpp']}.", f"- sha256 `{i['sha256']}`", *([f"- sha256 of the picture reader `{i['eye_sha256']}`"] if i.get("eye") else []), "", "Credits: see CREDITS.md in the WickTrim repository. The model's own licence still applies to this file.", ""]
    with open(os.path.join(folder, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as f:
        json.dump(i, f, indent=1)
