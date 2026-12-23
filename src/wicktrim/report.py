"""report.md (which is also a start for a model card) and report.json."""
import json
import os

WORDS = {"better": "Closer to the full model than every other file it was tested against.",
         "slower": "Closer to the full model than every other file it was tested against, but it writes at under 90% of the speed of one of them.",
         "tie": "No clear difference from another file it was tested against. Use the stock file: it is the safer pick.",
         "worse": "Further from the full model than another file it was tested against. Use that one instead.",
         "broken": "Do not use this file. It fails a simple question the full model answers."}


NAMES = {"output.weight": "the output head", "token_embd.weight": "the word embeddings"}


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
    p, rd, t = i["prices"], i["rounding"], i["text"]
    L = [f"# {i['file']}", "", f"Made from `{i['model']}` with [WickTrim](https://github.com/MouseWurX/WickTrim), at the size of llama.cpp's own {i['size']} file.",
         "", f"**{WORDS[i['verdict']]}**", ""] + [f"- {w[0].upper()}{w[1:]}" for w in i["why"]]
    if i["quick"]:
        L += ["", "This was a quick run: little text was read and tested, so treat every number as a rough one."]
    L += ["", "## Test: wikitext-2", "", *table(i["results"]["test"], i)]
    if i["results"].get("code"):
        L += ["", "## Test: source code that nothing was planned on", "", *table(i["results"]["code"], i)]
    if i["results"].get("yours"):
        L += ["", "## Test: the model's own answers to prompts that were held back", "", *table(i["results"]["yours"], i)]
    L += ["", "KLD is how far the file's next-word odds are from the full model's. It does not say how well the file does a job; test that on your own work.",
          "", "## What was done", "",
          f"- Text read: {'wikitext-2 and source code' if not t['answers'] else str(t['answers']) + ' of the model' + chr(39) + 's own answers, mixed with wikitext-2 and source code'}.",
          f"- {i['planned']} weights were planned: " + ", ".join(f"{n} at {k}" for k, n in sorted(i["types"].items(), key=lambda x: -x[1])) + "."]
    if i.get("kept"):
        L.append(f"- {i['kept']} small matrices were kept at 8 bits. The plan spent that much less, so the file is no bigger.")
    if i.get("parts"):
        L.append("- The parts outside the layers were planned too: " + ", ".join(f"{NAMES[n]} at {t}" for n, t in sorted(i["parts"].items())) + ".")
    elif i.get("parts_why"):
        L.append(f"- The output head and the word embeddings are as in the stock file: {i['parts_why']}.")
    if i.get("unplanned"):
        L.append("- Under 8 bits without a plan, as in the stock file: " + ", ".join(f"`{n}` at {t}" for n, t in sorted(i["unplanned"].items())) + ".")
    L.append({"good": "- The price list was checked against real layers and ranked them well enough to use as it was.",
              "corrected": "- The price list ranked some layers wrongly, so it was put on the scale of the layers that were measured for real.",
              "not checked": f"- The price list was not checked on real layers ({p.get('why', '')})."}[p["state"]])
    g = i.get("gate") or {}
    if g.get("state") in ("won", "lost"):
        L.append(f"- Before the rounding, the plan was held against {g['against']} with both rounded the ordinary way: " + ("it was closer." if g["state"] == "won" else "**it was not expected to win, and was made anyway.**")
                 + " " + "; ".join(g["why"]) + "." + (" The plan had been made again from corrected prices." if g["remade"] else ""))
    elif g:
        L.append(f"- Whether the plan would win was not checked first ({g['why']}).")
    if rd["used"]:
        L.append(f"- Better rounding was used: KLD {rd['plan']['kld']:.4f} before, {rd['rounded']['kld']:.4f} after on Wikipedia text, {rd['code']['plan']['kld']:.4f} before, {rd['code']['rounded']['kld']:.4f} after on code.")
    else:
        L.append(f"- Better rounding was not used: {rd.get('why', 'it did not lower the KLD')}.")
    L += [f"- llama.cpp {i['llama_cpp']}.", f"- sha256 `{i['sha256']}`", "", "Credits: see CREDITS.md in the WickTrim repository. The model's own licence still applies to this file.", ""]
    with open(os.path.join(folder, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    with open(os.path.join(folder, "report.json"), "w", encoding="utf-8") as f:
        json.dump(i, f, indent=1)
