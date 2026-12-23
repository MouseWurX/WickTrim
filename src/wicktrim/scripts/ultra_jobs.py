#!/usr/bin/env python3
"""Take a small sample of the public dataset harness-hub/UltraTerminal as jobs for goal_chats.py: terminal coding, cyber,
knowledge work and a hard split.

  ultra_jobs.py --out ultra-jobs.jsonl [--per-split 15] [--rev bcf97958...] [--seed 20261221] [--max-chars 8000]

Reads only data/<split>.jsonl of the pinned commit. Kept: rows with no usage mark (so nothing the dataset holds out for
testing), training_admissible not false, a licence on the allow list (MIT, BSD, Apache, CC-BY-4.0, ODC-By, public domain;
CC-BY-SA is left out), an instruction of up to --max-chars, and one row per distinct instruction. Then --per-split of
them by a fixed seed. "split": "dev" on the output only means goal_chats.py may read it.
"""

import argparse, json, random, re, sys

REPO = "harness-hub/UltraTerminal"
SPLITS = ("coding", "cyber", "knowledge_work", "hard")
ALLOW = re.compile(
    r"(?i)^(mit|bsd([-_ ][\w.-]+)?|apache([-_ ]?2(\.0)?)?|cc-by-4\.0|odc-by([-_ ][\w.-]+)?|pd|public[-_ ]domain|cc0([-_ ]1\.0)?)$"
)


def keep(row):
    if row.get("usage") is not None:
        return "usage"
    if row.get("training_admissible") is False:
        return "not admissible"
    if row.get("pool") == "dev_panel_100":
        return "dev panel"
    if not ALLOW.match(str(row.get("source_license") or "")):
        return "licence"
    return None


def pick(rows, n, max_chars, seed):
    why, seen, ok = {}, set(), []
    for r in rows:
        w = keep(r)
        ins = (r.get("instruction") or "").strip()
        if not w and not ins:
            w = "no instruction"
        if not w and len(ins) > max_chars:
            w = "too long"
        if not w and ins in seen:
            w = "duplicate"
        if w:
            why[w] = why.get(w, 0) + 1
            continue
        seen.add(ins)
        ok.append(r)
    rnd = random.Random(seed)
    rnd.shuffle(ok)
    return ok[:n], len(ok), why


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-split", type=int, default=15)
    ap.add_argument("--rev", default="bcf9795872190c41f407e20f54dbb053e0b2c298")
    ap.add_argument("--seed", type=int, default=20261221)
    ap.add_argument("--max-chars", type=int, default=8000)
    ap.add_argument("--local", default=None, help="a folder with <split>.jsonl (tests)")
    a = ap.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", a.rev):
        sys.exit("ultra_jobs: --rev must be a full commit")
    out = []
    for sp in SPLITS:
        if a.local:
            path = f"{a.local}/{sp}.jsonl"
        else:
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(REPO, f"data/{sp}.jsonl", repo_type="dataset", revision=a.rev)
        rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
        got, n_ok, why = pick(rows, a.per_split, a.max_chars, a.seed)
        for r in got:
            out.append(
                {
                    "id": re.sub(r"[^\w.]+", "_", str(r.get("task_id")))[:80],
                    "split": "dev",
                    "kind": "agent",
                    "field": f"ultra-{sp.replace('_', '-')}",
                    "prompt": r["instruction"].strip(),
                    "licence": r.get("source_license"),
                }
            )
        print(f"ultra_jobs: {sp}: {len(rows)} rows, {n_ok} allowed, {len(got)} taken; left out {why}", file=sys.stderr)
    with open(a.out, "w", encoding="utf-8") as f:
        for j in out:
            f.write(json.dumps(j, ensure_ascii=False) + "\n")
    print(f"ultra_jobs: {len(out)} jobs from {REPO}@{a.rev[:8]}")


if __name__ == "__main__":
    main()
