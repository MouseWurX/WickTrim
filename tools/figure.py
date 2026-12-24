#!/usr/bin/env python3
"""Draw the README's graphs from docs/results.json: one for each model and kind of text, with every maker whose files
we scored, and one each of Unsloth's own numbers for Qwen 4 and Glimmer.

    python tools/figure.py

They are the same drawings as on our model pages."""
import json
import os
from decimal import ROUND_HALF_UP, Decimal
from xml.sax.saxutils import escape

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
PAGE, INK, SOFT, GRID, AXIS = "#fff4f0", "#1a1817", "#5b524e", "#e8cfc8", "#8a7f7a"
OURS = "WickTrim"
LOOKS = {OURS: ("#00889c", "circle"), "ISTA DASLab": ("#2f5fc4", "square"), "Xylolabs": ("#b06a00", "up"), "Xylolabs GSQ": ("#b06a00", "up"), "Xylolabs other": ("#b06a00", "diamond"), "llama.cpp": ("#990f3d", "diamond"),
         "Unsloth": ("#a0409a", "down"), "netprojects": ("#6f655f", "down"), "FiskQ": ("#5f6b12", "square"), "mradermacher": ("#2f5fc4", "diamond")}
PLAIN = {"Xylolabs other"}  # drawn hollow and dashed: the same maker as another line, without its special method
SHAPES = {"square": [(-6, -6), (6, -6), (6, 6), (-6, 6)], "up": [(0, -8), (7, 6), (-7, 6)], "down": [(0, 8), (7, -6), (-7, -6)], "diamond": [(0, -8), (8, 0), (0, 8), (-8, 0)]}
RIGHT, FLOOR, TOP = 728, 330, 92
TENTH = Decimal("0.1")


def text(x, y, s, size=14, ink=INK, anchor="middle", bold=False):
    weight = ' font-weight="700"' if bold else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{ink}" text-anchor="{anchor}"{weight}>{escape(s)}</text>'


def error(v):
    return f"{v + 1e-9:.3f}"


def start(height, title, heading, sub):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 {height}" width="760" height="{height}" role="img" font-family="system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif">',
            f"<title>{escape(title)}</title>", f'<rect width="760" height="{height}" rx="8" fill="{PAGE}"/>',
            text(24, 36, heading, 19, anchor="start", bold=True), text(24, 60, sub, ink=SOFT, anchor="start")]


def mark(x, y, maker):
    ink, shape = LOOKS[maker]
    fill, edge = (PAGE, ink) if maker in PLAIN else (ink, PAGE)
    look = f'fill="{fill}" stroke="{edge}" stroke-width="2"/>'
    if shape == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" {look}'
    return '<path d="M' + "L".join(f"{x + dx:.1f} {y + dy:.1f}" for dx, dy in SHAPES[shape]) + f'Z" {look}'


def alt(model, which):
    def said(maker):
        if "why" in maker:
            return maker["why"]
        return ", ".join(f"{model['sizes'][f[0]][0]} GB {error(f[2 + which])}" for f in maker["files"])
    return f"{model['name']}: error on {model['texts'][which]}, lower is better. " + "; ".join(f"{m['name']}: {said(m)}" for m in model["files"]) + "."


def draw_makers(model, which):
    """one joined line a maker, with its numbers in a row underneath"""
    makers, columns, step = model["files"], model["sizes"], model["grid"][which]
    scored = [m for m in makers if "files" in m]
    files = [f for m in scored for f in m["files"]]
    most = max(f[2 + which] for f in files)
    places = [f[1] for f in files] + [at for _, at in columns]
    low, high = min(places), max(places)
    left = 140 if any(len(m["name"]) > 12 for m in makers) else 132
    X = lambda gb: left + 26 + (gb - low) / (high - low) * (RIGHT - left - 48)
    Y = lambda v: FLOOR - v / most * (FLOOR - TOP)
    height = FLOOR + 52 + len(makers) * 24 + (26 if model["note"] else 6)
    out = start(height, alt(model, which), f"{model['name']}: error on {model['texts'][which]}", model["sub"])
    for i in range(int(most / step + 0.001) + 1):
        y = Y(i * step)
        out += [f'<line x1="{left}" x2="736" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID if i else AXIS}"/>', text(left - 10, y + 5, f"{i * step:g}", 13, SOFT, "end")]
    for m in reversed(scored):  # ours last, on top
        points = " ".join(f"{X(f[1]):.1f},{Y(f[2 + which]):.1f}" for f in m["files"])
        dashes = ' stroke-dasharray="5 4"' if m["name"] in PLAIN else ""
        out.append(f'<polyline points="{points}" fill="none" stroke="{LOOKS[m["name"]][0]}" stroke-width="{3.5 if m["name"] == OURS else 2.5}" stroke-linejoin="round"{dashes}/>')
    for m in reversed(scored):
        out += [mark(X(f[1]), Y(f[2 + which]), m["name"]) for f in m["files"]]
    out += [text(X(at), FLOOR + 26, name, 15, bold=True) for name, at in columns] + [text(24, FLOOR + 26, "Size, GB", 13, SOFT, "start")]
    for i, m in enumerate(makers):
        y, ours = FLOOR + 52 + i * 24, m["name"] == OURS
        if "why" in m:
            out += [text(42, y, m["name"], anchor="start"), text(left + 8, y, m["why"], ink=SOFT, anchor="start")]
            continue
        out += [mark(30, y - 5, m["name"]), text(42, y, m["name"], anchor="start", bold=ours)]
        out += [text(X(columns[f[0]][1]), y, error(f[2 + which]).removeprefix("0"), bold=ours) for f in m["files"]]
    if model["note"]:
        out.append(text(24, height - 12, model["note"], 13, SOFT, "start"))
    return "\n".join(out) + "\n</svg>\n"


def unsloth_alt(model):
    return f"{model['name']}: Unsloth's own error numbers, on their test. " + "; ".join(f"{name}, {gb:g} GB: {v:g}" for name, gb, v in model["files"]) + "."


def draw_unsloth(model):
    """Unsloth's published numbers as bars. Their test isn't ours, so they get a graph of their own"""
    rows = model["files"]
    most = max(v for _, _, v in rows)
    out = start(92 + len(rows) * 22, unsloth_alt(model), f"{model['name']}: Unsloth's own numbers, on their own test", model["sub"])
    for i, (name, gb, v) in enumerate(rows):
        y, width = 76 + i * 22, v / most * 460
        out += [text(118, y + 13, name, 13, anchor="end"), text(182, y + 13, f"{Decimal(gb).quantize(TENTH, ROUND_HALF_UP)} GB", 13, SOFT, "end"),
                f'<rect x="194" y="{y}" width="{width:.1f}" height="16" rx="2" fill="{LOOKS["Unsloth"][0]}"/>', text(194 + width + 7, y + 13, error(v), 13, anchor="start", bold=True)]
    return "\n".join(out) + "\n</svg>\n"


def graphs(results):
    """every graph as (file name, its words for people who can't see it, the drawing)"""
    for model in results["makers"]:
        for which, name in enumerate(model["parts"]):
            yield f"{model['file']}-{name}.svg", alt(model, which), draw_makers(model, which)
    for model in results["unsloth"]:
        yield f"{model['file']}-unsloth.svg", unsloth_alt(model), draw_unsloth(model)


def load():
    with open(os.path.join(DOCS, "results.json"), encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    os.makedirs(os.path.join(DOCS, "graphs"), exist_ok=True)
    for name, words, svg in graphs(load()):
        with open(os.path.join(DOCS, "graphs", name), "w", encoding="utf-8", newline="\n") as f:
            f.write(svg)
        print(words)
