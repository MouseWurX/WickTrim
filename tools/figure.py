#!/usr/bin/env python3
"""Draw the README's graphs from docs/results.json: one for each model, ours and llama.cpp's files as two lines (for NemoChonk, ours and two other makers').

    python tools/figure.py

They are the same drawings as on our model pages."""
import json
import os
from xml.sax.saxutils import escape

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
PAGE, INK, SOFT, GRID, OURS, OURS_INK, STOCK = "#fff4f0", "#1a1817", "#5b524e", "#e8cfc8", "#00889c", "#006d7d", "#990f3d"
WIDTH, HEIGHT, LEFT, RIGHT, FLOOR, TOP = 760, 462, 84, 690, 372, 116


def text(x, y, s, size=15, ink=INK, anchor="middle", bold=False):
    weight = ' font-weight="700"' if bold else ""
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{ink}" text-anchor="{anchor}"{weight}>{escape(s)}</text>'


def alt(model):
    return f"{model['name']}: error compared with the full model, lower is better. " + "; ".join(
        f"{r['gb']:g} GB file: WickTrim {r['wicktrim']:.3f}, " + (f"llama.cpp {r['stock']:.3f}" if r["stock"] else "no llama.cpp file") for r in model["files"]) + "."


def draw(model):
    rows, step = model["files"], model["step"]
    pairs, many = [r for r in rows if r["stock"]], len(rows) > 5  # llama.cpp has no file at some sizes
    most, low, high = max(r["stock"] for r in pairs), rows[0]["gb"], rows[-1]["gb"]
    X = lambda r: LEFT + 36 + (r["gb"] - low) / (high - low) * (RIGHT - LEFT - 36)
    Y = lambda v: FLOOR - v / most * (FLOOR - TOP)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" width="{WIDTH}" height="{HEIGHT}" role="img" font-family="system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif">',
           f"<title>{escape(alt(model))}</title>", f'<rect width="{WIDTH}" height="{HEIGHT}" rx="8" fill="{PAGE}"/>',
           text(24, 36, f"{model['name']}: error compared with the full model", 19, anchor="start", bold=True), text(24, 60, "Lower is better", ink=SOFT, anchor="start"),
           f'<circle cx="32" cy="84" r="6" fill="{OURS}"/>', text(47, 89, "WickTrim", anchor="start"), f'<circle cx="142" cy="84" r="6" fill="{STOCK}"/>', text(157, 89, model.get("stock_name", "llama.cpp"), anchor="start")]
    for i in range(int(most / step + 0.001) + 1):
        y = Y(i * step)
        out += [f'<line x1="{LEFT}" x2="736" y1="{y:.1f}" y2="{y:.1f}" stroke="{GRID if i else "#8a7f7a"}"/>', text(LEFT - 10, y + 5, f"{i * step:g}", 13, SOFT, "end")]
    there = [f"{X(r):.1f} {Y(r['stock']):.1f}" for r in pairs]
    back = [f"{X(r):.1f} {Y(r['wicktrim']):.1f}" for r in reversed(rows)]
    out.append(f'<path d="M{" L".join(there + back)} Z" fill="{OURS}" fill-opacity="0.12"/>')
    for key, ink, on in (("stock", STOCK, pairs), ("wicktrim", OURS, rows)):
        out.append(f'<polyline points="{" ".join(f"{X(r):.1f},{Y(r[key]):.1f}" for r in on)}" fill="none" stroke="{ink}" stroke-width="3" stroke-linejoin="round"/>')
        out += [f'<circle cx="{X(r):.1f}" cy="{Y(r[key]):.1f}" r="6" fill="{ink}" stroke="{PAGE}" stroke-width="2"/>' for r in on]
    for r in rows:
        x = X(r) + r.get("nudge", 0)  # keeps the numbers of two files of nearly the same size apart
        out += [text(x, FLOOR + 25, f"{r['gb']:g}" + ("" if many else " GB"), bold=True), text(x, FLOOR + 50, f"{r['wicktrim']:.3f}", ink=OURS_INK, bold=True), text(x, FLOOR + 73, f"{r['stock']:.3f}" if r["stock"] else "none", ink=STOCK)]
    out += [text(14, FLOOR + 25, "Size, GB" if many else "Download", 13, SOFT, "start"), text(14, FLOOR + 50, "WickTrim", 13, OURS_INK, "start"), text(14, FLOOR + 73, "llama.cpp", 13, STOCK, "start")]
    return "\n".join(out) + "\n</svg>\n"


def draw_makers(model):
    """several makers' files, each maker's sizes joined up; the numbers stand beside the points, [x, y] from them"""
    X, Y = lambda gb: 90 + (gb - 26) / (47 - 26) * 630, lambda v: 380 - v / 0.28 * 250
    ink = {OURS: OURS_INK, "#b06a00": "#8a5300"}
    said = "; ".join(f"{m['name']}: " + ", ".join(f"{gb:g} GB {v:.3f}" for gb, v, *_ in m["files"]) for m in model["makers"])
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 440" width="760" height="440" role="img" font-family="system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif">',
           f"<title>{escape(model['name'])}: error on Wikipedia text compared with the full model, lower is better. {said}.</title>", f'<rect width="760" height="440" rx="8" fill="{PAGE}"/>',
           text(24, 36, f"{model['name']}: error on Wikipedia text, by file size", 19, anchor="start", bold=True), text(24, 60, "Compared with the full model. Lower is better.", ink=SOFT, anchor="start")]
    x = 32
    for m in reversed(model["makers"]):
        out += [f'<circle cx="{x}" cy="84" r="6" fill="{m["ink"]}"/>', text(x + 15, 89, m["name"], anchor="start")]
        x += len(m["name"]) * 8 + 50
    for v in (0, 0.1, 0.2):
        out += [f'<line x1="84" x2="736" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="{GRID if v else "#8a7f7a"}"/>', text(74, Y(v) + 5, f"{v:g}", 13, SOFT, "end")]
    out += [text(X(gb), 402, f"{gb} GB", 14, SOFT) for gb in (28, 32, 36, 40, 44)] + [text(410, 426, "Download size", 13, SOFT)]
    for m in model["makers"]:
        out.append(f'<polyline points="{" ".join(f"{X(gb):.1f},{Y(v):.1f}" for gb, v, *_ in m["files"])}" fill="none" stroke="{m["ink"]}" stroke-width="3" stroke-linejoin="round"/>')
    for m in model["makers"]:
        for gb, v, dx, dy in m["files"]:
            out += [f'<circle cx="{X(gb):.1f}" cy="{Y(v):.1f}" r="6" fill="{m["ink"]}" stroke="{PAGE}" stroke-width="2"/>', text(X(gb) + dx, Y(v) + dy, f"{v:.3f}", 14, ink.get(m["ink"], m["ink"]), bold=m["ink"] == OURS)]
    return "\n".join(out) + "\n</svg>\n"


if __name__ == "__main__":
    with open(os.path.join(DOCS, "results.json"), encoding="utf-8") as f:
        results = json.load(f)
    os.makedirs(os.path.join(DOCS, "graphs"), exist_ok=True)
    for model in results["models"]:
        with open(os.path.join(DOCS, "graphs", model["file"] + ".svg"), "w", encoding="utf-8", newline="\n") as f:
            f.write(draw(model))
        print(alt(model))
    with open(os.path.join(DOCS, "graphs", "nemochonk.svg"), "w", encoding="utf-8", newline="\n") as f:
        f.write(draw_makers(results["nemochonk"]))
