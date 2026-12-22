#!/usr/bin/env python3
"""Draw the README's results figure from docs/results.json, for light and dark pages.

    python tools/figure.py"""
import json
import os
from xml.sax.saxutils import escape

DOCS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")
LOOKS = {"light": dict(page="#ffffff", ink="#191919", soft="#666666", grid="#e7e7e7", stock="#8c8c8c", ours="#c2700c"),
         "dark": dict(page="#0d1117", ink="#efefef", soft="#9c9c9c", grid="#303030", stock="#7d7d7d", ours="#d98a1f")}
WIDTH, LEFT, RIGHT, TOP, ROW, BAR = 860, 250, 150, 84, 66, 16


def draw(rows, c):
    top = 0.3   # the axis, in KLD
    x = lambda v: LEFT + (WIDTH - LEFT - RIGHT) * v / top
    end = TOP + ROW * len(rows)
    said = "; ".join(f"{r['model']}, {r['size']}: llama.cpp {r['stock']:.3f}, WickTrim {r['wicktrim']:.3f}" for r in rows)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {end + 34}" role="img" font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
           f"<title>KL divergence from the full model at the same file size, lower is closer. {escape(said)}</title>", f'<rect width="{WIDTH}" height="{end + 34}" fill="{c["page"]}"/>']

    def text(at, y, s, size=13, ink="ink", anchor="start", weight=400):
        out.append(f'<text x="{at:.1f}" y="{y:.1f}" font-size="{size}" fill="{c[ink]}" text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>')

    def bar(y, v, colour):
        w, r = x(v) - LEFT, 4
        out.append(f'<path d="M{LEFT} {y}h{w - r:.1f}a{r} {r} 0 0 1 {r} {r}v{BAR - 2 * r}a{r} {r} 0 0 1 -{r} {r}h-{w - r:.1f}z" fill="{c[colour]}"/>')

    text(16, 28, "Distance from the full model, at the same file size", 17, weight=600)
    for at, colour, name in ((16, "ours", "WickTrim"), (110, "stock", "llama.cpp, same bytes")):
        out.append(f'<rect x="{at}" y="43" width="12" height="12" rx="3" fill="{c[colour]}"/>')
        text(at + 19, 54, name, ink="soft")
    text(WIDTH - 16, 54, "mean KLD on wikitext-2, lower is closer", ink="soft", anchor="end")
    for v in (0, 0.1, 0.2, 0.3):
        out.append(f'<line x1="{x(v):.1f}" x2="{x(v):.1f}" y1="{TOP - 8}" y2="{end}" stroke="{c["grid"]}"/>')
        text(x(v), end + 20, f"{v:g}", 12, "soft", "middle")
    for i, r in enumerate(rows):
        y = TOP + ROW * i + 8
        text(16, y + 14, r["model"], weight=600)
        text(16, y + 32, r["size"], 12, "soft")
        bar(y, r["wicktrim"], "ours")
        bar(y + BAR + 2, r["stock"], "stock")
        text(x(r["wicktrim"]) + 8, y + 13, f"{r['wicktrim']:.3f}", weight=600)
        text(x(r["stock"]) + 8, y + BAR + 15, f"{r['stock']:.3f}", ink="soft")
        text(WIDTH - 16, y + 23, r["note"], 15, anchor="end", weight=600)
    return "\n".join(out) + "\n</svg>\n"


if __name__ == "__main__":
    with open(os.path.join(DOCS, "results.json"), encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    for look, c in LOOKS.items():
        with open(os.path.join(DOCS, f"results-{look}.svg"), "w", encoding="utf-8", newline="\n") as f:
            f.write(draw(rows, c))
