"""part_sweep.cpp's fast arithmetic for the odds must give the plain formula's scores"""
import os
import shutil
import subprocess

import pytest

SRC = os.path.join(os.path.dirname(__file__), "..", "src", "wicktrim", "scripts", "part_sweep.cpp")
MAIN = """
int main() {
    double worst = 0; int bad = 0; unsigned r = 7;
    auto dice = [&] { r = r * 1103515245u + 12345u; return (float) ((r >> 8) % 100000) / 100000.f; };
    for (int n : { 1, 15, 256, 257, 5003 }) for (int k = 0; k < 20; k++) {
        std::vector<float> a(n), b(n), p(n), o(n);
        for (int i = 0; i < n; i++) { a[i] = 60 * dice() - 30; b[i] = a[i] + dice(); }
        auto plain = [&](const std::vector<float> & l, std::vector<float> & x) {
            const float top = *std::max_element(l.begin(), l.end()); double s = 0; for (float v : l) s += exp((double) (v - top));
            const float z = top + (float) log(s); for (int i = 0; i < n; i++) x[i] = l[i] - z; return z; };
        const float z = plain(a, p), y = plain(b, o); double d = 0;
        for (int i = 0; i < n; i++) if (p[i] > -30) d += exp((double) p[i]) * ((double) p[i] - o[i]);
        bad += level(a.data(), n) != z || level(b.data(), n) != y || first_at(a.data(), n, highest(a.data(), n)) != std::max_element(a.begin(), a.end()) - a.begin();
        worst = std::max(worst, fabs(d - away(p.data(), b.data(), y, n)));
    }
    std::vector<float> f(300, 0.f), l = f; l[7] = NAN; bad += std::isfinite(away(f.data(), l.data(), 0, 300));
    printf("%d %g", bad, worst); return 0;
}
"""


@pytest.mark.skipif(not shutil.which("g++"), reason="no g++")
@pytest.mark.parametrize("more", [[], ["-DWIDE="]])   # several numbers at a time, and one kind of processor only
def test_the_fast_odds_are_the_plain_ones(tmp_path, more):
    s = open(SRC, encoding="utf-8").read()
    s = s[s.index("// The odds of a guess take"):s.index("// The experts each word goes to")]
    if more:
        s = "\n".join(x for x in s.split("\n") if not x.startswith("#"))
    (tmp_path / "t.cpp").write_text("".join(f"#include <{x}>\n" for x in ("algorithm", "cmath", "cstdint", "cstdio", "cstring", "vector")) + s + MAIN, encoding="utf-8")
    subprocess.run(["g++", "-O3", "-fno-trapping-math", "-std=c++17", *more, str(tmp_path / "t.cpp"), "-o", str(tmp_path / "t")], check=True)
    bad, worst = subprocess.run([str(tmp_path / "t")], check=True, capture_output=True, text=True).stdout.split()
    assert bad == "0" and float(worst) < 1e-12
