"""Render a standalone SVG from the published week-block intervals."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]


def chart():
    with (ROOT / "results/final_2026_uncertainty.csv").open(encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 405" width="960" height="405" role="img" aria-labelledby="title desc">',
           '<title id="title">Brier score gain by minute</title>',
           '<desc id="desc">LightGBM improves on the Brownian baseline at minutes 1, 3, 5 and 10. At minute 14, both intervals cross zero.</desc>',
           '<rect width="960" height="405" fill="#101e30" rx="14"/>',
           '<g font-family="Segoe UI,Arial,sans-serif" fill="#eaf0f7">']

    def label(x, y, s, size=15, color="#c6d2de", weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')

    def x(gain):
        return round(296 + 428000 * gain, 2)

    label(32, 41, "Brier score gain by checkpoint", 25, "#ffffff", 600)
    label(32, 69, "Brownian minus LightGBM   /   Positive values favor LightGBM", 16)
    modes = [("fixed_origin", "#f4c36b", "Fixed origin", -8),
             ("quarterly_walkforward", "#5edbcc", "Quarterly refit", 8)]
    for i, (_, color, name, _) in enumerate(modes):
        left = 640 + 145 * i
        line(left, 39, left + 18, 39, color, 3)
        label(left + 26, 44, name, 15, color, 600)
    for n in range(-1, 7):
        pos = x(n * .0002)
        line(pos, 96, pos, 336, "#93a5b8" if n == 0 else "#25394e", 2 if n == 0 else 1)
        label(pos, 359, f"{n*.0002:.4f}" if n else "0", 14, anchor="middle")
    for idx, k in enumerate((1, 3, 5, 10, 14)):
        center = 118 + idx * 49
        label(34, center + 6, f"Minute {k}", 17, "#ebf0f7", 600)
        for mode, color, _, dy in modes:
            record = next(r for r in rows if r["mode"] == mode and int(r["checkpoint"]) == k)
            lo, mean, hi = [x(float(record[key])) for key in ("ci_low", "brier_gain", "ci_high")]
            cy = center + dy
            line(lo, cy, hi, cy, color, 2.5)
            for end in (lo, hi):
                line(end, cy - 4, end, cy + 4, color, 2)
            out.append(f'<circle cx="{mean}" cy="{cy}" r="5.5" fill="{color}" stroke="#101e30" stroke-width="1.5"/>')
    label(32, 389, "January–October 2026    /    95% intervals from 2,000 week-block resamples    /    44 weeks", 14, "#a4b7c8")
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    (ROOT / "results/brier-gain.svg").write_text(chart(), encoding="utf-8")
