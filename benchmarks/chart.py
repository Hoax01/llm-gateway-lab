"""Render benchmark summaries as dependency-free SVG charts."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape


def render(summary, title):
    colors = {"small": "#38bdf8", "large": "#a78bfa", "routed": "#34d399"}
    max_ms = max(v["median_ms"] for v in summary.values())
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="290" viewBox="0 0 760 290" role="img">',
             f'<title>{escape(title)}</title>',
             '<rect width="760" height="290" rx="12" fill="#0f172a"/>',
             f'<text x="24" y="33" fill="#f8fafc" font-size="19" font-family="sans-serif">{escape(title)}</text>']
    for panel, (metric, label) in enumerate((("accuracy", "Accuracy"), ("median_ms", "Median latency"))):
        x = 24 + panel * 370
        parts.append(f'<text x="{x}" y="70" fill="#cbd5e1" font-size="15" font-family="sans-serif">{label}</text>')
        for i, name in enumerate(("small", "large", "routed")):
            value = summary[name][metric]
            width = 210 * value / (1 if metric == "accuracy" else max_ms)
            y = 91 + i * 57
            display = f"{value:.1%}" if metric == "accuracy" else f"{value/1000:.2f}s"
            parts.extend([
                f'<text x="{x}" y="{y+12}" fill="#e2e8f0" font-size="13" font-family="sans-serif">{name}</text>',
                f'<rect x="{x+65}" y="{y}" width="{width:.1f}" height="16" rx="3" fill="{colors[name]}"/>',
                f'<text x="{x+70+width:.1f}" y="{y+12}" fill="#f8fafc" font-size="12" font-family="sans-serif">{display}</text>'])
    return "".join(parts) + "</svg>"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("summary")
    parser.add_argument("output")
    parser.add_argument("--title", default="Routing benchmark")
    args = parser.parse_args()
    Path(args.output).write_text(render(json.loads(Path(args.summary).read_text(encoding="utf-8-sig")), args.title),
                                 encoding="utf-8")
