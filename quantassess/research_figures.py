"""Standalone SVG figures generated from saved JSON, with no new timing runs."""

import html, json, math, statistics
from pathlib import Path

D = Path(__file__).resolve().parents[1] / "dist"


def plot(filename, title, series, xlabel, ylabel, log_y=False):
    points = [p for label, ps in series for p in ps]
    xmin, xmax = min(p[0] for p in points), max(p[0] for p in points)
    ys = [math.log10(p[1]) if log_y else p[1] for p in points]
    ymin, ymax = min(ys), max(ys)
    if ymin == ymax:
        ymax = ymin + 1

    def xy(p):
        y = math.log10(p[1]) if log_y else p[1]
        return 80 + 550 * (p[0] - xmin) / max(1, xmax - xmin), 290 - 220 * (
            y - ymin
        ) / (ymax - ymin)

    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="760" height="410"><rect width="760" height="410" fill="white"/>',
        f'<text x="25" y="25" font-size="16">{html.escape(title)}</text>',
        '<path d="M80 60V290H640" fill="none" stroke="black"/>',
    ]
    for i in range(5):
        x = xmin + (xmax - xmin) * i / 4
        y = ymin + (ymax - ymin) * i / 4
        svg += [
            f'<text x="{80+550*i/4}" y="312" text-anchor="middle" font-size="11">{x:.0f}</text>',
            f'<text x="70" y="{294-220*i/4}" text-anchor="end" font-size="11">{10**y if log_y else y:.3g}</text>',
        ]
    for i, (label, ps) in enumerate(series):
        color = ["#087e75", "#b34b38"][i % 2]
        coords = " ".join(f"{xy(p)[0]},{xy(p)[1]}" for p in ps)
        svg.append(
            f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
        for p in ps:
            x, y = xy(p)
            svg.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{color}"/>')
        svg.append(
            f'<text x="85" y="{365+17*i}" font-size="11" fill="{color}">{html.escape(label)}</text>'
        )
    svg += [
        f'<text x="350" y="335" text-anchor="middle" font-size="12">{html.escape(xlabel)}</text>',
        f'<text x="10" y="49" font-size="11">{html.escape(ylabel)}</text>',
        "</svg>",
    ]
    (D / filename).write_text("\n".join(svg))


def run():
    data = json.loads((D / "data-limited.json").read_text())
    plot(
        "data-limited.svg",
        "Limited history: posterior target uncertainty",
        [
            (
                label,
                [
                    (c["history_years"], c["mean_credible_width"][j])
                    for c in data["cases"]
                ],
            )
            for j, label in [
                (1, "Joint attachment mean 95% credible width"),
                (4, "Joint exhaustion mean 95% credible width"),
            ]
        ],
        "Annual history length",
        "Probability width",
        True,
    )
    frontier = json.loads((D / "frontier-v7.json").read_text())
    rows = []
    for c in frontier["cases"]:
        if c["topology"] != "band" or c["countries"] != 64:
            continue
        runs = c["methods"].get("vertex-exhaustion", [])
        times = [r["seconds"] for r in runs if r["status"] == "completed"]
        rows.append(
            {
                "overlap": c["overlap"],
                "shared_frontier_width": c["frontier_width"],
                "vertex_state_axes": c["vertex_state_axes"],
                "status": [r["status"] for r in runs],
                "median_seconds": statistics.median(times) if times else None,
                "min_seconds": min(times) if times else None,
                "max_seconds": max(times) if times else None,
            }
        )
    plot(
        "failure-frontier-width.svg",
        "64-country band topology: frontier growth",
        [
            (
                "Shared-count frontier",
                [(r["overlap"], r["shared_frontier_width"]) for r in rows],
            ),
            (
                "Vertex frontier axes",
                [(r["overlap"], r["vertex_state_axes"]) for r in rows],
            ),
        ],
        "Overlap parameter",
        "Width",
    )
    plot(
        "failure-frontier-runtime.svg",
        "Exact vertex-exhaustion: completed runs only",
        [
            (
                "Median of historical repeats",
                [
                    (r["vertex_state_axes"], r["median_seconds"])
                    for r in rows
                    if r["median_seconds"] is not None
                ],
            )
        ],
        "Vertex frontier axes",
        "Seconds",
        True,
    )
    (D / "failure-frontier-summary.json").write_text(
        json.dumps(
            {
                "source": "Historical frontier-v7.json, 64-country band subset; no new timing runs",
                "scope": "Vertex-exhaustion computes joint exhaustion only",
                "rows": rows,
                "failure_note": "The overlap-8 case timed out. Failures are implementation limits, not quantum crossover evidence.",
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    run()
