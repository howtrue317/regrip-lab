"""Draw every placement whose binary outcome changed with the residual, from audit.csv."""

import csv
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAVY, GREY, TEAL, AMBER = "#132D42", "#4A6379", "#007765", "#AF431F"


def svg(records, lang="en"):
    """No plots are sampled. Axis uses the final 3D distance in millimetres."""
    zh = lang == "zh"

    def tr(en, cn):
        return cn if zh else en

    groups = []
    for split, name in [
        ("audit_shift", tr("SHIFTED", "分布变化")),
        ("audit", tr("REGULAR", "常规")),
    ]:
        rows = [r for r in records if r["split"] == split and r["plane_ok"] != r["residual_ok"]]
        rows.sort(key=lambda r: (-int(r["residual_ok"]), int(r["seed"])))
        if rows:
            groups.append((name, rows))
    n = sum(len(rows) for _, rows in groups)
    height = 174 + 33 * n + 22 * len(groups)
    title = tr(
        f"The residual changed {n} of {len(records):,} outcomes",
        f"{len(records):,} 个场景中，学习残差改变了 {n} 次成败",
    )
    alt = tr(
        "Distance to goal for every changed outcome. Lower is better.",
        "所有成败发生改变的样本到目标的终点距离，越小越好。",
    )
    items = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 {height}" width="1080" height="{height}" role="img">',
        f"<title>{escape(title)}</title><desc>{escape(alt)}</desc>",
        f'<rect width="1080" height="{height}" fill="#F6F9FA" rx="16"/>',
        '<g font-family="Arial, Helvetica, PingFang SC, Microsoft YaHei, sans-serif">',
    ]

    def text(x, y, message, sz=17, c=GREY, weight=400, anchor="start"):
        items.append(
            f'<text x="{x}" y="{y}" font-size="{sz}" font-weight="{weight}" text-anchor="{anchor}" fill="{c}">{escape(str(message))}</text>'
        )

    def line(x, y, x2, y2, color="#D8E1E6", width=1):
        items.append(
            f'<line x1="{x}" y1="{y}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
        )

    def circle(x, y, color, hollow=False):
        fill = "white" if hollow else color
        items.append(
            f'<circle cx="{x}" cy="{y}" r="5.4" fill="{fill}" stroke="{color}" stroke-width="2.5"/>'
        )

    def scale(mm):
        return round(235 + float(mm) * 18, 2)

    text(30, 43, title, 27, NAVY, 700)
    text(30, 76, tr("Final distance to target (mm)", "方块中心到目标的最终距离（毫米）"), 18)
    circle(550, 70, GREY, True)
    text(566, 76, tr("Geometry", "纯几何"))
    circle(709, 70, TEAL)
    text(725, 76, tr("Recovered", "挽回"))
    circle(883, 70, AMBER)
    text(899, 76, tr("Regressed", "退步"))
    line(30, 96, 1050, 96)
    text(30, 127, tr("Split", "分组"), 16, GREY, 600)
    text(141, 127, tr("Seed", "种子"), 16, GREY, 600)
    text(1040, 127, tr("Before → after", "修正前 → 修正后"), 16, GREY, 600, "end")
    for tick in (0, 8, 16, 24, 32):
        x = scale(tick)
        if tick == 24:
            text(x, 127, tr("24 mm limit", "24 mm 阈值"), 16, NAVY, 700, "middle")
            items.append(
                f'<path d="M{x} 139 V{height - 29}" stroke="#516578" stroke-dasharray="5 5" stroke-width="1.8"/>'
            )
        else:
            text(x, 127, tick, 16, GREY, 400, "middle")
            line(x, 139, x, height - 29)
    y = 165
    for i, (name, rows) in enumerate(groups):
        if i:
            line(30, y - 26, 1050, y - 26)
        text(30, y + 5, name, 15, NAVY, 700)
        for r in rows:
            color = TEAL if r["residual_ok"] == "1" else AMBER
            before, after = float(r["plane_mm"]), float(r["residual_mm"])
            if max(before, after) > 32:
                raise ValueError("Extend the chart scale before rendering this audit")
            x1, x2 = scale(before), scale(after)
            text(141, y + 6, r["seed"], 17, NAVY)
            line(x1, y, x2, y, color, 2.8)
            circle(x1, y, GREY, True)
            circle(x2, y, color)
            text(1040, y + 6, f"{before:.1f} → {after:.1f}", 18, color, 600, "end")
            y += 33
        y += 22
    items.append("</g></svg>")
    return "\n".join(items) + "\n"


if __name__ == "__main__":
    with (ROOT / "results/audit.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for locale in ("en", "zh"):
        (ROOT / f"docs/media/changes-{locale}.svg").write_text(svg(rows, locale), encoding="utf-8")
