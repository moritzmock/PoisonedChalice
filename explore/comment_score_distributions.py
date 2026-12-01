"""Add comparable score histograms for the three SATD comment variants."""

from __future__ import annotations

import argparse
import math
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path

from openpyxl import load_workbook
from openpyxl.drawing.image import Image
from openpyxl.styles import Alignment, Font, PatternFill


BIN_WIDTH = Decimal("0.1")
PLOTS = (
    ("Original distribution", "score_original", "Original SATD instances", "#3076A8"),
    ("No SATD distribution", "score_without_satd_comments", "SATD comments removed", "#E19A3A"),
    ("No comments distribution", "score_without_all_comments", "All comments removed", "#4B9A78"),
)


def distribution_data(workbook) -> tuple[list[float], dict[str, list[int]]]:
    """Count finite SATD scores in shared, left-closed 0.1-wide bins."""
    rows = workbook["Comparison"].iter_rows(values_only=True)
    columns = {name: index for index, name in enumerate(next(rows))}
    needed = {"group", *(column for _, column, _, _ in PLOTS)}
    if missing := needed - columns.keys():
        raise ValueError(f"Comparison sheet is missing {', '.join(sorted(missing))}")

    scores = {column: [] for _, column, _, _ in PLOTS}
    for row in rows:
        if row[columns["group"]] != "mat":
            continue
        for column in scores:
            score = row[columns[column]]
            if isinstance(score, (int, float)) and math.isfinite(score):
                scores[column].append(float(score))
    if not all(scores.values()):
        raise ValueError("No finite scores found for every SATD variant")

    def bin_index(score: float) -> int:
        return int((Decimal(str(score)) / BIN_WIDTH).to_integral_value(
            rounding=ROUND_FLOOR))

    all_indices = [bin_index(score) for values in scores.values() for score in values]
    first, last = min(all_indices), max(all_indices)
    starts = [float(index * BIN_WIDTH) for index in range(first, last + 1)]
    counts = {column: [0] * len(starts) for column in scores}
    for column, values in scores.items():
        for score in values:
            counts[column][bin_index(score) - first] += 1
    return starts, counts


def add_distribution_sheets(workbook, plot_dir: Path) -> tuple[list[float], dict[str, list[int]]]:
    """Put one labelled histogram and its count table on each worksheet."""
    starts, counts = distribution_data(workbook)
    save_pngs(starts, counts, plot_dir)
    for sheet_name, column, title, _ in PLOTS:
        if sheet_name in workbook:
            del workbook[sheet_name]
        sheet = workbook.create_sheet(sheet_name)
        sheet.sheet_view.showGridLines = False
        sheet["A1"] = title
        sheet["A1"].font = Font(name="Aptos Display", size=16, bold=True)
        sheet["A2"] = "SATD-labelled functions (group: mat); score = negative model loss"
        sheet["A3"] = f"{sum(counts[column])} scored instances; bins are left-closed and 0.1 wide"
        sheet["A5"] = "Score interval"
        sheet["B5"] = "Count"
        for cell in sheet[5]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="24435B")
        for row_number, (start, count) in enumerate(zip(starts, counts[column]), 6):
            end = start + float(BIN_WIDTH)
            sheet.cell(row_number, 1, f"[{start:.1f}, {end:.1f})")
            sheet.cell(row_number, 2, count)
        sheet.column_dimensions["A"].width = 21
        sheet.column_dimensions["B"].width = 14
        sheet.column_dimensions["C"].width = 3
        sheet.freeze_panes = "A6"
        sheet["B5"].alignment = Alignment(horizontal="right")

        plot = Image(str(plot_dir / f"{sheet_name.lower().replace(' ', '_')}.png"))
        plot.width = 1300
        plot.height = 728
        sheet.add_image(plot, "D4")
    return starts, counts


def save_pngs(starts: list[float], counts: dict[str, list[int]], output_dir: Path) -> None:
    """Export the same three distributions as standalone image files."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    y_max = math.ceil((max(max(values) for values in counts.values()) + 2) / 5) * 5
    for sheet_name, column, title, color in PLOTS:
        fig, ax = plt.subplots(figsize=(10, 5.6))
        fig.subplots_adjust(left=0.10, right=0.98, bottom=0.14, top=0.81)
        fig.text(0.10, 0.94, title, fontsize=16, weight="bold")
        fig.text(0.10, 0.88,
                 f"SATD-labelled functions (n = {sum(counts[column])}); bin width = 0.1",
                 fontsize=10, color="#52606D")
        bars = ax.bar(starts, counts[column], width=float(BIN_WIDTH) * 0.95,
                      align="edge", color=color, edgecolor="white", linewidth=0.5)
        ax.set(xlim=(starts[0], starts[-1] + float(BIN_WIDTH)),
               ylim=(0, y_max),
               xlabel="Score bin (negative model loss; width 0.1)",
               ylabel="Count of instances")
        ax.bar_label(bars, labels=[str(count) if count else "" for count in counts[column]],
                     padding=2, fontsize=8, color="black")
        ax.set_xticks(starts[::4])
        ax.set_yticks(range(0, y_max + 1, 5))
        ax.tick_params(axis="both", colors="black")
        ax.xaxis.label.set_color("black")
        ax.yaxis.label.set_color("black")
        ax.grid(axis="y", color="#DDE3E8", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        path = output_dir / f"{sheet_name.lower().replace(' ', '_')}.png"
        fig.savefig(path, dpi=180)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path, nargs="?", default=Path(
        "data/results/comment_ablation/scores.xlsx"))
    args = parser.parse_args()
    workbook = load_workbook(args.workbook)
    starts, counts = add_distribution_sheets(workbook, args.workbook.parent / "plots")
    temporary = args.workbook.with_name(args.workbook.stem + ".plot-tmp.xlsx")
    try:
        workbook.save(temporary)
        temporary.replace(args.workbook)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Updated {args.workbook} with three SATD score distributions")
    for _, column, title, _ in PLOTS:
        print(f"{title}: {sum(counts[column])} scores")


if __name__ == "__main__":
    main()
