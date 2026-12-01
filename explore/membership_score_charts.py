"""Add native Excel score charts for every programming language."""

from __future__ import annotations

import argparse
import math
from decimal import Decimal, ROUND_FLOOR
from pathlib import Path

import xlsxwriter
from openpyxl import load_workbook

from explore.full_membership_scores import (
    CHART_SHEETS, LANGUAGES, PROJECT_ROOT, sorted_class_scores,
)

CHART_DATA_HEADER_ROW = 76  # zero-based; both charts occupy the rows above it
SCORE_BIN_WIDTH = Decimal("0.2")


def score_bin_counts(scores: dict[str, list[float]]) -> list[tuple[float, int, int]]:
    """Count both classes in shared left-closed 0.2-wide score intervals."""
    bins: dict[int, list[int]] = {}
    for column, membership in enumerate(("member", "non-member")):
        for score in scores[membership]:
            index = int((Decimal(str(score)) / SCORE_BIN_WIDTH).to_integral_value(
                rounding=ROUND_FLOOR))
            bins.setdefault(index, [0, 0])[column] += 1
    if not bins:
        return []
    return [(float(SCORE_BIN_WIDTH * index), *bins.get(index, (0, 0)))
            for index in range(min(bins), max(bins) + 1)]


def write_language_chart(workbook, language: str,
                         scores: dict[str, list[float]]) -> None:
    """Write a ranked line chart and a stacked score distribution chart."""
    sheet_name = CHART_SHEETS[language]
    sheet = workbook.add_worksheet(sheet_name)
    if language == "Python":
        sheet.activate()
    sheet.hide_gridlines(2)
    sheet.set_column("A:A", 14)
    sheet.set_column("B:C", 20)
    heading = workbook.add_format({"bold": True, "font_size": 14})
    subheading = workbook.add_format({"font_size": 11, "font_color": "#333333"})
    table_heading = workbook.add_format({"bold": True, "bg_color": "#E8EDF4"})
    sheet.write(0, 0, f"{language} membership scores: members versus non-members", heading)
    sheet.write(1, 0, "Each line is sorted separately. X = sample rank; Y = negative model loss.",
                subheading)
    sheet.write_row(CHART_DATA_HEADER_ROW, 0,
                    ("sample rank", "member score", "non-member score"), table_heading)
    histogram = score_bin_counts(scores)
    if histogram:
        sheet.write_row(CHART_DATA_HEADER_ROW, 4,
                        ("score bin start", "member count", "non-member count"),
                        table_heading)

    count = max(len(scores["member"]), len(scores["non-member"]))
    for index in range(max(count, len(histogram))):
        values = [index + 1 if index < count else None,
                  scores["member"][index] if index < len(scores["member"]) else None,
                  scores["non-member"][index] if index < len(scores["non-member"]) else None,
                  None]
        values.extend(histogram[index] if index < len(histogram) else (None, None, None))
        sheet.write_row(CHART_DATA_HEADER_ROW + index + 1, 0, values)

    chart = workbook.add_chart({"type": "scatter", "subtype": "straight"})
    for membership, name, column, color in (
        ("member", "Members", 1, "#1769AA"),
        ("non-member", "Non-members", 2, "#D95F02"),
    ):
        length = len(scores[membership])
        if length:
            chart.add_series({
                "name": name,
                "categories": [sheet_name, CHART_DATA_HEADER_ROW + 1, 0,
                               CHART_DATA_HEADER_ROW + length, 0],
                "values": [sheet_name, CHART_DATA_HEADER_ROW + 1, column,
                           CHART_DATA_HEADER_ROW + length, column],
                "line": {"color": color, "width": 2},
                "marker": {"type": "none"},
            })
    minimum = min((min(values) for values in scores.values() if values), default=-1)
    y_min = min(-1, math.floor(minimum))
    tick_font = {"name": "Arial", "size": 11, "color": "#111111"}
    title_font = {"name": "Arial", "size": 12, "color": "#111111"}
    axis_line = {"color": "#222222", "width": 1.25}
    chart.set_title({"name": f"{language} membership scores by sorted sample rank",
                     "name_font": {"name": "Arial", "size": 15, "bold": True}})
    x_max = math.ceil(count / 1000) * 1000 if count > 1000 else max(1, count)
    chart.set_x_axis({
        "name": "Sample rank within each class (lowest score first)",
        "min": 0, "max": x_max, "major_unit": max(1, x_max // 5),
        "num_format": "#,##0", "label_position": "low", "visible": True,
        "num_font": tick_font, "name_font": title_font,
        "line": axis_line, "major_tick_mark": "outside", "crossing": "min",
        "major_gridlines": {"visible": False},
    })
    chart.set_y_axis({
        "name": "Membership score (negative model loss)",
        "min": y_min, "max": 0, "major_unit": 1,
        "num_format": "0", "label_position": "low", "visible": True,
        "num_font": tick_font, "name_font": title_font,
        "line": axis_line, "major_tick_mark": "outside", "crossing": "min",
        "major_gridlines": {"visible": True, "line": {"color": "#D9DEE5"}},
    })
    chart.set_size({"width": 1100, "height": 660})
    chart.set_plotarea({"layout": {"x": 0.16, "y": 0.13,
                                   "width": 0.63, "height": 0.65}})
    chart.set_legend({"position": "right", "font": tick_font,
                      "layout": {"x": 0.82, "y": 0.40, "width": 0.16, "height": 0.18}})
    chart.set_chartarea({"fill": {"color": "#FFFFFF"},
                         "border": {"color": "#C7CFD9"}})
    sheet.insert_chart(3, 0, chart, {"description":
                       f"Two lines of {language} membership scores, each sorted from low to high."})
    write_stacked_count_chart(workbook, sheet, language, histogram)


def write_stacked_count_chart(workbook, sheet, language: str,
                              histogram: list[tuple[float, int, int]]) -> None:
    """Place a stacked count chart under the ranked line chart."""
    chart = workbook.add_chart({"type": "column", "subtype": "stacked"})
    sheet_name = CHART_SHEETS[language]
    for name, column, count_index, color in (
        ("Members", 5, 1, "#1769AA"),
        ("Non-members", 6, 2, "#D95F02"),
    ):
        chart.add_series({
            "name": name,
            "categories": [sheet_name, CHART_DATA_HEADER_ROW + 1, 4,
                           CHART_DATA_HEADER_ROW + len(histogram), 4],
            "values": [sheet_name, CHART_DATA_HEADER_ROW + 1, column,
                       CHART_DATA_HEADER_ROW + len(histogram), column],
            "fill": {"color": color},
            "border": {"none": True},
            "gap": 5,
            "data_labels": {
                "value": True,
                "position": "center",
                "num_format": "#,##0",
                "font": {"name": "Arial", "size": 9, "bold": True,
                         "color": "#000000"},
                "custom": [None if counts[count_index] else {"delete": True}
                           for counts in histogram],
            },
        })
    tick_font = {"name": "Arial", "size": 11, "color": "#111111"}
    title_font = {"name": "Arial", "size": 12, "color": "#111111"}
    chart.set_title({"name": f"{language} membership score distribution (0.2-wide bins)",
                     "name_font": {"name": "Arial", "size": 15, "bold": True}})
    chart.set_x_axis({
        "name": "Membership score bin start (width 0.2)",
        "num_format": "0.0", "interval_unit": 2, "label_position": "low",
        "num_font": tick_font, "name_font": title_font,
        "line": {"color": "#222222", "width": 1.25},
    })
    chart.set_y_axis({
        "name": "Number of instances", "min": 0,
        "num_format": "#,##0", "label_position": "low",
        "num_font": tick_font, "name_font": title_font,
        "line": {"color": "#222222", "width": 1.25},
        "major_gridlines": {"visible": True, "line": {"color": "#D9DEE5"}},
    })
    chart.set_size({"width": 1100, "height": 660})
    chart.set_plotarea({"layout": {"x": 0.16, "y": 0.13,
                                   "width": 0.63, "height": 0.65}})
    chart.set_legend({"position": "right", "font": tick_font,
                      "layout": {"x": 0.82, "y": 0.40, "width": 0.16, "height": 0.18}})
    chart.set_chartarea({"fill": {"color": "#FFFFFF"},
                         "border": {"color": "#C7CFD9"}})
    sheet.insert_chart(40, 0, chart, {"description":
                       f"Stacked counts of {language} member and non-member "
                       "scores in shared 0.2-wide bins."})


def add_charts_to_file(path: Path) -> dict[str, dict[str, int]]:
    """Stream data to a new workbook, then atomically replace the old file."""
    source = load_workbook(path, read_only=True, data_only=True)
    try:
        missing = set(LANGUAGES) - set(source.sheetnames)
        if missing:
            raise ValueError(f"Missing language sheets: {', '.join(sorted(missing))}")
        scores_by_language = {}
        required = ("membership", "score", "status")
        for language in LANGUAGES:
            rows = source[language].iter_rows(values_only=True)
            columns = {name: index for index, name in enumerate(next(rows))}
            if any(name not in columns for name in required):
                raise ValueError(f"{language} sheet lacks membership, score, or status column")
            scores_by_language[language] = sorted_class_scores(
                ({name: row[columns[name]] for name in required} for row in rows),
                language,
            )

        temporary = path.with_name(path.stem + ".chart-tmp.xlsx")
        try:
            with xlsxwriter.Workbook(str(temporary), {
                "constant_memory": True,
                "strings_to_formulas": False,
                "strings_to_urls": False,
            }) as target:
                header_format = target.add_format({"bold": True, "bg_color": "#E8EDF4"})
                for original in source:
                    if original.title in CHART_SHEETS.values():
                        continue
                    sheet = target.add_worksheet(original.title)
                    sheet.freeze_panes(1, 0)
                    for row_index, row in enumerate(original.iter_rows(values_only=True)):
                        sheet.write_row(row_index, 0, row,
                                        header_format if row_index == 0 else None)
                    if original.title in LANGUAGES:
                        write_language_chart(target, original.title,
                                             scores_by_language[original.title])
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        return {language: {name: len(values) for name, values in scores.items()}
                for language, scores in scores_by_language.items()}
    finally:
        source.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", nargs="?", type=Path,
                        default=PROJECT_ROOT / "data/results/full_membership_scores/all_languages.xlsx")
    args = parser.parse_args()
    counts = add_charts_to_file(args.workbook)
    print(f"Updated {args.workbook}")
    for language in LANGUAGES:
        print(f"{language}: {counts[language]['member']} member and "
              f"{counts[language]['non-member']} non-member scores")


if __name__ == "__main__":
    main()
