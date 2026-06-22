"""Utilities for TakeMeter stretch-feature metrics.

Usage:
  python stretch_metrics.py

Inputs:
  - inter_annotator_sample.csv with second_annotator_label filled in
  - confidence_calibration.csv exported by takemeter_notebook.ipynb Section 4A
"""

from __future__ import annotations

import csv
from pathlib import Path

from sklearn.metrics import cohen_kappa_score


LABELS = {"analysis", "hot_take", "reaction"}


def report_inter_annotator(path: Path) -> None:
    if not path.exists():
        print("Inter-annotator sample not found.")
        return

    primary = []
    second = []
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            label = row.get("second_annotator_label", "").strip()
            if not label:
                continue
            if label not in LABELS:
                raise ValueError(f"Invalid second_annotator_label: {label}")
            primary.append(row["primary_label"])
            second.append(label)

    if not second:
        print(
            "Inter-annotator reliability: not computed yet. "
            "Fill second_annotator_label in inter_annotator_sample.csv first."
        )
        return

    agreement = sum(a == b for a, b in zip(primary, second)) / len(second)
    kappa = cohen_kappa_score(primary, second, labels=sorted(LABELS))
    print(f"Inter-annotator examples: {len(second)}")
    print(f"Agreement: {agreement:.1%}")
    print(f"Cohen's kappa: {kappa:.3f}")


def report_calibration(path: Path) -> None:
    if not path.exists():
        print(
            "Confidence calibration: not exported yet. "
            "Run takemeter_notebook.ipynb Section 4A."
        )
        return

    print("Confidence calibration bins:")
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            print(
                f"  {row['confidence_bin']}: n={row['count']}, "
                f"accuracy={row['accuracy']}, avg_confidence={row['avg_confidence']}"
            )


if __name__ == "__main__":
    report_inter_annotator(Path("inter_annotator_sample.csv"))
    print()
    report_calibration(Path("confidence_calibration.csv"))
