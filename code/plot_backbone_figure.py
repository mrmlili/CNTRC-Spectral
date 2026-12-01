"""Regenerate the independent C-C three-profile backbone figure from CSV.

The plot uses only the documented H=9 amplitude-continuation records. The
three target points at a=0.30 were separately checked at H=19; this script
retains the figure's stated H=9 curve points and does not substitute H=19 data.
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CSV_PATH = HERE / "results" / "JAMDA_independent_results_v0.3.1_20261114.csv"
PDF_OUT = HERE / "results" / "JAMDA_profile_backbones_CC_V010_a005_a030_regenerated.pdf"
PNG_OUT = HERE / "results" / "JAMDA_profile_backbones_CC_V010_a005_a030_regenerated.png"

EXPECTED = ("UD", "FG-O", "FG-X")
DATA: dict[str, list[tuple[float, float]]] = {key: [] for key in EXPECTED}

with CSV_PATH.open("r", newline="", encoding="utf-8-sig") as handle:
    reader = csv.DictReader(handle)
    required = {
        "record_type", "profile", "boundary", "Vstar", "eta_E",
        "amplitude_w0_over_h", "N_Ritz", "H", "f_Hz", "strict_pass",
    }
    missing = required.difference(reader.fieldnames or [])
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    for row in reader:
        if row["record_type"] != "amplitude_continuation_N15_H9":
            continue
        if row["boundary"] != "CC" or row["profile"] not in DATA:
            continue
        if abs(float(row["Vstar"]) - 0.10) > 1e-12:
            continue
        if abs(float(row["eta_E"]) - 0.80) > 1e-12:
            continue
        if int(row["N_Ritz"]) != 15 or int(row["H"]) != 9:
            continue
        if row["strict_pass"].strip().lower() not in {"true", "1", "yes"}:
            raise RuntimeError(f"A plotted point did not pass the strict gate: {row}")
        DATA[row["profile"]].append(
            (float(row["amplitude_w0_over_h"]), float(row["f_Hz"]))
        )

for profile, points in DATA.items():
    points.sort(key=lambda pair: pair[0])
    if len(points) != 12:
        raise RuntimeError(f"Expected 12 H=9 continuation points for {profile}; got {len(points)}")

fig, ax = plt.subplots(figsize=(6.8, 4.6))
for profile in EXPECTED:
    xs, ys = zip(*DATA[profile])
    ax.plot(xs, ys, marker="o", markersize=3.5, linewidth=1.35, label=profile)

ax.set_xlabel(r"Normalized midspan amplitude, $a=w_0/h$")
ax.set_ylabel(r"HBM frequency, $f$ (Hz)")
ax.set_title(r"C--C beam, $V^*_{\rm CNT}=0.10$, $\eta_E=0.80$, $N_{\rm Ritz}=15$, $H=9$")
ax.grid(True, alpha=0.28)
ax.legend(frameon=False, loc="center right", bbox_to_anchor=(0.99, 0.73))
fig.tight_layout()
fig.savefig(PDF_OUT, bbox_inches="tight")
fig.savefig(PNG_OUT, dpi=300, bbox_inches="tight")
print(f"Wrote {PDF_OUT}")
print(f"Wrote {PNG_OUT}")
for profile in EXPECTED:
    print(f"{profile}: {len(DATA[profile])} points; a in [{DATA[profile][0][0]:.5f}, {DATA[profile][-1][0]:.5f}]")
