"""
Audit normalization feasibility for an MP ASE database.

The MP assembly path stores raw, edge-referenced spectra with whatever x-grid
Materials Project provides. This test helps decide whether a database has
enough pre-edge/post-edge range for physical edge-step normalization, and
whether a shorter-window robust local normalization is feasible.

Usage:
    python tests/test_mp_db_normalization.py --db C:/path/to/mp_xanes_data.db
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import os

import numpy as np
from ase.db import connect

from src.data.dataset import XANESDataset


DEFAULT_PRE_RANGE = (-55.0, -20.0)
DEFAULT_POST_RANGE = (80.0, 150.0)


@dataclass
class DbNormalizationSummary:
    rows_seen: int
    malformed_rows: int
    shape_counts: Counter
    energy_mins: list
    energy_maxs: list
    covers_target_grid: int
    includes_zero: int
    edge_step_window_ready: int
    current_normalize_success: int
    current_normalize_failures: Counter
    robust_normalize_success: int
    robust_normalize_failures: Counter
    extreme_rows: dict


def clean_spectrum(spectrum):
    arr = np.asarray(spectrum, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"expected an (N, 2) spectrum, got shape {arr.shape}")

    arr = arr[:, :2]
    finite = np.isfinite(arr[:, 0]) & np.isfinite(arr[:, 1])
    arr = arr[finite]
    if arr.shape[0] < 3:
        raise ValueError("spectrum has fewer than 3 finite points")

    order = np.argsort(arr[:, 0])
    return arr[order]


def count_points_in_window(energies, lower, upper):
    energies = np.asarray(energies, dtype=float)
    return int(((energies >= lower) & (energies <= upper)).sum())


def edge_step_window_counts(
    energies,
    e0=0.0,
    pre_range=DEFAULT_PRE_RANGE,
    post_range=DEFAULT_POST_RANGE,
):
    pre_count = count_points_in_window(
        energies, e0 + pre_range[0], e0 + pre_range[1]
    )
    post_count = count_points_in_window(
        energies, e0 + post_range[0], e0 + post_range[1]
    )
    return pre_count, post_count


def is_edge_step_ready(
    energies,
    e0=0.0,
    pre_range=DEFAULT_PRE_RANGE,
    post_range=DEFAULT_POST_RANGE,
    post_order=1,
):
    pre_count, post_count = edge_step_window_counts(
        energies, e0=e0, pre_range=pre_range, post_range=post_range
    )
    return pre_count >= 2 and post_count >= post_order + 1


def robust_local_normalize(
    energies,
    intensities,
    baseline_energy_max=0.0,
    baseline_points=5,
    top_fraction=0.10,
    eps=1e-12,
):
    """
    Normalize short-window XANES without requiring a post-edge plateau.

    Baseline is the median intensity below 0 eV when available, otherwise the
    median of the first few points. Scale is the mean of the highest 10% of
    baseline-corrected intensities, which is less sensitive to one noisy point
    than max normalization.
    """
    return XANESDataset.normalize_xanes_robust_local(
        E=energies,
        mu=intensities,
        baseline_energy_max=baseline_energy_max,
        baseline_points=baseline_points,
        top_fraction=top_fraction,
        eps=eps,
    )[0]


def analyze_mp_db(
    db_path,
    target_emin=-30.0,
    target_emax=100.0,
    max_rows=None,
    progress_every=5000,
):
    summary = DbNormalizationSummary(
        rows_seen=0,
        malformed_rows=0,
        shape_counts=Counter(),
        energy_mins=[],
        energy_maxs=[],
        covers_target_grid=0,
        includes_zero=0,
        edge_step_window_ready=0,
        current_normalize_success=0,
        current_normalize_failures=Counter(),
        robust_normalize_success=0,
        robust_normalize_failures=Counter(),
        extreme_rows={},
    )

    with connect(db_path) as db:
        for row in db.select():
            if max_rows is not None and summary.rows_seen >= max_rows:
                break

            summary.rows_seen += 1
            if progress_every and summary.rows_seen % progress_every == 0:
                print(f"Checked {summary.rows_seen} rows...")

            try:
                spectrum = clean_spectrum(row.data.get("xanes"))
            except Exception as exc:
                summary.malformed_rows += 1
                summary.current_normalize_failures[str(exc)] += 1
                summary.robust_normalize_failures[str(exc)] += 1
                continue

            energies = spectrum[:, 0]
            intensities = spectrum[:, 1]
            e_min = float(np.nanmin(energies))
            e_max = float(np.nanmax(energies))
            source = row.get("source", f"row-{row.id}")
            row_info = {
                "id": row.id,
                "source": source,
                "formula": row.formula,
                "absorber_z": row.get("absorber_z", None),
                "E0": row.get("E0", None),
                "e_min": e_min,
                "e_max": e_max,
                "shape": spectrum.shape,
            }

            for key, value, better in (
                ("lowest_min", e_min, lambda new, old: new < old),
                ("highest_min", e_min, lambda new, old: new > old),
                ("lowest_max", e_max, lambda new, old: new < old),
                ("highest_max", e_max, lambda new, old: new > old),
            ):
                previous = summary.extreme_rows.get(key)
                if previous is None or better(value, previous["value"]):
                    summary.extreme_rows[key] = {"value": value, "row": row_info}

            summary.shape_counts[(spectrum.shape[0], spectrum.shape[1])] += 1
            summary.energy_mins.append(e_min)
            summary.energy_maxs.append(e_max)

            if e_min <= target_emin and e_max >= target_emax:
                summary.covers_target_grid += 1
            if e_min <= 0.0 <= e_max:
                summary.includes_zero += 1
            if is_edge_step_ready(energies):
                summary.edge_step_window_ready += 1

            try:
                XANESDataset.normalize_xanes(E=energies, mu=intensities)
                summary.current_normalize_success += 1
            except Exception as exc:
                summary.current_normalize_failures[str(exc)] += 1

            try:
                robust_local_normalize(energies, intensities)
                summary.robust_normalize_success += 1
            except Exception as exc:
                summary.robust_normalize_failures[str(exc)] += 1

    return summary


def _pct(count, total):
    if total == 0:
        return "0.0%"
    return f"{100.0 * count / total:.1f}%"


def _range_stats(values):
    values = np.asarray(values, dtype=float)
    return {
        "min": float(np.nanmin(values)),
        "p05": float(np.nanpercentile(values, 5)),
        "median": float(np.nanmedian(values)),
        "p95": float(np.nanpercentile(values, 95)),
        "max": float(np.nanmax(values)),
    }


def print_extreme_rows(summary):
    labels = {
        "lowest_min": "Lowest min(E)",
        "highest_min": "Highest min(E)",
        "lowest_max": "Lowest max(E)",
        "highest_max": "Highest max(E)",
    }
    print("\nExtreme rows:")
    for key in ("lowest_min", "highest_min", "lowest_max", "highest_max"):
        item = summary.extreme_rows.get(key)
        if item is None:
            continue
        row = item["row"]
        print(
            f"  {labels[key]}: row={row['id']}, source={row['source']}, "
            f"formula={row['formula']}, absorber_z={row['absorber_z']}, "
            f"E0={row['E0']}, range=[{row['e_min']:.2f}, {row['e_max']:.2f}], "
            f"shape={row['shape']}"
        )


def print_summary(summary, target_emin, target_emax, show_extremes=False):
    total = summary.rows_seen
    valid = total - summary.malformed_rows

    print("\n=== MP XAS DB normalization audit ===")
    print(f"Rows checked:                 {total}")
    print(f"Malformed rows:               {summary.malformed_rows}")
    print(f"Rows with finite spectra:      {valid}")

    if valid == 0:
        return

    e_min_stats = _range_stats(summary.energy_mins)
    e_max_stats = _range_stats(summary.energy_maxs)
    strict_common_min = max(summary.energy_mins)
    strict_common_max = min(summary.energy_maxs)
    robust_common_min = e_min_stats["p95"]
    robust_common_max = e_max_stats["p05"]

    print("\nSpectrum shapes, top 10:")
    for shape, count in summary.shape_counts.most_common(10):
        print(f"  {shape}: {count}")

    print("\nEnergy range statistics, eV:")
    print(
        "  min(E): "
        f"min={e_min_stats['min']:.2f}, p05={e_min_stats['p05']:.2f}, "
        f"median={e_min_stats['median']:.2f}, p95={e_min_stats['p95']:.2f}, "
        f"max={e_min_stats['max']:.2f}"
    )
    print(
        "  max(E): "
        f"min={e_max_stats['min']:.2f}, p05={e_max_stats['p05']:.2f}, "
        f"median={e_max_stats['median']:.2f}, p95={e_max_stats['p95']:.2f}, "
        f"max={e_max_stats['max']:.2f}"
    )

    print("\nCommon grid coverage:")
    print(f"  Strict overlap:              [{strict_common_min:.2f}, {strict_common_max:.2f}] eV")
    print(f"  90% robust overlap:          [{robust_common_min:.2f}, {robust_common_max:.2f}] eV")
    print(
        f"  Covers requested grid "
        f"[{target_emin:.1f}, {target_emax:.1f}]: "
        f"{summary.covers_target_grid}/{valid} ({_pct(summary.covers_target_grid, valid)})"
    )
    print(
        f"  Includes 0 eV:               "
        f"{summary.includes_zero}/{valid} ({_pct(summary.includes_zero, valid)})"
    )

    print("\nNormalization feasibility:")
    print(
        f"  Edge-step windows available: "
        f"{summary.edge_step_window_ready}/{valid} "
        f"({_pct(summary.edge_step_window_ready, valid)})"
    )
    print(
        f"  Current normalize_xanes ok:  "
        f"{summary.current_normalize_success}/{valid} "
        f"({_pct(summary.current_normalize_success, valid)})"
    )
    print(
        f"  Robust local normalize ok:   "
        f"{summary.robust_normalize_success}/{valid} "
        f"({_pct(summary.robust_normalize_success, valid)})"
    )

    if summary.current_normalize_failures:
        print("\nTop current normalize_xanes failures:")
        for reason, count in summary.current_normalize_failures.most_common(5):
            print(f"  {count}: {reason}")

    if summary.robust_normalize_failures:
        print("\nTop robust local normalize failures:")
        for reason, count in summary.robust_normalize_failures.most_common(5):
            print(f"  {count}: {reason}")

    print("\nInterpretation:")
    if summary.edge_step_window_ready < valid:
        print(
            "  Edge-step normalization is not supported by the full MP DB "
            "with the current pre/post windows."
        )
    print(
        "  For fixed-grid training, use the common overlap statistics to choose "
        "model.emin/emax. Native-grid training can keep each row's energy bounds "
        "and resample rows to the configured point count. Prefer robust local "
        "normalization for short MP XANES windows."
    )

    if show_extremes:
        print_extreme_rows(summary)


def test_short_mp_window_is_not_edge_step_ready():
    energies = np.linspace(-6.9, 48.3, 100)
    intensities = 0.05 + 1.2 / (1.0 + np.exp(-(energies - 5.0) / 3.0))

    assert not is_edge_step_ready(energies)

    normalized = robust_local_normalize(energies, intensities)
    assert normalized.shape == (100, 2)
    assert np.isfinite(normalized).all()


def main():
    parser = argparse.ArgumentParser(
        description="Audit MP ASE DB spectra for normalization feasibility."
    )
    parser.add_argument(
        "--db",
        default=os.environ.get("MP_XANES_DB"),
        help="Path to MP ASE database. Defaults to MP_XANES_DB.",
    )
    parser.add_argument(
        "--target_emin",
        type=float,
        default=-30.0,
        help="Requested model grid minimum to check for coverage.",
    )
    parser.add_argument(
        "--target_emax",
        type=float,
        default=100.0,
        help="Requested model grid maximum to check for coverage.",
    )
    parser.add_argument(
        "--max_rows",
        type=int,
        default=None,
        help="Optional row cap for a quick smoke test.",
    )
    parser.add_argument(
        "--show_extremes",
        action="store_true",
        help="Print rows with the most extreme min/max spectrum energies.",
    )
    args = parser.parse_args()

    if not args.db:
        raise SystemExit("Provide --db or set MP_XANES_DB.")
    if not os.path.exists(args.db):
        raise SystemExit(f"Database not found: {args.db}")

    summary = analyze_mp_db(
        args.db,
        target_emin=args.target_emin,
        target_emax=args.target_emax,
        max_rows=args.max_rows,
    )
    print_summary(
        summary,
        args.target_emin,
        args.target_emax,
        show_extremes=args.show_extremes,
    )

    if summary.malformed_rows:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
