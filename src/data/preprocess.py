"""
Script to manually trigger dataset preprocessing.

Usage:
    python src/data/preprocess.py --db_path /path/to/db [other options]
"""
import argparse
import ast
import json
import os
from src.data.core_levels import CORE_LEVEL_TO_ID
from src.data.dataset import build_xanes_dataset, effective_energy_bounds


def parse_core_level_mapping(value):
    if value is None:
        return None
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return ast.literal_eval(value)


def parse_optional_string(value):
    if value is None:
        return None
    value = str(value).strip()
    if value.lower() in {"", "none", "null"}:
        return None
    return value


def main():
    # 1. Setup Parser with defaults
    parser = argparse.ArgumentParser(description="Preprocess XANES ASE database into PyG graphs.")
    
    # Required or common
    parser.add_argument("--db_path", type=str, required=True, help="Path to the raw ASE SQLite database (.db)")
    parser.add_argument("--root", type=str, default="data/processed", help="Root directory for processed files")
    parser.add_argument(
        "--dataset_backend",
        choices=["on_disk", "in_memory"],
        default="on_disk",
        help="Processed dataset backend. Use on_disk for large MP datasets and multi-GPU training.",
    )
    parser.add_argument(
        "--on_disk_backend",
        choices=["sqlite", "rocksdb"],
        default="sqlite",
        help="PyG OnDiskDataset backend. sqlite is the portable default.",
    )
    
    # Physics / Geometrical params (defaults hardcoded)
    parser.add_argument("--rmax", type=float, default=5.0, help="Cutoff radius (Å)")
    parser.add_argument("--emin", type=float, default=-30.0, help="Min energy (eV)")
    parser.add_argument("--emax", type=float, default=100.0, help="Max energy (eV)")
    parser.add_argument("--num_energy_points", type=int, default=150, help="Number of energy points")
    parser.add_argument(
        "--energy_grid_mode",
        choices=["fixed", "native"],
        default="fixed",
        help=(
            "fixed interpolates spectra onto --emin/--emax; native keeps each "
            "database row's energy bounds and resamples to --num_energy_points "
            "when needed."
        ),
    )
    parser.add_argument(
        "--spectrum_normalization",
        choices=["edge_step", "per_element", "per_spectrum", "none"],
        default="edge_step",
        help="Spectrum normalization mode before interpolation.",
    )
    parser.add_argument(
        "--spectrum_percentile",
        type=float,
        default=99.0,
        help="Percentile scale for spectrum_normalization=per_spectrum.",
    )
    parser.add_argument(
        "--spectrum_max_after_normalization",
        type=float,
        default=2.0,
        help="Skip per_spectrum rows whose normalized maximum exceeds this value.",
    )
    parser.add_argument(
        "--core_level_to_id",
        type=parse_core_level_mapping,
        default=CORE_LEVEL_TO_ID,
        help='JSON/Python dict mapping core levels to ids, e.g. \'{"K": 0, "L1": 1}\'.',
    )
    parser.add_argument(
        "--core_level",
        type=parse_optional_string,
        default=None,
        help=(
            "Constant core level to assign to every raw row, e.g. K or L3. "
            "Use this for single-edge databases without per-row metadata."
        ),
    )
    parser.add_argument(
        "--core_level_key",
        type=parse_optional_string,
        default="core_level",
        help=(
            "ASE row metadata key containing per-row core labels when "
            "row-wise labels should be used. Set to null when using --core_level "
            "as a constant label."
        ),
    )
    parser.add_argument(
        "--pred_E0_target",
        choices=["E0", "energy_origin"],
        default="energy_origin",
        help=(
            "Scalar target whose coordinate system defines the processed spectrum "
            "grid. E0 uses an E0-relative grid; energy_origin uses a local "
            "zero-based grid and treats only --emax - --emin as the span."
        ),
    )
    
    # Filtering
    parser.add_argument("--preprocess", action="store_true", help="Force reprocessing.")
    parser.add_argument("--filter_multiple_absorbers", action="store_true", help="Keep only records with one absorber site.")
    parser.add_argument("--e0_filter_range", type=float, nargs=2, help="E0 filter range [min, max]")
    parser.add_argument(
        "--allow_missing_e0_in_grid",
        action="store_true",
        help=(
            "Do not skip spectra whose active spectrum grid does not include "
            "0 eV. By default those rows are filtered during preprocessing."
        ),
    )

    args = parser.parse_args()

    # 2. Resolve Parameters
    # We resolve paths to be absolute to avoid relative path confusion between script and dataset directory.
    db_path = os.path.abspath(args.db_path)
    root_path = os.path.abspath(args.root)
    
    print(f"--- Preprocessing Dataset ---")
    print(f"DB Path:      {db_path}")
    print(f"Root Path:    {root_path}")
    print(f"Backend:      {args.dataset_backend}")
    print(f"R Max:        {args.rmax}")
    print(f"E0 Range:     {args.e0_filter_range}")
    print(f"Require 0 eV in active grid: {not args.allow_missing_e0_in_grid}")
    print(f"Grid Mode:    {args.energy_grid_mode}")
    grid_emin, grid_emax = effective_energy_bounds(args.emin, args.emax, args.pred_E0_target)
    print(f"Scalar target:{args.pred_E0_target}")
    print(f"Energy Grid:  {grid_emin} to {grid_emax} ({args.num_energy_points} pts)")
    print(f"Normalization:{args.spectrum_normalization}")
    print(f"Core levels:  {args.core_level_to_id}")
    print(f"Core level:   {args.core_level}")
    print(f"Core key:     {args.core_level_key}")
    if args.spectrum_normalization == "per_spectrum":
        print(f"Spectrum p:   {args.spectrum_percentile:g}")
        print(f"Spectrum max: {args.spectrum_max_after_normalization:g}")
    print("-" * 30)

    # 3. Trigger Dataset Creation
    dataset = build_xanes_dataset(
        dataset_backend=args.dataset_backend,
        on_disk_backend=args.on_disk_backend,
        root=root_path,
        db_path=db_path,
        r_max=args.rmax,
        emin=args.emin,
        emax=args.emax,
        num_energy_points=args.num_energy_points,
        energy_grid_mode=args.energy_grid_mode,
        preprocess=args.preprocess,
        filter_multiple_absorbers=args.filter_multiple_absorbers,
        e0_filter_range=tuple(args.e0_filter_range) if args.e0_filter_range else None,
        require_e0_in_grid=not args.allow_missing_e0_in_grid,
        spectrum_normalization=args.spectrum_normalization,
        spectrum_percentile=args.spectrum_percentile,
        spectrum_max_after_normalization=args.spectrum_max_after_normalization,
        core_level_to_id=args.core_level_to_id,
        core_level=args.core_level,
        core_level_key=args.core_level_key,
        normalize_e0=False,
        pred_E0_target=args.pred_E0_target,
    )
    
    print(f"\nSuccessfully processed {len(dataset)} graphs.")
    if len(dataset) > 0:
        print(f"Saved to: {dataset.processed_paths[0]}")

if __name__ == "__main__":
    main()
