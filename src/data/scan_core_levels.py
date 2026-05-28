"""Report unique spectroscopic core levels in an ASE XANES database.

Example:
    python src/data/scan_core_levels.py --db_path /path/to/mp_xanes_data.db
    python src/data/scan_core_levels.py --db_path /path/to/legacy.db --core_level_key edge
"""

import argparse
from collections import Counter, defaultdict

from ase.db import connect

from src.data.core_levels import (
    CORE_LEVEL_TO_ID,
    canonical_core_level_label,
    raw_core_level_from_row,
)


def scan_core_levels(db_path, core_level_key="core_level"):
    raw_counts = Counter()
    canonical_counts = Counter()
    raw_by_canonical = defaultdict(Counter)
    missing = 0

    with connect(db_path) as db:
        n_rows = db.count()
        for row in db.select():
            try:
                raw = raw_core_level_from_row(row, key=core_level_key)
                canonical = canonical_core_level_label(raw)
            except ValueError:
                missing += 1
                continue
            raw_counts[str(raw)] += 1
            canonical_counts[canonical] += 1
            raw_by_canonical[canonical][str(raw)] += 1

    return n_rows, raw_counts, canonical_counts, raw_by_canonical, missing


def print_report(db_path, core_level_key="core_level"):
    n_rows, raw_counts, canonical_counts, raw_by_canonical, missing = scan_core_levels(
        db_path,
        core_level_key=core_level_key,
    )

    print(f"Rows scanned: {n_rows}")
    print(f"Core-level metadata key: {core_level_key}")
    print(f"Rows missing core-level metadata under that key: {missing}")
    print()
    print("Canonical core levels:")
    for label, count in sorted(canonical_counts.items()):
        raw_variants = ", ".join(
            f"{raw} ({raw_count})"
            for raw, raw_count in sorted(raw_by_canonical[label].items())
        )
        print(f"  {label}\t{count}\traw: {raw_variants}")

    if raw_counts:
        print()
        print("Suggested config snippet:")
        print("data:")
        print("  preprocessing:")
        print("    core_level_to_id:")
        for label, level_id in CORE_LEVEL_TO_ID.items():
            if label in canonical_counts:
                print(f"      {label}: {level_id}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db_path", "--db", required=True, help="Path to an ASE SQLite database")
    parser.add_argument(
        "--core_level_key",
        default="core_level",
        help="ASE row metadata key containing per-row core labels, e.g. core_level or edge.",
    )
    args = parser.parse_args()
    print_report(args.db_path, core_level_key=args.core_level_key)


if __name__ == "__main__":
    main()
