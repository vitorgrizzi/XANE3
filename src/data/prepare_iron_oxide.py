"""Prepare the legacy iron-oxide transfer benchmark; never start training.

Run from the repository root: python -m src.data.prepare_iron_oxide
Input artifacts are preserved. An existing output directory is never overwritten.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

from ase.db import connect
import numpy as np
import torch

from src.data.core_levels import CORE_LEVEL_TO_ID
from src.data.dataset import (
    _clean_raw_spectrum, build_xanes_dataset,
    normalize_per_spectrum_percentile, xanes_processed_file_name,
)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def geometry_id(atoms, decimals=6):
    """Hash rounded cell/positions/PBC, ignoring atom order and absorber tags.

    This is not a symmetry matcher: rotated, translated or differently represented
    supercells can remain distinct. Rounding tolerance is 1e-6 Angstrom.
    """
    sites = np.column_stack((atoms.numbers, np.round(atoms.positions, decimals)))
    sites[sites == 0] = 0  # canonicalize negative zero
    order = np.lexsort(tuple(sites[:, i] for i in (3, 2, 1, 0)))
    cell = np.round(atoms.cell.array, decimals)
    cell[cell == 0] = 0
    payload = dict(sites=sites[order].tolist(), cell=cell.tolist(), pbc=atoms.pbc.tolist())
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def oxide_composition(atoms):
    counts = Counter(atoms.numbers.tolist())
    divisor = math.gcd(counts[26], counts[8])
    return f"Fe{counts[26] // divisor}O{counts[8] // divisor}"


def is_iron_oxide(atoms, absorber_z):
    tagged = atoms.get_tags() == 1
    return (set(atoms.numbers.tolist()) == {8, 26} and int(absorber_z) == 26
            and tagged.any() and np.all(atoms.numbers[tagged] == 26))


def window_spectrum(spectrum, lower=-5.0, upper=50.0, points=100):
    """Interpolate a covered E0-relative window, without extrapolation or smoothing."""
    if upper <= lower or points < 3:
        raise ValueError("window bounds must increase and points must be >= 3")
    energy, intensity = _clean_raw_spectrum(spectrum)
    if energy[0] > lower or energy[-1] < upper:
        raise ValueError("spectrum does not cover the requested near-edge window")
    target = np.linspace(lower, upper, points)
    cropped = np.column_stack((target - lower, np.interp(target, energy, intensity)))
    normalize_per_spectrum_percentile(cropped[:, 1], percentile=99.0,
                                      max_after_normalization=2.0)
    return cropped


def _partition_sizes(size, fractions):
    expected = size * np.asarray(fractions)
    counts = np.floor(expected).astype(int)
    remainder = size - counts.sum()
    for index in np.argsort(-(expected - counts), kind="stable")[:remainder]:
        counts[index] += 1
    required = [1, 1, 1] if size >= 3 else [1, 0, 0]
    for index, minimum in enumerate(required):
        while counts[index] < minimum:
            donor = max((i for i in range(3) if counts[i] > required[i]),
                        key=lambda i: counts[i])
            counts[donor] -= 1
            counts[index] += 1
    return counts.tolist()


def geometry_splits(records, seed=42, fractions=(0.7, 0.15, 0.15)):
    """Disjoint geometry splits and nested, composition-balanced train subsets."""
    if len(fractions) != 3 or any(f <= 0 for f in fractions) or not np.isclose(sum(fractions), 1):
        raise ValueError("three positive split fractions must sum to one")
    groups = defaultdict(list)
    for record in records:
        groups[record["geometry_id"]].append(record)
    strata = defaultdict(list)
    for key, rows in sorted(groups.items()):
        if len({row["composition"] for row in rows}) != 1:
            raise ValueError("one geometry has conflicting composition labels")
        strata[rows[0]["composition"]].append(key)
    rng = np.random.default_rng(seed)
    membership, train_strata = {}, {}
    for label, keys in sorted(strata.items()):
        rng.shuffle(keys)
        n_train, n_val, _ = _partition_sizes(len(keys), fractions)
        train_strata[label] = keys[:n_train]
        for name, selected in (("train", keys[:n_train]),
                               ("validation", keys[n_train:n_train + n_val]),
                               ("test", keys[n_train + n_val:])):
            membership.update({key: name for key in selected})
    # Fractional ranks interleave strata so all prefixes are approximately balanced.
    ranked = sorted(((i + 0.5) / len(keys), float(rng.random()), key)
                    for keys in train_strata.values() for i, key in enumerate(keys))
    train_order = [key for _, _, key in ranked]
    result = {}
    for percent in (10, 25, 50, 100):
        selected = set(train_order[:max(1, round(len(train_order) * percent / 100))])
        result[f"train_{percent}"] = sorted(
            row["graph_index"] for key in selected for row in groups[key])
    for name, label in (("val_tune", "validation"), ("val_final", "test")):
        result[name] = sorted(row["graph_index"] for key, rows in groups.items()
                              if membership[key] == label for row in rows)
    if not result["val_tune"] or not result["val_final"]:
        raise ValueError("not enough geometry groups for nonempty validation and test splits")
    return result, membership


def prepare(source, output, checkpoint, seed=42, build_graphs=True):
    source, output, checkpoint = [Path(p).resolve() for p in (source, output, checkpoint)]
    if output.exists():
        raise FileExistsError(f"Output already exists; use a new directory: {output}")
    if not source.is_file() or not checkpoint.is_file():
        raise FileNotFoundError("Both source database and foundation checkpoint are required")
    foundation = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = foundation["model_config"]
    if (model["spectrum_readout"], model["num_energy_points"], model["pred_E0_target"],
            model["emax"] - model["emin"]) != ("direct", 100, "energy_origin", 55.0):
        raise ValueError("Expected the 100-bin, 55-eV direct-readout foundation checkpoint")
    if foundation["data_config"]["spectrum_normalization"] != "per_spectrum":
        raise ValueError("Expected the per-spectrum-normalized foundation model")
    source_hash, checkpoint_hash = file_sha256(source), file_sha256(checkpoint)
    records, excluded, rows = [], [], []
    with connect(str(source)) as database:
        for row in database.select(sort="id"):
            atoms = row.toatoms()
            if not is_iron_oxide(atoms, row.get("absorber_z", -1)):
                excluded.append(dict(source_row_id=row.id, reason="not Fe/O-only with Fe absorbers"))
                continue
            e0 = float(row.get("E0", float("nan")))
            if not np.isfinite(e0) or not np.isclose(e0, 7112.0):
                raise ValueError(f"Row {row.id}: unexpected Fe K reference {e0}")
            record = dict(source_row_id=row.id, source=row.get("source", "unknown"),
                          geometry_id=geometry_id(atoms), composition=oxide_composition(atoms),
                          absorbers=int((atoms.get_tags() == 1).sum()))
            rows.append((record, atoms, window_spectrum(row.data["xanes"]), e0))
    if not rows:
        raise ValueError("No valid iron-oxide rows were found")
    rows.sort(key=lambda item: (item[0]["geometry_id"], item[0]["source_row_id"]))
    output.mkdir(parents=True)
    (output / "raw").mkdir()
    prepared_db = output / "raw" / "iron_oxide.db"
    with connect(str(prepared_db)) as database:
        for index, (record, atoms, spectrum, e0) in enumerate(rows):
            record["graph_index"] = index
            record["prepared_row_id"] = database.write(
                atoms, data={"xanes": spectrum}, absorber_z=26, core_level="K", edge="K",
                E0=e0, energy_origin_abs=e0 - 5.0, source=record["source"],
                source_row_id=record["source_row_id"], geometry_id=record["geometry_id"])
            records.append(record)
    dataset_kwargs = dict(
        dataset_backend="on_disk", root=str(output), db_path=str(prepared_db),
        r_max=5.0, emin=0.0, emax=55.0, num_energy_points=100,
        energy_grid_mode="fixed", spectrum_normalization="per_spectrum",
        spectrum_percentile=99.0, spectrum_max_after_normalization=2.0,
        core_level_to_id=CORE_LEVEL_TO_ID, core_level_key="core_level",
        pred_E0_target="energy_origin", normalize_e0=False)
    name_kwargs = {key: value for key, value in dataset_kwargs.items()
                   if key not in {"root", "db_path", "normalize_e0", "core_level_to_id"}}
    processed_name = xanes_processed_file_name(**name_kwargs)
    if build_graphs:
        dataset = build_xanes_dataset(**dataset_kwargs)
        if len(dataset) != len(records):
            raise RuntimeError("Graph preprocessing skipped rows; refusing to write invalid splits")
        for index, (_, _, spectrum, _) in enumerate(rows):
            expected, _ = normalize_per_spectrum_percentile(
                spectrum[:, 1], percentile=99.0, max_after_normalization=2.0)
            graph = dataset.get(index)
            if not np.allclose(graph.y.numpy().reshape(-1), expected, atol=2e-6):
                raise RuntimeError(f"Processed graph {index} does not match prepared row order")
        dataset.close()
    splits, membership = geometry_splits(records, seed)
    split_dir = output / "splits"
    split_dir.mkdir()
    for name, indices in splits.items():
        (split_dir / f"{name}.txt").write_text(
            "".join(f"{index}\n" for index in indices), encoding="utf-8")
    for record in records:
        record["split"] = membership[record["geometry_id"]]
    with (output / "manifest.jsonl").open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
    (output / "excluded_rows.json").write_text(json.dumps(excluded, indent=2), encoding="utf-8")
    summary = dict(
        source_db=str(source), source_sha256=source_hash, foundation_checkpoint=str(checkpoint),
        foundation_sha256=checkpoint_hash, foundation_epoch=foundation["epoch"],
        foundation_weights=foundation["checkpoint_model"], model_config=model, seed=seed,
        requested_group_fractions=[0.7, 0.15, 0.15], retained_rows=len(records),
        excluded_rows=len(excluded), geometry_groups=len(membership),
        processed_cache=f"processed/{processed_name}", graphs_built=build_graphs,
        energy_window_relative_to_E0_ev=[-5.0, 50.0], model_grid_ev=[0.0, 55.0],
        num_energy_points=100, energy_origin_abs_ev=7107.0,
        normalization="99th percentile after windowing/resampling; no shared fitted scale",
        geometry_definition="atom-order-independent positions/cell rounded to 1e-6 A; ignores absorber tags",
        limitations=["No symmetry/rigid-translation/supercell equivalence matching.",
                     "Geometry split does not guarantee trajectory-block or material-family separation.",
                     "Overlap with the original MP pretraining corpus has not been audited.",
                     "final_val is the held-out Fe-O test set; never use it for tuning."], splits={})
    by_index = {record["graph_index"]: record for record in records}
    for name, indices in splits.items():
        selected = [by_index[index] for index in indices]
        summary["splits"][name] = dict(
            rows=len(indices), geometry_groups=len({r["geometry_id"] for r in selected}),
            rows_by_composition=dict(Counter(r["composition"] for r in selected)))
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if file_sha256(source) != source_hash or file_sha256(checkpoint) != checkpoint_hash:
        raise RuntimeError("An input artifact changed during preparation")
    print(json.dumps({key: summary[key] for key in
                     ("retained_rows", "excluded_rows", "geometry_groups", "graphs_built", "splits")}, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/fine-tune/FeO_xanes_data.db"))
    parser.add_argument("--checkpoint", type=Path, default=Path("data/fine-tune/best_model.pt"))
    parser.add_argument("--output", type=Path, default=Path("data/fine-tune/iron_oxide"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-graphs", action="store_true",
                        help="Prepare raw targets/splits only; build the cache before training")
    args = parser.parse_args()
    prepare(args.source, args.output, args.checkpoint, args.seed, not args.skip_graphs)


if __name__ == "__main__":
    main()
