import argparse
import ast
import gzip
import io
import json
import os
import re
import tarfile
from collections import defaultdict

import numpy as np
from ase.data import atomic_numbers
from ase.db import connect
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor

from src.data.core_levels import CORE_LEVEL_TO_ID


XAS_FIELDS = [
    "material_id",
    "spectrum_id",
    "absorbing_element",
    "edge",
    "spectrum_type",
    "spectrum",
]
ALL_EDGE_FILTERS = {"ALL", "AUTO", "*"}


def get_value(obj, key, default=None):
    """Read either raw MP dicts or MP document objects."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def get_first_value(obj, keys, default=None):
    for key in keys:
        value = get_value(obj, key, None)
        if value is not None:
            return value
    return default


def get_material_id(xas_doc):
    material_id = get_first_value(xas_doc, ("material_id", "mp_id", "mp-id"))
    if material_id is None:
        name = get_first_value(xas_doc, ("name", "xas-id", "xas_id"))
        if name is not None:
            match = re.match(r"^(mp-\d+)", str(name))
            if match:
                return match.group(1)
        return "unknown"
    return str(material_id)


def canonical_edge_label(value):
    label = str(value).strip().upper().replace("_", "")
    label = label.replace("-", "").replace(" ", "")
    if label in {"L2,3", "L23", "L2L3", "L2/L3"}:
        return "L23"
    return label


def require_requested_edge(edge):
    if edge is None:
        raise ValueError("an explicit absorption edge/core level is required; pass --edge")
    label = canonical_edge_label(edge)
    if label not in CORE_LEVEL_TO_ID:
        raise ValueError(
            "edge must be one of "
            f"{sorted(CORE_LEVEL_TO_ID)}, got {edge!r}"
        )
    return label


def normalize_requested_edge_filter(edge, *, allow_all=False):
    if allow_all and edge is not None:
        label = canonical_edge_label(edge)
        if label in ALL_EDGE_FILTERS:
            return None
    return require_requested_edge(edge)


def parse_json_like(value, field_name):
    if not isinstance(value, str):
        return value

    text = value.strip()
    if not text:
        return value

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    try:
        return ast.literal_eval(text)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(f"{field_name} is a string but not a valid JSON object") from exc


def save_to_database(dataset_items, db_path, db_name="mp_xanes_data.db"):
    os.makedirs(db_path, exist_ok=True)
    db_file = os.path.join(db_path, db_name)
    count = 0

    with connect(db_file, append=False) as db:
        for item in dataset_items:
            atoms = item["atoms"]
            spectrum = item["spectrum"]
            source = item["source"]
            e0_val = item["E0"]
            energy_origin_abs = item["energy_origin_abs"]
            z_abs = item["Z_abs"]
            core_level = require_requested_edge(item["core_level"])
            data = {"xanes": spectrum}
            if item.get("absorbing_indices") is not None:
                data["absorbing_indices"] = np.asarray(
                    item["absorbing_indices"], dtype=int
                )
            key_value_pairs = {
                "source": source,
                "core_level": core_level,
                "edge": core_level,
                "absorbing_element": item["absorbing_element"],
                "absorbing_atom": item["absorbing_atom"],
                "absorber_z": z_abs,
                "n_atoms": len(atoms),
                "energy_origin_abs": energy_origin_abs,
            }
            if e0_val is not None and np.isfinite(float(e0_val)):
                key_value_pairs["E0"] = float(e0_val)

            db.write(
                atoms,
                data=data,
                key_value_pairs=key_value_pairs,
            )
            count += 1

    print(f"Saved {count} structures to SQLite database: {db_file}")
    return count


def batched(seq, batch_size=500):
    for i in range(0, len(seq), batch_size):
        yield seq[i : i + batch_size]


def clean_spectrum_arrays(x_values, y_values):
    x_arr = np.asarray(x_values, dtype=float).reshape(-1)
    y_arr = np.asarray(y_values, dtype=float).reshape(-1)

    if x_arr.shape != y_arr.shape:
        raise ValueError("spectrum x/y arrays have different lengths")

    # Remove NaN values
    finite_mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[finite_mask]
    y_arr = y_arr[finite_mask]

    # Sort spectrm by energy if not already sorted
    order = np.argsort(x_arr)
    x_arr = x_arr[order]
    y_arr = y_arr[order]

    # Check for duplicate energies and average their corresponding y-values if duplicates exist
    unique_x, inverse, counts = np.unique(
        x_arr, return_inverse=True, return_counts=True
    )
    if unique_x.size != x_arr.size:
        summed_y = np.zeros_like(unique_x, dtype=float)
        np.add.at(summed_y, inverse, y_arr)
        y_arr = summed_y / counts
        x_arr = unique_x

    if x_arr.size < 3:
        raise ValueError("spectrum has fewer than 3 unique energy points")

    return x_arr, y_arr


def extract_simple_energy_mu_table(arr, *, absolute_energy_origin=None):
    if arr.shape[0] == 2 and arr.shape[1] >= 3:
        energy = arr[0]
        mu = arr[1]
    elif arr.shape[1] == 2 and arr.shape[0] >= 3:
        energy = arr[:, 0]
        mu = arr[:, 1]
    else:
        raise ValueError(f"expected a (2, N) or (N, 2) spectrum table, got {arr.shape}")

    if absolute_energy_origin is None:
        absolute_energy_origin = "first_point"
    if absolute_energy_origin != "first_point":
        raise ValueError(f"unknown absolute_energy_origin: {absolute_energy_origin}")

    energy_origin_abs = float(np.nanmin(energy))
    energy = np.asarray(energy, dtype=float) - energy_origin_abs
    x_arr, y_arr = clean_spectrum_arrays(energy, mu)
    return np.column_stack([x_arr, y_arr]), None, energy_origin_abs


def extract_absolute_relative_mu_table(arr, *, allow_short=False):
    if arr.shape[0] in {3, 6} and arr.shape[1] > arr.shape[0]:
        arr = arr.T

    if arr.shape[1] >= 6:
        mu_col = 3
    elif allow_short and arr.shape[1] >= 3:
        mu_col = 2
    else:
        raise ValueError(
            f"expected at least {'3' if allow_short else '6'} spectrum columns "
            f"from Figshare, got {arr.shape[1]}"
        )

    abs_e = arr[:, 0]
    rel_e = arr[:, 1]
    mu = arr[:, mu_col]
    finite = np.isfinite(abs_e) & np.isfinite(rel_e) & np.isfinite(mu)
    abs_e = abs_e[finite]
    rel_e = rel_e[finite]
    mu = mu[finite]

    if rel_e.size < 3:
        raise ValueError("spectrum table has fewer than 3 finite points")

    e0_values = abs_e - rel_e
    e0_val = float(np.nanmedian(e0_values))
    energy_origin_abs = float(np.nanmin(abs_e))
    energy = abs_e - energy_origin_abs
    x_arr, y_arr = clean_spectrum_arrays(energy, mu)
    return np.column_stack([x_arr, y_arr]), e0_val, energy_origin_abs


def median_energy_for_block(block):
    block = np.asarray(block, dtype=float)
    if block.ndim != 2:
        raise ValueError(f"expected a 2D L-edge spectrum block, got shape {block.shape}")

    if block.shape[0] in {2, 3, 6} and block.shape[1] > block.shape[0]:
        return float(np.nanmedian(block[0]))
    return float(np.nanmedian(block[:, 0]))


def select_l_edge_block(table, edge):
    arr = np.asarray(table, dtype=float)
    if arr.ndim != 3:
        return arr
    if arr.shape[0] != 2:
        raise ValueError(f"expected paired L2/L3 spectra along axis 0, got {arr.shape}")

    edge_label = canonical_edge_label(edge)
    if edge_label not in {"L2", "L3"}:
        raise ValueError(
            "paired L2/L3 spectrum payload requires selecting --edge L2 or --edge L3"
        )

    medians = [median_energy_for_block(arr[0]), median_energy_for_block(arr[1])]
    order = np.argsort(medians)
    # L3 is the lower-energy 2p3/2 edge; L2 is the higher-energy 2p1/2 edge.
    return arr[order[0] if edge_label == "L3" else order[1]]


def is_l_edge_figshare_record(xas_doc, edge=None):
    try:
        edge_label = canonical_edge_label(edge if edge is not None else get_edge(xas_doc))
    except ValueError:
        return False
    return edge_label in {"L2", "L3", "L23"} and (
        get_first_value(xas_doc, ("mp-id", "name", "xas-id", "xas_id")) is not None
    )


def extract_spectrum_table(
    table,
    allow_simple_energy_mu=False,
    edge=None,
    absolute_energy_origin=None,
):
    arr = select_l_edge_block(table, edge) if edge is not None else np.asarray(table, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D spectrum table, got shape {arr.shape}")

    if arr.shape[0] >= 3:
        try:
            return extract_absolute_relative_mu_table(
                arr,
                allow_short=allow_simple_energy_mu,
            )
        except ValueError:
            if not allow_simple_energy_mu:
                raise

    if allow_simple_energy_mu and (
        (arr.shape[0] == 2 and arr.shape[1] >= 3)
        or (arr.shape[1] == 2 and arr.shape[0] >= 3)
    ):
        return extract_simple_energy_mu_table(
            arr,
            absolute_energy_origin=absolute_energy_origin,
        )

    return extract_absolute_relative_mu_table(arr)


def extract_spectrum(xas_doc, edge=None, absolute_energy_origin=None):
    spectrum_doc = parse_json_like(get_value(xas_doc, "spectrum"), "spectrum")
    edge = edge if edge is not None else get_edge(xas_doc)
    allow_simple_energy_mu = is_l_edge_figshare_record(xas_doc, edge=edge)
    if isinstance(spectrum_doc, (list, tuple, np.ndarray)):
        return extract_spectrum_table(
            spectrum_doc,
            allow_simple_energy_mu=allow_simple_energy_mu,
            edge=edge,
            absolute_energy_origin=absolute_energy_origin,
        )

    table = get_value(spectrum_doc, "data")
    if table is None:
        table = get_value(spectrum_doc, "spectrum")
    if isinstance(table, (list, tuple, np.ndarray)):
        return extract_spectrum_table(
            table,
            allow_simple_energy_mu=allow_simple_energy_mu,
            edge=edge,
            absolute_energy_origin=absolute_energy_origin,
        )

    if get_value(spectrum_doc, "x", get_value(xas_doc, "x")) is not None:
        raise ValueError(
            "spectrum provides only x/y arrays; refusing to construct a relative "
            "grid from external edge references. Provide the full MP (N, 6) table "
            "or another spectrum format with explicit relative energies."
        )

    raise ValueError("missing full spectrum table with explicit relative energies")


def get_absorbing_element(xas_doc, structure=None):
    spectrum_doc = get_value(xas_doc, "spectrum")
    absorbing_element = get_value(
        xas_doc, "absorbing_element", get_value(spectrum_doc, "absorbing_element")
    )
    if absorbing_element is None and structure is not None:
        absorbing_indices = get_absorbing_indices(xas_doc)
        if absorbing_indices:
            species = structure[int(absorbing_indices[0])].specie
            absorbing_element = species.symbol
    if absorbing_element is None:
        raise ValueError("missing absorbing_element")
    if hasattr(absorbing_element, "symbol"):
        absorbing_element = absorbing_element.symbol
    return str(absorbing_element)


def get_edge(xas_doc):
    spectrum_doc = get_value(xas_doc, "spectrum")
    edge = get_value(xas_doc, "edge", get_value(spectrum_doc, "edge"))
    if edge is None:
        raise ValueError("missing absorption edge")
    return str(edge)


def get_absorbing_indices(xas_doc):
    spectrum_doc = get_value(xas_doc, "spectrum")
    raw_index = get_first_value(
        xas_doc,
        ("absorbing_index", "absorbing_atom", "absorbing atom"),
        get_first_value(
            spectrum_doc,
            ("absorbing_index", "absorbing_atom", "absorbing atom"),
        ),
    )
    if raw_index is None:
        return None

    raw_indices = np.atleast_1d(raw_index)
    indices = []
    for value in raw_indices:
        if value is None:
            continue
        indices.append(int(value))

    return indices or None


def structure_from_doc(xas_doc, fallback_structures):
    spectrum_doc = parse_json_like(get_value(xas_doc, "spectrum"), "spectrum")
    structure = get_value(spectrum_doc, "structure", get_value(xas_doc, "structure"))
    structure = parse_json_like(structure, "structure")

    if structure is None:
        material_id = get_material_id(xas_doc)
        structure = fallback_structures.get(material_id)

    if structure is None:
        raise ValueError("missing structure")

    if isinstance(structure, dict):
        structure = Structure.from_dict(structure)

    return structure


def tag_absorbers(atoms, absorbing_element, absorbing_indices):
    if absorbing_element not in atomic_numbers:
        raise ValueError(f"unknown absorbing element: {absorbing_element}")

    z_abs = int(atomic_numbers[absorbing_element])
    atom_numbers = atoms.get_atomic_numbers()
    tags = np.zeros(len(atoms), dtype=int)

    if absorbing_indices is None:
        tags[atom_numbers == z_abs] = 1
    else:
        invalid_indices = [
            index for index in absorbing_indices if index < 0 or index >= len(atoms)
        ]
        if invalid_indices:
            raise ValueError(f"absorbing_index out of range: {invalid_indices}")

        mismatched = [
            index for index in absorbing_indices if int(atom_numbers[index]) != z_abs
        ]
        if mismatched:
            raise ValueError(
                "absorbing_index does not match absorbing_element at indices "
                f"{mismatched}"
            )

        tags[absorbing_indices] = 1

    if not tags.any():
        raise ValueError(f"no {absorbing_element} absorber atoms found")

    atoms.set_tags(tags)
    return z_abs


def format_absorbing_atom(absorbing_indices):
    if absorbing_indices is None:
        return "all"
    if len(absorbing_indices) == 1:
        return int(absorbing_indices[0])
    return ",".join(str(index) for index in absorbing_indices)


def spectrum_source_id(xas_doc):
    spectrum_doc = get_value(xas_doc, "spectrum")
    source_id = (
        get_first_value(xas_doc, ("spectrum_id", "xas_id", "xas-id", "name"))
        or get_material_id(xas_doc)
    )
    if source_id != get_material_id(xas_doc):
        return f"MP_{source_id}"

    material_id = get_material_id(xas_doc)
    absorbing_element = get_value(
        xas_doc, "absorbing_element", get_value(spectrum_doc, "absorbing_element")
    )
    edge = get_value(xas_doc, "edge", get_value(spectrum_doc, "edge", "edge"))
    spectrum_type = get_value(
        xas_doc, "spectrum_type", get_value(spectrum_doc, "spectrum_type", "xas")
    )
    absorbing_indices = get_absorbing_indices(xas_doc)
    site_label = "all" if absorbing_indices is None else "-".join(
        str(index) for index in absorbing_indices
    )

    return f"MP_{material_id}_{absorbing_element}_{edge}_{spectrum_type}_{site_label}"


def doc_has_structure(xas_doc):
    spectrum_doc = get_value(xas_doc, "spectrum")
    return get_value(spectrum_doc, "structure", get_value(xas_doc, "structure")) is not None


def fetch_xas_docs(mpr, edge, spectrum_type, elements, chunk_size):
    xas_rester = mpr.materials.xas

    if not elements:
        return xas_rester.search(
            edge=edge,
            spectrum_type=spectrum_type,
            fields=XAS_FIELDS,
            num_chunks=None,
            chunk_size=chunk_size,
        )

    all_docs = []
    for element in elements:
        try:
            docs = xas_rester.search(
                absorbing_element=element,
                edge=edge,
                spectrum_type=spectrum_type,
                fields=XAS_FIELDS,
                num_chunks=None,
                chunk_size=chunk_size,
            )
            print(f"{element}: {len(docs)} {edge}-edge {spectrum_type} docs")
            all_docs.extend(docs)
        except Exception as exc:
            print(f"Skipping {element}: {exc}")

    return all_docs


def fetch_fallback_structures(mpr, material_ids, chunk_size):
    fallback_structures = {}

    if not material_ids:
        return fallback_structures

    for batch in batched(sorted(material_ids), batch_size=chunk_size):
        summary_docs = mpr.materials.summary.search(
            material_ids=batch,
            fields=["material_id", "structure"],
            deprecated=False,
            num_chunks=None,
            chunk_size=chunk_size,
        )
        for doc in summary_docs:
            material_id = str(get_value(doc, "material_id"))
            fallback_structures[material_id] = get_value(doc, "structure")

    return fallback_structures


def iter_json_records_from_text(handle, chunk_size=1024 * 1024):
    decoder = json.JSONDecoder()
    buffer = ""
    started_array = False
    finished_array = False

    while True:
        chunk = handle.read(chunk_size)
        if chunk:
            buffer += chunk

        pos = 0
        while True:
            while pos < len(buffer) and buffer[pos].isspace():
                pos += 1

            if not started_array:
                if pos >= len(buffer):
                    break
                if buffer[pos] == "[":
                    started_array = True
                    pos += 1
                    continue
                if buffer[pos] != "{":
                    raise ValueError(
                        "expected JSON records, JSON lines, or a top-level JSON array"
                    )

            while pos < len(buffer) and (buffer[pos].isspace() or buffer[pos] == ","):
                pos += 1

            if started_array and pos < len(buffer) and buffer[pos] == "]":
                finished_array = True
                pos += 1
                break

            if pos >= len(buffer):
                break

            try:
                obj, end = decoder.raw_decode(buffer, pos)
            except json.JSONDecodeError:
                break

            yield obj
            pos = end

        buffer = buffer[pos:]
        if finished_array:
            break
        if not chunk:
            if buffer.strip():
                raise ValueError("trailing incomplete JSON content")
            break


def iter_json_records(path):
    if path.endswith((".tgz", ".tar.gz", ".tar")):
        mode = "r:gz" if path.endswith((".tgz", ".tar.gz")) else "r:"
        with tarfile.open(path, mode) as archive:
            members = [
                member
                for member in archive
                if member.isfile() and member.name.lower().endswith(".json")
            ]
            if not members:
                raise ValueError(f"no .json file found inside {path}")
            for member in members:
                print(f"Reading {member.name} from {path}")
                raw = archive.extractfile(member)
                if raw is None:
                    continue
                with io.TextIOWrapper(raw, encoding="utf-8") as handle:
                    yield from iter_json_records_from_text(handle)
        return

    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        yield from iter_json_records_from_text(handle)


def document_matches_filters(xas_doc, edge, spectrum_type):
    if edge is not None:
        doc_edge = canonical_edge_label(get_edge(xas_doc))
        requested_edge = canonical_edge_label(edge)
        if doc_edge != requested_edge:
            if not (requested_edge in {"L2", "L3"} and doc_edge == "L23"):
                return False
    doc_spectrum_type = get_value(
        xas_doc, "spectrum_type", get_value(get_value(xas_doc, "spectrum"), "spectrum_type")
    )
    if spectrum_type is not None and doc_spectrum_type is not None:
        if str(doc_spectrum_type).upper() != str(spectrum_type).upper():
            return False
    return True


def iter_dataset_items(
    xas_docs,
    fallback_structures,
    edge=None,
    spectrum_type=None,
    elements=None,
    max_docs=None,
    absolute_energy_origin=None,
):
    skipped = defaultdict(int)
    processed = 0
    matched = 0
    element_filter = {str(element) for element in elements} if elements else None

    for xas_doc in xas_docs:
        if max_docs is not None and processed >= max_docs:
            print(f"\nTruncated to {max_docs} documents for testing purposes.")
            break

        material_id = get_material_id(xas_doc)
        processed += 1

        try:
            if not document_matches_filters(xas_doc, edge, spectrum_type):
                continue

            structure = structure_from_doc(xas_doc, fallback_structures)
            absorbing_element = get_absorbing_element(xas_doc, structure=structure)
            if element_filter is not None and absorbing_element not in element_filter:
                continue

            raw_doc_edge = get_edge(xas_doc)
            doc_edge = edge if (
                edge is not None
                and canonical_edge_label(edge) in {"L2", "L3"}
                and canonical_edge_label(raw_doc_edge) == "L23"
            ) else raw_doc_edge
            spectrum, e0_val, energy_origin_abs = extract_spectrum(
                xas_doc,
                edge=doc_edge,
                absolute_energy_origin=absolute_energy_origin,
            )
            absorbing_indices = get_absorbing_indices(xas_doc)

            atoms = AseAtomsAdaptor.get_atoms(structure)
            z_abs = tag_absorbers(atoms, absorbing_element, absorbing_indices)

            matched += 1
            yield {
                "atoms": atoms,
                "spectrum": spectrum,
                "source": spectrum_source_id(xas_doc),
                "E0": e0_val,
                "energy_origin_abs": energy_origin_abs,
                "Z_abs": z_abs,
                "core_level": require_requested_edge(doc_edge),
                "edge": doc_edge,
                "absorbing_element": absorbing_element,
                "absorbing_atom": format_absorbing_atom(absorbing_indices),
                "absorbing_indices": absorbing_indices,
            }
        except Exception as exc:
            skipped[str(exc)] += 1
            print(f"Skipping {material_id}: {exc}")

    print(f"\nScanned {processed} XAS documents; packaged {matched} rows.")
    if skipped:
        print("\nSkipped document summary:")
        for reason, count in sorted(skipped.items()):
            print(f"  {count:5d}  {reason}")


def assemble_dataset_items(xas_docs, fallback_structures):
    dataset_items = list(iter_dataset_items(xas_docs, fallback_structures))
    return dataset_items


def main(api_key, output_path, edge=None, spectrum_type="XANES", elements=None,
         chunk_size=1000, db_name="mp_xanes_data.db", max_docs=None,
         input_json=None, absolute_energy_origin=None):
    if input_json is not None:
        edge = normalize_requested_edge_filter(edge, allow_all=True)
        xas_docs = iter_json_records(input_json)
        dataset_items = iter_dataset_items(
            xas_docs,
            fallback_structures={},
            edge=edge,
            spectrum_type=spectrum_type,
            elements=elements,
            max_docs=max_docs,
            absolute_energy_origin=absolute_energy_origin,
        )
        saved_count = save_to_database(dataset_items, output_path, db_name=db_name)
        if saved_count == 0:
            print("\nNo valid MP XAS data found.")
        return

    edge = require_requested_edge(edge)
    if not api_key:
        raise ValueError("Provide an API key with --api_key or MP_API_KEY.")

    try:
        from mp_api.client import MPRester
    except ImportError as exc:
        raise RuntimeError(
            "mp_api is required for Materials Project API downloads. "
            "Install it, or use --input_json with a local Figshare archive."
        ) from exc

    # Keep top-level docs as dicts, while accepting the current mp_api behavior
    # that nested spectrum/structure payloads may already be Monty-decoded.
    with MPRester(api_key, use_document_model=False) as mpr:
        xas_docs = fetch_xas_docs(mpr, edge, spectrum_type, elements, chunk_size)
        if max_docs is not None:
            xas_docs = xas_docs[:max_docs]
            print(f"\nTruncated to {max_docs} documents for testing purposes.")
        material_ids = {
            str(get_value(doc, "material_id"))
            for doc in xas_docs
            if get_value(doc, "material_id") is not None
        }
        material_ids_needing_structure = {
            str(get_value(doc, "material_id"))
            for doc in xas_docs
            if get_value(doc, "material_id") is not None and not doc_has_structure(doc)
        }

        print(f"\nTotal {edge}-edge {spectrum_type} docs: {len(xas_docs)}")
        print(f"Unique materials with matching XAS: {len(material_ids)}\n")

        fallback_structures = fetch_fallback_structures(
            mpr, material_ids_needing_structure, chunk_size=chunk_size
        )
        dataset_items = list(
            iter_dataset_items(
                xas_docs,
                fallback_structures,
                edge=edge,
                spectrum_type=spectrum_type,
                elements=elements,
            )
        )

    print(f"\nSuccessfully packaged {len(dataset_items)} ASE DB rows.")

    if dataset_items:
        save_to_database(dataset_items, output_path, db_name=db_name)
    else:
        print("\nNo valid MP XAS data found.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Create an ASE SQLite database from Materials Project XAS calculations."
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=os.environ.get("MP_API_KEY"),
        help=(
            "Materials Project API key. Defaults to the MP_API_KEY environment "
            "variable. Not required when --input_json is provided."
        ),
    )
    parser.add_argument(
        "--input_json",
        type=str,
        default=None,
        help=(
            "Path to the Figshare xas.json file or xas.json.tgz archive. When "
            "provided, records are read locally instead of queried from the MP API."
        ),
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=".",
        help="Directory to save the resulting database.",
    )
    parser.add_argument(
        "--db_name",
        type=str,
        default="mp_xanes_data.db",
        help="Output ASE SQLite database filename.",
    )
    parser.add_argument(
        "--edge",
        type=str,
        required=True,
        help=(
            "Absorption edge/core level, e.g. K, L2, or L3. For local "
            "--input_json archives only, use 'all' to read the edge from each "
            "record."
        ),
    )
    parser.add_argument(
        "--spectrum_type",
        type=str,
        default="XANES",
        help="MP spectrum type to collect.",
    )
    parser.add_argument(
        "--elements",
        nargs="+",
        default=None,
        help="Optional absorbing-element symbols to query. Omit to query all.",
    )
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=1000,
        help="MP API chunk size for XAS and summary queries.",
    )
    parser.add_argument(
        "--max_docs",
        type=int,
        default=None,
        help="Maximum number of documents to process (useful for testing).",
    )
    parser.add_argument(
        "--absolute_energy_origin",
        choices=["first_point"],
        default=None,
        help=(
            "How to convert local records that provide only absolute energy and "
            "intensity into the repo's relative-energy ASE DB contract. "
            "'first_point' subtracts the minimum sampled energy and stores that "
            "value as energy_origin_abs. Physical E0 remains unset. This is the "
            "default for absolute-only Figshare L-edge rows."
        ),
    )
    args = parser.parse_args()

    main(
        api_key=args.api_key,
        output_path=args.output_path,
        edge=args.edge,
        spectrum_type=args.spectrum_type,
        elements=args.elements,
        chunk_size=args.chunk_size,
        db_name=args.db_name,
        max_docs=args.max_docs,
        input_json=args.input_json,
        absolute_energy_origin=args.absolute_energy_origin,
    )
