import argparse
import ast
import gzip
import io
import json
import os
import tarfile
from collections import defaultdict

import numpy as np
from ase.data import atomic_numbers
from ase.db import connect
from pymatgen.core import Structure
from pymatgen.io.ase import AseAtomsAdaptor


XAS_FIELDS = [
    "material_id",
    "spectrum_id",
    "absorbing_element",
    "edge",
    "spectrum_type",
    "spectrum",
]

def get_value(obj, key, default=None):
    """Read either raw MP dicts or MP document objects."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def get_material_id(xas_doc):
    material_id = get_value(xas_doc, "material_id", get_value(xas_doc, "mp_id"))
    if material_id is None:
        return "unknown"
    return str(material_id)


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
            z_abs = item["Z_abs"]
            data = {"xanes": spectrum}
            if item.get("absorbing_indices") is not None:
                data["absorbing_indices"] = np.asarray(
                    item["absorbing_indices"], dtype=int
                )

            db.write(
                atoms,
                data=data,
                key_value_pairs={
                    "source": source,
                    "edge": item["edge"],
                    "absorbing_element": item["absorbing_element"],
                    "absorbing_atom": item["absorbing_atom"],
                    "absorber_z": z_abs,
                    "n_atoms": len(atoms),
                    "E0": e0_val,
                    "e0_source": item.get("E0_source", "unknown"),
                },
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


def normalize_edge_label(edge):
    edge = str(edge).upper().replace("-", "").replace("_", "")
    if edge in {"L23", "L2,3"}:
        raise ValueError("L2,3 edge has no single tabulated edge energy")
    return edge


def tabulated_edge_energy(absorbing_element, edge):
    try:
        import xraydb
    except ImportError as exc:
        raise RuntimeError(
            "xraydb is required for tabulated X-ray edge energies. "
            "Install it with `pip install xraydb` or update requirements.txt."
        ) from exc

    edge_label = normalize_edge_label(edge)
    edge_data = xraydb.xray_edge(absorbing_element, edge_label)
    if edge_data is None:
        raise ValueError(
            f"no tabulated {edge_label} edge energy for {absorbing_element}"
        )

    return float(edge_data.energy)


def edge_reference_spectrum(x_arr, y_arr, absorbing_element, edge):
    """Shift the spectrum so that the edge energy is at 0"""
    e0_val = tabulated_edge_energy(absorbing_element, edge)
    if not (x_arr.min() <= e0_val <= x_arr.max()):
        raise ValueError(
            "tabulated edge is outside the MP absolute spectrum energy range; "
            f"x_range=({x_arr.min():.3f}, "
            f"{x_arr.max():.3f}), E0={e0_val:.3f}"
        )

    rel_x = x_arr - e0_val
    return np.column_stack([rel_x, y_arr]), e0_val, "xraydb_tabulated"


def extract_spectrum_table(table):
    arr = np.asarray(table, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"expected a 2D spectrum table, got shape {arr.shape}")

    # The K-edge Figshare table is documented as (100, 6), but tolerate the
    # transposed layout if a downstream export changes orientation.
    if arr.shape[0] == 6 and arr.shape[1] != 6:
        arr = arr.T

    if arr.shape[1] < 6:
        raise ValueError(
            f"expected at least 6 spectrum columns from Figshare, got {arr.shape[1]}"
        )

    abs_e = arr[:, 0]
    rel_e = arr[:, 1]
    mu = arr[:, 3]
    finite = np.isfinite(abs_e) & np.isfinite(rel_e) & np.isfinite(mu)
    abs_e = abs_e[finite]
    rel_e = rel_e[finite]
    mu = mu[finite]

    if rel_e.size < 3:
        raise ValueError("spectrum table has fewer than 3 finite points")

    e0_values = abs_e - rel_e
    e0_val = float(np.nanmedian(e0_values))
    x_arr, y_arr = clean_spectrum_arrays(rel_e, mu)
    return np.column_stack([x_arr, y_arr]), e0_val, "mp_feff_fermi"


def extract_spectrum(xas_doc, absorbing_element=None):
    spectrum_doc = parse_json_like(get_value(xas_doc, "spectrum"), "spectrum")
    if isinstance(spectrum_doc, (list, tuple, np.ndarray)):
        return extract_spectrum_table(spectrum_doc)

    table = get_value(spectrum_doc, "data")
    if table is None:
        table = get_value(spectrum_doc, "spectrum")
    if isinstance(table, (list, tuple, np.ndarray)):
        return extract_spectrum_table(table)

    x_values = get_value(spectrum_doc, "x", get_value(xas_doc, "x"))
    y_values = get_value(spectrum_doc, "y", get_value(xas_doc, "y"))

    if x_values is None or y_values is None:
        raise ValueError("missing spectrum x/y arrays")

    x_arr, y_arr = clean_spectrum_arrays(x_values, y_values)
    if absorbing_element is None:
        absorbing_element = get_absorbing_element(xas_doc)
    edge = get_edge(xas_doc)
    return edge_reference_spectrum(x_arr, y_arr, absorbing_element, edge)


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
    raw_index = get_value(
        xas_doc,
        "absorbing_index",
        get_value(
            xas_doc,
            "absorbing_atom",
            get_value(
                spectrum_doc,
                "absorbing_index",
                get_value(spectrum_doc, "absorbing_atom"),
            ),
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
        get_value(xas_doc, "spectrum_id")
        or get_value(xas_doc, "xas_id")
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
    if edge is not None and get_edge(xas_doc).upper() != str(edge).upper():
        return False
    doc_spectrum_type = get_value(
        xas_doc, "spectrum_type", get_value(get_value(xas_doc, "spectrum"), "spectrum_type")
    )
    if spectrum_type is not None and doc_spectrum_type is not None:
        if str(doc_spectrum_type).upper() != str(spectrum_type).upper():
            return False
    return True


def iter_dataset_items(xas_docs, fallback_structures, edge=None, spectrum_type=None, elements=None, max_docs=None):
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

            doc_edge = get_edge(xas_doc)
            spectrum, e0_val, e0_source = extract_spectrum(
                xas_doc, absorbing_element=absorbing_element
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
                "E0_source": e0_source,
                "Z_abs": z_abs,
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


def main(api_key, output_path, edge="K", spectrum_type="XANES", elements=None,
         chunk_size=1000, db_name="mp_xanes_data.db", max_docs=None,
         input_json=None):
    if input_json is not None:
        xas_docs = iter_json_records(input_json)
        dataset_items = iter_dataset_items(
            xas_docs,
            fallback_structures={},
            edge=edge,
            spectrum_type=spectrum_type,
            elements=elements,
            max_docs=max_docs,
        )
        saved_count = save_to_database(dataset_items, output_path, db_name=db_name)
        if saved_count == 0:
            print("\nNo valid MP XAS data found.")
        return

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
            iter_dataset_items(xas_docs, fallback_structures)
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
    parser.add_argument("--edge", type=str, default="K", help="Absorption edge.")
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
    )
