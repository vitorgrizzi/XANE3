import argparse
import os
from collections import defaultdict

import numpy as np
from ase.data import atomic_numbers
from ase.db import connect
from mp_api.client import MPRester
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

EDGE_SEARCH_WINDOW = (-20.0, 50.0)
EDGE_THRESHOLD = 0.5
EDGE_DERIVATIVE_HALF_WIDTH = 10.0


def get_value(obj, key, default=None):
    """Read either raw MP dicts or MP document objects."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def save_to_database(dataset_items, db_path, db_name="mp_xanes_data.db"):
    os.makedirs(db_path, exist_ok=True)
    db_file = os.path.join(db_path, db_name)

    with connect(db_file, append=False) as db:
        for item in dataset_items:
            atoms = item["atoms"]
            spectrum = item["spectrum"]
            source = item["source"]
            e0_val = item["E0"]
            e0_calc = item["E0_calc"]
            z_abs = item["Z_abs"]

            db.write(
                atoms,
                data={"xanes": spectrum},
                key_value_pairs={
                    "source": source,
                    "absorber_z": z_abs,
                    "n_atoms": len(atoms),
                    "E0": e0_val,
                    "E0_calc": e0_calc,
                },
            )

    print(f"Saved {len(dataset_items)} structures to SQLite database: {db_file}")


def batched(seq, batch_size=500):
    for i in range(0, len(seq), batch_size):
        yield seq[i : i + batch_size]


def clean_spectrum_arrays(x_values, y_values):
    x_arr = np.asarray(x_values, dtype=float).reshape(-1)
    y_arr = np.asarray(y_values, dtype=float).reshape(-1)

    if x_arr.shape != y_arr.shape:
        raise ValueError("spectrum x/y arrays have different lengths")

    finite_mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    x_arr = x_arr[finite_mask]
    y_arr = y_arr[finite_mask]

    if x_arr.size < 3:
        raise ValueError("spectrum has fewer than 3 finite points")

    order = np.argsort(x_arr)
    x_arr = x_arr[order]
    y_arr = y_arr[order]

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


def smooth_signal(y_arr, window=5):
    """
    Slide kernel over `y_arr` and compute dot products. With our kernel choice 
    this becomes a simple moving average. 
    
    OBS1: mode="same" ensures numpy returns an array of the same size as `y_arr`. To 
          do this, it pads the boundaries with zeros. 
    """
    if y_arr.size < window:
        return y_arr
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(y_arr, kernel, mode="same") 


def normalize_xanes_for_onset(E, mu, E0=0.0, pre_range=(-55, -20),
                              post_range=(80, 150), post_order=1):
    E = np.asarray(E, dtype=float)
    mu = np.asarray(mu, dtype=float)

    pre_mask = (E >= E0 + pre_range[0]) & (E <= E0 + pre_range[1])
    post_mask = (E >= E0 + post_range[0]) & (E <= E0 + post_range[1])

    if pre_mask.sum() < 2 or post_mask.sum() < post_order + 1:
        raise ValueError(
            "not enough points in pre-edge or post-edge ranges for normalization"
        )

    p_pre = np.polyfit(E[pre_mask], mu[pre_mask], 1)
    p_post = np.polyfit(E[post_mask], mu[post_mask], post_order)

    pre_line = np.polyval(p_pre, E)
    step = np.polyval(p_post, E0) - np.polyval(p_pre, E0)

    if np.isclose(step, 0.0):
        raise ValueError("computed edge step is zero or too close to zero")

    return (mu - pre_line) / step


def estimate_local_edge_energy(x_arr, y_arr, e0_tabulated):
    """
    We estimate the edge energy from the absolute spectrum using the following procedure:

    1) Use the `xraydb` tabulated edge energy as the reference center for the absorbing
       element and edge.
    
    2) Define a local absolute-energy search interval around that reference using
      `EDGE_SEARCH_WINDOW`.

    3) Find the first energy in the local search interval where the smoothed normalized
       spectrum reaches `EDGE_THRESHOLD`. 

    4) Use `EDGE_DERIVATIVE_HALF_WIDTH` to define a narrower energy range around that
       threshold-crossing energy.
 
    5) Choose the point in that narrower range where the derivative is maximal. This will 
       be our estimated edge energy. 
    """
    lo, hi = EDGE_SEARCH_WINDOW
    mask = (x_arr >= e0_tabulated + lo) & (x_arr <= e0_tabulated + hi)
    if mask.sum() < 3:
        raise ValueError(
            "not enough spectrum points near the tabulated edge to estimate E0_calc"
        )

    x_window = x_arr[mask]

    # Normalize spectrum for `EDGE_THRESHOLD` to have a physical meaning
    y_norm = normalize_xanes_for_onset(E=x_arr - e0_tabulated, mu=y_arr, E0=0.0)
    y_onset = smooth_signal(y_norm[mask]) # smooth spectrum for reliable derivatives

    crossings = np.flatnonzero(y_onset >= EDGE_THRESHOLD)
    if crossings.size:
        center = float(x_window[crossings[0]])
    else:
        center = e0_tabulated

    deriv_mask = (
        (x_window >= center - EDGE_DERIVATIVE_HALF_WIDTH)
        & (x_window <= center + EDGE_DERIVATIVE_HALF_WIDTH)
    )
    if deriv_mask.sum() < 3:
        raise ValueError("not enough points in the derivative window to estimate E0_calc")

    x_deriv = x_window[deriv_mask]
    y_deriv = y_onset[deriv_mask]
    derivative = np.gradient(y_deriv, x_deriv)

    return float(x_deriv[np.nanargmax(derivative)])


def edge_reference_spectrum(x_arr, y_arr, absorbing_element, edge):
    e0_val = tabulated_edge_energy(absorbing_element, edge)

    if np.nanmin(x_arr) <= 0.0 <= np.nanmax(x_arr):
        x_abs = x_arr + e0_val
        rel_x = x_arr
    else:
        x_abs = x_arr
        rel_x = x_arr - e0_val

    e0_calc = estimate_local_edge_energy(x_abs, y_arr, e0_val)

    return np.column_stack([rel_x, y_arr]), e0_val, e0_calc


def extract_spectrum(xas_doc):
    spectrum_doc = get_value(xas_doc, "spectrum")
    x_values = get_value(spectrum_doc, "x", get_value(xas_doc, "x"))
    y_values = get_value(spectrum_doc, "y", get_value(xas_doc, "y"))

    if x_values is None or y_values is None:
        raise ValueError("missing spectrum x/y arrays")

    x_arr, y_arr = clean_spectrum_arrays(x_values, y_values)
    absorbing_element = get_absorbing_element(xas_doc)
    edge = get_edge(xas_doc)
    return edge_reference_spectrum(x_arr, y_arr, absorbing_element, edge)


def get_absorbing_element(xas_doc):
    spectrum_doc = get_value(xas_doc, "spectrum")
    absorbing_element = get_value(
        xas_doc, "absorbing_element", get_value(spectrum_doc, "absorbing_element")
    )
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
        xas_doc, "absorbing_index", get_value(spectrum_doc, "absorbing_index")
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
    spectrum_doc = get_value(xas_doc, "spectrum")
    structure = get_value(spectrum_doc, "structure", get_value(xas_doc, "structure"))

    if structure is None:
        material_id = str(get_value(xas_doc, "material_id"))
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


def spectrum_source_id(xas_doc):
    spectrum_doc = get_value(xas_doc, "spectrum")
    source_id = (
        get_value(xas_doc, "spectrum_id")
        or get_value(xas_doc, "xas_id")
        or get_value(xas_doc, "material_id")
    )
    if source_id != get_value(xas_doc, "material_id"):
        return f"MP_{source_id}"

    material_id = str(get_value(xas_doc, "material_id"))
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


def assemble_dataset_items(xas_docs, fallback_structures):
    dataset_items = []
    skipped = defaultdict(int)

    for xas_doc in xas_docs:
        material_id = str(get_value(xas_doc, "material_id"))

        try:
            spectrum, e0_val, e0_calc = extract_spectrum(xas_doc)
            absorbing_element = get_absorbing_element(xas_doc)
            absorbing_indices = get_absorbing_indices(xas_doc)
            structure = structure_from_doc(xas_doc, fallback_structures)

            atoms = AseAtomsAdaptor.get_atoms(structure)
            z_abs = tag_absorbers(atoms, absorbing_element, absorbing_indices)

            dataset_items.append(
                {
                    "atoms": atoms,
                    "spectrum": spectrum,
                    "source": spectrum_source_id(xas_doc),
                    "E0": e0_val,
                    "E0_calc": e0_calc,
                    "Z_abs": z_abs,
                }
            )
        except Exception as exc:
            skipped[str(exc)] += 1
            print(f"Skipping {material_id}: {exc}")

    if skipped:
        print("\nSkipped document summary:")
        for reason, count in sorted(skipped.items()):
            print(f"  {count:5d}  {reason}")

    return dataset_items


def main(api_key, output_path, edge="K", spectrum_type="XANES", elements=None,
         chunk_size=1000, db_name="mp_xanes_data.db", max_docs=None):
    if not api_key:
        raise ValueError("Provide an API key with --api_key or MP_API_KEY.")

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
        dataset_items = assemble_dataset_items(xas_docs, fallback_structures)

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
        help="Materials Project API key. Defaults to the MP_API_KEY environment variable.",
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
    )
