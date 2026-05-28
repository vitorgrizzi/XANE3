import os
import numpy as np
from ase import Atoms
from ase.db import connect
import argparse

from src.data.core_levels import CORE_LEVEL_TO_ID, canonical_core_level_label


def require_core_level(value):
    label = canonical_core_level_label(value)
    if label not in CORE_LEVEL_TO_ID:
        raise ValueError(
            "core level must be one of "
            f"{sorted(CORE_LEVEL_TO_ID)}, got {value!r}"
        )
    return label


def parse_fdmnes_input(filepath):
    """
    Parses the fdmnes_in.txt file to extract structural data and absorber info.
    
    Returns:
        tuple: (Z_absorber, absorber_index, cell_params, atom_data)
    """
    z_absorber = None
    absorber_idx = None
    cell_params = [] # Stores [a, b, c] and [alpha, beta, gamma]
    atom_data = []   # Stores (Z, x, y, z) tuples
    
    reading_crystal = False
    reading_atoms = False
    
    with open(filepath, 'r') as f:
        lines = f.readlines()
        
    for i, line in enumerate(lines):
        clean_line = line.strip()
        parts = clean_line.split()
        
        if not parts:
            continue
            
        # 1. Extract Z_absorber
        if parts[0] == 'Z_absorber':
            # Usually the value is on the next line
            if i + 1 < len(lines):
                try:
                    z_absorber = int(lines[i+1].strip().split()[0])
                except ValueError:
                    pass

        # 2. Extract Absorber Index
        if parts[0] == 'Absorber':
            # Value can be on same line "Absorber 4" or next line
            if len(parts) > 1:
                try:
                    absorber_idx = int(parts[1]) - 1
                except ValueError:
                    pass
            elif i + 1 < len(lines):
                try:
                    absorber_idx = int(lines[i+1].strip().split()[0]) - 1
                except ValueError:
                    pass

        # 3. Detect Crystal Block
        if parts[0] == 'Crystal':
            reading_crystal = True
            reading_atoms = False # Atoms start after cell dims
            continue

        # 4. Parse Crystal/Atom Data
        if reading_crystal:
            # We expect numeric data. If we hit a keyword, stop.
            try:
                # Try converting the line to floats
                nums = [float(x) for x in parts]
                
                # First two lines after Crystal are cell params
                if len(cell_params) < 2:
                    if len(nums) == 6:
                        cell_params.append(nums[:3])
                        cell_params.append(nums[3:])
                    else:
                        cell_params.append(nums)
                    if len(cell_params) == 2:
                        reading_atoms = True # Next lines should be atoms
                elif reading_atoms:
                    # Expecting [Z, x, y, z]
                    if len(nums) >= 4:
                        atom_data.append(nums[:4])
            except ValueError:
                # We likely hit the next keyword (e.g., "Convolution", "Green"), end of crystal block
                reading_crystal = False
                reading_atoms = False
    
    

    # When no `absorber` is specified, all atoms with `Z_absorber` are absorbers
    Z_numbers = np.array(atom_data, dtype=int)[:, 0]
    if absorber_idx is None:
        absorber_idx = [i for i, Z in enumerate(Z_numbers) if Z == z_absorber]
    else:
        # `absorber` overrides `Z_absorber` in case both clash 
        # Use np.atleast_1d to handle both scalar and array-like indices
        z_absorber = np.atleast_1d(Z_numbers[absorber_idx])[0]
        # assuming that if `absorber` has multiple values, they all correspond to the same element

    return z_absorber, absorber_idx, cell_params, atom_data

def save_to_database(dataset, db_path, core_level):
    core_level = require_core_level(core_level)
    # Connect to database (creates it if it doesn't exist)
    with connect(os.path.join(db_path, 'xanes_data_test.db'), append=False) as db: # append=False ensures we start fresh if the file exists
        
        for atoms in dataset:
            # Although ASE DB can store 'info' dicts automatically, we store in `data`
            # parameter that is designed for array-like objects. 
            spectrum = atoms.info.pop('FDMNES-xanes', None)
            source = atoms.info.pop('source_dir', 'unknown')
            e0_val = atoms.info.pop('E0', 0)
            Z_abs = int(atoms.get_atomic_numbers()[atoms.get_tags() == 1][0])       

            # key_value_pairs: Searchable metadata (values must be scalars or strings)
            # data: Heavy arrays (Spectra, Forces), stored as binary
            db.write(atoms, 
                     data={'xanes': spectrum}, 
                     key_value_pairs={'source': source, 
                                      'absorber_z': Z_abs,
                                      'core_level': core_level,
                                      'edge': core_level,
                                      'n_atoms': len(atoms),
                                      'E0': e0_val,
                                      'energy_origin_abs': e0_val})
            
    print(f"Saved {len(dataset)} structures to SQLite database: {os.path.join(db_path, 'xanes_data_test.db')}")

def process_directory_tree(root_dir, db_save_dir='.', core_level=None):
    """
    Recursively searches directories for FDMNES data and compiles an ASE trajectory.
    """
    core_level = require_core_level(core_level)
    dataset = []
    
    # Recursively traversing root_dir tree
    for root, dirs, files in os.walk(root_dir):
        
        # 1. Check for basic files
        conv_file = None
        stdout_file = None
        for file in files:
            if file.endswith('conv.txt'):
                conv_file = file
            elif file.endswith('stdout.txt'):
                stdout_file = file
        
        # If no spectrum found, skip this folder
        if conv_file is None:
            continue
            
        if stdout_file is None:
            print(f"Skipping {root}: No stdout.txt file found.")
            continue
            
        # 2. Check for input file
        input_file_name = 'fdmnes_in.txt' # Adjust if filename varies
        if input_file_name not in files:
            continue
            
        # Paths
        conv_path = os.path.join(root, conv_file)
        stdout_path = os.path.join(root, stdout_file)
        input_path = os.path.join(root, input_file_name)
        
        try:
            # --- Extract E_edge from stdout.txt ---
            e_edges = set()
            with open(stdout_path, 'r') as f:
                for line in f:
                    if 'E_edge' in line and '=' in line and 'eV' in line:
                        try:
                            val_str = line.split('=')[1].split('eV')[0].strip()
                            e_edges.add(float(val_str))
                        except Exception:
                            pass
            
            if len(e_edges) == 0:
                print(f"Skipping {root}: No E_edge found in {stdout_file}.")
                continue
            elif len(e_edges) > 1:
                print(f"Skipping {root}: Conflicting E_edge values found in {stdout_file}: {e_edges}")
                continue
                
            e0_val = e_edges.pop()

            # --- Extract Spectrum ---
            # Load raw (N, 2) data. Comments usually start with ! or #, adjust if needed.
            spectrum = np.loadtxt(conv_path, skiprows=1)
            
            # --- Extract Structure ---
            z_abs, abs_idx, cell_data, atoms_list = parse_fdmnes_input(input_path)
            
            if not atoms_list or abs_idx is None:
                print(f"Skipping {root}: Incomplete structure data.")
                continue

            # Convert to numpy arrays
            cell_lengths = cell_data[0] # a, b, c
            cell_angles = cell_data[1]  # alpha (b,c), beta (a,c), gamma (a,b)
            full_cell_par = cell_lengths + cell_angles

            atom_arr = np.array(atoms_list)
            atomic_numbers = atom_arr[:, 0].astype(int)
            scaled_positions = atom_arr[:, 1:4] # Fractional coordinates

            # Create ASE Atoms Object            
            atoms = Atoms(
                numbers=atomic_numbers,
                scaled_positions=scaled_positions,
                cell=full_cell_par,
                pbc=True
            )
            
            # Tagging absorber atom
            tags = np.zeros(len(atoms), dtype=int)
            tags[abs_idx] = 1
            atoms.set_tags(tags)
            if not any(tags):
                print(f"Skipping {root}: No matching Z_absorber.")
                continue

            # Storing data
            atoms.info['FDMNES-xanes'] = spectrum
            atoms.info['E0'] = e0_val
            
            # Use directory name as an ID/Name
            atoms.info['source_dir'] = root
            
            dataset.append(atoms)
            print(f"Processed: {root}")

        except Exception as e:
            print(f"Error processing {root}: {e}")

    # Save Dataset to SQLite database
    if dataset:
        save_to_database(dataset, db_save_dir, core_level)
    else:
        print("\nNo valid data found.")

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Create XANES dataset from FDMNES calculations.")
    
    parser.add_argument("--data_path", type=str, default="/lcrc/project/Bio_catalysis/lpretzie/fm_catal/convRuns", help="Root directory for FDMNES calculations.")
    parser.add_argument("--output_path", type=str, default="/lcrc/globalscratch/vferreiragrizzi/gnn_xanes", help="Path to save database.")
    parser.add_argument("--edge", required=True, help="Spectroscopic core level for every spectrum, e.g. K, L2, or L3.")
    args = parser.parse_args()
    
    process_directory_tree(args.data_path, args.output_path, args.edge)
