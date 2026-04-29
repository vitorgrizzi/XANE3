import argparse
import os
import numpy as np
import matplotlib.pyplot as plt
from ase.db import connect

def inspect_and_plot(db_path, index=0):
    if not os.path.exists(db_path):
        print(f"Error: Database file not found at {db_path}")
        return

    with connect(db_path) as db:
        total_rows = len(db)
        print(f"Database contains {total_rows} entries.")
        
        if total_rows == 0:
            print("Database is empty!")
            return
            
        # Support 0-based indexing
        if index < 0 or index >= total_rows:
            print(f"Error: Index {index} is out of bounds. Must be between 0 and {total_rows - 1}")
            return
            
        # Fetch the specific row
        row = list(db.select(limit=1, offset=index))[0]
        
        atoms = row.toatoms()
        data = row.data
        kv_pairs = row.key_value_pairs
        
        print("\n" + "="*50)
        print(f"--- Structure Index: {index} (ASE DB ID: {row.id}) ---")
        print(f"Formula:     {atoms.get_chemical_formula()}")
        print(f"Source:      {kv_pairs.get('source', 'N/A')}")
        print(f"Absorber Z:  {kv_pairs.get('absorber_z', 'N/A')}")
        
        e0 = kv_pairs.get('E0')
        if isinstance(e0, (float, int)):
            print(f"E0:          {e0:.4f} eV")
        else:
            print(f"E0:          {e0}")

        e0_calc = kv_pairs.get('E0_calc')
        if isinstance(e0_calc, (float, int)):
            print(f"E0_calc:     {e0_calc:.4f} eV")
            if isinstance(e0, (float, int)):
                print(f"E0 delta:    {e0_calc - e0:+.4f} eV")
            
        print(f"Total Atoms: {len(atoms)}")
        
        tags = atoms.get_tags()
        absorber_indices = [i for i, tag in enumerate(tags) if tag == 1]
        print(f"Absorber IDs (tag==1): {absorber_indices}")
        
        if 'xanes' not in data:
            print("Warning: No 'xanes' spectrum found in the data dictionary!")
            return
            
        spectrum = data['xanes']
        energies = spectrum[:, 0]
        print(f"Spectrum shape: {spectrum.shape}")
        print(f"Energy range:   {np.nanmin(energies):.1f} to {np.nanmax(energies):.1f} eV")
        print("="*50 + "\n")
        
        # Plotting
        intensities = spectrum[:, 1]
        
        # Detect if energies are relative (near 0) while E0 is absolute (e.g. > 100)
        # If so, shift the energies for the plot so they align with the absolute E0 line.
        is_relative = (np.nanmax(energies) < 200) and (isinstance(e0, (float, int)) and e0 > 200)
        plot_energies = energies + e0 if is_relative else energies
        
        plt.figure(figsize=(8, 5))
        plt.plot(plot_energies, intensities, '-', color='#1f77b4', label='XANES Spectrum', linewidth=2)
        
        # Mark E0 if available
        if isinstance(e0, (float, int)):
            plt.axvline(x=e0, color='r', linestyle='--', label=f"E0 tab. ({e0:.1f} eV)")
        if isinstance(e0_calc, (float, int)):
            plt.axvline(
                x=e0_calc,
                color='darkgreen',
                linestyle=':',
                label=f"E0 calc. ({e0_calc:.1f} eV)",
            )
            
        plt.title(f"XANES Spectrum: {atoms.get_chemical_formula()} ({kv_pairs.get('source', 'Unknown')})")
        plt.xlabel("Energy (eV)")
        plt.ylabel("Normalized Absorption (u)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        # Save the plot
        # plot_path = f"spectrum_plot_idx{index}.png"
        # plt.savefig(plot_path, dpi=300)
        # print(f"Saved plot to: {os.path.abspath(plot_path)}")
        
        # Show interactive window (will block until closed)
        try:
            plt.show()
        except Exception as e:
            print(f"Could not open interactive plot window: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a specific entry in an ASE database and plot its spectrum.")
    parser.add_argument("--db", type=str, default=r"C:\Users\Vitor\Downloads\mp_xanes_data.db", help="Path to the ase.db file")
    parser.add_argument("--index", type=int, default=0, help="0-based index of the structure to inspect")
    
    args = parser.parse_args()
    inspect_and_plot(args.db, args.index)
