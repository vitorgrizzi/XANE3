import torch
import numpy as np
import sys

file_path = sys.argv[1] if len(sys.argv) > 1 else 'data_rmax5.0_e150.pt'

# Load correctly
data_obj = torch.load(file_path, weights_only=False, map_location='cpu')

# Find the data (usually first item in a tuple)
data = data_obj[0] if isinstance(data_obj, (tuple, list)) else data_obj

# Extract E0 (trying both dict and attribute access)
e0_array = data['E0'] if isinstance(data, dict) else data.E0
if hasattr(e0_array, 'numpy'):
    e0_array = e0_array.view(-1).numpy()

# Get unique values and their counts
unique, counts = np.unique(e0_array, return_counts=True)

print(f"Total count: {len(e0_array)}")
print("\n--- Frequency count of E0 values ---")
print(f"{'E0 Value':>12} | {'Count':>10}")
print("-" * 25)

# Sort by value
for val, count in zip(unique, counts):
    print(f"{val:12.4f} | {count:10d}")
