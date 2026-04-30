import h5py
import numpy as np
import os

h5_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'aq_compact_2021.h5')

with h5py.File(h5_path, 'r') as f:
    params = [p.decode() for p in f['params'][:]]
    print(f"Pollutant channels: {params}")

    search_range = min(2000, f['masks'].shape[1])
    masks = f['masks'][:, :search_range, 0]
    valid_counts = np.sum(masks, axis=0)

    best_idx = np.argmax(valid_counts)

    print(f"\nAmong first {search_range} stations:")
    if valid_counts[best_idx] > 0:
        station_ids = f['station_ids'][:]
        real_id = station_ids[best_idx].decode()
        print(f"Best station index: {best_idx} (ID: {real_id})")
        print(f"Valid hours in 2021: {valid_counts[best_idx]} / 8760")
    else:
        print(f"No valid data found in first {search_range} stations.")
        print(f"Try: np.sum(f['masks'][:, :, 0]) for all stations.")

    if valid_counts[best_idx] > 0:
        sample_values = f['values'][:, best_idx, 0]
        non_nan_vals = sample_values[~np.isnan(sample_values)]
        print(f"First 5 valid observations: {non_nan_vals[:5]}")