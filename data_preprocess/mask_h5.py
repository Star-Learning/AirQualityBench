import h5py
import numpy as np
import os
from tqdm import tqdm

def update_masks_with_physics(data_dir, years=[2021, 2022, 2023, 2024, 2025]):
    limits = {
        'pm25': 1500, 'pm10': 2000, 'no2': 500,
        'o3': 500, 'so2': 500, 'co': 50000
    }
    params = ['pm25', 'pm10', 'no2', 'o3', 'so2', 'co']

    for year in years:
        file_path = os.path.join(data_dir, f'aq_compact_{year}.h5')
        if not os.path.exists(file_path):
            continue

        print(f"Updating masks with physics constraints for year {year}...")
        with h5py.File(file_path, 'r+') as f:
            values = f['values'][:]
            masks = f['masks'][:]

            for i, p_name in enumerate(params):
                val_c = values[:, :, i]
                limit = limits[p_name]
                invalid_condition = (val_c < 0) | (val_c > limit) | np.isnan(val_c)
                masks[:, :, i] = masks[:, :, i] & (~invalid_condition)

            del f['masks']
            f.create_dataset('masks', data=masks, dtype='b1', compression='lzf')

    print("All masks updated with physics constraints.")

if __name__ == '__main__':
    DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    update_masks_with_physics(DATA_DIR)