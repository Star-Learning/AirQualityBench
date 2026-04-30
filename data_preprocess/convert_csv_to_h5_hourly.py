import os
import pandas as pd
import numpy as np
import h5py
from datetime import datetime, timedelta
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

# ================= Resource Config =================
SOURCE_DIR = '/workspace/xuxing/data/openaq/openaq_daily_2017_2025'
SAVE_DIR = '/workspace/xuxing/data/openaq/openaq_daily_2017_2025_h5_hourly'
# YEARS = [2021]  # Test with one year first to gauge file size.
YEARS = [2018]
PARAMS = ['pm25', 'pm10', 'no2', 'o3', 'so2', 'co']

MAX_WORKERS = 8
# ===============================================

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

def get_global_metadata():
    """Scan all years and build a global unified station index."""
    all_ids = set()
    for year in YEARS:
        year_str = str(year)
        day_dirs = [d for d in os.listdir(SOURCE_DIR) if d.startswith(year_str) and len(d) == 8]
        for day_dir in tqdm(day_dirs, desc=f"Scanning {year}"):
            path = os.path.join(SOURCE_DIR, day_dir)
            if not os.path.isdir(path): continue
            try:
                files = os.listdir(path)
                for f in files:
                    if f.endswith('.csv'):
                        all_ids.add(f.split('-')[1])
            except: continue
    sorted_ids = sorted(list(all_ids))
    return sorted_ids, {s_id: i for i, s_id in enumerate(sorted_ids)}

def process_day_worker(day_str, station_to_idx, param_to_idx):
    """Worker process: parse raw hourly data, no averaging."""
    num_stations = len(station_to_idx)
    num_params = len(param_to_idx)
    # 24 hours x stations x params, keep raw hourly values as-is
    day_data = np.full((24, num_stations, num_params), np.nan, dtype='f4')
    day_mask = np.zeros((24, num_stations, num_params), dtype='b1')

    day_path = os.path.join(SOURCE_DIR, day_str)
    if not os.path.exists(day_path):
        return day_data, day_mask

    csv_files = [f for f in os.listdir(day_path) if f.endswith('.csv')]
    for fname in csv_files:
        try:
            s_id = fname.split('-')[1]
            if s_id not in station_to_idx: continue
            s_idx = station_to_idx[s_id]

            df = pd.read_csv(os.path.join(day_path, fname),
                             usecols=['datetime', 'parameter', 'value'],
                             engine='c')
            df['dt'] = pd.to_datetime(df['datetime'], format='ISO8601', utc=True)
            df['hour'] = df['dt'].dt.hour

            for p_name, p_idx in param_to_idx.items():
                p_df = df[df['parameter'] == p_name]
                if not p_df.empty:
                    # Take each hourly value directly, no averaging
                    for _, row in p_df.iterrows():
                        hr = row['hour']
                        if 0 <= hr < 24:
                            day_data[hr, s_idx, p_idx] = row['value']
                            day_mask[hr, s_idx, p_idx] = 1
        except: continue
    return day_data, day_mask

def create_yearly_h5(year, sorted_ids, station_to_idx):
    param_to_idx = {p: i for i, p in enumerate(PARAMS)}
    num_stations = len(sorted_ids)
    num_params = len(PARAMS)

    start_date = datetime(year, 1, 1)
    end_date = datetime(year, 12, 31)
    date_list = [(start_date + timedelta(days=d)).strftime('%Y%m%d')
                 for d in range((end_date - start_date).days + 1)]

    h5_path = os.path.join(SAVE_DIR, f'openaq_{year}.h5')

    with h5py.File(h5_path, 'w') as f:
        dset_val = f.create_dataset('values', (len(date_list) * 24, num_stations, num_params),
                                    dtype='f4', compression='lzf', chunks=(168, 1, num_params))
        dset_mask = f.create_dataset('masks', (len(date_list) * 24, num_stations, num_params),
                                     dtype='b1', compression='lzf', chunks=(168, 1, num_params))
        f.create_dataset('station_ids', data=np.array(sorted_ids, dtype='S'))
        f.create_dataset('params', data=np.array(PARAMS, dtype='S'))

        print(f"\n[Parallel] Preparing {year} data...")
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
            results = executor.map(process_day_worker,
                                   date_list,
                                   [station_to_idx] * len(date_list),
                                   [param_to_idx] * len(date_list),
                                   chunksize=2)

            for i, (day_v, day_m) in enumerate(tqdm(results, total=len(date_list), desc=f"Writing {year}")):
                h_start = i * 24
                dset_val[h_start:h_start + 24, :, :] = day_v
                dset_mask[h_start:h_start + 24, :, :] = day_m

    # Report file size
    file_size = os.path.getsize(h5_path) / (1024 ** 3)
    print(f"\n[Done] {h5_path}")
    print(f"       File size: {file_size:.2f} GB")

if __name__ == '__main__':
    global_ids, station_to_idx = get_global_metadata()
    print(f"Total stations: {len(global_ids)}")
    for year in YEARS:
        create_yearly_h5(year, global_ids, station_to_idx)
    print("\n[All done]")