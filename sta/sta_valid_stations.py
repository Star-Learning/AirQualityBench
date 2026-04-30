import os
from datetime import datetime, timedelta
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

def count_station_ids_by_filename(start_date_str, end_date_str, base_path='/workspace/xuxing/data/openaq/openaq_daily_2017_2025/'):
    """
    Parse filenames location-{id}-{date}.csv and count station frequency.
    """
    start_date = datetime.strptime(start_date_str, '%Y%m%d')
    end_date = datetime.strptime(end_date_str, '%Y%m%d')
    
    date_list = []
    curr_date = start_date
    while curr_date <= end_date:
        date_list.append(curr_date.strftime('%Y%m%d'))
        curr_date += timedelta(days=1)

    total_days = len(date_list)
    print(f"Extracting station IDs, from {start_date_str} to {end_date_str}...")

    def get_ids_from_folder(date_str):
        folder_path = os.path.join(base_path, date_str)
        ids = []
        if os.path.exists(folder_path):
            files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
            for f in files:
                try:
                    # Filename format: location-979-20251124.csv
                    # split('-') yields ['location', '979', '20251124.csv']
                    station_id = f.split('-')[1]
                    ids.append(station_id)
                except IndexError:
                    # Guard against unexpected filename formats
                    continue
        return ids

    all_station_ids = []
    
    # Use multi-threading to accelerate directory reads
    with ThreadPoolExecutor(max_workers=64) as executor:
        future_to_date = {executor.submit(get_ids_from_folder, d): d for d in date_list}
        
        with tqdm(total=total_days, desc="Parsing filenames", unit="day") as pbar:
            for future in as_completed(future_to_date):
                try:
                    res_ids = future.result()
                    all_station_ids.extend(res_ids)
                except Exception as e:
                    print(f"\nError reading date {future_to_date[future]}: {e}")
                finally:
                    pbar.update(1)

    # Count total days for each ID
    id_counts = Counter(all_station_ids)
    
    print("\n" + "="*60)
    print(f"Summary:")
    print(f"1. Unique station IDs: {len(id_counts)}")
    print(f"2. Total CSV files: {len(all_station_ids)}")
    print("="*60)

    # Show top 10 stations by coverage
    print("\nTop 10 stations by coverage days:")
    print(f"{'Station ID':<15} | {'Days':<10} | {'Coverage':<10}")
    for s_id, count in id_counts.most_common(10):
        coverage = (count / total_days) * 100
        print(f"{s_id:<15} | {count:<10} | {coverage:6.2f}%")
    
    return id_counts

def count_perfect_coverage_stations(start_date_str, end_date_str, base_path='/workspace/xuxing/data/openaq/openaq_daily_2017_2025/'):
    start_date = datetime.strptime(start_date_str, '%Y%m%d')
    end_date = datetime.strptime(end_date_str, '%Y%m%d')
    
    date_list = []
    curr_date = start_date
    while curr_date <= end_date:
        date_list.append(curr_date.strftime('%Y%m%d'))
        curr_date += timedelta(days=1)

    perfect_ids = None  # Set of station IDs present across all days
    
    print(f"Analyzing {len(date_list)} days of data for perfect-coverage stations...")

    for date_str in tqdm(date_list, desc="Computing intersection"):
        folder_path = os.path.join(base_path, date_str)
        current_day_ids = set()
        
        if os.path.exists(folder_path):
            # Extract all station IDs present on this day
            files = [f for f in os.listdir(folder_path) if f.endswith('.csv')]
            for f in files:
                try:
                    # Format: location-{id}-{date}.csv
                    s_id = f.split('-')[1]
                    current_day_ids.add(s_id)
                except:
                    continue
        
        # Logic: initialize set on day 1, then intersect with each subsequent day
        if perfect_ids is None:
            perfect_ids = current_day_ids
        else:
            perfect_ids &= current_day_ids  # Key optimization: keep only IDs present today
            
        # Early exit if intersection is already empty
        if perfect_ids is not None and len(perfect_ids) == 0:
            break

    total_count = len(perfect_ids) if perfect_ids else 0
    print(f"\n" + "="*40)
    print(f"Results:")
    print(f"From {start_date_str} to {end_date_str}")
    print(f"Stations with data on every single day: {total_count}")
    print("="*40)

    if total_count > 0:
        print(f"Sample perfect-coverage station IDs: {list(perfect_ids)[:5]}")
    
    return perfect_ids


# Example usage
# id_stats = count_station_ids_by_filename('20200101', '20251231')
perfect_stations = count_perfect_coverage_stations('20250101', '20250630')
perfect_stations = count_perfect_coverage_stations('20250701', '20251231')