import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
import os
import pickle

class GlobalAQDataset(Dataset):
    def __init__(self, data_dir, years, scaler_dict, adj_path, window_in=24, window_out=24, step=1):
        self.window_in = window_in
        self.window_out = window_out
        self.step = step

        if not os.path.exists(adj_path):
            raise FileNotFoundError(f"Adjacency matrix not found: {adj_path}")

        with open(adj_path, 'rb') as f:
            adj_data = pickle.load(f)

        self.adj_mx = torch.from_numpy(adj_data['adj_mx']).float()
        self.station_ids = adj_data['sensor_ids']

        self.mean = torch.tensor(scaler_dict['mean']).view(1, 1, -1).float()
        self.std = torch.tensor(scaler_dict['std']).view(1, 1, -1).float()

        all_v, all_m = [], []
        for year in years:
            file_path = os.path.join(data_dir, f'aq_compact_{year}.h5')
            if not os.path.exists(file_path):
                print(f"Skipping missing file: {file_path}")
                continue

            with h5py.File(file_path, 'r') as f:
                all_v.append(f['values'][:])
                all_m.append(f['masks'][:])

        if not all_v:
            raise ValueError("No valid data loaded. Check years or data path.")

        raw_values = np.concatenate(all_v, axis=0)
        raw_masks = np.concatenate(all_m, axis=0)

        self.values = torch.from_numpy(raw_values).float()
        self.masks = torch.from_numpy(raw_masks).bool()

        self.values = (self.values - self.mean) / (self.std + 1e-5)
        self.values[~self.masks] = 0.0

        print(f"Dataset ready | stations: {len(self.station_ids)} | samples: {self.__len__()}")

    def get_adj(self):
        return self.adj_mx

    def __len__(self):
        total_window = self.window_in + self.window_out
        return (self.values.shape[0] - total_window) // self.step + 1

    def __getitem__(self, idx):
        start_idx = idx * self.step
        x_end = start_idx + self.window_in
        y_end = x_end + self.window_out

        x = self.values[start_idx:x_end, :, :]
        y = self.values[x_end:y_end, :, :]
        m = self.masks[x_end:y_end, :, :]

        return x, y, m