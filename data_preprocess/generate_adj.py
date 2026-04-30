import pandas as pd
import numpy as np
import os
import pickle
from sklearn.neighbors import BallTree

def generate_spatial_adj_matrix(metadata_path, save_path, k=10, sigma_multiplier=1.0):
    """Compute KNN adjacency matrix based on lat/lon and save as pkl."""

    df = pd.read_csv(metadata_path)
    station_ids = df['station_id'].astype(str).tolist()
    num_nodes = len(df)

    coords = np.radians(df[['lat', 'lon']].values)

    print(f"Building spatial index for {num_nodes} stations...")
    tree = BallTree(coords, metric='haversine')
    dist, ind = tree.query(coords, k=k+1)
    dist = dist * 6371.0

    sigma = np.mean(dist) * sigma_multiplier

    adj_mx = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    id_to_ind = {s_id: i for i, s_id in enumerate(station_ids)}

    print(f"Computing Gaussian weights (sigma={sigma:.2f})...")
    for i in range(num_nodes):
        for j_idx in range(1, k+1):
            neighbor_idx = ind[i, j_idx]
            distance = dist[i, j_idx]
            weight = np.exp(- (distance**2) / (sigma**2))
            adj_mx[i, neighbor_idx] = weight

    data = {
        'sensor_ids': station_ids,
        'id_to_ind': id_to_ind,
        'adj_mx': adj_mx
    }

    with open(save_path, 'wb') as f:
        pickle.dump(data, f)

    print(f"Adjacency matrix saved to: {save_path}")
    print(f"Matrix shape: {adj_mx.shape}, nonzero elements: {np.count_nonzero(adj_mx)}")
    return adj_mx

if __name__ == '__main__':
    k = 10
    base_dir = os.path.dirname(os.path.dirname(__file__))
    METADATA_CSV = os.path.join(base_dir, 'data', 'selected_nodes_metadata.csv')
    ADJ_PKL = os.path.join(base_dir, 'data', f'adj_mx_{k}.pkl')
    adj_matrix = generate_spatial_adj_matrix(METADATA_CSV, ADJ_PKL, k=k)