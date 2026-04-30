import torch
import numpy as np

class MaskedMetrics:
    def __init__(self, scaler_dict, device):
        self.mean = torch.tensor(scaler_dict['mean']).view(1, 1, 1, -1).to(device)
        self.std = torch.tensor(scaler_dict['std']).view(1, 1, 1, -1).to(device)
        self.params = ['pm25', 'pm10', 'no2', 'o3', 'so2', 'co']

    def inverse_transform(self, preds):
        return preds * (self.std + 1e-5) + self.mean

    def compute_all(self, preds, labels, mask):
        preds_real = self.inverse_transform(preds)
        labels_real = self.inverse_transform(labels)

        results = {}
        results['Global_MAE'] = self._masked_mae(preds_real, labels_real, mask).item()
        results['Global_MSE'] = self._masked_mse(preds_real, labels_real, mask).item()
        results['Global_RMSE'] = self._masked_rmse(preds_real, labels_real, mask).item()
        results['Global_MAPE'] = self._masked_mape(preds_real, labels_real, mask).item()

        for i, name in enumerate(self.params):
            p_preds, p_labels, p_mask = preds_real[..., i], labels_real[..., i], mask[..., i]
            results[f'{name}_MAE'] = self._masked_mae(p_preds, p_labels, p_mask).item()
            results[f'{name}_MSE'] = self._masked_mse(p_preds, p_labels, p_mask).item()
            results[f'{name}_RMSE'] = self._masked_rmse(p_preds, p_labels, p_mask).item()
            results[f'{name}_MAPE'] = self._masked_mape(p_preds, p_labels, p_mask).item()

        return results

    def _masked_mae(self, preds, labels, mask):
        loss = torch.abs(preds - labels) * mask
        return torch.sum(loss) / (torch.sum(mask) + 1e-5)

    def _masked_mse(self, preds, labels, mask):
        loss = ((preds - labels) ** 2) * mask
        return torch.sum(loss) / (torch.sum(mask) + 1e-5)

    def _masked_rmse(self, preds, labels, mask):
        return torch.sqrt(self._masked_mse(preds, labels, mask))

    def _masked_mape(self, preds, labels, mask, eps=0.1):
        loss = (torch.abs(preds - labels) / (torch.abs(labels) + eps)) * mask
        return torch.sum(loss) / (torch.sum(mask) + 1e-5)