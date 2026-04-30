import torch
import torch.optim as optim
import os
import pandas as pd
import glob
from datetime import datetime
from tqdm import tqdm
from metrics import MaskedMetrics

class Trainer:
    def __init__(self, model, scaler_dict, args, device):
        self.model = model.to(device)
        self.device = device
        self.args = args
        self.optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, 'min', patience=5, factor=0.5)
        self.metrics_tool = MaskedMetrics(scaler_dict, device)

        if hasattr(args, 'resume_dir') and args.resume_dir:
            self.exp_dir = args.resume_dir
        else:
            timestamp = datetime.now().strftime("%m%d_%H%M")
            folder_name = f"{args.model}_in{args.w_in}_out{args.w_out}_step{args.step}_{timestamp}"
            self.exp_dir = os.path.join(args.output_dir, folder_name)

        os.makedirs(self.exp_dir, exist_ok=True)
        self.log_path = os.path.join(self.exp_dir, "results.csv")
        self.epoch_logs = []
        self.best_model_path = None
        self.best_val_mae = float('inf')

    def try_resume_from_dir(self):
        model_files = glob.glob(os.path.join(self.exp_dir, "best_epoch*.pth"))

        if not model_files:
            print("No checkpoint found, starting from Epoch 1.")
            return 1

        latest_model = max(model_files, key=lambda x: int(x.split('epoch')[1].split('_')[0]))
        filename = os.path.basename(latest_model)

        start_epoch = int(filename.split('epoch')[1].split('_')[0])
        last_mae = float(filename.split('mae')[1].replace('.pth', ''))

        print(f"Resuming from checkpoint: {filename} (epoch {start_epoch})")

        state_dict = torch.load(latest_model, map_location='cpu')
        self.model.load_state_dict(state_dict)

        del state_dict
        torch.cuda.empty_cache()

        self.best_model_path = latest_model
        self.best_val_mae = last_mae

        if os.path.exists(self.log_path):
            try:
                old_df = pd.read_csv(self.log_path)
                old_df = old_df[old_df['Epoch'] <= start_epoch]
                self.epoch_logs = old_df.to_dict('records')
                print(f"History log restored up to epoch {start_epoch}.")
            except Exception as e:
                print(f"Failed to restore history log: {e}")
                self.epoch_logs = []

        return start_epoch + 1

    def train_one_epoch(self, loader, epoch):
        self.model.train()
        total_loss = 0
        pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [Train]", leave=False)
        for x, y, mask in pbar:
            x, y, mask = x.to(self.device), y.to(self.device), mask.to(self.device)
            self.optimizer.zero_grad()
            output = self.model(x)
            loss = self.metrics_tool._masked_mae(output, y, mask)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
        return total_loss / len(loader)

    @torch.no_grad()
    def eval_one_epoch(self, loader, mode="Val"):
        self.model.eval()
        batch_results = []
        pbar = tqdm(loader, desc=f"      [{mode}]", leave=False)
        for x, y, mask in pbar:
            x, y, mask = x.to(self.device), y.to(self.device), mask.to(self.device)
            output = self.model(x)
            batch_m = self.metrics_tool.compute_all(output, y, mask)
            batch_results.append(batch_m)
            pbar.set_postfix(MAE=f"{batch_m['Global_MAE']:.2f}")
        return pd.DataFrame(batch_results).mean().to_dict()

    def fit(self, train_loader, val_loader, test_loader):
        start_epoch = self.try_resume_from_dir()

        print(f"Experiment started | dir: {self.exp_dir}")

        for epoch in range(start_epoch, self.args.epochs + 1):
            train_loss = self.train_one_epoch(train_loader, epoch)
            val_m = self.eval_one_epoch(val_loader, mode="Val")
            test_m = self.eval_one_epoch(test_loader, mode="Test")

            log_entry = {"Epoch": epoch, "Train_Loss": train_loss, "LR": self.optimizer.param_groups[0]['lr']}
            log_entry.update({f"Val_{k}": v for k, v in val_m.items()})
            log_entry.update({f"Test_{k}": v for k, v in test_m.items()})
            self.epoch_logs.append(log_entry)
            pd.DataFrame(self.epoch_logs).to_csv(self.log_path, index=False)

            print(f"Epoch {epoch:03d} | Loss: {train_loss:.4f} | Val MAE: {val_m['Global_MAE']:.2f} | Test MAE: {test_m['Global_MAE']:.2f}")

            if val_m['Global_MAE'] < self.best_val_mae:
                self.best_val_mae = val_m['Global_MAE']
                self.save_best_model(epoch, self.best_val_mae)

            self.scheduler.step(val_m['Global_MAE'])

    def save_best_model(self, epoch, mae):
        new_name = f"best_epoch{epoch}_mae{mae:.4f}.pth"
        new_path = os.path.join(self.exp_dir, new_name)
        if self.best_model_path and os.path.exists(self.best_model_path):
            try: os.remove(self.best_model_path)
            except: pass
        torch.save(self.model.state_dict(), new_path)
        self.best_model_path = new_path
        print(f"Best model saved: {new_name}")