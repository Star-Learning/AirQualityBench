import argparse
import torch
import pandas as pd
import os
import sys

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from dataset.global_aq_dataset import GlobalAQDataset
from models.stgcn import STGCN
from models.dcrnn import DCRNN
from models.gwn import GraphWaveNet
from models.agcrn import AGCRN
from models.pdformer import PDFormer
from models.astgcn import ASTGCN
from models.sttn import STTN
from models.dstagnn import DSTAGNN
from models.d2stgnn import D2STGNN
from models.mage import MAGE
from models.bist import BiST
from models.igstgnn import IGSTGNN
from trainer import Trainer

def main(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    df_scaler = pd.read_csv(args.scaler_path)
    scaler_dict = {'mean': df_scaler['mean'].tolist(), 'std': df_scaler['std'].tolist()}

    train_set = GlobalAQDataset(args.data_dir, [2021, 2022, 2023], scaler_dict, args.adj_path, args.w_in, args.w_out, step=args.step)
    val_set = GlobalAQDataset(args.data_dir, [2024], scaler_dict, args.adj_path, args.w_in, args.w_out, step=args.step)
    test_set = GlobalAQDataset(args.data_dir, [2025], scaler_dict, args.adj_path, args.w_in, args.w_out, step=args.step)

    train_loader = torch.utils.data.DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(val_set, batch_size=args.batch_size, shuffle=False)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=args.batch_size, shuffle=False)

    if args.model == 'stgcn':
        model = STGCN(num_nodes=3720, in_dim=6, out_dim=6,
                    seq_in=args.w_in, seq_out=args.w_out,
                    adj_mx=train_set.get_adj())
    elif args.model == 'dcrnn':
        model = DCRNN(num_nodes=3720, in_dim=6, out_dim=6,
                    seq_in=args.w_in, seq_out=args.w_out,
                    adj_mx=train_set.get_adj(),
                    hidden_dim=32, k=2)
    elif args.model == 'gwn':
        adj_mx = train_set.get_adj()
        supports = [adj_mx]

        model = GraphWaveNet(
            num_nodes=3720,
            in_dim=6,
            out_dim=6,
            seq_in=args.w_in,
            seq_out=args.w_out,
            adj_mx=adj_mx,
            supports=supports,
            apt_dim=10,
            nhid=32
        )
    elif args.model == 'agcrn':
        model = AGCRN(
            num_nodes=3720,
            in_dim=6,
            out_dim=6,
            seq_in=args.w_in,
            seq_out=args.w_out,
            adj_mx_unused=None,
            hidden_dim=32,
            embedding_dim=10
        )
    elif args.model == 'pdformer':
        model = PDFormer(
            num_nodes=3720,
            in_dim=6,
            out_dim=6,
            seq_in=args.w_in,
            seq_out=args.w_out,
            adj_mx=train_set.get_adj(),
            embed_dim=32,
            n_blocks=2,
            n_heads=4,
            p_dropout=0.1
        )
    elif args.model == 'astgcn':
        model = ASTGCN(
            num_nodes=3720,
            in_dim=6,
            out_dim=6,
            seq_in=args.w_in,
            seq_out=args.w_out,
            adj_mx=train_set.get_adj(),
            hidden_dim=64,
            K=3
        )
    elif args.model == 'sttn':
        model = STTN(
            num_nodes=3720,
            in_dim=6,
            out_dim=6,
            seq_in=args.w_in,
            seq_out=args.w_out,
            adj_mx=train_set.get_adj(),
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            d_ff=256,
            dropout=0.1
        )
    elif args.model == 'dstagnn':
        model = DSTAGNN(
            num_nodes=3720,
            in_dim=6,
            out_dim=6,
            seq_in=args.w_in,
            seq_out=args.w_out,
            adj_mx=train_set.get_adj(),
            hidden_dim=64
        )
    elif args.model == 'd2stgnn':
        model = D2STGNN(
            num_nodes=3720,
            in_dim=6,
            out_dim=6,
            seq_in=args.w_in,
            seq_out=args.w_out,
            adj_mx=train_set.get_adj(),
            hidden_dim=64,
            embedding_dim=10,
            num_layers=2
        )
    elif args.model == 'mage':
        model = MAGE(
            num_nodes=3720,
            in_dim=6,
            out_dim=6,
            seq_in=args.w_in,
            seq_out=args.w_out,
            adj_mx=train_set.get_adj(),
            hidden_dim=64,
            num_heads=4,
        )
    elif args.model == 'bist':
        model = BiST(
            num_nodes=3720,
            in_dim=6,
            out_dim=6,
            seq_in=args.w_in,
            seq_out=args.w_out,
            adj_mx=train_set.get_adj(),
            hidden_dim=64,
            kernel_size=25
        )
    elif args.model == 'igstgnn':
        model_args = {
            'num_hidden': 64,
            'node_hidden': 16,
            'layer': 2,
            'k_s': 2,
            'k_t': 3,
            'num_desc': 100,
            'num_types': 10
        }
        model = IGSTGNN(
            num_nodes=3720,
            in_dim=6,
            out_dim=6,
            seq_in=args.w_in,
            seq_out=args.w_out,
            adj_mx=train_set.get_adj(),
            model_args=model_args
        )

    trainer = Trainer(model, scaler_dict, args, device)
    trainer.fit(train_loader, val_loader, test_loader)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='./outputs')
    parser.add_argument('--data_dir', type=str, default='./data')
    parser.add_argument('--scaler_path', type=str, default='./data/scaler.csv')
    parser.add_argument('--adj_path', type=str, default='./data/adj_mx_10.pkl')
    parser.add_argument('--model', type=str, default='stgcn',
                        choices=['stgcn', 'dcrnn', 'gwn', 'agcrn', 'pdformer',
                                 'astgcn', 'sttn', 'dstagnn', 'd2stgnn', 'mage', 'bist', 'igstgnn'])
    parser.add_argument('--step', type=int, default=1)
    parser.add_argument('--w_in', type=int, default=24)
    parser.add_argument('--w_out', type=int, default=24)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--weight_decay', type=float, default=1e-5)
    parser.add_argument('--resume_dir', type=str, default='', help='checkpoint resume directory')

    main(parser.parse_args())