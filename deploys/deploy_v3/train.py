import argparse
import json
import logging
import os
from pathlib import Path

import torch

from dataset import NUM_TIME_BUCKETS, get_pcvr_data
from model import ESMM_DIN_DCN_V3
from trainer import ESMMTrainer
from utils import EarlyStopping, create_logger, set_seed


def build_feature_specs(schema, per_position_vocab_sizes):
    specs = []
    for fid, offset, length in schema.entries:
        vocab_size = max(per_position_vocab_sizes[offset:offset + length])
        specs.append((vocab_size, offset, length))
    return specs


def parse_args():
    parser = argparse.ArgumentParser(description='Deploy V3 ESMM+DIN+DCN training')
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--schema_path', type=str, default=None)
    parser.add_argument('--ckpt_dir', type=str, default=None)
    parser.add_argument('--log_dir', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--num_epochs', type=int, default=999)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--buffer_batches', type=int, default=10)
    parser.add_argument('--train_ratio', type=float, default=1.0)
    parser.add_argument('--valid_ratio', type=float, default=0.08)
    parser.add_argument('--seq_max_lens', type=str, default='seq_a:128,seq_b:128,seq_c:256,seq_d:256')
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--emb_dim', type=int, default=24)
    parser.add_argument('--num_cross_layers', type=int, default=3)
    parser.add_argument('--dropout_rate', type=float, default=0.1)
    parser.add_argument('--hash_threshold', type=int, default=1000000)
    parser.add_argument('--hash_bucket_size', type=int, default=200000)
    parser.add_argument('--sparse_lr', type=float, default=0.03)
    parser.add_argument('--sparse_weight_decay', type=float, default=0.0)
    parser.add_argument('--cvr_loss_weight', type=float, default=1.0)
    parser.add_argument('--ctcvr_loss_weight', type=float, default=1.5)
    parser.add_argument('--max_pos_weight', type=float, default=20.0)
    parser.add_argument('--use_amp', action='store_true', default=False)
    parser.add_argument('--gradient_accumulation_steps', type=int, default=2)
    default_groups = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ns_groups.json')
    parser.add_argument('--ns_groups_json', type=str, default=default_groups)
    args = parser.parse_args()
    args.data_dir = os.environ.get('TRAIN_DATA_PATH', args.data_dir)
    args.ckpt_dir = os.environ.get('TRAIN_CKPT_PATH', args.ckpt_dir)
    args.log_dir = os.environ.get('TRAIN_LOG_PATH', args.log_dir)
    args.tf_events_dir = os.environ.get('TRAIN_TF_EVENTS_PATH')
    return args


def parse_seq_lens(seq_max_lens: str):
    result = {}
    if seq_max_lens:
        for pair in seq_max_lens.split(','):
            key, value = pair.split(':')
            result[key.strip()] = int(value.strip())
    return result


def main():
    args = parse_args()
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.tf_events_dir).mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    create_logger(os.path.join(args.log_dir, 'train.log'))
    logging.info(f'Args: {vars(args)}')

    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(args.tf_events_dir)
    schema_path = args.schema_path or os.path.join(args.data_dir, 'schema.json')
    train_loader, valid_loader, pcvr_dataset = get_pcvr_data(
        data_dir=args.data_dir,
        schema_path=schema_path,
        batch_size=args.batch_size,
        valid_ratio=args.valid_ratio,
        train_ratio=args.train_ratio,
        num_workers=args.num_workers,
        buffer_batches=args.buffer_batches,
        seed=args.seed,
        seq_max_lens=parse_seq_lens(args.seq_max_lens),
    )

    if args.ns_groups_json and os.path.exists(args.ns_groups_json):
        with open(args.ns_groups_json, 'r', encoding='utf-8') as f:
            ns_cfg = json.load(f)
        user_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.user_int_schema.entries)}
        item_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(pcvr_dataset.item_int_schema.entries)}
        user_ns_groups = [[user_fid_to_idx[f] for f in fids if f in user_fid_to_idx]
                          for fids in ns_cfg['user_ns_groups'].values()]
        item_ns_groups = [[item_fid_to_idx[f] for f in fids if f in item_fid_to_idx]
                          for fids in ns_cfg['item_ns_groups'].values()]
        user_ns_groups = [g for g in user_ns_groups if g]
        item_ns_groups = [g for g in item_ns_groups if g]
    else:
        user_ns_groups = [[i] for i in range(len(pcvr_dataset.user_int_schema.entries))]
        item_ns_groups = [[i] for i in range(len(pcvr_dataset.item_int_schema.entries))]

    model = ESMM_DIN_DCN_V3(
        user_int_feature_specs=build_feature_specs(pcvr_dataset.user_int_schema, pcvr_dataset.user_int_vocab_sizes),
        item_int_feature_specs=build_feature_specs(pcvr_dataset.item_int_schema, pcvr_dataset.item_int_vocab_sizes),
        user_dense_dim=pcvr_dataset.user_dense_schema.total_dim,
        item_dense_dim=pcvr_dataset.item_dense_schema.total_dim,
        seq_vocab_sizes=pcvr_dataset.seq_domain_vocab_sizes,
        user_ns_groups=user_ns_groups,
        item_ns_groups=item_ns_groups,
        d_model=args.d_model,
        emb_dim=args.emb_dim,
        num_cross_layers=args.num_cross_layers,
        dropout_rate=args.dropout_rate,
        hash_threshold=args.hash_threshold,
        hash_bucket_size=args.hash_bucket_size,
        num_time_buckets=NUM_TIME_BUCKETS,
    ).to(args.device)

    trainer = ESMMTrainer(
        model=model,
        train_loader=train_loader,
        valid_loader=valid_loader,
        lr=args.lr,
        num_epochs=args.num_epochs,
        device=args.device,
        save_dir=args.ckpt_dir,
        early_stopping=EarlyStopping(os.path.join(args.ckpt_dir, 'placeholder', 'model.pt'), patience=args.patience),
        sparse_lr=args.sparse_lr,
        sparse_weight_decay=args.sparse_weight_decay,
        cvr_loss_weight=args.cvr_loss_weight,
        ctcvr_loss_weight=args.ctcvr_loss_weight,
        max_pos_weight=args.max_pos_weight,
        writer=writer,
        schema_path=schema_path,
        ns_groups_path=args.ns_groups_json if args.ns_groups_json and os.path.exists(args.ns_groups_json) else None,
        train_config=vars(args),
        use_amp=args.use_amp,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    trainer.train()
    writer.close()


if __name__ == '__main__':
    main()
