import json
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import PCVRParquetDataset
from model import ESMM_DIN_DCN_V3, ModelInput


def build_feature_specs(schema, per_position_vocab_sizes):
    specs = []
    for fid, offset, length in schema.entries:
        specs.append((max(per_position_vocab_sizes[offset:offset + length]), offset, length))
    return specs


def find_model_dir(model_output_path: str) -> Path:
    root = Path(model_output_path)
    if (root / 'model.pt').exists():
        return root
    candidates = sorted(root.glob('global_step*.best_model/model.pt'))
    if not candidates:
        candidates = sorted(root.rglob('model.pt'))
    if not candidates:
        raise FileNotFoundError(f'No model.pt found under {model_output_path}')
    return candidates[-1].parent


def load_json(path: Path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def parse_seq_lens(seq_max_lens: str):
    result = {}
    if seq_max_lens:
        for pair in seq_max_lens.split(','):
            key, value = pair.split(':')
            result[key.strip()] = int(value.strip())
    return result


def make_model(model_dir: Path, eval_data_path: str, device: str):
    cfg = load_json(model_dir / 'train_config.json') if (model_dir / 'train_config.json').exists() else {}
    schema_path = model_dir / 'schema.json'
    if not schema_path.exists():
        schema_path = Path(eval_data_path) / 'schema.json'
    if not schema_path.exists():
        raise FileNotFoundError('schema.json not found in model output or eval data path')

    dataset = PCVRParquetDataset(
        parquet_path=eval_data_path,
        schema_path=str(schema_path),
        batch_size=int(cfg.get('infer_batch_size', cfg.get('batch_size', 512))),
        seq_max_lens=parse_seq_lens(cfg.get('seq_max_lens', 'seq_a:128,seq_b:128,seq_c:256,seq_d:256')),
        shuffle=False,
        buffer_batches=0,
        is_training=False,
    )

    ns_groups_path = model_dir / 'ns_groups.json'
    if ns_groups_path.exists():
        ns_cfg = load_json(ns_groups_path)
        user_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(dataset.user_int_schema.entries)}
        item_fid_to_idx = {fid: i for i, (fid, _, _) in enumerate(dataset.item_int_schema.entries)}
        user_ns_groups = [[user_fid_to_idx[f] for f in fids if f in user_fid_to_idx]
                          for fids in ns_cfg['user_ns_groups'].values()]
        item_ns_groups = [[item_fid_to_idx[f] for f in fids if f in item_fid_to_idx]
                          for fids in ns_cfg['item_ns_groups'].values()]
        user_ns_groups = [g for g in user_ns_groups if g]
        item_ns_groups = [g for g in item_ns_groups if g]
    else:
        user_ns_groups = [[i] for i in range(len(dataset.user_int_schema.entries))]
        item_ns_groups = [[i] for i in range(len(dataset.item_int_schema.entries))]

    model = ESMM_DIN_DCN_V3(
        user_int_feature_specs=build_feature_specs(dataset.user_int_schema, dataset.user_int_vocab_sizes),
        item_int_feature_specs=build_feature_specs(dataset.item_int_schema, dataset.item_int_vocab_sizes),
        user_dense_dim=dataset.user_dense_schema.total_dim,
        item_dense_dim=dataset.item_dense_schema.total_dim,
        seq_vocab_sizes=dataset.seq_domain_vocab_sizes,
        user_ns_groups=user_ns_groups,
        item_ns_groups=item_ns_groups,
        d_model=int(cfg.get('d_model', 64)),
        emb_dim=int(cfg.get('emb_dim', 24)),
        num_cross_layers=int(cfg.get('num_cross_layers', 3)),
        dropout_rate=float(cfg.get('dropout_rate', 0.1)),
        hash_threshold=int(cfg.get('hash_threshold', 1000000)),
        hash_bucket_size=int(cfg.get('hash_bucket_size', 200000)),
    ).to(device)
    state = torch.load(model_dir / 'model.pt', map_location=device)
    if isinstance(state, dict) and 'model' in state:
        state = state['model']
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, dataset


def batch_to_device(batch, device):
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
    return out


def make_model_input(batch):
    seq_data, seq_lens, seq_time_buckets = {}, {}, {}
    for domain in batch['_seq_domains']:
        seq_data[domain] = batch[domain]
        seq_lens[domain] = batch[f'{domain}_len']
        seq_time_buckets[domain] = batch.get(f'{domain}_time_bucket')
    return ModelInput(
        user_int_feats=batch['user_int_feats'],
        item_int_feats=batch['item_int_feats'],
        user_dense_feats=batch['user_dense_feats'],
        item_dense_feats=batch['item_dense_feats'],
        seq_data=seq_data,
        seq_lens=seq_lens,
        seq_time_buckets=seq_time_buckets,
    )


def main():
    model_output_path = os.environ.get('MODEL_OUTPUT_PATH')
    eval_data_path = os.environ.get('EVAL_DATA_PATH')
    eval_result_path = os.environ.get('EVAL_RESULT_PATH')
    if not model_output_path or not eval_data_path or not eval_result_path:
        raise RuntimeError('MODEL_OUTPUT_PATH, EVAL_DATA_PATH and EVAL_RESULT_PATH must be set')

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model_dir = find_model_dir(model_output_path)
    model, dataset = make_model(model_dir, eval_data_path, device)
    loader = DataLoader(dataset, batch_size=None, num_workers=0, pin_memory=torch.cuda.is_available())
    predictions = {}
    with torch.no_grad():
        for batch in tqdm(loader, total=len(loader), dynamic_ncols=True):
            user_ids = batch['user_id']
            batch = batch_to_device(batch, device)
            model_input = make_model_input(batch)
            _, _, ctcvr_logits = model.predict(model_input)
            probs = torch.sigmoid(ctcvr_logits.squeeze(-1)).detach().cpu().numpy()
            for user_id, prob in zip(user_ids, probs):
                predictions[str(user_id)] = float(max(0.0, min(1.0, prob)))

    result_dir = Path(eval_result_path)
    result_dir.mkdir(parents=True, exist_ok=True)
    with open(result_dir / 'predictions.json', 'w', encoding='utf-8') as f:
        json.dump({'predictions': predictions}, f)


if __name__ == '__main__':
    main()
