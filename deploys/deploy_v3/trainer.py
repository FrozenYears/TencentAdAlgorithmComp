import glob
import json
import logging
import os
import shutil
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import ModelInput
from utils import EarlyStopping


def safe_auc(labels: np.ndarray, preds: np.ndarray) -> float:
    if len(labels) == 0 or len(np.unique(labels)) < 2:
        return 0.5
    return float(roc_auc_score(labels, preds))


class ESMMTrainer:
    def __init__(
        self,
        model: torch.nn.Module,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        lr: float,
        num_epochs: int,
        device: str,
        save_dir: str,
        early_stopping: EarlyStopping,
        sparse_lr: float = 0.03,
        sparse_weight_decay: float = 0.0,
        cvr_loss_weight: float = 1.0,
        ctcvr_loss_weight: float = 1.0,
        max_pos_weight: float = 20.0,
        writer: Optional[Any] = None,
        schema_path: Optional[str] = None,
        ns_groups_path: Optional[str] = None,
        train_config: Optional[Dict[str, Any]] = None,
        use_amp: bool = False,
        gradient_accumulation_steps: int = 1,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.writer = writer
        self.device = device
        self.save_dir = save_dir
        self.early_stopping = early_stopping
        self.num_epochs = num_epochs
        self.cvr_loss_weight = cvr_loss_weight
        self.ctcvr_loss_weight = ctcvr_loss_weight
        self.max_pos_weight = max_pos_weight
        self.schema_path = schema_path
        self.ns_groups_path = ns_groups_path
        self.train_config = train_config
        self.gradient_accumulation_steps = max(1, gradient_accumulation_steps)
        self.use_amp = use_amp and device.startswith('cuda')
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None

        sparse_params = model.get_sparse_params() if hasattr(model, 'get_sparse_params') else []
        dense_params = model.get_dense_params() if hasattr(model, 'get_dense_params') else list(model.parameters())
        self.sparse_optimizer = None
        if sparse_params:
            self.sparse_optimizer = torch.optim.Adagrad(
                sparse_params, lr=sparse_lr, weight_decay=sparse_weight_decay)
        self.dense_optimizer = torch.optim.AdamW(dense_params, lr=lr, betas=(0.9, 0.98), weight_decay=1e-5)

        logging.info(f"ESMMTrainer dense_params={sum(p.numel() for p in dense_params):,}, "
                     f"sparse_params={sum(p.numel() for p in sparse_params):,}, AMP={self.use_amp}, "
                     f"grad_accum={self.gradient_accumulation_steps}")

    def _batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in batch.items():
            out[k] = v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        return out

    def _make_model_input(self, batch: Dict[str, Any]) -> ModelInput:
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

    def _dynamic_pos_weight(self, labels: torch.Tensor) -> torch.Tensor:
        pos = labels.sum()
        neg = labels.numel() - pos
        if pos <= 0:
            return labels.new_tensor(1.0)
        return (neg / pos).clamp(1.0, self.max_pos_weight)

    def _loss(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, Dict[str, float]]:
        model_input = self._make_model_input(batch)
        ctr_logits, cvr_logits, ctcvr_logits = self.model(model_input)
        ctr_logits = ctr_logits.squeeze(-1)
        cvr_logits = cvr_logits.squeeze(-1)
        ctcvr_logits = ctcvr_logits.squeeze(-1)

        ctr_label = batch['ctr_label'].float()
        cvr_label = batch['cvr_label'].float()
        ctcvr_label = batch['ctcvr_label'].float()
        click_mask = ctr_label > 0.5

        ctr_loss = F.binary_cross_entropy_with_logits(ctr_logits, ctr_label)
        ctcvr_loss = F.binary_cross_entropy_with_logits(
            ctcvr_logits, ctcvr_label, pos_weight=self._dynamic_pos_weight(ctcvr_label))
        if click_mask.any():
            clicked_cvr_label = cvr_label[click_mask]
            cvr_loss = F.binary_cross_entropy_with_logits(
                cvr_logits[click_mask], clicked_cvr_label,
                pos_weight=self._dynamic_pos_weight(clicked_cvr_label))
        else:
            cvr_loss = cvr_logits.sum() * 0.0

        loss = ctr_loss + self.cvr_loss_weight * cvr_loss + self.ctcvr_loss_weight * ctcvr_loss
        metrics = {
            'loss': float(loss.detach().cpu()),
            'ctr_loss': float(ctr_loss.detach().cpu()),
            'cvr_loss': float(cvr_loss.detach().cpu()),
            'ctcvr_loss': float(ctcvr_loss.detach().cpu()),
        }
        return loss, metrics

    def _optimizer_step(self) -> None:
        if self.scaler is not None:
            self.scaler.unscale_(self.dense_optimizer)
            if self.sparse_optimizer is not None:
                self.scaler.unscale_(self.sparse_optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, foreach=False)
            self.scaler.step(self.dense_optimizer)
            if self.sparse_optimizer is not None:
                self.scaler.step(self.sparse_optimizer)
            self.scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0, foreach=False)
            self.dense_optimizer.step()
            if self.sparse_optimizer is not None:
                self.sparse_optimizer.step()
        self.dense_optimizer.zero_grad()
        if self.sparse_optimizer is not None:
            self.sparse_optimizer.zero_grad()

    def train(self) -> None:
        total_step = 0
        for epoch in range(1, self.num_epochs + 1):
            self.model.train()
            self.dense_optimizer.zero_grad()
            if self.sparse_optimizer is not None:
                self.sparse_optimizer.zero_grad()
            loss_sum = 0.0
            pbar = tqdm(enumerate(self.train_loader), total=len(self.train_loader), dynamic_ncols=True)
            for step, batch in pbar:
                batch = self._batch_to_device(batch)
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    loss, metrics = self._loss(batch)
                    loss = loss / self.gradient_accumulation_steps
                if self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                total_step += 1
                loss_sum += metrics['loss']
                if total_step % self.gradient_accumulation_steps == 0:
                    self._optimizer_step()
                if self.writer:
                    self.writer.add_scalar('Loss/train', metrics['loss'], total_step)
                    self.writer.add_scalar('Loss/ctr', metrics['ctr_loss'], total_step)
                    self.writer.add_scalar('Loss/cvr', metrics['cvr_loss'], total_step)
                    self.writer.add_scalar('Loss/ctcvr', metrics['ctcvr_loss'], total_step)
                pbar.set_postfix({'loss': f"{metrics['loss']:.4f}"})

            if total_step % self.gradient_accumulation_steps != 0:
                self._optimizer_step()

            val = self.evaluate()
            logging.info(f"Epoch {epoch} avg_loss={loss_sum / max(len(self.train_loader), 1):.5f} "
                         f"ctr_auc={val['ctr_auc']:.5f} cvr_auc={val['cvr_auc']:.5f} "
                         f"ctcvr_auc={val['ctcvr_auc']:.5f} logloss={val['ctcvr_logloss']:.5f}")
            if self.writer:
                for k, v in val.items():
                    self.writer.add_scalar(f'Valid/{k}', v, total_step)
            self._handle_validation(total_step, val)
            if self.early_stopping.early_stop:
                logging.info(f"Early stopping at epoch {epoch}")
                break

    def evaluate(self) -> Dict[str, float]:
        self.model.eval()
        ctr_preds, cvr_preds, ctcvr_preds = [], [], []
        ctr_labels, cvr_labels, ctcvr_labels = [], [], []
        with torch.no_grad():
            for batch in tqdm(self.valid_loader, total=len(self.valid_loader), dynamic_ncols=True):
                batch = self._batch_to_device(batch)
                model_input = self._make_model_input(batch)
                ctr_logits, cvr_logits, ctcvr_logits = self.model.predict(model_input)
                ctr_prob = torch.sigmoid(ctr_logits.squeeze(-1)).detach().cpu()
                cvr_prob = torch.sigmoid(cvr_logits.squeeze(-1)).detach().cpu()
                ctcvr_prob = torch.sigmoid(ctcvr_logits.squeeze(-1)).detach().cpu()
                ctr_label = batch['ctr_label'].detach().cpu()
                cvr_label = batch['cvr_label'].detach().cpu()
                ctcvr_label = batch['ctcvr_label'].detach().cpu()
                ctr_preds.append(ctr_prob)
                ctr_labels.append(ctr_label)
                ctcvr_preds.append(ctcvr_prob)
                ctcvr_labels.append(ctcvr_label)
                click_mask = ctr_label > 0.5
                if click_mask.any():
                    cvr_preds.append(cvr_prob[click_mask])
                    cvr_labels.append(cvr_label[click_mask])

        ctr_p = torch.cat(ctr_preds).numpy()
        ctr_y = torch.cat(ctr_labels).numpy()
        ctcvr_p = torch.cat(ctcvr_preds).numpy()
        ctcvr_y = torch.cat(ctcvr_labels).numpy()
        if cvr_preds:
            cvr_p = torch.cat(cvr_preds).numpy()
            cvr_y = torch.cat(cvr_labels).numpy()
        else:
            cvr_p = np.array([])
            cvr_y = np.array([])
        return {
            'ctr_auc': safe_auc(ctr_y, ctr_p),
            'cvr_auc': safe_auc(cvr_y, cvr_p),
            'ctcvr_auc': safe_auc(ctcvr_y, ctcvr_p),
            'ctcvr_logloss': float(F.binary_cross_entropy(
                torch.from_numpy(ctcvr_p).clamp(1e-7, 1 - 1e-7),
                torch.from_numpy(ctcvr_y).float()).item()),
        }

    def _handle_validation(self, total_step: int, val: Dict[str, float]) -> None:
        score = val['ctcvr_auc']
        old_best = self.early_stopping.best_score
        best_dir = os.path.join(self.save_dir, f"global_step{total_step}.best_model")
        self.early_stopping.checkpoint_path = os.path.join(best_dir, 'model.pt')
        if old_best is None or score > old_best + self.early_stopping.delta:
            for old_dir in glob.glob(os.path.join(self.save_dir, 'global_step*.best_model')):
                shutil.rmtree(old_dir, ignore_errors=True)
        self.early_stopping(score, self.model, val)
        if self.early_stopping.best_score != old_best and os.path.exists(self.early_stopping.checkpoint_path):
            self._write_sidecars(best_dir)

    def _write_sidecars(self, ckpt_dir: str) -> None:
        os.makedirs(ckpt_dir, exist_ok=True)
        if self.schema_path and os.path.exists(self.schema_path):
            shutil.copy2(self.schema_path, ckpt_dir)
        if self.ns_groups_path and os.path.exists(self.ns_groups_path):
            shutil.copy2(self.ns_groups_path, ckpt_dir)
        if self.train_config:
            cfg = dict(self.train_config)
            if self.ns_groups_path and os.path.exists(self.ns_groups_path):
                cfg['ns_groups_json'] = os.path.basename(self.ns_groups_path)
            with open(os.path.join(ckpt_dir, 'train_config.json'), 'w', encoding='utf-8') as f:
                json.dump(cfg, f, indent=2)
