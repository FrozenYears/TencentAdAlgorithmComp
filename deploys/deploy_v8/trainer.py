"""PCVRHyFormer pointwise trainer (binary-classification, AUC-monitored).

deploy_v4 改动相对 deploy_example：
- 新增 dense_optimizer 上的 warmup + cosine LR scheduler，对应参数
  warmup_steps / total_steps / min_lr_ratio。step 级触发，不依赖 epoch。
- _train_step 末尾按 step 推进 scheduler。
- 训练完成时强制兜底保存一个 global_step*.last 目录，防止
  EarlyStopping 因 AUC 单调下降而完全不落盘导致评估端找不到 ckpt。
- 其余流程、ckpt 目录命名、sidecar 文件、reinit 逻辑均与 deploy_example
  完全一致，保证 PCVRHyFormer 的 state_dict 与 evaluation/ 端兼容。
"""

import math
import os
import glob
import shutil
import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import roc_auc_score

from utils import sigmoid_focal_loss, EarlyStopping
from model import ModelInput


class PCVRHyFormerRankingTrainer:
    """PCVRHyFormer trainer for pointwise binary classification.

    Uses PCVR data layout:
    - user_int_feats, user_dense_feats
    - item_int_feats, item_dense_feats
    - seq_a, seq_b, seq_c, seq_d (each with *_len companion)
    - label (binary)

    Loss: BCEWithLogitsLoss or Focal Loss.
    Metrics: BinaryAUROC + binary logloss.
    """

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        valid_loader: DataLoader,
        lr: float,
        num_epochs: int,
        device: str,
        save_dir: str,
        early_stopping: EarlyStopping,
        loss_type: str = 'bce',
        focal_alpha: float = 0.1,
        focal_gamma: float = 2.0,
        sparse_lr: float = 0.05,
        sparse_weight_decay: float = 0.0,
        reinit_sparse_after_epoch: int = 1,
        reinit_cardinality_threshold: int = 0,
        ckpt_params: Optional[Dict[str, Any]] = None,
        writer: Optional[Any] = None,
        schema_path: Optional[str] = None,
        ns_groups_path: Optional[str] = None,
        eval_every_n_steps: int = 0,
        train_config: Optional[Dict[str, Any]] = None,
        warmup_steps: int = 0,
        total_steps: Optional[int] = None,
        min_lr_ratio: float = 0.05,
        # v5: ESMM 多任务训练
        enable_esmm: bool = False,
        ctr_loss_weight: float = 1.0,
        cvr_loss_weight: float = 1.0,
        ctcvr_loss_weight: float = 1.0,
        label_smoothing: float = 0.0,
        # v7: gradient accumulation + dense-param EMA
        gradient_accumulation_steps: int = 1,
        ema_decay: float = 0.0,
        ema_start_step: int = 0,
        # v8: AMP + pairwise ranking loss + R-Drop
        use_amp: bool = False,
        pairwise_weight: float = 0.0,
        rdrop_alpha: float = 0.0,
    ) -> None:
        self.model: nn.Module = model
        self.train_loader: DataLoader = train_loader
        self.valid_loader: DataLoader = valid_loader
        self.writer = writer
        # schema_path is copied alongside every checkpoint so that infer.py can
        # rebuild the exact same feature schema the model was trained with.
        self.schema_path: Optional[str] = schema_path
        # ns_groups_path is optional; copied next to schema.json when provided
        # and points at an existing file. Keeping the JSON inside the ckpt dir
        # makes the checkpoint self-contained for evaluation environments that
        # do not ship ns_groups.json separately.
        self.ns_groups_path: Optional[str] = ns_groups_path

        # Dual optimizer: Adagrad for sparse Embeddings, AdamW for dense params.
        self.sparse_optimizer: Optional[torch.optim.Optimizer]
        if hasattr(model, 'get_sparse_params'):
            sparse_params = model.get_sparse_params()
            dense_params = model.get_dense_params()
            sparse_param_count = sum(p.numel() for p in sparse_params)
            dense_param_count = sum(p.numel() for p in dense_params)
            logging.info(f"Sparse params: {len(sparse_params)} tensors, {sparse_param_count:,} parameters (Adagrad lr={sparse_lr})")
            logging.info(f"Dense params: {len(dense_params)} tensors, {dense_param_count:,} parameters (AdamW lr={lr})")
            self.sparse_optimizer = torch.optim.Adagrad(
                sparse_params, lr=sparse_lr, weight_decay=sparse_weight_decay
            )
            self.dense_optimizer: torch.optim.Optimizer = torch.optim.AdamW(
                dense_params, lr=lr, betas=(0.9, 0.98)
            )
        else:
            self.sparse_optimizer = None
            self.dense_optimizer = torch.optim.AdamW(
                model.parameters(), lr=lr, betas=(0.9, 0.98)
            )

        self.num_epochs: int = num_epochs
        self.device: str = device
        self.save_dir: str = save_dir
        self.early_stopping: EarlyStopping = early_stopping
        self.loss_type: str = loss_type
        self.focal_alpha: float = focal_alpha
        self.focal_gamma: float = focal_gamma
        self.reinit_sparse_after_epoch: int = reinit_sparse_after_epoch
        self.reinit_cardinality_threshold: int = reinit_cardinality_threshold
        self.sparse_lr: float = sparse_lr
        self.sparse_weight_decay: float = sparse_weight_decay
        self.ckpt_params: Dict[str, Any] = ckpt_params or {}
        self.eval_every_n_steps: int = eval_every_n_steps
        self.train_config: Optional[Dict[str, Any]] = train_config

        # v5: ESMM 多任务训练参数
        self.enable_esmm: bool = enable_esmm
        self.ctr_loss_weight: float = ctr_loss_weight
        self.cvr_loss_weight: float = cvr_loss_weight
        self.ctcvr_loss_weight: float = ctcvr_loss_weight
        self.label_smoothing: float = label_smoothing
        if self.enable_esmm:
            logging.info(f"ESMM multi-task enabled: ctr_w={ctr_loss_weight}, "
                         f"cvr_w={cvr_loss_weight}, ctcvr_w={ctcvr_loss_weight}, "
                         f"label_smoothing={label_smoothing}")

        # v7: gradient accumulation
        self.gradient_accumulation_steps: int = max(1, int(gradient_accumulation_steps))
        # 累积微步计数（每 grad_accum 个微步触发一次 optimizer.step）
        self._micro_step_count: int = 0
        if self.gradient_accumulation_steps > 1:
            logging.info(f"Gradient accumulation enabled: micro_batch={getattr(getattr(train_loader, 'dataset', None), 'batch_size', '?')}, "
                         f"accum_steps={self.gradient_accumulation_steps}")

        # v7: Dense-param EMA
        # 只对 dense 参数做 EMA（约 10M params * 4B = 40MB 额外显存）；
        # Embedding 表用 Adagrad 已经自适应，不再额外 EMA，节省显存。
        self.ema_decay: float = ema_decay
        self.ema_start_step: int = ema_start_step
        self._ema_active: bool = False  # True 时表示已切换到 shadow 权重
        self._ema_params: Optional[List[torch.nn.Parameter]] = None
        self._ema_shadow: Optional[List[torch.Tensor]] = None
        self._ema_backup: Optional[List[torch.Tensor]] = None
        if ema_decay > 0.0 and hasattr(model, 'get_dense_params'):
            self._ema_params = list(model.get_dense_params())
            self._ema_shadow = [p.data.detach().clone() for p in self._ema_params]
            logging.info(f"EMA enabled on {len(self._ema_params)} dense tensors "
                         f"(decay={ema_decay}, start_step={ema_start_step})")

        # v8: Automatic Mixed Precision
        self.use_amp: bool = use_amp
        self.scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
        if use_amp:
            logging.info("AMP (mixed precision) enabled with GradScaler")

        # v8: Pairwise ranking loss (BPR)
        self.pairwise_weight: float = pairwise_weight
        if pairwise_weight > 0:
            logging.info(f"Pairwise BPR loss enabled: weight={pairwise_weight}")

        # v8: R-Drop regularization
        self.rdrop_alpha: float = rdrop_alpha
        if rdrop_alpha > 0:
            logging.info(f"R-Drop regularization enabled: alpha={rdrop_alpha}")

        # LR scheduler (only on dense optimizer; Adagrad has its own per-param adaptive LR).
        self.warmup_steps: int = max(0, warmup_steps)
        self.total_steps: Optional[int] = total_steps
        self.min_lr_ratio: float = min_lr_ratio
        self.lr_scheduler: Optional[torch.optim.lr_scheduler.LambdaLR] = None
        if self.warmup_steps > 0:
            self.lr_scheduler = self._build_lr_scheduler(
                self.dense_optimizer, self.warmup_steps, self.total_steps, self.min_lr_ratio
            )
            logging.info(f"LR scheduler: warmup_steps={self.warmup_steps}, "
                         f"total_steps={self.total_steps}, min_lr_ratio={self.min_lr_ratio}")

        logging.info(f"PCVRHyFormerRankingTrainer loss_type={loss_type}, "
                     f"focal_alpha={focal_alpha}, focal_gamma={focal_gamma}, "
                     f"reinit_sparse_after_epoch={reinit_sparse_after_epoch}")

    @staticmethod
    def _build_lr_scheduler(
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        total_steps: Optional[int],
        min_lr_ratio: float,
    ) -> torch.optim.lr_scheduler.LambdaLR:
        """构造 warmup + cosine decay 的 LR scheduler。

        当 total_steps 已知且 > warmup_steps 时按 cosine 退火到 min_lr_ratio * lr；
        否则只做 warmup，warmup 后保持峰值学习率。这样在 IterableDataset 长度
        估计不准时也能 fail-safe（不会过早退火到 0）。
        """
        warmup_steps = max(1, warmup_steps)
        if total_steps and total_steps > warmup_steps:
            decay_steps = total_steps - warmup_steps

            def lr_lambda(step: int) -> float:
                if step < warmup_steps:
                    return step / warmup_steps
                progress = (step - warmup_steps) / max(1, decay_steps)
                progress = min(1.0, max(0.0, progress))
                cos = 0.5 * (1.0 + math.cos(math.pi * progress))
                return min_lr_ratio + (1.0 - min_lr_ratio) * cos
        else:
            def lr_lambda(step: int) -> float:
                return min(1.0, step / warmup_steps)

        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    def _build_step_dir_name(self, global_step: int, is_best: bool = False) -> str:
        """Build a checkpoint sub-directory name such as
        ``global_step2500.layer=2.head=4.hidden=64[.best_model]``.
        """
        parts = [f"global_step{global_step}"]
        for key in ("layer", "head", "hidden"):
            if key in self.ckpt_params:
                parts.append(f"{key}={self.ckpt_params[key]}")
        name = ".".join(parts)
        if is_best:
            name += ".best_model"
        return name

    def _write_sidecar_files(self, ckpt_dir: str) -> None:
        """Write sidecar files next to a ``model.pt``.

        Currently persists up to three files, all overwritten on every call:

        - ``schema.json`` (copied from ``self.schema_path``): feature layout
          metadata needed to rebuild the Parquet dataset.
        - ``ns_groups.json`` (copied from ``self.ns_groups_path`` when set
          and the file exists): NS-token grouping used to construct the
          tokenizer. Making a per-ckpt copy lets evaluation environments
          consume the checkpoint without having to ship the original
          project-level ``ns_groups.json``.
        - ``train_config.json`` (serialized from ``self.train_config``):
          full set of training-time hyperparameters. When ``ns_groups.json``
          is copied into ``ckpt_dir``, the ``ns_groups_json`` field is
          rewritten to the bare filename so that ``infer.py`` resolves it
          against ``ckpt_dir`` rather than the original absolute path on
          the training machine.
        """
        os.makedirs(ckpt_dir, exist_ok=True)
        if self.schema_path and os.path.exists(self.schema_path):
            shutil.copy2(self.schema_path, ckpt_dir)

        ns_groups_copied = False
        if self.ns_groups_path and os.path.exists(self.ns_groups_path):
            shutil.copy2(self.ns_groups_path, ckpt_dir)
            ns_groups_copied = True

        if self.train_config:
            import json
            cfg_to_dump = self.train_config
            if ns_groups_copied:
                # Override the stored path to a filename relative to ckpt_dir;
                # infer.py already falls back to `<ckpt_dir>/<basename>` when
                # the recorded path is not absolute, which keeps the ckpt
                # portable across hosts.
                cfg_to_dump = dict(self.train_config)
                cfg_to_dump['ns_groups_json'] = os.path.basename(
                    self.ns_groups_path)
            with open(os.path.join(ckpt_dir, 'train_config.json'), 'w') as f:
                json.dump(cfg_to_dump, f, indent=2)

    def _save_step_checkpoint(
        self,
        global_step: int,
        is_best: bool = False,
        skip_model_file: bool = False,
    ) -> str:
        """Save ``model.pt`` plus sidecar files under a ``global_step`` sub-dir.

        Args:
            global_step: current global step used to name the directory.
            is_best: whether this is a new-best checkpoint.
            skip_model_file: if True, skip writing ``model.pt`` (because the
                caller, e.g. EarlyStopping, has already persisted it to the
                same path). Sidecar files are still (re)written.

        Returns:
            The absolute path of the checkpoint directory.
        """
        dir_name = self._build_step_dir_name(global_step, is_best=is_best)
        ckpt_dir = os.path.join(self.save_dir, dir_name)
        os.makedirs(ckpt_dir, exist_ok=True)
        if not skip_model_file:
            torch.save(self.model.state_dict(), os.path.join(ckpt_dir, "model.pt"))
        self._write_sidecar_files(ckpt_dir)
        logging.info(f"Saved checkpoint to {ckpt_dir}/model.pt")
        return ckpt_dir

    def _remove_old_best_dirs(self) -> None:
        """Delete stale ``*.best_model`` directories so that only the latest
        best checkpoint is kept on disk.
        """
        pattern = os.path.join(self.save_dir, "global_step*.best_model")
        for old_dir in glob.glob(pattern):
            shutil.rmtree(old_dir)
            logging.info(f"Removed old best_model dir: {old_dir}")

    def _batch_to_device(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Move all tensors in ``batch`` to ``self.device`` (``non_blocking=True``,
        to cooperate with ``pin_memory``). Non-tensor values pass through.
        """
        device_batch: Dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                device_batch[k] = v.to(self.device, non_blocking=True)
            else:
                device_batch[k] = v
        return device_batch

    def _handle_validation_result(
        self,
        total_step: int,
        val_auc: float,
        val_logloss: float,
    ) -> None:
        """Persist a new-best checkpoint atomically.

        Flow (ordered to avoid leaving empty sidecar-only directories on disk):

        1. Decide whether ``val_auc`` is *likely* to beat the current best
           using the same threshold as ``EarlyStopping._is_not_improved``,
           so our pre-cleanup and EarlyStopping's internal save decision
           stay in sync.
        2. If unlikely, short-circuit: do nothing on disk. We must NOT
           touch ``self.early_stopping.checkpoint_path`` or call
           ``_write_sidecar_files`` because the target directory may not
           exist yet (sidecar-only dirs would otherwise be created here,
           producing checkpoints with missing ``model.pt``).
        3. If likely, point ``EarlyStopping`` at the canonical
           ``global_stepN.best_model/model.pt`` path, remove any stale
           ``*.best_model`` dirs, then run ``EarlyStopping`` (which writes
           ``model.pt`` when it actually confirms a new best).
        4. Only after ``EarlyStopping`` has confirmed a new best
           (``best_score != old_best``) do we write the sidecar files into
           the freshly-created directory; this is guarded so that a
           razor-close score that tripped ``is_likely_new_best`` but not
           ``EarlyStopping``'s own gate does not create a stray dir.
        """
        old_best = self.early_stopping.best_score
        is_likely_new_best = (
            old_best is None
            or val_auc > old_best + self.early_stopping.delta
        )
        if not is_likely_new_best:
            # No new best anticipated: leave disk untouched. The previous
            # best_model dir (with its model.pt + sidecars) remains valid.
            self.early_stopping(val_auc, self.model, {
                "best_val_AUC": val_auc,
                "best_val_logloss": val_logloss,
            })
            return

        # Point EarlyStopping at the canonical best-model location for this
        # step. Only done on the likely-new-best branch so that a skipped
        # save never leaks the unused path into EarlyStopping state.
        best_dir = os.path.join(
            self.save_dir,
            self._build_step_dir_name(total_step, is_best=True),
        )
        self.early_stopping.checkpoint_path = os.path.join(best_dir, "model.pt")

        # Remove stale best dirs first so EarlyStopping's write is the only
        # I/O needed when a new best is confirmed.
        self._remove_old_best_dirs()

        self.early_stopping(val_auc, self.model, {
            "best_val_AUC": val_auc,
            "best_val_logloss": val_logloss,
        })

        # Write sidecar files only when EarlyStopping actually confirmed a
        # new best and wrote model.pt. If the score tripped our heuristic
        # but EarlyStopping internally declined to save, skip to avoid
        # creating an empty (sidecar-only) checkpoint directory.
        if self.early_stopping.best_score != old_best and os.path.exists(
            self.early_stopping.checkpoint_path
        ):
            self._save_step_checkpoint(
                total_step, is_best=True, skip_model_file=True)

    def train(self) -> None:
        """Main training loop: iterates over epochs, performs step-level and
        epoch-level validation, triggers EarlyStopping and the periodic sparse
        re-initialization strategy.
        """
        print("Start training (PCVRHyFormer)")
        self.model.train()
        total_step = 0

        for epoch in range(1, self.num_epochs + 1):
            train_pbar = tqdm(enumerate(self.train_loader), total=len(self.train_loader),
                              dynamic_ncols=True)
            loss_sum = 0.0

            for step, batch in train_pbar:
                loss = self._train_step(batch)
                total_step += 1
                loss_sum += loss

                if self.writer:
                    self.writer.add_scalar('Loss/train', loss, total_step)

                train_pbar.set_postfix({"loss": f"{loss:.4f}"})

                # Step-level validation (only when eval_every_n_steps > 0).
                if self.eval_every_n_steps > 0 and total_step % self.eval_every_n_steps == 0:
                    logging.info(f"Evaluating at step {total_step}")
                    # v7: 评估前切到 EMA 权重（若可用），评估完恢复
                    used_ema = self._ema_ready()
                    if used_ema:
                        self._ema_apply_shadow()
                    try:
                        val_auc, val_logloss = self.evaluate(epoch=epoch)
                        self.model.train()
                        torch.cuda.empty_cache()

                        logging.info(f"Step {total_step} Validation | AUC: {val_auc}, LogLoss: {val_logloss}"
                                     + (" [EMA]" if used_ema else ""))

                        if self.writer:
                            self.writer.add_scalar('AUC/valid', val_auc, total_step)
                            self.writer.add_scalar('LogLoss/valid', val_logloss, total_step)

                        # 这里 _handle_validation_result → EarlyStopping.save_checkpoint
                        # 会把当前 model.state_dict() 写盘；此时正是 EMA 权重。
                        self._handle_validation_result(total_step, val_auc, val_logloss)
                    finally:
                        if used_ema:
                            self._ema_restore()

                    if self.early_stopping.early_stop:
                        logging.info(f"Early stopping at step {total_step}")
                        return

            logging.info(f"Epoch {epoch}, Average Loss: {loss_sum / len(self.train_loader)}")

            # Epoch 末 eval：同样用 EMA 权重
            used_ema = self._ema_ready()
            if used_ema:
                self._ema_apply_shadow()
            try:
                val_auc, val_logloss = self.evaluate(epoch=epoch)
                self.model.train()
                torch.cuda.empty_cache()

                logging.info(f"Epoch {epoch} Validation | AUC: {val_auc}, LogLoss: {val_logloss}"
                             + (" [EMA]" if used_ema else ""))

                if self.writer:
                    self.writer.add_scalar('AUC/valid', val_auc, total_step)
                    self.writer.add_scalar('LogLoss/valid', val_logloss, total_step)

                self._handle_validation_result(total_step, val_auc, val_logloss)
            finally:
                if used_ema:
                    self._ema_restore()

            if self.early_stopping.early_stop:
                logging.info(f"Early stopping at epoch {epoch}")
                break

            # After the configured epoch, reinitialize high-cardinality sparse
            # params (Embeddings) as a form of cold restart to reduce overfit.
            # Reference: KuaiShou Tech., "MultiEpoch: Reusing Training Data
            # for Click-Through Rate Prediction",
            # https://arxiv.org/pdf/2305.19531
            if epoch >= self.reinit_sparse_after_epoch and self.sparse_optimizer is not None:
                # Snapshot Adagrad state per parameter via data_ptr, so state
                # of low-cardinality embeddings can be preserved across rebuild.
                old_state: Dict[int, Any] = {}
                for group in self.sparse_optimizer.param_groups:
                    for p in group['params']:
                        if p.data_ptr() in self.sparse_optimizer.state:
                            old_state[p.data_ptr()] = self.sparse_optimizer.state[p]

                reinit_ptrs = self.model.reinit_high_cardinality_params(self.reinit_cardinality_threshold)
                sparse_params = self.model.get_sparse_params()
                self.sparse_optimizer = torch.optim.Adagrad(
                    sparse_params, lr=self.sparse_lr, weight_decay=self.sparse_weight_decay
                )
                # Restore optimizer state for low-cardinality embeddings only.
                restored = 0
                for p in sparse_params:
                    if p.data_ptr() not in reinit_ptrs and p.data_ptr() in old_state:
                        self.sparse_optimizer.state[p] = old_state[p.data_ptr()]
                        restored += 1
                logging.info(f"Rebuilt Adagrad optimizer after epoch {epoch}, "
                             f"restored optimizer state for {restored} low-cardinality params")

        # 兜底：训练结束后若 EarlyStopping 从未确认过 best（例如 AUC 一直下降），
        # 强制把当前模型保存为 global_stepN.last/model.pt 与对应 sidecar，
        # 否则平台评估端找不到 ckpt 直接 Failed。
        self._ensure_final_checkpoint(total_step)

    def _ensure_final_checkpoint(self, total_step: int) -> None:
        """如果没有任何 global_step*.best_model/model.pt 落盘，强制保存一份兜底 ckpt。

        v7: 若 EMA 可用，兜底保存的也是 EMA 权重；保持与正常 EarlyStopping save 一致。
        """
        existing = glob.glob(os.path.join(self.save_dir, "global_step*.best_model"))
        has_valid = any(os.path.exists(os.path.join(d, "model.pt")) for d in existing)
        if has_valid:
            return
        fallback_name = self._build_step_dir_name(total_step, is_best=False) + ".last"
        fallback_dir = os.path.join(self.save_dir, fallback_name)
        os.makedirs(fallback_dir, exist_ok=True)

        used_ema = self._ema_ready()
        if used_ema:
            self._ema_apply_shadow()
        try:
            torch.save(self.model.state_dict(), os.path.join(fallback_dir, "model.pt"))
            self._write_sidecar_files(fallback_dir)
        finally:
            if used_ema:
                self._ema_restore()
        logging.warning(
            f"No best_model checkpoint was saved during training (AUC never improved). "
            f"Fallback: saved current model to {fallback_dir}/model.pt"
            + (" [EMA weights]" if used_ema else ""))

    def _make_model_input(self, device_batch: Dict[str, Any]) -> ModelInput:
        """Construct a ``ModelInput`` NamedTuple from a device_batch dict."""
        seq_domains = device_batch['_seq_domains']
        seq_data: Dict[str, torch.Tensor] = {}
        seq_lens: Dict[str, torch.Tensor] = {}
        seq_time_buckets: Dict[str, torch.Tensor] = {}
        for domain in seq_domains:
            seq_data[domain] = device_batch[domain]
            seq_lens[domain] = device_batch[f'{domain}_len']
            B = device_batch[domain].shape[0]
            L = device_batch[domain].shape[2]
            seq_time_buckets[domain] = device_batch.get(
                f'{domain}_time_bucket',
                torch.zeros(B, L, dtype=torch.long, device=self.device))
        return ModelInput(
            user_int_feats=device_batch['user_int_feats'],
            item_int_feats=device_batch['item_int_feats'],
            user_dense_feats=device_batch['user_dense_feats'],
            item_dense_feats=device_batch['item_dense_feats'],
            seq_data=seq_data,
            seq_lens=seq_lens,
            seq_time_buckets=seq_time_buckets,
        )

    @staticmethod
    def _smooth_label(label: torch.Tensor, eps: float) -> torch.Tensor:
        """Label smoothing: y_smooth = y * (1 - eps) + 0.5 * eps（向 0.5 收缩）。"""
        if eps <= 0.0:
            return label
        return label * (1.0 - eps) + 0.5 * eps

    @staticmethod
    def _pairwise_bpr_loss(
        logits: torch.Tensor,
        labels: torch.Tensor,
        max_pairs: int = 256,
    ) -> torch.Tensor:
        """BPR pairwise ranking loss: 直接优化 P(s_pos > s_neg)。"""
        pos_mask = labels > 0.5
        neg_mask = ~pos_mask
        n_pos = int(pos_mask.sum().item())
        n_neg = int(neg_mask.sum().item())
        if n_pos == 0 or n_neg == 0:
            return logits.new_tensor(0.0)
        pos_logits = logits[pos_mask]
        neg_logits = logits[neg_mask]
        n_pairs = min(n_pos * n_neg, max_pairs)
        pos_idx = torch.randint(0, n_pos, (n_pairs,), device=logits.device)
        neg_idx = torch.randint(0, n_neg, (n_pairs,), device=logits.device)
        return -F.logsigmoid(pos_logits[pos_idx] - neg_logits[neg_idx]).mean()

    @staticmethod
    def _rdrop_kl_loss(
        logits1: torch.Tensor,
        logits2: torch.Tensor,
    ) -> torch.Tensor:
        """对称 Bernoulli KL 散度：两次前传 dropout 差异的正则。"""
        eps = 1e-7
        p1 = torch.sigmoid(logits1).clamp(eps, 1.0 - eps)
        p2 = torch.sigmoid(logits2).clamp(eps, 1.0 - eps)
        kl_12 = p1 * (p1 / p2).log() + (1 - p1) * ((1 - p1) / (1 - p2)).log()
        kl_21 = p2 * (p2 / p1).log() + (1 - p2) * ((1 - p2) / (1 - p1)).log()
        return (kl_12.mean() + kl_21.mean()) / 2

    def _train_step(self, batch: Dict[str, Any]) -> float:
        """v8: AMP + BPR + R-Drop 集成的 micro-step。

        相对 v7：
        - 前传/loss 包裹在 torch.amp.autocast 中
        - ESMM loss 后追加 BPR pairwise ranking loss
        - 可选：第二次前传 + KL 散度正则 (R-Drop)
        - backward 用 GradScaler 管理
        - optimizer step 前用 scaler.unscale_ + clip_grad
        """
        device_batch = self._batch_to_device(batch)
        cvr_label = device_batch['label'].float()

        model_input = self._make_model_input(device_batch)

        with torch.amp.autocast('cuda', enabled=self.use_amp):
            if self.enable_esmm:
                ctr_label = device_batch['ctr_label'].float()
                ctr_logits, cvr_logits = self.model.forward_multitask(model_input)
                ctr_logits = ctr_logits.squeeze(-1)
                cvr_logits = cvr_logits.squeeze(-1)

                ctr_label_s = self._smooth_label(ctr_label, self.label_smoothing)
                cvr_label_s = self._smooth_label(cvr_label, self.label_smoothing)

                ctr_loss = F.binary_cross_entropy_with_logits(ctr_logits, ctr_label_s)

                click_mask = (ctr_label > 0.5)
                if click_mask.any():
                    cvr_loss = F.binary_cross_entropy_with_logits(
                        cvr_logits[click_mask], cvr_label_s[click_mask])
                else:
                    cvr_loss = torch.zeros((), device=cvr_logits.device)

                log_ctr = F.logsigmoid(ctr_logits.float())
                log_cvr = F.logsigmoid(cvr_logits.float())
                ctcvr_logits = log_ctr + log_cvr
                ctcvr_loss = F.binary_cross_entropy_with_logits(
                    ctcvr_logits, cvr_label_s.float())

                loss = (self.ctr_loss_weight * ctr_loss
                        + self.cvr_loss_weight * cvr_loss
                        + self.ctcvr_loss_weight * ctcvr_loss)

                # v8: BPR pairwise ranking loss（在 clicked 子集上）
                if self.pairwise_weight > 0 and click_mask.any():
                    bpr = self._pairwise_bpr_loss(
                        cvr_logits[click_mask], cvr_label[click_mask])
                    loss = loss + self.pairwise_weight * bpr
            else:
                logits = self.model(model_input).squeeze(-1)
                label_s = self._smooth_label(cvr_label, self.label_smoothing)
                if self.loss_type == 'focal':
                    loss = sigmoid_focal_loss(logits, label_s,
                                              alpha=self.focal_alpha, gamma=self.focal_gamma)
                else:
                    loss = F.binary_cross_entropy_with_logits(logits, label_s)

                # v8: BPR (单任务模式)
                if self.pairwise_weight > 0:
                    bpr = self._pairwise_bpr_loss(logits, cvr_label)
                    loss = loss + self.pairwise_weight * bpr

        # v8: R-Drop（第二次前传，用不同 dropout mask）
        if self.rdrop_alpha > 0:
            with torch.amp.autocast('cuda', enabled=self.use_amp):
                if self.enable_esmm:
                    _, cvr_logits2 = self.model.forward_multitask(model_input)
                    cvr_logits2 = cvr_logits2.squeeze(-1)
                    rdrop_loss = self._rdrop_kl_loss(cvr_logits, cvr_logits2)
                else:
                    logits2 = self.model(model_input).squeeze(-1)
                    rdrop_loss = self._rdrop_kl_loss(logits, logits2)
            loss = loss + self.rdrop_alpha * rdrop_loss

        # gradient accumulation + AMP scaler
        loss_to_backprop = loss / self.gradient_accumulation_steps
        self.scaler.scale(loss_to_backprop).backward()

        self._micro_step_count += 1
        is_accum_end = (self._micro_step_count % self.gradient_accumulation_steps) == 0
        if is_accum_end:
            self.scaler.unscale_(self.dense_optimizer)
            if self.sparse_optimizer is not None:
                self.scaler.unscale_(self.sparse_optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(), max_norm=1.0, foreach=False)
            self.scaler.step(self.dense_optimizer)
            if self.sparse_optimizer is not None:
                self.scaler.step(self.sparse_optimizer)
            self.scaler.update()
            self.dense_optimizer.zero_grad()
            if self.sparse_optimizer is not None:
                self.sparse_optimizer.zero_grad()
            if self.lr_scheduler is not None:
                self.lr_scheduler.step()
            # EMA update
            if (self._ema_shadow is not None
                    and self._micro_step_count >= self.ema_start_step):
                self._ema_update()

        return loss.item()

    def _ema_update(self) -> None:
        """以 ema_decay 加权更新 dense param 的 shadow tensor。"""
        decay = self.ema_decay
        with torch.no_grad():
            for p, sp in zip(self._ema_params, self._ema_shadow):
                sp.mul_(decay).add_(p.data, alpha=1.0 - decay)

    def _ema_apply_shadow(self) -> None:
        """把 EMA shadow 写入裸权重位置，原裸权重备份到 _ema_backup。"""
        if self._ema_shadow is None or self._ema_active:
            return
        self._ema_backup = [p.data.detach().clone() for p in self._ema_params]
        for p, sp in zip(self._ema_params, self._ema_shadow):
            p.data.copy_(sp)
        self._ema_active = True

    def _ema_restore(self) -> None:
        """从 _ema_backup 恢复裸权重。"""
        if not self._ema_active or self._ema_backup is None:
            return
        for p, b in zip(self._ema_params, self._ema_backup):
            p.data.copy_(b)
        self._ema_backup = None
        self._ema_active = False

    def _ema_ready(self) -> bool:
        """EMA shadow 是否可用（已开启 + 已过 warmup 起点）。"""
        return (self._ema_shadow is not None
                and self._micro_step_count >= self.ema_start_step)

    def evaluate(self, epoch: Optional[int] = None) -> Tuple[float, float]:
        """Run validation over ``self.valid_loader`` and return ``(AUC, logloss)``.

        NaN predictions (which can arise from exploding gradients) are filtered
        out before computing both metrics.
        """
        print("Start Evaluation (PCVRHyFormer) - validation")
        self.model.eval()
        if not epoch:
            epoch = -1

        pbar = tqdm(enumerate(self.valid_loader), total=len(self.valid_loader))

        all_logits_list = []
        all_labels_list = []

        with torch.no_grad():
            for step, batch in pbar:
                logits, labels = self._evaluate_step(batch)
                all_logits_list.append(logits.detach().cpu())
                all_labels_list.append(labels.detach().cpu())

        all_logits = torch.cat(all_logits_list, dim=0)
        all_labels = torch.cat(all_labels_list, dim=0).long()

        # Binary AUC via sklearn.
        probs = torch.sigmoid(all_logits).numpy()
        labels_np = all_labels.numpy()

        # Filter NaN predictions (may appear if gradients explode).
        nan_mask = np.isnan(probs)
        if nan_mask.any():
            n_nan = int(nan_mask.sum())
            logging.warning(f"[Evaluate] {n_nan}/{len(probs)} predictions are NaN, filtering them out")
            valid_mask = ~nan_mask
            probs = probs[valid_mask]
            labels_np = labels_np[valid_mask]

        if len(probs) == 0 or len(np.unique(labels_np)) < 2:
            auc = 0.0
        else:
            auc = float(roc_auc_score(labels_np, probs))

        # Binary logloss (same NaN filtering).
        valid_logits = all_logits[~torch.isnan(all_logits)]
        valid_labels = all_labels[~torch.isnan(all_logits)]
        if len(valid_logits) > 0:
            logloss = F.binary_cross_entropy_with_logits(valid_logits, valid_labels.float()).item()
        else:
            logloss = float('inf')

        return auc, logloss

    def _evaluate_step(
        self, batch: Dict[str, Any]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run a single validation step and return ``(logits, labels)``."""
        device_batch = self._batch_to_device(batch)
        label = device_batch['label']

        model_input = self._make_model_input(device_batch)
        logits, _ = self.model.predict(model_input)  # (B, 1), (B, D)
        logits = logits.squeeze(-1)  # (B,)

        return logits, label
