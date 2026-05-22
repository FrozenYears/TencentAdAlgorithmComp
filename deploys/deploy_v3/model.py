import logging
from dataclasses import dataclass
from typing import Dict, List, NamedTuple, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ModelInput(NamedTuple):
    user_int_feats: torch.Tensor
    item_int_feats: torch.Tensor
    user_dense_feats: torch.Tensor
    item_dense_feats: torch.Tensor
    seq_data: dict
    seq_lens: dict
    seq_time_buckets: dict


@dataclass
class EmbeddingSpec:
    vocab_size: int
    offset: int
    length: int
    num_embeddings: int
    hash_bucket_size: int


class HashedEmbedding(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hash_threshold: int, hash_bucket_size: int):
        super().__init__()
        use_hash = hash_threshold > 0 and vocab_size > hash_threshold
        num_embeddings = hash_bucket_size + 1 if use_hash else vocab_size + 1
        self.hash_bucket_size = hash_bucket_size if use_hash else 0
        self.embedding = nn.Embedding(num_embeddings, emb_dim, padding_idx=0)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        if self.hash_bucket_size > 0:
            ids = torch.where(ids > 0, ((ids - 1) % self.hash_bucket_size) + 1, ids)
        return self.embedding(ids)


class CrossNetwork(nn.Module):
    def __init__(self, input_dim: int, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(input_dim, 1) for _ in range(num_layers)])

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for layer in self.layers:
            x = x0 * layer(x) + x
        return x


class DINTargetAttention(nn.Module):
    def __init__(self, emb_dim: int, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(emb_dim * 4, hidden_dim),
            nn.PReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, query: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        seq_len = keys.size(1)
        q = query.unsqueeze(1).expand(-1, seq_len, -1)
        scores = self.mlp(torch.cat([q, keys, q - keys, q * keys], dim=-1)).squeeze(-1)
        scores = scores.masked_fill(mask == 0, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores, dim=-1)
        weights = weights.masked_fill(mask == 0, 0.0)
        return torch.bmm(weights.unsqueeze(1), keys).squeeze(1)


class ESMM_DIN_DCN_V3(nn.Module):
    def __init__(
        self,
        user_int_feature_specs: List[Tuple[int, int, int]],
        item_int_feature_specs: List[Tuple[int, int, int]],
        user_dense_dim: int,
        item_dense_dim: int,
        seq_vocab_sizes: Dict[str, List[int]],
        user_ns_groups: List[List[int]],
        item_ns_groups: List[List[int]],
        d_model: int = 64,
        emb_dim: int = 24,
        num_cross_layers: int = 3,
        dropout_rate: float = 0.1,
        hash_threshold: int = 1000000,
        hash_bucket_size: int = 200000,
        **kwargs,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.seq_domains = sorted(seq_vocab_sizes.keys())
        self.user_int_feature_specs = user_int_feature_specs
        self.item_int_feature_specs = item_int_feature_specs

        self.user_embs = nn.ModuleList([
            HashedEmbedding(vs, emb_dim, hash_threshold, hash_bucket_size)
            for vs, _, _ in user_int_feature_specs
        ])
        self.item_embs = nn.ModuleList([
            HashedEmbedding(vs, emb_dim, hash_threshold, hash_bucket_size)
            for vs, _, _ in item_int_feature_specs
        ])

        self.has_user_dense = user_dense_dim > 0
        self.has_item_dense = item_dense_dim > 0
        if self.has_user_dense:
            self.user_dense_proj = nn.Linear(user_dense_dim, d_model)
        if self.has_item_dense:
            self.item_dense_proj = nn.Linear(item_dense_dim, d_model)

        self.seq_embs = nn.ModuleDict()
        self.seq_projs = nn.ModuleDict()
        self.seq_num_features: Dict[str, int] = {}
        for domain in self.seq_domains:
            vocab_sizes = seq_vocab_sizes[domain]
            self.seq_num_features[domain] = len(vocab_sizes)
            self.seq_embs[domain] = nn.ModuleList([
                HashedEmbedding(vs, emb_dim, hash_threshold, hash_bucket_size)
                for vs in vocab_sizes
            ])
            self.seq_projs[domain] = nn.Sequential(
                nn.Linear(emb_dim * len(vocab_sizes), emb_dim),
                nn.LayerNorm(emb_dim),
                nn.PReLU(),
            )

        user_int_dim = emb_dim * len(user_int_feature_specs)
        item_int_dim = emb_dim * len(item_int_feature_specs)
        self.user_proj = self._make_proj(user_int_dim + (d_model if self.has_user_dense else 0), d_model, dropout_rate)
        self.item_proj = self._make_proj(item_int_dim + (d_model if self.has_item_dense else 0), d_model, dropout_rate)
        self.item_query_proj = nn.Linear(d_model, emb_dim)

        self.attention_layers = nn.ModuleDict({
            domain: DINTargetAttention(emb_dim, max(32, emb_dim * 2))
            for domain in self.seq_domains
        })
        self.seq_proj = self._make_proj(emb_dim * len(self.seq_domains), d_model, dropout_rate)

        tower_input = d_model * 3
        self.cross_network = CrossNetwork(tower_input, num_cross_layers)
        self.shared_dnn = nn.Sequential(
            nn.Linear(tower_input * 2, d_model * 2),
            nn.BatchNorm1d(d_model * 2),
            nn.PReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model * 2, d_model),
            nn.PReLU(),
        )
        self.ctr_tower = self._make_tower(d_model, dropout_rate)
        self.cvr_tower = self._make_tower(d_model, dropout_rate)
        self._num_ns = sum(len(g) for g in user_ns_groups) + sum(len(g) for g in item_ns_groups)

        total_params = sum(p.numel() for p in self.parameters())
        sparse_params = sum(p.numel() for p in self.get_sparse_params())
        logging.info(
            f"ESMM_DIN_DCN_V3 created: {total_params:,} params "
            f"({sparse_params:,} sparse), d_model={d_model}, emb_dim={emb_dim}, "
            f"hash_threshold={hash_threshold}, hash_bucket_size={hash_bucket_size}"
        )

    @staticmethod
    def _make_proj(input_dim: int, output_dim: int, dropout_rate: float) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.PReLU(),
            nn.Dropout(dropout_rate),
        )

    @staticmethod
    def _make_tower(input_dim: int, dropout_rate: float) -> nn.Sequential:
        hidden = max(16, input_dim // 2)
        return nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.PReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden, 1),
        )

    @property
    def num_ns(self) -> int:
        return self._num_ns

    def get_sparse_params(self) -> List[nn.Parameter]:
        params: List[nn.Parameter] = []
        for module_list in [self.user_embs, self.item_embs]:
            for emb in module_list:
                params.extend(emb.parameters())
        for domain in self.seq_domains:
            for emb in self.seq_embs[domain]:
                params.extend(emb.parameters())
        return params

    def get_dense_params(self) -> List[nn.Parameter]:
        sparse_ids = {id(p) for p in self.get_sparse_params()}
        return [p for p in self.parameters() if id(p) not in sparse_ids]

    def reinit_high_cardinality_params(self, threshold: int = 0) -> List[int]:
        return []

    def _pool_feature_embedding(self, emb: HashedEmbedding, ids: torch.Tensor) -> torch.Tensor:
        values = emb(ids)
        if ids.dim() == 1:
            return values
        mask = (ids > 0).float().unsqueeze(-1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return (values * mask).sum(dim=1) / denom

    def _embed_int_features(
        self,
        specs: List[Tuple[int, int, int]],
        embs: nn.ModuleList,
        feats: torch.Tensor,
    ) -> List[torch.Tensor]:
        outputs = []
        for i, (_, offset, length) in enumerate(specs):
            ids = feats[:, offset:offset + length]
            if length == 1:
                ids = ids.squeeze(1)
            outputs.append(self._pool_feature_embedding(embs[i], ids))
        return outputs

    def _encode_base_features(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        user_parts = self._embed_int_features(self.user_int_feature_specs, self.user_embs, inputs.user_int_feats)
        if self.has_user_dense:
            user_parts.append(F.silu(self.user_dense_proj(inputs.user_dense_feats)))
        user_repr = self.user_proj(torch.cat(user_parts, dim=-1))

        item_parts = self._embed_int_features(self.item_int_feature_specs, self.item_embs, inputs.item_int_feats)
        if self.has_item_dense:
            item_parts.append(F.silu(self.item_dense_proj(inputs.item_dense_feats)))
        item_repr = self.item_proj(torch.cat(item_parts, dim=-1))

        item_query = self.item_query_proj(item_repr)
        seq_reprs = []
        for domain in self.seq_domains:
            seq_tensor = inputs.seq_data[domain]
            mask = (seq_tensor[:, 0, :] > 0).float()
            pieces = [self.seq_embs[domain][j](seq_tensor[:, j, :]) for j in range(self.seq_num_features[domain])]
            seq_emb = self.seq_projs[domain](torch.cat(pieces, dim=-1))
            seq_reprs.append(self.attention_layers[domain](item_query, seq_emb, mask))
        seq_repr = self.seq_proj(torch.cat(seq_reprs, dim=-1))
        return user_repr, item_repr, seq_repr

    def forward(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        user_repr, item_repr, seq_repr = self._encode_base_features(inputs)
        combined = torch.cat([user_repr, item_repr, seq_repr], dim=-1)
        cross_out = self.cross_network(combined)
        shared = self.shared_dnn(torch.cat([combined, cross_out], dim=-1))
        ctr_logits = self.ctr_tower(shared)
        cvr_logits = self.cvr_tower(shared)
        p_ctcvr = (torch.sigmoid(ctr_logits) * torch.sigmoid(cvr_logits)).clamp(1e-7, 1 - 1e-7)
        ctcvr_logits = torch.logit(p_ctcvr)
        return ctr_logits, cvr_logits, ctcvr_logits

    def predict(self, inputs: ModelInput) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.forward(inputs)


ESMM_DIN_DCN = ESMM_DIN_DCN_V3
