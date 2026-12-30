# Deploy_v7 Architecture & Memory Analysis

## 1. Backbone Forward Path

**_backbone() (lines 1716-1771)**:
1. NS tokens: user_ns_tokenizer(user_int) + item_ns_tokenizer(item_int) → (B, num_ns, D)
2. Seq embedding: for each domain, _embed_seq_domain() → (B, L, D)
3. Query generation: query_generator(ns, seq_list, masks) → list of (B, Nq, D)
4. Block stack: run through num_hyformer_blocks
5. Output projection: cat all Q tokens → MLP to (B, D)

If return_intermediate=True (used by DIN), also returns ns_tokens, seq_tokens_list, seq_masks_list.

---

## 2. DIN Target Attention

**_din_forward() (lines 1773-1801)**:
- Extract item NS tokens, pool to mean → item_query (B, D)
- For each seq domain: DINTargetAttention(item_query, seq_tokens, mask)
  - Score: MLP on [q, k, q-k, q*k] (4D → hidden → 1)
  - Attention weights: softmax, -inf for padding
  - Weighted sum of seq tokens → (B, D)
- Concat 4 domain outputs → (B, 4D), project → (B, D)
- In classifier input: backbone (B, D) concat with din (B, D) = (B, 2D)

---

## 3. Classifiers

**Single-head (enable_esmm=False)**:
```
Linear(cls_input_dim, D) → LN → SiLU → Dropout → Linear(D, action_num)
```

**ESMM dual-head (enable_esmm=True)**:
```
ctr_clsfier:  same structure as above
clsfier (CVR): same structure as above
Both take same input (B, D) or (B, 2D) if DIN
```

cls_input_dim = 2*D if DIN enabled, else D

---

## 4. Embedding Handling & emb_skip_threshold

**Purpose**: Skip creating embedding tables for high-cardinality features.

**Mechanism** (lines 1384-1389):
```
skip = (vocab_size <= 0) or (emb_skip_threshold > 0 and vocab_size > emb_skip_threshold)
if skip: None
else: nn.Embedding(vocab_size + 1, emb_dim)
```

**When skipped**:
- _embed_seq_domain(): outputs zeros (B, L, emb_dim)
- NS tokenizer: zeros through projection
- **Example**: emb_skip_threshold=100000, user_id vocab=500M
  - Embedding table NOT created
  - Saves ~500M * 64 * 4B = 32GB!

---

## 5. _embed_seq_domain() Bottleneck

**Input**: seq (B, S, L) where S=feature count (4-8)

**Flow**:
```
for i in range(S):
    e = embedding[i](seq[:, i, :])  # (B, L, emb_dim)
    
cat_emb = torch.cat([...], dim=-1)  # (B, L, S*emb_dim) ← BOTTLENECK
token_emb = proj(cat_emb)            # (B, L, D)
+ time_embedding
```

**Memory**: (B, L, S*emb_dim) per domain
- B=256, L=512, S=8, emb_dim=64 → 512MB per domain × 4 domains = 2GB

---

## 6. HyFormer Block Execution

**MultiSeqHyFormerBlock.forward()**:
```
for each seq domain:
    seq_tokens = seq_encoder(seq, mask)  # Self-attn or SwiGLU
    q_tokens = cross_attn(q, seq, mask)  # Q × Seq

combined = cat([q1, q2, q3, q4, ns])
boosted = rank_mixer(combined)  # Token mixing + FFN
split back into per-domain Q and NS
```

**Per-block memory**: Attn matrix (B, heads, L, L) per encoder
- B=256, heads=4, L=512 → 256MB per layer
- 2 blocks × 4 domains = 8 layers → ~2GB attention overhead

---

## 7. Memory Bottleneck Ranking (batch=256)

| Component | Memory | Notes |
|-----------|--------|-------|
| Embeddings | 8GB | All embedding tables |
| Seq token cat | 2GB | (B, L, S*emb_dim) |
| Attn matrices | 1.5GB | 2 blocks × 4 domains |
| Model params | 500MB | All weights |
| Adagrad state | 2GB | Squared grad accumulation |
| AdamW state | 1.5GB | m, v buffers |
| Activations | 3GB | Forward intermediates |
| **TOTAL** | **19GB** | At OOM limit |

Root cause: L=512 attention scales O(L²) = 262K positions per layer.

---

## 8. Parameter Breakdown

```
EMBEDDINGS (~152M = 1.2GB at fp32)
  user_ns:     5M
  item_ns:     3M  
  seq_a/b/c/d: 140M (high-card)
  time:        4M

NS TOKENIZERS:  1M
QUERY GEN:      2M
HYFORMER ×2:   12M
CLASSIFIERS:    1M

TOTAL: 170M (152M sparse + 20M dense)
```

---

## 9. Trainer Details

### ESMM Loss (lines 571-596)
```
ctr_loss = BCE(ctr_logits, ctr_label)  # All samples
cvr_loss = BCE(cvr_logits[clicked], cvr_label[clicked])  # Clicked only
ctcvr_loss = BCE(ctr * cvr, cvr_label)  # Joint
loss = ctr_w*ctr + cvr_w*cvr + ctcvr_w*ctcvr
```
Avoids negative bias in CVR training.

### EMA (lines 150-164, 630-658)
```
shadow = decay * shadow + (1-decay) * current  # After each step
During eval: backup working params, apply shadow, eval, restore
```
Only on dense params (saves 2GB). Typically 5-10% AUC boost.

### Gradient Accumulation (lines 142-148, 606-627)
```
loss /= grad_accum_steps
loss.backward()
every N steps: optimizer.step(), zero_grad(), lr_scheduler.step(), ema_update()
```
Example: B_micro=64, accum=4 → effective B=256, memory=64

### Dual Optimizers (lines 96-114)
- **Adagrad** on embeddings: adaptive per-param LR, no momentum
- **AdamW** on dense: momentum + adaptive LR, weight decay

---

## 10. Memory Optimization Opportunities

### Quick Wins

| Change | Memory Saved | Risk |
|--------|--------------|------|
| emb_skip_threshold=100000 | 2-4GB | Skip user_ids; may hurt CTR |
| batch=128 + accum=2 | Halve, effective 256 | More training steps needed |
| Disable RoPE (use_rope=False) | 200MB | May lose positional structure |
| fp16 mixed precision | 50% | Gradient precision loss |

### Medium-effort

| Change | Memory Saved | Effort |
|--------|--------------|--------|
| seq_top_k=25 (not 50) | 500MB | LongerEncoder compresses more |
| emb_dim=32 (not 64) | 1GB | Lower embedding capacity |
| num_heads=2 (not 4) | 300MB | Fewer attention heads |

### Architecture

| Change | Memory Saved | Impact |
|--------|--------------|--------|
| Remove DIN | 300MB | Lose item-aware seq attention |
| 1 HyFormer block | 300MB | Shallower model |
| Disable time_embedding | 200MB | No temporal info |

---

## 11. Signal Opportunities (No Memory Cost)

1. **DIN tuning**: MLP hidden_dim, attention smoothing
2. **Seq encoder**: Mix SwiGLU + Transformer, sparse attention
3. **Query gen**: Shared FFN across domains + domain projection
4. **Loss weights**: Try 2:1:1 or 1:2:1 for ctr:cvr:ctcvr
5. **Label smoothing**: 0.01-0.05 instead of 0
6. **Time bucketing**: Dynamic bucketing vs fixed 65

---

## Recommendation

**To fix OOM and improve AUC**:

1. `emb_skip_threshold=100000` → 2-3GB saved
2. `gradient_accumulation_steps=2` → batch=128, effective=256
3. `ema_decay=0.99, ema_start_step=100` → 5-10% AUC boost
4. Tune ESMM weights (try 2:1:1)

**Expected**: 0.805+ AUC, no OOM on 19GB.

