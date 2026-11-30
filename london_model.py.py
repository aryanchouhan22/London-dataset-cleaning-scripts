#!/usr/bin/env python3
# train_tracer_london.py (CNN front-end + Adaptive Query Fusion + London dataset)
"""
SGCC-TRACER v2 -- Adaptive Fusion edition (lightweight, CPU/GPU-friendly)

Trained on: London Smart Meter data, cleaned with clean_london.py and turned
into synthetic-attack sequences with generate_attacks_london.py
(sequences.npz: X_seq, y, features, sample_ids, consumer_idx, attack_map,
X_trend, X_seasonal).

Architecture changes vs. the original SGCC model (train_tracer.py):
  - "Query Projection & Fusion" is replaced with "Query Projection &
    Adaptive Fusion" (see AdaptiveQueryFusion below). Instead of a single
    shared nn.Linear applied to the queries with the handcrafted-feature
    embedding simply added on top, the anomaly query, class queries and
    feature embedding are now:
        1. pooled jointly with mean + max pooling ("Global Feature Pooling"),
        2. concatenated ("Fusion (Concatenation)"),
        3. passed through a shared Linear + ReLU,
        4. projected by two separate small heads into a per-sample,
           input-adaptive delta that is added back onto the anomaly query
           and the class queries ("Adaptive Anomaly Query" /
           "Adaptive Class Query").
    Everything else (CNN front-end, positional encoding, Transformer
    encoder, cross-attention, Stage-1/Stage-2 MLP heads, training loop) is
    unchanged from the SGCC architecture, just retargeted at the London
    data (seq_len / n_classes / feature_dim are all inferred from the
    sequences.npz at runtime, so nothing is hard-coded for London vs SGCC).

Usage:
    python train_tracer_london.py --data cleaned_london/dataset_attacks/sequences.npz \
        --out-dir model_out_london --epochs 25 --batch-size 64
"""
import argparse
import json
import os
import random
from typing import Tuple, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import f1_score, accuracy_score, classification_report
from tqdm import tqdm

# ------------------------
# Dataset / DataLoader
# ------------------------
class SequencesDataset(Dataset):
    def __init__(self, npz_path: str, split: str = 'train', splits_json: str = None, return_meta: bool = False):
        d = np.load(npz_path, allow_pickle=True)
        self.X = d['X_seq']  # (n_samples, seq_len)
        self.y = d['y'].astype(np.int64)
        self.sample_ids = d['sample_ids'].astype(str)
        self.consumer_idx = d['consumer_idx'].astype(int)
        # optional arrays
        self.features = d['features'].astype(np.float32) if 'features' in d else None
        self.X_trend = d['X_trend'].astype(np.float32) if 'X_trend' in d else None
        self.X_seasonal = d['X_seasonal'].astype(np.float32) if 'X_seasonal' in d else None

        attack_map_raw = d.get('attack_map', None)
        if attack_map_raw is not None:
            try:
                self.attack_map = json.loads(attack_map_raw.tolist())
            except Exception:
                self.attack_map = None
        else:
            self.attack_map = None

        # compute global stats for features (if present) for stable scaling
        if self.features is not None:
            # Replace NaN/inf before computing stats
            self.features = np.nan_to_num(self.features, nan=0.0, posinf=np.finfo(np.float32).max, neginf=np.finfo(np.float32).min)
            self.feat_mean = np.mean(self.features, axis=0).astype(np.float32)
            self.feat_std = np.std(self.features, axis=0).astype(np.float32)
            # avoid zero-std
            self.feat_std[self.feat_std < 1e-6] = 1.0
        else:
            self.feat_mean = None
            self.feat_std = None

        # split consumers into indices using splits.json if available (consumer-level split)
        if splits_json and os.path.exists(splits_json):
            meta = json.load(open(splits_json, 'r'))
            if split == 'train':
                consumers = set(meta['train_consumers'])
            elif split == 'val':
                consumers = set(meta['val_consumers'])
            else:
                consumers = set(meta['test_consumers'])
            mask = np.array([c in consumers for c in self.consumer_idx])
            self.indices = np.where(mask)[0]
        else:
            rng = np.random.RandomState(42)
            idx = np.arange(len(self.y))
            rng.shuffle(idx)
            n = len(idx)
            ntrain = int(0.7 * n)
            nval = int(0.15 * n)
            if split == 'train':
                self.indices = idx[:ntrain]
            elif split == 'val':
                self.indices = idx[ntrain:ntrain + nval]
            else:
                self.indices = idx[ntrain + nval:]
        self.return_meta = return_meta

    def __len__(self):
        return len(self.indices)

    def _sanitize_and_normalize_seq(self, x: np.ndarray) -> np.ndarray:
        # replace NaN/inf
        x = np.nan_to_num(x, nan=0.0, posinf=np.finfo(np.float32).max/10.0, neginf=-np.finfo(np.float32).max/10.0)
        x = x.astype(np.float32)
        # per-sample z-score normalization (keeps numerical stability)
        mu = x.mean()
        sigma = x.std()
        if np.isnan(mu) or np.isnan(sigma):
            # fallback to safe defaults
            mu = 0.0
            sigma = 1.0
        if sigma < 1e-6:
            sigma = 1.0
        x = (x - mu) / sigma
        # clamp to prevent huge outliers
        x = np.clip(x, -50.0, 50.0)
        return x

    def _sanitize_and_standardize_feat(self, feat: np.ndarray) -> np.ndarray:
        # replace NaN/inf
        feat = np.nan_to_num(feat, nan=0.0, posinf=np.finfo(np.float32).max/10.0, neginf=-np.finfo(np.float32).max/10.0)
        feat = feat.astype(np.float32)
        if self.feat_mean is not None and self.feat_std is not None:
            feat = (feat - self.feat_mean) / (self.feat_std + 1e-9)
        # clamp features
        feat = np.clip(feat, -20.0, 20.0)
        return feat

    def __getitem__(self, i):
        idx = self.indices[i]
        x = self.X[idx].astype(np.float32)
        x = self._sanitize_and_normalize_seq(x)
        y = int(self.y[idx])
        if self.features is not None:
            feat = self.features[idx]
            feat = self._sanitize_and_standardize_feat(feat)
            if self.return_meta:
                return torch.from_numpy(x), torch.from_numpy(feat), torch.tensor(y, dtype=torch.long), self.sample_ids[idx], int(self.consumer_idx[idx])
            return torch.from_numpy(x), torch.from_numpy(feat), torch.tensor(y, dtype=torch.long)
        else:
            if self.return_meta:
                return torch.from_numpy(x), torch.tensor(y, dtype=torch.long), self.sample_ids[idx], int(self.consumer_idx[idx])
            return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)

# ------------------------
# Model Components
# ------------------------
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div_term)
        if d_model % 2 == 1:
            pe[:, 1::2] = torch.cos(pos * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(pos * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (B, seq_len, d_model)
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :]

class TemporalEmbedding(nn.Module):
    # kept for compatibility but we will use CNN+PositionalEncoding in SGCC_TRACER
    def __init__(self, seq_len: int, d_model: int):
        super().__init__()
        self.proj = nn.Linear(1, d_model)
        self.pos = PositionalEncoding(d_model, max_len=seq_len)

    def forward(self, x):
        x = x.unsqueeze(-1)
        x = self.proj(x)
        x = self.pos(x)
        return x

class AdaptiveQueryFusion(nn.Module):
    """
    "Query Projection & Adaptive Fusion" module (the block highlighted in
    red in the updated architecture diagram).

    Replaces the old scheme of:
        q_anom  = query_proj(query_anom)
        q_class = query_proj(class_queries)
        q_anom  = q_anom  + feature_proj(feats)
        q_class = q_class + feature_proj(feats)

    with:
        1. Global Feature Pooling (Mean + Max): the anomaly query, the
           class queries and the projected handcrafted-feature embedding
           are treated as a small token set (per sample) and pooled along
           that set dimension with both mean and max pooling.
        2. Fusion (Concatenation): the mean- and max-pooled vectors are
           concatenated into one context vector.
        3. Linear + ReLU: the concatenated context is projected back down
           to d_model, giving one shared, sample-adaptive context vector.
        4. Two small adaptive heads turn that shared context into a
           branch-specific delta that is added back onto the anomaly
           query ("Adaptive Anomaly Query") and onto every class query
           ("Adaptive Class Query"), so the queries used for cross-attention
           are now conditioned on the sample's handcrafted features and on
           each other, instead of being (query + static feature bias).
    """

    def __init__(self, d_model: int, n_classes: int, dropout: float = 0.1):
        super().__init__()
        self.d_model = d_model
        self.n_classes = n_classes

        # Fusion (Concatenation) -> Linear + ReLU
        # input = concat(mean_pool, max_pool) = 2 * d_model
        self.fusion = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        # Adaptive Anomaly Query / Adaptive Class Query heads
        self.to_anom_query = nn.Linear(d_model, d_model)
        self.to_class_query = nn.Linear(d_model, d_model)

    def forward(self, q_anom: torch.Tensor, q_class: torch.Tensor,
                feat_emb: Optional[torch.Tensor] = None):
        """
        q_anom:   (B, 1, d)
        q_class:  (B, n_classes, d)
        feat_emb: (B, 1, d) or None
        returns:  adaptive_q_anom (B, 1, d), adaptive_q_class (B, n_classes, d)
        """
        tokens = [q_anom, q_class]
        if feat_emb is not None:
            tokens.append(feat_emb)
        tokens = torch.cat(tokens, dim=1)          # (B, 1 + n_classes [+1], d)

        # Global Feature Pooling (Mean + Max)
        mean_pool = tokens.mean(dim=1)              # (B, d)
        max_pool, _ = tokens.max(dim=1)              # (B, d)

        # Fusion (Concatenation) -> Linear + ReLU
        pooled = torch.cat([mean_pool, max_pool], dim=-1)  # (B, 2d)
        context = self.fusion(pooled).unsqueeze(1)          # (B, 1, d)

        # Adaptive queries (residual update on top of the base queries)
        adaptive_q_anom = q_anom + self.to_anom_query(context)                       # (B, 1, d)
        adaptive_q_class = q_class + self.to_class_query(context).expand(-1, self.n_classes, -1)  # (B, n_classes, d)

        return adaptive_q_anom, adaptive_q_class


class SGCC_TRACER(nn.Module):
    def __init__(self,
                 seq_len: int,
                 n_classes: int,
                 d_model: int = 64,
                 nhead: int = 4,
                 num_encoder_layers: int = 3,
                 dim_feedforward: int = 128,
                 dropout: float = 0.1,
                 feature_dim: int = 0):
        super().__init__()
        self.seq_len = seq_len
        self.n_classes = n_classes
        self.d_model = d_model
        self.feature_dim = feature_dim

        # --------------------
        # CNN front-end
        # --------------------
        # mid channels: at least 8
        mid_ch = max(8, d_model // 2)
        self.conv_front = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=mid_ch, kernel_size=7, padding=3, bias=False),
            nn.BatchNorm1d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv1d(in_channels=mid_ch, out_channels=d_model, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(d_model),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )

        # positional encoding applied after conv -> (B, seq_len, d_model)
        self.pos = PositionalEncoding(d_model, max_len=seq_len)

        # Transformer encoder (unchanged)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # query vectors, cross-attention and MLP heads (unchanged)
        self.query_anom = nn.Parameter(torch.randn(1, d_model) * 0.02)
        self.class_queries = nn.Parameter(torch.randn(n_classes, d_model) * 0.02)

        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True)

        self.stage1_mlp = nn.Sequential(
            nn.Linear(d_model, max(8, d_model//2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(8, d_model//2), 2)
        )

        self.stage2_mlp = nn.Sequential(
            nn.Linear(d_model, max(8, d_model//2)),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(max(8, d_model//2), n_classes)
        )

        # Query Projection & Adaptive Fusion (replaces the old shared
        # nn.Linear query_proj + simple additive feature fusion)
        self.adaptive_fusion = AdaptiveQueryFusion(d_model, n_classes, dropout)

        # Feature projection: optional, used only if feature_dim > 0
        if feature_dim and feature_dim > 0:
            self.feature_proj = nn.Sequential(
                nn.Linear(feature_dim, max(feature_dim, d_model)),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(max(feature_dim, d_model), d_model)
            )
        else:
            self.feature_proj = None

    def forward(self, x, feats: Optional[torch.Tensor] = None, return_all: bool = False):
        """
        x: (B, seq_len)
        feats: (B, feature_dim) or None
        """
        b = x.size(0)

        # CNN front-end
        # to Conv1d shape: (B, 1, seq_len)
        x_in = x.unsqueeze(1)  # (B,1,seq_len)
        conv_out = self.conv_front(x_in)  # (B, d_model, seq_len)
        # transpose to (B, seq_len, d_model)
        emb = conv_out.permute(0, 2, 1).contiguous()
        # add positional encoding
        emb = self.pos(emb)  # (B, seq_len, d_model)

        # Transformer encoder
        enc = self.encoder(emb)  # (B, seq_len, d_model)

        # prepare base (learnable) queries
        q_anom = self.query_anom.unsqueeze(0).expand(b, -1, -1)   # (B,1,d)
        q_class = self.class_queries.unsqueeze(0).expand(b, -1, -1)  # (B,nq,d)

        # project handcrafted features (if present)
        feat_emb = None
        if (feats is not None) and (self.feature_proj is not None):
            feat_emb = self.feature_proj(feats).unsqueeze(1)  # (B,1,d)

        # Query Projection & Adaptive Fusion:
        # Global Feature Pooling (mean+max) -> Fusion (concat) -> Linear+ReLU
        # -> Adaptive Anomaly Query / Adaptive Class Query
        q_anom, q_class = self.adaptive_fusion(q_anom, q_class, feat_emb)

        # cross-attention: queries attend to encoder outputs (keys=values=enc)
        attn_out_anom, _ = self.cross_attn(q_anom, enc, enc)  # (B,1,d)
        stage1_logits = self.stage1_mlp(attn_out_anom.squeeze(1))  # (B,2)

        attn_out_cls, _ = self.cross_attn(q_class, enc, enc)  # (B, n_classes, d)

        # Apply stage2_mlp to each query output
        b_, n_q, d = attn_out_cls.shape
        attn_flat = attn_out_cls.contiguous().view(b_ * n_q, d)
        logits_each = self.stage2_mlp(attn_flat)  # (b*n_q, n_classes)
        logits_each = logits_each.view(b, n_q, -1)  # (b, n_q, n_classes)

        # Robust aggregation by mean across queries => final logits per sample
        stage2_logits = logits_each.mean(dim=1)  # (b, n_classes)

        if return_all:
            return stage1_logits, stage2_logits, attn_out_cls
        return stage1_logits, stage2_logits

# ------------------------
# Training / Utilities
# ------------------------
def compute_metrics(y_true, y_pred, labels=None):
    acc = accuracy_score(y_true, y_pred)
    macro = f1_score(y_true, y_pred, average='macro', zero_division=0)
    rep = classification_report(y_true, y_pred, labels=labels, zero_division=0, output_dict=True)
    return {'accuracy': acc, 'macro_f1': macro, 'report': rep}

def label_smoothed_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float):
    C = logits.size(1)
    log_probs = F.log_softmax(logits, dim=1)
    with torch.no_grad():
        true_dist = torch.zeros_like(log_probs)
        true_dist.scatter_(1, targets.unsqueeze(1), 1.0)
        true_dist = true_dist * (1.0 - eps) + eps / float(C)
    loss = -torch.sum(true_dist * log_probs, dim=1)
    return loss

def train_epoch(model: nn.Module, loader: DataLoader, opt, device, stage2_class_weights=None,
                normal_stage2_weight: float = 0.1, label_smoothing: float = 0.0, clip_grad_norm: Optional[float] = None):
    model.train()
    total_loss = 0.0
    n = 0
    for batch_idx, batch in enumerate(loader):
        # batch may be (xb, yb) or (xb, feat, yb)
        if len(batch) == 2:
            xb, yb = batch
            feats = None
        else:
            xb, feats, yb = batch
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        if feats is not None:
            feats = feats.to(device, non_blocking=True)

        opt.zero_grad()
        stage1_logits, stage2_logits = model(xb, feats)
        stage1_targets = (yb > 0).long()
        loss1 = nn.CrossEntropyLoss()(stage1_logits, stage1_targets)

        mask = (yb > 0)
        if label_smoothing > 0.0:
            loss2_per_sample = label_smoothed_loss(stage2_logits, yb, eps=label_smoothing)
        else:
            loss2_per_sample = F.cross_entropy(stage2_logits, yb, reduction='none')

        if stage2_class_weights is not None:
            cw = stage2_class_weights.to(device)
            class_w = cw[yb]
            loss2_per_sample = loss2_per_sample * class_w

        sample_weights = torch.where(mask, torch.tensor(1.0, device=device), torch.tensor(float(normal_stage2_weight), device=device))
        denom = sample_weights.sum().clamp(min=1.0)
        loss2 = (loss2_per_sample * sample_weights).sum() / denom

        loss = loss1 + loss2
        loss.backward()

        # safety: check for NaN grads/loss and print diagnostics, skip update for this batch
        if torch.isnan(loss).any():
            print(f"Warning: NaN loss detected at batch {batch_idx}. Diagnostics:")
            with torch.no_grad():
                xb_cpu = xb.detach().cpu().numpy()
                print("xb stats -> min, mean, max:", float(np.nanmin(xb_cpu)), float(np.nanmean(xb_cpu)), float(np.nanmax(xb_cpu)))
                if feats is not None:
                    feats_cpu = feats.detach().cpu().numpy()
                    print("feat stats -> min, mean, max:", float(np.nanmin(feats_cpu)), float(np.nanmean(feats_cpu)), float(np.nanmax(feats_cpu)))
            opt.zero_grad()
            # skip step to avoid corrupting weights
            continue

        if clip_grad_norm is not None and clip_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_grad_norm)

        opt.step()
        bs = xb.size(0)
        total_loss += float(loss.item()) * bs
        n += bs
    return total_loss / max(1, n)

@torch.no_grad()
def eval_epoch(model: nn.Module, loader: DataLoader, device) -> Dict:
    model.eval()
    ys = []
    ypred_stage1 = []
    ypred_stage2 = []
    for batch in loader:
        if len(batch) == 2:
            xb, yb = batch
            feats = None
        else:
            xb, feats, yb = batch
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        if feats is not None:
            feats = feats.to(device, non_blocking=True)
        stage1_logits, stage2_logits = model(xb, feats)
        s1 = torch.argmax(stage1_logits, dim=1).cpu().numpy()
        s2 = torch.argmax(stage2_logits, dim=1).cpu().numpy()
        ys.append(yb.cpu().numpy())
        ypred_stage1.append(s1)
        ypred_stage2.append(s2)
    ys = np.concatenate(ys, axis=0)
    p1 = np.concatenate(ypred_stage1, axis=0)
    p2 = np.concatenate(ypred_stage2, axis=0)
    final_pred = np.where(p1 == 0, 0, p2)
    metrics = compute_metrics(ys, final_pred, labels=list(range(model.n_classes)))
    return metrics

def get_class_weights(y_arr: np.ndarray, n_classes: int):
    counts = np.bincount(y_arr, minlength=n_classes).astype(np.float32)
    counts[counts == 0] = 1.0
    inv = 1.0 / counts
    weights = inv / inv.sum() * n_classes
    return torch.tensor(weights, dtype=torch.float32)

# ------------------------
# Main training script
# ------------------------
def main(args):
    device = torch.device(
        'cuda'
        if torch.cuda.is_available()
        else 'cpu'
    )

    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        print("="*60)
        print("CUDA ENABLED")
        print("GPU:", torch.cuda.get_device_name(0))
        print("="*60)
    os.makedirs(args.out_dir, exist_ok=True)

    d = np.load(args.data, allow_pickle=True)
    y_all = d['y'].astype(np.int32)
    attack_map_raw = d.get('attack_map', None)
    try:
        attack_map = json.loads(attack_map_raw.tolist()) if attack_map_raw is not None else None
    except Exception:
        attack_map = None
    n_classes = int(y_all.max()) + 1
    seq_len = d['X_seq'].shape[1]
    feature_dim = d['features'].shape[1] if 'features' in d else 0
    print(f"Data has {n_classes} classes, seq_len={seq_len}, feature_dim={feature_dim}, device={device}")

    splits_json = os.path.join(os.path.dirname(args.data), 'splits.json')
    train_ds = SequencesDataset(args.data, split='train', splits_json=splits_json)
    val_ds = SequencesDataset(args.data, split='val', splits_json=splits_json)
    test_ds = SequencesDataset(args.data, split='test', splits_json=splits_json)
    train_loader = DataLoader(
    train_ds,
    batch_size=args.batch_size,
    shuffle=True,
    drop_last=False
    )

    val_loader = DataLoader(
    val_ds,
    batch_size=args.batch_size,
    shuffle=False
    )

    test_loader = DataLoader(
    test_ds,
    batch_size=args.batch_size,
    shuffle=False
    )

    model = SGCC_TRACER(seq_len=seq_len,
                        n_classes=n_classes,
                        d_model=args.d_model,
                        nhead=args.nhead,
                        num_encoder_layers=args.num_encoder_layers,
                        dim_feedforward=args.dim_feedforward,
                        dropout=args.dropout,
                        feature_dim=feature_dim)
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(f"Model parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")

    stage2_weights = get_class_weights(y_all, n_classes) if args.class_weight else None

    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', patience=2, factor=0.5)

    best_val = -1.0
    patience = args.patience
    wait = 0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_loader, opt, device,
                                 stage2_class_weights=stage2_weights,
                                 normal_stage2_weight=args.normal_stage2_weight,
                                 label_smoothing=args.label_smoothing,
                                 clip_grad_norm=args.clip_grad_norm)
        val_metrics = eval_epoch(model, val_loader, device)
        val_macro = val_metrics['macro_f1']
        print(f"Epoch {epoch:02d} | Train loss {train_loss:.4f} | Val acc {val_metrics['accuracy']:.4f} macroF1 {val_macro:.4f}")
        scheduler.step(val_macro)
        if val_macro > best_val:
            best_val = val_macro
            wait = 0
            torch.save({'model_state_dict': model.state_dict(),
                        'args': vars(args),
                        'attack_map': attack_map},
                       os.path.join(args.out_dir, 'best_model.pth'))
            print("Saved best model.")
        else:
            wait += 1
        if wait >= patience:
            print("Early stopping.")
            break

    print("Loading best model for test evaluation...")
    ck = torch.load(os.path.join(args.out_dir, 'best_model.pth'), map_location=device)
    model.load_state_dict(ck['model_state_dict'])
    test_metrics = eval_epoch(model, test_loader, device)
    print("Test metrics:", f"acc={test_metrics['accuracy']:.4f}", f"macroF1={test_metrics['macro_f1']:.4f}")
    print("Classification report (test):")
    ys = []
    preds = []
    for batch in DataLoader(test_ds, batch_size=args.batch_size, shuffle=False):
        if len(batch) == 2:
            xb, yb = batch
            feats = None
        else:
            xb, feats, yb = batch
        xb = xb.to(device)
        if feats is not None:
            feats = feats.to(device)
        s1, s2 = model(xb, feats)
        p1 = torch.argmax(s1, dim=1).cpu().numpy()
        p2 = torch.argmax(s2, dim=1).cpu().numpy()
        final = np.where(p1 == 0, 0, p2)
        ys.append(yb.numpy())
        preds.append(final)
    ys = np.concatenate(ys, axis=0)
    preds = np.concatenate(preds, axis=0)
    print(classification_report(ys, preds, zero_division=0))
    np.savez_compressed(os.path.join(args.out_dir, 'test_preds.npz'), y=ys, y_pred=preds)
    print("Saved test predictions.")

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, help='Path to sequences.npz (from generate_attacks_london.py)')
    p.add_argument('--out-dir', default='model_out_london', help='Output directory')
    p.add_argument('--epochs', default=30, type=int)
    p.add_argument('--batch-size', default=32, type=int)
    p.add_argument('--lr', default=3e-4, type=float)
    p.add_argument('--weight-decay', default=1e-5, type=float)
    p.add_argument('--d-model', default=64, type=int)
    p.add_argument('--nhead', default=4, type=int)
    p.add_argument('--num-encoder-layers', default=3, type=int)
    p.add_argument('--dim-feedforward', default=128, type=int)
    p.add_argument('--dropout', default=0.1, type=float)
    p.add_argument('--class-weight', action='store_true', help='Use inverse-freq class weights for stage2')
    p.add_argument('--clip-grad-norm', default=1.0, type=float, help='Gradient clipping max-norm (0 to disable)')
    p.add_argument('--label-smoothing', default=0.0, type=float, help='Label smoothing epsilon for stage2 (0 to disable)')
    p.add_argument('--normal-stage2-weight', default=0.1, type=float, help='Weight for normal samples in stage2 loss (prevents drift)')
    p.add_argument('--patience', default=6, type=int, help='Early stopping patience')
    args = p.parse_args()
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    main(args)