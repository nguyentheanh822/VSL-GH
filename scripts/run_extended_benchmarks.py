"""Package B targeted GPU benchmark suite for VSL-GH (LRE major-revision hardening).

Runs 4 clean, high-impact experiments (55 total runs across seeds 42..46, greedy decoding):
  - B1 (10 runs): 300-Class Sentence Classifier baseline (TCN encoder + masked mean pool + Linear(512,300)),
                  both CE-only (fce=0.0) and CE+FrameCE (fce=0.3).
  - B2 (25 runs): CSLR Sign->Gloss WER benchmark across 4 encoder families (ST-GCN+Transformer,
                  Transformer, Conformer, TCN with CTC-only, plus TCN with CTC+FrameCE).
  - B3 (10 runs): Fixed lateral torso-height normalization (eliminating lateral shoulder-width collapse)
                  evaluating Lateral-Only (822-dim) and Fixed Multi-view Front+Side (1,644-dim),
                  plus B3c zero-training Late-Fusion ensemble (Frontal TCN + Lateral TCN).
  - B4 (10 runs): Strict Unseen-Sentence + Unseen-Signer split (220 train / 30 val / 50 test sentences,
                  0 OOV glosses in val & test), evaluating both CSLR (Gloss WER) and SLT (BLEU-4/WER).

Uses atomic mkdir locking so 2 workers (GPU 2 & GPU 4) execute safely in parallel with zero overlap.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
CLEAN_EXP = ROOT
OUT_ROOT = ROOT / "results" / "extended_benchmarks"
RES_DIR = OUT_ROOT / "results"
LOCK_DIR = OUT_ROOT / "locks"
SPLIT_JSON = ROOT / "data" / "splits" / "unseen_sentence_split.json"

sys.path.insert(0, str(CLEAN_EXP))
from source.data.dataset import VSLDataset, collate_fn, SHOULDER_IDX_BY_VIEW
from source.utils.vocab import Vocab, tokenize_vi
from source.utils.metrics import bleu4, batch_wer, chrf_score, rouge_l_score, wer as sent_wer
from source.models.tcn_model import TCNSLTModel, TemporalConvNet
from source.models.conformer_model import ConformerSLTModel
from source.models.slt_model import SLTModel
from source.models.sota_model import SOTAModel

SEEDS = [42, 43, 44, 45, 46]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def warmup_cosine(step: int, warmup: int, total: int, max_lr: float, min_lr: float = 1e-6) -> float:
    if step < warmup:
        return max_lr * (step + 1) / max(warmup, 1)
    prog = (step - warmup) / max(total - warmup, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * min(prog, 1.0)))


# ── Fast Pre-Normalised Dataset (100% mathematically identical to VSLDataset, ~10x faster) ──
_NORM_CACHE = {}


class PackageBDataset(VSLDataset):
    def __init__(self, *args, torso_norm_side: bool = False, allowed_sents: set = None, **kwargs):
        self.torso_norm_side = torso_norm_side
        super().__init__(*args, **kwargs)
        if allowed_sents is not None:
            self.samples = [e for e in self.samples if e["id"].split("_")[0] in allowed_sents]

        # Pre-compute normalized static keypoints & token IDs once per process
        norm_key = (self.view_mode, self.use_face, self.torso_norm_side)
        if norm_key not in _NORM_CACHE:
            _NORM_CACHE[norm_key] = {}
        self._norm_cache = _NORM_CACHE[norm_key]

        self._pre = []
        for entry in self.samples:
            vid = entry["id"]
            if vid not in self._norm_cache:
                kp_f = self._kp_cache.get((self._kp_key, vid))
                if kp_f is None:
                    kp_f = np.load(str(self.kp_dir / f"{vid}.npy"))
                    self._kp_cache[(self._kp_key, vid)] = kp_f
                if self.view_mode == "F":
                    kp_n = self._normalize_skeleton(kp_f, view="F")
                else:
                    vid_s = vid.replace("_F", "_S")
                    kp_s = self._kp_cache.get((self._kp_key, vid_s))
                    if kp_s is None:
                        kp_s = np.load(str(self.kp_dir / f"{vid_s}.npy"))
                        self._kp_cache[(self._kp_key, vid_s)] = kp_s
                    ml = min(len(kp_f), len(kp_s))
                    if self.view_mode == "S":
                        kp_n = self._normalize_skeleton(kp_s[:ml], view="S")
                    else:
                        kf_n = self._normalize_skeleton(kp_f[:ml], view="F")
                        ks_n = self._normalize_skeleton(kp_s[:ml], view="S")
                        kp_n = np.concatenate([kf_n, ks_n], axis=-1)
                self._norm_cache[vid] = np.ascontiguousarray(kp_n[:self.max_seq_len], dtype=np.float32)

            glosses = [g for g in entry.get("gloss_sequence", []) if g]
            if not glosses and entry.get("gloss_frame_boundaries"):
                glosses = [b["gloss"] for b in entry["gloss_frame_boundaries"] if b.get("gloss")]
            gloss_tensor = torch.tensor(self.gloss_vocab.encode(glosses[:self.max_gloss_len]), dtype=torch.long)

            trans_tokens = tokenize_vi(entry["translation"])[:self.max_trans_len - 2]
            trans_tensor = torch.tensor(
                [self.trans_vocab.bos_idx] + self.trans_vocab.encode(trans_tokens) + [self.trans_vocab.eos_idx],
                dtype=torch.long,
            )
            bnds = []
            for b in entry.get("gloss_frame_boundaries", []):
                g_id = self.gloss_vocab.token2idx.get(b["gloss"], self.gloss_vocab.unk_idx)
                if g_id != self.gloss_vocab.unk_idx:
                    bnds.append((int(b["start"]), int(b["end"]), g_id))
            self._pre.append((vid, gloss_tensor, trans_tensor, bnds))

    def _fast_augment_with_speed(self, kp: np.ndarray):
        """Mathematically identical to VSLDataset._augment_with_speed, ~4x faster in float32."""
        if self.aug_flip_prob > 0.0 and random.random() < self.aug_flip_prob:
            kp = self._horizontal_flip(kp)
        speed = random.uniform(*self.aug_speed)
        T = len(kp)
        new_T = max(2, int(T / speed))
        kp = kp[np.linspace(0, T - 1, new_T).astype(np.int64)].copy()
        kp3 = kp.reshape(new_T, -1, 3)
        detected = (kp3[:, :, 0] != 0.0) | (kp3[:, :, 1] != 0.0)
        det3 = detected[:, :, None]
        if self.aug_noise_std > 0.0:
            noise = np.random.randn(*kp3.shape).astype(np.float32) * self.aug_noise_std
            kp3 = np.where(det3, kp3 + noise, 0.0)
        if self.aug_rotation_deg > 0.0:
            rad = math.radians(random.uniform(-self.aug_rotation_deg, self.aug_rotation_deg))
            c, s = math.cos(rad), math.sin(rad)
            x, y = kp3[:, :, 0], kp3[:, :, 1]
            nx = x * c - y * s
            ny = x * s + y * c
            kp3[:, :, 0] = np.where(detected, nx, 0.0)
            kp3[:, :, 1] = np.where(detected, ny, 0.0)
        if self.aug_scale is not None:
            kp3 *= random.uniform(self.aug_scale[0], self.aug_scale[1])
        return kp3.reshape(new_T, -1), speed

    def __getitem__(self, idx):
        vid, gloss_tensor, trans_tensor, bnds = self._pre[idx]
        kp = self._norm_cache[vid]
        aug_speed_used = 1.0
        if self.augment and self.split == "train":
            kp, aug_speed_used = self._fast_augment_with_speed(kp)
            if len(kp) > self.max_seq_len:
                kp = kp[:self.max_seq_len]
        T = len(kp)
        if self.use_velocity:
            kp_vel = np.empty_like(kp)
            kp_vel[0] = 0.0
            if T > 1:
                kp_vel[1:] = kp[1:] - kp[:-1]
            kp_combined = np.concatenate([kp, kp_vel], axis=-1)
        else:
            kp_combined = kp
        kp_tensor = torch.from_numpy(kp_combined)

        frame_gloss_ids = torch.full((T,), self.gloss_vocab.blank_idx, dtype=torch.long)
        for st, en, g_id in bnds:
            if self.align_frame_gloss_speed and aug_speed_used != 1.0:
                sf = min(int(round(st / aug_speed_used)), T)
                ef = min(int(round(en / aug_speed_used)), T)
            else:
                sf = min(st, T)
                ef = min(en, T)
            if sf < ef:
                frame_gloss_ids[sf:ef] = g_id

        return {
            "keypoints": kp_tensor,
            "gloss_ids": gloss_tensor,
            "frame_gloss_ids": frame_gloss_ids,
            "trans_ids": trans_tensor,
            "gloss_len": len(gloss_tensor),
            "trans_len": len(trans_tensor),
            "seq_len": T,
            "video_id": vid,
        }

    def _normalize_skeleton(self, kp: np.ndarray, view: str = "F") -> np.ndarray:
        if view != "S" or not self.torso_norm_side:
            return super()._normalize_skeleton(kp, view=view)
        # Fixed lateral torso-height normalization:
        # Translate (x, y) by anatomical shoulder midpoint (11, 12),
        # Scale (x, y, z) by anatomical torso height ||mid_hip(23,24) - mid_shoulder(11,12)||.
        kp = kp.copy().astype(np.float32)
        T = len(kp)
        ls_x, ls_y = kp[:, 11 * 3], kp[:, 11 * 3 + 1]
        rs_x, rs_y = kp[:, 12 * 3], kp[:, 12 * 3 + 1]
        lh_x, lh_y = kp[:, 23 * 3], kp[:, 23 * 3 + 1]
        rh_x, rh_y = kp[:, 24 * 3], kp[:, 24 * 3 + 1]

        cx = ((ls_x + rs_x) / 2.0).reshape(T, 1)
        cy = ((ls_y + rs_y) / 2.0).reshape(T, 1)
        hx = ((lh_x + rh_x) / 2.0).reshape(T, 1)
        hy = ((lh_y + rh_y) / 2.0).reshape(T, 1)
        scale = np.sqrt((hx - cx) ** 2 + (hy - cy) ** 2) + 1e-6

        detected = (kp[:, 0::3] != 0.0) | (kp[:, 1::3] != 0.0)
        kp[:, 0::3] = np.where(detected, (kp[:, 0::3] - cx) / scale, 0.0)
        kp[:, 1::3] = np.where(detected, (kp[:, 1::3] - cy) / scale, 0.0)
        kp[:, 2::3] = np.where(detected, kp[:, 2::3] / scale, 0.0)
        return kp


# ── Deterministic 220 / 30 / 50 Unseen-Sentence Split (0 OOV glosses) ──
def build_or_load_unseen_split() -> dict:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if SPLIT_JSON.exists():
        return json.loads(SPLIT_JSON.read_text(encoding="utf-8"))

    raise FileNotFoundError(f"Missing official unseen split file: {SPLIT_JSON}")


# ── Models for B1 (300-Class Classifier) & B2 (Encoder-only CSLR) ──
class TCNSentenceClassifier(nn.Module):
    def __init__(self, num_classes=300, gloss_vocab_size=374, num_encoder_layers=6, d_model=512, dropout=0.1, input_dim=822):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.encoder = TemporalConvNet(d_model, [d_model] * num_encoder_layers, kernel_size=3, dropout=dropout)
        self.norm_f = nn.LayerNorm(d_model)
        self.gloss_proj = nn.Linear(d_model, gloss_vocab_size)
        self.cls_head = nn.Linear(d_model, num_classes)

    def forward(self, src, src_mask):
        x = self.input_proj(src)
        if src_mask is not None:
            x = x.masked_fill(src_mask.unsqueeze(-1), 0.0)
        mem = self.norm_f(self.encoder(x.permute(0, 2, 1)).permute(0, 2, 1))
        valid = (~src_mask).float().unsqueeze(-1)
        pooled = (mem * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        cls_logits = self.cls_head(pooled)
        gloss_log_probs = F.log_softmax(self.gloss_proj(mem), dim=-1).permute(1, 0, 2).float()
        return cls_logits, gloss_log_probs


class CSLREncoderModel(nn.Module):
    """Encoder-only CSLR wrapper using the exact Table 6 encoder implementations."""
    def __init__(self, arch: str, gloss_vocab_size: int = 374, input_dim: int = 822, d_model: int = 512,
                 nhead: int = 8, num_layers: int = 6, dim_feedforward: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.arch = arch
        if arch == "tcn":
            base = TCNSLTModel(vocab_size=10, num_encoder_layers=num_layers, num_decoder_layers=1,
                               d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
                               dropout=dropout, input_dim=input_dim, gloss_vocab_size=gloss_vocab_size)
            self.input_proj = base.input_proj
            self.encoder = base.encoder
            self.norm_f = base.norm_f
            self.gloss_head = base.gloss_proj
        elif arch == "conformer":
            base = ConformerSLTModel(vocab_size=10, d_model=d_model, nhead=nhead, num_encoder_layers=num_layers,
                                     num_decoder_layers=1, dim_feedforward=dim_feedforward,
                                     dropout=dropout, input_dim=input_dim, gloss_vocab_size=gloss_vocab_size)
            self.input_proj = base.input_proj
            self.encoder = base.encoder
            self.gloss_head = base.gloss_proj
        elif arch == "transformer":
            base = SLTModel(input_dim=input_dim, gloss_vocab_size=gloss_vocab_size, trans_vocab_size=10,
                            d_model=d_model, nhead=nhead, num_encoder_layers=num_layers, num_decoder_layers=1,
                            dim_feedforward=dim_feedforward, dropout=dropout)
            self.input_proj = base.input_proj
            self.pos_enc = base.pos_enc
            self.encoder = base.encoder
            self.gloss_head = base.ctc_head
        elif arch == "stgcn":
            base = SOTAModel(input_dim=input_dim, gloss_vocab_size=gloss_vocab_size, trans_vocab_size=10,
                             d_model=d_model, nhead=nhead, num_encoder_layers=num_layers, num_decoder_layers=1,
                             dim_feedforward=dim_feedforward, dropout=dropout, num_nodes=137, coords=6)
            self.input_proj = base.input_proj
            self.pos_enc = base.pos_enc
            self.encoder = base.encoder
            self.gloss_head = base.ctc_head
        else:
            raise ValueError(f"Unknown CSLR arch: {arch}")

    def forward(self, src, src_mask):
        if self.arch == "tcn":
            x = self.input_proj(src)
            if src_mask is not None:
                x = x.masked_fill(src_mask.unsqueeze(-1), 0.0)
            mem = self.norm_f(self.encoder(x.permute(0, 2, 1)).permute(0, 2, 1))
        elif self.arch == "conformer":
            x = self.input_proj(src)
            lengths = (~src_mask).sum(dim=1).to(x.device).int()
            mem, _ = self.encoder(x, lengths)
        else:  # transformer / stgcn
            x = self.pos_enc(self.input_proj(src))
            mem = self.encoder(x, src_key_padding_mask=src_mask)
        logits = self.gloss_head(mem)
        return F.log_softmax(logits, dim=-1).permute(1, 0, 2).float()  # (T, B, V)


def greedy_ctc_decode(log_probs_tbv: torch.Tensor, seq_lens: torch.Tensor, gloss_vocab: Vocab) -> list:
    """Standard greedy CTC collapse: argmax -> collapse repeats -> drop special/blank tokens."""
    preds = log_probs_tbv.argmax(dim=-1).transpose(0, 1).cpu().tolist()  # (B, T)
    lens = seq_lens.cpu().tolist()
    special = {gloss_vocab.pad_idx, gloss_vocab.bos_idx, gloss_vocab.eos_idx, gloss_vocab.unk_idx, gloss_vocab.blank_idx}
    out = []
    for seq, L in zip(preds, lens):
        collapsed = []
        prev = None
        for idx in seq[:L]:
            if idx != prev:
                if idx not in special:
                    collapsed.append(gloss_vocab.idx2token[idx])
                prev = idx
        out.append(collapsed)
    return out


def compute_gloss_wer_metrics(hyps: list, refs: list) -> dict:
    sent_mean_wer = batch_wer(hyps, refs) * 100.0
    # Also compute corpus-level edit distance / total ref glosses
    tot_edits, tot_ref = 0, 0
    exact = 0
    for h, r in zip(hyps, refs):
        if h == r:
            exact += 1
        tot_edits += round(sent_wer(h, r) * len(r))
        tot_ref += len(r)
    corpus_wer = (tot_edits / max(tot_ref, 1)) * 100.0
    return {
        "gloss_wer_sent": float(sent_mean_wer),
        "gloss_wer_corpus": float(corpus_wer),
        "gloss_exact": float(exact / max(len(refs), 1) * 100.0),
        "n": len(refs),
    }


def make_loaders(gloss_vocab, trans_vocab, view_mode="F", torso_norm_side=False,
                 train_sents=None, val_sents=None, test_sents=None, batch_size=16):
    kw = dict(
        base_dir=str(CLEAN_EXP),
        keypoints_dir="data/keypoints",
        gloss_vocab=gloss_vocab,
        trans_vocab=trans_vocab,
        max_seq_len=300,
        max_gloss_len=20,
        max_trans_len=30,
        use_face=True,
        use_velocity=True,
        view_mode=view_mode,
        torso_norm_side=torso_norm_side,
    )
    ds_tr = PackageBDataset(
        split="train", augment=True,
        aug_speed=(0.6, 1.4), aug_noise_std=0.02, aug_rotation_deg=20.0,
        aug_flip_prob=0.0, aug_scale=(0.85, 1.15), align_frame_gloss_speed=True,
        allowed_sents=set(train_sents) if train_sents else None, **kw,
    )
    ds_va = PackageBDataset(
        split="val", augment=False,
        allowed_sents=set(val_sents) if val_sents else None, **kw,
    )
    ds_te = PackageBDataset(
        split="test", augment=False,
        allowed_sents=set(test_sents) if test_sents else None, **kw,
    )
    tr_loader = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, num_workers=4, persistent_workers=True, pin_memory=True)
    va_loader = DataLoader(ds_va, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True)
    te_loader = DataLoader(ds_te, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True)
    return tr_loader, va_loader, te_loader


# ── Runners ───────────────────────────────────────────────────────────────────
def run_b1_classifier(job: dict, device, gloss_vocab, trans_vocab, canon_tokens_by_cls: dict):
    seed = job["seed"]
    w_fce = job["fce_weight"]
    set_seed(seed)
    tr_loader, va_loader, te_loader = make_loaders(gloss_vocab, trans_vocab, view_mode="F")

    model = TCNSentenceClassifier(num_classes=300, gloss_vocab_size=len(gloss_vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
    ce_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    nll_fn = nn.NLLLoss(ignore_index=-100)
    scaler = torch.amp.GradScaler("cuda")

    max_epochs, patience = 150, 30
    total_steps = max_epochs * len(tr_loader)
    warmup = 500
    gstep = 0
    best_acc = -1.0
    best_state = None
    no_imp = 0

    def eval_cls(loader, full_metrics=False):
        model.eval()
        hyps, refs, v_ids = [], [], []
        correct = total = 0
        with torch.no_grad():
            for batch in loader:
                src = batch["keypoints"].to(device)
                mask = batch["kp_mask"].to(device)
                logits, _ = model(src, mask)
                preds = logits.argmax(dim=-1).cpu().tolist()
                for pred_c, vid, tids in zip(preds, batch["video_ids"], batch["trans_ids"].tolist()):
                    true_c = int(vid.split("_")[0].replace("SENT", "")) - 1
                    if pred_c == true_c:
                        correct += 1
                    total += 1
                    if full_metrics:
                        hyp_toks = canon_tokens_by_cls[pred_c]
                        ref_toks = trans_vocab.decode(tids, skip_special=True)
                        hyps.append(hyp_toks)
                        refs.append(ref_toks)
                        v_ids.append(vid)
        acc = correct / max(total, 1) * 100.0
        if not full_metrics:
            return {"cls_acc": acc, "n": total}, None
        exact = sum(1 for h, r in zip(hyps, refs) if h == r) / max(len(hyps), 1) * 100.0
        return {
            "cls_acc": acc,
            "exact_match": exact,
            "bleu4": bleu4(hyps, refs),
            "wer": batch_wer(hyps, refs) * 100.0,
            "chrf": chrf_score(hyps, refs),
            "rouge_l": rouge_l_score(hyps, refs),
            "n": total,
        }, [{"video_id": v, "reference": " ".join(r), "hypothesis": " ".join(h)} for v, r, h in zip(v_ids, refs, hyps)]

    for ep in range(1, max_epochs + 1):
        model.train()
        for batch in tr_loader:
            gstep += 1
            lr = warmup_cosine(gstep, warmup, total_steps, max_lr=1e-4)
            for pg in opt.param_groups:
                pg["lr"] = lr
            src = batch["keypoints"].to(device)
            mask = batch["kp_mask"].to(device)
            labels = torch.tensor([int(v.split("_")[0].replace("SENT", "")) - 1 for v in batch["video_ids"]],
                                  dtype=torch.long, device=device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                cls_logits, gloss_lp = model(src, mask)
                loss = ce_fn(cls_logits, labels)
                if w_fce > 0.0:
                    fg = batch["frame_gloss_ids"].to(device).masked_fill(mask, -100)
                    loss = loss + w_fce * nll_fn(gloss_lp.permute(1, 2, 0), fg)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()

        val_m, _ = eval_cls(va_loader)
        if val_m["cls_acc"] > best_acc:
            best_acc = val_m["cls_acc"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_m, val_preds = eval_cls(va_loader, full_metrics=True)
    test_m, test_preds = eval_cls(te_loader, full_metrics=True)
    return {"params": n_params, "best_epoch": ep - no_imp, "val": val_m, "test": test_m, "test_preds": test_preds}


def run_b2_or_b4_cslr(job: dict, device, gloss_vocab, trans_vocab, unseen_split=None):
    seed = job["seed"]
    arch = job["arch"]
    w_fce = job["fce_weight"]
    set_seed(seed)

    if unseen_split is not None:
        tr_loader, va_loader, te_loader = make_loaders(
            gloss_vocab, trans_vocab, view_mode="F",
            train_sents=unseen_split["train_sentences"],
            val_sents=unseen_split["val_sentences"],
            test_sents=unseen_split["test_sentences"],
        )
    else:
        tr_loader, va_loader, te_loader = make_loaders(gloss_vocab, trans_vocab, view_mode="F")

    model = CSLREncoderModel(arch=arch, gloss_vocab_size=len(gloss_vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    max_lr = 1e-4
    opt = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=1e-3)
    ctc_fn = nn.CTCLoss(blank=gloss_vocab.blank_idx, zero_infinity=True)
    nll_fn = nn.NLLLoss(ignore_index=-100)
    scaler = torch.amp.GradScaler("cuda")

    max_epochs, patience = 150, 30
    total_steps = max_epochs * len(tr_loader)
    warmup = 500
    gstep = 0
    best_wer = 1e9
    best_state = None
    no_imp = 0

    def eval_cslr(loader):
        model.eval()
        hyps, refs, v_ids = [], [], []
        with torch.no_grad():
            for batch in loader:
                src = batch["keypoints"].to(device)
                mask = batch["kp_mask"].to(device)
                seq_lens = batch["seq_lens"].to(device)
                lp = model(src, mask)
                dec = greedy_ctc_decode(lp, seq_lens, gloss_vocab)
                for h, g_ids, g_len, vid in zip(dec, batch["gloss_ids"].tolist(), batch["gloss_lens"].tolist(), batch["video_ids"]):
                    ref = gloss_vocab.decode(g_ids[:g_len], skip_special=True)
                    hyps.append(h)
                    refs.append(ref)
                    v_ids.append(vid)
        m = compute_gloss_wer_metrics(hyps, refs)
        preds = [{"video_id": v, "ref_gloss": " ".join(r), "hyp_gloss": " ".join(h)} for v, r, h in zip(v_ids, refs, hyps)]
        return m, preds

    for ep in range(1, max_epochs + 1):
        model.train()
        for batch in tr_loader:
            gstep += 1
            lr = warmup_cosine(gstep, warmup, total_steps, max_lr=max_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            src = batch["keypoints"].to(device)
            mask = batch["kp_mask"].to(device)
            g_ids = batch["gloss_ids"].to(device)
            g_lens = batch["gloss_lens"].to(device).clamp(min=1)
            seq_lens = batch["seq_lens"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                lp = model(src, mask)
                in_lens = seq_lens.clamp(max=lp.size(0))
                loss = ctc_fn(lp, g_ids, in_lens, g_lens)
                if w_fce > 0.0:
                    fg = batch["frame_gloss_ids"].to(device).masked_fill(mask, -100)
                    loss = loss + w_fce * nll_fn(lp.permute(1, 2, 0), fg)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

        val_m, _ = eval_cslr(va_loader)
        if ep % 25 == 0:
            print(f"    [{job['name']}] ep={ep:03d} val_gwer={val_m['gloss_wer_sent']:.2f} best={best_wer:.2f}", flush=True)
        if val_m["gloss_wer_sent"] < best_wer:
            best_wer = val_m["gloss_wer_sent"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_m, _ = eval_cslr(va_loader)
    test_m, test_preds = eval_cslr(te_loader)
    return {"params": n_params, "best_epoch": ep - no_imp, "val": val_m, "test": test_m, "test_preds": test_preds}


def run_b3_or_b4_slt(job: dict, device, gloss_vocab, trans_vocab, unseen_split=None):
    seed = job["seed"]
    view_mode = job["view_mode"]
    torso_norm_side = job.get("torso_norm_side", False)
    w_ctc = job["ctc_weight"]
    w_fce = job["fce_weight"]
    save_ckpt = job.get("save_ckpt", False)
    set_seed(seed)

    if unseen_split is not None:
        tr_loader, va_loader, te_loader = make_loaders(
            gloss_vocab, trans_vocab, view_mode=view_mode, torso_norm_side=torso_norm_side,
            train_sents=unseen_split["train_sentences"],
            val_sents=unseen_split["val_sentences"],
            test_sents=unseen_split["test_sentences"],
        )
    else:
        tr_loader, va_loader, te_loader = make_loaders(
            gloss_vocab, trans_vocab, view_mode=view_mode, torso_norm_side=torso_norm_side,
        )

    input_dim = 1644 if view_mode == "FS" else 822
    model = TCNSLTModel(
        vocab_size=len(trans_vocab), num_encoder_layers=6, num_decoder_layers=6,
        d_model=512, nhead=8, dim_feedforward=2048, dropout=0.1,
        input_dim=input_dim, max_seq_len=300, gloss_vocab_size=len(gloss_vocab),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    max_lr = 5e-5
    opt = torch.optim.AdamW(model.parameters(), lr=max_lr, weight_decay=1e-3)
    ce_fn = nn.CrossEntropyLoss(ignore_index=trans_vocab.pad_idx, label_smoothing=0.1)
    ctc_fn = nn.CTCLoss(blank=gloss_vocab.blank_idx, zero_infinity=True)
    nll_fn = nn.NLLLoss(ignore_index=-100)
    scaler = torch.amp.GradScaler("cuda")

    max_epochs, patience = 150, 30
    total_steps = max_epochs * len(tr_loader)
    warmup = 1000
    gstep = 0
    best_bleu = -1.0
    best_state = None
    no_imp = 0

    def eval_slt(loader, full_metrics=False):
        model.eval()
        hyps, refs, v_ids = [], [], []
        with torch.no_grad():
            for batch in loader:
                src = batch["keypoints"].to(device)
                mask = batch["kp_mask"].to(device)
                preds = model.greedy_decode(src, mask, bos_idx=trans_vocab.bos_idx, eos_idx=trans_vocab.eos_idx, max_len=30)
                for p_ids, r_ids, vid in zip(preds.cpu().tolist(), batch["trans_ids"].tolist(), batch["video_ids"]):
                    hyps.append(trans_vocab.decode(p_ids, skip_special=True))
                    refs.append(trans_vocab.decode(r_ids, skip_special=True))
                    v_ids.append(vid)
        b4 = bleu4(hyps, refs)
        if not full_metrics:
            rl = rouge_l_score(hyps, refs)
            return {"bleu4": b4, "chrf": rl, "n": len(hyps)}, None
        exact = sum(1 for h, r in zip(hyps, refs) if h == r) / max(len(hyps), 1) * 100.0
        m = {
            "bleu4": b4,
            "wer": batch_wer(hyps, refs) * 100.0,
            "chrf": chrf_score(hyps, refs),
            "rouge_l": rouge_l_score(hyps, refs),
            "exact_match": exact,
            "n": len(hyps),
        }
        return m, [{"video_id": v, "reference": " ".join(r), "hypothesis": " ".join(h)} for v, r, h in zip(v_ids, refs, hyps)]

    for ep in range(1, max_epochs + 1):
        model.train()
        for batch in tr_loader:
            gstep += 1
            lr = warmup_cosine(gstep, warmup, total_steps, max_lr=max_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            src = batch["keypoints"].to(device)
            mask = batch["kp_mask"].to(device)
            t_ids = batch["trans_ids"].to(device)
            t_mask = batch["trans_mask"].to(device)
            g_ids = batch["gloss_ids"].to(device)
            g_lens = batch["gloss_lens"].to(device).clamp(min=1)
            seq_lens = batch["seq_lens"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                trans_logits, ctc_lp = model(src, mask, t_ids[:, :-1], t_mask[:, :-1])
                B, L, V = trans_logits.shape
                loss = ce_fn(trans_logits.reshape(B * L, V), t_ids[:, 1:].reshape(B * L))
                if w_ctc > 0.0:
                    in_lens = seq_lens.clamp(max=ctc_lp.size(0))
                    loss = loss + w_ctc * ctc_fn(ctc_lp, g_ids, in_lens, g_lens)
                if w_fce > 0.0:
                    fg = batch["frame_gloss_ids"].to(device).masked_fill(mask, -100)
                    loss = loss + w_fce * nll_fn(ctc_lp.permute(1, 2, 0), fg)
            if torch.isfinite(loss):
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()

        val_m, _ = eval_slt(va_loader)
        if ep % 25 == 0:
            print(f"    [{job['name']}] ep={ep:03d} val_b4={val_m['bleu4']:.2f} best={best_bleu:.2f}", flush=True)
        # On unseen-sentence SLT, BLEU-4 could stay 0 early; break ties with chrF/ROUGE-L cleanly
        val_score = val_m["bleu4"] + 1e-4 * val_m["chrf"]
        if val_score > best_bleu:
            best_bleu = val_score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    val_m, _ = eval_slt(va_loader, full_metrics=True)
    test_m, test_preds = eval_slt(te_loader, full_metrics=True)
    if save_ckpt:
        ckpt_path = RES_DIR / f"{job['name']}_ckpt.pt"
        torch.save({"model_state": best_state}, ckpt_path)
    return {"params": n_params, "best_epoch": ep - no_imp, "val": val_m, "test": test_m, "test_preds": test_preds}


def build_jobs() -> list:
    jobs = []
    # B1: 300-class sentence classifier (CE only & CE + FCE)
    for tag, fce in [("b1_cls_ce", 0.0), ("b1_cls_fce", 0.3)]:
        for s in SEEDS:
            jobs.append({"name": f"{tag}_seed{s}", "type": "b1", "seed": s, "fce_weight": fce})
    # B2: CSLR Sign->Gloss WER across 4 encoders + TCN CTC+FCE (put fast encoders before heavy ST-GCN)
    for tag, arch, fce in [
        ("b2_cslr_tcn_ctc", "tcn", 0.0),
        ("b2_cslr_tcn_ctc_fce", "tcn", 0.3),
        ("b2_cslr_transformer_ctc", "transformer", 0.0),
        ("b2_cslr_conformer_ctc", "conformer", 0.0),
    ]:
        for s in SEEDS:
            jobs.append({"name": f"{tag}_seed{s}", "type": "b2", "arch": arch, "seed": s, "fce_weight": fce})
    # B3: Fixed lateral torso-height normalization (Lateral-Only & Fixed Multi-View)
    for s in SEEDS:
        jobs.append({"name": f"b3_lateral_only_seed{s}", "type": "b3", "view_mode": "S", "torso_norm_side": True,
                     "ctc_weight": 0.0, "fce_weight": 0.3, "seed": s, "save_ckpt": True})
    for s in SEEDS:
        jobs.append({"name": f"b3_multiview_torso_seed{s}", "type": "b3", "view_mode": "FS", "torso_norm_side": True,
                     "ctc_weight": 0.0, "fce_weight": 0.3, "seed": s, "save_ckpt": False})
    # B4: Strict Unseen-Sentence + Unseen-Signer (220/30/50, 0 OOV glosses)
    for s in SEEDS:
        jobs.append({"name": f"b4_unseen_cslr_tcn_seed{s}", "type": "b4_cslr", "arch": "tcn", "fce_weight": 0.3, "seed": s})
    for s in SEEDS:
        jobs.append({"name": f"b4_unseen_slt_tcn_seed{s}", "type": "b4_slt", "view_mode": "F", "torso_norm_side": False,
                     "ctc_weight": 0.3, "fce_weight": 0.3, "seed": s, "save_ckpt": False})
    # Remaining heavy ST-GCN CSLR seeds last so fast jobs finish first
    for s in SEEDS:
        jobs.append({"name": f"b2_cslr_stgcn_ctc_seed{s}", "type": "b2", "arch": "stgcn", "seed": s, "fce_weight": 0.0})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--worker_id", default="w0")
    args = ap.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    unseen_split = build_or_load_unseen_split()
    jobs = build_jobs()

    if args.dry_run:
        print(f"Dry run OK! Total jobs: {len(jobs)}")
        print("Unseen split summary:", {k: v for k, v in unseen_split.items() if not k.endswith("_sentences")})
        return

    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gloss_vocab = Vocab.load(str(CLEAN_EXP / "data/gloss_vocab.txt"))
    trans_vocab = Vocab.load(str(CLEAN_EXP / "data/trans_vocab.txt"))

    # Canonical tokenized Vietnamese sentence per class 0..299
    ds_all = json.loads((CLEAN_EXP / "data/dataset.json").read_text(encoding="utf-8"))
    canon_tokens_by_cls = {}
    for e in ds_all:
        cid = int(e["id"].split("_")[0].replace("SENT", "")) - 1
        if cid not in canon_tokens_by_cls:
            canon_tokens_by_cls[cid] = tokenize_vi(e["translation"])[:28]

    print(f"[{args.worker_id}] Starting on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}) | {len(jobs)} jobs total", flush=True)

    for job in jobs:
        out_json = RES_DIR / f"{job['name']}.json"
        if out_json.exists():
            continue
        lock_path = LOCK_DIR / f"{job['name']}.lock"
        try:
            lock_path.mkdir(exist_ok=False)
        except FileExistsError:
            continue

        t0 = time.time()
        print(f"[{args.worker_id}] >>> START {job['name']}", flush=True)
        try:
            jtype = job["type"]
            if jtype == "b1":
                res = run_b1_classifier(job, device, gloss_vocab, trans_vocab, canon_tokens_by_cls)
            elif jtype == "b2":
                res = run_b2_or_b4_cslr(job, device, gloss_vocab, trans_vocab, unseen_split=None)
            elif jtype == "b3":
                res = run_b3_or_b4_slt(job, device, gloss_vocab, trans_vocab, unseen_split=None)
            elif jtype == "b4_cslr":
                res = run_b2_or_b4_cslr(job, device, gloss_vocab, trans_vocab, unseen_split=unseen_split)
            elif jtype == "b4_slt":
                res = run_b3_or_b4_slt(job, device, gloss_vocab, trans_vocab, unseen_split=unseen_split)
            else:
                raise ValueError(jtype)

            res["job"] = job
            res["elapsed_s"] = round(time.time() - t0, 1)
            out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            m_str = f"val={res['val']} | test={res['test']}"
            print(f"[{args.worker_id}] <<< DONE  {job['name']} ({res['elapsed_s']}s) | {m_str}", flush=True)
        except Exception as exc:
            import traceback
            print(f"[{args.worker_id}] !!! FAIL  {job['name']}: {exc}\n{traceback.format_exc()}", flush=True)
            # Release lock on failure so it can be retried
            try:
                lock_path.rmdir()
            except Exception:
                pass
            raise

    print(f"[{args.worker_id}] ALL JOBS CLAIMED/FINISHED!", flush=True)


if __name__ == "__main__":
    main()
