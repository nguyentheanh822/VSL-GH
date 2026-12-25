"""Round-2 targeted GPU experiments (all fast, ~15 min total on 2 idle GPUs):
  1. --mode ff_ensemble (20s, zero training):
       Frontal + Frontal (2-seed ensemble) control pairing saved t6_tcn_seed{42..46} checkpoints
       on cyclic pairs [(42,43), (43,44), (44,45), (45,46), (46,42)] to isolate ensembling vs
       multi-view complementarity in B3c Late-Fusion (A1.1).
  2. --mode aligned_early_mv (5 seeds, ~12 min):
       Early Multi-view TCN with unified 133-joint subset ([0-8, 11-20, 23-24] 21 upper-body/hip
       pose joints + 70 face + 42 hands = 798-dim/view), torso-height lateral normalization, and
       SEPARATE view-specific projections (proj_f, proj_s) (A1.2).
  3. --mode unseen_conformer_cslr (5 seeds, ~8 min):
       Conformer (CTC) CSLR on the strict 220/30/50 unseen-sentence, unseen-signer split (A1.5).
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
CLEAN_EXP = ROOT
PKGB_DIR = ROOT / "results" / "extended_benchmarks"
OUT_DIR = PKGB_DIR / "round2_results"
SPLIT_JSON = ROOT / "data" / "splits" / "unseen_sentence_split.json"

sys.path.insert(0, str(CLEAN_EXP))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from source.data.dataset import VSLDataset, collate_fn
from source.models.tcn_model import TCNSLTModel, TemporalConvNet, PositionalEncoding
from source.utils.vocab import Vocab, tokenize_vi
from source.utils.metrics import bleu4, batch_wer, chrf_score, rouge_l_score, wer as sent_wer
from run_extended_benchmarks import (
    PackageBDataset, CSLREncoderModel, SEEDS, set_seed, warmup_cosine,
    greedy_ctc_decode, compute_gloss_wer_metrics,
)

# Exact 21 shared upper-body/hip pose indices (MediaPipe 0-8, 11-20, 23-24):
# Frontal pose (25) = [0..8, 11..20, 23..28] -> shared positions are 0..20
# Lateral pose (25) = [0..24]                -> shared positions are [0..8, 11..20, 23, 24]
SHARED_POSE_F = list(range(21))
SHARED_POSE_S = list(range(0, 9)) + list(range(11, 21)) + [23, 24]
assert len(SHARED_POSE_F) == 21 and len(SHARED_POSE_S) == 21


def build_joint_coord_cols(pose_indices):
    """Given 21 pose indices out of 25, keep those 21 pose joints + all 112 face/hand joints (25..136)."""
    joint_idx = list(pose_indices) + list(range(25, 137))
    assert len(joint_idx) == 133
    cols = []
    for j in joint_idx:
        cols.extend([3 * j, 3 * j + 1, 3 * j + 2])
    return np.array(cols, dtype=np.int64)


COLS_F_133 = build_joint_coord_cols(SHARED_POSE_F)
COLS_S_133 = build_joint_coord_cols(SHARED_POSE_S)


# ── 1. R2-A1.1: Frontal + Frontal 2-seed ensemble control (zero training) ─────
@torch.no_grad()
def ff_greedy_decode(m1, m2, src, mask, alpha, bos_idx, eos_idx, max_len=30):
    mem1 = m1._encode(src, mask)
    mem2 = m2._encode(src, mask)
    B = src.size(0)
    device = src.device
    ys = torch.full((B, 1), bos_idx, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    for _ in range(max_len):
        causal = m1.generate_square_subsequent_mask(ys.size(1)).to(device)
        o1 = m1.decoder(m1.pos_encoder(m1.tgt_emb(ys)), mem1, tgt_mask=causal, memory_key_padding_mask=mask)
        o2 = m2.decoder(m2.pos_encoder(m2.tgt_emb(ys)), mem2, tgt_mask=causal, memory_key_padding_mask=mask)
        p = alpha * F.softmax(m1.output_proj(o1[:, -1]), dim=-1) + (1.0 - alpha) * F.softmax(m2.output_proj(o2[:, -1]), dim=-1)
        nt = p.argmax(dim=-1)
        nt = torch.where(finished, torch.full_like(nt, eos_idx), nt)
        ys = torch.cat([ys, nt.unsqueeze(1)], dim=1)
        finished = finished | (nt == eos_idx)
        if finished.all():
            break
    return ys[:, 1:]


def run_ff_ensemble(device):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gloss_vocab = Vocab.load(str(CLEAN_EXP / "data/gloss_vocab.txt"))
    trans_vocab = Vocab.load(str(CLEAN_EXP / "data/trans_vocab.txt"))
    kw = dict(base_dir=str(CLEAN_EXP), keypoints_dir="data/keypoints",
              gloss_vocab=gloss_vocab, trans_vocab=trans_vocab,
              max_seq_len=300, max_gloss_len=20, max_trans_len=30,
              use_face=True, use_velocity=True, view_mode="F", augment=False)
    ds_va = PackageBDataset(split="val", **kw)
    ds_te = PackageBDataset(split="test", **kw)
    va_l = DataLoader(ds_va, batch_size=64, shuffle=False, collate_fn=collate_fn)
    te_l = DataLoader(ds_te, batch_size=64, shuffle=False, collate_fn=collate_fn)

    models = {}
    for s in SEEDS:
        m = TCNSLTModel(len(trans_vocab), 6, 6, 512, 8, 2048, 0.1, 822, 300, len(gloss_vocab)).to(device)
        ck = torch.load(CLEAN_EXP / f"results/benchmark/table6/tcn/seed{s}/checkpoint_best.pt", map_location=device, weights_only=False)
        m.load_state_dict(ck["model_state"])
        m.eval()
        models[s] = m

    pairs = [(42, 43), (43, 44), (44, 45), (45, 46), (46, 42)]

    def eval_pair(m1, m2, loader, alpha):
        hyps, refs, vids = [], [], []
        for b in loader:
            preds = ff_greedy_decode(m1, m2, b["keypoints"].to(device), b["kp_mask"].to(device),
                                     alpha, trans_vocab.bos_idx, trans_vocab.eos_idx, max_len=30)
            for p_ids, r_ids, vid in zip(preds.cpu().tolist(), b["trans_ids"].tolist(), b["video_ids"]):
                hyps.append(trans_vocab.decode(p_ids, skip_special=True))
                refs.append(trans_vocab.decode(r_ids, skip_special=True))
                vids.append(vid)
        exact = sum(1 for h, r in zip(hyps, refs) if h == r) / len(hyps) * 100.0
        m = {
            "bleu4": bleu4(hyps, refs),
            "wer": batch_wer(hyps, refs) * 100.0,
            "chrf": chrf_score(hyps, refs),
            "rouge_l": rouge_l_score(hyps, refs),
            "exact_match": exact,
            "n": len(hyps),
        }
        pr = [{"video_id": v, "reference": " ".join(r), "hypothesis": " ".join(h)} for v, r, h in zip(vids, refs, hyps)]
        return m, pr

    # Equal-weight 0.5/0.5 (natural symmetric 2-seed Frontal+Frontal ensemble) AND Val sweep {0.5, 0.6, 0.7, 0.75}
    out = {"pairs": [f"{a}+{b}" for a, b in pairs], "val_by_alpha": {}, "test_alpha_0.5": {}, "test_preds_alpha_0.5": {}}
    for alpha in [0.5, 0.6, 0.7, 0.75]:
        per_p = {}
        for a, b in pairs:
            m, _ = eval_pair(models[a], models[b], va_l, alpha)
            per_p[f"{a}+{b}"] = m
        vals = [per_p[f"{a}+{b}"]["bleu4"] for a, b in pairs]
        out["val_by_alpha"][str(alpha)] = {
            "val_bleu4_mean": float(np.mean(vals)), "val_bleu4_sd": float(np.std(vals, ddof=1)), "per_pair": per_p,
        }
        print(f"FF Val S05 alpha={alpha}: BLEU-4 = {np.mean(vals):.2f} ± {np.std(vals, ddof=1):.2f}", flush=True)

    # Evaluate test S06 at alpha=0.5 (and also best val alpha if different)
    best_a = max([0.5, 0.6, 0.7, 0.75], key=lambda a: out["val_by_alpha"][str(a)]["val_bleu4_mean"])
    out["best_val_alpha"] = best_a
    for eval_a in sorted({0.5, best_a}):
        per_t, preds_t = {}, {}
        for a, b in pairs:
            m, pr = eval_pair(models[a], models[b], te_l, eval_a)
            per_t[f"{a}+{b}"] = m
            preds_t[f"{a}+{b}"] = pr
        b4s = [per_t[f"{a}+{b}"]["bleu4"] for a, b in pairs]
        wers = [per_t[f"{a}+{b}"]["wer"] for a, b in pairs]
        exs = [per_t[f"{a}+{b}"]["exact_match"] for a, b in pairs]
        chrs = [per_t[f"{a}+{b}"]["chrf"] for a, b in pairs]
        rls = [per_t[f"{a}+{b}"]["rouge_l"] for a, b in pairs]
        print(f"FF Test S06 alpha={eval_a}: BLEU-4={np.mean(b4s):.2f}±{np.std(b4s,ddof=1):.2f} | WER={np.mean(wers):.2f}±{np.std(wers,ddof=1):.2f} | chrF={np.mean(chrs):.2f}±{np.std(chrs,ddof=1):.2f} | RL={np.mean(rls):.2f}±{np.std(rls,ddof=1):.2f} | Exact={np.mean(exs):.2f}±{np.std(exs,ddof=1):.2f}", flush=True)
        out[f"test_alpha_{eval_a}"] = per_t
        out[f"test_preds_alpha_{eval_a}"] = preds_t

    (OUT_DIR / "r2_ff_ensemble.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved r2_ff_ensemble.json", flush=True)


# ── 2. R2-A1.2: Aligned 133-Joint Early Multi-View with Separate View Projections ─
_ALIGNED_CACHE = {}


class AlignedDualViewDataset(PackageBDataset):
    """Normalized frontal (shoulder-width) + lateral (torso-height) mapped to the EXACT same
    133 anatomical landmarks (21 shared upper-body/hip pose + 70 face + 42 hands = 399 pos/view),
    yielding 798-dim per view (pos + vel) concatenated -> 1,596-dim."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, view_mode="FS", torso_norm_side=True, **kwargs)
        # Override _norm_cache entries with aligned 133-joint slices (399 + 399 = 798 pos dims)
        for entry in self.samples:
            vid = entry["id"]
            if vid not in _ALIGNED_CACHE:
                full = self._norm_cache[vid]  # (T, 822) = [411 F | 411 S]
                kf = full[:, :411][:, COLS_F_133]  # (T, 399)
                ks = full[:, 411:][:, COLS_S_133]  # (T, 399)
                _ALIGNED_CACHE[vid] = np.ascontiguousarray(np.concatenate([kf, ks], axis=-1), dtype=np.float32)

    def __getitem__(self, idx):
        vid, gloss_tensor, trans_tensor, bnds = self._pre[idx]
        kp = _ALIGNED_CACHE[vid]  # (T, 798) = [399 F | 399 S]
        aug_speed_used = 1.0
        if self.augment and self.split == "train":
            kp, aug_speed_used = self._fast_augment_with_speed(kp)
            if len(kp) > self.max_seq_len:
                kp = kp[:self.max_seq_len]
        T = len(kp)
        kp_f, kp_s = kp[:, :399], kp[:, 399:]
        vf = np.zeros_like(kp_f)
        vs = np.zeros_like(kp_s)
        if T > 1:
            vf[1:] = kp_f[1:] - kp_f[:-1]
            vs[1:] = kp_s[1:] - kp_s[:-1]
        # Layout: [F_pos(399), F_vel(399), S_pos(399), S_vel(399)] -> (T, 1596)
        kp_combined = np.concatenate([kp_f, vf, kp_s, vs], axis=-1)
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


class SeparateProjDualViewTCN(TCNSLTModel):
    """Early Multi-View TCN with view-specific input projections (proj_f, proj_s: 798 -> 512)
    followed by channel concatenation + linear fusion (1024 -> 512)."""
    def __init__(self, vocab_size, gloss_vocab_size, per_view_dim=798, d_model=512, dropout=0.1):
        super().__init__(
            vocab_size=vocab_size, num_encoder_layers=6, num_decoder_layers=6,
            d_model=d_model, nhead=8, dim_feedforward=2048, dropout=dropout,
            input_dim=per_view_dim, max_seq_len=300, gloss_vocab_size=gloss_vocab_size,
        )
        self.per_view_dim = per_view_dim
        self.proj_f = self.input_proj
        self.proj_s = nn.Sequential(
            nn.Linear(per_view_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )
        self.view_fusion = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
        )

    def _encode(self, src, src_mask):
        src_f = src[:, :, :self.per_view_dim]
        src_s = src[:, :, self.per_view_dim:]
        src_emb = self.view_fusion(torch.cat([self.proj_f(src_f), self.proj_s(src_s)], dim=-1))
        if src_mask is not None:
            src_emb = src_emb.masked_fill(src_mask.unsqueeze(-1), 0.0)
        memory = self.encoder(src_emb.permute(0, 2, 1)).permute(0, 2, 1)
        return self.norm_f(memory)


def run_aligned_early_mv(device):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gloss_vocab = Vocab.load(str(CLEAN_EXP / "data/gloss_vocab.txt"))
    trans_vocab = Vocab.load(str(CLEAN_EXP / "data/trans_vocab.txt"))

    kw = dict(base_dir=str(CLEAN_EXP), keypoints_dir="data/keypoints",
              gloss_vocab=gloss_vocab, trans_vocab=trans_vocab,
              max_seq_len=300, max_gloss_len=20, max_trans_len=30,
              use_face=True, use_velocity=True)
    ds_tr = AlignedDualViewDataset(
        split="train", augment=True,
        aug_speed=(0.6, 1.4), aug_noise_std=0.02, aug_rotation_deg=20.0,
        aug_flip_prob=0.0, aug_scale=(0.85, 1.15), align_frame_gloss_speed=True, **kw,
    )
    ds_va = AlignedDualViewDataset(split="val", augment=False, **kw)
    ds_te = AlignedDualViewDataset(split="test", augment=False, **kw)
    tr_loader = DataLoader(ds_tr, batch_size=16, shuffle=True, collate_fn=collate_fn, num_workers=4, persistent_workers=True, pin_memory=True)
    va_loader = DataLoader(ds_va, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True)
    te_loader = DataLoader(ds_te, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True)

    for seed in SEEDS:
        out_p = OUT_DIR / f"r2_aligned_early_mv_seed{seed}.json"
        if out_p.exists():
            continue
        t0 = time.time()
        set_seed(seed)
        model = SeparateProjDualViewTCN(len(trans_vocab), len(gloss_vocab), per_view_dim=798).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-3)
        ce_fn = nn.CrossEntropyLoss(ignore_index=trans_vocab.pad_idx, label_smoothing=0.1)
        nll_fn = nn.NLLLoss(ignore_index=-100)
        scaler = torch.amp.GradScaler("cuda")

        max_epochs, patience = 150, 30
        total_steps = max_epochs * len(tr_loader)
        gstep, best_bleu, best_state, no_imp = 0, -1.0, None, 0

        def eval_slt(loader, full=False):
            model.eval()
            hyps, refs, vids = [], [], []
            with torch.no_grad():
                for b in loader:
                    preds = model.greedy_decode(b["keypoints"].to(device), b["kp_mask"].to(device),
                                                bos_idx=trans_vocab.bos_idx, eos_idx=trans_vocab.eos_idx, max_len=30)
                    for pi, ri, vid in zip(preds.cpu().tolist(), b["trans_ids"].tolist(), b["video_ids"]):
                        hyps.append(trans_vocab.decode(pi, skip_special=True))
                        refs.append(trans_vocab.decode(ri, skip_special=True))
                        vids.append(vid)
            b4 = bleu4(hyps, refs)
            if not full:
                return {"bleu4": b4}, None
            ex = sum(1 for h, r in zip(hyps, refs) if h == r) / len(hyps) * 100.0
            m = {"bleu4": b4, "wer": batch_wer(hyps, refs) * 100.0, "chrf": chrf_score(hyps, refs),
                 "rouge_l": rouge_l_score(hyps, refs), "exact_match": ex, "n": len(hyps)}
            pr = [{"video_id": v, "reference": " ".join(r), "hypothesis": " ".join(h)} for v, r, h in zip(vids, refs, hyps)]
            return m, pr

        print(f"[aligned_early_mv] START seed{seed} (params={n_params/1e6:.2f}M)", flush=True)
        for ep in range(1, max_epochs + 1):
            model.train()
            for b in tr_loader:
                gstep += 1
                lr = warmup_cosine(gstep, 1000, total_steps, max_lr=5e-5)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                src, mask = b["keypoints"].to(device), b["kp_mask"].to(device)
                t_ids, t_mask = b["trans_ids"].to(device), b["trans_mask"].to(device)
                fg = b["frame_gloss_ids"].to(device).masked_fill(mask, -100)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    logits, lp = model(src, mask, t_ids[:, :-1], t_mask[:, :-1])
                    B, L, V = logits.shape
                    loss = ce_fn(logits.reshape(B * L, V), t_ids[:, 1:].reshape(B * L)) + 0.3 * nll_fn(lp.permute(1, 2, 0), fg)
                if torch.isfinite(loss):
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()

            vm, _ = eval_slt(va_loader)
            if ep % 25 == 0:
                print(f"  [aligned_early_mv seed{seed}] ep={ep:03d} val_b4={vm['bleu4']:.2f} best={best_bleu:.2f}", flush=True)
            if vm["bleu4"] > best_bleu:
                best_bleu = vm["bleu4"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        val_m, _ = eval_slt(va_loader, full=True)
        test_m, test_preds = eval_slt(te_loader, full=True)
        res = {"seed": seed, "params": n_params, "best_epoch": ep - no_imp, "elapsed_s": round(time.time() - t0, 1),
               "val": val_m, "test": test_m, "test_preds": test_preds}
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[aligned_early_mv] DONE seed{seed} ({res['elapsed_s']}s) | Val B4={val_m['bleu4']:.2f} | Test B4={test_m['bleu4']:.2f} WER={test_m['wer']:.2f} Ex={test_m['exact_match']:.2f}", flush=True)


# ── 3. R2-A1.5: Conformer (CTC) on Strict Unseen-Sentence Split (220/30/50) ───
def run_unseen_conformer_cslr(device):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sp = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    gloss_vocab = Vocab.load(str(CLEAN_EXP / "data/gloss_vocab.txt"))
    trans_vocab = Vocab.load(str(CLEAN_EXP / "data/trans_vocab.txt"))

    kw = dict(base_dir=str(CLEAN_EXP), keypoints_dir="data/keypoints",
              gloss_vocab=gloss_vocab, trans_vocab=trans_vocab,
              max_seq_len=300, max_gloss_len=20, max_trans_len=30,
              use_face=True, use_velocity=True, view_mode="F")
    ds_tr = PackageBDataset(split="train", augment=True, aug_speed=(0.6, 1.4), aug_noise_std=0.02,
                            aug_rotation_deg=20.0, aug_flip_prob=0.0, aug_scale=(0.85, 1.15),
                            align_frame_gloss_speed=True, allowed_sents=set(sp["train_sentences"]), **kw)
    ds_va = PackageBDataset(split="val", augment=False, allowed_sents=set(sp["val_sentences"]), **kw)
    ds_te = PackageBDataset(split="test", augment=False, allowed_sents=set(sp["test_sentences"]), **kw)
    tr_loader = DataLoader(ds_tr, batch_size=16, shuffle=True, collate_fn=collate_fn, num_workers=4, persistent_workers=True, pin_memory=True)
    va_loader = DataLoader(ds_va, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True)
    te_loader = DataLoader(ds_te, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True)

    for seed in SEEDS:
        out_p = OUT_DIR / f"r2_unseen_cslr_conformer_seed{seed}.json"
        if out_p.exists():
            continue
        t0 = time.time()
        set_seed(seed)
        model = CSLREncoderModel(arch="conformer", gloss_vocab_size=len(gloss_vocab)).to(device)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-3)
        ctc_fn = nn.CTCLoss(blank=gloss_vocab.blank_idx, zero_infinity=True)
        scaler = torch.amp.GradScaler("cuda")

        max_epochs, patience = 150, 30
        total_steps = max_epochs * len(tr_loader)
        gstep, best_wer, best_state, no_imp = 0, 1e9, None, 0

        def eval_cslr(loader):
            model.eval()
            hyps, refs, vids = [], [], []
            with torch.no_grad():
                for b in loader:
                    lp = model(b["keypoints"].to(device), b["kp_mask"].to(device))
                    dec = greedy_ctc_decode(lp, b["seq_lens"].to(device), gloss_vocab)
                    for h, g_ids, g_len, vid in zip(dec, b["gloss_ids"].tolist(), b["gloss_lens"].tolist(), b["video_ids"]):
                        hyps.append(h)
                        refs.append(gloss_vocab.decode(g_ids[:g_len], skip_special=True))
                        vids.append(vid)
            m = compute_gloss_wer_metrics(hyps, refs)
            pr = [{"video_id": v, "ref_gloss": " ".join(r), "hyp_gloss": " ".join(h)} for v, r, h in zip(vids, refs, hyps)]
            return m, pr

        print(f"[unseen_cslr_conformer] START seed{seed} (params={n_params/1e6:.2f}M)", flush=True)
        for ep in range(1, max_epochs + 1):
            model.train()
            for b in tr_loader:
                gstep += 1
                lr = warmup_cosine(gstep, 500, total_steps, max_lr=1e-4)
                for pg in opt.param_groups:
                    pg["lr"] = lr
                src, mask = b["keypoints"].to(device), b["kp_mask"].to(device)
                g_ids, g_lens = b["gloss_ids"].to(device), b["gloss_lens"].to(device).clamp(min=1)
                seq_lens = b["seq_lens"].to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda"):
                    lp = model(src, mask)
                    loss = ctc_fn(lp, g_ids, seq_lens.clamp(max=lp.size(0)), g_lens)
                if torch.isfinite(loss):
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()

            vm, _ = eval_cslr(va_loader)
            if ep % 25 == 0:
                print(f"  [unseen_cslr_conformer seed{seed}] ep={ep:03d} val_gwer={vm['gloss_wer_sent']:.2f} best={best_wer:.2f}", flush=True)
            if vm["gloss_wer_sent"] < best_wer:
                best_wer = vm["gloss_wer_sent"]
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        val_m, _ = eval_cslr(va_loader)
        test_m, test_preds = eval_cslr(te_loader)
        res = {"seed": seed, "params": n_params, "best_epoch": ep - no_imp, "elapsed_s": round(time.time() - t0, 1),
               "val": val_m, "test": test_m, "test_preds": test_preds}
        out_p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[unseen_cslr_conformer] DONE seed{seed} ({res['elapsed_s']}s) | Val GWER={val_m['gloss_wer_sent']:.2f} | Test GWER(s)={test_m['gloss_wer_sent']:.2f} GWER(c)={test_m['gloss_wer_corpus']:.2f} Ex={test_m['gloss_exact']:.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["ff_ensemble", "aligned_early_mv", "unseen_conformer_cslr"])
    args = ap.parse_args()
    torch.set_num_threads(4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "ff_ensemble":
        run_ff_ensemble(dev)
    elif args.mode == "aligned_early_mv":
        run_aligned_early_mv(dev)
    elif args.mode == "unseen_conformer_cslr":
        run_unseen_conformer_cslr(dev)
