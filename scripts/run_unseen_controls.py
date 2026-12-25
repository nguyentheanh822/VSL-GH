"""Round-3 targeted control GPU experiments (2 fast 5-seed controls on 2 idle GPUs):
  1. --mode unseen_tcn_ctc_only (~7 min on GPU 0):
       TCN (CTC only, fce=0.0, 10.33M) on strict unseen split (220/30/50) across seeds 42..46.
       Separates compact TCN architecture (10.3M vs Conformer 37.2M) from frame-level ELAN
       supervision (CTC vs CTC+FCE) on unseen-sentence CSLR (Review Round 3 A1.2).
  2. --mode frontal_133_only (~25 min on GPU 2):
       Frontal-Only TCN using the exact same 133 upper-body/hip landmarks (21 pose [0-8,11-20,23-24]
       + 70 face + 42 hands = 798-dim, 35.99M) with Supervised Frame CE (fce=0.3), seeds 42..46.
       Separates dropping seated lower-leg joints (25-28) from adding the 90-deg lateral view in
       Aligned 133-Joint Early Multi-View (Review Round 3 A1.3).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
CLEAN_EXP = ROOT
PKGB_DIR = ROOT / "results" / "extended_benchmarks"
OUT_DIR = PKGB_DIR / "round3_results"
SPLIT_JSON = ROOT / "data" / "splits" / "unseen_sentence_split.json"

sys.path.insert(0, str(CLEAN_EXP))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from source.data.dataset import collate_fn
from source.models.tcn_model import TCNSLTModel
from source.utils.vocab import Vocab
from source.utils.metrics import bleu4, batch_wer, chrf_score, rouge_l_score
from run_extended_benchmarks import (
    PackageBDataset, CSLREncoderModel, SEEDS, set_seed, warmup_cosine,
    greedy_ctc_decode, compute_gloss_wer_metrics,
)
from run_multiview_controls import COLS_F_133

_F133_CACHE = {}


class Frontal133Dataset(PackageBDataset):
    """Frontal-only dataset sliced to the exact 133 upper-body/hip landmarks (399 pos + 399 vel = 798-dim)."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, view_mode="F", torso_norm_side=False, **kwargs)
        for entry in self.samples:
            vid = entry["id"]
            if vid not in _F133_CACHE:
                _F133_CACHE[vid] = np.ascontiguousarray(self._norm_cache[vid][:, COLS_F_133], dtype=np.float32)

    def __getitem__(self, idx):
        vid, gloss_tensor, trans_tensor, bnds = self._pre[idx]
        kp = _F133_CACHE[vid]  # (T, 399)
        aug_speed_used = 1.0
        if self.augment and self.split == "train":
            kp, aug_speed_used = self._fast_augment_with_speed(kp)
            if len(kp) > self.max_seq_len:
                kp = kp[:self.max_seq_len]
        T = len(kp)
        vel = np.zeros_like(kp)
        if T > 1:
            vel[1:] = kp[1:] - kp[:-1]
        kp_tensor = torch.from_numpy(np.concatenate([kp, vel], axis=-1))  # (T, 798)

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


def run_unseen_tcn_ctc_only(device):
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
        out_p = OUT_DIR / f"r3_unseen_cslr_tcn_ctc_seed{seed}.json"
        if out_p.exists():
            continue
        t0 = time.time()
        set_seed(seed)
        model = CSLREncoderModel(arch="tcn", gloss_vocab_size=len(gloss_vocab)).to(device)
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

        print(f"[unseen_tcn_ctc_only] START seed{seed} (params={n_params/1e6:.2f}M)", flush=True)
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
                print(f"  [unseen_tcn_ctc_only seed{seed}] ep={ep:03d} val_gwer={vm['gloss_wer_sent']:.2f} best={best_wer:.2f}", flush=True)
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
        print(f"[unseen_tcn_ctc_only] DONE seed{seed} ({res['elapsed_s']}s) | Val GWER={val_m['gloss_wer_sent']:.2f} | Test GWER(s)={test_m['gloss_wer_sent']:.2f} GWER(c)={test_m['gloss_wer_corpus']:.2f} Ex={test_m['gloss_exact']:.2f}", flush=True)


def run_frontal_133_only(device):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gloss_vocab = Vocab.load(str(CLEAN_EXP / "data/gloss_vocab.txt"))
    trans_vocab = Vocab.load(str(CLEAN_EXP / "data/trans_vocab.txt"))

    kw = dict(base_dir=str(CLEAN_EXP), keypoints_dir="data/keypoints",
              gloss_vocab=gloss_vocab, trans_vocab=trans_vocab,
              max_seq_len=300, max_gloss_len=20, max_trans_len=30,
              use_face=True, use_velocity=True)
    ds_tr = Frontal133Dataset(split="train", augment=True, aug_speed=(0.6, 1.4), aug_noise_std=0.02,
                              aug_rotation_deg=20.0, aug_flip_prob=0.0, aug_scale=(0.85, 1.15),
                              align_frame_gloss_speed=True, **kw)
    ds_va = Frontal133Dataset(split="val", augment=False, **kw)
    ds_te = Frontal133Dataset(split="test", augment=False, **kw)
    tr_loader = DataLoader(ds_tr, batch_size=16, shuffle=True, collate_fn=collate_fn, num_workers=4, persistent_workers=True, pin_memory=True)
    va_loader = DataLoader(ds_va, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True)
    te_loader = DataLoader(ds_te, batch_size=64, shuffle=False, collate_fn=collate_fn, num_workers=0, pin_memory=True)

    for seed in SEEDS:
        out_p = OUT_DIR / f"r3_frontal_133_seed{seed}.json"
        if out_p.exists():
            continue
        t0 = time.time()
        set_seed(seed)
        model = TCNSLTModel(
            vocab_size=len(trans_vocab), num_encoder_layers=6, num_decoder_layers=6,
            d_model=512, nhead=8, dim_feedforward=2048, dropout=0.1,
            input_dim=798, max_seq_len=300, gloss_vocab_size=len(gloss_vocab),
        ).to(device)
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

        print(f"[frontal_133_only] START seed{seed} (params={n_params/1e6:.2f}M)", flush=True)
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
                print(f"  [frontal_133_only seed{seed}] ep={ep:03d} val_b4={vm['bleu4']:.2f} best={best_bleu:.2f}", flush=True)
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
        print(f"[frontal_133_only] DONE seed{seed} ({res['elapsed_s']}s) | Val B4={val_m['bleu4']:.2f} | Test B4={test_m['bleu4']:.2f} WER={test_m['wer']:.2f} Ex={test_m['exact_match']:.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["unseen_tcn_ctc_only", "frontal_133_only"])
    args = ap.parse_args()
    torch.set_num_threads(4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "unseen_tcn_ctc_only":
        run_unseen_tcn_ctc_only(dev)
    else:
        run_frontal_133_only(dev)
