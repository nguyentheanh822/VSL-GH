"""Two-Stage Gloss -> Text Unseen-Sentence Baseline (VietAI/vit5-base) for VSL-GH.

Evaluates strictly on the official 220 train / 30 val / 50 test unseen-sentence,
unseen-signer split (`data/splits/unseen_sentence_split.json`) across 5 random
seeds (42..46) with greedy decoding (`num_beams=1`) and identical VSL-GH metrics:
  - Corpus unsmoothed BLEU-4 (sacrebleu v2.6.0, tokenize='none', smooth_method='none')
  - Sentence mean WER (%)
  - Corpus chrF (sacrebleu v2.6.0 default)
  - Sentence mean Unicode ROUGE-L F1 (excl. standalone punctuation)
  - Normalised exact sentence match (%)
  - % of hypotheses matching one of the 220 training sentences verbatim

Evaluates 4 test-time gloss inputs using the SAME 5-seed fine-tuned ViT5 models:
  1. Oracle Gloss -> Text (ground-truth S06 ELAN gloss sequences)
  2. Two-Stage: TCN (CTC + Frame CE) -> ViT5 (predicted unseen CSLR glosses, 57.70% GWER)
  3. Two-Stage: TCN (CTC only) -> ViT5       (predicted unseen CSLR glosses, 63.55% GWER)
  4. Two-Stage: Conformer (CTC) -> ViT5      (predicted unseen CSLR glosses, 71.17% GWER)

Also computes 10,000-draw sentence-level paired bootstrap 95% CIs and p-values
against from-scratch Unseen SLT (`b4_unseen_slt_tcn_seed42..46.json`, 13.71 BLEU-4).
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import sacrebleu
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM, get_cosine_schedule_with_warmup

ROOT = Path(__file__).resolve().parent.parent
CLEAN_EXP = ROOT
OUT_ROOT = ROOT / "results" / "extended_benchmarks"
OUT_DIR = OUT_ROOT / "round4_results"
SPLIT_JSON = ROOT / "data" / "splits" / "unseen_sentence_split.json"

sys.path.insert(0, str(CLEAN_EXP))
from source.utils.vocab import tokenize_vi
from source.utils.metrics import batch_wer, rouge_l_score

SEEDS = [42, 43, 44, 45, 46]
MODEL_NAME = "VietAI/vit5-base"


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def format_gloss_input(gloss_tokens: list[str]) -> str:
    return "dịch ngôn ngữ ký hiệu: " + " ".join(gloss_tokens)


def normalize_for_exact(tokens: list[str]) -> str:
    return " ".join(tokens).strip()


def score_predictions(hyp_texts: list[str], ref_texts: list[str], train_norm_set: set[str]) -> dict:
    hyps_tok = [tokenize_vi(h) for h in hyp_texts]
    refs_tok = [tokenize_vi(r) for r in ref_texts]
    hyp_strs = [" ".join(t) for t in hyps_tok]
    ref_strs = [" ".join(t) for t in refs_tok]

    bleu_metric = sacrebleu.metrics.BLEU(tokenize="none", smooth_method="none")
    b4 = float(bleu_metric.corpus_score(hyp_strs, [ref_strs]).score)
    chrf_metric = sacrebleu.metrics.CHRF()
    chrf = float(chrf_metric.corpus_score(hyp_strs, [ref_strs]).score)
    wer_pct = float(batch_wer(hyps_tok, refs_tok) * 100.0)
    rl = float(rouge_l_score(hyps_tok, refs_tok) * 100.0)
    exact = float(np.mean([normalize_for_exact(h) == normalize_for_exact(r) for h, r in zip(hyps_tok, refs_tok)]) * 100.0)
    snap_train = int(sum(1 for h in hyps_tok if normalize_for_exact(h) in train_norm_set))
    return {
        "bleu4": b4,
        "wer": wer_pct,
        "chrf": chrf,
        "rouge_l": rl,
        "exact_match": exact,
        "snap_train_count": snap_train,
        "snap_train_pct": float(snap_train / max(len(hyps_tok), 1) * 100.0),
        "n": len(hyps_tok),
    }


class GlossTextDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str]], tokenizer, max_src=64, max_tgt=64):
        self.pairs = pairs
        self.tok = tokenizer
        self.max_src = max_src
        self.max_tgt = max_tgt

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        return src, tgt


def make_collate(tokenizer, max_src=64, max_tgt=64):
    def collate(batch):
        srcs = [b[0] for b in batch]
        tgts = [b[1] for b in batch]
        enc = tokenizer(srcs, padding=True, truncation=True, max_length=max_src, return_tensors="pt")
        lab = tokenizer(text_target=tgts, padding=True, truncation=True, max_length=max_tgt, return_tensors="pt")["input_ids"]
        lab[lab == tokenizer.pad_token_id] = -100
        enc["labels"] = lab
        return enc
    return collate


@torch.no_grad()
def generate_batch(model, tokenizer, src_texts: list[str], device, batch_size: int = 32) -> list[str]:
    model.eval()
    preds = []
    for i in range(0, len(src_texts), batch_size):
        chunk = src_texts[i : i + batch_size]
        enc = tokenizer(chunk, padding=True, truncation=True, max_length=64, return_tensors="pt").to(device)
        out_ids = model.generate(
            **enc,
            max_new_tokens=48,
            num_beams=1,
            do_sample=False,
        )
        preds.extend(tokenizer.batch_decode(out_ids, skip_special_tokens=True))
    return preds


def load_cslr_preds(path: Path) -> dict[str, list[str]]:
    obj = json.loads(path.read_text(encoding="utf-8"))
    out = {}
    for rec in obj["test_preds"]:
        vid = rec["video_id"]
        pred = rec.get("pred_gloss", rec.get("hyp_gloss", []))
        if isinstance(pred, str):
            pred = pred.split()
        out[vid] = pred
    return out


def paired_bootstrap_bleu(hyps_a_by_seed, hyps_b_by_seed, refs_tok, n_boot=10000, seed=2026):
    """Sentence-level paired bootstrap matching Section 4.1 exactly:
    On each resample of N sentences, compute corpus BLEU-4 per seed and average across 5 seeds."""
    rng = np.random.default_rng(seed)
    N = len(refs_tok)
    S = len(hyps_a_by_seed)
    bleu_m = sacrebleu.metrics.BLEU(tokenize="none", smooth_method="none")
    ref_strs = [" ".join(r) for r in refs_tok]
    a_strs = [[" ".join(h) for h in hs] for hs in hyps_a_by_seed]
    b_strs = [[" ".join(h) for h in hs] for hs in hyps_b_by_seed]

    # Fast exact n-gram sufficient statistics for 10,000 draws in ~1 second!
    def precompute_ngram_stats(h_list, r_list):
        # For each sentence i, store clipped 1..4 gram matches, total 1..4 gram hyp lens, ref_len, hyp_len
        from collections import Counter
        matches = np.zeros((N, 4), dtype=np.int32)
        totals = np.zeros((N, 4), dtype=np.int32)
        hlens = np.zeros(N, dtype=np.int32)
        rlens = np.zeros(N, dtype=np.int32)
        for i, (ht, rt) in enumerate(zip(h_list, r_list)):
            hlens[i] = len(ht)
            rlens[i] = len(rt)
            for n in range(1, 5):
                if len(ht) >= n:
                    hc = Counter(tuple(ht[j : j + n]) for j in range(len(ht) - n + 1))
                    rc = Counter(tuple(rt[j : j + n]) for j in range(len(rt) - n + 1))
                    matches[i, n - 1] = sum(min(c, rc[g]) for g, c in hc.items())
                    totals[i, n - 1] = len(ht) - n + 1
        return matches, totals, hlens, rlens

    def corpus_bleu_from_stats(m_sum, t_sum, h_sum, r_sum):
        # m_sum, t_sum: (B, 4); h_sum, r_sum: (B,)
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.where(t_sum > 0, m_sum / np.maximum(t_sum, 1), 0.0)
            zero_any = np.any(p <= 0.0, axis=-1)
            log_p = np.where(p > 0, np.log(np.maximum(p, 1e-30)), 0.0).mean(axis=-1)
            bp = np.where(h_sum >= r_sum, 1.0, np.exp(1.0 - r_sum / np.maximum(h_sum, 1)))
            b = np.where(zero_any | (h_sum == 0), 0.0, 100.0 * bp * np.exp(log_p))
        return b

    stats_a = [precompute_ngram_stats(hs, refs_tok) for hs in hyps_a_by_seed]
    stats_b = [precompute_ngram_stats(hs, refs_tok) for hs in hyps_b_by_seed]

    # Sanity check exact match against sacrebleu on full set
    obs_a_sacre = float(np.mean([bleu_m.corpus_score(a_strs[s], [ref_strs]).score for s in range(S)]))
    obs_a_fast = float(np.mean([corpus_bleu_from_stats(
        stats_a[s][0].sum(0, keepdims=True), stats_a[s][1].sum(0, keepdims=True),
        stats_a[s][2].sum(keepdims=True), stats_a[s][3].sum(keepdims=True)
    )[0] for s in range(S)]))
    assert abs(obs_a_sacre - obs_a_fast) < 1e-4, f"Mismatch {obs_a_sacre} vs {obs_a_fast}"

    idx = rng.integers(0, N, size=(n_boot, N))
    # Compute in chunks of 2000 for low RAM
    diffs = np.empty(n_boot, dtype=np.float64)
    a_boot = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, 2000):
        end = min(n_boot, start + 2000)
        sub = idx[start:end]
        ba = np.zeros(end - start, dtype=np.float64)
        bb = np.zeros(end - start, dtype=np.float64)
        for s in range(S):
            m, t, hl, rl = stats_a[s]
            ba += corpus_bleu_from_stats(m[sub].sum(1), t[sub].sum(1), hl[sub].sum(1), rl[sub].sum(1))
            m2, t2, hl2, rl2 = stats_b[s]
            bb += corpus_bleu_from_stats(m2[sub].sum(1), t2[sub].sum(1), hl2[sub].sum(1), rl2[sub].sum(1))
        ba /= S
        bb /= S
        a_boot[start:end] = ba
        diffs[start:end] = ba - bb

    obs_diff = float(np.mean([bleu_m.corpus_score(a_strs[s], [ref_strs]).score - bleu_m.corpus_score(b_strs[s], [ref_strs]).score for s in range(S)]))
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    a_lo, a_hi = np.percentile(a_boot, [2.5, 97.5])
    p_two = float(2.0 * min(np.mean(diffs <= 0.0), np.mean(diffs >= 0.0)))
    return {
        "obs_a": obs_a_sacre,
        "a_ci95": [float(a_lo), float(a_hi)],
        "obs_diff": obs_diff,
        "diff_ci95": [float(lo), float(hi)],
        "p_two_sided": max(p_two, 0.0001) if p_two == 0.0 else p_two,
        "p_exact_zero": (p_two == 0.0),
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    split = json.loads(SPLIT_JSON.read_text(encoding="utf-8"))
    tr_sents = set(split["train_sentences"])
    va_sents = set(split["val_sentences"])
    te_sents = set(split["test_sentences"])

    ds = json.loads((CLEAN_EXP / "data/dataset.json").read_text(encoding="utf-8"))
    train_signers = {"S01", "S02", "S03", "S04"}

    # Build strictly non-overlapping Gloss->Text sets
    # Train: deduplicated (gloss_seq, translation) pairs observed across S01-S04 on the 220 train sentences
    # (captures authentic signer gloss variation while strictly excluding val & test sentences and val/test signers)
    train_pair_set = {}
    train_norm_set = set()
    val_entries, test_entries = [], []

    for e in ds:
        vid = e["id"]
        sid, signer = vid.split("_")[0], vid.split("_")[1]
        glosses = [g for g in e.get("gloss_sequence", []) if g]
        if not glosses:
            glosses = [b["gloss"] for b in e.get("gloss_frame_boundaries", []) if b.get("gloss")]
        trans = e["translation"].strip()
        if sid in tr_sents and signer in train_signers:
            key = (tuple(glosses), trans)
            train_pair_set[key] = (format_gloss_input(glosses), trans)
            train_norm_set.add(normalize_for_exact(tokenize_vi(trans)))
        elif sid in va_sents and signer == "S05":
            val_entries.append((vid, glosses, trans))
        elif sid in te_sents and signer == "S06":
            test_entries.append((vid, glosses, trans))

    val_entries.sort(key=lambda x: x[0])
    test_entries.sort(key=lambda x: x[0])
    train_pairs = [train_pair_set[k] for k in sorted(train_pair_set.keys())]
    assert len(val_entries) == 30 and len(test_entries) == 50, f"Val={len(val_entries)}, Test={len(test_entries)}"
    print(f"Train unique (gloss, text) pairs from 220 sents (S01-S04): {len(train_pairs)} | Val S05: {len(val_entries)} | Test S06: {len(test_entries)}", flush=True)

    val_srcs = [format_gloss_input(g) for _, g, _ in val_entries]
    val_refs = [t for _, _, t in val_entries]
    test_vids = [v for v, _, _ in test_entries]
    test_oracle_srcs = [format_gloss_input(g) for _, g, _ in test_entries]
    test_refs = [t for _, _, t in test_entries]
    test_refs_tok = [tokenize_vi(t) for t in test_refs]

    # Load from-scratch unseen SLT predictions for paired bootstrap
    slt_scratch_hyps = []
    for s in SEEDS:
        obj = json.loads((OUT_ROOT / f"results/b4_unseen_slt_tcn_seed{s}.json").read_text(encoding="utf-8"))
        by_vid = {r["video_id"]: r.get("pred", r.get("hyp", "")) for r in obj["test_preds"]}
        slt_scratch_hyps.append([tokenize_vi(by_vid[v]) if isinstance(by_vid[v], str) else by_vid[v] for v in test_vids])

    print(f"Loading tokenizer & model {MODEL_NAME}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    collate_fn = make_collate(tokenizer)

    all_runs = {k: [] for k in ["oracle", "tcn_ctc_fce", "tcn_ctc", "conformer_ctc"]}
    all_hyps_tok = {k: [] for k in ["oracle", "tcn_ctc_fce", "tcn_ctc", "conformer_ctc"]}
    params_count = None

    for seed in SEEDS:
        t0 = time.time()
        set_seed(seed)
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(device)
        if params_count is None:
            params_count = sum(p.numel() for p in model.parameters())
            print(f"Model {MODEL_NAME} params: {params_count / 1e6:.2f}M", flush=True)

        train_loader = DataLoader(
            GlossTextDataset(train_pairs, tokenizer),
            batch_size=args.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        total_steps = len(train_loader) * args.epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=max(10, total_steps // 10), num_training_steps=total_steps)

        best_val_bleu = -1.0
        best_state = None
        best_epoch = 0

        for ep in range(1, args.epochs + 1):
            model.train()
            for batch in train_loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad()
                out = model(**batch)
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

            if ep >= 5:
                vpreds = generate_batch(model, tokenizer, val_srcs, device)
                vscores = score_predictions(vpreds, val_refs, train_norm_set)
                if vscores["bleu4"] > best_val_bleu:
                    best_val_bleu = vscores["bleu4"]
                    best_epoch = ep
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        vpreds_best = generate_batch(model, tokenizer, val_srcs, device)
        val_best_scores = score_predictions(vpreds_best, val_refs, train_norm_set)

        # 1. Oracle gloss -> text
        oracle_preds = generate_batch(model, tokenizer, test_oracle_srcs, device)
        oracle_scores = score_predictions(oracle_preds, test_refs, train_norm_set)

        # 2-4. Two-stage Sign -> Gloss -> Text using each CSLR model's exact seed predictions
        cslr_sources = {
            "tcn_ctc_fce": OUT_ROOT / f"results/b4_unseen_cslr_tcn_seed{seed}.json",
            "tcn_ctc": OUT_ROOT / f"round3_results/r3_unseen_cslr_tcn_ctc_seed{seed}.json",
            "conformer_ctc": OUT_ROOT / f"round2_results/r2_unseen_cslr_conformer_seed{seed}.json",
        }

        seed_out = {
            "seed": seed,
            "model": MODEL_NAME,
            "params": params_count,
            "best_epoch": best_epoch,
            "elapsed_s": round(time.time() - t0, 1),
            "val_oracle": val_best_scores,
            "oracle": {
                "metrics": oracle_scores,
                "preds": [{"video_id": v, "gloss": g, "ref": r, "hyp": h} for (v, g, r), h in zip(test_entries, oracle_preds)],
            },
        }
        all_runs["oracle"].append({"val": val_best_scores, "test": oracle_scores})
        all_hyps_tok["oracle"].append([tokenize_vi(h) for h in oracle_preds])

        for cname, cpath in cslr_sources.items():
            pred_map = load_cslr_preds(cpath)
            c_srcs = [format_gloss_input(pred_map[v]) for v in test_vids]
            c_preds = generate_batch(model, tokenizer, c_srcs, device)
            c_scores = score_predictions(c_preds, test_refs, train_norm_set)
            seed_out[cname] = {
                "metrics": c_scores,
                "preds": [{"video_id": v, "pred_gloss": pred_map[v], "ref": r, "hyp": h} for (v, _, r), h in zip(test_entries, c_preds)],
            }
            all_runs[cname].append({"val": val_best_scores, "test": c_scores})
            all_hyps_tok[cname].append([tokenize_vi(h) for h in c_preds])

        (OUT_DIR / f"r4_vit5_g2t_seed{seed}.json").write_text(json.dumps(seed_out, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[Seed {seed} | ep={best_epoch} | {seed_out['elapsed_s']}s] "
              f"ValOracle B4={val_best_scores['bleu4']:.2f} | "
              f"Test Oracle B4={oracle_scores['bleu4']:.2f} (Exact {oracle_scores['exact_match']:.1f}%) | "
              f"TCN(CTC+FCE)->ViT5 B4={seed_out['tcn_ctc_fce']['metrics']['bleu4']:.2f} (WER {seed_out['tcn_ctc_fce']['metrics']['wer']:.2f}%) | "
              f"TCN(CTC)->ViT5 B4={seed_out['tcn_ctc']['metrics']['bleu4']:.2f} | "
              f"Conf(CTC)->ViT5 B4={seed_out['conformer_ctc']['metrics']['bleu4']:.2f}", flush=True)

        del model, best_state, optimizer
        torch.cuda.empty_cache()

    # Aggregate 5-seed summary + 10k paired bootstrap
    def agg(key):
        runs = all_runs[key]
        out = {}
        for split_k in ("val", "test"):
            out[split_k] = {}
            for m in ("bleu4", "wer", "chrf", "rouge_l", "exact_match", "snap_train_pct"):
                vals = [r[split_k][m] for r in runs]
                out[split_k][m] = {"mean": float(np.mean(vals)), "sd": float(np.std(vals, ddof=1)), "values": vals}
        out["snap_train_total"] = int(sum(r["test"]["snap_train_count"] for r in runs))
        out["boot_vs_scratch_slt"] = paired_bootstrap_bleu(all_hyps_tok[key], slt_scratch_hyps, test_refs_tok)
        return out

    summary = {
        "model": MODEL_NAME,
        "params": params_count,
        "train_pairs": len(train_pairs),
        "val_count": len(val_entries),
        "test_count": len(test_entries),
        "results": {k: agg(k) for k in ["oracle", "tcn_ctc_fce", "tcn_ctc", "conformer_ctc"]},
        "boot_tcn_ctcfce_vs_conf": paired_bootstrap_bleu(all_hyps_tok["tcn_ctc_fce"], all_hyps_tok["conformer_ctc"], test_refs_tok),
        "boot_tcn_ctcfce_vs_tcn_ctc": paired_bootstrap_bleu(all_hyps_tok["tcn_ctc_fce"], all_hyps_tok["tcn_ctc"], test_refs_tok),
    }
    (OUT_DIR / "r4_vit5_g2t_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== TWO-STAGE VIT5 UNSEEN-SENTENCE SUMMARY (5 SEEDS, GREEDY) ===", flush=True)
    for k in ["conformer_ctc", "tcn_ctc", "tcn_ctc_fce", "oracle"]:
        r = summary["results"][k]["test"]
        b = summary["results"][k]["boot_vs_scratch_slt"]
        print(f"  {k:<15s}: B4={r['bleu4']['mean']:.2f}±{r['bleu4']['sd']:.2f} (boot [{b['a_ci95'][0]:.2f}, {b['a_ci95'][1]:.2f}]) | "
              f"WER={r['wer']['mean']:.2f}±{r['wer']['sd']:.2f}% | chrF={r['chrf']['mean']:.2f}±{r['chrf']['sd']:.2f} | "
              f"RL={r['rouge_l']['mean']:.2f}±{r['rouge_l']['sd']:.2f} | Exact={r['exact_match']['mean']:.2f}±{r['exact_match']['sd']:.2f}% | "
              f"SnapTrain={summary['results'][k]['snap_train_total']}/250 ({r['snap_train_pct']['mean']:.1f}%) | "
              f"vs Scratch SLT: {b['obs_diff']:+.2f} [{b['diff_ci95'][0]:+.2f}, {b['diff_ci95'][1]:+.2f}] p={b['p_two_sided']:.4f}", flush=True)
    for pair_k in ("boot_tcn_ctcfce_vs_conf", "boot_tcn_ctcfce_vs_tcn_ctc"):
        b = summary[pair_k]
        print(f"  {pair_k}: {b['obs_diff']:+.2f} [{b['diff_ci95'][0]:+.2f}, {b['diff_ci95'][1]:+.2f}] p={b['p_two_sided']:.4f}", flush=True)


if __name__ == "__main__":
    main()
