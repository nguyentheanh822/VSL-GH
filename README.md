# VSL-GH: A Sentence-Level Vietnamese Sign Language Dataset for General Health Examination

**Interactive Dataset Showcase (Project Page):** https://nguyentheanh822.github.io/VSL-GH/  
**Dataset Repository (Hugging Face — Gated, 23.9 GB):** https://huggingface.co/datasets/nguyentheanh822/VSL-GH

Official source code and reproducible benchmark suite for the paper:

> **VSL-GH: A Sentence-Level Vietnamese Sign Language Dataset for General Health Examination**  
> **Thế Anh Nguyễn**  
> The Saigon International University (SIU), Ho Chi Minh City, Vietnam  
> Contact: `theanheleven2o3@gmail.com`

---

## Overview

**VSL-GH** is a continuous, sentence-level, multi-view Vietnamese Sign Language (VSL) dataset of the **Ho Chi Minh City (HCMC)** variant dedicated to the **general health examination** domain. Developed in collaboration with the **Centre for Research and Education of the Deaf and Hard of Hearing (CED)** and physicians at **Tan Hung General Hospital** (following Vietnam Ministry of Health Circular 32/2023/TT-BYT, amended in part by Circular 25/2026/TT-BYT), VSL-GH provides simultaneous dual-camera recordings, frame-aligned temporal gloss annotations (ELAN timestamps recorded in milliseconds), Vietnamese sentence translations, and 137 2.5D MediaPipe Holistic landmarks.

### Key Highlights
- **8,400 video clips** (4,200 patient-perspective recordings from 6 deaf signers `S01–S06`, 4.23 h frontal / 8.46 h total, captured simultaneously from frontal and lateral DJI Osmo Pocket 3 cameras at 1080×1080 px, 30 fps in a green-screen studio).
- **300 healthcare sentences** (covering 5 examination phases: *Registration*, *Physical Examination*, *Clinical Examination*, *Paraclinical Examination*, and *Conclusion*).
- **Multi-level annotations**: frame-aligned ELAN gloss boundaries (timestamps recorded in milliseconds), Vietnamese sentence translations, and 137 2.5D landmarks (25 body pose, 70 facial, 42 hand landmarks) in MediaPipe image-normalised coordinates.
- **Three evaluation protocols**: fixed signer-independent split (`S01–S04` train / `S05` val / `S06` test), **Six-Fold Signer-Held-Out Evaluation** (4 train / 1 val / 1 test signer per fold), and a strict **Unseen-Sentence, Unseen-Signer Split** (`220` train / `30` val / `50` test sentences, `data/splits/unseen_sentence_split.json`, `0/195` OOV gloss tokens on test `S06`).

---

## Dataset Statistics

### Overall Statistics (Table 4)

| Attribute | Train (S01–S04) | Val (S05) | Test (S06) | Total |
| :--- | :---: | :---: | :---: | :---: |
| Sign language videos | 7,200 | 600 | 600 | **8,400** |
| Frontal / Lateral clips | 3,600 / 3,600 | 300 / 300 | 300 / 300 | **4,200 / 4,200** |
| Avg. frames / clip (F / All, 30 fps) | — | — | — | **108.8 / 108.8** (5th–95th pct. 68–158; 4.23 h / 8.46 h) |
| Sentences | 300 | 300 | 300 | **300** |
| Vietnamese syllable tokens / unique (ELAN corpus) | — | — | — | **1,854 / 433** |
| ELAN gloss instances / unique (4,200 clips) | — | — | — | **16,750 / 369** |
| Avg. syllables / sentence | — | — | — | **6.18** (3–13) |
| Avg. glosses / clip | — | — | — | **3.99** (2–8) |
| Number of signers | 4 | 1 | 1 | **6** |
| 2.5D keypoints (137 total): Pose / Face / Hands | — | — | — | **25 / 70 / 42** |

### Distribution Across Examination Phases (Table 5 — Released ELAN/JSON Corpus)

| Phase | Sent. | Syllables / sent. | Glosses / clip | Unique syllables | Unique glosses | Interrog. (%) | NMM (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Registration | 68 | 6.18 | 4.26 | 157 | 123 | 39.7 | 20.6 |
| Physical Examination | 32 | 6.16 | 3.87 | 76 | 55 | 56.3 | 9.4 |
| Clinical Examination | 130 | 5.63 | 3.65 | 228 | 178 | 22.3 | 47.7 |
| Paraclinical Examination | 40 | 7.38 | 4.52 | 110 | 73 | 40.0 | 0.0 |
| Conclusion | 30 | 7.00 | 4.27 | 94 | 67 | 63.3 | 10.0 |
| **All** | **300** | **6.18** | **3.99** | **433** | **369** | **36.3** | **27.3** |

*Sentence types:* 175 declarative (58.3%), 109 interrogative (36.3%), and 16 exclamatory (5.3%); 82 of 300 sentences (27.3%) carry an explicitly annotated non-manual marker (NMM) note.

---

## Dataset Accessibility

The VSL-GH dataset adopts a tiered non-commercial release model:
- **Code & Interactive Showcase:** Publicly released under the MIT License at [github.com/nguyentheanh822/VSL-GH](https://github.com/nguyentheanh822/VSL-GH) and [nguyentheanh822.github.io/VSL-GH](https://nguyentheanh822.github.io/VSL-GH/).
- **Full Dataset Bundle (`23.9 GB`, with `SHA256SUMS.txt`):** Hosted on Hugging Face under manual-review gated access at **[huggingface.co/datasets/nguyentheanh822/VSL-GH](https://huggingface.co/datasets/nguyentheanh822/VSL-GH)**. Text metadata, ELAN/JSON annotations, and official split files (including `unseen_sentence_split.json`) are licensed under **CC BY-NC-SA 4.0**, while face-visible dual-view RGB videos and extracted 2.5D keypoints require manual approval strictly for non-commercial academic research under the signed [Data Usage Agreement](DATA_USAGE_AGREEMENT.md).

Once approved and downloaded, extract the keypoints and annotations into `data/` following the directory structure documented in [data/README.md](data/README.md).

---

## Repository Structure

```text
VSL-GH/
├── configs/
│   ├── table6_architecture/   # Table 6: TCN, Conformer, Mamba, Transformer, ST-GCN
│   ├── table7a_supervision/   # Table 7a: 2×2 Gloss Supervision Factorial (ctc/fce ∈ {0.0, 0.3})
│   ├── table7b_ablation/      # Table 7b: w/o Velocity, w/o Face, Multi-view (Front + Side)
│   └── table8_loso/           # Table 8: 6-Fold Signer-Held-Out Evaluation (S01–S06)
├── data/
│   ├── README.md              # Expected layout for external keypoints & annotations
│   ├── dataset.json           # Metadata with frame-aligned gloss boundaries (4,200 clips)
│   ├── dataset_loso_s01..06.json
│   ├── gloss_vocab.txt        # Full gloss vocabulary
│   ├── trans_vocab.txt        # Vietnamese translation vocabulary
│   └── splits/                # Fixed signer split (train/val/test.txt) + unseen_sentence_split.json
├── scripts/
│   ├── run_benchmark.py          # Multi-seed runner for Tables 6, 8, and 9
│   ├── run_extended_benchmarks.py # Tables 6b (300-Class), 7 (CSLR), 8b (Lateral/Torso MV), 10 (Unseen TCN)
│   ├── run_multiview_controls.py # Tables 8b (Aligned 133-Joint Early MV, Front+Front Ensemble), 10a (Unseen Conformer)
│   ├── run_unseen_controls.py    # Tables 8b (Frontal-Only 133-Joint Control), 10a (Unseen TCN CTC-Only)
│   ├── run_two_stage_vit5.py     # Table 10b Two-Stage VietAI/vit5-base & Oracle Gloss -> Text (Unseen 220/30/50)
│   └── analyze_s06_errors.py     # Reproduces Section 4.5 exact-match & error analysis
├── source/
│   ├── data/dataset.py        # Keypoint normalization, temporal difference & augmentation
│   ├── models/                # TCN, Conformer, Mamba, Transformer, ST-GCN + 6-layer Decoder
│   ├── utils/                 # Vocabulary & metrics (BLEU-4, WER, chrF, Unicode ROUGE-L)
│   ├── train.py               # Training entry point
│   ├── evaluate.py            # Greedy decoding (beam=1) & evaluation entry point
│   └── extract_keypoints.py   # MediaPipe Holistic 137-landmark extraction script
├── requirements.txt
└── LICENSE
```

---

## Installation

```bash
git clone https://github.com/nguyentheanh822/VSL-GH.git
cd VSL-GH
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

*(Tested on Linux with Python 3.12, PyTorch 2.5.1 + CUDA 12.1 on a single NVIDIA RTX A5000 24 GB GPU.)*

---

## Reproducing Experiments

All encoders share an identical **6-layer Transformer decoder** (`25.7M` parameters) and use shoulder-normalised frontal-view 2.5D landmarks concatenated with first-order frame-wise temporal differences (`411` positional + `411` temporal differences = `822` dimensions per frame). All benchmark tables use **greedy decoding (`beam_size = 1`)** across **five fixed random seeds (`42–46`)**, reported as **mean ± sample standard deviation (`ddof = 1`)**.

### Single Experiment (Train & Evaluate)

```bash
# Train TCN baseline (Supervised Frame CE, weight 0.3)
python source/train.py --config configs/table6_architecture/tcn.yaml --seed 42 --fix_gloss_align

# Evaluate best checkpoint on the held-out test signer (S06)
python source/evaluate.py \
    --config configs/table6_architecture/tcn.yaml \
    --checkpoint results/table6/tcn/checkpoint_best.pt \
    --split test
```

### Multi-Seed Benchmark Suites (5 Seeds)

```bash
# Table 6: Architecture Benchmark (Transformer, ST-GCN, Mamba, Conformer, TCN)
python scripts/run_benchmark.py --suite table6 --gpu 0 --seeds 42 43 44 45 46

# Table 8: Ablation Studies (Gloss Supervision + Input Features & Multi-view)
python scripts/run_benchmark.py --suite table7 --gpu 0 --seeds 42 43 44 45 46

# Table 9: Six-Fold Signer-Held-Out Evaluation (4 Train / 1 Val / 1 Test)
python scripts/run_benchmark.py --suite table8 --gpu 0 --seeds 42 43 44 45 46

# Extended Suite (Tables 6b 300-Class, 7 CSLR, 8b Lateral/133-Joint Multi-view, 10 Unseen 220/30/50 + ViT5)
python scripts/run_extended_benchmarks.py --worker_id w0
python scripts/run_multiview_controls.py --mode aligned_early_mv
python scripts/run_multiview_controls.py --mode unseen_conformer_cslr
python scripts/run_multiview_controls.py --mode ff_ensemble
python scripts/run_unseen_controls.py --mode frontal_133_only
python scripts/run_unseen_controls.py --mode unseen_tcn_ctc_only
python scripts/run_two_stage_vit5.py   # requires optional transformers + sentencepiece for VietAI/vit5-base
```

---

## Benchmark Results

All models share a 6-layer Transformer decoder (`25.7M` parameters) and are trained under a unified protocol (`AdamW`, `lr = 5e-5`, `batch_size = 16`, up to `150` epochs, `patience = 30`, `1,000` warmup steps; four online skeleton augmentations: speed `[0.6, 1.4]` with proportional gloss boundary rescaling, Gaussian noise `σ = 0.02`, 2D rotation `±20°`, and body scaling `[0.85, 1.15]`, without horizontal flipping) across five fixed random seeds (`42–46`). Validation (`S05`) is used strictly for early stopping, checkpoint selection, and selecting the reference encoder (`TCN`), while `S06` is held out exclusively for independent test evaluation.

### Table 6 — SLT Architecture Benchmark & Encoder-Matched 300-Class Sentence Classifiers (`Val S05` + Independent `Test S06`, Greedy `beam = 1`, 5 Seeds)

| Model | Params (M) | Inf. Latency (ms/sent) | Val (`S05`) BLEU-4 ↑ | Test (`S06`) BLEU-4 ↑ | Test WER (%) ↓ | Test chrF ↑ | Test ROUGE-L ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ST-GCN + Transformer (Yan et al., 2018) | 45.5 | 43.6 | 85.35 ± 1.86 | 80.65 ± 2.03 | 19.26 ± 1.93 | 83.19 ± 1.55 | 84.03 ± 1.52 |
| Transformer (Vaswani et al., 2017) | 45.2 | 39.2 | 85.75 ± 1.56 | 84.86 ± 2.00 | 15.10 ± 1.99 | 86.45 ± 1.88 | 86.89 ± 1.60 |
| Mamba (Gu & Dao, 2024, pure-PyTorch) | 36.3 | 129.1 | 86.93 ± 1.83 | 86.29 ± 1.00 | 13.16 ± 0.91 | 87.93 ± 0.94 | 88.77 ± 0.79 |
| Conformer (Gulati et al., 2020) | 62.9 | 49.1 | 88.29 ± 1.20 | 86.27 ± 1.69 | 13.77 ± 1.49 | 87.91 ± 1.93 | 88.38 ± 1.49 |
| **TCN (Non-Causal Pre-LN — Reference)** | **36.0** | 45.9 | **90.09 ± 1.22** | **91.11 ± 0.96** | **8.46 ± 1.16** | **91.95 ± 0.99** | **92.45 ± 1.04** |
| *TCN 300-Class Classifier (CE only, encoder only)* | *10.5* | *3.7* | *89.76 ± 0.49* | *88.93 ± 0.65* | *11.38 ± 0.82* | *89.82 ± 0.61* | *90.11 ± 0.53* |
| *TCN 300-Class Classifier (CE + Frame CE, encoder only)* | *10.5* | *3.7* | *91.39 ± 1.07* | *89.59 ± 0.49* | *10.84 ± 0.74* | *90.80 ± 0.21* | *90.81 ± 0.42* |

*(ROUGE-L is computed via LCS over lowercase Unicode Vietnamese syllable tokens preserving diacritics and excluding standalone punctuation. Inference latency measured across all 300 real `S06` recordings on an NVIDIA RTX A5000, `batch_size = 1`, greedy decoding stopping at `<eos>`, excluding MediaPipe keypoint extraction. Normalised Exact Sentence Match on `S06`: **88.47% ± 0.96%** for TCN Reference vs. **85.33% ± 1.00%** / **86.60% ± 0.64%** for the 300-class classifiers.)*

### Table 7 — Continuous Sign Language Recognition (CSLR, Sign → Gloss WER, Greedy CTC, 5 Seeds)

| CSLR Encoder (Objective) | Params (M) | Val (`S05`) Sent. GWER (%) ↓ | Test (`S06`) Sent. GWER (%) ↓ | Test Corpus GWER (%) ↓ | Test Exact Gloss (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Transformer (CTC) | 19.5 | 23.31 ± 2.98 | 23.21 ± 2.34 | 23.06 ± 2.40 | 48.13 ± 10.14 |
| TCN (CTC) | 10.3 | 20.72 ± 1.97 | 21.75 ± 2.36 | 20.98 ± 2.19 | 53.33 ± 2.84 |
| TCN (CTC + Frame CE, shared head) | 10.3 | 24.88 ± 1.67 | 21.65 ± 2.00 | 21.40 ± 1.64 | 48.67 ± 6.17 |
| ST-GCN + Transformer (CTC) | 19.8 | 14.66 ± 1.98 | 17.88 ± 2.20 | 17.02 ± 2.22 | 66.73 ± 4.23 |
| **Conformer (CTC)** | **37.2** | **12.94 ± 1.46** | **13.72 ± 1.08** | **12.77 ± 1.09** | **75.00 ± 2.17** |

### Table 8 — Ablation Studies on the TCN Reference Encoder (Greedy `beam = 1`, 5 Seeds)

| Configuration | Params (M) | Val (`S05`) BLEU-4 ↑ | Test (`S06`) BLEU-4 ↑ | Test WER (%) ↓ | Test chrF ↑ | Test ROUGE-L ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **(a) 2×2 Gloss Supervision Factorial** (`ctc` / `fce` weights) | | | | | | |
| Gloss-Free (`0.0 / 0.0`) | 36.0 | 87.01 ± 1.28 | 87.72 ± 1.11 | 11.98 ± 1.15 | 88.85 ± 1.10 | 89.44 ± 0.89 |
| CTC Only (`0.3 / 0.0`) | 36.0 | 88.64 ± 0.64 | 88.99 ± 0.99 | 11.06 ± 1.20 | 90.03 ± 1.01 | 90.37 ± 1.11 |
| Supervised Frame CE (`0.0 / 0.3`, Table 6 ref.) | 36.0 | 90.09 ± 1.22 | 91.11 ± 0.96 | 8.46 ± 1.16 | 91.95 ± 0.99 | 92.45 ± 1.04 |
| **CTC + Supervised Frame CE (`0.3 / 0.3`)** | 36.0 | **91.46 ± 1.03** | **93.12 ± 1.18** | **6.67 ± 1.33** | **93.74 ± 1.09** | **94.22 ± 1.03** |
| **(b) Input Modalities, Torso-Height Lateral Normalisation & Multi-View Fusion** | | | | | | |
| w/o Face — Pose & Hands only (`402`-dim) | 35.8 | 88.96 ± 0.76 | 90.85 ± 0.92 | 9.15 ± 0.98 | 91.93 ± 0.67 | 91.97 ± 0.51 |
| w/o Temporal Diff. (`Δ_t`, `411`-dim) | 35.8 | 89.50 ± 0.27 | 89.73 ± 1.36 | 10.25 ± 1.46 | 90.52 ± 1.12 | 91.06 ± 1.05 |
| Lateral-Only (torso-norm., `822`-dim) | 36.0 | 76.79 ± 1.23 | 80.58 ± 2.63 | 18.84 ± 2.70 | 82.70 ± 2.14 | 83.94 ± 2.28 |
| Early Multi-view (shoulder-norm. lateral, shared proj., `1,644`-dim) | 36.5 | 90.21 ± 0.55 | 89.17 ± 0.38 | 10.66 ± 0.59 | 90.19 ± 0.36 | 90.73 ± 0.28 |
| Early Multi-view (torso-norm. lateral, shared proj., `1,644`-dim) | 36.5 | 90.40 ± 0.52 | 89.97 ± 1.48 | 9.89 ± 1.49 | 91.02 ± 1.11 | 91.60 ± 0.95 |
| Baseline: Front + Face + `Δ_t` (`137`-joint, `822`-dim) | 36.0 | 90.09 ± 1.22 | 91.11 ± 0.96 | 8.46 ± 1.16 | 91.95 ± 0.99 | 92.45 ± 1.04 |
| Frontal-Only Control (`133` upper-body joints, `798`-dim) | 36.0 | 90.36 ± 1.18 | 92.27 ± 1.16 | 7.71 ± 0.94 | 92.94 ± 1.06 | **93.42 ± 0.85** |
| **Early Multi-view (aligned 133-joint, sep. proj., `1,596`-dim)** | 37.2 | **91.23 ± 1.04** | **92.30 ± 0.84** | **7.47 ± 0.69** | **93.02 ± 0.55** | **93.42 ± 0.46** |
| *Late-Fusion Ensemble: Front + Lateral (`α = 0.75`, 2 models)* | *72.0* | *90.85 ± 1.13* | *92.18 ± 0.82* | *7.49 ± 0.91* | *92.98 ± 0.81* | *93.46 ± 0.86* |
| *Ensemble Control: Front + Front (`α = 0.50`, 2 seeds)* | *72.0* | *90.89 ± 1.11* | *92.69 ± 0.60* | *6.83 ± 0.72* | *93.41 ± 0.53* | *93.81 ± 0.56* |

*(Auxiliary frame-level gloss classifier accuracy of the five Table 6 TCN checkpoints without retraining: **81.06 ± 0.42%** on Val `S05` and **81.47 ± 0.71%** on Test `S06` [majority-class baseline `TÔI`: 18.45%; `<blank>` frames: 15.36%], `80.06 ± 1.05%` across non-blank frames over 369 gloss classes. Single-model aligned 133-joint Early Multi-view outperforms legacy shoulder-normalised early fusion by `+3.13` BLEU-4 [`p <= 0.0001`] and shared-projection torso fusion by `+2.32` [`p = 0.0004`], reaching `90.40 ± 0.95%` exact match; removing the four seated lower-leg joints alone in the Frontal-Only 133-joint control raises test BLEU-4 to `92.27 ± 1.16` [`+1.16`, `p = 0.136`], while aligned multi-view adds `+0.86` Val S05, lower Test SD [`0.84` vs. `1.16`], slightly better WER [`7.47%` vs. `7.71%`] and exact match [`90.40%` vs. `89.73%`], and `+0.03` Test BLEU-4 [`p = 0.933`].)*

### Table 9 — Six-Fold Signer-Held-Out Evaluation (Disjoint Train / Val / Test Signers, Greedy `beam = 1`, 5 Seeds/Fold)

| Test Signer | Train (Clips) | Val (Clips) | Test (Clips) | BLEU-4 ↑ | WER (%) ↓ | chrF ↑ | ROUGE-L ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| S01 | S02–S05 (3,000) | S06 (300) | 900 | 91.09 ± 1.20 | 8.73 ± 1.07 | 92.67 ± 0.57 | 92.82 ± 0.54 |
| S02 | S03–S06 (2,400) | S01 (900) | 900 | 93.19 ± 1.13 | 5.98 ± 0.94 | 93.76 ± 1.04 | 94.67 ± 0.92 |
| S03 (Left-handed) | S01, S04–S06 (2,400) | S02 (900) | 900 | 82.84 ± 1.60 | 17.09 ± 1.66 | 84.74 ± 1.01 | 85.90 ± 0.95 |
| S04 | S01, S02, S05, S06 (2,400) | S03 (900) | 900 | 85.19 ± 2.24 | 14.20 ± 2.41 | 86.63 ± 2.04 | 87.97 ± 1.79 |
| S05* | S01–S03, S06 (3,000) | S04 (900) | 300 | 87.17 ± 1.90 | 11.56 ± 1.78 | 88.36 ± 1.80 | 89.71 ± 1.74 |
| S06 (Table 6 split) | S01–S04 (3,600) | S05 (300) | 300 | 91.11 ± 0.96 | 8.46 ± 1.16 | 91.95 ± 0.99 | 92.45 ± 1.04 |
| **6-Fold Macro Avg.** | — | — | — | **88.43 ± 4.01** | **11.01 ± 4.11** | **89.69 ± 3.64** | **90.59 ± 3.31** |

*(Excluding Fold `S05*` yields a 5-fold sensitivity average of **88.68 ± 4.43** BLEU-4; balanced 300-recording-per-signer evaluation yields **87.94 ± 3.75** on Take `R01` alone and **88.42 ± 4.01** averaging across takes.)*

### Table 10 — Strict Unseen-Sentence, Unseen-Signer Split (`220` Train `S01–S04` / `30` Val `S05` / `50` Test `S06`, 5 Seeds)

**(a) CSLR (Sign → Gloss WER)**

| Model | Sentence Split | Val Sent. GWER (%) ↓ | Test Sent. GWER (%) ↓ | Test Corpus GWER (%) ↓ | Test Exact Gloss (%) ↑ | Params (M) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Conformer (CTC) | Closed (300 shared) | 12.94 ± 1.46 | 13.72 ± 1.08 | 12.77 ± 1.09 | 75.00 ± 2.17 | 37.2 |
| Conformer (CTC) | **Unseen (220/30/50)** | 64.43 ± 2.95 | 71.17 ± 2.99 | 71.08 ± 2.73 | 1.20 ± 1.10 | 37.2 |
| TCN (CTC only) | Closed (300 shared) | 20.72 ± 1.97 | 21.75 ± 2.36 | 20.98 ± 2.19 | 53.33 ± 2.84 | 10.3 |
| TCN (CTC only) | **Unseen (220/30/50)** | 61.52 ± 1.78 | 63.55 ± 1.16 | 63.69 ± 0.76 | **2.80 ± 1.10** | 10.3 |
| TCN (CTC + Frame CE) | Closed (300 shared) | 24.88 ± 1.67 | 21.65 ± 2.00 | 21.40 ± 1.64 | 48.67 ± 6.17 | 10.3 |
| **TCN (CTC + Frame CE)** | **Unseen (220/30/50)** | **56.89 ± 1.57** | **57.70 ± 1.67** | **57.13 ± 1.24** | 2.40 ± 2.61 | **10.3** |

**(b) SLT (Sign → Vietnamese Text: End-to-End vs. Two-Stage `VietAI/vit5-base`)**

| Model | Sentence Split | Val BLEU-4 ↑ | Test BLEU-4 ↑ | Test WER (%) ↓ | Test chrF ↑ | Test ROUGE-L ↑ | Test Exact (%) ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| TCN (CTC + Frame CE, E2E) | Closed (300 shared) | 91.46 ± 1.03 | 93.12 ± 1.18 | 6.67 ± 1.33 | 93.74 ± 1.09 | 94.22 ± 1.03 | 90.93 ± 1.69 |
| TCN (CTC + Frame CE, E2E) | **Unseen (220/30/50)** | **8.50 ± 1.46** | 13.71 ± 0.74 | 72.07 ± 3.74 | **28.08 ± 2.08** | **38.28 ± 2.55** | 0.00 ± 0.00 |
| Conformer (CTC) → ViT5 | **Unseen (220/30/50)** | — | 7.29 ± 4.59 | 79.81 ± 6.75 | 20.70 ± 5.31 | 29.64 ± 5.61 | 0.00 ± 0.00 |
| TCN (CTC only) → ViT5 | **Unseen (220/30/50)** | — | 10.01 ± 2.42 | 75.60 ± 2.55 | 24.51 ± 2.91 | 35.16 ± 2.52 | 0.00 ± 0.00 |
| **TCN (CTC + Frame CE) → ViT5** | **Unseen (220/30/50)** | — | **13.94 ± 3.40** | **71.40 ± 7.66** | 26.72 ± 2.07 | 38.11 ± 3.22 | **0.40 ± 0.89** |
| *ViT5 (Oracle Gloss → Text, upper bound)* | **Unseen (220/30/50)** | *41.41 ± 2.28* | *33.56 ± 1.77* | *49.87 ± 1.90* | *50.86 ± 1.98* | *61.79 ± 1.70* | *7.20 ± 3.03* |

---

## Ethics, Controlled Access & Acknowledgements

- **Controlled Dataset Access:** Because raw RGB videos contain identifiable human faces, the full VSL-GH dataset is distributed strictly for **non-commercial academic research** under a signed [Data Usage Agreement (DATA_USAGE_AGREEMENT.md)](DATA_USAGE_AGREEMENT.md) aligned with the co-signed participant agreement.
- **Informed Consent & Participant Protection:** Data collection was conducted in early 2026 under written informed consent signed in February 2026, following ethical principles for non-clinical human-participant language documentation and Vietnam's Personal Data Protection Law No. 91/2025/QH15 and Decree No. 356/2025/ND-CP (effective January 2026, superseding Decree No. 13/2023/ND-CP), involving only non-invasive studio video recordings of scripted general health vocabulary with no clinical intervention, access to patient medical records, or biological samples. Participation was entirely voluntary (with the right to decline or withdraw prior to release), and all six participants received fair compensation for their time and studio participation under a single written informed-consent agreement co-signed by all six participants, the author, and the coordinating sign language interpreter and session supervisor from the **Centre for Research and Education of the Deaf and Hard of Hearing (CED)**, after the study purpose and non-commercial academic use terms were explained in sign language. Under this agreement, all six adult participants (born 1992–2007, all aged ≥ 18 at recording) provided independent written informed consent in their own right, covering face-visible studio recording, controlled non-commercial academic research use, and publication of illustrative studio figures.
- **Acknowledgements:** We thank the **Centre for Research and Education of the Deaf and Hard of Hearing (CED)** for expert sign language support throughout data collection and annotation, the two Level-I Specialist physicians (Department of Surgery) at **Tan Hung General Hospital** for clinical validation of the 300 sentences, and the six deaf participants who contributed their time.

---

## Citation

```bibtex
@article{nguyen2026vslgh,
  title   = {VSL-GH: A Sentence-Level Vietnamese Sign Language Dataset for General Health Examination},
  author  = {Nguyen, The Anh},
  year    = {2026},
  url     = {https://github.com/nguyentheanh822/VSL-GH}
}
```

---

## License

This codebase is released under the [MIT License](LICENSE).
