# VSL-GH: A Sentence-Level Vietnamese Sign Language Dataset for General Health Examination

**Interactive Dataset Showcase (Project Page):** https://nguyentheanh822.github.io/VSL-GH/

Official source code and reproducible benchmark suite for the paper:

> **VSL-GH: A Sentence-Level Vietnamese Sign Language Dataset for General Health Examination**  
> **Thế Anh Nguyễn**  
> The Saigon International University (SIU), Ho Chi Minh City, Vietnam  
> Contact: `theannheleven2o3@gmail.com`

---

## Overview

**VSL-GH** is a continuous, sentence-level, multi-view Vietnamese Sign Language (VSL) dataset of the **Ho Chi Minh City (HCMC)** variant dedicated to the **general health examination** domain. Developed in collaboration with the **Centre for Research and Education of the Deaf and Hard of Hearing (CED)** and physicians at **Tan Hung General Hospital** (following Vietnam Ministry of Health Circular 32/2023/TT-BYT), VSL-GH provides synchronized dual-camera recordings, millisecond-precision temporal gloss annotations, Vietnamese sentence translations, and 3D MediaPipe Holistic keypoints.

### Key Highlights
- **8,400 video clips** (4,200 recordings from 6 deaf signers `S01–S06`, captured simultaneously from frontal and 90° lateral DJI Osmo Pocket 3 cameras at 1080×1080 px, 30 fps in a green-screen studio).
- **300 healthcare sentences** (299 distinct; covering 5 examination phases: *Registration*, *Physical Examination*, *Clinical Examination*, *Paraclinical Examination*, and *Conclusion*).
- **Multi-level annotations**: ELAN-annotated millisecond-precision gloss boundaries, Vietnamese sentence translations, and 137 3D landmarks (25 body pose, 70 facial, 42 hand landmarks) in MediaPipe image-normalized coordinates.
- **Signer-independent evaluation protocol**: `S01–S04` (train, 3 repetitions each), `S05` (validation, 1 repetition), and `S06` (test, 1 repetition) with zero signer overlap across splits, plus 6-fold Leave-One-Subject-Out (LOSO) cross-validation.

---

## Dataset Statistics

### Overall Statistics (Table 5)

| Attribute | Train (S01–S04) | Val (S05) | Test (S06) | Total |
| :--- | :---: | :---: | :---: | :---: |
| Sign language videos | 7,200 | 600 | 600 | **8,400** |
| Frontal / Lateral clips | 3,600 / 3,600 | 300 / 300 | 300 / 300 | **4,200 / 4,200** |
| Avg. frames / video (30 fps) | — | — | — | **107.9** (55–151) |
| Sentences | 300 | 300 | 300 | **300** |
| Word tokens / unique | — | — | — | **1,861 / 440** |
| Gloss tokens / unique | — | — | — | **1,190 / 372** |
| Avg. words / sentence | — | — | — | **6.2** (3–13) |
| Avg. glosses / sentence | — | — | — | **3.97** (2–8) |
| Number of signers | 4 | 1 | 1 | **6** |
| 3D keypoints (137 total): Pose / Face / Hands | — | — | — | **25 / 70 / 42** |

### Distribution Across Examination Phases (Table 4)

| Phase | Sent. | Words / sent. | Glosses / sent. | Unique words | Unique glosses | Interrog. (%) | NMM (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Registration | 68 | 6.19 | 4.16 | 157 | 120 | 39.7 | 20.6 |
| Physical Examination | 32 | 6.16 | 3.91 | 76 | 55 | 56.3 | 9.4 |
| Clinical Examination | 130 | 5.63 | 3.66 | 231 | 181 | 22.3 | 47.7 |
| Paraclinical Examination | 40 | 7.47 | 4.42 | 112 | 73 | 40.0 | 0.0 |
| Conclusion | 30 | 7.07 | 4.30 | 99 | 72 | 63.3 | 10.0 |
| **All** | **300** | **6.20** | **3.97** | **440** | **372** | **36.3** | **27.3** |

*Sentence types:* 175 declarative (58.3%), 109 interrogative (36.3%), and 16 exclamatory (5.3%); 82 of 300 sentences (27.3%) carry an explicitly annotated non-manual marker (NMM) note.

---

## Dataset Accessibility

The VSL-GH dataset (videos, extracted 3D keypoints, temporal gloss annotations, Vietnamese text, and metadata) **will be released upon publication** in a dedicated external dataset repository (link and DOI will be added here upon release).

Once downloaded, extract the keypoints and annotations into `data/` following the directory structure documented in [data/README.md](data/README.md).

---

## Repository Structure

```text
VSL-GH/
├── configs/
│   ├── table6_architecture/   # Table 6: TCN, Conformer, Mamba, Transformer, ST-GCN
│   ├── table7a_supervision/   # Table 7a: Supervised Frame CE, Gloss-Free, CTC+Sup, CTC Only
│   ├── table7b_ablation/      # Table 7b: w/o Velocity, w/o Face, Multi-view (Front + Side)
│   ├── table8_loso/           # Table 8: 6-Fold Leave-One-Subject-Out (S01–S06)
│   └── table10_synthetic_scaling/ # Table 10: Synthetic 5× Pre-training + Fine-tuning
├── data/
│   ├── README.md              # Expected layout for external keypoints & annotations
│   ├── dataset.json           # Metadata with frame-aligned gloss boundaries (4,200 clips)
│   ├── dataset_loso_s01..06.json
│   ├── gloss_vocab.txt        # Full gloss vocabulary
│   ├── trans_vocab.txt        # Vietnamese translation vocabulary
│   └── splits/                # Signer-independent split lists (S01–S04 / S05 / S06)
├── scripts/
│   ├── run_benchmark.py       # Multi-seed runner for Tables 6, 7, and 8
│   └── run_synthetic_scaling.py # Synthetic 5× scaling + fine-tuning runner (Table 10)
├── source/
│   ├── data/dataset.py        # Keypoint normalization, velocity computation & augmentation
│   ├── models/                # TCN, Conformer, Mamba, Transformer, ST-GCN + 6-layer Decoder
│   ├── utils/                 # Vocabulary & metrics (BLEU-4, WER, chrF, ROUGE-L)
│   ├── train.py               # Training entry point
│   ├── evaluate.py            # Beam-search decoding (beam=4) & evaluation entry point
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

*(Tested on Linux with Python 3.12, PyTorch 2.5.1 + CUDA 12.1 on a single NVIDIA RTX 4090 GPU.)*

---

## Reproducing Experiments

All encoders share an identical **6-layer Transformer decoder** and use shoulder-normalized frontal-view 3D landmarks concatenated with first-order temporal velocity (`411` positional + `411` velocity = `822` dimensions per frame). Metrics are evaluated on the unseen test signer (`S06`) with beam search (`beam_size = 4`) and reported as **mean ± std across 5 random seeds**.

### Single Experiment (Train & Evaluate)

```bash
# Train TCN baseline (Supervised Frame CE, weight 0.3)
python source/train.py --config configs/table6_architecture/tcn.yaml --seed 42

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

# Table 7: Ablation Studies (Gloss Supervision + Input Features & Multi-view)
python scripts/run_benchmark.py --suite table7 --gpu 0 --seeds 42 43 44 45 46

# Table 8: 6-Fold Leave-One-Subject-Out (LOSO) Cross-Validation
python scripts/run_benchmark.py --suite table8 --gpu 0 --seeds 42 43 44 45 46

# Table 10: Synthetic 5x Data Scaling (offline 5x on S01-S04) + Fine-tuning (beam=4)
python scripts/run_synthetic_scaling.py --gpu 0 --seeds 42 43 44 45 46
```

---

## Benchmark Results

All models share a 6-layer Transformer decoder and are trained under identical hyperparameters (`AdamW`, `lr = 5e-5`, `batch_size = 16`, up to `150` epochs, `patience = 30`, `1,000` warmup steps) across five fixed random seeds (`42–46`). Validation (`S05`) is used strictly for early stopping, checkpoint selection, and choosing the efficiency-optimal reference encoder (`TCN`), while `S06` is held out exclusively for independent test evaluation.

### Table 6 — Architecture Benchmark on VSL-GH (`Val S05` + Independent `Test S06`, 5 Seeds)

| Model | Params (M) | FPS | Val (`S05`) BLEU-4 ↑ | Test (`S06`) BLEU-4 ↑ | Test WER (%) ↓ | Test chrF ↑ | Test ROUGE-L ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ST-GCN + Transformer (Yan et al., 2018) | 21.5 | 110 | 77.25 ± 1.20 | 78.17 ± 1.93 | 21.14 ± 2.09 | 80.14 ± 1.57 | 84.72 ± 1.38 |
| Transformer (Vaswani et al., 2017) | 45.2 | 85 | 83.54 ± 1.72 | 81.09 ± 1.60 | 19.06 ± 1.76 | 83.10 ± 1.79 | 86.23 ± 1.33 |
| **TCN (Bai et al., 2018 — Reference)** | **12.3** | **150** | 82.48 ± 1.01 | 84.23 ± 1.65 | 15.71 ± 1.58 | 86.00 ± 1.60 | 88.74 ± 1.22 |
| Mamba (Gu & Dao, 2023) | 18.4 | 135 | 84.58 ± 0.84 | 84.57 ± 1.74 | **14.88 ± 1.38** | **86.34 ± 1.80** | **89.08 ± 1.28** |
| **Conformer (Gulati et al., 2020)** | 38.6 | 95 | **85.63 ± 0.90** | **84.96 ± 2.04** | 15.17 ± 1.82 | 86.21 ± 1.85 | 88.64 ± 1.37 |

### Table 7 — Ablation Studies on the TCN Reference Encoder (5 Seeds)

| Configuration | BLEU-4 ↑ | WER (%) ↓ | chrF ↑ | ROUGE-L ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **(a) Gloss Supervision** (`ctc` / `fce` weights) | | | | |
| CTC Only (`0.5 / 0.0`) | 62.80 ± 3.93 | 35.70 ± 4.09 | 65.83 ± 3.47 | 73.06 ± 3.01 |
| CTC + Supervised (`0.3 / 0.3`) | 81.77 ± 2.83 | 18.09 ± 2.75 | 83.48 ± 2.03 | 86.68 ± 1.84 |
| Gloss-Free (`0.0 / 0.0`) | 81.99 ± 1.68 | 18.00 ± 1.85 | 83.62 ± 1.44 | 86.63 ± 1.19 |
| **Supervised Frame CE (`0.0 / 0.3`)** | **84.23 ± 1.65** | **15.71 ± 1.58** | **86.00 ± 1.60** | **88.74 ± 1.22** |
| **(b) Input Features & Fusion** | | | | |
| w/o Face — Pose & Hands only | 81.26 ± 0.77 | 18.72 ± 1.02 | 83.27 ± 0.79 | 86.52 ± 0.76 |
| Multi-view Front + Side | 83.33 ± 1.86 | 16.10 ± 1.87 | 85.44 ± 1.66 | 88.52 ± 1.20 |
| w/o Velocity | 83.73 ± 0.78 | 16.06 ± 1.08 | 85.27 ± 0.83 | 88.13 ± 0.70 |
| **Baseline: Front + Face + Vel.** | **84.23 ± 1.65** | **15.71 ± 1.58** | **86.00 ± 1.60** | **88.74 ± 1.22** |

### Table 8 — LOSO Cross-Validation (TCN Supervised, 300 Sentences, 5 Seeds per Fold)

| Signer | BLEU-4 ↑ | WER (%) ↓ | chrF ↑ | ROUGE-L ↑ |
| :--- | :---: | :---: | :---: | :---: |
| S01 | 87.61 ± 0.81 | 11.99 ± 0.70 | 88.63 ± 0.82 | 90.98 ± 0.59 |
| S02 | 90.21 ± 0.94 | 9.11 ± 0.74 | 91.03 ± 0.92 | 93.02 ± 0.64 |
| S03 (Left-handed) | 80.66 ± 0.64 | 19.05 ± 0.87 | 82.42 ± 0.60 | 86.24 ± 0.68 |
| S04 | 72.71 ± 1.50 | 26.93 ± 1.41 | 74.67 ± 1.44 | 79.85 ± 1.11 |
| S05 | 82.70 ± 1.45 | 16.98 ± 1.51 | 83.98 ± 1.43 | 87.19 ± 0.96 |
| S06 | 86.54 ± 0.82 | 13.82 ± 1.02 | 87.59 ± 0.74 | 89.54 ± 0.91 |
| **Avg. (6 folds)** | **83.41 ± 5.72** | **16.31 ± 5.74** | **84.72 ± 5.33** | **87.80 ± 4.21** |

### Table 10 — Downstream Validation under Synthetic Data Scaling (S06 Test Split, 5 Seeds, Beam = 4)

| Training Strategy | BLEU-4 ↑ | WER (%) ↓ | chrF ↑ | ROUGE-L ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (Original VSL-GH) | 84.23 ± 1.65 | 15.71 ± 1.58 | 86.00 ± 1.60 | **88.74 ± 1.22** |
| **Synthetic 5× Scaling + Fine-tuning** | **84.98 ± 1.90** | **15.19 ± 1.88** | **86.32 ± 1.69** | 88.61 ± 1.50 |

---

## Ethics & Acknowledgements

- **Ethical Approval & Informed Consent:** All six deaf signers (5 male, 1 female; born 1992–2011; HCMC-raised; identities anonymised as `S01–S06`) provided written informed consent for video recording and open-access research release, with protocol review and support from the **Centre for Research and Education of the Deaf and Hard of Hearing (CED)**.
- **Acknowledgements:** We thank the **Centre for Research and Education of the Deaf and Hard of Hearing (CED)** for expert sign language support throughout data collection and annotation, the physicians at **Tan Hung General Hospital** for clinical validation of the 300 sentences, and the six deaf participants who contributed their time.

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
