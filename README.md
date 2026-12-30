# Codec-Standardized Explainable AI-Generated Music Detection (ResNet-18)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)
![Demo](https://img.shields.io/badge/Gradio%20Demo-Coming%20Soon-lightgrey)

A lightweight (`44.7 MB`), leakage-free, codec-standardized, and explainable AI-generated music detection framework built on a single-channel pretrained **ResNet-18** architecture, systematically comparing **10-second** and **30-second** temporal segmentation pipelines.

---

## Overview

Modern full-song generative platforms (such as Suno and Udio) synthesize studio-grade vocals and instrumentals that are difficult to distinguish from human recordings. In practice, audio detectors often fail due to bitrate/codec shortcuts, segment-level data leakage across splits, distribution shifts on unseen generators (out-of-domain / OOD), and opaque black-box predictions.

This project addresses those gaps with an end-to-end experimental pipeline:
- **Multi-Source Benchmark (`7,158` tracks/clips):** Combines human recordings (`339` `Lagu Asli` + `455` `FMA_Full`) with four AI sources (`5,521` `FakeMusicCaps` 10s clips, `298` `SONICS_Suno`, `296` `SONICS_Udio`, and `249` external `Suno AI` full songs).
- **Deterministic MP3 Codec Standardization:** Converts all tracks to `16 kHz` mono and re-encodes via an `ffmpeg` RAM pipe to deterministic MD5-selected `128/192/256 kbps` MP3 bitrates before decoding to `float32`, preventing codec shortcuts across sources.
- **Leakage-Free Song-Level Splitting:** Enforces `70/15/15` `GroupShuffleSplit` (`seed = 42`) by `song_group`, binding shared `FakeMusicCaps` YouTube IDs with the `FMC_` prefix and verifying zero overlap across partitions.
- **2 x 2 Experimental Matrix:** Compares **Model B (`10s` native, `hop_length = 256`, `128 x 626`, `34,465` valid segments)** against **Model A (`30s` with `np.tile` bootstrapping, `hop_length = 512`, `128 x 938`, `14,824` valid segments)** across `test_only` (zero-shot OOD) and `train` (multi-generator adaptation).
- **Single-Channel Pretrained ResNet-18:** Sums the pretrained ImageNet RGB `conv1` weights `(64, 3, 7, 7)` into a single-channel `(64, 1, 7, 7)` kernel while leveraging `AdaptiveAvgPool2d` so both `10s` and `30s` spectrogram widths share the exact same architecture.
- **Forensic Grad-CAM Audit:** Applies `Grad-CAM` on `layer4[-1]` for the highest-scoring segment and decomposes normalized activation energy across three *Slaney Mel* frequency bands (`< ~845 Hz` [bins `0-34`], `~845-3,180 Hz` [bins `35-89`], and `> ~3,180 Hz` [bins `90-127`]).

---

## Key Results Snapshot

- **Song-Level Accuracy (`Model B, 10s`):** Achieves **`100.00%` song accuracy** on both `test_only` (`1,037` songs, `207/207` non-FMC full songs) and `train` (`1,074` songs, `241/241` non-FMC full songs) with **`0` human false positives** (vs. `2` human false positives on `Model A, 30s`).
- **Segment Equal Error Rate (EER):** Reduces segment EER to **`0.16%`** (`test_only`) and **`0.35%`** (`train`) with `10s`, compared to `0.55%` and `0.72%` with `30s` (note: on `train`, `Model A` reaches slightly higher in-domain AI segment recall at `99.93%` vs. `99.76%`).
- **Out-of-Domain Generalization & Adaptation:** On `249` zero-shot external `Suno AI` songs (`usesuno.com`), song-level mean detection drops to `8.03%` (`10s`) and `3.61%` (`30s`), though `60.24%` (`150/249`) of OOD tracks still trigger at least one localized `10s` segment (`max >= 0.5`). Including the source in `train` raises held-out `Suno AI` (`38` songs) detection to **`99.50%` segments (`10s`) and `100.00%` songs** with `127/127` human songs preserved on `Model B`.
- **Visual Explainability Case Study (`Model B, train`):** On unseen AI track *Ashes of Valor* (`99.9%` peak segment score), **`82.8%`** of Grad-CAM energy concentrates above `~845 Hz` (`45.6%` above `~3,180 Hz`), whereas unseen human track *mejikuhibiniu* scores **`0.00%` AI** across all 20 segments with **`0.0%`** high-band focus.

---

## Repository Structure

```text
ai-music-detection-resnet18/
|-- src/                  # Modular Python code (preprocessing, dataset, model, train, evaluate, gradcam)
|-- notebooks/            # Kaggle & Colab notebooks for preprocessing and training
|-- results/
|   `-- figures/          # Metric summaries, Confusion Matrices, ROC plots, and Grad-CAM visuals
|-- docs/                 # Dataset reproduction guide and technical documentation
|-- .gitignore            # Excludes raw audio, .npy spectrograms, model weights, and credentials
|-- LICENSE               # MIT License
|-- README.md             # Project documentation
`-- requirements.txt      # Python dependencies
```

---

## Getting Started

### Prerequisites
- **Python 3.10+**
- **`ffmpeg`** installed and available on your system `PATH` (required for `16 kHz` mono conversion and deterministic MP3 standardization)

### Installation
```bash
git clone https://github.com/<your-username>/ai-music-detection-resnet18.git
cd ai-music-detection-resnet18
pip install -r requirements.txt
```

### Dataset & Weights Note
Raw audio tracks (`.mp3`, `.wav`, `.flac`, etc.) and extracted `.npy` spectrograms are intentionally excluded from this repository due to file size limits and third-party audio licensing. Reproduction instructions will be added in `docs/DATASET.md`, and pretrained model weights (`44.7 MB`) will be distributed via **GitHub Releases** and **Hugging Face Spaces**.

---

## Development Roadmap

- [x] **Day 1:** Initialize repository structure, `README.md`, `MIT` license, `.gitignore`, and `requirements.txt`
- [ ] **Day 2:** Add preprocessing notebook/module (`16 kHz` mono + MD5 MP3 standardization) and dataset guide (`docs/DATASET.md`)
- [ ] **Day 3:** Add song-level dataset loader (`GroupShuffleSplit`), single-channel `ResNet-18` definition, and central configuration
- [ ] **Day 4:** Add training pipeline (`BCEWithLogitsLoss`, `AdamW`, `CosineAnnealingLR`, early stopping) and training notebook
- [ ] **Day 5:** Add multi-level evaluation scripts (`metrics_summary.md`) and benchmark result plots (`results/figures/`)
- [ ] **Day 6:** Add single-track CLI inference and `layer4` Grad-CAM attribution across three *Slaney Mel* bands
- [ ] **Day 7:** Build interactive Gradio demo application (`app.py`) and case study visual documentation
- [ ] **Day 8:** Publish pretrained weights (`v1.0.0` release) and deploy public Hugging Face Spaces live demo
- [ ] **Day 9:** Final end-to-end installation verification and documentation polish

---

## Authors & Acknowledgments

**Kelompok Padang Allo** - Informatics, Universitas Multimedia Nusantara (Banten, Indonesia):
- Abthal Akbar
- Dheryl Christofer Yahya
- Michelle Olivia Herijanto
- Sebastian Benaya
- William Asabha Purnamadjaja

We thank the Informatics Study Program at Universitas Multimedia Nusantara, our Deep Learning course lecturers, Kaggle for GPU compute, and the creators of **FakeMusicCaps**, **SONICS**, and **Free Music Archive (FMA)**.

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
