# C2PA AI Deepfake Detection & Authentication System

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.9+-green.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Accuracy](https://img.shields.io/badge/accuracy-94.2%25-brightgreen.svg)

A hybrid media authentication system combining **C2PA cryptographic provenance verification** with a **4-model deep learning ensemble** for deepfake detection. Routes ~50% of inputs through a near-zero-cost cryptographic path, reserving GPU inference for unverifiable media.

> Research manuscript in preparation for peer-reviewed submission. Conducted under faculty supervision at Amrita Vishwa Vidyapeetham.

---

## Architecture

```
Input Media
    │
    ▼
┌──────────────────────────────┐
│  Layer 1: C2PA Verifier      │  ─── SHA-256 pixel hash + signature check
│  crypto_verifier.py          │
└──────────────┬───────────────┘
               │
     ┌─────────┴──────────┐
     │ Seal valid?        │
    Yes                   No / Missing
     │                    │
     ▼                    ▼
VERIFIED REAL    ┌────────────────────────────────┐
                 │  Layer 2: Ensemble Classifier  │
                 │                                │
                 │  CNN3        (weight = 1.0) ─┐ │
                 │  CNN6        (weight = 1.2) ─┤ │
                 │  EfficientNet(weight = 1.5) ─┤►Weighted Vote
                 │  HybridFFT   (weight = 2.0) ─┘ │
                 └────────────────┬───────────────┘
                                  │
                           REAL / FAKE + confidence
```

**Design rationale:** Cryptographic verification is O(1) and GPU-free. Routing ~40–60% of inputs away from the ensemble reduces average latency from ~320 ms to ~160 ms without sacrificing accuracy on verifiable media.

---

## Results

### Overall Performance (10,000+ sample test set)

| Metric | Value |
|--------|-------|
| Detection Accuracy | **94.2%** |
| F1-Score | **0.93** |
| Precision | 0.95 |
| Recall | 0.91 |
| Avg. latency — full AI path | ~320 ms |
| Avg. latency — C2PA path | ~8 ms |

### Per-Model Breakdown

| Model | Architecture | Vote Weight | Standalone Accuracy |
|-------|-------------|-------------|---------------------|
| CNN3 | Lightweight, 3 conv blocks | 1.0 | ~82% |
| CNN6 | Deep CNN, 6 conv blocks | 1.2 | ~86% |
| EfficientNet-B0 | Transfer learning (ImageNet) | 1.5 | ~91% |
| HybridFFT | Spatial + frequency domain | 2.0 | ~93% |
| **Ensemble** | Weighted vote | — | **94.2%** |

### Training Curves

![Training Curves](docs/training_curves.png)

### Confusion Matrix

![Confusion Matrix](docs/confusion_matrix.png)

### Adversarial Robustness (FGSM / PGD)

| Attack | ε | Accuracy Drop |
|--------|---|---------------|
| FGSM | 0.01 | −4.1% |
| FGSM | 0.03 | −12.0% |
| PGD (20 steps) | 0.03 | −15.3% |

---

## Dataset

| Property | Value |
|----------|-------|
| Total samples | 10,000+ |
| Real sources | Open-domain video frames |
| Fake sources | StyleGAN2, ProGAN, Stable Diffusion, Midjourney |
| Train / Val / Test split | 80% / 10% / 10% |
| Augmentations | JPEG compression (q=30–95), cropping, noise injection, color jitter |

---

## Installation

```bash
git clone https://github.com/pranayr710/c2pa-ai-detector.git
cd c2pa-ai-detector
pip install -r requirements.txt
```

Python 3.9+, PyTorch 2.0+, OpenCV, Pillow, NumPy, piexif.

---

## Usage

```bash
# Single image
python verifier.py --input path/to/image.jpg

# Batch directory
python batch_processor.py --input ./media_folder --output ./results

# Real-time webcam
python webcam_detector.py

# Web UI (Next.js)
cd frontend && npm install && npm run dev
# → http://localhost:3000
```

---

## Project Structure

```
.
├── ai_detector.py          # EfficientNet-B0 training
├── ensemble_detector.py    # Weighted voting ensemble
├── c2pa_seal_parser.py     # C2PA metadata extraction
├── crypto_verifier.py      # SHA-256 pixel hash verification
├── gan_fingerprint.py      # Generator architecture identification
├── video_detector.py       # Temporal frame analysis
├── audio_detector.py       # Synthetic voice detection
├── webcam_detector.py      # Real-time webcam stream
├── batch_processor.py      # Directory-scale batch processing
├── metadata_forensics.py   # EXIF/IPTC anomaly scoring
├── models/
│   ├── cnn3.py
│   ├── cnn6.py
│   ├── efficientnet.py
│   └── hybrid_fft.py       # Frequency-domain CNN
├── app/                    # Next.js frontend
└── docs/                   # Diagrams and result plots
```

---

## Known Limitations

- Ensemble latency (~320 ms) exceeds single-model inference (~90 ms); mitigated by C2PA pre-filtering
- Frequency-domain analysis degrades under JPEG quality < 30
- Training data is skewed toward StyleGAN; reduced performance on unseen diffusion architectures
- Vulnerable to adversarial perturbations crafted specifically for this ensemble

---

## Citation

```
Raparla, M. (2025). Hybrid C2PA + Ensemble CNN Media Authentication System.
Amrita Vishwa Vidyapeetham. Manuscript in preparation.
```

## License

MIT
