# Texture vs. Shape Bias in ResNet-50 — BDD100K Driving Scenes

**IST 348 — Deep Learning and Computer Vision**  
**Varsha Shetty | Claremont Graduate University**

---

## Overview

This project investigates **texture bias vs. shape bias** in convolutional neural networks applied to autonomous driving scene classification. Three ResNet-50 variants are trained on the [BDD100K](https://bdd-data.berkeley.edu/) dataset to classify weather conditions, then stress-tested using AdaIN style transfer to measure how much each model relies on surface texture vs. structural cues.

**Research question:** Does pretraining on Stylized-ImageNet (SIN), which is known to reduce texture bias, lead to more robust driving-scene classifiers under adverse visual conditions?

---

## Project Structure

```
bdd100k_project/
├── bdd100k_pipeline.ipynb        # Data loading, EDA, and DataLoader setup
├── bdd100k_models.ipynb          # Three-model training pipeline
├── adain_stylization.ipynb       # AdaIN style transfer on BDD100K images
├── evaluate_stylized.ipynb       # Texture bias evaluation across alpha levels
├── gradcam_visualization.ipynb   # Grad-CAM attention analysis
├── run_stylization.sh            # HPC shell script for stylization batch jobs
├── pytorch-AdaIN/                # AdaIN implementation (naoto0804)
├── model_results/                # Saved checkpoints, plots, and metrics
│   ├── m1_imagenet_bdd.pth
│   ├── m2_bdd100k_finetuned.pth
│   ├── m3_sin_bdd100k.pth
│   ├── resnet50_sin.pth.tar      # Geirhos et al. SIN pretrained weights
│   ├── results_summary.json
│   ├── stylized_results.json
│   ├── curves_M{1,2,3}.png
│   ├── confusion_M{1,2,3}.png
│   ├── roc_M{1,2,3}.png
│   ├── gradcam_M{1,2,3}.png
│   ├── gradcam_original.png
│   ├── gradcam_stylized.png
│   ├── gradcam_comparison.png
│   ├── condition_degradation.png
│   ├── stylized_degradation_curve.png
│   └── stylized_results_table.png
├── flowcharts-diagrams/
│   └── ADAIN.drawio.png
├── eda_distributions.png
├── eda_sample_images.png
├── eda_stylized_comparison.png
├── adain_pipeline.png
├── Milestone_Report_Shetty.pdf
└── Presentation_Shetty_v2.pptx
```

---

## Dataset

**BDD100K** (Berkeley DeepDrive 100K) — 100,000 driving images annotated with scene-level attributes:

| Attribute | Classes |
|---|---|
| Weather | clear, overcast, rainy, foggy, snowy, partly cloudy |
| Time of day | daytime, dawn/dusk, night |
| Scene | city street, highway, residential, etc. |

**Split used:**

| Split | Size | Source |
|---|---|---|
| Train | 59,500 | 85% of official train set |
| Val | 10,500 | 15% of official train set (stratified) |
| Test | 10,000 | Official 100k/val set |

The dataset has significant class imbalance (clear: ~32K, foggy: ~110), addressed with weighted CrossEntropyLoss.

---

## Models

All three models use a **ResNet-50 backbone** with a custom classifier head:

```
Linear(2048→512) → BatchNorm → ReLU → Dropout(0.5)
Linear(512→256)  → BatchNorm → ReLU → Dropout(0.25)
Linear(256→6)
```

| Model | Initialization | Description |
|---|---|---|
| **M1** | ImageNet-1K | Standard pretrained baseline, head trained on BDD100K |
| **M2** | ImageNet-1K | Full fine-tune on BDD100K (both phases) |
| **M3** | SIN (Geirhos et al. 2019) | Stylized-ImageNet init, then fine-tuned on BDD100K |

**Training strategy — two-phase transfer learning:**

- **Phase 1** (10 epochs, lr=1e-3): Freeze backbone, train classifier head only
- **Phase 2** (up to 25 epochs, lr=1e-4): Unfreeze all layers, full fine-tune with early stopping (patience=7)

Gradient clipping (`clip_grad_norm_`, max_norm=10.0) is applied throughout to stabilize training on imbalanced data.

---

## Results

### Overall Test Accuracy

| Model | Val Acc | Test Acc | Test Loss |
|---|---|---|---|
| M1 — ImageNet Baseline | 82.57% | 82.55% | 0.6644 |
| M2 — BDD100K Fine-Tuned | 82.58% | **83.01%** | **0.6347** |
| M3 — SIN + BDD100K | 82.68% | 82.62% | 0.6911 |

### Per-Condition Accuracy

| Condition | M1 (ImageNet) | M2 (BDD FT) | M3 (SIN+BDD) |
|---|---|---|---|
| clear | 86.55% | 85.47% | **86.68%** |
| rainy | 68.43% | **74.53%** | 69.11% |
| foggy | 15.38% | **30.77%** | 7.69% |
| daytime | 76.31% | **79.08%** | 76.90% |
| night | **92.54%** | 89.31% | 91.59% |

M2 outperforms both other models on adverse weather (rainy, foggy), showing that driving-domain fine-tuning helps more than shape bias for condition-specific robustness.

### Texture Bias Evaluation (AdaIN Stylization)

Models were evaluated on val images stylized at increasing alpha levels. A steeper accuracy drop indicates stronger texture dependence.

| Model | α=0 (original) | α=0.5 | α=0.75 | α=1.0 | Drop |
|---|---|---|---|---|---|
| M1 (ImageNet) | 81.19% | 38.52% | 20.71% | 15.04% | 66.15% |
| M2 (BDD FT) | 81.96% | 39.42% | 21.58% | 15.32% | **66.64%** |
| M3 (SIN+BDD) | 80.59% | 33.77% | 19.74% | 15.55% | **65.05%** |

M3 shows the smallest accuracy drop (65.05%), consistent with SIN pretraining reducing texture bias — but the margin is small, suggesting driving fine-tuning partially overrides the SIN shape bias.

---

## AdaIN Stylization Pipeline

Style transfer is performed using [pytorch-AdaIN](https://github.com/naoto0804/pytorch-AdaIN) (Huang & Belongie, 2017). Driving scenes are stylized using WikiArt paintings at three alpha levels (0.5, 0.75, 1.0):

- **α=0.5**: mild texture transfer, structure mostly preserved
- **α=0.75**: moderate texture scramble
- **α=1.0**: full style transfer, maximal texture replacement

~5,000 training images are sampled stratified by weather condition and stylized; the full 10,000 val images are stylized for evaluation.

---

## Grad-CAM Analysis

Gradient-weighted Class Activation Mapping (Grad-CAM) is applied to the last residual block (`layer4[-1]`) of each model to visualize attention patterns:

- On **original images**: models attend to scene-level regions (sky, road surface)
- On **fully stylized images** (α=1.0): M3 shows more stable structural attention (lane edges, road geometry); M1/M2 show more scattered heatmaps

---

## Requirements

```
torch >= 2.0
torchvision
numpy
matplotlib
Pillow
scikit-learn
tqdm
opencv-python   # for Grad-CAM overlay
gdown           # for downloading AdaIN pretrained models
```

Install:
```bash
pip install torch torchvision numpy matplotlib Pillow scikit-learn tqdm opencv-python gdown
```

---

## Reproducing the Experiments

> All notebooks were run on **Laguna HPC** (CGU) with an NVIDIA L40S GPU. HPC paths (`/scratch/SHETTYV3468@cgu.edu/...`) must be updated to match your environment. Set `BASE` in each notebook to your project root.

**1. Data pipeline**

Open and run `bdd100k_pipeline.ipynb`. Update the `BASE` path to point to your BDD100K download.

**2. Model training**

Open and run `bdd100k_models.ipynb`. Downloads the SIN checkpoint automatically. Total training time: ~5 hours on L40S.

**3. AdaIN stylization**

Run `adain_stylization.ipynb`, or on an HPC cluster:
```bash
bash run_stylization.sh
```

**4. Texture bias evaluation**

Run `evaluate_stylized.ipynb`. Requires the three `.pth` checkpoints and the stylized image directories.

**5. Grad-CAM visualizations**

Run `gradcam_visualization.ipynb`. Requires `opencv-python` and the three `.pth` checkpoints.

---

## Key References

- Geirhos et al. (2019). *ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness.* ICLR 2019.
- Yu et al. (2020). *BDD100K: A Diverse Driving Dataset for Heterogeneous Multitask Learning.* CVPR 2020.
- Huang & Belongie (2017). *Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization.* ICCV 2017.
- Selvaraju et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV 2017.

---

## Hardware

- GPU: NVIDIA L40S (48 GB VRAM)
- Cluster: Laguna HPC, Claremont Graduate University
- Total training time: ~5 hours (all 3 models)
