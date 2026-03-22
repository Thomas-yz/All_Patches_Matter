# All Patches Matter, More Patches Better: Enhance AI-Generated Image Detection via Panoptic Patch Learning

<div align="center">

[![Venue](https://img.shields.io/badge/Venue-ICLR%202026-red)](https://iclr.cc/virtual/2026/poster/10007395)
[![Paper](https://img.shields.io/badge/Paper-OpenReview-green)](https://openreview.net/forum?id=ob7PJs8kPU)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Official Repository for Panoptic Patch Learning (PPL) Framework**

</div>

---

## 📋 Overview

This repository provides the official implementation of **Panoptic Patch Learning (PPL)**, a novel framework designed to significantly enhance the generalization capabilities of **AI-Generated Content (AIGC) detection** models.

### Key Innovation
PPL overcomes the critical limitation of existing detection methods that over-rely on a minority of localized regions by introducing two core strategies:

- **🎯 Random Patch Replacement**: Enables comprehensive coverage of fake artifacts across the entire image
- **🔗 Patch-Level Contrastive Learning**: Forces the model to learn discriminative features from every single image patch

By compelling the model to extract and learn comprehensive fake artifacts from *every* patch, PPL achieves state-of-the-art performance across multiple AIGC benchmarks while significantly improving generalization to unseen sources.

![Overview](img/pipeline.png)

---

## 📊 Core Benchmark Results (Mean Accuracy)

| Dataset | CLIP Backbone | DINO Backbone |
| :--- | :---: | :---: |
| **GenImage** | 97.2% | 95.9% |
| **DRCT** | 99.50% | 99.06% |
| **Chameleon** | 69.33% | 72.07% |

See supplementary materials for detailed ablation studies.

---

## 🚀 Quick Start

### Installation

Clone the repository and install dependencies:

```bash
git clone https://www.modelscope.cn/Thom4syz/All_Patches_Matter.git
cd All_Patches_Matter
pip install -r requirements.txt
```

### Accessing Pretrained Checkpoints

Due to file size constraints, we do not host the specific model weights (`.pth` files) on GitHub. Instead, all pre-trained checkpoints are hosted exclusively on ModelScope for faster and more reliable downloading.

You can access and download the required weights here:
🔗 **[ModelScope: Thom4syz/All_Patches_Matter](https://www.modelscope.cn/models/Thom4syz/All_Patches_Matter/summary)**

After downloading the necessary checkpoints, please manually move them into your local workspace. Ensure the files are organized exactly as outlined in the **Project Structure** section below before running the code.


---

## 📁 Project Structure

```text
All_Patches_Matter/
├── checkpoint/                 # Pre-trained model weights
│   ├── GenImage_clip_lora_best.pth         ✓ GenImage w/ CLIP (97.2%)
│   ├── GenImage_dino_lora_best.pth         ✓ GenImage w/ DINO (95.9%)
│   ├── DRCT_clip_lora_best.pth             ✓ DRCT w/ CLIP (99.50%)
│   ├── DRCT_dino_lora_best.pth             ✓ DRCT w/ DINO (99.06%)
│   ├── Chameleon_clip_lora_best.pth        ✓ Chameleon w/ CLIP (69.33%)
│   └── Chameleon_dino_lora_best.pth        ✓ Chameleon w/ DINO (72.07%)
│
├── data/                       # Data loading and processing
│   ├── dataset_train.py        # 🎯 Main training dataset loader (Patch-level mixing & shuffling)
│   ├── dataset.py              # Standard dataset loader for evaluation
│   ├── diffusion_rec.py        # Diffusion model-based image reconstruction
│   ├── diffusion_rec_*.py      # Specialized reconstruction pipelines
│   ├── inpaint.py              # Image inpainting utilities
│   └── transform.py            # Data augmentation & transformation
│
├── network/                    # Model architectures
│   ├── combined.py             # 🔗 Core PPL model architecture
│   │   ├── Clip_Lora           # CLIP backbone with LoRA fine-tuning
│   │   └── Clip_Lora_Seg       # Segmentation variant for patch-level learning
│   └── models.py               # Backbone loaders (CLIP, DINO)
│
├── scripts/                    # Training & evaluation scripts
│   ├── train_ppl.py            # 🚀 Main PPL training script
│   ├── train.py                # Alternative training pipeline
│   ├── train_GenImage_*.sh     # GenImage training (CLIP/DINO)
│   ├── train_DRCT_*.sh         # DRCT training (CLIP/DINO)
│   ├── test_*.sh               # Evaluation scripts across datasets
│   └── train_ppl.py            # PPL-specific training logic
│
├── utils/                      # Utility functions
│   ├── utils.py                # Evaluation metrics (FNR, confusion matrix, etc.)
│   ├── losses.py               # Custom loss functions
│   └── __init__.py
│
├── output/                     # Training outputs & results
│   ├── GenImage/               # Dataset-specific checkpoints
│   └── results/                # Inference outputs
│
├── img/                        # Images and visualizations
│   └── pipeline.png            # Architecture diagram
│
├── requirements.txt            # Python dependencies
└── README.md                   # This document
```

---

## 🎯 Method Overview

### Problem Statement
Traditional AIGC detection models face a critical generalization challenge: they tend to over-rely on a minority of localized regions for fake detection. When deployed against unseen AIGC sources, performance degrades significantly.

### PPL Solution
PPL introduces **patch-level learning** as a paradigm shift:

1. **Random Patch Replacement (RPR)**
   - Selects patches from genuine images
   - Replaces patches in generated images
   - Forces model to learn from global context

2. **Patch-Level Contrastive Learning (PCL)**
   - Applies contrastive loss at patch granularity
   - Ensures every patch contributes to discrimination
   - Eliminates regional bias

### Key Results
- **In-distribution**: State-of-the-art on GenImage, DRCT benchmarks
- **Cross-source**: Superior generalization to Chameleon (unseen generators)
- **Efficiency**: LoRA fine-tuning reduces trainable parameters by 99.9%

---

## 🔧 Usage Guide

### Prerequisites
- Python 3.8+
- CUDA 11.8+ (recommended)
- 24GB+ GPU memory for training

### 1. Data Preparation

#### Generate Reconstruction Data
```bash
python data/diffusion_rec_inpainting.py
```

#### Dataset Organization
```
/path/to/dataset/
├── train/
│   ├── real/        # Authentic images
│   └── fake/        # AIGC images
└── test/
    ├── real/
    └── fake/
```

### 2. Training

#### GenImage (CLIP)
```bash
bash scripts/train_GenImage_clip.sh
```

**Configuration**:
- Real images: `/path/to/GenImage/imagenet_ai_0419_sdv4/train/nature`
- Fake images: `/path/to/GenImage/imagenet_ai_0419_sdv4/train/ai`
- Reconstruction: `/path/to/DR/GenImage/.../inpainting1`

#### GenImage (DINO)
```bash
bash scripts/train_GenImage_dino.sh
```

#### DRCT Dataset
```bash
# CLIP backbone
bash scripts/train_DRCT_clip.sh

# DINO backbone
bash scripts/train_DRCT_dino.sh
```

**Configuration**:
- Real images: `/path/to/MSCOCO/train2017`
- Fake images: `/path/to/DRCT_2M/images/stable-diffusion-v1-4/train2017`
- Reconstruction: `/path/to/DRCT_2M/fake_rec_images/.../train2017`

### 3. Evaluation

#### Evaluate on GenImage
```bash
bash scripts/test_GenImage_clip_lora.sh
bash scripts/test_GenImage_dino_lora.sh
```

#### Evaluate on DRCT
```bash
bash scripts/test_DRCT_clip_lora.sh
bash scripts/test_DRCT_dino_lora.sh
```

#### Cross-Source Evaluation (Chameleon)
```bash
bash scripts/test_Chameleon_clip_lora.sh
bash scripts/test_Chameleon_dino_lora.sh
```

**Key Parameters**:
- `--contrastive`: Enable PPL patch-level contrastive learning
- `--is_dire`: Enable DIRE (Diffusion-based Image Reconstruction Enhancement)
- `--mixratio`: Patch replacement ratio (default: 0.5)
- `--lamb`: Contrastive loss weight (default: 0.3)
- `--patchsize`: Patch size in tokens (default: 14 for CLIP)

---

## 📚 Detailed Documentation

### Core Modules

- **[dataset_train.py](data/dataset_train.py)** - Main training dataset loader with patch-level mixing
- **[combined.py](network/combined.py)** - PPL model architecture with LoRA fine-tuning
- **[train_ppl.py](scripts/train_ppl.py)** - Training pipeline with full configuration options
- **[utils.py](utils/utils.py)** - Evaluation metrics (FNR, precision, recall, AUC)

### Configuration Files

Each training script has corresponding shell configuration:
```bash
scripts/train_GenImage_clip.sh    # GenImage + CLIP
scripts/train_DRCT_dino.sh        # DRCT + DINO
scripts/test_Chameleon_clip_lora.sh # Cross-source evaluation
```

---

## 💡 Advanced Usage

### Hyperparameter Tuning

Key PPL parameters in `train_ppl.py`:
- `--lamb` (0.3): Weight for patch-level contrastive loss
- `--mixratio` (0.5): Proportion of patches to replace
- `--mixprob` (0.9): Probability of applying patch replacement
- `--patchsize` (14): ViT patch tokens (14 for CLIP ViT-L/14)

### Data Augmentation Pipeline

Enable test-time augmentation (TTA):
```bash
python scripts/train_ppl.py --post_aug_mode jpeg_40
```

Supports: JPEG compression, scaling, Gaussian blur post-processing attacks.

---

## 📝 Citation

If you find PPL helpful in your research, please cite:

```bibtex
@article{yang2025all,
  title={All Patches Matter, More Patches Better: Enhance AI-Generated Image Detection via Panoptic Patch Learning},
  author={Yang, Zheng and Chen, Ruoxin and Yan, Zhiyuan and Zhang, Ke-Yue and Fu, Xinghe and Wu, Shuang and Shu, Xiujun and Yao, Taiping and Yan, Junchi and Ding, Shouhong and others},
  journal={arXiv e-prints},
  pages={arXiv--2504},
  year={2025}
}
```

---

## 📄 License

This project is released under the [MIT License](LICENSE).

---

## 🤝 Contributing

We welcome contributions! Please feel free to:
- Report bugs and suggest features via [Issues](../../issues)
- Submit pull requests for improvements
- Share results and feedback

---

## 📧 Contact & Support

- **Maintainer**: [Zheng Yang, Ruoxin Chen]
- **Email**: [thomas.yang.zheng@icloud.com, cusmochen@tencent.com]
- **Issues**: Please use the [GitHub Issues](../../issues) page

For questions about the paper or method, please refer to the supplementary materials.

---

## 🙏 Acknowledgements

This work builds upon:
- CLIP ([OpenAI](https://github.com/openai/CLIP))
- DINOv2 ([Meta](https://github.com/facebookresearch/dinov2))
- LoRA ([HuggingFace PEFT](https://github.com/huggingface/peft))
- Stable Diffusion ([HuggingFace](https://huggingface.co/models))
- DRCT ([Github Link](https://github.com/beibuwandeluori/DRCT))

We thank the AIGC detection community for providing benchmark datasets.

---

<div align="center">

**⭐ If you find this work useful, please consider giving us a star!**

</div>