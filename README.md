# PITH: Parameter InheriTance HyperNetwork

<p align="center">
  <strong>Unlocking Pre-trained Weights:<br>
  Parameter Inheritance for Zero-Shot Initialization</strong>
</p>

<p align="center">
  <a href="https://cvpr.thecvf.com/virtual/2026/poster/38910"><img src="https://img.shields.io/badge/CVPR-2026-blue.svg" alt="CVPR 2026"></a>
  <a href="https://github.com/mathieuxu/PITH-Parameter-InheriTance-HyperNetwork"><img src="https://img.shields.io/badge/Code-GitHub-black.svg" alt="Code"></a>
  <img src="https://img.shields.io/badge/PyTorch-2.2-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/Task-Zero--Shot%20Initialization-2ea44f.svg" alt="Zero-shot initialization">
</p>

Official implementation of **Parameter InheriTance HyperNetwork (PITH)**, accepted to **CVPR 2026**. PITH is a graph-hypernetwork framework for **zero-shot parameter initialization**: it directly inherits knowledge from pre-trained weights and generates initialization parameters for target networks with different configurations.

<p align="center">
  <img src="assets/pith_overview.png" width="980" alt="Overview of GHN, TAL, and PITH">
</p>

## Highlights

- **Direct parameter inheritance.** Instead of only using pre-trained models as soft-label teachers, PITH directly projects internal pre-trained weights into target model parameters.
- **Zero-shot initialization.** A PITH-initialized network can achieve competitive accuracy immediately after initialization, without downstream training or fine-tuning.
- **Flexible target architectures.** PITH predicts parameters for ViT-style models with different depths and hidden dimensions.
- **Dual-pathway decoder.** PITH combines a projection pathway that inherits pre-trained weights with an original pathway that predicts residual parameters.
- **ImageNet-1K zero-shot initialization.** On the official validation set, 12-layer ViT-Base reaches **50.118%** Top-1 with PITH and **44.182%** with TAL. The **53.35%** PITH result in the paper uses a [different evaluation split](#imagenet-1k-zero-shot-initialization).

## Method Overview

Graph HyperNetworks (GHNs) predict parameters from a target architecture graph. Recent methods such as TAL use pre-trained models through indirect functional supervision, for example soft labels. PITH asks a more direct question: can we inherit the actual pre-trained weights?

PITH introduces a **parameter projection mechanism**. Given a pre-trained model with parameters \(W_p\), the hypernetwork dynamically generates projection matrices \(P\) and \(Q\), and maps the pre-trained weights into the target model space:

```text
W_proj = P W_p Q^T
```

The final target parameters are produced by combining two sources:

```text
W_target = alpha * W_proj + (1 - alpha) * W_pred
```

where `W_proj` comes from projected pre-trained parameters and `W_pred` comes from the original hypernetwork decoder.

<p align="center">
  <img src="assets/pith_method.png" width="980" alt="PITH parameter inheritance mechanism">
</p>

PITH further uses **progressive dimension expansion**, replacing large-stride dimensional jumps with gradual MLP-based expansion. This stabilizes parameter generation and reduces information loss when producing weights for target networks of different sizes.

## Main Results

### ImageNet-1K Zero-shot Initialization

**Evaluation split clarification.** The paper's PITH and TAL results, including **53.35%** for PITH on ViT-Base, were measured on a GHN-style holdout drawn from ImageNet-1K training images. We also evaluated the original checkpoints on the **official ImageNet-1K validation set**. Both splits contain 50,000 images. All results below are Top-1 accuracy (%) for 12-layer ViTs evaluated immediately after parameter generation, with no target-model training. Compare methods within each split.

#### Official ImageNet-1K validation (additional evaluation)

We evaluated the original 200-epoch TAL and PITH hypernetwork checkpoints in FP32 without further updates. Each hypernetwork was trained on 1,231,167 images after the holdout was removed. These results were first shared in [issue #1](https://github.com/mathieuxu/PITH-Parameter-InheriTance-HyperNetwork/issues/1#issuecomment-6357931792).

| Method | Tiny | Small | Base |
| --- | ---: | ---: | ---: |
| TAL | 35.068 | 43.862 | 44.182 |
| **PITH** | **43.530** | **49.986** | **50.118** |
| PITH gain over TAL (percentage points) | +8.462 | +6.124 | +5.936 |

#### GHN-style holdout for PITH and TAL (original paper)

[Figure 3 of the CVPR paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Xu_Unlocking_Pre-trained_Weights_Parameter_Inheritance_for_Zero-Shot_Initialization_CVPR_2026_paper.pdf#page=5) reports the following results. The GHN loader reserves the last 50 samples **in each of 1,000 classes** in dataset order from `train/` for evaluation. This holdout applies to hypernetwork training. A pretrained teacher may have seen these images during its own training.

| Method | Tiny | Small | Base |
| --- | ---: | ---: | ---: |
| GHN-3 | 34.95 | 35.33 | 33.74 |
| LoGAH | 26.31 | 44.82 | 44.85 |
| TAL | 37.63 | 46.74 | 46.81 |
| **PITH** | **46.35** | **53.27** | **53.35** |

The GHN-3 and LoGAH rows are reproduced from the paper for context. The split verification and additional evaluation cover PITH and TAL only.

On this split, the ViT-Base gain over TAL is **6.54 percentage points**. On official validation the gain is **5.936 percentage points**.

### ImageNet-1K After Further Training

These are the paper's results after 75 epochs of target-model training (Table 1). The additional official-validation evaluation above covers zero-shot initialization only.

| Model | RandInit | GHN-3 | LoGAH | TAL | PITH |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small | 64.38 | 49.73 | 64.53 | 65.48 | **67.19** |
| Base | 61.31 | 45.08 | 62.45 | 64.28 | **67.29** |

### Decathlon and Unseen Tasks

On Visual Domain Decathlon tasks, PITH consistently outperforms prior hypernetwork initializers in both untrained and trained settings. It also shows strong transfer to unseen downstream tasks such as Fashion-MNIST, FER2013, and HAM10000.

Please refer to the paper for full tables, ablations, and analysis.

## Repository Structure

```text
PITH-Parameter-InheriTance-HyperNetwork/
├── README.md
├── assets/
│   ├── pith_overview.png
│   └── pith_method.png
└── pith/
    ├── train_pith.py
    ├── train_pith_decathlon.py
    ├── vit_generator.py
    ├── task_embeddings.pt
    ├── ghn3/
    │   ├── nn_pith.py
    │   └── trainer_pith.py
    └── ghn3_mtl/
        ├── nn_pith.py
        └── trainer_pith.py
```

Key files:

- `pith/train_pith.py`: trains PITH on ImageNet with ViT-L/16 teacher support.
- `pith/train_pith_decathlon.py`: multi-task PITH training on Decathlon datasets.
- `pith/ghn3/nn_pith.py`: PITH hypernetwork and parameter inheritance modules.
- `pith/ghn3_mtl/nn_pith.py`: multi-task PITH hypernetwork implementation.
- `pith/vit_generator.py`: generates the ViTs+-1K architecture dataset.
- `pith/sample.py`: temperature-based sampler for multi-task training.

## Installation

Clone the repository:

```bash
git clone https://github.com/mathieuxu/PITH-Parameter-InheriTance-HyperNetwork.git
cd PITH-Parameter-InheriTance-HyperNetwork/pith
```

Create the conda environment:

```bash
conda env create -f env.yml
conda activate ghn
```

Install PPUDA:

```bash
pip install git+https://github.com/facebookresearch/ppuda.git
```

The provided environment is based on PyTorch 2.2. If your CUDA version differs, install the matching PyTorch build from the official PyTorch installation guide.

## Data Preparation

### ImageNet

Prepare ImageNet-1K in the standard torchvision folder format:

```text
/path/to/imagenet/
├── train/
│   ├── n01440764/
│   └── ...
└── val/
    ├── n01440764/
    └── ...
```

**ImageNet split names in the code.** The bundled [PPUDA loader](pith/ppuda-main/ppuda/vision/loader.py) uses the following conventions for its evaluation queue. In both cases [the dataset wrapper](pith/ppuda-main/ppuda/vision/imagenet.py) sets `split='val'`, so check the source directory as well as the flag.

| `image_loader` argument | Evaluation images | Split to report |
| --- | --- | --- |
| `test=False` | Last 50 samples per class from `train/` | GHN-style holdout |
| `test=True` | All 50,000 images from `val/` | Official ImageNet-1K validation |

Here `test=True` is the loader's name for official validation. Neither evaluation uses the hidden ImageNet test set. [The training script](pith/train_pith.py) uses `test=False` to exclude the holdout from hypernetwork training and takes only the training queue. Keep that setting for training and select the evaluation queue separately.

### Visual Domain Decathlon

The Decathlon training script expects COCO-style annotation files and image folders:

```text
./data/decathlon/
├── annotations/
│   ├── aircraft_train.json
│   ├── aircraft_val.json
│   └── ...
├── decathlon_mean_std.pickle
└── ...
```

The default tasks are:

```text
aircraft, cifar100, daimlerpedcls, dtd, gtsrb, omniglot, svhn, ucf101, vgg-flowers
```

## Architecture Dataset

Generate the ViTs+-1K architecture dataset with:

```bash
python vit_generator.py
```

## Training

### Train PITH on ImageNet

```bash
python train_pith.py \
    -n -v 50 --ln --amp -m 1 \
    --name pith-imagenet \
    -d imagenet --data_dir /path/to/imagenet \
    --batch_size 512 --hid 128 --lora_r 90 --layers 5 --heads 16 \
    --opt adamw --lr 0.3e-3 --wd 1e-2 --scheduler cosine-warmup \
    --debug 0 --max_shape 4096 --lora --use_teacher
```

### Multi-task Training on Decathlon

Before running Decathlon training, place the ImageNet-trained checkpoint at:

```text
pith/checkpoints/pith/checkpoint.pt
```

Then run:

```bash
python train_pith_decathlon.py \
    -n -v 50 --ln -e 100 --amp -m 1 \
    --name pith-decathlon \
    -d imagenet --data_dir /path/to/imagenet \
    --batch_size 256 --hid 128 \
    --lora_r 90 --layers 5 --heads 16 \
    --opt adamw --lr 0.3e-3 --wd 1e-2 --scheduler cosine-warmup \
    --debug 0 --max_shape 4096 --lora --use_teacher
```

### Distributed Training

Both training scripts use PyTorch DistributedDataParallel when launched with `torchrun`:

```bash
torchrun --nproc_per_node 8 train_pith.py \
    -n -v 50 --ln --amp -m 1 \
    --name pith-imagenet \
    -d imagenet --data_dir /path/to/imagenet \
    --batch_size 512 --hid 128 --lora_r 90 --layers 5 --heads 16 \
    --opt adamw --lr 0.3e-3 --wd 1e-2 --scheduler cosine-warmup \
    --debug 0 --max_shape 4096 --lora --use_teacher
```

## Citation

If this repository is useful for your research, please cite:

```bibtex
@inproceedings{xu2026pith,
  title     = {Unlocking Pre-trained Weights: Parameter Inheritance for Zero-Shot Initialization},
  author    = {Xu, Jiaze and Xia, Shiyu and Lv, Jiaqi and Geng, Xin},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year      = {2026}
}
```

## Acknowledgements

This codebase builds on Graph HyperNetworks, LoGAH, TAL, and [PPUDA](https://github.com/facebookresearch/ppuda). We thank the authors for releasing their code and models.

## Contact

For questions, please open an issue in this repository.
