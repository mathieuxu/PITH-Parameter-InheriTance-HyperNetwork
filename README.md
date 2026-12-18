<h1 align="center">PITH</h1>

<p align="center">
  <strong>Unlocking Pre-trained Weights: Parameter Inheritance for Zero-Shot Initialization</strong><br>
  Jiaze Xu &nbsp;·&nbsp; Shiyu Xia &nbsp;·&nbsp; Jiaqi Lv &nbsp;·&nbsp; Xin Geng
</p>

<p align="center">
  <a href="https://cvpr.thecvf.com/virtual/2026/poster/38910"><img src="https://img.shields.io/badge/CVPR-2026-blue.svg" alt="CVPR 2026"></a>
  <a href="https://github.com/mathieuxu/PITH-Parameter-InheriTance-HyperNetwork"><img src="https://img.shields.io/badge/Code-GitHub-black.svg" alt="Code"></a>
  <img src="https://img.shields.io/badge/PyTorch-2.2-ee4c2c.svg" alt="PyTorch">
  <img src="https://img.shields.io/badge/Task-Zero--Shot%20Initialization-2ea44f.svg" alt="Zero-shot initialization">
</p>

<p align="center">
  <a href="https://openaccess.thecvf.com/content/CVPR2026/papers/Xu_Unlocking_Pre-trained_Weights_Parameter_Inheritance_for_Zero-Shot_Initialization_CVPR_2026_paper.pdf">Paper</a>&nbsp;&nbsp;&nbsp;<a href="https://cvpr.thecvf.com/virtual/2026/poster/38910">Poster</a>&nbsp;&nbsp;&nbsp;<a href="#results">Results</a> &ensp;
  <a href="#installation">Installation</a>&nbsp;&nbsp;&nbsp;<a href="#training">Training</a>&nbsp;&nbsp;&nbsp;<a href="#citation">Citation</a>
</p>

This is the official implementation of **Parameter InheriTance HyperNetwork (PITH)**. Given a target architecture, PITH combines weights projected from a pre-trained model with parameters predicted from the target graph. A single hypernetwork initializes vision transformers of different depths and widths.

<p align="center">
  <img src="assets/pith_overview.png" width="980" alt="How GHN, TAL, and PITH use a target architecture and a pre-trained model">
</p>

On ImageNet-1K, PITH initializes ViT-Base with a Top-1 accuracy of **53.35%** on the evaluation split used in the paper and **50.118%** on the official validation set, before any target training. [Compare the two evaluations](#results).

## Method

A Graph HyperNetwork (GHN) predicts model parameters from an architecture graph. TAL uses a pre-trained model to provide soft labels. PITH learns a projection from the pre-trained weights to the target weights.

<p align="center">
  <img src="assets/pith_method.png" width="980" alt="PITH combines projected pre-trained weights with predictions from the target graph">
</p>

*Projection path.* The hypernetwork generates projection matrices $P$ and $Q$ to map the pre-trained weights $W_p$ into the target shape.

*Prediction path.* The original decoder predicts $W_{\mathrm{pred}}$ from the target graph. The two paths combine to produce the initialized weights.

$$
\begin{aligned}
W_{\mathrm{proj}} &= P W_p Q^{\top},\\
W_{\mathrm{target}} &= \alpha W_{\mathrm{proj}} + (1-\alpha) W_{\mathrm{pred}}.
\end{aligned}
$$

PITH uses *progressive dimension expansion* to generate large matrices. Intermediate MLP layers expand the representation gradually to stabilize generation and reduce information loss.

## Results

### ImageNet-1K zero-shot initialization

Top-1 accuracy (%) for **12-layer ViTs** before target training. Gains show PITH − TAL in percentage points (pp).

#### Results reported in the paper

The PITH and TAL results in [Fig. 3](https://openaccess.thecvf.com/content/CVPR2026/papers/Xu_Unlocking_Pre-trained_Weights_Parameter_Inheritance_for_Zero-Shot_Initialization_CVPR_2026_paper.pdf#page=5) use the same evaluation split as the [original GHN implementation](https://github.com/facebookresearch/ppuda/blob/main/ppuda/vision/imagenet.py#L18-L58). This split consists of **50,000 images from the ImageNet-1K training set**, the last 50 images of each class in dataset order.

<p align="center">
  <picture>
    <source media="(max-width: 520px)" srcset="assets/pith-paper-narrow.svg">
    <img width="640" src="assets/pith-paper.svg" alt="Top-1 accuracy reported in the paper. PITH achieves 46.35%, 53.27% and 53.35% on ViT-Tiny, ViT-Small and ViT-Base, respectively.">
  </picture>
</p>

<details>
<summary>View numeric table</summary>

<table>
  <thead>
    <tr>
      <th align="left" width="211">Init.</th>
      <th align="right" width="208">Tiny</th>
      <th align="right" width="208">Small</th>
      <th align="right" width="208">Base</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">GHN-3</td>
      <td align="right">34.95</td>
      <td align="right">35.33</td>
      <td align="right">33.74</td>
    </tr>
    <tr>
      <td align="left">LoGAH</td>
      <td align="right">26.31</td>
      <td align="right">44.82</td>
      <td align="right">44.85</td>
    </tr>
    <tr>
      <td align="left">TAL</td>
      <td align="right">37.63</td>
      <td align="right">46.74</td>
      <td align="right">46.81</td>
    </tr>
    <tr>
      <td align="left"><strong>PITH</strong></td>
      <td align="right"><strong>46.35</strong></td>
      <td align="right"><strong>53.27</strong></td>
      <td align="right"><strong>53.35</strong></td>
    </tr>
    <tr>
      <td align="left"><em>Gain</em></td>
      <td align="right">+8.72</td>
      <td align="right">+6.53</td>
      <td align="right">+6.54</td>
    </tr>
  </tbody>
</table>

</details>

#### Additional results on the official ImageNet-1K validation set

We re-evaluated the original **200-epoch PITH and TAL hypernetwork checkpoints** on all 50,000 official validation images without further training or gradient updates. We first shared these results in [Issue #1](https://github.com/mathieuxu/PITH-Parameter-InheriTance-HyperNetwork/issues/1#issuecomment-6357931792).

<p align="center">
  <picture>
    <source media="(max-width: 520px)" srcset="assets/pith-official-val-narrow.svg">
    <img width="640" src="assets/pith-official-val.svg" alt="Top-1 accuracy on the official ImageNet-1K validation set. PITH achieves 43.530%, 49.986% and 50.118% on ViT-Tiny, ViT-Small and ViT-Base, respectively.">
  </picture>
</p>

<details>
<summary>View numeric table</summary>

<table>
  <thead>
    <tr>
      <th align="left" width="211">Init.</th>
      <th align="right" width="208">Tiny</th>
      <th align="right" width="208">Small</th>
      <th align="right" width="208">Base</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">TAL</td>
      <td align="right">35.068</td>
      <td align="right">43.862</td>
      <td align="right">44.182</td>
    </tr>
    <tr>
      <td align="left"><strong>PITH</strong></td>
      <td align="right"><strong>43.530</strong></td>
      <td align="right"><strong>49.986</strong></td>
      <td align="right"><strong>50.118</strong></td>
    </tr>
    <tr>
      <td align="left"><em>Gain</em></td>
      <td align="right">+8.462</td>
      <td align="right">+6.124</td>
      <td align="right">+5.936</td>
    </tr>
  </tbody>
</table>

</details>

### ImageNet-1K after 75 epochs of target training

[Table 1 of the paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Xu_Unlocking_Pre-trained_Weights_Parameter_Inheritance_for_Zero-Shot_Initialization_CVPR_2026_paper.pdf#page=5) reports Top-1 accuracy (%) after training each target for 75 epochs. The official validation results above apply only to zero-shot initialization.

<p align="center">
  <picture>
    <source media="(max-width: 520px)" srcset="assets/pith-75-epochs-narrow.svg">
    <img width="640" src="assets/pith-75-epochs.svg" alt="Top-1 accuracy after 75 epochs of target training. PITH achieves 67.19% on ViT-Small and 67.29% on ViT-Base.">
  </picture>
</p>

<details>
<summary>View numeric table</summary>

<table>
  <thead>
    <tr>
      <th align="left" width="211">Init.</th>
      <th align="right" width="312">Small</th>
      <th align="right" width="312">Base</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left">RandInit</td>
      <td align="right">64.38</td>
      <td align="right">61.31</td>
    </tr>
    <tr>
      <td align="left">GHN-3</td>
      <td align="right">49.73</td>
      <td align="right">45.08</td>
    </tr>
    <tr>
      <td align="left">LoGAH</td>
      <td align="right">64.53</td>
      <td align="right">62.45</td>
    </tr>
    <tr>
      <td align="left">TAL</td>
      <td align="right">65.48</td>
      <td align="right">64.28</td>
    </tr>
    <tr>
      <td align="left"><strong>PITH</strong></td>
      <td align="right"><strong>67.19</strong></td>
      <td align="right"><strong>67.29</strong></td>
    </tr>
  </tbody>
</table>

</details>

### Decathlon and unseen tasks

The [paper](https://openaccess.thecvf.com/content/CVPR2026/papers/Xu_Unlocking_Pre-trained_Weights_Parameter_Inheritance_for_Zero-Shot_Initialization_CVPR_2026_paper.pdf) also reports results on Visual Domain Decathlon before and after target training, along with transfer experiments on Fashion-MNIST, FER2013, and HAM10000.

## Repository structure

- [`pith/train_pith.py`](pith/train_pith.py) — Trains PITH on ImageNet with ViT-L/16 teacher support.
- [`pith/train_pith_decathlon.py`](pith/train_pith_decathlon.py) — Multi-task PITH training on Decathlon datasets.
- [`pith/ghn3/nn_pith.py`](pith/ghn3/nn_pith.py) — PITH hypernetwork and parameter inheritance modules.
- [`pith/ghn3_mtl/nn_pith.py`](pith/ghn3_mtl/nn_pith.py) — Multi-task PITH hypernetwork implementation.
- [`pith/vit_generator.py`](pith/vit_generator.py) — Generates the ViTs+-1K architecture dataset.
- [`pith/sample.py`](pith/sample.py) — Temperature-based sampler for multi-task training.

<details>
<summary>View the directory tree</summary>

```text
PITH-Parameter-InheriTance-HyperNetwork/
├── README.md
├── assets/
│   ├── pith_overview.png
│   ├── pith_method.png
│   ├── pith-paper.svg
│   ├── pith-official-val.svg
│   ├── pith-75-epochs.svg
│   └── *-narrow.svg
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

</details>

## Installation

**1. Clone the repository**

```bash
git clone https://github.com/mathieuxu/PITH-Parameter-InheriTance-HyperNetwork.git
cd PITH-Parameter-InheriTance-HyperNetwork/pith
```

**2. Create the Conda environment**

```bash
conda env create -f env.yml
conda activate ghn
```

**3. Install PPUDA**

```bash
pip install git+https://github.com/facebookresearch/ppuda.git
```

The provided environment is based on PyTorch 2.2. If your CUDA version differs, install the matching PyTorch build from the official PyTorch installation guide.

## Data preparation

### ImageNet

Use the standard torchvision folder structure for ImageNet-1K.

```text
/path/to/imagenet/
├── train/
│   ├── n01440764/
│   └── ...
└── val/
    ├── n01440764/
    └── ...
```

### Visual Domain Decathlon

The Decathlon training script expects COCO-style annotations and image folders.

```text
./data/decathlon/
├── annotations/
│   ├── aircraft_train.json
│   ├── aircraft_val.json
│   └── ...
├── decathlon_mean_std.pickle
└── ...
```

**Default tasks**

```text
aircraft, cifar100, daimlerpedcls, dtd, gtsrb, omniglot, svhn, ucf101, vgg-flowers
```

## Architecture dataset

Run the following command to generate the ViTs+-1K architecture dataset.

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

### Multi-task training on Decathlon

Place the ImageNet-trained checkpoint at the following path before training on Decathlon.

```text
pith/checkpoints/pith/checkpoint.pt
```

**Start training**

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

<details>
<summary><strong>Distributed training with torchrun</strong></summary>

Both training scripts use PyTorch DistributedDataParallel when launched with `torchrun`.

```bash
torchrun --nproc_per_node 8 train_pith.py \
    -n -v 50 --ln --amp -m 1 \
    --name pith-imagenet \
    -d imagenet --data_dir /path/to/imagenet \
    --batch_size 512 --hid 128 --lora_r 90 --layers 5 --heads 16 \
    --opt adamw --lr 0.3e-3 --wd 1e-2 --scheduler cosine-warmup \
    --debug 0 --max_shape 4096 --lora --use_teacher
```

</details>

## Citation

If you use PITH in your research, please cite the CVPR 2026 paper.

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

For questions, please [open an issue](https://github.com/mathieuxu/PITH-Parameter-InheriTance-HyperNetwork/issues).
