<h1 align="center">WAT3R: Feedforward Underwater 3D Reconstruction</h1>

<p align="center">
  <a href="https://github.com/XUjiayi777">Jiayi Xu</a><sup>1</sup>, <a href="https://scholar.google.com/citations?user=cRpteW4AAAAJ&amp;hl=zh-CN">Jiahao Lu</a><sup>1</sup>, <a href="https://zhengziqiang.github.io/">Ziqiang Zheng</a><sup>1</sup>, Yihao Tan<sup>2</sup>, <br>
  Yaolong Zhu<sup>3</sup>, <a href="https://liuyuan-pal.github.io/">Yuan Liu</a><sup>1</sup>, <a href="https://scholar.google.com/citations?user=16iMMwwAAAAJ&amp;hl=en">Sai-Kit Yeung</a><sup>1</sup>
</p>

<p align="center">
  <sup>1</sup><a href="https://hkust.edu.hk/">The Hong Kong University of Science and Technology</a> &nbsp;&nbsp;
  <sup>2</sup><a href="https://www.cuhk.edu.hk/">The Chinese University of Hong Kong</a> &nbsp;&nbsp;
  <sup>3</sup><a href="https://www.pku.edu.cn/">Peking University</a>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.21023"><img src="https://img.shields.io/badge/arXiv-2607.21023-b31b1b?style=flat" alt="arXiv: 2607.21023"></a>
  &nbsp;&nbsp;
  <a href="https://xujiayi777.github.io/WAT3R/"><img src="https://img.shields.io/badge/Project-Page-e6733e?style=flat" alt="Project Page"></a>
  &nbsp;&nbsp;
  <a href="https://huggingface.co/jxugl777/WAT3R"><img src="https://img.shields.io/badge/Hugging%20Face-Weights-FFD21E?style=flat" alt="Hugging Face weights"></a>
</p>

<p align="center">
  <a href="assets/teaser.png"><img src="assets/teaser.png" alt="WAT3R reconstructs a reef from underwater images, showing camera poses, 3D points, restored images and depth maps." width="92%"></a>
</p>

WAT3R estimates camera poses and pixel-aligned 3D points from underwater video in a single forward pass. A lightweight adaptation module accounts for light attenuation and backscattering to keep features consistent across views.

## 📄 Abstract

Reliable feedforward underwater 3D reconstruction remains challenging due to severe light attenuation and backscattering, which degrade visual quality and disrupt feature consistency across views, leading to inaccurate multi-view geometry. To address this issue, we propose **WAT3R**, a feed-forward framework for reconstructing 3D scenes directly from underwater images. By leveraging degradation adaptation as a geometry-constrained process, WAT3R integrates a lightweight neural adaptation module to flexibly account for these underwater imaging effects, thereby improving multi-view reconstruction quality. Implemented in a single forward pass, WAT3R directly and efficiently outputs pixel-aligned 3D point maps and camera poses from underwater videos, allowing a high-quality underwater 3D reconstruction. Experiments conducted on the FLSea, SQUID, and USOD10K datasets show that our method consistently outperforms state-of-the-art approaches on 3D reconstruction tasks, including multi-view/monocular depth estimation and camera pose estimation.

## 📰 News

- **December 14, 2026** — We released the WAT3R code and pretrained checkpoint.

## ⚙️ Setup and Installation

**1. Clone the repository and enter the project directory**

```bash
git clone https://github.com/XUjiayi777/WAT3R.git
cd WAT3R
```

**2. Create a Conda environment and install dependencies**

```bash
conda create -n WAT3R python=3.11 -y
conda activate WAT3R
pip install -r requirements.txt
```

**3. Download the checkpoint**

From the repository root, download the [WAT3R checkpoint](https://huggingface.co/jxugl777/WAT3R) (3.49 GiB) into `weights/`.

```bash
mkdir -p weights
wget -c "${HF_ENDPOINT:-https://huggingface.co}/jxugl777/WAT3R/resolve/main/pytorch_model.bin" \
  -O weights/pytorch_model.bin
```

**Manual download** — Save [pytorch_model.bin](https://huggingface.co/jxugl777/WAT3R/resolve/main/pytorch_model.bin) as `weights/pytorch_model.bin`.

**4. Download VGG-19 weights (training only)**

Skip this step for inference and the Viser demo. For fine-tuning, set `model.ckpt` in [train_pi3.yaml](configs/experiment/train_pi3.yaml) to `weights/pytorch_model.bin` from step 3.

Download the [VGG-19 weights](https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat) (510 MiB) for the perceptual loss into the same `weights/` directory. Run these commands from the repository root.

```bash
mkdir -p weights
wget -c https://www.vlfeat.org/matconvnet/models/imagenet-vgg-verydeep-19.mat -O weights/imagenet-vgg-verydeep-19.mat
```

## 🚀 Inference

### Model Input & Output

WAT3R takes a batch of RGB image sequences and returns a dictionary of PyTorch tensors in a single forward pass.

**Input** — A floating-point tensor of shape `(B, N, 3, H, W)` with values in `[0, 1]`. Each of the `B` sequences contains `N` views of the same scene. Use multiples of 14 for the image height `H` and width `W`. [`load_images_as_tensor`](pi3/utils/basic.py) handles resizing and returns one sequence without the batch dimension. The model normalizes the RGB values internally.

**Output** — [`Pi3.forward`](pi3/models/pi3.py) returns five tensors.

| Key | Shape | Description |
| --- | --- | --- |
| `points` | `(B, N, H, W, 3)` | Per-pixel XYZ coordinates in a shared world frame for each sequence, obtained by transforming `local_points` with `camera_poses`. |
| `local_points` | `(B, N, H, W, 3)` | Per-pixel XYZ coordinates in each camera's frame. The Z channel gives depth. |
| `camera_poses` | `(B, N, 4, 4)` | Camera-to-world transformation matrices. |
| `clean_image` | `(B, N, 3, H, W)` | Restored RGB images with values in `[0, 1]`. |
| `water_params` | `(B, N, 9)` | Three RGB triplets per view, in order of attenuation coefficients, backscatter coefficients and background color. |

### Example Code Snippet

After downloading the checkpoint in step 3, run this example from the repository root. Replace `example/reef.mp4` with an MP4, MOV or image directory.

```python
import torch
from pi3.utils.basic import load_images_as_tensor
from pi3.utils.checkpoint import DEFAULT_CHECKPOINT, load_model

# Load weights/pytorch_model.bin in evaluation mode.
device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(DEFAULT_CHECKPOINT, device)

# Load consecutive RGB frames as (N, 3, H, W).
imgs = load_images_as_tensor(
    "example/reef.mp4", interval=1, num_images=8 if device == "cuda" else 2
).to(device)

# Add a batch dimension and use mixed precision on CUDA.
use_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8
dtype = torch.bfloat16 if use_bf16 else torch.float16
with torch.inference_mode():
    with torch.autocast("cuda", dtype=dtype, enabled=device == "cuda"):
        results = model(imgs.unsqueeze(0))

# Read the first sequence.
points = results["points"][0]                 # (N, H, W, 3)
depth = results["local_points"][0, ..., 2]    # (N, H, W)
poses = results["camera_poses"][0]            # (N, 4, 4)
rgb = results["clean_image"][0]               # (N, 3, H, W)
water = results["water_params"][0]            # (N, 9)
print(points.shape, depth.shape, poses.shape, rgb.shape, water.shape)
```

### Command-line inference and export

Run WAT3R on a video or a folder of images. Use `--interval` to sample every nth frame and `--num_images` to limit the number of frames in a single forward pass.

```bash
python example.py --data_path /path/to/video.mp4 --interval 10 --num_images 8 --output_dir output
python example.py --data_path /path/to/images --interval 1 --num_images 8 --output_dir output
```

The default device is CUDA. For a small CPU test, replace `--num_images 8` with `--device cpu --num_images 2`.

| Output file | Contents |
| --- | --- |
| `pointcloud.ply` | 3D points colored with restored RGB values, with depth edges removed |
| `clean_NNNN.png` | Restored RGB image for each sampled frame |
| `water_params.txt` | Nine water optical parameters per frame |

The script also prints each camera's translation.

## 🏋️ Training

Set `data_root` for both splits of Virtual KITTI, MVS-Synth and TartanAir in [synthetic.yaml](configs/data/synthetic.yaml).

The following example fine-tunes WAT3R on two GPUs. Adjust `--num_processes` to match the GPU count. To reduce memory use, lower `train.max_img_per_gpu` along with the upper bound of `train.image_num_range`, or reduce `train.pixel_count_range`.

```bash
accelerate launch --config_file configs/accelerate/ddp.yaml \
  --num_processes 2 --num_machines 1 \
  scripts/train_pi3.py name=train_pi3
```

## 🎮 Demo

Use Viser to explore the reconstruction, inspect camera poses and export a point cloud.

```bash
python demo_viser.py --input /path/to/video.mp4 --num_images 30 --interval 5
python demo_viser.py --input /path/to/images --num_images 8
```

## 🧩 Model Architecture

WAT3R extends the π³ (Pi3) backbone with two heads that restore the underwater images and estimate how water affects light.

| Component | Role |
| --- | --- |
| Encoder | DINOv2 ViT-L/14 with register tokens extracts features from each frame. |
| Decoder | 36 transformer blocks alternate between per-frame and global attention with RoPE2D. |
| Point head | A DPT-style head predicts a local 3D point for each pixel. |
| Camera head | Predicts a 4 × 4 camera pose for each frame. |
| Clean image head | Combines features from multiple encoder layers to restore RGB images. |
| Water head | Estimates nine optical parameters per frame. |

## 📚 Citation

If you use WAT3R in your research, please cite our paper.

```bibtex
@misc{xu2026wat3rfeedforwardunderwater3d,
      title={WAT3R: Feedforward Underwater 3D Reconstruction},
      author={Jiayi Xu and Jiahao Lu and Ziqiang Zheng and Yihao Tan and Yaolong Zhu and Yuan Liu and Sai-Kit Yeung},
      year={2026},
      eprint={2607.21023},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2607.21023}}
```

## 🤝 Acknowledgements

WAT3R builds on [π³ (Pi3)](https://github.com/yyfz/Pi3) and uses [DINOv2](https://github.com/facebookresearch/dinov2) for feature extraction. We thank the authors of [VGGT](https://github.com/facebookresearch/vggt) for sharing their work and the [Viser](https://github.com/viser-project/viser) team for the visualization tools.
