<h1 align="center">AlphaBrain 2.0: A Brain-Inspired Embodied Foundation Model with Ultra-Long Memory and Safe Control</h1>

<p align="center">
  <a href="https://alphabrain2.ai2robotics.com/"><img src="https://img.shields.io/badge/Technical-Report-red?style=plastic" alt="Technical Report"></a>
  <a href="https://huggingface.co/collections/AI2Robotics-XLab/alphabrain-20-6b371751127ebc96c6fd5b67"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-HuggingFace-yellow?style=plastic" alt="Model: Hugging Face"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green?style=plastic" alt="License: Apache-2.0"></a>
</p>

<p align="center">
  <img src="assets/teaser.png" width="900" alt="AlphaBrain 2.0 Overview">
</p>

**AlphaBrain 2.0** is a brain-inspired vision-language-action (VLA) foundation model for general-purpose robotic manipulation, featuring ultra-long memory and safe control.

- **🌍 Generalization.** Pretrained on diverse, richly annotated data spanning 20+ embodiments, enabling generalization across tasks, environments, and robot platforms.
- **🏆 Strong Performance.** Achieves competitive performance across diverse simulation benchmarks and real-world manipulation tasks.
- **🧠 Ultra-Long Memory.** SynapMem compresses interaction history into a fixed-size memory state, enabling long-horizon reasoning with constant per-step computational cost.
- **🛡️ Safe Control.** Online uncertainty monitoring enables adaptive slowdown, pausing, and human intervention without additional forward passes.

## 🚀 News

- **[2026-12]** We released the **AlphaBrain 2.0** technical report and project page. Read the full overview on our [Project Website](https://alphabrain2.ai2robotics.com/).
- **[2026-12]** We open-sourced the **AlphaBrain 2.0** repository on GitHub.

## 📋 TODO

- [x] ~~Release the AlphaBrain 2.0 technical report and codebase.~~
- [x] ~~Release the RoboTwin 2.0 checkpoint and unified evaluation framework.~~
- [ ] Release additional checkpoints for RoboDojo, LIBERO, and other benchmarks.
- [ ] Release the post-training toolkit for real-world robots.
- [ ] Release the safe control framework.
- [ ] Release the Spiking Action Expert.

## 🤖 Real-World Demos

<table>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demo_assisted_feeding.gif" style="max-width:100%; height:auto;" alt="Assisted Dining (HRI)">
      <br><b>Long-Horizon Assisted Dining (HRI)</b>
    </td>
    <td align="center" width="50%">
      <img src="assets/demo_disturbance_recovery.gif" style="max-width:100%; height:auto;" alt="Mid-Task Disturbance Recovery">
      <br><b>Mid-Task Disturbance Recovery</b>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="assets/demo_bimanual_handover.gif" style="max-width:100%; height:auto;" alt="Bimanual Can Handover">
      <br><b>Bimanual Can Handover</b>
    </td>
    <td align="center" width="50%">
      <img src="assets/demo_uncertainty_safe_control.gif" style="max-width:100%; height:auto;" alt="Online Uncertainty & CUSUM Alarm">
      <br><b>Online Uncertainty &amp; CUSUM Safety Alarm</b>
    </td>
  </tr>
</table>

## 📊 Benchmark Results

### Simulation Benchmarks

All results are obtained through internal evaluations conducted by AI² Robotics XLab following the official evaluation protocols of each benchmark.

| Benchmark | Overall Success (%) | Evaluation |
| :--- | ---: | :--- |
| RoboTwin 2.0 | **93.22** | Mean of clean (94.92%) and randomized (91.52%) success across 50 bimanual tasks |
| RoboCasa365 | **64.70** | 50 kitchen manipulation tasks across three evaluation splits and five random seeds |
| RoboDojo | **46.83** | 42 bimanual tasks across five capability groups and 6,300 episodes |
| LIBERO | **98.30** | Mean across four task suites: Spatial, Object, Goal, and Long |
| LIBERO-Plus | **93.06** | 9,334 of 10,030 episodes solved across seven types of perturbations |

### Real-World Manipulation on AlphaBot 2

We evaluated each policy on the same eight manipulation tasks, with 10 trials per task and matching initial workspace layouts.

| Metric | GR00T N1.7 | π₀.₅ | **AlphaBrain 2.0** |
| :--- | :---: | :---: | :---: |
| Mean Success Rate | 53.75% | 58.75% | **77.50%** |

<p align="center">
  <img src="assets/alphabot2_results.png" width="900" alt="Success rates of π₀.₅, GR00T N1.7, and AlphaBrain 2.0 across eight AlphaBot 2 manipulation tasks">
</p>

## 🚀 Quick Start

### 🛠️ Installation

**Requirements** — Python ≥ 3.11 (3.12 recommended) and a CUDA GPU with BF16 support.

```bash
git clone https://github.com/AlphaBrainGroup/AlphaBrain2.git
cd AlphaBrain2
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

RoboTwin uses PyTorch SDPA. The other benchmarks use FlashAttention 2 when installed and fall back to SDPA when the package is absent. Attention backends can differ in speed and numerical results.

### 📦 Model Checkpoints

| Benchmark | Checkpoint |
| :--- | :--- |
| RoboTwin 2.0 | [🤗 Hugging Face](https://huggingface.co/AI2Robotics-XLab/AlphaBrain-2.0-RoboTwin-preview) |
| LIBERO | Coming Soon |
| RoboCasa365 | Coming Soon |
| RoboDojo | Coming Soon |

> [!NOTE]
> The checkpoints provided here are community editions of AlphaBrain 2.0, post-trained for their respective benchmarks. Available capabilities vary by edition.
>
> For early access to upcoming checkpoints or inquiries about commercial versions of our pretrained and post-trained models with advanced features such as ultra-long memory, please contact us at [alphabraingroup@163.com](mailto:alphabraingroup@163.com).


### 💻 Quick Inference

This example uses synthetic camera images and robot state to predict a sequence of 16 actions.

```python
import numpy as np
from alphabrain import AlphaBrainPolicy

head_rgb = np.zeros((480, 640, 3), dtype=np.uint8)
left_wrist_rgb = np.zeros_like(head_rgb)
right_wrist_rgb = np.zeros_like(head_rgb)
joint_state = np.zeros(14, dtype=np.float32)
ee_state = np.array([0, 0, 0, 1, 0, 0, 0, 0] * 2, dtype=np.float32)

policy = AlphaBrainPolicy.from_pretrained(
    "~/checkpoints/robotwin",
    benchmark="robotwin",
)
policy.reset()

observation = {
    "instruction": "Pick up the red block.",
    "images": {
        "cam_head": head_rgb,
        "cam_left_wrist": left_wrist_rgb,
        "cam_right_wrist": right_wrist_rgb,
    },
    "state": joint_state,
    "state_ee": ee_state,
}

action_chunk = policy.predict(observation)
assert action_chunk.shape == (16, 14) and np.isfinite(action_chunk).all()
print(action_chunk.shape)
```

- **Images** — HWC RGB images (`uint8`). The head camera also accepts `cam_high`.
- **State** — 14 joint and gripper values (`float32`), left arm first.
- **State EE** — 16 end-effector values (`float32`), with world position (xyz), orientation (wxyz), and gripper state for each arm.
- **Output** — An action chunk of shape `(16, 14)`.

Call `policy.update(obs)` on intermediate control steps between calls to `policy.predict(obs)`.

For batched rollout across parallel environments, record each step with `policy.update(obs, env_id=i)`, request chunks via `policy.predict_batch([i, j])`, and clear finished episodes with `policy.reset(env_id=i)`.

### ⚡ Inference Performance

We benchmarked RoboTwin 2.0 inference on a single NVIDIA GeForce RTX 5090 using SDPA, 20 flow-matching steps, and 16 actions per prediction.

| Batch Size | Latency (ms/batch) | Throughput (action steps/s) | Peak VRAM (GiB) |
| ---: | ---: | ---: | ---: |
| 1 | 307.8 | 52.0 | 9.43 |
| 4 | 652.2 | 98.1 | 9.73 |
| 8 | 1152.9 | 111.0 | 10.14 |
| 16 | 2256.9 | 113.4 | 10.96 |

Latency is the mean of four `predict_batch()` calls on fixed synthetic inputs after one warm-up call per batch size. Peak VRAM measures memory allocated by PyTorch. These measurements exclude simulation overhead.

## 🤖 Benchmark Evaluation

We use [RoboScope Kit](https://github.com/MINT-SJTU/RoboScope-Kit) to evaluate AlphaBrain 2.0 across RoboTwin 2.0, LIBERO, RoboCasa365, and RoboDojo.

Run the following commands from the repository root with the virtual environment active. Install Git and either Conda or Micromamba on Linux before building RoboTwin. RoboTwin also needs the CUDA toolkit with `nvcc`.

### Installation

```bash
python -m pip install -e ".[eval]"
```

### RoboTwin 2.0

```bash
# Build the simulation environment
roboscope build robotwin ~/.roboscope/benchmarks/robotwin
```

Run a single task for two episodes on one GPU with one worker and one policy replica.

```bash
CKPT="$HOME/checkpoints/robotwin"
CUDA_VISIBLE_DEVICES=0 python -m evaluation.evaluate robotwin --checkpoint "$CKPT" \
    --config evaluation/configs/robotwin_single_gpu.yaml \
    --suite demo_clean --tasks adjust_bottle --episodes 2
```

Run the full Clean and Randomized suites on two GPUs. `--autotune` selects the worker and policy replica counts by running additional probe episodes. These probes can take longer than a short evaluation.

```bash
CKPT="$HOME/checkpoints/robotwin"
CUDA_VISIBLE_DEVICES=0,1 python -m evaluation.evaluate robotwin \
    --checkpoint "$CKPT" --suite demo_clean --autotune \
    --output-dir ~/alphabrain-runs/robotwin/clean

CUDA_VISIBLE_DEVICES=0,1 python -m evaluation.evaluate robotwin \
    --checkpoint "$CKPT" --suite demo_randomized --autotune \
    --output-dir ~/alphabrain-runs/robotwin/randomized
```

To resume an interrupted run, repeat the original command with the same output directory and add `--resume`.

```bash
CKPT="$HOME/checkpoints/robotwin"
CUDA_VISIBLE_DEVICES=0,1 python -m evaluation.evaluate robotwin \
    --checkpoint "$CKPT" --suite demo_clean --autotune \
    --output-dir ~/alphabrain-runs/robotwin/clean --resume
```

See the [Evaluation Guide](evaluation/README.md) for detailed setup and configuration.

## 📝 Citation

If you find AlphaBrain 2.0 useful in your research, please consider citing our technical report:

```bibtex
@techreport{ai2robotics2026alphabrain2,
  title       = {AlphaBrain 2.0: A Brain-Inspired Embodied Foundation Model with Ultra-Long Memory and Safe Control},
  author      = {{AI\textsuperscript{2} Robotics XLab Team}},
  institution = {AI\textsuperscript{2} Robotics},
  year        = {2026},
  url         = {https://alphabrain2.ai2robotics.com/}
}
```

## 📄 License

The codebase and released checkpoint are licensed under the [Apache License 2.0](LICENSE). Third-party components retain their respective licenses. See the source file headers for attribution and component-specific terms.

## 🙏 Acknowledgements

We thank [AlphaBrain](https://github.com/AlphaBrainGroup/AlphaBrain), [starVLA](https://github.com/starVLA/starVLA), and [RoboScope Kit](https://github.com/MINT-SJTU/RoboScope-Kit) for their valuable contributions to the development and evaluation of AlphaBrain 2.0.
