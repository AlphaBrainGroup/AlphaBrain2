# Evaluation with RoboScope Kit

AlphaBrain 2.0 uses [RoboScope Kit](https://github.com/MINT-SJTU/RoboScope-Kit) v0.15.0 to build simulation environments, run parallel evaluations, and tune worker and policy replica counts.

## Installation

On Linux, activate your AlphaBrain environment and install the evaluation dependencies from the repository root.

```bash
python -m pip install -e ".[eval]"
```

Install the prerequisites for your benchmark, then run the corresponding build command below.

- **RoboTwin** requires Git, Conda or Micromamba, and the CUDA toolkit with `nvcc`.
- **LIBERO** requires Git and either Conda or Micromamba.
- **RoboCasa365** requires `uv` (`python -m pip install uv`).
- **RoboDojo** requires `libGLU.so.1` (`libglu1-mesa` on Ubuntu). Follow the Isaac Sim license prompt and allow network access on first launch.

```bash
roboscope build robotwin ~/.roboscope/benchmarks/robotwin
roboscope build libero ~/.roboscope/benchmarks/libero
roboscope build robocasa365 ~/.roboscope/benchmarks/robocasa365
roboscope build robodojo ~/.roboscope/benchmarks/robodojo
```

## Configuration

Set `checkpoint`, `runtime` and `output_dir` in the linked YAML file, or override them with `--checkpoint`, `--runtime` and `--output-dir`.

| Benchmark | Default suite | Workers | Policy replicas | Actions per prediction |
| --- | --- | ---: | ---: | ---: |
| [RoboTwin](configs/robotwin.yaml) | `demo_clean` | 64 (Clean), 8 (Randomized) | 4 | 16 |
| [LIBERO](configs/libero.yaml) | Specify `--suite` | 1 | 1 | 11 |
| [RoboCasa365](configs/robocasa.yaml) | `target50` | 4 | 4 | 15 |
| [RoboDojo](configs/robodojo.yaml) | `arx_x5` | 4 | 4 | 16 |

## Evaluation

The `evaluation.evaluate` entry point runs RoboScope Kit with the AlphaBrain policy. Add `--dry-run` to preview the underlying command.

Run the command for your benchmark. The default RoboTwin, RoboCasa365 and RoboDojo configurations target four GPUs.

```bash
python -m evaluation.evaluate robotwin
python -m evaluation.evaluate libero --suite libero_spatial
python -m evaluation.evaluate robocasa
python -m evaluation.evaluate robodojo
```

## Advanced Usage

### Parallel evaluation

**Automatic tuning.** Set `CUDA_VISIBLE_DEVICES` to select GPUs. With `--autotune`, RoboScope Kit chooses the worker and policy replica counts and ignores the corresponding YAML values.

```bash
CUDA_VISIBLE_DEVICES=0,1 python -m evaluation.evaluate robotwin --suite demo_randomized --autotune
```

**Manual settings.** Copy the benchmark YAML, set `concurrency` (simulation workers) and `replicas` (policy instances), then pass the file with `--config` and omit `--autotune`. For example, edit these fields in a copy of [robotwin.yaml](configs/robotwin.yaml) saved as `robotwin-local.yaml`.

```yaml
replicas: 1
concurrency:
  demo_clean: 4
  demo_randomized: 2
```

```bash
CUDA_VISIBLE_DEVICES=0 python -m evaluation.evaluate robotwin --config robotwin-local.yaml --suite demo_clean
```

For LIBERO, RoboCasa365 and RoboDojo, set `concurrency` to a single integer.

### Tasks and episodes

- **Task selection** — Use `--tasks` for a comma-separated list and `--episodes` for the number of episodes per task. RoboCasa365 requires a multiple of five.
- **Resuming a run** — Specify `--output-dir` on the first run. To resume, repeat the same command with `--resume`.

```bash
python -m evaluation.evaluate robocasa --tasks CloseBlenderLid --episodes 5 --output-dir ~/alphabrain-runs/blender
```
