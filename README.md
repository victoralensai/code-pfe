# Code PFE

## Run FedAvg on PathMNIST

Use Python 3.12 or later and run the commands from the repository root. If you need a virtual environment, create one with `uv venv` before installing the dependencies.

```bash
uv pip install torch torchvision numpy medmnist matplotlib
```

The quick CPU run uses 1,000 training images, two rounds, and one seed instead of three.

```bash
PYTHONPATH=src uv run --no-sync -m fed_avg.experiment \
  --max-train 1000 --rounds 2 --seeds 0 --output outputs/fedavg-quick
```

The first run downloads PathMNIST to `data/medmnist/`. The run evaluates on the full test split and writes `metrics.csv` and `accuracy.png` to the output directory. Use a new or empty output directory for each run. For the full experiment, omit `--max-train`, `--rounds`, and `--seeds` to use all training images, 30 rounds, and three seeds.

## Run the tests

The tests use synthetic data.

```bash
uv pip install pytest
PYTHONPATH=src uv run --no-sync -m pytest -q tests/
```
## Use of GenAI

We used OpenAI Codex to draft the fedavg setup, and write the tests.