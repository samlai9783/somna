# Somna

Somna studies heart-rate-only sleep staging and few-night personalization. The submission is a standalone uv project. It uses Python 3.14 on Windows or Linux x86-64 and pins PyTorch to the CUDA 12.8 build used in the experiments.

## Setup

From this directory:

```powershell
uv sync --locked
uv run --locked python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
uv run --locked python -m jupyter lab
```

Select the kernel from this project's `.venv`. The CNN notebooks select CUDA when PyTorch is available or otherwise train on CPU.

## Frontend

![Somna sleep dashboard preview](./preview.png)

Open [frontend/index.html](frontend/index.html) directly in a browser. The dashboard starts with a sample night. Select **Import night** to load a CSV with one row per minute, a `time` (HH:MM) or `minute_index` column, and a `bpm` column. Leave missing BPM readings blank. Add an optional `stage` column (Awake, Light, Deep, or REM) to compare predictions with the wearable labels. Switch between **SHHS original** and **Xiaomi fine-tuned** to inspect the predicted stages and heart-rate chart, or select **Export CSV** to save the results. Sample files are in [frontend/example/](frontend/example/). Predictions run in the browser without a backend, and imported files stay on your device.


## Experiments and data

- **CNN + BiLSTM:** notebooks in `training_scripts/cnn_lstm/`.
- **Sleep-Accel logistic regression:** `training_scripts/logistic_regression/sleep_accel_dataset/logistic_regression_baseline.ipynb`.
- **Exploration and Random Forest:** `training_scripts/data_exploration.ipynb`.
- **SHHS logistic regression:** scripts in `training_scripts/logistic_regression/shhs_dataset/`. The root environment includes every pin from that directory's `requirements.txt` and the cross-platform output lock. Run the included SHHS workflow with `--device cpu`.

The notebooks expect extracted Sleep-Accel data under `sleep-accel-1.0.0/` and authorized Xiaomi databases under `mifit_data/`, or an existing data root specified by `CNN_PROJECT_DIR`. Use `CNN_MIFIT_DIR` to point to a separate private SQLite location. The original notebooks include saved experimental results. Private Xiaomi databases are not distributed. [Sleep-Accel download](https://physionet.org/content/sleep-accel/1.0.0/)

The SHHS feature script expects prepared `shhs_minutes.parquet` and `wearable_minutes.parquet` files. Training and external evaluation also require the relevant split and session manifests. Set the input and output paths to your prepared data:

```powershell
uv run --locked python training_scripts/logistic_regression/shhs_dataset/engineer_features.py --input-dir outputs/level1 --out outputs/level2 --device cpu
uv run --locked python training_scripts/logistic_regression/shhs_dataset/train_logistic_regression.py train --level1 outputs/level1 --level2 outputs/level2 --out outputs/baseline --device cpu
```
