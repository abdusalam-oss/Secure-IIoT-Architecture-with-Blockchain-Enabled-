# Secure IIoT Water CPS Anomaly Detection

This repository provides a publication-ready, end-to-end implementation of the methodology described in the manuscript _Secure IIoT Architecture with Blockchain-Enabled Anomaly Detection for Water Distribution Cyber-Physical Systems_. It includes dataset handling for BATADAL, WADI, and SWaT; preprocessing and cyber-feature derivation; anomaly detection with a hybrid LSTM autoencoder and score-level cyber fusion; classical baselines; cross-dataset evaluation; ablation studies; and an experimental permissioned-blockchain simulator for integrity anchoring and benchmarking.

The repository is designed for reproducibility rather than exact replication of manuscript tables. The paper does not fully specify all preprocessing, split, and implementation details, so research-standard defaults are implemented and documented in [docs/reproducibility.md](/C:/Users/faiza/Documents/Codex/2026-04-21-files-mentioned-by-the-user-v1/docs/reproducibility.md). Results can vary with dataset versions, local preprocessing choices, and split configuration.

## Highlights

- Hybrid anomaly detector using a physical LSTM autoencoder plus a cyber inconsistency branch
- Validation-based threshold calibration
- Baselines: One-Class SVM, Isolation Forest, Random Forest, and physical-only LSTM autoencoder
- Cross-dataset evaluation across BATADAL, WADI, and SWaT
- Ablation support for physical-only, cyber-only, fusion-only, blockchain-only logging, and full model
- Experimental permissioned-ledger simulator with node authorization, transaction signing, validation logic, and PBFT-style finalization
- Structured run artifacts with config snapshots, metrics in JSON/CSV, plots in PNG, and saved models

## Repository Layout

See [docs/repository_structure.md](/C:/Users/faiza/Documents/Codex/2026-04-21-files-mentioned-by-the-user-v1/docs/repository_structure.md) for a guided overview.

## Installation

### Option 1: `pip`

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

### Option 2: `conda`

```bash
conda env create -f environment.yml
conda activate secure-water-cps
pip install -e .
```

## Dataset Preparation

The code supports two modes:

1. Use local dataset files you already downloaded.
2. Use the downloader helper for directly downloadable BATADAL files or for staging dataset metadata and instructions.

Official sources:

- BATADAL: [batadal.net/data.html](https://www.batadal.net/data.html)
- WADI / SWaT mirror: [service.tib.eu/ldmservice/dataset/swat-and-wadi-datasets](https://service.tib.eu/ldmservice/dataset/swat-and-wadi-datasets)
- iTrust SWaT/WADI page: [itrust.sutd.edu.sg/itrust-labs_datasets/dataset_info](https://itrust.sutd.edu.sg/itrust-labs_datasets/dataset_info/)

### Expected Local Layout

```text
data/
  raw/
    batadal/
      BATADAL_dataset03.csv
      BATADAL_dataset04_manualflags.csv
    wadi/
      WADI_14days_new.csv
      WADI_attackdataLABLE.csv
    swat/
      SWaT_Dataset_Normal_v1.csv
      SWaT_Dataset_Attack_v0.csv
```

The loaders also accept custom file paths through YAML config files or CLI overrides.

### Dataset Helper

```bash
python -m src.main --config configs/default.yaml download-data --dataset batadal --output-dir data/raw/batadal
python -m src.main --config configs/default.yaml download-data --dataset wadi --output-dir data/raw/wadi --manifest-only
python -m src.main --config configs/default.yaml download-data --dataset swat --output-dir data/raw/swat --manifest-only
```

`--manifest-only` writes a manifest and human-readable instructions for datasets that typically require manual access or license acceptance.

## Training

Train the full proposed model on BATADAL:

```bash
python -m src.main --config configs/batadal.yaml train
```

Train on WADI with CLI overrides:

```bash
python -m src.main --config configs/wadi.yaml --override training.device=cpu --override training.epochs=20 train
```

## Evaluation

```bash
python -m src.main --config configs/batadal.yaml evaluate --run-dir artifacts/runs/latest_batadal
```

## Cross-Dataset Evaluation

```bash
python -m src.main --config configs/cross_dataset.yaml cross-dataset
```

## Ablation Experiments

```bash
python -m src.main --config configs/default.yaml ablation
```

The ablation runner evaluates:

- `physical_only`
- `cyber_only`
- `fusion_without_blockchain`
- `blockchain_logging_without_fusion`
- `full_model`

## Blockchain Benchmark

```bash
python -m src.main --config configs/default.yaml blockchain-benchmark
```

The benchmark exports mean latency, median/P50, P95, P99, throughput, and finalization latency for varying validator counts and workloads.

## Shell Scripts

Convenience wrappers are included under `scripts/`:

```bash
bash scripts/run_train.sh configs/batadal.yaml
bash scripts/run_eval.sh configs/batadal.yaml artifacts/runs/latest_batadal
bash scripts/run_cross_dataset.sh configs/cross_dataset.yaml
bash scripts/run_ablation.sh configs/default.yaml
bash scripts/run_blockchain_benchmark.sh configs/default.yaml
```

## Tests

```bash
pytest -q
```

The tests use small synthetic fixtures and do not require the full public datasets.

## Reproducibility Notes

- Train-only statistics are used for normalization.
- Thresholds are calibrated on validation data.
- Random seeds are configurable and applied to Python, NumPy, and PyTorch.
- Outputs are saved to structured run directories under `artifacts/`.
- Config snapshots, metrics, plots, and model checkpoints are persisted for every run.

## License

This repository is released under the MIT License. Dataset licenses and access terms remain governed by their original providers.
