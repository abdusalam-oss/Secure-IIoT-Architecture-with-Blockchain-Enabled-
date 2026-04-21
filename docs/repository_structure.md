# Repository Structure

## Top Level

- `README.md`: installation, dataset preparation, and experiment commands
- `requirements.txt`, `environment.yml`, `pyproject.toml`: environment and packaging metadata
- `configs/`: YAML experiment definitions
- `src/`: implementation modules
- `scripts/`: command wrappers for common runs
- `tests/`: unit tests using synthetic data
- `docs/`: reproducibility and structure documentation
- `artifacts/`: generated during training, evaluation, and benchmarking

## `src/data`

- `dataset_download.py`: helper utilities for dataset manifests and direct downloads where possible
- `dataset_loaders.py`: BATADAL, WADI, and SWaT loaders with schema harmonization
- `preprocessing.py`: cleaning, normalization, and train-only statistics
- `feature_engineering.py`: cyber surrogate feature derivation
- `splits.py`: train/validation/test split logic and cross-dataset helpers
- `windowing.py`: sliding-window generation and aggregation

## `src/models`

- `lstm_autoencoder.py`: physical-process temporal model
- `cyber_branch.py`: cyber inconsistency statistics model
- `fusion.py`: score fusion and end-to-end hybrid wrapper
- `baselines.py`: SVM, Isolation Forest, Random Forest, and physical-only AE baselines

## `src/training`

- `train.py`: training entry point and run orchestration
- `losses.py`: reconstruction loss helpers
- `calibration.py`: validation-based threshold selection
- `early_stopping.py`: patience-based stop criterion
- `optimizer_setup.py`: optimizer and scheduler creation

## `src/evaluation`

- `metrics.py`: classification and ranking metrics
- `evaluate.py`: evaluation pipeline and plot export
- `cross_dataset.py`: transfer experiments
- `ablation.py`: ablation execution and summarization
- `benchmark_fairness.py`: consistent baseline comparison utilities

## `src/blockchain`

- `permissioned_ledger.py`: transaction, block, node, and ledger registry models
- `smart_contracts.py`: integrity and device-validation logic
- `pbft_simulator.py`: PBFT-style consensus simulator with latency accounting
- `integrity_logger.py`: telemetry anchoring bridge for the anomaly detector
- `blockchain_benchmark.py`: scaling and throughput benchmark driver

## `src/utils`

- `logging_utils.py`: logger setup and run directory creation
- `config_utils.py`: YAML loading and CLI override handling
- `io_utils.py`: JSON/CSV/YAML persistence helpers
- `seed.py`: deterministic seeding across libraries
