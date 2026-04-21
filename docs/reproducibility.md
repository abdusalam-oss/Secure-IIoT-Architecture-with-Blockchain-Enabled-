# Reproducibility Notes

## Scope

This repository implements the methodology described in the manuscript _Secure IIoT Architecture with Blockchain-Enabled Anomaly Detection for Water Distribution Cyber-Physical Systems_. The paper clearly specifies the high-level method, but not every engineering decision required for a public release. This document records the defaults chosen here so experiments are transparent and repeatable.

## Manuscript-Derived Core Method

- Physical process modeling is performed with an LSTM autoencoder trained on normal-operation windows.
- Cyber-layer information is represented by derived surrogate features from control-state transitions, command frequency, event density, timing irregularity, and actuator switching behavior available in the datasets.
- The final anomaly score is a weighted combination of physical reconstruction error and cyber inconsistency score.
- The threshold is calibrated on validation data.
- The blockchain layer is used for integrity anchoring, device validation, and audit logging; it is not used as a replacement for the anomaly detector.

## Defaults Chosen Because the Paper Is Underspecified

- Normalization uses train-only z-score statistics.
- Validation data is drawn from the tail of the available training-normal period when a dedicated validation split is not supplied.
- Window labels default to `any_anomaly`, meaning a window is anomalous if any sample inside it is anomalous.
- Cyber inconsistency is implemented as a diagonal Mahalanobis-style standardized distance from validation-normal cyber feature statistics.
- Score fusion is performed after min-max normalization of the two component scores.
- The LSTM autoencoder uses stacked encoder/decoder LSTMs and mean-squared reconstruction loss.
- Early stopping monitors validation reconstruction loss.
- Classical baselines use a shared feature pipeline based on flattened physical windows and aggregated cyber features for fairness.
- Cross-dataset transfer uses a shared temporal summary representation of each window (`mean`, `std`, `min`, `max` across physical channels per timestep) so the source-trained model can be evaluated on heterogeneous datasets with different raw schemas.
- The permissioned ledger stores compact telemetry evidence, hashes, signatures, and anomaly metadata instead of raw sensor arrays.

## Dataset Handling Assumptions

- BATADAL is treated as a water-distribution benchmark with sensor and control channels; known attack flags are mapped into a binary anomaly label.
- WADI and SWaT are loaded from the officially distributed files when available locally.
- If network or packet-level logs are not present in the raw files, cyber features are derived from process/control metadata available in the tabular historian data.
- Missing values are imputed using train-derived medians unless overridden by configuration.
- Constant columns are removed after fitting on training data.

## How To Reproduce Main Experiments

1. Prepare the datasets under `data/raw/` or point the configs to local copies.
2. Train the proposed hybrid model:
   - `python -m src.main --config configs/batadal.yaml train`
   - `python -m src.main --config configs/wadi.yaml train`
   - `python -m src.main --config configs/swat.yaml train`
3. Evaluate saved runs:
   - `python -m src.main --config configs/batadal.yaml evaluate --run-dir <run_dir>`
4. Execute cross-dataset transfer:
   - `python -m src.main --config configs/cross_dataset.yaml cross-dataset`
5. Execute ablation experiments:
   - `python -m src.main --config configs/default.yaml ablation`
6. Run the blockchain benchmark:
   - `python -m src.main --config configs/default.yaml blockchain-benchmark`

## Output Artifacts

Each run creates a timestamped directory under `artifacts/` containing:

- `config_snapshot.yaml`
- `metrics.json`
- `metrics.csv`
- `predictions.csv`
- plots in `plots/`
- model checkpoints in `checkpoints/`
- blockchain logs and benchmark summaries when enabled

## Result Variability

The paper reports strong detection performance and moderate blockchain overhead. This repository does not hard-code those numbers. Measured results can differ because of:

- dataset version changes
- manual corrections in WADI labels
- optional startup trimming
- selected split points
- CPU versus GPU execution
- random seed choice

## Experimental Blockchain Scope

The blockchain code in this repository is an experimental permissioned-ledger simulator intended for research reproducibility. It is not a production blockchain implementation and should not be deployed as one.
