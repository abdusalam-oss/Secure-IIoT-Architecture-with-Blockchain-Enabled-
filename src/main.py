from __future__ import annotations

import argparse
from pathlib import Path

from src.blockchain.blockchain_benchmark import run_blockchain_benchmark
from src.data.dataset_download import download_files, write_manifest
from src.evaluation.ablation import run_ablation
from src.evaluation.cross_dataset import run_cross_dataset
from src.evaluation.evaluate import evaluate_saved_run
from src.training.train import prepare_data, train_model
from src.utils.config_utils import apply_overrides, load_config
from src.utils.logging_utils import setup_logger
from src.utils.seed import seed_everything


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Secure water CPS anomaly detection")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--override", action="append", default=[], help="Override config values, e.g. training.epochs=10")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--run-dir", default=None)

    eval_parser = subparsers.add_parser("evaluate")
    eval_parser.add_argument("--run-dir", required=True)

    download_parser = subparsers.add_parser("download-data")
    download_parser.add_argument("--dataset", required=True, choices=["batadal", "wadi", "swat"])
    download_parser.add_argument("--output-dir", required=True)
    download_parser.add_argument("--manifest-only", action="store_true")

    subparsers.add_parser("cross-dataset")
    subparsers.add_parser("ablation")
    subparsers.add_parser("blockchain-benchmark")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    logger = setup_logger()
    config = apply_overrides(load_config(args.config), args.override)
    seed_everything(config["experiment"]["seed"])

    if args.command == "download-data":
        if args.manifest_only:
            manifest = write_manifest(args.dataset, args.output_dir)
            logger.info("Wrote dataset manifest to %s", manifest)
        else:
            download_files(args.dataset, args.output_dir)
        return

    if args.command == "train":
        prepared = prepare_data(config)
        train_model(config, prepared, Path(args.run_dir) if args.run_dir else None)
        return

    if args.command == "evaluate":
        metrics = evaluate_saved_run(args.run_dir)
        logger.info("Evaluation metrics: %s", metrics)
        return

    if args.command == "cross-dataset":
        run_dir = run_cross_dataset(config)
        logger.info("Cross-dataset summary written to %s", run_dir)
        return

    if args.command == "ablation":
        run_dir = run_ablation(config)
        logger.info("Ablation summary written to %s", run_dir)
        return

    if args.command == "blockchain-benchmark":
        run_dir = run_blockchain_benchmark(config, Path(config["experiment"]["output_root"]) / "blockchain_benchmark")
        logger.info("Blockchain benchmark written to %s", run_dir)
        return


if __name__ == "__main__":
    main()
