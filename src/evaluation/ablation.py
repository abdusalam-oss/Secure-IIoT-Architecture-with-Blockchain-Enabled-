from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd

from src.training.train import prepare_data, train_model
from src.utils.io_utils import write_csv
from src.utils.logging_utils import create_run_directory


def run_ablation(config: dict) -> Path:
    root_run = create_run_directory(config["experiment"]["output_root"], f"{config['experiment']['name']}_ablation")
    rows: list[dict] = []
    for mode in config["ablation"]["modes"]:
        mode_config = deepcopy(config)
        if mode == "physical_only":
            mode_config["model"]["fusion_weight"] = 1.0
            mode_config["blockchain"]["enabled"] = False
        elif mode == "cyber_only":
            mode_config["model"]["fusion_weight"] = 0.0
            mode_config["blockchain"]["enabled"] = False
        elif mode == "fusion_without_blockchain":
            mode_config["blockchain"]["enabled"] = False
        elif mode == "blockchain_logging_without_fusion":
            mode_config["model"]["fusion_weight"] = 1.0
            mode_config["blockchain"]["enabled"] = True
        elif mode == "full_model":
            pass
        prepared = prepare_data(mode_config)
        result = train_model(mode_config, prepared, root_run / mode)
        rows.append({"mode": mode, **result["metrics"]})
    summary = pd.DataFrame(rows)
    write_csv(root_run / "ablation_summary.csv", summary)
    return root_run

