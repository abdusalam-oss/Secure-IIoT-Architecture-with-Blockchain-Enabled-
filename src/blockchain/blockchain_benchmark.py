from __future__ import annotations

from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd

from src.blockchain.pbft_simulator import PBFTRoundSimulator
from src.blockchain.permissioned_ledger import AuthorizedNodeRegistry, LedgerTransaction, PermissionedLedger, PermissionedNode, sign_message
from src.blockchain.smart_contracts import TelemetryValidationContract
from src.utils.io_utils import write_csv, write_json


def _synthetic_transactions(registry: AuthorizedNodeRegistry, count: int) -> list[LedgerTransaction]:
    transactions: list[LedgerTransaction] = []
    nodes = registry.nodes
    for idx in range(count):
        node = nodes[idx % len(nodes)]
        payload_hash = f"hash_{idx}"
        message = f"{idx}|{node.node_id}|{payload_hash}|0.10000000|0.05000000"
        signature = sign_message(node.secret, message)
        transactions.append(
            LedgerTransaction(
                timestamp=str(idx),
                device_id=node.node_id,
                payload_hash=payload_hash,
                anomaly_score=0.1,
                cyber_score=0.05,
                signature=signature,
                metadata={"window_mean_abs_zscore": 1.0},
            )
        )
    return transactions


def run_blockchain_benchmark(config: dict, output_dir: str | Path) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    benchmark_cfg = config["blockchain"]
    for validator_count in benchmark_cfg["validator_counts"]:
        registry = AuthorizedNodeRegistry()
        for idx in range(validator_count):
            registry.register(PermissionedNode(node_id=f"validator_{idx}", secret=f"secret_{idx}"))
        ledger = PermissionedLedger(registry)
        contract = TelemetryValidationContract(registry, benchmark_cfg["smart_contract"]["max_value_zscore"])
        simulator = PBFTRoundSimulator(validator_count, seed=config["experiment"]["seed"])
        for tps in benchmark_cfg["benchmark_transactions_per_second"]:
            tx_count = tps * benchmark_cfg["benchmark_duration_seconds"]
            transactions = _synthetic_transactions(registry, tx_count)
            confirmation_latencies: list[float] = []
            finalization_latencies: list[float] = []
            for start in range(0, len(transactions), benchmark_cfg["block_size"]):
                batch = transactions[start : start + benchmark_cfg["block_size"]]
                result = simulator.finalize(batch, ledger, contract)
                confirmation_latencies.extend(result.confirmation_latencies_ms)
                finalization_latencies.append(result.finalization_latency_ms)
            rows.append(
                {
                    "validator_count": validator_count,
                    "target_tps": tps,
                    "mean_latency_ms": float(mean(confirmation_latencies)) if confirmation_latencies else 0.0,
                    "median_latency_ms": float(np.percentile(confirmation_latencies, 50)) if confirmation_latencies else 0.0,
                    "p50_latency_ms": float(np.percentile(confirmation_latencies, 50)) if confirmation_latencies else 0.0,
                    "p95_latency_ms": float(np.percentile(confirmation_latencies, 95)) if confirmation_latencies else 0.0,
                    "p99_latency_ms": float(np.percentile(confirmation_latencies, 99)) if confirmation_latencies else 0.0,
                    "throughput_tps": float(len(confirmation_latencies) / benchmark_cfg["benchmark_duration_seconds"]),
                    "finalization_latency_ms": float(mean(finalization_latencies)) if finalization_latencies else 0.0,
                    "blocks_committed": len(ledger.blocks),
                }
            )
    summary = pd.DataFrame(rows)
    write_csv(output_dir / "blockchain_benchmark.csv", summary)
    write_json(output_dir / "blockchain_benchmark.json", {"results": rows})
    return output_dir

