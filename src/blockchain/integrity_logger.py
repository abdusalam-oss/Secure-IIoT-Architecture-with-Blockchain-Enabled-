from __future__ import annotations

from pathlib import Path
from statistics import mean, median

import numpy as np
import pandas as pd

from src.blockchain.pbft_simulator import PBFTRoundSimulator
from src.blockchain.permissioned_ledger import (
    AuthorizedNodeRegistry,
    LedgerTransaction,
    PermissionedLedger,
    PermissionedNode,
    hash_payload,
    sign_message,
)
from src.blockchain.smart_contracts import TelemetryValidationContract
from src.utils.io_utils import append_row_csv, write_csv, write_json


class BlockchainAnomalyLogger:
    def __init__(
        self,
        registry: AuthorizedNodeRegistry,
        ledger: PermissionedLedger,
        simulator: PBFTRoundSimulator,
        contract: TelemetryValidationContract,
        output_dir: Path,
        block_size: int,
    ) -> None:
        self.registry = registry
        self.ledger = ledger
        self.simulator = simulator
        self.contract = contract
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.block_size = block_size

    @classmethod
    def from_config(cls, config: dict, output_dir: Path) -> "BlockchainAnomalyLogger":
        validator_count = config["validator_counts"][0]
        registry = AuthorizedNodeRegistry()
        for idx in range(validator_count):
            registry.register(PermissionedNode(node_id=f"validator_{idx}", secret=f"secret_{idx}"))
        ledger = PermissionedLedger(registry)
        simulator = PBFTRoundSimulator(validator_count=validator_count)
        contract = TelemetryValidationContract(registry, max_value_zscore=config["smart_contract"]["max_value_zscore"])
        return cls(registry, ledger, simulator, contract, output_dir, config["block_size"])

    def _transaction_for_window(
        self,
        timestamp: object,
        device_id: str,
        physical_window: np.ndarray,
        anomaly_score: float,
        cyber_score: float,
    ) -> LedgerTransaction:
        payload = {
            "timestamp": str(timestamp),
            "device_id": device_id,
            "mean": float(np.mean(physical_window)),
            "std": float(np.std(physical_window)),
            "anomaly_score": float(anomaly_score),
            "cyber_score": float(cyber_score),
        }
        payload_hash = hash_payload(payload)
        message = f"{payload['timestamp']}|{device_id}|{payload_hash}|{anomaly_score:.8f}|{cyber_score:.8f}"
        signature = sign_message(self.registry.get_secret(device_id), message)
        return LedgerTransaction(
            timestamp=str(timestamp),
            device_id=device_id,
            payload_hash=payload_hash,
            anomaly_score=float(anomaly_score),
            cyber_score=float(cyber_score),
            signature=signature,
            metadata={"window_mean_abs_zscore": float(np.mean(np.abs(physical_window)))},
        )

    def log_windows(
        self,
        timestamps: np.ndarray,
        cyber_scores: np.ndarray,
        fused_scores: np.ndarray,
        physical_windows: np.ndarray,
        threshold: float,
    ) -> dict[str, float]:
        transactions: list[LedgerTransaction] = []
        audit_rows: list[dict] = []
        device_ids = [node.node_id for node in self.registry.nodes]
        for idx, timestamp in enumerate(timestamps):
            device_id = device_ids[idx % len(device_ids)]
            tx = self._transaction_for_window(timestamp, device_id, physical_windows[idx], fused_scores[idx], cyber_scores[idx])
            transactions.append(tx)

        confirmation_latencies: list[float] = []
        finalization_latencies: list[float] = []
        confirmed = 0
        for start in range(0, len(transactions), self.block_size):
            batch = transactions[start : start + self.block_size]
            result = self.simulator.finalize(batch, self.ledger, self.contract)
            confirmation_latencies.extend(result.confirmation_latencies_ms)
            finalization_latencies.append(result.finalization_latency_ms)
            confirmed += len(result.accepted_transactions)
            for tx in result.accepted_transactions:
                audit_rows.append(
                    {
                        "timestamp": tx.timestamp,
                        "device_id": tx.device_id,
                        "payload_hash": tx.payload_hash,
                        "anomaly_score": tx.anomaly_score,
                        "cyber_score": tx.cyber_score,
                        "on_chain_alert": int(tx.anomaly_score >= threshold),
                    }
                )

        audit = pd.DataFrame(audit_rows)
        write_csv(self.output_dir / "ledger_events.csv", audit)
        summary = {
            "blockchain_mean_latency_ms": float(mean(confirmation_latencies)) if confirmation_latencies else 0.0,
            "blockchain_median_latency_ms": float(median(confirmation_latencies)) if confirmation_latencies else 0.0,
            "blockchain_p50_latency_ms": float(np.percentile(confirmation_latencies, 50)) if confirmation_latencies else 0.0,
            "blockchain_p95_latency_ms": float(np.percentile(confirmation_latencies, 95)) if confirmation_latencies else 0.0,
            "blockchain_p99_latency_ms": float(np.percentile(confirmation_latencies, 99)) if confirmation_latencies else 0.0,
            "blockchain_finalization_latency_ms": float(mean(finalization_latencies)) if finalization_latencies else 0.0,
            "blockchain_throughput_tps": float(confirmed / max(len(finalization_latencies), 1)),
            "blockchain_blocks": len(self.ledger.blocks),
        }
        write_json(self.output_dir / "blockchain_summary.json", summary)
        append_row_csv(self.output_dir / "blockchain_summary.csv", summary)
        return summary

