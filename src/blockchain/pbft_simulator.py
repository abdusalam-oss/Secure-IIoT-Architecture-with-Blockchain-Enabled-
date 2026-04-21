from __future__ import annotations

import math
import random
from dataclasses import dataclass

from src.blockchain.permissioned_ledger import LedgerTransaction, PermissionedLedger
from src.blockchain.smart_contracts import TelemetryValidationContract


@dataclass
class ConsensusResult:
    accepted_transactions: list[LedgerTransaction]
    rejected_transactions: int
    confirmation_latencies_ms: list[float]
    finalization_latency_ms: float


class PBFTRoundSimulator:
    """Research-oriented PBFT-style consensus timing simulator."""

    def __init__(self, validator_count: int, seed: int = 42) -> None:
        self.validator_count = validator_count
        self.random = random.Random(seed)

    def finalize(
        self,
        transactions: list[LedgerTransaction],
        ledger: PermissionedLedger,
        contract: TelemetryValidationContract,
    ) -> ConsensusResult:
        quorum = max(2 * math.floor((self.validator_count - 1) / 3) + 1, 1)
        accepted: list[LedgerTransaction] = []
        confirmation_latencies: list[float] = []
        rejected = 0
        base_network = 8.0 + self.validator_count * 1.5
        for tx in transactions:
            result = contract.validate(tx)
            if not result.accepted:
                rejected += 1
                continue
            commit_votes = sum(1 for _ in range(self.validator_count) if self.random.random() > 0.02)
            if commit_votes >= quorum:
                accepted.append(tx)
                jitter = self.random.uniform(0.8, 1.3)
                confirmation_latencies.append(base_network * jitter + len(transactions) * 0.4)
            else:
                rejected += 1
        finalization_latency = (max(confirmation_latencies) if confirmation_latencies else base_network) + quorum * 0.8
        if accepted:
            ledger.append_block(accepted, finalization_latency_ms=finalization_latency)
        return ConsensusResult(
            accepted_transactions=accepted,
            rejected_transactions=rejected,
            confirmation_latencies_ms=confirmation_latencies,
            finalization_latency_ms=finalization_latency,
        )

