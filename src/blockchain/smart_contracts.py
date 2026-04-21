from __future__ import annotations

from dataclasses import dataclass

from src.blockchain.permissioned_ledger import AuthorizedNodeRegistry, LedgerTransaction, verify_signature


@dataclass
class ValidationResult:
    accepted: bool
    reason: str


class TelemetryValidationContract:
    def __init__(
        self,
        registry: AuthorizedNodeRegistry,
        max_value_zscore: float = 8.0,
    ) -> None:
        self.registry = registry
        self.max_value_zscore = max_value_zscore

    def validate(self, tx: LedgerTransaction) -> ValidationResult:
        if not self.registry.is_authorized(tx.device_id):
            return ValidationResult(False, "unauthorized_device")
        message = f"{tx.timestamp}|{tx.device_id}|{tx.payload_hash}|{tx.anomaly_score:.8f}|{tx.cyber_score:.8f}"
        secret = self.registry.get_secret(tx.device_id)
        if not verify_signature(secret, message, tx.signature):
            return ValidationResult(False, "invalid_signature")
        if abs(tx.metadata.get("window_mean_abs_zscore", 0.0)) > self.max_value_zscore:
            return ValidationResult(False, "operational_rule_violation")
        return ValidationResult(True, "accepted")

