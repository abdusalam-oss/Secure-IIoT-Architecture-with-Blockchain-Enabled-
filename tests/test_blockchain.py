from __future__ import annotations

from src.blockchain.pbft_simulator import PBFTRoundSimulator
from src.blockchain.permissioned_ledger import AuthorizedNodeRegistry, LedgerTransaction, PermissionedLedger, PermissionedNode, sign_message
from src.blockchain.smart_contracts import TelemetryValidationContract


def test_permissioned_blockchain_round() -> None:
    registry = AuthorizedNodeRegistry()
    registry.register(PermissionedNode(node_id="validator_0", secret="secret_0"))
    registry.register(PermissionedNode(node_id="validator_1", secret="secret_1"))
    registry.register(PermissionedNode(node_id="validator_2", secret="secret_2"))
    registry.register(PermissionedNode(node_id="validator_3", secret="secret_3"))
    ledger = PermissionedLedger(registry)
    contract = TelemetryValidationContract(registry)
    simulator = PBFTRoundSimulator(validator_count=4, seed=1)
    message = "0|validator_0|hash_0|0.10000000|0.05000000"
    tx = LedgerTransaction(
        timestamp="0",
        device_id="validator_0",
        payload_hash="hash_0",
        anomaly_score=0.1,
        cyber_score=0.05,
        signature=sign_message("secret_0", message),
        metadata={"window_mean_abs_zscore": 1.0},
    )
    result = simulator.finalize([tx], ledger, contract)
    assert len(result.accepted_transactions) == 1
    assert len(ledger.blocks) == 1
