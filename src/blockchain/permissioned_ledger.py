from __future__ import annotations

import hashlib
import hmac
import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class PermissionedNode:
    node_id: str
    secret: str
    role: str = "validator"


@dataclass
class LedgerTransaction:
    timestamp: str
    device_id: str
    payload_hash: str
    anomaly_score: float
    cyber_score: float
    signature: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class LedgerBlock:
    index: int
    previous_hash: str
    transactions: list[LedgerTransaction]
    block_hash: str
    finalization_latency_ms: float


class AuthorizedNodeRegistry:
    def __init__(self) -> None:
        self._nodes: dict[str, PermissionedNode] = {}

    def register(self, node: PermissionedNode) -> None:
        self._nodes[node.node_id] = node

    def is_authorized(self, node_id: str) -> bool:
        return node_id in self._nodes

    def get_secret(self, node_id: str) -> str:
        return self._nodes[node_id].secret

    @property
    def nodes(self) -> list[PermissionedNode]:
        return list(self._nodes.values())


def sign_message(secret: str, message: str) -> str:
    return hmac.new(secret.encode("utf-8"), message.encode("utf-8"), hashlib.sha256).hexdigest()


def verify_signature(secret: str, message: str, signature: str) -> bool:
    expected = sign_message(secret, message)
    return hmac.compare_digest(expected, signature)


def hash_payload(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class PermissionedLedger:
    def __init__(self, registry: AuthorizedNodeRegistry) -> None:
        self.registry = registry
        self.blocks: list[LedgerBlock] = []

    def append_block(self, transactions: list[LedgerTransaction], finalization_latency_ms: float) -> LedgerBlock:
        previous_hash = self.blocks[-1].block_hash if self.blocks else "GENESIS"
        payload = {
            "index": len(self.blocks),
            "previous_hash": previous_hash,
            "transactions": [asdict(tx) for tx in transactions],
        }
        block_hash = hash_payload(payload)
        block = LedgerBlock(
            index=len(self.blocks),
            previous_hash=previous_hash,
            transactions=transactions,
            block_hash=block_hash,
            finalization_latency_ms=finalization_latency_ms,
        )
        self.blocks.append(block)
        return block

