from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

GENESIS_HASH = "0" * 64


def _canonical_json(payload: Dict[str, Any]) -> bytes:
    """Serialize a dictionary deterministically so signatures and hashes never vary by key order."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


class KeyRegistry:
    """Manages isolated Ed25519 signing keys and TPM-style hardware health hashes per source."""

    def __init__(self) -> None:
        self._private_keys: Dict[str, Ed25519PrivateKey] = {}
        self._public_keys: Dict[str, Ed25519PublicKey] = {}
        self._trusted_health_hashes: Dict[str, str] = {}

    def register_source(
        self, source_system: str, hardware_health_hash: Optional[str] = None
    ) -> Ed25519PublicKey:
        """Generate an isolated Ed25519 keypair and record the baseline hardware health hash."""
        priv = Ed25519PrivateKey.generate()
        pub = priv.public_key()
        self._private_keys[source_system] = priv
        self._public_keys[source_system] = pub
        baseline_hash = hardware_health_hash or hashlib.sha256(
            f"{source_system}:clean_firmware_v1".encode("utf-8")
        ).hexdigest()
        self._trusted_health_hashes[source_system] = baseline_hash
        return pub

    def get_trusted_health_hash(self, source_system: str) -> str:
        if source_system not in self._trusted_health_hashes:
            raise KeyError(f"Unregistered source_system: {source_system}")
        return self._trusted_health_hashes[source_system]

    def verify_attestation(self, source_system: str, reported_health_hash: str) -> bool:
        expected = self._trusted_health_hashes.get(source_system)
        return expected is not None and reported_health_hash == expected

    def sign(self, source_system: str, message: bytes) -> str:
        if source_system not in self._private_keys:
            raise KeyError(f"Unregistered source_system: {source_system}")
        return self._private_keys[source_system].sign(message).hex()

    def verify(self, source_system: str, message: bytes, signature_hex: str) -> bool:
        pub = self._public_keys.get(source_system)
        if pub is None:
            return False
        try:
            pub.verify(bytes.fromhex(signature_hex), message)
            return True
        except (InvalidSignature, ValueError):
            return False


@dataclass
class ProvenanceEvent:
    seq: int
    patient_id: str
    vital_name: str
    value: Optional[float]
    timestamp: str
    source_system: str
    device_health_hash: str
    prev_hash: str
    signature: str
    event_hash: str

    def unsigned_payload(self) -> Dict[str, Any]:
        return {
            "seq": self.seq,
            "patient_id": str(self.patient_id),
            "vital_name": self.vital_name,
            "value": None if self.value is None else round(float(self.value), 6),
            "timestamp": str(self.timestamp),
            "source_system": self.source_system,
            "device_health_hash": self.device_health_hash,
            "prev_hash": self.prev_hash,
        }

    def compute_event_hash(self) -> str:
        chain_material = {**self.unsigned_payload(), "signature": self.signature}
        return hashlib.sha256(_canonical_json(chain_material)).hexdigest()


@dataclass
class VerificationResult:
    valid: bool
    total_events: int
    tampered_indices: List[int]
    reasons: List[Dict[str, Any]]
    elapsed_ms: float
    ms_per_record: float


class ProvenanceLedger:
    def __init__(self, key_registry: KeyRegistry, allowed_variables: Optional[List[str]] = None) -> None:
        self.keys = key_registry
        self.allowed_variables = set(allowed_variables) if allowed_variables else None
        self.events: List[ProvenanceEvent] = []

    @property
    def head_hash(self) -> str:
        return self.events[-1].event_hash if self.events else GENESIS_HASH

    def record_event(
        self,
        patient_id: str,
        vital_name: str,
        value: Optional[float],
        timestamp: str,
        source_system: str,
        reported_health_hash: Optional[str] = None,
    ) -> ProvenanceEvent:
        if self.allowed_variables and vital_name not in self.allowed_variables:
            raise ValueError(f"Variable '{vital_name}' is not in configured clinical rules.")

        seq = len(self.events)
        prev_hash = self.head_hash
        normalized_val = None if value is None else round(float(value), 6)
        health_hash = reported_health_hash or self.keys.get_trusted_health_hash(source_system)

        draft = ProvenanceEvent(
            seq=seq,
            patient_id=str(patient_id),
            vital_name=vital_name,
            value=normalized_val,
            timestamp=str(timestamp),
            source_system=source_system,
            device_health_hash=health_hash,
            prev_hash=prev_hash,
            signature="",
            event_hash="",
        )
        draft.signature = self.keys.sign(source_system, _canonical_json(draft.unsigned_payload()))
        draft.event_hash = draft.compute_event_hash()
        self.events.append(draft)
        return draft

    def verify_chain(
        self,
        external_anchor_hash: Optional[str] = None,
        external_values: Optional[Dict[Tuple[str, str, str], float]] = None,
        check_attestation: bool = True,
    ) -> VerificationResult:
        t0 = time.perf_counter()
        tampered: List[int] = []
        reasons: List[Dict[str, Any]] = []
        expected_prev = GENESIS_HASH

        for idx, ev in enumerate(self.events):
            if external_values is not None:
                key = (str(ev.patient_id), str(ev.timestamp), ev.vital_name)
                if key in external_values and ev.value is not None:
                    db_val = round(float(external_values[key]), 6)
                    if db_val != ev.value:
                        tampered.append(idx)
                        reasons.append({"seq": idx, "type": "DB_VALUE_MISMATCH"})

            if check_attestation and not self.keys.verify_attestation(ev.source_system, ev.device_health_hash):
                tampered.append(idx)
                reasons.append({"seq": idx, "type": "ATTESTATION_FAILED"})

            if ev.prev_hash != expected_prev:
                tampered.append(idx)
                reasons.append({"seq": idx, "type": "BROKEN_PREV_HASH"})

            if not self.keys.verify(ev.source_system, _canonical_json(ev.unsigned_payload()), ev.signature):
                tampered.append(idx)
                reasons.append({"seq": idx, "type": "INVALID_SIGNATURE"})

            if ev.event_hash != ev.compute_event_hash():
                tampered.append(idx)
                reasons.append({"seq": idx, "type": "EVENT_HASH_MISMATCH"})

            expected_prev = ev.event_hash

        if external_anchor_hash is not None and self.head_hash != external_anchor_hash:
            tampered.append(max(0, len(self.events) - 1))
            reasons.append({"seq": max(0, len(self.events) - 1), "type": "EXTERNAL_ANCHOR_MISMATCH"})

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        unique_tampered = sorted(set(tampered))
        ms_per_record = elapsed_ms / len(self.events) if self.events else 0.0

        return VerificationResult(
            valid=len(unique_tampered) == 0,
            total_events=len(self.events),
            tampered_indices=unique_tampered,
            reasons=reasons,
            elapsed_ms=elapsed_ms,
            ms_per_record=ms_per_record,
        )

    def to_records(self) -> List[Dict[str, Any]]:
        return [asdict(ev) for ev in self.events]
