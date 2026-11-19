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
    """Manages isolated Ed25519 signing keys per upstream hospital source system."""

    def __init__(self) -> None:
        self._private_keys: Dict[str, Ed25519PrivateKey] = {}
        self._public_keys: Dict[str, Ed25519PublicKey] = {}

    def register_source(self, source_system: str) -> Ed25519PublicKey:
        """Generate an isolated Ed25519 keypair for a device, workstation, or interface engine."""
        priv = Ed25519PrivateKey.generate()
        pub = priv.public_key()
        self._private_keys[source_system] = priv
        self._public_keys[source_system] = pub
        return pub

    def sign(self, source_system: str, message: bytes) -> str:
        """Sign canonical event bytes using the source system's private key (returns hex)."""
        if source_system not in self._private_keys:
            raise KeyError(f"Unregistered source_system: {source_system}")
        return self._private_keys[source_system].sign(message).hex()

    def verify(self, source_system: str, message: bytes, signature_hex: str) -> bool:
        """Verify an event signature using only the registered public key."""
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
    """A single cryptographically signed and hash-chained clinical measurement."""
    seq: int
    patient_id: str
    vital_name: str
    value: Optional[float]
    timestamp: str
    source_system: str
    prev_hash: str
    signature: str
    event_hash: str

    def unsigned_payload(self) -> Dict[str, Any]:
        """Fields covered by the source system's Ed25519 signature."""
        return {
            "seq": self.seq,
            "patient_id": str(self.patient_id),
            "vital_name": self.vital_name,
            "value": None if self.value is None else round(float(self.value), 6),
            "timestamp": str(self.timestamp),
            "source_system": self.source_system,
            "prev_hash": self.prev_hash,
        }

    def compute_event_hash(self) -> str:
        """Compute SHA-256 hash over the signed payload + signature to link the chain."""
        chain_material = {
            **self.unsigned_payload(),
            "signature": self.signature,
        }
        return hashlib.sha256(_canonical_json(chain_material)).hexdigest()


@dataclass
class VerificationResult:
    """Structured audit report returned when verifying a ledger against clinical records."""
    valid: bool
    total_events: int
    tampered_indices: List[int]
    reasons: List[Dict[str, Any]]
    elapsed_ms: float
    ms_per_record: float


class ProvenanceLedger:
    """Append-only signed event logger and tamper detector."""

    def __init__(self, key_registry: KeyRegistry, allowed_variables: Optional[List[str]] = None) -> None:
        self.keys = key_registry
        self.allowed_variables = set(allowed_variables) if allowed_variables else None
        self.events: List[ProvenanceEvent] = []

    @property
    def head_hash(self) -> str:
        """Latest SHA-256 hash in the chain (can be exported to an external anchor)."""
        return self.events[-1].event_hash if self.events else GENESIS_HASH

    def record_event(
        self,
        patient_id: str,
        vital_name: str,
        value: Optional[float],
        timestamp: str,
        source_system: str,
    ) -> ProvenanceEvent:
        """Create, sign, and append a new vital-sign receipt to the hash chain."""
        if self.allowed_variables and vital_name not in self.allowed_variables:
            raise ValueError(f"Variable '{vital_name}' is not in configured clinical rules.")

        seq = len(self.events)
        prev_hash = self.head_hash
        normalized_val = None if value is None else round(float(value), 6)

        draft = ProvenanceEvent(
            seq=seq,
            patient_id=str(patient_id),
            vital_name=vital_name,
            value=normalized_val,
            timestamp=str(timestamp),
            source_system=source_system,
            prev_hash=prev_hash,
            signature="",
            event_hash="",
        )
        sig = self.keys.sign(source_system, _canonical_json(draft.unsigned_payload()))
        draft.signature = sig
        draft.event_hash = draft.compute_event_hash()
        self.events.append(draft)
        return draft

    def verify_chain(
        self,
        external_anchor_hash: Optional[str] = None,
        external_values: Optional[Dict[Tuple[str, str, str], float]] = None,
    ) -> VerificationResult:
        """
        Verify signatures, hash links, optional external anchor, and optional DB values.
        external_values maps (patient_id, timestamp, vital_name) -> current DB value.
        """
        t0 = time.perf_counter()
        tampered: List[int] = []
        reasons: List[Dict[str, Any]] = []
        expected_prev = GENESIS_HASH

        for idx, ev in enumerate(self.events):
            # 1. Check if current DB value still matches the signed receipt value
            if external_values is not None:
                key = (str(ev.patient_id), str(ev.timestamp), ev.vital_name)
                if key in external_values and ev.value is not None:
                    db_val = round(float(external_values[key]), 6)
                    if db_val != ev.value:
                        tampered.append(idx)
                        reasons.append({
                            "seq": idx,
                            "type": "DB_VALUE_MISMATCH",
                            "patient_id": ev.patient_id,
                            "vital": ev.vital_name,
                            "signed_value": ev.value,
                            "db_value": db_val,
                            "source_system": ev.source_system,
                        })

            # 2. Check link to previous event
            if ev.prev_hash != expected_prev:
                tampered.append(idx)
                reasons.append({
                    "seq": idx,
                    "type": "BROKEN_PREV_HASH",
                    "patient_id": ev.patient_id,
                    "vital": ev.vital_name,
                    "source_system": ev.source_system,
                })

            # 3. Verify Ed25519 signature over event payload
            if not self.keys.verify(ev.source_system, _canonical_json(ev.unsigned_payload()), ev.signature):
                tampered.append(idx)
                reasons.append({
                    "seq": idx,
                    "type": "INVALID_SIGNATURE",
                    "patient_id": ev.patient_id,
                    "vital": ev.vital_name,
                    "source_system": ev.source_system,
                })

            # 4. Verify event's own SHA-256 hash
            recomputed_hash = ev.compute_event_hash()
            if ev.event_hash != recomputed_hash:
                tampered.append(idx)
                reasons.append({
                    "seq": idx,
                    "type": "EVENT_HASH_MISMATCH",
                    "patient_id": ev.patient_id,
                    "vital": ev.vital_name,
                    "source_system": ev.source_system,
                })

            expected_prev = ev.event_hash

        # 5. Check external anchor (catches rogue IT admin rewriting both DB + local log)
        if external_anchor_hash is not None and self.head_hash != external_anchor_hash:
            tampered.append(max(0, len(self.events) - 1))
            reasons.append({
                "seq": max(0, len(self.events) - 1),
                "type": "EXTERNAL_ANCHOR_MISMATCH",
                "expected_head": external_anchor_hash,
                "actual_head": self.head_hash,
            })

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
        """Serialize ledger events to plain dicts for JSON/Parquet storage."""
        return [asdict(ev) for ev in self.events]