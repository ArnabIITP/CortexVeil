"""Cryptographic revocation registry (preimage-reveal and Ed25519-signed CRL) for .ncc."""

from __future__ import annotations

import hmac
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric import ed25519

from src.ncc.crypto import (
    NCC_REVOKE_DOMAIN_SEPARATOR,
    NCCRevokedError,
    NCCSignatureError,
    b64u_decode,
    b64u_encode,
    build_signing_input,
    format_utc_timestamp,
    key_id_from_public_key,
    public_key_raw_bytes,
    sha256_prefixed,
)


class RevocationRegistry:
    """Persistent Consent Revocation List (CRL) verifying preimage reveals & signed notices."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._entries: dict[str, dict[str, Any]] = {}
        if self.path is not None and self.path.is_file():
            data = json.loads(self.path.read_text(encoding="utf-8"))
            for item in data.get("revocations", []):
                self._entries[item["revocation_hash"]] = item

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "crl_version": "1.0.0",
            "updated_at": format_utc_timestamp(datetime.now(timezone.utc)),
            "revocations": list(self._entries.values()),
        }
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def revoke_by_preimage(
        self,
        consent_id: str,
        revocation_hash: str,
        preimage_hex: str,
        reason: str = "user_revoked",
    ) -> dict[str, Any]:
        """Verify SHA-256(preimage) == revocation_hash and record revocation."""
        try:
            preimage_bytes = bytes.fromhex(preimage_hex)
        except ValueError as exc:
            raise NCCSignatureError("Invalid hex encoding for revocation preimage.") from exc

        computed = sha256_prefixed(preimage_bytes)
        if not hmac.compare_digest(computed, revocation_hash):
            raise NCCSignatureError(
                f"Revocation preimage mismatch: expected {revocation_hash}, got {computed}."
            )

        entry = {
            "mode": "preimage_reveal",
            "consent_id": consent_id,
            "revocation_hash": revocation_hash,
            "preimage_hex": preimage_hex,
            "revoked_at": format_utc_timestamp(datetime.now(timezone.utc)),
            "reason": reason,
        }
        self._entries[revocation_hash] = entry
        self._save()
        return entry

    def revoke_by_signature(
        self,
        doc: dict[str, Any],
        private_key: ed25519.Ed25519PrivateKey,
        reason: str = "user_signed_revocation",
    ) -> dict[str, Any]:
        """Create and record an Ed25519-signed revocation notice for an .ncc manifest."""
        pub = private_key.public_key()
        signer_key_id = key_id_from_public_key(pub)
        expected_key_id = doc["subject"]["subject_key_id"]
        if not hmac.compare_digest(signer_key_id, expected_key_id):
            raise NCCSignatureError(
                f"Revocation signer {signer_key_id} does not match subject_key_id {expected_key_id}."
            )

        notice = {
            "consent_id": doc["consent_id"],
            "revocation_hash": doc["revocation"]["revocation_hash"],
            "subject_key_id": expected_key_id,
            "revoked_at": format_utc_timestamp(datetime.now(timezone.utc)),
            "reason": reason,
        }
        signing_input = build_signing_input(notice, NCC_REVOKE_DOMAIN_SEPARATOR)
        sig_bytes = private_key.sign(signing_input)

        entry = {
            "mode": "ed25519_signed",
            **notice,
            "public_key_b64": b64u_encode(public_key_raw_bytes(pub)),
            "sig_b64": b64u_encode(sig_bytes),
        }
        self._entries[notice["revocation_hash"]] = entry
        self._save()
        return entry

    @staticmethod
    def _verify_entry_proof(entry: dict[str, Any], doc: dict[str, Any]) -> bool:
        """Return True iff the CRL entry carries a valid cryptographic proof for ``doc``."""
        mode = entry.get("mode")
        rev_hash = doc["revocation"]["revocation_hash"]
        if not hmac.compare_digest(entry.get("revocation_hash", ""), rev_hash):
            return False

        if mode == "preimage_reveal":
            try:
                pre_bytes = bytes.fromhex(entry["preimage_hex"])
            except Exception:  # noqa: BLE001
                return False
            return hmac.compare_digest(sha256_prefixed(pre_bytes), rev_hash)

        if mode == "ed25519_signed":
            try:
                pub_raw = b64u_decode(entry["public_key_b64"])
                sig_raw = b64u_decode(entry["sig_b64"])
                pub = ed25519.Ed25519PublicKey.from_public_bytes(pub_raw)
                if not hmac.compare_digest(
                    sha256_prefixed(pub_raw), doc["subject"]["subject_key_id"]
                ):
                    return False
                notice = {
                    "consent_id": entry["consent_id"],
                    "revocation_hash": entry["revocation_hash"],
                    "subject_key_id": entry["subject_key_id"],
                    "revoked_at": entry["revoked_at"],
                    "reason": entry["reason"],
                }
                signing_input = build_signing_input(notice, NCC_REVOKE_DOMAIN_SEPARATOR)
                pub.verify(sig_raw, signing_input)
                return True
            except (InvalidSignature, KeyError, ValueError):
                return False

        return False

    def is_revoked(self, doc: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
        """Check whether ``doc`` has a cryptographically verified revocation in the registry."""
        rev_hash = doc["revocation"]["revocation_hash"]
        entry = self._entries.get(rev_hash)
        if entry is None:
            # Also check by consent_id in case multiple entries exist
            for cand in self._entries.values():
                if cand.get("consent_id") == doc["consent_id"] and self._verify_entry_proof(cand, doc):
                    return True, cand
            return False, None

        if self._verify_entry_proof(entry, doc):
            return True, entry
        return False, None

    def verify_not_revoked(self, doc: dict[str, Any]) -> None:
        """Raise ``NCCRevokedError`` if ``doc`` is validly revoked."""
        revoked, entry = self.is_revoked(doc)
        if revoked and entry is not None:
            raise NCCRevokedError(
                f"Consent {doc['consent_id']} revoked via {entry['mode']} at {entry['revoked_at']} "
                f"(reason={entry.get('reason')})."
            )
