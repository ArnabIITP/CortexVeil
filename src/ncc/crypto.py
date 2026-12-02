"""Ed25519 cryptographic signing, canonical JSON serialization, and SHA-256 commitments for .ncc."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519

NCC_VERSION = "1.0.0"
NCC_DOMAIN_SEPARATOR = "NCC-v1.0.0"
NCC_REVOKE_DOMAIN_SEPARATOR = "NCC-REVOKE-v1.0.0"
NCC_CANONICALIZATION = "NCC-JCS-v1"


class NCCError(Exception):
    """Base error for Neural Consent Container validation and enforcement."""


class NCCSchemaError(NCCError):
    """Raised when an .ncc manifest fails JSON Schema or semantic validation."""


class NCCSignatureError(NCCError):
    """Raised when Ed25519 signature, key binding, or payload digest verification fails."""


class NCCExpiryError(NCCError):
    """Raised when an .ncc manifest is expired or not yet active."""


class NCCRevokedError(NCCError):
    """Raised when an .ncc manifest has been cryptographically revoked."""


class NCCScopeError(NCCError):
    """Raised when a requested operation violates permitted task scopes or prohibitions."""


class NCCSanitizerIntegrityError(NCCError):
    """Raised when the local ONNX sanitizer or BIDS recording SHA-256 fails verification."""


def b64u_encode(raw: bytes) -> str:
    """Encode bytes using unpadded URL-safe Base64."""
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def b64u_decode(text: str) -> bytes:
    """Decode unpadded URL-safe Base64 string."""
    pad = "=" * ((4 - len(text) % 4) % 4)
    return base64.urlsafe_b64decode(text + pad)


def sha256_prefixed(data: bytes) -> str:
    """Return ``sha256:<64-hex>`` digest of raw bytes."""
    return "sha256:" + hashlib.sha256(data).hexdigest()


def sha256_file(path: Path, chunk_bytes: int = 1 << 20) -> str:
    """Stream-compute ``sha256:<64-hex>`` digest of a file on disk."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(chunk_bytes):
            h.update(chunk)
    return "sha256:" + h.hexdigest()


def canonical_json_bytes(obj: dict[str, Any]) -> bytes:
    """Serialize dict deterministically (NCC-JCS-v1: sorted keys, compact UTF-8, no NaN)."""
    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def format_utc_timestamp(dt: datetime) -> str:
    """Format a datetime as UTC ISO-8601 ending in ``Z``."""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_utc_timestamp(ts: str) -> datetime:
    """Parse UTC ISO-8601 timestamp string ending in ``Z``."""
    if not ts.endswith("Z"):
        raise NCCSchemaError(f"Timestamp must be UTC ending in 'Z': {ts!r}")
    try:
        return datetime.fromisoformat(ts[:-1] + "+00:00").astimezone(timezone.utc)
    except ValueError as exc:
        raise NCCSchemaError(f"Invalid ISO-8601 timestamp: {ts!r}") from exc


def public_key_raw_bytes(public_key: ed25519.Ed25519PublicKey) -> bytes:
    """Return 32-byte raw Ed25519 public key."""
    return public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )


def key_id_from_public_key(public_key: ed25519.Ed25519PublicKey) -> str:
    """Derive canonical ``sha256:<hex>`` key identifier from raw 32-byte Ed25519 public key."""
    return sha256_prefixed(public_key_raw_bytes(public_key))


def generate_ed25519_keypair() -> tuple[ed25519.Ed25519PrivateKey, ed25519.Ed25519PublicKey, str]:
    """Generate a fresh Ed25519 keypair and its canonical ``key_id``."""
    priv = ed25519.Ed25519PrivateKey.generate()
    pub = priv.public_key()
    return priv, pub, key_id_from_public_key(pub)


def save_keypair(
    private_key: ed25519.Ed25519PrivateKey,
    out_dir: Path,
    name: str,
) -> tuple[Path, Path, str]:
    """Save Ed25519 private/public PEM files and return ``(priv_path, pub_path, key_id)``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pub = private_key.public_key()
    key_id = key_id_from_public_key(pub)

    priv_path = out_dir / f"{name}.ed25519.pem"
    pub_path = out_dir / f"{name}.ed25519.pub.pem"

    priv_bytes = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_bytes = pub.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    priv_path.write_bytes(priv_bytes)
    pub_path.write_bytes(pub_bytes)
    return priv_path, pub_path, key_id


def load_private_key(path: Path) -> ed25519.Ed25519PrivateKey:
    """Load an Ed25519 private key from a PEM file."""
    loaded = serialization.load_pem_private_key(path.read_bytes(), password=None)
    if not isinstance(loaded, ed25519.Ed25519PrivateKey):
        raise TypeError(f"Expected Ed25519 private key in {path}, got {type(loaded)}")
    return loaded


def load_public_key(path: Path) -> ed25519.Ed25519PublicKey:
    """Load an Ed25519 public key from a PEM file."""
    loaded = serialization.load_pem_public_key(path.read_bytes())
    if not isinstance(loaded, ed25519.Ed25519PublicKey):
        raise TypeError(f"Expected Ed25519 public key in {path}, got {type(loaded)}")
    return loaded


def generate_revocation_secret() -> tuple[str, str]:
    """Generate a 256-bit secret revocation preimage hex and its SHA-256 commitment hash."""
    nonce = secrets.token_bytes(32)
    return nonce.hex(), sha256_prefixed(nonce)


def build_signing_input(
    payload_without_sig: dict[str, Any],
    domain_separator: str = NCC_DOMAIN_SEPARATOR,
) -> bytes:
    """Construct domain-separated canonical byte string for Ed25519 signing."""
    return domain_separator.encode("ascii") + b"\x00" + canonical_json_bytes(payload_without_sig)


def sign_ncc_payload(
    payload_without_sig: dict[str, Any],
    private_key: ed25519.Ed25519PrivateKey,
) -> dict[str, Any]:
    """Sign an unsigned .ncc payload dict with Ed25519 and return complete manifest."""
    if "signature" in payload_without_sig:
        payload = {k: v for k, v in payload_without_sig.items() if k != "signature"}
    else:
        payload = dict(payload_without_sig)

    pub = private_key.public_key()
    pub_raw = public_key_raw_bytes(pub)
    key_id = sha256_prefixed(pub_raw)

    if payload.get("subject", {}).get("subject_key_id") != key_id:
        raise NCCSignatureError(
            f"Signing key_id {key_id} does not match subject.subject_key_id "
            f"{payload.get('subject', {}).get('subject_key_id')}"
        )

    signing_input = build_signing_input(payload, NCC_DOMAIN_SEPARATOR)
    sig_bytes = private_key.sign(signing_input)

    signed_doc = dict(payload)
    signed_doc["signature"] = {
        "algorithm": "Ed25519",
        "key_id": key_id,
        "public_key_b64": b64u_encode(pub_raw),
        "canonicalization": NCC_CANONICALIZATION,
        "domain_separator": NCC_DOMAIN_SEPARATOR,
        "payload_sha256": sha256_prefixed(signing_input),
        "sig_b64": b64u_encode(sig_bytes),
    }
    return signed_doc


def verify_ncc_signature(
    doc: dict[str, Any],
    trusted_key_id: str | None = None,
) -> str:
    """Verify key binding, payload digest, and Ed25519 signature of an .ncc manifest.

    Returns the verified ``key_id``.
    """
    sig_block = doc.get("signature")
    if not isinstance(sig_block, dict):
        raise NCCSignatureError("Missing or invalid 'signature' block.")

    if sig_block.get("algorithm") != "Ed25519":
        raise NCCSignatureError(f"Unsupported algorithm: {sig_block.get('algorithm')}")
    if sig_block.get("canonicalization") != NCC_CANONICALIZATION:
        raise NCCSignatureError(f"Unsupported canonicalization: {sig_block.get('canonicalization')}")
    if sig_block.get("domain_separator") != NCC_DOMAIN_SEPARATOR:
        raise NCCSignatureError(f"Unexpected domain_separator: {sig_block.get('domain_separator')}")

    try:
        pub_raw = b64u_decode(sig_block["public_key_b64"])
        sig_raw = b64u_decode(sig_block["sig_b64"])
        pub = ed25519.Ed25519PublicKey.from_public_bytes(pub_raw)
    except Exception as exc:  # noqa: BLE001
        raise NCCSignatureError("Malformed Ed25519 public key or signature encoding.") from exc

    derived_key_id = sha256_prefixed(pub_raw)
    sig_key_id = sig_block.get("key_id", "")
    subj_key_id = doc.get("subject", {}).get("subject_key_id", "")

    if not (
        hmac.compare_digest(derived_key_id, sig_key_id)
        and hmac.compare_digest(derived_key_id, subj_key_id)
    ):
        raise NCCSignatureError(
            f"Key binding mismatch: derived={derived_key_id}, sig={sig_key_id}, subject={subj_key_id}"
        )

    if trusted_key_id is not None and not hmac.compare_digest(derived_key_id, trusted_key_id):
        raise NCCSignatureError(
            f"Signer key_id {derived_key_id} does not match expected trusted key_id {trusted_key_id}"
        )

    payload_without_sig = {k: v for k, v in doc.items() if k != "signature"}
    signing_input = build_signing_input(payload_without_sig, NCC_DOMAIN_SEPARATOR)
    expected_digest = sha256_prefixed(signing_input)
    if not hmac.compare_digest(expected_digest, sig_block.get("payload_sha256", "")):
        raise NCCSignatureError("Canonical payload SHA-256 mismatch (manifest modified).")

    try:
        pub.verify(sig_raw, signing_input)
    except InvalidSignature as exc:
        raise NCCSignatureError("Invalid Ed25519 signature.") from exc

    return derived_key_id
