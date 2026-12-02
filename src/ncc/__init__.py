"""Open .ncc (Neural Consent Container) Ed25519 & BIDS sidecar reference package."""

from src.ncc.bids import export_bids_sanitized_recording, verify_bids_recording
from src.ncc.crypto import (
    NCCError,
    NCCExpiryError,
    NCCRevokedError,
    NCCSanitizerIntegrityError,
    NCCSchemaError,
    NCCScopeError,
    NCCSignatureError,
    generate_ed25519_keypair,
    generate_revocation_secret,
    key_id_from_public_key,
    load_private_key,
    load_public_key,
    save_keypair,
    sha256_file,
    sha256_prefixed,
    sign_ncc_payload,
    verify_ncc_signature,
)
from src.ncc.revocation import RevocationRegistry
from src.ncc.runtime import ConsentedSanitizerRuntime, verify_consent_manifest
from src.ncc.schema import issue_ncc_consent, load_ncc, save_ncc, validate_ncc_schema

__all__ = [
    "ConsentedSanitizerRuntime",
    "NCCError",
    "NCCExpiryError",
    "NCCRevokedError",
    "NCCSanitizerIntegrityError",
    "NCCSchemaError",
    "NCCScopeError",
    "NCCSignatureError",
    "RevocationRegistry",
    "export_bids_sanitized_recording",
    "generate_ed25519_keypair",
    "generate_revocation_secret",
    "issue_ncc_consent",
    "key_id_from_public_key",
    "load_ncc",
    "load_private_key",
    "load_public_key",
    "save_keypair",
    "save_ncc",
    "sha256_file",
    "sha256_prefixed",
    "sign_ncc_payload",
    "validate_ncc_schema",
    "verify_bids_recording",
    "verify_consent_manifest",
    "verify_ncc_signature",
]
