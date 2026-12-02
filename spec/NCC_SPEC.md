# Open `.ncc` (Neural Consent Container) BIDS Sidecar Specification — v1.0.0

## 1. Overview & Motivation

Raw scalp EEG streams expose persistent biometric identity (`>99%` re-identification accuracy across 109 subjects), resting-state biomarkers, and unintended cognitive/affective traits even when a user only consents to a narrow Brain-Computer Interface (BCI) task such as binary motor imagery or Augmentative and Alternative Communication (AAC).

The **Neural Consent Container (`.ncc`)** is an open, machine-readable, cryptographically signed sidecar format designed for **BIDS-EEG** (`Brain Imaging Data Structure`) datasets and real-time on-device EEG sanitization runtimes. An `.ncc` container binds:

1. **Identity & Asymmetric Authenticity (`Ed25519`)** — signed by the subject's local Ed25519 key (`subject_key_id`).
2. **Permitted-Task Scopes & Prohibited Uses** — explicit allow-list of task scopes (e.g., `motor_imagery:left_right`, `motor_imagery:4class`) and hard prohibitions (`biometric_reidentification`, `emotion_inference`, `allow_raw_eeg: false`).
3. **Time-Bounded Validity (`not_before`, `issued_at`, `expires_at`)** — strict UTC ISO-8601 validity windows.
4. **Sanitizer & BIDS Recording Integrity Pinning** — SHA-256 pinning of both the on-device ONNX sanitization artifact (`sanitizer_onnx_sha256`) and the bound BIDS recording (`recording_sha256`).
5. **Cryptographic Revocation Commitment (`revocation_hash`)** — SHA-256 commit-reveal revocation hash (`SHA-256(revocation_nonce)`) enabling instant offline/online revocation via either preimage reveal or an Ed25519-signed revocation notice.

---

## 2. BIDS Sidecar Naming & Placement

For a BIDS-EEG recording with entity stem `<stem> = sub-<label>[_ses-<label>]_task-<label>[_run-<index>][_desc-<label>]`:

```text
bids_root/
  .bidsignore                              # Optionally lists *_eeg.ncc for strict BIDS-validator tools
  dataset_description.json
  sub-001/
    eeg/
      sub-001_task-motorimagery_run-12_desc-sanitized_eeg.edf
      sub-001_task-motorimagery_run-12_desc-sanitized_eeg.json
      sub-001_task-motorimagery_run-12_desc-sanitized_channels.tsv
      sub-001_task-motorimagery_run-12_desc-sanitized_events.tsv
      sub-001_task-motorimagery_run-12_desc-sanitized_eeg.ncc
```

The accompanying `_eeg.json` MAY include a cross-reference object:

```json
{
  "NeuralConsentContainer": {
    "Version": "1.0.0",
    "SidecarFile": "sub-001_task-motorimagery_run-12_desc-sanitized_eeg.ncc",
    "ConsentId": "<consent_id>",
    "RevocationHash": "sha256:<64-hex>",
    "Sanitized": true
  }
}
```

For real-time streaming (pre-archival / ephemeral headset streams), `bids_binding.stream_mode = true`, `recording_file` may name a virtual stream identifier (e.g., `stream://headset/lsl-001`), and `recording_sha256` binds either the stream session configuration digest or `sha256` of empty bytes (`sha256:e3b0c442...`) when `allow_storage = false`.

---

## 3. Canonicalization & Ed25519 Signing (`NCC-JCS-v1`)

1. Remove the `"signature"` key from the `.ncc` JSON object (`payload`).
2. Serialize `payload` to UTF-8 JSON with:
   - Lexicographically sorted object keys at every nesting level (`sort_keys=True`)
   - No insignificant whitespace (`separators=(",", ":")`)
   - Raw UTF-8 (`ensure_ascii=False`)
   - Strict rejection of `NaN` / `Infinity` (`allow_nan=False`)
3. Prepend the protocol domain separator `b"NCC-v1.0.0\x00"`:
   ```text
   signing_input = b"NCC-v1.0.0\x00" + canonical_json_bytes
   payload_sha256 = "sha256:" + sha256(signing_input).hexdigest()
   ```
4. Sign `signing_input` using raw **Ed25519** (`RFC 8032`) with the subject's private key.
5. Derive `key_id` canonically from the raw 32-byte Ed25519 public key:
   ```text
   key_id = "sha256:" + sha256(raw_32B_public_key).hexdigest()
   ```
6. Encode `public_key_b64` (32 bytes) and `sig_b64` (64 bytes) using unpadded Base64URL (`urlsafe_b64encode` without `=`).

---

## 4. Verification & Enforcement Rules (Normative)

A compliant runtime or BIDS consumer **MUST** reject access unless **all** checks succeed:

1. **Schema Validation**: Document validates strictly against `spec/ncc-v1.0.0.schema.json`.
2. **Key Binding**: `signature.key_id == subject.subject_key_id == "sha256:" + sha256(decode(signature.public_key_b64))`.
3. **Cryptographic Signature**: `Ed25519.verify(pubkey, signing_input, sig)` succeeds and `signature.payload_sha256 == sha256(signing_input)`.
4. **Temporal Validity**: Parsing UTC ISO-8601 timestamps, `issued_at <= expires_at` and `not_before <= now < expires_at` (with `not_before` defaulting to `issued_at`).
5. **Revocation Check**: Neither `consent_id` nor `revocation.revocation_hash` is revoked in the active Revocation Registry (`CRL`). A revocation entry is accepted if and only if:
   - **Preimage Reveal**: `sha256(bytes.fromhex(preimage_hex))` equals `revocation.revocation_hash` (cryptographic hash commitment reveal), **OR**
   - **Signed Revocation Notice**: An Ed25519 signature under `subject.subject_key_id` over `b"NCC-REVOKE-v1.0.0\x00" + canonical_json(revocation_notice)` verifies cleanly.
6. **Task Scope Check**: Requested downstream task (e.g., `motor_imagery:left_right`) matches `scope.permitted_tasks` (exact match or namespace wildcard `<ns>:*`), does not appear in `scope.prohibited_uses`, and `allow_raw_eeg == false` if serving sanitized output.
7. **Sanitizer Integrity Check**: When `sanitization.required == true`, `sha256(onnx_model_file) == sanitization.sanitizer_onnx_sha256`.
8. **BIDS Recording Integrity Check** (when verifying stored BIDS files): `sha256(recording_file_bytes) == bids_binding.recording_sha256`.
