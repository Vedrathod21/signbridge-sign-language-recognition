# SignBridge Ethical & Data Governance Protocol

1. **Consent First**: Every non-synthetic recording requires explicit, revocable informed consent (`consent_given: true` and traceable `consent_id`). Revocation triggers sample removal via `DELETE /api/datasets/:sampleId` and appends an immutable `DELETE_SAMPLE` entry to the audit log.
2. **Open-License Enforcement**: Training manifests only admit open licenses in `ALLOWED_LICENSES` (`CC-BY-4.0`, `CC-BY-SA-4.0`, `CC0-1.0`, `ODbL-1.0`). Proprietary or unspecified records are blocked from training eligibility.
3. **Synthetic vs. Real Sign Language Separation**:
   - Synthetic kinematic fixtures (`HS_*`, `DYN_*`, `B*`) are tagged `SYNTHETIC_PLACEHOLDER`.
   - Dataset ingestion rejects any record attempting to register `HS_*` or `DYN_*` labels under `language_code: "ISL"`.
4. **Native-Signer Validation & Strict Lexicon Gating**:
   - Captured signs remain `pending` until reviewed and signed off by an identified native Deaf signer (`validated_by`, optional `region`).
   - In `strict` sentence mode (`GlossBuffer`), unvalidated glosses are suppressed rather than hallucinated as fluent translations.
5. **Signer-Independent Evaluation**: `signerSplit` strictly partitions `train` and `test` sets by `signer_id` so generalization accuracy is never inflated by signer memorization.
