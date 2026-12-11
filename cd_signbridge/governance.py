"""Consent-first dataset governance: manifest validation and signer-independent splits."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import json
import numpy as np

VALID_STATUS = {"pending", "validated", "rejected"}
ALLOWED_LICENSES = {"CC-BY-4.0", "CC-BY-SA-4.0", "CC0-1.0", "ODbL-1.0"}


@dataclass
class SampleRecord:
    sample_id: str
    signer_id: str
    label: str
    consent_id: str | None
    consent_given: bool
    license: str
    validation_status: str = "pending"
    validated_by: str | None = None      # native signer / Deaf consultant ID
    region: str | None = None


class DatasetManifest:
    def __init__(self, records):
        self.records = list(records)

    @staticmethod
    def from_json(path):
        with open(path) as f:
            return DatasetManifest([SampleRecord(**r) for r in json.load(f)])

    def to_json(self, path):
        with open(path, "w") as f:
            json.dump([asdict(r) for r in self.records], f, indent=2)

    def validate(self) -> list:
        errs, seen = [], set()
        for r in self.records:
            if r.sample_id in seen:
                errs.append(f"{r.sample_id}: duplicate sample_id")
            seen.add(r.sample_id)
            if not r.consent_given or not r.consent_id:
                errs.append(f"{r.sample_id}: missing informed consent")
            if r.license not in ALLOWED_LICENSES:
                errs.append(f"{r.sample_id}: license '{r.license}' not in allowed list")
            if r.validation_status not in VALID_STATUS:
                errs.append(f"{r.sample_id}: bad validation_status '{r.validation_status}'")
            if r.validation_status == "validated" and not r.validated_by:
                errs.append(f"{r.sample_id}: validated without a named native-signer validator")
        return errs

    def trainable(self):
        """Only consented, native-signer-validated samples may enter a release model."""
        return [r for r in self.records if r.consent_given and r.consent_id and r.validation_status == "validated"]


def signer_split(signer_ids, test_fraction=0.3, seed=0):
    """Index split with zero signer overlap (signer-independent evaluation)."""
    signer_ids = np.asarray(signer_ids)
    uniq = np.unique(signer_ids)
    if len(uniq) < 2:
        raise ValueError("need at least 2 signers for a signer-independent split")
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n_test = min(max(1, int(round(len(uniq) * test_fraction))), len(uniq) - 1)
    test = set(uniq[:n_test])
    mask = np.array([s in test for s in signer_ids])
    return np.where(~mask)[0], np.where(mask)[0]
