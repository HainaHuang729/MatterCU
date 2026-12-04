"""Model release evidence and compatibility exports for platform records."""

from dataclasses import MISSING, asdict, dataclass, fields
from hashlib import sha256
from importlib import import_module
import json
from math import isfinite
import re


class OutOfDistributionError(ValueError):
    """No validated native model covers the rejected query."""


class SplitLeakageError(ValueError):
    """Design coordinates or material identities violate the held-out split."""


@dataclass(frozen=True)
class ValidatedModelRecord:
    """Immutable evidence for a native model, observable and closed parameter domain.

    Hashes identify the frozen model, microscopic inputs and independent validation
    artifact. Bounds follow the named physical coordinates, in their native units.
    """
    model_hash: str
    input_hash: str
    material: str
    channel: str
    domain: str
    observable_definition: str
    evidence_hash: str
    fit_group: str
    validation_group: str
    parameter_bounds: tuple[tuple[str, float, float], ...]
    eigen_residual: float
    shifted_residual: float
    converged: bool
    validation_passed: bool
    evidence_json: str
    purpose: str = "production"
    precision: str = "fp64"
    eigen_tolerance: float = 1e-10
    resolvent_tolerance: float = 1e-8
    used_target_observables: tuple[str, ...] = ()

    @classmethod
    def from_evidence(cls, report: str | bytes, expected_sha256: str):
        """Verify and bind an independently produced UTF-8 JSON validation report."""
        payload = report.encode("utf-8") if isinstance(report, str) else report
        if sha256(payload).hexdigest() != expected_sha256:
            raise ValueError("Validation evidence checksum mismatch")
        data = json.loads(payload)
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data
                      and f.name not in ("evidence_hash", "evidence_json")},
                   evidence_hash=expected_sha256, evidence_json=payload.decode("utf-8"))

    def __post_init__(self):
        object.__setattr__(self, "parameter_bounds", tuple(tuple(row) for row in self.parameter_bounds))
        object.__setattr__(self, "used_target_observables", tuple(self.used_target_observables))
        self.verify()

    def verify(self):
        if self.purpose not in ("production", "synthetic_benchmark"):
            raise ValueError("Invalid validation evidence purpose")
        if any(not re.fullmatch("[0-9a-f]{64}", h) for h in (self.model_hash, self.input_hash, self.evidence_hash)):
            raise ValueError("Model, input and validation evidence require SHA-256 fingerprints")
        if not all(s.strip() for s in (self.material, self.channel, self.domain, self.observable_definition,
                                       self.fit_group, self.validation_group)):
            raise ValueError("Incomplete validated model scope or evidence")
        if (self.validation_group == self.fit_group or self.evidence_hash in (self.input_hash, self.model_hash)
                or self.validation_passed is not True or self.used_target_observables):
            raise ValueError("Independent passing validation without target-derived labels is required")
        if (self.precision != "fp64" or self.converged is not True
                or not 0 < self.eigen_tolerance <= 1e-10 or not 0 < self.resolvent_tolerance <= 1e-8
                or not 0 <= self.eigen_residual <= self.eigen_tolerance
                or not 0 <= self.shifted_residual <= self.resolvent_tolerance):
            raise ValueError("Strict FP64 numerical diagnostics failed")
        names = [name for name, _, _ in self.parameter_bounds]
        if (not names or len(set(names)) != len(names) or not all(names) or
                any(not isfinite(lo) or not isfinite(hi) or lo > hi for _, lo, hi in self.parameter_bounds)):
            raise ValueError("Invalid certified parameter domain")
        if sha256(self.evidence_json.encode("utf-8")).hexdigest() != self.evidence_hash:
            raise ValueError("Validation evidence checksum mismatch")
        report = json.loads(self.evidence_json)
        count = report.get("validation_count") if isinstance(report, dict) else None
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError("Independent validation evidence requires a positive validation count")
        for f in fields(self):
            if f.name in ("evidence_hash", "evidence_json"):
                continue
            value = getattr(self, f.name)
            if f.name not in report and f.default is not MISSING and value == f.default:
                continue
            if report.get(f.name) != json.loads(json.dumps(value, allow_nan=False)):
                raise ValueError(f"Validation evidence does not certify {f.name}")
        return self

    @property
    def key(self):
        return sha256(json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

    def covers(self, names, coordinates):
        return (tuple(names) == tuple(row[0] for row in self.parameter_bounds)
                and len(coordinates) == len(names)
                and all(lo <= x <= hi for x, (_, lo, hi) in zip(coordinates, self.parameter_bounds)))


# Keep the long-standing import paths for the NumPy-backed platform contracts.
_LEGACY = ("EvaluationClass", "TechniqueKind", "ModelFamilyKind", "ProvenanceRecord", "MaterialState",
           "HamiltonianSpec", "ExperimentSpec", "ObservableResult", "ProvenanceViolationError")
__all__ = ["ValidatedModelRecord", "OutOfDistributionError", "SplitLeakageError", *_LEGACY]


def __getattr__(name):
    if name in _LEGACY:
        return getattr(import_module("._platform_records", __package__), name)
    raise AttributeError(name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
