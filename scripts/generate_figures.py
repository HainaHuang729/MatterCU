"""Regenerate all Phase 1 publication figures via `benchmarks/validate_phase1.py`."""

from benchmarks.validate_phase1 import run_validation

if __name__ == "__main__":
    run_validation(quick=False)
