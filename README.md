# solve-audit

Paired auditing of confidence scores and solver allocation for neural operators.

## Overview

When a scientific surrogate predicts physical fields and a numerical solver can only check a limited fraction of cases, two practical questions arise:

1. **Matched-risk queue exchange**: Two policies with nearly identical aggregate field risk can exchange a large fraction of solver slots and diverge substantially on a downstream physical observable (e.g., boundary discharge).
2. **Cost-aware solver allocation**: When corrections are partial and have unequal runtime, ranking by initial error or equation residual can spend budget on slow-to-repair cases and remove less error than random selection.

This repository provides a minimal, venue-neutral set of reference implementations and a standalone NumPy quickstart demo.

## Structure

```text
solve-audit/
├── src/
│   ├── outlet_exchange_audit.py          # Matched-risk exchange audit & Darcy outlet loss
│   ├── multi_loss_dispatch.py            # Fixed-quota score dispatch across multiple losses
│   ├── phase3d_covariance_projection.py  # All-parameter covariance projection onto observables
│   └── cost_aware_replay.py              # Budgeted, deadline, and streaming verification replay
├── examples/
│   └── quickstart_demo.py                # Self-contained NumPy demo (no GPU or data needed)
├── tests/
│   └── test_quickstart.py                # Unit checks for exchange & gain identities
├── requirements.txt
└── LICENSE
```

## Quick Start

```bash
pip install -r requirements.txt
python3 examples/quickstart_demo.py
python3 -m pytest tests/
```

## Notes

- `examples/quickstart_demo.py` runs out of the box with only `numpy`.
- The scripts in `src/` are concise reference implementations extracted from the full experimental pipeline. Running them end-to-end requires the corresponding trained checkpoints and datasets (and for `outlet_exchange_audit.py`, the Darcy operator/model helpers `cross_basis_data` and `darcy_fno`).

## License

Released under the [MIT License](LICENSE).
