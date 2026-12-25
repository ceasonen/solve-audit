"""Unit checks for paired exchange and gain identities."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from quickstart_demo import exchange_identity, gain, select_topk


def test_exchange_identity_exact() -> None:
    rng = np.random.default_rng(7)
    loss = rng.uniform(0.1, 2.0, size=200)
    mask_a = select_topk(rng.normal(size=200), 40)
    mask_b = select_topk(rng.normal(size=200), 40)
    direct, identity, turnover = exchange_identity(loss, mask_a, mask_b)
    assert np.isclose(direct, identity, atol=1e-12)
    assert 0.0 <= turnover <= 1.0


def test_exact_replacement_gain_identity() -> None:
    rng = np.random.default_rng(13)
    err = rng.exponential(size=500)
    mask = select_topk(err, 100)
    c = (len(err) - mask.sum()) / len(err)
    r = err[~mask].mean() / err.mean()
    g = gain(err, np.where(mask, 0.0, err))
    assert np.isclose(g, 1.0 - c * r, atol=1e-12)
