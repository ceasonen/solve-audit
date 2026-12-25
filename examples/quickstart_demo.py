"""Self-contained NumPy demo of paired verification auditing.

No GPU, external datasets, or checkpoints are required.
"""
import numpy as np


def gain(initial_loss: np.ndarray, final_loss: np.ndarray) -> float:
    """Fraction of initial total loss removed."""
    return float(np.sum(initial_loss - final_loss) / np.sum(initial_loss))


def select_topk(score: np.ndarray, k: int) -> np.ndarray:
    """Return boolean mask of the k highest-scoring cases (stable tie-breaking)."""
    mask = np.zeros(len(score), dtype=bool)
    order = np.argsort(-score, kind="stable")
    mask[order[:k]] = True
    return mask


def exchange_identity(loss: np.ndarray, mask_a: np.ndarray, mask_b: np.ndarray) -> tuple[float, float, float]:
    """Compare retained mean loss (B minus A) via the exact exchange decomposition.

    Returns (direct_diff, identity_diff, exchanged_slot_fraction).
    """
    keep_a = ~mask_a
    keep_b = ~mask_b
    direct_diff = float(loss[keep_b].mean() - loss[keep_a].mean())
    only_a = mask_a & ~mask_b
    only_b = mask_b & ~mask_a
    assert only_a.sum() == only_b.sum(), "Policies must share the same quota."
    frac = float(only_a.sum() / keep_a.sum())
    identity_diff = frac * float(loss[only_a].mean() - loss[only_b].mean())
    slot_turnover = float(only_a.sum() / mask_a.sum())
    return direct_diff, identity_diff, slot_turnover


def main() -> None:
    rng = np.random.default_rng(42)
    n = 1000
    k = 200  # 20% solver quota

    # 1. Synthetic paired audit: similar field risk, different observable risk.
    field_err = rng.lognormal(mean=-3.5, sigma=0.45, size=n)
    obs_err = 0.5 * field_err + rng.exponential(scale=0.03, size=n)
    score_a = field_err + 0.01 * rng.normal(size=n) + 0.4 * obs_err
    score_b = field_err + 0.01 * rng.normal(size=n)

    mask_a = select_topk(score_a, k)
    mask_b = select_topk(score_b, k)
    direct_f, id_f, turnover = exchange_identity(field_err, mask_a, mask_b)
    direct_q, id_q, _ = exchange_identity(obs_err, mask_a, mask_b)
    print(f"Slot turnover:         {100 * turnover:.2f}%")
    print(f"Field delta (B-A):     {direct_f:.6f}  (identity: {id_f:.6f})")
    print(f"Observable delta (B-A): {direct_q:.6f}  (identity: {id_q:.6f})")

    # 2. Gain under exact replacement (G = 1 - c * R).
    c = (n - k) / n
    r_a = float(field_err[~mask_a].mean() / field_err.mean())
    g_exact = gain(field_err, np.where(mask_a, 0.0, field_err))
    print(f"Exact gain A:          {100 * g_exact:.2f}%  (1 - cR: {100 * (1 - c * r_a):.2f}%)")

    # 3. Partial-solve budget reversal: large initial error != large gain/ms.
    cost_ms = np.where(obs_err > np.quantile(obs_err, 0.75), 30.0, 6.0)
    recoverable = np.where(cost_ms > 20.0, 0.15 * field_err, 0.85 * field_err)
    budget_ms = 1200.0

    for name, score in [
        ("By initial error", field_err),
        ("By gain / time", recoverable / cost_ms),
    ]:
        order = np.argsort(-score, kind="stable")
        spent = 0.0
        final = field_err.copy()
        for idx in order:
            if spent + cost_ms[idx] <= budget_ms:
                spent += cost_ms[idx]
                final[idx] -= recoverable[idx]
        print(f"{name:18s} -> loss removed: {100 * gain(field_err, final):.2f}% (spent {spent:.1f} ms)")


if __name__ == "__main__":
    main()
