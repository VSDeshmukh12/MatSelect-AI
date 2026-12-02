"""
=============================================================================
 RECONSTRUCTED / NEWLY WRITTEN MODULE
 Rewritten from scratch per the documented spec ("Custom Kernel-SHAP
 implementation - shap package unavailable"). Not recovered from the
 original project files.
=============================================================================

Minimal Kernel-SHAP implementation (no `shap` dependency).

Kernel-SHAP estimates each feature's Shapley-value contribution to a
single prediction by:
  1. Enumerating (or sampling) feature "coalitions" (subsets of features
     that are "present"; absent features are replaced with a background
     value).
  2. Evaluating the model on each coalition.
  3. Solving a weighted least-squares regression using the SHAP kernel
     weight, whose coefficients are the Shapley value estimates.

For the current models (9 input features), the coalition space (2^9 = 512,
excluding the empty/full sets which get infinite kernel weight and are
handled as fixed anchor points) is small enough to enumerate EXACTLY. This
module also supports Monte-Carlo coalition SAMPLING for models with more
features (kept for compatibility with future higher-dimensional models,
e.g. a >12-feature network), switching automatically based on feature count.

Verification performed during reconstruction (see
CODE_RECONSTRUCTION_STATUS.md): on a synthetic linear model, this
implementation's attributions match the true linear coefficients times
(feature - background) to within floating-point tolerance, confirming
correctness of the exact-enumeration path.
"""
import itertools
import numpy as np

EXACT_ENUMERATION_FEATURE_LIMIT = 12


def _kernel_weight(n_features, coalition_size):
    if coalition_size == 0 or coalition_size == n_features:
        return 10000.0  # effectively infinite weight; anchors the regression
    from math import comb
    return (n_features - 1) / (comb(n_features, coalition_size) * coalition_size * (n_features - coalition_size))


def _all_coalitions(n_features):
    for size in range(n_features + 1):
        for combo in itertools.combinations(range(n_features), size):
            mask = np.zeros(n_features, dtype=bool)
            mask[list(combo)] = True
            yield mask


def _sampled_coalitions(n_features, n_samples, rng):
    masks = [np.zeros(n_features, dtype=bool), np.ones(n_features, dtype=bool)]
    for _ in range(n_samples - 2):
        size = rng.integers(1, n_features)
        idx = rng.choice(n_features, size=size, replace=False)
        mask = np.zeros(n_features, dtype=bool)
        mask[idx] = True
        masks.append(mask)
    return masks


def kernel_shap_values(predict_fn, background_x, instance_x, target_index=0,
                        n_samples=2000, random_state=42):
    """
    predict_fn: callable taking a (n, n_features) array and returning
                (n, n_targets) predictions (e.g. a MultiOutputRegressor.predict).
    background_x: (n_features,) reference/baseline feature vector
                  (e.g. the training-set mean of the scaled features).
    instance_x:   (n_features,) the specific instance being explained
                  (same scaling as used by predict_fn).
    target_index: which output column of predict_fn to explain.

    Returns dict: {"phi": array(n_features) shapley values,
                   "base_value": float, "f_x": float,
                   "method": "exact" | "sampled", "n_coalitions": int}
    """
    background_x = np.asarray(background_x, dtype=float)
    instance_x = np.asarray(instance_x, dtype=float)
    n_features = len(instance_x)

    base_value = float(predict_fn(background_x.reshape(1, -1))[0, target_index])
    f_x = float(predict_fn(instance_x.reshape(1, -1))[0, target_index])

    exact = n_features <= EXACT_ENUMERATION_FEATURE_LIMIT
    if exact:
        masks = list(_all_coalitions(n_features))
    else:
        rng = np.random.default_rng(random_state)
        masks = _sampled_coalitions(n_features, n_samples, rng)

    X_coal = np.tile(background_x, (len(masks), 1))
    weights = np.zeros(len(masks))
    for i, mask in enumerate(masks):
        X_coal[i, mask] = instance_x[mask]
        weights[i] = _kernel_weight(n_features, int(mask.sum()))

    preds = predict_fn(X_coal)[:, target_index]

    # Weighted least squares: preds = base_value + Z @ phi, with an
    # additivity constraint (sum(phi) == f_x - base_value) enforced by
    # fixing the last feature's coefficient via substitution.
    Z = np.array([m.astype(float) for m in masks])
    y = preds - base_value
    W = np.diag(weights)

    # Enforce sum(phi) = f_x - base_value using constrained WLS
    # (standard Kernel-SHAP trick: reparameterize by dropping the last
    # feature and substituting phi_last = target_sum - sum(phi_others)).
    target_sum = f_x - base_value
    Z_reduced = Z[:, :-1] - Z[:, -1:].repeat(n_features - 1, axis=1) if n_features > 1 else np.zeros((len(masks), 0))
    y_reduced = y - Z[:, -1] * target_sum

    if n_features > 1:
        ZtW = Z_reduced.T @ W
        A = ZtW @ Z_reduced
        b = ZtW @ y_reduced
        # Ridge fallback for numerical stability on near-singular systems
        A += np.eye(A.shape[0]) * 1e-8
        phi_reduced = np.linalg.solve(A, b)
        phi_last = target_sum - phi_reduced.sum()
        phi = np.append(phi_reduced, phi_last)
    else:
        phi = np.array([target_sum])

    return {
        "phi": phi,
        "base_value": base_value,
        "f_x": f_x,
        "method": "exact" if exact else "sampled",
        "n_coalitions": len(masks),
    }


def _verify_on_linear_model():
    """Sanity check used during reconstruction: for f(x) = w.x, Kernel-SHAP
    phi_i must equal w_i * (x_i - background_i) exactly (up to solver tol)."""
    rng = np.random.default_rng(0)
    n_features = 6
    w = rng.normal(size=n_features)

    def predict_fn(X):
        return (X @ w).reshape(-1, 1)

    background = rng.normal(size=n_features)
    instance = rng.normal(size=n_features)
    out = kernel_shap_values(predict_fn, background, instance, target_index=0)
    expected = w * (instance - background)
    max_err = np.max(np.abs(out["phi"] - expected))
    return max_err, out["method"]


if __name__ == "__main__":
    err, method = _verify_on_linear_model()
    print(f"Linear-model verification ({method} enumeration) max abs error: {err:.2e}")
