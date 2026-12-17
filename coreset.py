"""Coverage-controlled k-Center selection with group-balanced transition features.

The selection budget is determined by the maximum FULL-BUFFER coverage
error, not by the mean pairwise cosine distance. No candidate subsampling
is performed.
"""
import time

import numpy as np


def build_features(buffer, state_weight=1.0, action_weight=1.0,
                   reward_weight=1.0, action_scale=1.0):
    """Scheme A: state z-score, action range scaling, reward min-max.

    Group dimension normalization prevents high-dimensional states from
    dominating the geometry solely due to their number of coordinates.
    All statistics use populated buffer entries only.
    """
    n = buffer.size
    if n == 0:
        return np.empty((0, buffer.state.shape[1] + buffer.action.shape[1] + 1),
                        dtype=np.float32)
    state = np.asarray(buffer.state[:n], dtype=np.float32)
    action = np.asarray(buffer.action[:n], dtype=np.float32)
    reward = np.asarray(buffer.reward[:n], dtype=np.float32)

    state_mean = state.mean(axis=0, keepdims=True)
    state_std = state.std(axis=0, keepdims=True)
    state_std = np.where(state_std > 1e-6, state_std, 1.0)
    state_z = np.clip((state - state_mean) / state_std, -10.0, 10.0)

    action_scale = max(float(action_scale), 1e-8)
    action_z = np.clip(action / action_scale, -1.0, 1.0)

    r_min, r_max = reward.min(), reward.max()
    reward_z = (reward - r_min) / max(float(r_max - r_min), 1e-8)
    # Center all groups around zero before directional distance comparison.
    reward_z = 2.0 * reward_z - 1.0

    ds, da = state.shape[1], action.shape[1]
    features = np.concatenate([
        (state_weight / np.sqrt(max(ds, 1))) * state_z,
        (action_weight / np.sqrt(max(da, 1))) * action_z,
        reward_weight * reward_z,
    ], axis=1).astype(np.float32)
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    features /= np.maximum(norms, 1e-8)
    return features


def k_center_coverage(X, min_size, max_size, threshold):
    """Exact full-set farthest-first k-Center with coverage-based early stopping.

    A single length-N nearest-distance array is maintained: no N-by-N distance
    matrix is formed and no data point is discarded before selection.
    Features are unit-normalized, and Euclidean (chordal) distance is used.
    """
    n = X.shape[0]
    if n == 0:
        return np.empty(0, dtype=np.int64), float('nan')
    lo = min(max(1, int(min_size)), n)
    hi = min(max(lo, int(max_size)), n)
    if not np.isfinite(threshold) or not 0 <= threshold <= 2:
        raise ValueError('coverage_threshold must be in [0, 2] for unit vectors')

    # ||x-c||^2 = ||x||^2 + ||c||^2 - 2 x·c.  Only O(N) extra
    # memory is needed for the stored nearest distances and dot products.
    X = np.ascontiguousarray(X, dtype=np.float32)
    norms_sq = np.einsum('ij,ij->i', X, X)
    nearest_sq = np.full(n, np.inf, dtype=np.float32)
    selected = np.zeros(n, dtype=bool)
    output = np.empty(hi, dtype=np.int64)
    current = int(np.random.randint(n))
    radius = float('inf')

    for k in range(hi):
        output[k] = current
        selected[current] = True
        dot_products = X @ X[current]
        new_dist_sq = norms_sq + norms_sq[current] - 2.0 * dot_products
        np.maximum(new_dist_sq, 0.0, out=new_dist_sq)
        np.minimum(nearest_sq, new_dist_sq, out=nearest_sq)
        nearest_sq[selected] = 0.0
        radius = float(np.sqrt(nearest_sq.max()))

        if k + 1 >= lo and radius <= threshold:
            return output[:k + 1].copy(), radius
        if k + 1 == hi:
            break
        # A selected center is not eligible for selection again, including
        # the zero-distance / duplicate-feature case.
        nearest_sq[selected] = -1.0
        current = int(nearest_sq.argmax())
        nearest_sq[selected] = 0.0

    return output.copy(), radius


def KC_selector(buffer, min_samples=500, max_samples=5000,
                coverage_threshold=1.0, state_weight=1.0,
                action_weight=1.0, reward_weight=1.0, action_scale=1.0,
                timings=None):
    """Return (global buffer indices, full-buffer coverage radius, buffer size).

    timings：可选 dict，传入时写入 feature_seconds / kcenter_seconds。
    只做计时，不改变计算过程、返回值和随机数消耗。
    """
    t0 = time.perf_counter()
    features = build_features(buffer, state_weight, action_weight,
                              reward_weight, action_scale)
    t1 = time.perf_counter()
    if timings is not None:
        timings["feature_seconds"] = t1 - t0
        timings["kcenter_seconds"] = 0.0
    n = len(features)
    if n == 0:
        return np.empty(0, dtype=np.int64), float('nan'), 0
    chosen, radius = k_center_coverage(features, min_samples,
                                       max_samples, coverage_threshold)
    if timings is not None:
        timings["kcenter_seconds"] = time.perf_counter() - t1
    return chosen, radius, n
