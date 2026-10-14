"""
coordination_features.py
========================
Thumb-index finger coordination features (K1–K3) — consistent with Zajc et al.

K1 and K2 are computed on RAW / interpolated coordinates.
K3 is computed on SMOOTHED trajectories (velocity requires smoothing).

Features:
    K1  Mean thumb-index distance        [m or normalised units]
    K2  CV of thumb-index distance       [dimensionless]
    K3  Pearson correlation of speeds    [dimensionless, -1 to 1]

Background
----------
During the 9HPT, the thumb and index finger work together to grasp and
place pegs. The distance between them reflects grip aperture — how wide
the fingers open and close during peg manipulation.

K1 (mean distance) reflects the typical grip aperture used.
K2 (CV of distance) reflects how consistently the grip aperture is
    modulated — healthy subjects show regular opening/closing cycles.
K3 (speed correlation) measures how synchronised the two fingers are —
    healthy coordination produces high positive correlation (both fingers
    accelerate and decelerate together).

Clinical relevance
------------------
Disrupted fine motor coordination in MS may manifest as:
- Altered mean grip aperture (K1)
- More variable / less consistent aperture modulation (K2)
- Reduced speed synchronisation between fingers (K3)
"""

import numpy as np
from scipy.stats import pearsonr
from kinematics_base import FPS, compute_derivatives


# ---------------------------------------------------------------------------
# K1 — Mean thumb-index distance
# ---------------------------------------------------------------------------

def k1_mean_distance(thumb_points, index_points, hand_length=None):
    """
    K1: Mean Euclidean distance between thumb tip and index fingertip.

    K1 = mean(|thumb_t - index_t|)  for all valid frames t
    (divided by hand_length when provided, see Notes).

    Parameters
    ----------
    thumb_points : np.ndarray, shape [N, 3]
        Raw / interpolated 3D coordinates of the thumb tip (landmark 4).
    index_points : np.ndarray, shape [N, 3]
        Raw / interpolated 3D coordinates of the index fingertip (landmark 8).
    hand_length : float or None
        Hand length [m] for normalisation. If None, K1 is returned in raw
        metres (not comparable across methods -- see Notes).

    Returns
    -------
    float : mean distance [m, or normalised units if hand_length given]

    Notes
    -----
    Frames where either landmark is NaN are excluded.
    K1 is scale-dependent (MediaPipe and WiLoR do not share metric scale
    with stereo), so it must be normalised by hand length to be comparable
    across methods -- same normalisation as GK1 in
    grasp_kinematics_features.py.
    """
    distances = _compute_distances(thumb_points, index_points)
    valid = distances[~np.isnan(distances)]

    if len(valid) == 0:
        return np.nan

    mean_dist = float(np.mean(valid))

    if hand_length is not None and hand_length > 1e-6:
        return mean_dist / hand_length
    return mean_dist


# ---------------------------------------------------------------------------
# K2 — CV of thumb-index distance
# ---------------------------------------------------------------------------

def k2_distance_cv(thumb_points, index_points):
    """
    K2: Coefficient of variation of thumb-index distance.

    K2 = σ(distance) / mean(distance)

    High K2 → highly variable grip aperture (inconsistent grasping)
    Low K2  → consistent grip aperture throughout the test

    Parameters
    ----------
    thumb_points : np.ndarray, shape [N, 3]
    index_points : np.ndarray, shape [N, 3]

    Returns
    -------
    float : CV of distance [dimensionless]

    Notes
    -----
    K2 is scale-independent (ratio of std to mean), so it is directly
    comparable across methods even without normalisation.
    """
    distances = _compute_distances(thumb_points, index_points)
    valid = distances[~np.isnan(distances)]

    if len(valid) == 0:
        return np.nan

    mean_dist = np.mean(valid)
    if mean_dist < 1e-10:
        return np.nan

    return float(np.std(valid) / mean_dist)


# ---------------------------------------------------------------------------
# K3 — Pearson correlation of speeds
# ---------------------------------------------------------------------------

def k3_speed_correlation(thumb_smoothed, index_smoothed, fps=FPS):
    """
    K3: Pearson correlation between thumb and index finger speeds.

    Measures how synchronised the speed profiles of the two fingers are.

    K3 ≈ +1 → fingers accelerate and decelerate together (good coordination)
    K3 ≈  0 → finger speeds are independent
    K3 ≈ -1 → fingers move in opposite speed patterns (rare, pathological)

    Parameters
    ----------
    thumb_smoothed : np.ndarray, shape [N, 3]
        Smoothed coordinates of thumb tip.
    index_smoothed : np.ndarray, shape [N, 3]
        Smoothed coordinates of index fingertip.
    fps : float
        Frames per second.

    Returns
    -------
    float : Pearson r [-1, 1]

    Notes
    -----
    - Only frames where both speeds are valid (non-NaN) are used.
    - Returns NaN if fewer than 10 valid frames are available.
    - Pearson r is dimensionless and scale-independent — directly
      comparable across methods.
    """
    thumb_speed  = compute_derivatives(thumb_smoothed,  fps)['velocity_mag']
    index_speed  = compute_derivatives(index_smoothed,  fps)['velocity_mag']

    # Only frames valid for both
    valid = ~np.isnan(thumb_speed) & ~np.isnan(index_speed)

    if valid.sum() < 10:
        return np.nan

    if (np.std(thumb_speed[valid]) < 1e-12
            or np.std(index_speed[valid]) < 1e-12):
        return np.nan

    r, _ = pearsonr(thumb_speed[valid], index_speed[valid])
    return float(r)


# ---------------------------------------------------------------------------
# Helper: compute frame-wise distances
# ---------------------------------------------------------------------------

def _compute_distances(thumb_points, index_points):
    """
    Compute Euclidean distance between thumb and index at each frame.
    Returns NaN for frames where either landmark is NaN.
    """
    if len(thumb_points) != len(index_points):
        raise ValueError(
            f"thumb and index trajectories must have the same length, "
            f"got {len(thumb_points)} and {len(index_points)}"
        )

    diff = thumb_points - index_points          # [N, 3]
    distances = np.linalg.norm(diff, axis=1)   # [N]

    # Propagate NaN from either input
    nan_mask = (np.any(np.isnan(thumb_points), axis=1) |
                np.any(np.isnan(index_points), axis=1))
    distances[nan_mask] = np.nan

    return distances


# ---------------------------------------------------------------------------
# Aggregate function
# ---------------------------------------------------------------------------

def compute_coordination_features(thumb_raw, index_raw,
                                   thumb_smoothed, index_smoothed,
                                   fps=FPS, hand_length=None):
    """
    Compute all coordination features (K1–K3).

    Parameters
    ----------
    thumb_raw : np.ndarray, shape [N, 3]
        Raw / interpolated coordinates of thumb tip (for K1, K2).
    index_raw : np.ndarray, shape [N, 3]
        Raw / interpolated coordinates of index fingertip (for K1, K2).
    thumb_smoothed : np.ndarray, shape [N, 3]
        Smoothed coordinates of thumb tip (for K3).
    index_smoothed : np.ndarray, shape [N, 3]
        Smoothed coordinates of index fingertip (for K3).
    fps : float
    hand_length : float or None
        Hand length [m] used to normalise K1 (see k1_mean_distance). Same
        parameter and convention as grasp_kinematics_features.py's GK1, so
        K1 and GK1 stay on the same (normalised) scale.

    Returns
    -------
    dict : {
        'K1_mean_distance'     : float,
        'K2_distance_cv'       : float,
        'K3_speed_correlation' : float,
        '_normalized'          : bool,
        '_hand_length_m'       : float or None,
    }
    """
    normalized = hand_length is not None and hand_length > 1e-6
    return {
        'K1_mean_distance':     k1_mean_distance(thumb_raw, index_raw,
                                                  hand_length),
        'K2_distance_cv':       k2_distance_cv(thumb_raw, index_raw),
        'K3_speed_correlation': k3_speed_correlation(thumb_smoothed,
                                                      index_smoothed, fps),
        '_normalized':          normalized,
        '_hand_length_m':       hand_length,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=== coordination_features.py self-test ===\n")
    np.random.seed(0)

    fps = 25.0
    n = 300
    t = np.linspace(0, 6 * np.pi, n)

    # --- Test 1: perfectly synchronised fingers, constant aperture ---
    # Both fingers move together at the same speed
    # Expected: K2 (CV) LOW, K3 (correlation) HIGH ≈ 1
    base = np.column_stack([0.1 * np.sin(t), 0.1 * np.cos(t), np.zeros(n)])
    thumb1 = base.copy()
    index1 = base + np.array([0.02, 0.0, 0.0])  # fixed offset = constant aperture

    from kinematics_base import smooth_trajectory
    res1 = compute_coordination_features(
        thumb1, index1,
        smooth_trajectory(thumb1), smooth_trajectory(index1),
        fps
    )
    print("Test 1: Synchronised fingers, constant aperture")
    print(f"  K1 mean distance     : {res1['K1_mean_distance']*100:.2f} cm  (expected ≈ 2 cm)")
    print(f"  K2 distance CV       : {res1['K2_distance_cv']:.4f}  (expected ≈ 0)")
    print(f"  K3 speed correlation : {res1['K3_speed_correlation']:.4f}  (expected ≈ 1)")
    print(f"  Normalizirano        : {res1['_normalized']}  (expected False, hand_length ni podan)")

    print()

    # --- Test 1b: isto, a z normalizacijo na dolžino dlani (10 cm) ---
    res1b = compute_coordination_features(
        thumb1, index1,
        smooth_trajectory(thumb1), smooth_trajectory(index1),
        fps, hand_length=0.10
    )
    print("Test 1b: Enako, normalizirano na dolžino dlani = 10 cm")
    print(f"  K1 mean distance     : {res1b['K1_mean_distance']:.4f}  (expected ≈ 0.2, tj. 2cm/10cm)")
    print(f"  Normalizirano        : {res1b['_normalized']}  (expected True)")
    assert res1b['_normalized'] is True
    assert abs(res1b['K1_mean_distance'] - res1['K1_mean_distance'] / 0.10) < 1e-9, \
        "Normaliziran K1 mora biti enak surovemu K1 / hand_length!"
    print("  Normalizacija K1 ✓")

    print()

    # --- Test 2: fingers alternating — one fast when other slow ---
    # Expected: K3 (correlation) NEGATIVE or LOW
    thumb2 = np.column_stack([0.1 * np.sin(t), np.zeros(n), np.zeros(n)])
    index2 = np.column_stack([0.1 * np.sin(t + np.pi),  # antiphase
                               np.zeros(n), np.zeros(n)])
    res2 = compute_coordination_features(
        thumb2, index2,
        smooth_trajectory(thumb2), smooth_trajectory(index2),
        fps
    )
    print("Test 2: Anti-phase finger movement (opposite speeds)")
    print(f"  K3 speed correlation : {res2['K3_speed_correlation']:.4f}  (expected < 0)")

    print()

    # --- Test 3: variable aperture (grip opening and closing) ---
    # Simulate grasping: aperture oscillates between 1–3 cm
    thumb3 = np.column_stack([
        0.1 * np.sin(t),
        0.01 * np.sin(2 * t),   # thumb moves up/down
        np.zeros(n)
    ])
    index3 = np.column_stack([
        0.1 * np.sin(t),
        -0.01 * np.sin(2 * t),  # index moves opposite → aperture changes
        np.zeros(n)
    ])
    res3 = compute_coordination_features(
        thumb3, index3,
        smooth_trajectory(thumb3), smooth_trajectory(index3),
        fps
    )
    print("Test 3: Variable aperture (grip opening and closing)")
    print(f"  K1 mean distance     : {res3['K1_mean_distance']*100:.2f} cm")
    print(f"  K2 distance CV       : {res3['K2_distance_cv']:.4f}  "
          f"(expected > {res1['K2_distance_cv']:.4f})")

    print()

    # --- Test 4: with missing detections ---
    thumb4 = thumb1.copy()
    index4 = index1.copy()
    thumb4[50:55] = np.nan   # 5 missing frames
    res4 = compute_coordination_features(
        thumb4, index4,
        smooth_trajectory(thumb4), smooth_trajectory(index4),
        fps
    )
    print("Test 4: With missing detections (5 NaN frames)")
    print(f"  K1 mean distance     : {res4['K1_mean_distance']*100:.2f} cm  (should be close to Test 1)")
    print(f"  K3 speed correlation : {res4['K3_speed_correlation']:.4f}")

    print()

    # --- Test 5: verify orderings ---
    assert res1['K3_speed_correlation'] > res2['K3_speed_correlation'], \
        "Synchronised fingers should have higher K3 than anti-phase!"
    print("Test 5: K3 ordering — synchronised > anti-phase ✓")

    assert res3['K2_distance_cv'] > res1['K2_distance_cv'], \
        "Variable aperture should have higher K2 than constant aperture!"
    print("         K2 ordering — variable > constant aperture ✓")

    print("\n✓ All coordination features OK.")
