"""
stability_features.py
=====================
Movement stability and variability features (R1–R2) — consistent with Zajc et al.

All metrics are computed on SMOOTHED trajectories.

Features:
    R1  Speed entropy               [nats, >= 0]
    R2  Directional variability     [dimensionless, 0–1]

Background
----------
R1 (speed entropy) measures how unpredictable / irregular the speed
distribution is over the course of the test. A movement with constant
speed has low entropy. A movement with highly variable, unpredictable
speed has high entropy.

R2 (directional variability) measures how much the direction of movement
changes over time. A hand moving consistently in one direction has low
directional variability (R2 ≈ 0). A hand that frequently changes direction
has high directional variability (R2 ≈ 1).

Clinical relevance
------------------
Both features capture different aspects of motor control stability.
In MS, disrupted corticospinal pathways lead to less consistent and
less predictable movement patterns, which may manifest as altered
entropy and directional variability profiles.
"""

import numpy as np
from kinematics_base import FPS, ENTROPY_BINS, compute_derivatives


# ---------------------------------------------------------------------------
# R1 — Speed entropy
# ---------------------------------------------------------------------------

def r1_speed_entropy(smoothed_points, fps=FPS, n_bins=ENTROPY_BINS):
    """
    R1: Shannon entropy of the speed distribution.

    The speed signal is discretised into B equally-spaced bins.
    Entropy is computed from the resulting probability distribution:

        R1 = -Σ_{b=1}^{B} p_b · ln(p_b)

    where p_b is the proportion of frames falling in bin b.
    Bins with p_b = 0 are skipped (0 · ln(0) := 0).

    High R1 → speed is spread across many bins (unpredictable, variable)
    Low R1  → speed is concentrated in few bins (consistent, regular)

    Maximum possible entropy = ln(B) ≈ 3.0 for B=20 bins.
    Minimum entropy = 0 (all frames at exactly the same speed).

    Parameters
    ----------
    smoothed_points : np.ndarray, shape [N, 3]
        Smoothed 3D coordinates.
    fps : float
        Frames per second.
    n_bins : int
        Number of histogram bins (B). Default: 20 (consistent with Zajc et al.)

    Returns
    -------
    float : speed entropy [nats]

    Notes
    -----
    - Only valid (non-NaN) speed frames are included.
    - Bin edges span [0, max_speed] where max_speed is the 99th percentile
      of the speed distribution (robust against outlier frames).
    """
    derivs = compute_derivatives(smoothed_points, fps)
    speed = derivs['velocity_mag']

    valid_speed = speed[~np.isnan(speed)]

    if len(valid_speed) < n_bins:
        return np.nan

    # Use 99th percentile as upper bin edge to avoid outlier-driven sparse bins
    max_speed = float(np.percentile(valid_speed, 99))
    if max_speed < 1e-10:
        return np.nan

    # Clip speeds above 99th percentile into the last bin
    clipped = np.clip(valid_speed, 0, max_speed)

    # Histogram → probability distribution
    counts, _ = np.histogram(clipped, bins=n_bins, range=(0, max_speed))
    total = counts.sum()
    if total == 0:
        return np.nan

    probs = counts / total

    # Shannon entropy (natural log, skip zero bins)
    entropy = -np.sum(probs[probs > 0] * np.log(probs[probs > 0]))
    return float(entropy)


# ---------------------------------------------------------------------------
# R2 — Directional variability
# ---------------------------------------------------------------------------

def r2_directional_variability(smoothed_points, fps=FPS):
    """
    R2: Directional variability — dispersion of movement direction over time.

    At each frame, compute the unit direction vector of movement:

        d_t = (p_t - p_{t-1}) / |p_t - p_{t-1}|

    Then compute the mean resultant vector length:

        R = |(1/N) · Σ d_t|

    R = 1 → all frames move in exactly the same direction (no variability)
    R = 0 → directions are uniformly distributed (maximum variability)

    Directional variability is then:

        R2 = 1 - R

    R2 = 0 → consistent direction (straight-line movement)
    R2 = 1 → maximally variable direction (random walk)

    Parameters
    ----------
    smoothed_points : np.ndarray, shape [N, 3]
        Smoothed 3D coordinates.
    fps : float
        Frames per second (not used directly but kept for API consistency).

    Returns
    -------
    float : directional variability [0, 1]

    Notes
    -----
    - Frames where the hand is stationary (|p_t - p_{t-1}| < 1e-10) are
      excluded — they have no meaningful direction.
    - NaN frames are excluded.
    """
    # Use raw differences (direction vectors), not smoothed derivatives
    # to capture the actual step-by-step direction
    valid_mask = ~np.any(np.isnan(smoothed_points), axis=1)
    if valid_mask.sum() < 2:
        return np.nan

    # Use only adjacent valid frames; never bridge a tracking gap.
    adjacent_valid = valid_mask[:-1] & valid_mask[1:]
    steps = np.diff(smoothed_points, axis=0)[adjacent_valid]
    magnitudes = np.linalg.norm(steps, axis=1)     # [N-1]

    # Exclude stationary frames (no movement → no direction)
    moving = magnitudes > 1e-10
    if moving.sum() < 2:
        return np.nan

    # Unit direction vectors
    unit_dirs = steps[moving] / magnitudes[moving, np.newaxis]  # [M, 3]

    # Mean resultant vector
    mean_dir = np.mean(unit_dirs, axis=0)          # [3]
    R = float(np.linalg.norm(mean_dir))            # scalar in [0, 1]

    return float(1.0 - R)


# ---------------------------------------------------------------------------
# Aggregate function
# ---------------------------------------------------------------------------

def compute_stability_features(smoothed_points, fps=FPS, n_bins=ENTROPY_BINS):
    """
    Compute all stability features (R1–R2).

    Parameters
    ----------
    smoothed_points : np.ndarray, shape [N, 3]
        Smoothed coordinates for one landmark.
    fps : float
    n_bins : int

    Returns
    -------
    dict : {
        'R1_speed_entropy'          : float,
        'R2_directional_variability': float,
    }
    """
    return {
        'R1_speed_entropy':           r1_speed_entropy(smoothed_points, fps, n_bins),
        'R2_directional_variability': r2_directional_variability(smoothed_points, fps),
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=== stability_features.py self-test ===\n")
    np.random.seed(0)

    fps = 25.0
    n = 300
    t = np.linspace(0, 6 * np.pi, n)

    # --- Test 1: constant speed in one direction ---
    # Expected: R1 (entropy) LOW, R2 (dir. variability) LOW
    straight = np.column_stack([
        np.linspace(0, 0.3, n),
        np.zeros(n),
        np.zeros(n)
    ])
    res1 = compute_stability_features(straight, fps)
    print("Test 1: Constant speed, straight line")
    print(f"  R1 speed entropy          : {res1['R1_speed_entropy']:.4f}  (expected LOW)")
    print(f"  R2 directional variability: {res1['R2_directional_variability']:.4f}  (expected ≈ 0)")

    print()

    # --- Test 2: circular motion (constant speed, changing direction) ---
    # Expected: R1 LOW (constant speed), R2 HIGH (direction always changing)
    circle = np.column_stack([
        0.1 * np.sin(t),
        0.1 * np.cos(t),
        np.zeros(n)
    ])
    res2 = compute_stability_features(circle, fps)
    print("Test 2: Circular motion (constant speed, changing direction)")
    print(f"  R1 speed entropy          : {res2['R1_speed_entropy']:.4f}  (expected LOW)")
    print(f"  R2 directional variability: {res2['R2_directional_variability']:.4f}  (expected HIGH, ≈ 1)")

    print()

    # --- Test 3: variable speed, straight line ---
    # Expected: R1 HIGH (variable speed), R2 LOW (same direction)
    variable_speed = np.column_stack([
        np.cumsum(np.abs(np.sin(t)) * 0.003),
        np.zeros(n),
        np.zeros(n)
    ])
    res3 = compute_stability_features(variable_speed, fps)
    print("Test 3: Variable speed, straight line")
    print(f"  R1 speed entropy          : {res3['R1_speed_entropy']:.4f}  "
          f"(expected > {res1['R1_speed_entropy']:.4f})")
    print(f"  R2 directional variability: {res3['R2_directional_variability']:.4f}  (expected LOW)")

    print()

    # --- Test 4: verify orderings ---
    # R1: variable speed > constant speed
    assert res3['R1_speed_entropy'] > res1['R1_speed_entropy'], \
        "Variable speed should have higher entropy than constant speed!"
    print("Test 4: R1 ordering — variable speed > constant speed ✓")

    # R2: circular > straight
    assert res2['R2_directional_variability'] > res1['R2_directional_variability'], \
        "Circular motion should have higher directional variability than straight!"
    print("         R2 ordering — circular > straight ✓")

    print()

    # --- Test 5: realistic 9HPT-like trajectory ---
    # Simulate thumb picking up pegs: moves between 9 positions,
    # pauses briefly at each, direction changes at each peg
    positions_x = np.repeat([0.0, 0.02, 0.04, 0.06, 0.08,
                              0.06, 0.04, 0.02, 0.00], n // 9)
    positions_y = np.repeat([0.0, 0.01, 0.0, 0.01, 0.0,
                              -0.01, 0.0, -0.01, 0.0], n // 9)
    n2 = len(positions_x)
    nhpt_traj = np.column_stack([positions_x, positions_y, np.zeros(n2)])
    nhpt_traj += np.random.randn(n2, 3) * 0.001
    res5 = compute_stability_features(nhpt_traj, fps)
    print("Test 5: Realistic 9HPT-like trajectory")
    print(f"  R1 speed entropy          : {res5['R1_speed_entropy']:.4f}")
    print(f"  R2 directional variability: {res5['R2_directional_variability']:.4f}")

    print("\n✓ All stability features OK.")
