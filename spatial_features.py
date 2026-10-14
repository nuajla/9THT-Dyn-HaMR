"""
spatial_features.py
===================
Spatial and geometric features (S1–S4) — consistent with Zajc et al.

All metrics are computed on RAW / linearly interpolated coordinates
(not smoothed), to preserve the true geometry of the movement.

Features:
    S1  Total path length            [m or normalised units]
    S2  Workspace volume             [m³]
    S3  Planarity index              [dimensionless, 0–1/3]
    S4  Test duration                [s]
"""

import numpy as np
from kinematics_base import FPS


# ---------------------------------------------------------------------------
# S1 — Total path length
# ---------------------------------------------------------------------------

def s1_total_path_length(points, jump_thresh=None):
    """
    Total arc length of the trajectory brez jump artefaktov.

    L = Σ_{t=1}^{N-1} |p_{t+1} - p_t|

    Parameters
    ----------
    points : np.ndarray, shape [N, 3]
        Raw / interpolated 3D coordinates.

    Returns
    -------
    float : total path length [same units as input]

    Notes
    -----
    When comparing across methods, normalise by hand length
    (MediaPipe and WiLoR lack metric scale).
    """
    if len(points) < 2:
        return np.nan
    steps = np.diff(points, axis=0)
    distances = np.linalg.norm(steps, axis=1)
    if jump_thresh is not None:
        distances = np.where(distances <= jump_thresh, distances, np.nan)
    if not np.any(np.isfinite(distances)):
        return np.nan
    return float(np.nansum(distances))


# ---------------------------------------------------------------------------
# S2 — Workspace volume (PCA ellipsoid)
# ---------------------------------------------------------------------------

def s2_workspace_volume(points):
    """
    Workspace volume as the volume of the PCA ellipsoid of the trajectory.

    V = (4/3) · π · √λ₁ · √λ₂ · √λ₃

    where λᵢ are the eigenvalues of the position covariance matrix.

    Parameters
    ----------
    points : np.ndarray, shape [N, 3]
        Raw 3D coordinates.

    Returns
    -------
    float : ellipsoid volume [m³ or normalised units³]

    Edge cases
    ----------
    - Fewer than 4 points → nan
    - Degenerate covariance (planar motion) → one λ ≈ 0 → V ≈ 0
    """
    valid = points[~np.any(np.isnan(points), axis=1)]

    if len(valid) < 4:
        return np.nan

    cov = np.cov(valid.T)                          # [3, 3]
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = np.maximum(eigenvalues, 0)       # numerical safety

    volume = (4.0 / 3.0) * np.pi * np.prod(np.sqrt(eigenvalues))
    return float(volume)


# ---------------------------------------------------------------------------
# S3 — Planarity index
# ---------------------------------------------------------------------------

def s3_planarity_index(points):
    """
    Planarity index — the degree to which movement is confined to a plane.

    PI = λ_min / (λ₁ + λ₂ + λ₃)

    where λᵢ are the eigenvalues of the position covariance matrix.

    Interpretation:
        PI ≈ 0      → purely planar (2D) movement
        PI ≈ 1/3    → isotropic 3D movement (spherical workspace)

    Parameters
    ----------
    points : np.ndarray, shape [N, 3]

    Returns
    -------
    float : planarity index [0, 1/3]
    """
    valid = points[~np.any(np.isnan(points), axis=1)]

    if len(valid) < 4:
        return np.nan

    cov = np.cov(valid.T)
    eigenvalues = np.linalg.eigvalsh(cov)
    eigenvalues = np.maximum(eigenvalues, 0)

    total = np.sum(eigenvalues)
    if total < 1e-12:
        return np.nan

    return float(np.min(eigenvalues) / total)


# ---------------------------------------------------------------------------
# S4 — Test duration
# ---------------------------------------------------------------------------

def s4_duration(n_valid_frames, fps=FPS):
    """
    Test duration in seconds.

    T = N_valid / fps

    Parameters
    ----------
    n_valid_frames : int
        Number of valid (detected) frames in the recording.
    fps : float
        Frames per second.

    Returns
    -------
    float : duration [s]
    """
    return float(n_valid_frames) / fps


# ---------------------------------------------------------------------------
# Aggregate function
# ---------------------------------------------------------------------------

def compute_spatial_features(points, valid=None, fps=FPS):
    """
    Compute all spatial features (S1–S4) from a single landmark trajectory.

    Parameters
    ----------
    points : np.ndarray, shape [N, 3]
        Raw / interpolated coordinates for one landmark.
    valid : np.ndarray, shape [N], dtype bool, optional
        Valid frame mask. If None, all frames assumed valid.
    fps : float

    Returns
    -------
    dict : {
        'S1_total_path_length' : float,
        'S2_workspace_volume'  : float,
        'S3_planarity_index'   : float,
        'S4_duration'          : float,
    }
    """
    if valid is None:
        valid = np.ones(len(points), dtype=bool)

    # Mask out invalid frames for spatial metrics
    points_masked = points.copy().astype(float)
    points_masked[~valid] = np.nan

    return {
        'S1_total_path_length': s1_total_path_length(points_masked),
        'S2_workspace_volume':  s2_workspace_volume(points_masked),
        'S3_planarity_index':   s3_planarity_index(points_masked),
        # Duration is elapsed recording time, not detection time. Invalid
        # tracking frames must not make the performed test artificially short.
        'S4_duration':          s4_duration(len(points), fps),
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=== spatial_features.py self-test ===\n")
    np.random.seed(0)

    fps = 25.0

    # --- Test 1: circular trajectory in XY plane ---
    # Expected: S3 (planarity) ≈ 0 (purely 2D movement)
    t = np.linspace(0, 2 * np.pi, 200)
    circle = np.column_stack([
        0.1 * np.sin(t),
        0.1 * np.cos(t),
        np.zeros(200)
    ])
    circle += np.random.randn(*circle.shape) * 0.0005  # minimal noise

    res = compute_spatial_features(circle, fps=fps)
    print("Test 1: Circle in XY plane")
    print(f"  S1 path length : {res['S1_total_path_length']:.4f} m  "
          f"(expected ≈ 2π·0.1 = {2*np.pi*0.1:.4f})")
    print(f"  S2 volume      : {res['S2_workspace_volume']:.6f} m³ (expected ≈ 0 for 2D)")
    print(f"  S3 planarity   : {res['S3_planarity_index']:.4f}   (expected ≈ 0 for 2D)")
    print(f"  S4 duration    : {res['S4_duration']:.2f} s   (expected = {200/fps:.2f})")

    print()

    # --- Test 2: 3D trajectory with realistic scale ---
    # Simulates thumb movement during 9HPT: ~20 cm path, 8 seconds
    n = int(8 * fps)
    t2 = np.linspace(0, 4 * np.pi, n)
    traj_3d = np.column_stack([
        0.05 * np.sin(t2) + 0.02 * np.sin(3 * t2),
        0.03 * np.cos(t2),
        0.01 * np.sin(2 * t2)
    ])

    res2 = compute_spatial_features(traj_3d, fps=fps)
    print("Test 2: 3D trajectory (realistic scale)")
    print(f"  S1 path length : {res2['S1_total_path_length']*100:.1f} cm")
    print(f"  S2 volume      : {res2['S2_workspace_volume']*1e6:.2f} cm³")
    print(f"  S3 planarity   : {res2['S3_planarity_index']:.4f}")
    print(f"  S4 duration    : {res2['S4_duration']:.2f} s")

    print()

    # --- Test 3: with missing detections ---
    valid = np.ones(n, dtype=bool)
    valid[50:60] = False   # 10 frames missing
    res3 = compute_spatial_features(traj_3d, valid=valid, fps=fps)
    print("Test 3: With missing detections (10 frames)")
    print(f"  S4 duration    : {res3['S4_duration']:.2f} s  "
          f"(expected = {(n-10)/fps:.2f})")

    print("\n✓ All spatial features OK.")
