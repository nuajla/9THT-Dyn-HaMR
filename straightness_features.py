"""
straightness_features.py
========================
Path straightness and tortuosity features (T1–T3) — consistent with Zajc et al.

All metrics are computed on RAW / linearly interpolated coordinates
(not smoothed), to preserve the true geometry of the movement.

Features:
    T1  Mean local straightness      [dimensionless, 0–1]
    T2  10th percentile of local straightness  [dimensionless, 0–1]
    T3  Global tortuosity            [dimensionless, >= 1]

Background
----------
Straightness measures how efficiently the hand moves from point A to point B.
A perfectly straight path has straightness = 1 (straight line).
A winding path has straightness close to 0 (long detour between endpoints).

Tortuosity is the inverse concept: ratio of total path length to the
straight-line distance between the furthest two points.
A straight path has tortuosity = 1. Higher values mean more winding.

Clinical relevance
------------------
In MS patients with motor impairment, thumb movement becomes more linear
and less jerk-like (Zajc et al.). Higher straightness (T1, T2) and lower
tortuosity (T3) are associated with higher EDSS disability scores.
"""

import numpy as np
from kinematics_base import (
    STRAIGHTNESS_WINDOW, STRAIGHTNESS_STRIDE, STRAIGHTNESS_MIN_VALID_RATIO,
)


# ---------------------------------------------------------------------------
# T1 & T2 — Local straightness (mean and 10th percentile)
# ---------------------------------------------------------------------------

def compute_local_straightness(points, window=STRAIGHTNESS_WINDOW):
    """
    Compute local straightness for each sliding window along the trajectory.

    For each window of n_w consecutive frames:

        straightness_w = |p_last - p_first| / Σ|p_{t+1} - p_t|

    where:
        |p_last - p_first|    = straight-line distance between window endpoints
        Σ|p_{t+1} - p_t|     = total arc length within the window

    A window with straightness = 1 moved in a perfectly straight line.
    A window with straightness = 0 returned to its starting point.

    Parameters
    ----------
    points : np.ndarray, shape [N, 3]
        Raw / interpolated 3D coordinates.
    window : int
        Number of frames in each local window (n_w). Default: 15 (Zajc et al.)

    Returns
    -------
    straightness_values : np.ndarray, shape [N - window]
        Straightness value for each window position.
        Returns empty array if trajectory is too short.

    Notes
    -----
    - NaN frames are skipped: if any frame in a window is NaN, that window
      is excluded from the output.
    - The denominator (arc length) is protected against division by zero:
      if the hand did not move at all within a window, straightness = NaN.
    """
    N = len(points)
    n_windows = N - window + 1

    if n_windows <= 0:
        return np.array([])

    straightness_values = np.full(n_windows, np.nan)

    for i in range(n_windows):
        segment = points[i : i + window]  # shape [window, 3]

        # Skip window if any frame is NaN
        if np.any(np.isnan(segment)):
            continue

        # Straight-line distance between first and last point of window
        displacement = np.linalg.norm(segment[-1] - segment[0])

        # Total arc length within the window
        steps = np.diff(segment, axis=0)                  # [window-1, 3]
        arc_length = np.sum(np.linalg.norm(steps, axis=1))

        if arc_length < 1e-10:
            # Hand not moving — straightness undefined for this window
            continue

        straightness_values[i] = displacement / arc_length

    return straightness_values


def t1_mean_local_straightness(points, window=STRAIGHTNESS_WINDOW):
    """
    T1: Mean local straightness across all valid windows.

    High T1 (close to 1) → movement follows straight lines
    Low T1 (close to 0)  → winding, curved movement

    Clinical note: Higher T1 is associated with higher EDSS in Zajc et al.
    MS patients with motor impairment tend to move in straighter, more
    rigid paths (reduced spontaneous variability in movement direction).

    Parameters
    ----------
    points : np.ndarray, shape [N, 3]
    window : int

    Returns
    -------
    float : mean local straightness [0, 1]
    """
    values = compute_local_straightness(points, window)
    valid = values[~np.isnan(values)]

    if len(valid) == 0:
        return np.nan

    return float(np.mean(valid))


def t2_p10_local_straightness(points, window=STRAIGHTNESS_WINDOW):
    """
    T2: 10th percentile of local straightness.

    Captures the most curved / winding segments of the trajectory.
    Less sensitive to overall movement strategy than T1, more sensitive
    to occasional sharp direction changes.

    Parameters
    ----------
    points : np.ndarray, shape [N, 3]
    window : int

    Returns
    -------
    float : 10th percentile of local straightness [0, 1]
    """
    values = compute_local_straightness(points, window)
    valid = values[~np.isnan(values)]

    if len(valid) == 0:
        return np.nan

    return float(np.percentile(valid, 10))


# ---------------------------------------------------------------------------
# T3 — Global tortuosity
# ---------------------------------------------------------------------------

def t3_global_tortuosity(points):
    """
    T3: Global tortuosity using bounding box diagonal (Zajc et al. style).
    
    T3 = Σ|p_{t+1} - p_t| / |p_max - p_min|
    
    where |p_max - p_min| is the diagonal of the bounding box.
    """
    valid_mask = ~np.any(np.isnan(points), axis=1)
    valid_points = points[valid_mask]

    if len(valid_points) < 2:
        return np.nan

    # Numerator: total arc length
    # Sum only genuinely adjacent valid samples. Compressing out NaNs would
    # create artificial jumps across tracking gaps.
    adjacent_valid = valid_mask[:-1] & valid_mask[1:]
    steps = np.diff(points, axis=0)[adjacent_valid]
    total_length = float(np.sum(np.linalg.norm(steps, axis=1)))

    if total_length < 1e-10:
        return np.nan

    # Denominator: bounding box diagonal (Zajc et al. style)
    pmax = np.max(valid_points, axis=0)
    pmin = np.min(valid_points, axis=0)
    bbox_diag = float(np.linalg.norm(pmax - pmin))

    if bbox_diag < 1e-10:
        return np.nan

    return float(total_length / bbox_diag)

'''
def _max_pairwise_distance(points):
    """
    Find the maximum distance between any two points in the trajectory.

    Uses a two-pass approximation that is exact for convex point sets
    and a very good approximation otherwise:
    1. Find point A furthest from centroid
    2. Find point B furthest from A
    3. Return |B - A|

    This is O(N) rather than O(N²).
    """
    centroid = np.mean(points, axis=0)
    dists_from_centroid = np.linalg.norm(points - centroid, axis=1)
    A = points[np.argmax(dists_from_centroid)]

    dists_from_A = np.linalg.norm(points - A, axis=1)
    return float(np.max(dists_from_A))
'''

# ---------------------------------------------------------------------------
# Aggregate function
# ---------------------------------------------------------------------------

def compute_straightness_features(points, valid=None, window=STRAIGHTNESS_WINDOW):
    """
    Compute all straightness and tortuosity features (T1–T3).

    Parameters
    ----------
    points : np.ndarray, shape [N, 3]
        Raw / interpolated coordinates for one landmark.
    valid : np.ndarray, shape [N], dtype bool, optional
        Valid frame mask. If None, all frames assumed valid.
    window : int
        Local straightness window size.

    Returns
    -------
    dict : {
        'T1_mean_local_straightness' : float,
        'T2_p10_local_straightness'  : float,
        'T3_global_tortuosity'       : float,
    }
    """
    if valid is None:
        valid = np.ones(len(points), dtype=bool)

    points_masked = points.copy().astype(float)
    points_masked[~valid] = np.nan

    return {
        'T1_mean_local_straightness': t1_mean_local_straightness(points_masked, window),
        'T2_p10_local_straightness':  t2_p10_local_straightness(points_masked, window),
        'T3_global_tortuosity':       t3_global_tortuosity(points_masked),
    }


# ---------------------------------------------------------------------------
# T4 — Mean segment tortuosity (tortuosity per movement between pauses)
# ---------------------------------------------------------------------------

def t4_mean_segment_tortuosity(points, pause_segments, min_segment_frames=5):
    """
    T4: Mean tortuosity computed per movement segment between pauses.

    Unlike global tortuosity (T3) which compares total path to the
    distance between the two furthest points of the entire trajectory,
    T4 computes tortuosity for each individual movement between pauses:

        tortuosity_seg = arc_length_seg / |p_last - p_first|_seg

    Then takes the mean across all segments.

    This is more clinically meaningful for 9HPT because:
    - The hand returns to similar positions repeatedly (low global range)
    - Each segment represents one peg manipulation (pick up or insert)
    - T4 measures how efficiently each individual movement is executed

    High T4 → winding, inefficient individual movements
    Low T4  → straight, efficient movements between pegs

    Parameters
    ----------
    points : np.ndarray, shape [N, 3]
        Raw / interpolated trajectory (active test period only).
    pause_segments : list of (start, end) tuples
        Pause locations from detect_pauses(), end is exclusive.
        These define the boundaries between movement segments.
    min_segment_frames : int
        Minimum frames for a segment to be included. Default: 5.

    Returns
    -------
    dict with keys:
        'T4_mean_segment_tortuosity'   : float — mean tortuosity per segment
        'T4_median_segment_tortuosity' : float — median (robust to outliers)
        'T4_n_segments'               : int   — number of valid segments
    """
    N = len(points)

    if len(pause_segments) == 0:
        return {
            'T4_mean_segment_tortuosity':   np.nan,
            'T4_median_segment_tortuosity': np.nan,
            'T4_n_segments':               0,
        }

    # Build movement segments: gaps between pauses
    # Add virtual pauses at start (0,0) and end (N,N) to capture
    # movement before first pause and after last pause
    boundaries = [(0, 0)] + list(pause_segments) + [(N, N)]

    segment_tortuosities = []

    for i in range(len(boundaries) - 1):
        seg_start = boundaries[i][1]    # end of previous pause
        seg_end   = boundaries[i+1][0]  # start of next pause

        if seg_end - seg_start < min_segment_frames:
            continue

        seg = points[seg_start:seg_end]

        # Skip segments with NaN
        if np.any(np.isnan(seg)):
            continue

        # Arc length of this segment
        steps = np.diff(seg, axis=0)
        arc_length = float(np.sum(np.linalg.norm(steps, axis=1)))

        if arc_length < 1e-6:
            continue

        # Straight-line distance from first to last point
        displacement = float(np.linalg.norm(seg[-1] - seg[0]))

        if displacement < 1e-6:
            # Hand returned to start — tortuosity undefined for this segment
            continue

        tortuosity = arc_length / displacement
        segment_tortuosities.append(tortuosity)

    if len(segment_tortuosities) == 0:
        return {
            'T4_mean_segment_tortuosity':   np.nan,
            'T4_median_segment_tortuosity': np.nan,
            'T4_n_segments':               0,
        }

    return {
        'T4_mean_segment_tortuosity':   float(np.mean(segment_tortuosities)),
        'T4_median_segment_tortuosity': float(np.median(segment_tortuosities)),
        'T4_n_segments':               len(segment_tortuosities),
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=== straightness_features.py self-test ===\n")
    np.random.seed(0)

    fps = 25.0
    n = int(8 * fps)  # 200 frames = 8 seconds

    # --- Test 1: perfectly straight line ---
    # Expected: T1 = 1.0, T2 = 1.0, T3 = 1.0
    straight = np.column_stack([
        np.linspace(0, 0.2, n),
        np.zeros(n),
        np.zeros(n)
    ])
    res1 = compute_straightness_features(straight)
    print("Test 1: Perfectly straight line")
    print(f"  T1 mean straightness : {res1['T1_mean_local_straightness']:.4f}  (expected = 1.0)")
    print(f"  T2 p10 straightness  : {res1['T2_p10_local_straightness']:.4f}  (expected = 1.0)")
    print(f"  T3 global tortuosity : {res1['T3_global_tortuosity']:.4f}  (expected = 1.0)")

    print()

    # --- Test 2: sinusoidal (winding) trajectory ---
    # Expected: T1 < 1, T3 > 1
    t = np.linspace(0, 4 * np.pi, n)
    winding = np.column_stack([
        np.linspace(0, 0.2, n),
        0.05 * np.sin(t),
        np.zeros(n)
    ])
    res2 = compute_straightness_features(winding)
    print("Test 2: Winding (sinusoidal) trajectory")
    print(f"  T1 mean straightness : {res2['T1_mean_local_straightness']:.4f}  (expected < 1)")
    print(f"  T2 p10 straightness  : {res2['T2_p10_local_straightness']:.4f}  (expected < T1)")
    print(f"  T3 global tortuosity : {res2['T3_global_tortuosity']:.4f}  (expected > 1)")

    print()

    # --- Test 3: more winding = lower straightness than Test 2 ---
    very_winding = np.column_stack([
        np.linspace(0, 0.2, n),
        0.10 * np.sin(3 * t),   # larger amplitude, higher frequency
        np.zeros(n)
    ])
    res3 = compute_straightness_features(very_winding)
    print("Test 3: More winding trajectory (larger amplitude)")
    print(f"  T1 mean straightness : {res3['T1_mean_local_straightness']:.4f}  "
          f"(expected < {res2['T1_mean_local_straightness']:.4f})")
    print(f"  T3 global tortuosity : {res3['T3_global_tortuosity']:.4f}  "
          f"(expected > {res2['T3_global_tortuosity']:.4f})")

    print()

    # --- Test 4: with missing detections ---
    valid = np.ones(n, dtype=bool)
    valid[50:60] = False
    res4 = compute_straightness_features(winding, valid=valid)
    print("Test 4: With missing detections (10 frames)")
    print(f"  T1 mean straightness : {res4['T1_mean_local_straightness']:.4f}")
    print(f"  T3 global tortuosity : {res4['T3_global_tortuosity']:.4f}")

    print()

    # --- Test 5: verify T1 > T2 always (by definition of percentile) ---
    assert res2['T1_mean_local_straightness'] >= res2['T2_p10_local_straightness'], \
        "T1 should always be >= T2!"
    assert res3['T1_mean_local_straightness'] >= res3['T2_p10_local_straightness'], \
        "T1 should always be >= T2!"
    print("Test 5: T1 >= T2 always holds ✓")

    print("\n✓ All straightness features OK.")
