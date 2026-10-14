"""
kinematics_base.py
==================
Shared utility functions for computing hand kinematic features during 9HPT.

Assumptions:
- Trajectories have shape [N_frames, 3]
- Units: metres (Dyn-HaMR, stereo) or normalised (MediaPipe, WiLoR)
- FPS: 25 (same setup as Zajc et al.)
- Pause: segment of >= 8 consecutive frames below 5% of peak speed

Consistency with Zajc et al.:
- Savitzky-Golay smoothing applied ONLY on continuous valid segments
- Smoothed values used ONLY for: velocity, acceleration, jerk, pauses, stability
- Raw / linearly interpolated values used for: spatial metrics, straightness
"""

import numpy as np
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d


# ---------------------------------------------------------------------------
# Constants (matching Zajc et al.)
# ---------------------------------------------------------------------------
FPS = 25                    # frames per second
SG_WINDOW = 11              # Savitzky-Golay window length (must be odd)
SG_POLY = 3                 # Savitzky-Golay polynomial order
PAUSE_MIN_FRAMES = 8        # minimum pause duration (8 fr = 320 ms at 25 fps)
PAUSE_THRESHOLD = 0.05      # pause threshold: 5% of peak speed   # local straightness window size (n_w)
ENTROPY_BINS = 20           # number of bins for speed entropy (B)
STRAIGHTNESS_WINDOW = 25            # Zajc et al. (1.0 s pri 25 fps)
STRAIGHTNESS_STRIDE = 5             # Premik okna v framih
STRAIGHTNESS_MIN_VALID_RATIO = 0.3  # Minimalni delez veljavnih framov v oknu

# ---------------------------------------------------------------------------
# 1. Trajectory validation and interpolation
# ---------------------------------------------------------------------------

def prepare_trajectory(points, valid=None, max_gap_frames=5):
    """
    Prepare a trajectory for analysis:
    - Fill only short, internal gaps with linear interpolation
    - Return interpolated raw coordinates and updated valid mask

    Parameters
    ----------
    points : np.ndarray, shape [N, 3]
        Raw 3D coordinates (x, y, z) for one landmark over time.
    valid : np.ndarray, shape [N], dtype bool, optional
        Boolean mask of valid frames. If None, all frames assumed valid.
    max_gap_frames : int or None
        Maximum number of consecutive invalid frames to interpolate. ``None``
        interpolates every internal gap. Leading/trailing gaps are never
        extrapolated.

    Returns
    -------
    points_interp : np.ndarray, shape [N, 3]
        Trajectory with short gaps filled by linear interpolation.
    valid : np.ndarray, shape [N], dtype bool
        Updated valid mask (unchanged — interpolated frames stay marked
        as originally invalid so callers can track provenance).
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected trajectory shape (N, 3), got {points.shape}")
    N = len(points)
    if valid is None:
        valid = np.ones(N, dtype=bool)
    if len(valid) != N:
        raise ValueError(f"valid mask length {len(valid)} does not match N={N}")
    if max_gap_frames is not None and max_gap_frames < 0:
        raise ValueError("max_gap_frames must be non-negative or None")

    valid = valid.copy()
    points_interp = points.copy().astype(float)

    indices = np.arange(N)
    valid_idx = np.where(valid)[0]

    if len(valid_idx) < 2:
        return points_interp, valid

    # Identify invalid runs that are bounded by valid samples on both sides.
    fill_mask = np.zeros(N, dtype=bool)
    i = 0
    while i < N:
        if valid[i]:
            i += 1
            continue
        start = i
        while i < N and not valid[i]:
            i += 1
        end = i
        is_internal = start > 0 and end < N
        gap_len = end - start
        if is_internal and (max_gap_frames is None or gap_len <= max_gap_frames):
            fill_mask[start:end] = True

    keep_mask = valid | fill_mask
    for axis in range(3):
        f_interp = interp1d(
            valid_idx,
            points[valid_idx, axis],
            kind='linear',
            bounds_error=False,
            fill_value=np.nan,
        )
        interpolated = f_interp(indices)
        points_interp[fill_mask, axis] = interpolated[fill_mask]
        points_interp[~keep_mask, axis] = np.nan

    return points_interp, valid


# ---------------------------------------------------------------------------
# 2. Savitzky-Golay smoothing on continuous valid segments
# ---------------------------------------------------------------------------

def smooth_trajectory(points, valid=None, window=SG_WINDOW, poly=SG_POLY):
    """
    Apply Savitzky-Golay smoothing ONLY on continuous valid segments.
    Prevents edge distortions at gap boundaries (consistent with Zajc et al.).

    Parameters
    ----------
    points : np.ndarray, shape [N, 3]
        Interpolated 3D coordinates (input should have no NaNs in valid regions).
    valid : np.ndarray, shape [N], dtype bool, optional
        Boolean mask of valid frames.
    window : int
        SG filter window length (must be odd).
    poly : int
        SG filter polynomial order.

    Returns
    -------
    smoothed : np.ndarray, shape [N, 3]
        Smoothed coordinates (NaN at frames belonging to long gaps).

    Notes
    -----
    Input 'points' should already be the output of prepare_trajectory(),
    i.e. short gaps filled by linear interpolation. The valid mask passed
    here should mark ALL frames as valid if interpolation has already been
    applied, so that smoothing covers the full continuous trajectory.
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected trajectory shape (N, 3), got {points.shape}")
    if window <= poly or window % 2 == 0:
        raise ValueError(
            f"Savitzky-Golay window must be odd and > polyorder; "
            f"got window={window}, poly={poly}")
    N = len(points)
    if valid is None:
        valid = np.ones(N, dtype=bool)
    if len(valid) != N:
        raise ValueError(f"valid mask length {len(valid)} does not match N={N}")

    smoothed = np.full((N, 3), np.nan)

    segments = find_continuous_segments(valid)

    for start, end in segments:
        length = end - start
        if length < window:
            # Segment too short for smoothing — copy raw values
            smoothed[start:end] = points[start:end]
            continue

        for axis in range(3):
            smoothed[start:end, axis] = savgol_filter(
                points[start:end, axis], window, poly
            )

    # Frames between segments (long gaps) remain NaN and are excluded from analysis
    return smoothed


def find_continuous_segments(valid):
    """
    Find all continuous runs of True values in a boolean mask.

    Returns
    -------
    list of (start, end) tuples where end is exclusive (Python slice convention).
    """
    segments = []
    N = len(valid)
    i = 0
    while i < N:
        if valid[i]:
            j = i
            while j < N and valid[j]:
                j += 1
            segments.append((i, j))
            i = j
        else:
            i += 1
    return segments


# ---------------------------------------------------------------------------
# 3. Numerical derivatives (velocity, acceleration, jerk)
# ---------------------------------------------------------------------------

def compute_derivatives(smoothed_points, fps=FPS):
    """
    Compute velocity, acceleration and jerk from smoothed trajectories.
    Uses central differences (np.gradient).

    Parameters
    ----------
    smoothed_points : np.ndarray, shape [N, 3]
        Smoothed 3D coordinates (NaN at long-gap frames).
    fps : float
        Frames per second.

    Returns
    -------
    dict with keys:
        'velocity_vec'     : [N, 3]  vector velocity [m/s]
        'velocity_mag'     : [N]     scalar speed (magnitude) [m/s]
        'accel_vec'        : [N, 3]  vector acceleration [m/s²]
        'accel_mag'        : [N]     scalar acceleration magnitude
        'jerk_vec'         : [N, 3]  vector jerk [m/s³]
        'jerk_mag'         : [N]     scalar jerk magnitude
    """
    points = np.asarray(smoothed_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected trajectory shape (N, 3), got {points.shape}")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be a positive finite number, got {fps}")

    dt = 1.0 / fps
    N = len(points)
    velocity_vec = np.full((N, 3), np.nan)
    accel_vec = np.full((N, 3), np.nan)
    jerk_vec = np.full((N, 3), np.nan)

    # Differentiate each continuous valid segment independently. This avoids
    # creating artificial velocities/jerks across tracking gaps.
    valid = ~np.any(np.isnan(points), axis=1)
    for start, end in find_continuous_segments(valid):
        if end - start < 4:
            continue
        segment = points[start:end]
        edge_order = 2 if len(segment) >= 3 else 1
        velocity = np.gradient(segment, dt, axis=0, edge_order=edge_order)
        accel = np.gradient(velocity, dt, axis=0, edge_order=edge_order)
        jerk = np.gradient(accel, dt, axis=0, edge_order=edge_order)
        velocity_vec[start:end] = velocity
        accel_vec[start:end] = accel
        jerk_vec[start:end] = jerk

    velocity_mag = np.linalg.norm(velocity_vec, axis=1)
    accel_mag = np.linalg.norm(accel_vec, axis=1)
    jerk_mag = np.linalg.norm(jerk_vec, axis=1)

    return {
        'velocity_vec': velocity_vec,
        'velocity_mag': velocity_mag,
        'accel_vec':    accel_vec,
        'accel_mag':    accel_mag,
        'jerk_vec':     jerk_vec,
        'jerk_mag':     jerk_mag,
    }


# ---------------------------------------------------------------------------
# 4. Hand size normalisation (for cross-method comparison)
# ---------------------------------------------------------------------------

def compute_hand_length(all_landmarks, lm_wrist=0, lm_middle_tip=12):
    """
    Compute hand length as the wrist-to-middle-fingertip distance.
    Used to normalise spatial metrics when comparing across methods
    (MediaPipe and WiLoR do not share the same absolute scale as stereo).

    Parameters
    ----------
    all_landmarks : np.ndarray, shape [N, 21, 3]
        All 21 MediaPipe landmarks for each frame.
    lm_wrist : int
        Wrist landmark index (MediaPipe: 0).
    lm_middle_tip : int
        Middle fingertip landmark index (MediaPipe: 12).

    Returns
    -------
    float : median hand length across all frames [same units as input]

    Notes
    -----
    Median is used rather than mean for robustness against bad detections.
    """
    distances = np.linalg.norm(
        all_landmarks[:, lm_middle_tip] - all_landmarks[:, lm_wrist],
        axis=1
    )
    return float(np.nanmedian(distances))


# ---------------------------------------------------------------------------
# 5. Helper utilities
# ---------------------------------------------------------------------------

def valid_mask_from_nan(arr):
    """Return boolean mask where no coordinate is NaN."""
    return ~np.any(np.isnan(arr), axis=-1)


def safe_float(value, decimals=6):
    """Round result to given decimals. Returns None if value is None or NaN."""
    if value is None:
        return None
    try:
        if np.isnan(value):
            return None
    except (TypeError, ValueError):
        return None
    return round(float(value), decimals)


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=== kinematics_base.py self-test ===\n")
    np.random.seed(42)

    # Simulated trajectory: 100 frames, small noise
    t = np.linspace(0, 4 * np.pi, 100)
    points = np.column_stack([
        0.1 * np.sin(t),
        0.1 * np.cos(t),
        0.05 * np.sin(2 * t)
    ])
    points += np.random.randn(*points.shape) * 0.002  # 2 mm noise

    # Test 1: interpolation
    valid = np.ones(100, dtype=bool)
    valid[30:35] = False  # short gap
    points_interp, _ = prepare_trajectory(points, valid)
    print(f"[1] Interpolation: {(~valid).sum()} invalid frames filled")

    # Test 2: smoothing (pass all-valid mask after interpolation)
    valid_after_interp = np.ones(100, dtype=bool)
    smoothed = smooth_trajectory(points_interp, valid_after_interp)
    nan_count = np.isnan(smoothed).sum()
    print(f"[2] Smoothing: {nan_count} NaN values (expected 0 for short gap)")

    # Test 3: derivatives
    derivs = compute_derivatives(smoothed)
    print(f"[3] Velocity shape: {derivs['velocity_mag'].shape}, "
          f"max speed: {derivs['velocity_mag'].max():.4f} m/s")
    print(f"    Jerk max: {derivs['jerk_mag'].max():.4f} m/s³")

    # Test 4: segment finding
    mask = np.array([1, 1, 0, 0, 1, 1, 1, 0, 1], dtype=bool)
    segs = find_continuous_segments(mask)
    print(f"[4] Segments: {segs}")
    assert segs == [(0, 2), (4, 7), (8, 9)], "Segment detection failed!"
    print("    Expected: [(0, 2), (4, 7), (8, 9)] ✓")

    print("\n✓ All tests passed.")
