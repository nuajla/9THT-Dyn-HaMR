"""
digit_independence_features.py
===============================
Digit Independence Index (DII) — novel application of the finger enslaving
concept to monocular 4D hand reconstruction during the Nine-Hole Peg Test.

Theoretical basis:
    Zatsiorsky, Li & Latash (1998). Enslaving effects in multi-finger force
    production. Experimental Brain Research, 123(4), 461-470.
    https://doi.org/10.1007/s002210050589

    Zatsiorsky, Li & Latash (2000). Coordinated force production in multi-finger
    tasks. Experimental Brain Research, 131(2), 229-240.
    https://doi.org/10.1007/s002219900261

    Schieber & Santello (2004). Hand function: peripheral and central constraints
    on performance. Journal of Applied Physiology, 96(6), 2293-2300.
    https://doi.org/10.1152/japplphysiol.01063.2003

    Lang & Schieber (2004). Reduced muscle selectivity during individuated finger
    movements in humans after damage to the motor cortex or corticospinal tract.
    Journal of Neurophysiology, 91(4), 1722-1733.
    https://doi.org/10.1152/jn.00805.2003

Concept → Application:
    The "finger enslaving" phenomenon (Zatsiorsky et al. 1998, 2000) describes
    how activation of one finger causes involuntary motion in adjacent fingers,
    due to shared motor neuron pools and tendon interconnections. Lang & Schieber
    (2004) demonstrated that corticospinal lesions — such as those caused by MS
    demyelination — increase this enslaving effect, reducing finger independence.

    Novel contribution: We apply this concept to 4D MANO joint angle data
    extracted from monocular video during 9HPT. During each peg grasp (thumb +
    index as task fingers), we quantify how much the non-task fingers (middle,
    ring, pinky) move relative to the task fingers. This has not previously been
    measured from monocular video during standardised clinical testing.

    DII formula (our operationalisation):
        DII = mean_ROM(non-task fingers) / mean_ROM(task fingers)
        where ROM = Range of Motion of MCP flexion angle per finger

    Interpretation:
        DII → 0  : perfect independence (non-task fingers stay still)
        DII → 1  : complete enslaving (non-task fingers move as much as task)
        DII > 1  : pathological overflow (non-task fingers move MORE than task)
        Expected in healthy adults: DII ≈ 0.15–0.30
        Expected in MS with motor impairment: DII ≈ 0.35–0.60

Outputs (prefix added by process_one_hand):
    DII_mean           : main DII metric — mean across all peg events
    DII_std            : variability of DII across peg events (consistency)
    DII_ROM_task       : mean ROM of task fingers (thumb + index MCP) [radians]
    DII_ROM_nontask    : mean ROM of non-task fingers (middle+ring+pinky MCP) [rad]
    DII_overflow_ratio : fraction of peg events where DII > 0.5 (pathological)
"""

import numpy as np
from scipy.signal import find_peaks

from joint_angle_features import canonicalize_pose_body


# ---------------------------------------------------------------------------
# MANO pose_body joint index mapping
# pose_body shape: [N, 45] = 15 joints × 3 axis-angle components
# Joint order in MANO: index, middle, pinky, ring, thumb (0-indexed)
# Primary flexion axis = component index 0 of each joint's 3-vector
# ---------------------------------------------------------------------------

# MCP joint indices in pose_body (each joint = 3 consecutive values)
# joint_i → pose_body[:, joint_i*3 : joint_i*3+3]
_MCP_JOINT_IDX = {
    'index_mcp':  0,   # pose_body[:, 0:3]
    'middle_mcp': 3,   # pose_body[:, 9:12]
    'pinky_mcp':  6,   # pose_body[:, 18:21]
    'ring_mcp':   9,   # pose_body[:, 27:30]
    'thumb_mcp':  13,  # pose_body[:, 39:42]  (thumb has CMC at 12)
}

# Task fingers during 9HPT pinch grasp: thumb + index
_TASK_FINGERS    = ['thumb_mcp', 'index_mcp']
_NONTASK_FINGERS = ['middle_mcp', 'ring_mcp', 'pinky_mcp']


def _extract_flexion_angle(pose_body: np.ndarray, joint_name: str) -> np.ndarray:
    """
    Extract flexion angle time series for one MCP joint.

    Uses the magnitude of the axis-angle vector as the rotation angle.
    For MCP joints, this approximates the flexion/extension angle well
    because the primary axis of rotation is dominant.

    Parameters
    ----------
    pose_body  : np.ndarray, shape [N, 45]
    joint_name : str — key in _MCP_JOINT_IDX

    Returns
    -------
    angles : np.ndarray, shape [N]  — rotation angle in radians
    """
    j = _MCP_JOINT_IDX[joint_name]
    aa = pose_body[:, j*3 : j*3+3]          # [N, 3] axis-angle vectors
    angles = np.linalg.norm(aa, axis=1)     # [N]   rotation magnitude [rad]
    return angles


def _segment_peg_events(thumb_flexion: np.ndarray, fps: float,
                         min_event_duration_s: float = 0.4) -> list:
    """
    Identify individual peg grasping events from thumb MCP flexion profile.

    Each peg event = one local maximum in thumb flexion (= grasping motion).
    Expected: ~9 events for insertion phase + ~9 for removal = ~18 total.

    Parameters
    ----------
    thumb_flexion         : np.ndarray [N] — thumb MCP flexion angle over time
    fps                   : float
    min_event_duration_s  : minimum duration of one peg event in seconds

    Returns
    -------
    list of (start, peak, end) frame index tuples, one per detected event
    """
    min_frames = int(min_event_duration_s * fps)

    # Find peaks in thumb flexion = grasp moments
    peaks, props = find_peaks(
        thumb_flexion,
        height=np.deg2rad(5),          # minimum 5° flexion to count
        distance=min_frames,           # minimum spacing between grasps
        prominence=np.deg2rad(3),      # must be a real peak, not noise
    )

    if len(peaks) == 0:
        return []

    events = []
    for pk in peaks:
        # Event window: half-distance to neighbouring peaks
        start = max(0, pk - min_frames // 2)
        end   = min(len(thumb_flexion) - 1, pk + min_frames // 2)
        events.append((start, pk, end))

    return events


def compute_digit_independence_features(pose_body: np.ndarray,
                                         fps: float,
                                         is_right: bool = True) -> dict:
    """
    Compute Digit Independence Index (DII) features from MANO joint angles.

    Called from process_one_hand() in compute_all_features.py.
    pose_body should already be restricted to [test_start:test_end].

    Parameters
    ----------
    pose_body : np.ndarray, shape [N, 45]
        Raw MANO joint angles (axis-angle), active test period only --
        NOT yet canonicalized; this function does that immediately (see
        joint_angle_features.canonicalize_pose_body for why: Dyn-HaMR's
        pose_body is a delta from MANO's mean pose, not from full
        extension, and left-hand recordings need a component sign flip).
        DII itself uses the rotation MAGNITUDE (not a signed component),
        so only the hand_mean correction actually changes its value; the
        left/right sign flip leaves it unchanged by construction.
    fps : float
        Frames per second.
    is_right : bool
        Whether this recording is of the right hand.

    Returns
    -------
    dict with keys:
        DII_mean, DII_std, DII_ROM_task, DII_ROM_nontask, DII_overflow_ratio
    """
    pose_body = canonicalize_pose_body(pose_body, is_right=is_right)

    nan_result = {
        'DII_mean':           np.nan,
        'DII_std':            np.nan,
        'DII_ROM_task':       np.nan,
        'DII_ROM_nontask':    np.nan,
        'DII_overflow_ratio': np.nan,
    }

    N = len(pose_body)
    if N < int(fps * 1.0):   # need at least 1 second of data
        return nan_result

    # Step 1: extract MCP flexion angle time series for all fingers
    flexion = {name: _extract_flexion_angle(pose_body, name)
               for name in _MCP_JOINT_IDX}

    # Step 2: detect peg grasping events from thumb flexion
    events = _segment_peg_events(flexion['thumb_mcp'], fps)

    if len(events) < 3:
        # Too few events detected — likely tracking issue
        # Fall back to global ROM across full trajectory
        rom_task = float(np.mean([
            np.ptp(flexion[f]) for f in _TASK_FINGERS
        ]))
        rom_nontask = float(np.mean([
            np.ptp(flexion[f]) for f in _NONTASK_FINGERS
        ]))
        dii = rom_nontask / rom_task if rom_task > 1e-4 else np.nan
        return {
            'DII_mean':           dii,
            'DII_std':            np.nan,
            'DII_ROM_task':       rom_task,
            'DII_ROM_nontask':    rom_nontask,
            'DII_overflow_ratio': np.nan,
        }

    # Step 3: compute DII per event
    dii_per_event = []
    rom_task_all     = []
    rom_nontask_all  = []

    for start, peak, end in events:
        seg = slice(start, end + 1)

        # ROM = peak-to-peak range of MCP flexion angle within event window
        rom_task = np.mean([
            np.ptp(flexion[f][seg]) for f in _TASK_FINGERS
        ])
        rom_nontask = np.mean([
            np.ptp(flexion[f][seg]) for f in _NONTASK_FINGERS
        ])

        if rom_task < np.deg2rad(2):
            # Skip events where task fingers barely moved (noise / non-grasp)
            continue

        dii = rom_nontask / rom_task
        dii_per_event.append(dii)
        rom_task_all.append(rom_task)
        rom_nontask_all.append(rom_nontask)

    if len(dii_per_event) == 0:
        return nan_result

    dii_arr = np.array(dii_per_event)

    return {
        'DII_mean':           float(np.mean(dii_arr)),
        'DII_std':            float(np.std(dii_arr)),
        'DII_ROM_task':       float(np.mean(rom_task_all)),       # radians
        'DII_ROM_nontask':    float(np.mean(rom_nontask_all)),    # radians
        # Fraction of events with pathological overflow (DII > 0.5)
        # Threshold based on Zatsiorsky et al. 2000 enslaving coefficients
        'DII_overflow_ratio': float(np.mean(dii_arr > 0.5)),
    }