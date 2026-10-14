"""
compute_all_features.py
=======================
Main pipeline: compute all kinematic features from a single Dyn-HaMR .npz file.

Forward kinematics (smplx.MANO) is performed internally to obtain
fingertip positions from pose_body + betas + root_orient + trans.

Input
-----
Raw Dyn-HaMR .npz file with fields:
    trans        : [2, N, 3]       global wrist position [metres]
    pose_body    : [2, N, 15, 3]   MANO joint angles (axis-angle per joint)
    root_orient  : [2, N, 3]       wrist orientation (axis-angle)
    betas        : [2, 10]         hand shape parameters
    is_right     : [2, N]          float — 1.0 = right hand, 0.0 = left

Output
------
Flat dict / CSV row with all features:
    thumb_S1_total_path_length, thumb_T1_mean_local_straightness, ...
    D1_ROM_thumb_MCP, O1_orientation_stability_mean, ...

Usage
-----
    from compute_all_features import compute_features_from_file
    features = compute_features_from_file(
        npz_path='path/to/file.npz',
        mano_dir='path/to/mano/models/'
    )

Batch:
    from compute_all_features import batch_process
    batch_process(
        npz_dir='data/reconstructed_npz',
        output_csv='outputs/features.csv',
        mano_dir='path/to/mano/models/'
    )
"""

import numpy as np
import pandas as pd
import torch
import smplx
import re
from pathlib import Path

from kinematics_base import (
    FPS, SG_POLY, prepare_trajectory, smooth_trajectory, compute_derivatives
)
from spatial_features      import compute_spatial_features
from straightness_features import compute_straightness_features, t4_mean_segment_tortuosity
from velocity_features     import compute_velocity_features
from pause_features import compute_pause_features, PAUSE_ABSOLUTE_THRESHOLD
from pause_features import detect_pauses, detect_test_boundaries
from stability_features    import compute_stability_features
from coordination_features import compute_coordination_features
from joint_angle_features  import compute_joint_angle_features
from orientation_features  import compute_orientation_features
from sparc_features import compute_sparc_features
from digit_independence_features import compute_digit_independence_features
from tremor_features import compute_tremor_features
from movement_units_features import compute_movement_unit_features
from asymmetry_features import compute_asymmetry_features
from grasp_kinematics_features import compute_grasp_kinematics_features
from fatigue_features import compute_fatigue_features

FEATURE_PIPELINE_VERSION = '2.1.1'

# Conservative anatomical/tracking limits used for hand-slot selection.
MIN_HAND_LENGTH_M = 0.06
MAX_HAND_LENGTH_M = 0.13
MIN_SLOT_VALID_FRACTION = 0.80
MIN_CONTIGUOUS_TRACK_FRACTION = 0.50

# ---------------------------------------------------------------------------
# Fingertip vertex indices
# Empirically verified on Dyn-HaMR MANO_RIGHT.pkl and MANO_LEFT.pkl
# Methodology: most distal vertex along finger axis from DIP joint
# Both hands share the same indices (mirror topology confirmed)
# Verified: April 2026
# ---------------------------------------------------------------------------
FINGERTIP_VERTEX_IDX = {
    # Canonical MANO vertex IDs from smplx.vertex_ids.VERTEX_IDS['mano'].
    'thumb':  744,
    'index':  320,
    'middle': 443,
    'ring':   554,
    'pinky':  671,
}

# smplx.MANO joint index mapping (16 joints output)
MANO_JOINT_MAP = {
    'wrist':      0,
    'thumb_cmc': 13,
    'thumb_mcp': 14,
    'thumb_ip':  15,
    'index_mcp':  1,
    'index_pip':  2,
    'index_dip':  3,
    'middle_mcp': 4,
    'middle_pip': 5,
    'middle_dip': 6,
    'ring_mcp':  10,
    'ring_pip':  11,
    'ring_dip':  12,
    'pinky_mcp':  7,
    'pinky_pip':  8,
    'pinky_dip':  9,
}


# ---------------------------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------------------------

def run_forward_kinematics(pose_body, root_orient, trans, betas,
                            is_right, mano_dir, batch_size=100):
    """
    Compute 21 landmark positions via MANO forward kinematics.

    Always uses MANO_RIGHT, regardless of `is_right`. Dyn-HaMR's
    pose_body/root_orient/betas are stored in right-hand convention for
    BOTH hands (consistent with the common HaMeR-family approach: mirror
    the image, run a right-hand-only estimator). Empirically confirmed:
    feeding a left-hand recording's parameters into MANO_LEFT (the
    "obvious" choice) gives an anatomically implausible ~2.4x-distorted
    thumb-index aperture; feeding the SAME parameters into MANO_RIGHT
    gives aperture/hand-length/per-finger-tip distances matching the
    normal (right-hand-patient) population range. Confirmed on both
    left-hand patients, with a symmetric control (a genuine right-hand
    patient's data fed into MANO_LEFT reproduces the same ~2.4x
    distortion -- i.e. it is the model/parameter mismatch that distorts
    geometry, not something specific to left-hand data).

    Parameters
    ----------
    pose_body   : np.ndarray, shape [N, 15, 3] or [N, 45]
    root_orient : np.ndarray, shape [N, 3]
    trans       : np.ndarray, shape [N, 3]
    betas       : np.ndarray, shape [10]
    is_right    : bool
        Unused for model selection (kept for call-site/signature
        stability and for the `active_label`/`is_right_active` metadata
        fields recorded elsewhere) -- see Notes above.
    mano_dir    : str or Path
    batch_size  : int

    Returns
    -------
    joints_21 : np.ndarray, shape [N, 21, 3]
        World-coordinate positions of 21 landmarks [metres].
        Index order matches MediaPipe convention:
        0=wrist, 1-4=thumb(CMC/MCP/IP/TIP), 5-8=index, 9-12=middle,
        13-16=ring, 17-20=pinky
    """
    mano_dir   = Path(mano_dir)
    model_file = mano_dir / 'MANO_RIGHT.pkl'

    if not model_file.exists():
        raise FileNotFoundError(
            f"MANO model not found: {model_file}\n"
            f"Download from: https://mano.is.tue.mpg.de/"
        )

    N = len(pose_body)

    # Flatten pose_body to [N, 45] if needed
    if pose_body.ndim == 3:
        pose_body_flat = pose_body.reshape(N, 45)
    else:
        pose_body_flat = pose_body

    all_joints = []

    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        b   = end - start

        model = smplx.MANO(
            str(model_file),
            use_pca=False,
            flat_hand_mean=False,
            batch_size=b,
        )

        pose_t  = torch.tensor(pose_body_flat[start:end], dtype=torch.float32)
        root_t  = torch.tensor(root_orient[start:end],    dtype=torch.float32)
        trans_t = torch.tensor(trans[start:end],          dtype=torch.float32)
        betas_t = torch.tensor(betas, dtype=torch.float32).unsqueeze(0).expand(b, -1)

        with torch.no_grad():
            output = model(
                betas=betas_t,
                global_orient=root_t,
                hand_pose=pose_t,
                transl=trans_t,
                return_verts=True,
            )

        joints_16 = output.joints.detach().cpu().numpy()    # [b, 16, 3]
        vertices  = output.vertices.detach().cpu().numpy()  # [b, 778, 3]

        j21 = np.zeros((b, 21, 3))

        # Wrist
        j21[:, 0]  = joints_16[:, MANO_JOINT_MAP['wrist']]
        # Thumb
        j21[:, 1]  = joints_16[:, MANO_JOINT_MAP['thumb_cmc']]
        j21[:, 2]  = joints_16[:, MANO_JOINT_MAP['thumb_mcp']]
        j21[:, 3]  = joints_16[:, MANO_JOINT_MAP['thumb_ip']]
        j21[:, 4]  = vertices[:,  FINGERTIP_VERTEX_IDX['thumb']]
        # Index
        j21[:, 5]  = joints_16[:, MANO_JOINT_MAP['index_mcp']]
        j21[:, 6]  = joints_16[:, MANO_JOINT_MAP['index_pip']]
        j21[:, 7]  = joints_16[:, MANO_JOINT_MAP['index_dip']]
        j21[:, 8]  = vertices[:,  FINGERTIP_VERTEX_IDX['index']]
        # Middle
        j21[:, 9]  = joints_16[:, MANO_JOINT_MAP['middle_mcp']]
        j21[:, 10] = joints_16[:, MANO_JOINT_MAP['middle_pip']]
        j21[:, 11] = joints_16[:, MANO_JOINT_MAP['middle_dip']]
        j21[:, 12] = vertices[:,  FINGERTIP_VERTEX_IDX['middle']]
        # Ring
        j21[:, 13] = joints_16[:, MANO_JOINT_MAP['ring_mcp']]
        j21[:, 14] = joints_16[:, MANO_JOINT_MAP['ring_pip']]
        j21[:, 15] = joints_16[:, MANO_JOINT_MAP['ring_dip']]
        j21[:, 16] = vertices[:,  FINGERTIP_VERTEX_IDX['ring']]
        # Pinky
        j21[:, 17] = joints_16[:, MANO_JOINT_MAP['pinky_mcp']]
        j21[:, 18] = joints_16[:, MANO_JOINT_MAP['pinky_pip']]
        j21[:, 19] = joints_16[:, MANO_JOINT_MAP['pinky_dip']]
        j21[:, 20] = vertices[:,  FINGERTIP_VERTEX_IDX['pinky']]

        all_joints.append(j21)

    return np.concatenate(all_joints, axis=0)  # [N, 21, 3]


def _longest_true_run_fraction(mask):
    """Fraction of the recording occupied by the longest valid run."""
    mask = np.asarray(mask, dtype=bool)
    if len(mask) == 0:
        return 0.0
    padded = np.r_[False, mask, False].astype(np.int8)
    changes = np.flatnonzero(np.diff(padded))
    longest = int(np.max(changes[1::2] - changes[::2])) \
        if len(changes) >= 2 else 0
    return float(longest / len(mask))


def _expected_hand_from_filename(stem):
    """Read healthy-platform tested hand from ``examtest-video`` name."""
    match = re.match(r'^examtest-video-\d+-(0|1)-', stem.lower())
    if match is None:
        return None
    return 'right' if match.group(1) == '0' else 'left'


def _candidate_slot_quality(slot_idx, pose_body, root_orient, trans, betas,
                            is_right, mano_dir, fps):
    """Compute lightweight, traceable QC metrics for one Dyn-HaMR slot."""
    pose = np.asarray(pose_body[slot_idx], dtype=float)
    root = np.asarray(root_orient[slot_idx], dtype=float)
    translation = np.asarray(trans[slot_idx], dtype=float)

    finite = (
        np.all(np.isfinite(pose), axis=1)
        & np.all(np.isfinite(root), axis=1)
        & np.all(np.isfinite(translation), axis=1)
    )
    valid_fraction = float(np.mean(finite)) if len(finite) else 0.0
    contiguous_fraction = _longest_true_run_fraction(finite)

    if finite.sum() >= 2:
        pose_valid = pose[finite]
        finger_activity = float(np.mean(np.std(pose_valid, axis=0)))

        consecutive = finite[:-1] & finite[1:]
        wrist_steps = np.linalg.norm(np.diff(translation, axis=0), axis=1)
        wrist_steps = wrist_steps[consecutive & np.isfinite(wrist_steps)]
        if len(wrist_steps):
            # A single tracker jump must not make an inactive slot win.
            positive = wrist_steps[wrist_steps > 0]
            typical = float(np.median(positive)) if len(positive) else 0.0
            jump_limit = max(0.10, 10.0 * typical)
            wrist_steps = wrist_steps[wrist_steps <= jump_limit]
        wrist_path_m = float(np.sum(wrist_steps)) if len(wrist_steps) else 0.0
        wrist_speed_p95 = float(np.percentile(wrist_steps * fps, 95)) \
            if len(wrist_steps) else 0.0
    else:
        finger_activity = 0.0
        wrist_path_m = 0.0
        wrist_speed_p95 = 0.0

    hand_length = np.nan
    finite_indices = np.flatnonzero(finite)
    if len(finite_indices):
        # Wrist-to-middle-MCP length is effectively pose invariant, therefore
        # one valid frame is enough for this inexpensive anatomical pre-check.
        frame = int(finite_indices[len(finite_indices) // 2])
        joints = run_forward_kinematics(
            pose_body=pose[frame:frame + 1],
            root_orient=root[frame:frame + 1],
            trans=translation[frame:frame + 1],
            betas=betas[slot_idx],
            is_right=bool(is_right),
            mano_dir=mano_dir,
            batch_size=1,
        )
        hand_length = float(np.linalg.norm(joints[0, 9] - joints[0, 0]))

    reasons = []
    if valid_fraction < MIN_SLOT_VALID_FRACTION:
        reasons.append('low_valid_fraction')
    if contiguous_fraction < MIN_CONTIGUOUS_TRACK_FRACTION:
        reasons.append('fragmented_tracking')
    if not np.isfinite(hand_length) or not (
            MIN_HAND_LENGTH_M <= hand_length <= MAX_HAND_LENGTH_M):
        reasons.append('implausible_hand_length')

    return {
        'slot_idx': int(slot_idx),
        'valid_fraction': valid_fraction,
        'contiguous_fraction': contiguous_fraction,
        'hand_length_m': hand_length,
        'finger_activity': finger_activity,
        'wrist_path_m': wrist_path_m,
        'wrist_speed_p95_ms': wrist_speed_p95,
        'qc_pass': len(reasons) == 0,
        'qc_reason': 'ok' if not reasons else '|'.join(reasons),
    }


def _format_candidate_summary(metrics, hand_labels):
    """Compact per-slot audit trail suitable for one CSV cell."""
    parts = []
    for item in metrics:
        hl = item['hand_length_m']
        hl_text = f'{hl:.4f}' if np.isfinite(hl) else 'nan'
        parts.append(
            f"slot={item['slot_idx']}:{hand_labels[item['slot_idx']]},"
            f"valid={item['valid_fraction']:.3f},"
            f"continuous={item['contiguous_fraction']:.3f},"
            f"hand_m={hl_text},activity={item['finger_activity']:.5f},"
            f"wrist_path_m={item['wrist_path_m']:.3f},"
            f"qc={item['qc_reason']}"
        )
    return '; '.join(parts)


# ---------------------------------------------------------------------------
# Valid mask
# ---------------------------------------------------------------------------

def compute_valid_mask(points, fps=FPS, max_speed_mps=2.0):
    """
    Mark frames as invalid if:
    - any coordinate is NaN
    - implied step speed exceeds max_speed_mps
    """
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected points with shape (N, 3), got {points.shape}")
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be positive and finite, got {fps}")

    N     = len(points)
    valid = ~np.any(np.isnan(points), axis=1)

    if N > 1:
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        jump_threshold_m = max_speed_mps / fps
        for i in np.where(steps > jump_threshold_m)[0]:
            valid[i + 1] = False

    return valid


# ---------------------------------------------------------------------------
# Process one hand
# ---------------------------------------------------------------------------

def process_one_hand(joints_21, pose_body, root_orient, hand_label, fps=FPS):
    """
    Compute all features for one hand.

    Parameters
    ----------
    joints_21   : np.ndarray, shape [N, 21, 3]
    pose_body   : np.ndarray, shape [N, 45]
    root_orient : np.ndarray, shape [N, 3]
    hand_label  : str
    fps         : float

    Returns
    -------
    dict of all features with hand_label prefix.
    """
    features = {}
    p = "hand"
    pause_min_frames = max(1, int(round(0.30 * fps)))
    sg_window = max(SG_POLY + 2, int(round(0.44 * fps)))
    if sg_window % 2 == 0:
        sg_window -= 1
    straightness_window = max(2, int(round(1.0 * fps)))
    min_movement_segment_frames = max(2, int(round(0.20 * fps)))
    features[f'{p}_processing_fps'] = float(fps)
    features[f'{p}_sg_window_frames'] = int(sg_window)
    features[f'{p}_sg_window_s'] = float(sg_window / fps)
    features[f'{p}_straightness_window_frames'] = int(straightness_window)
    features[f'{p}_max_interpolation_gap_frames'] = int(max(1, round(0.20 * fps)))

    # Fingertip and wrist trajectories
    thumb_raw = joints_21[:, 4, :]   # THUMB_TIP  (landmark 4)
    index_raw = joints_21[:, 8, :]   # INDEX_TIP  (landmark 8)
    wrist_raw = joints_21[:, 0, :]   # WRIST      (landmark 0)

    # Valid masks per landmark
    valid_thumb = compute_valid_mask(thumb_raw, fps)
    valid_index = compute_valid_mask(index_raw, fps)
    features[f'{p}_thumb_valid_raw_fraction'] = float(np.mean(valid_thumb))
    features[f'{p}_index_valid_raw_fraction'] = float(np.mean(valid_index))

    # Interpolated (for spatial + straightness)
    max_gap_frames = max(1, int(round(0.20 * fps)))
    thumb_interp, _ = prepare_trajectory(
        thumb_raw, valid_thumb, max_gap_frames=max_gap_frames)
    index_interp, _ = prepare_trajectory(
        index_raw, valid_index, max_gap_frames=max_gap_frames)

    # Smoothed (for velocity, pause, stability)
    valid_thumb_interp = ~np.any(np.isnan(thumb_interp), axis=1)
    valid_index_interp = ~np.any(np.isnan(index_interp), axis=1)
    thumb_smooth = smooth_trajectory(
        thumb_interp, valid_thumb_interp, window=sg_window)
    index_smooth = smooth_trajectory(
        index_interp, valid_index_interp, window=sg_window)
    # Short interpolated gaps are valid for analysis; long gaps remain NaN.
    valid_thumb = valid_thumb_interp
    valid_index = valid_index_interp

    # Hand length: wrist → middle MCP (landmark 9), for normalisation
    # Computed on full trajectory (not test-bounded) for stability
    middle_mcp  = joints_21[:, 9, :]
    valid_hand_length = (
        ~np.any(np.isnan(middle_mcp), axis=1)
        & ~np.any(np.isnan(wrist_raw), axis=1)
    )
    hl_vals = np.linalg.norm(
        middle_mcp[valid_hand_length] - wrist_raw[valid_hand_length], axis=1)
    hand_length = float(np.nanmedian(hl_vals)) if len(hl_vals) > 0 else np.nan
    features[f'{p}_hand_length_m'] = hand_length

    # ------------------------------------------------------------------
    # Avtomatska detekcija mej testa iz hitrostnega profila palca
    # ------------------------------------------------------------------
    thumb_derivs = compute_derivatives(thumb_smooth, fps)
    thumb_speed  = np.nan_to_num(thumb_derivs['velocity_mag'], nan=0.0)

    test_start, test_end = detect_test_boundaries(thumb_speed, fps)

    print(f"  Meje testa: {test_start}–{test_end} "
        f"({(test_end-test_start)/fps:.1f}s od {len(thumb_speed)/fps:.1f}s)")

    features[f'{p}_test_start_frame'] = test_start
    features[f'{p}_test_end_frame']   = test_end
    features[f'{p}_test_duration_s']  = (test_end - test_start) / fps

    # Restrict trajectories to active test period
    thumb_interp  = thumb_interp[test_start:test_end]
    index_interp  = index_interp[test_start:test_end]
    thumb_smooth  = thumb_smooth[test_start:test_end]
    index_smooth  = index_smooth[test_start:test_end]
    valid_thumb   = valid_thumb[test_start:test_end]
    valid_index   = valid_index[test_start:test_end]
    pose_body     = pose_body[test_start:test_end]      
    root_orient   = root_orient[test_start:test_end] 

    # ------------------------------------------------------------------
    # THUMB — S1-S4, T1-T3, H1-H2, P1-P3, R1-R2
    # ------------------------------------------------------------------
    for k, v in compute_spatial_features(thumb_interp, valid_thumb, fps).items():
        features[f'{p}_thumb_{k}'] = v

    for k, v in compute_straightness_features(
            thumb_interp, valid_thumb, window=straightness_window).items():
        features[f'{p}_thumb_{k}'] = v

    for k, v in compute_velocity_features(thumb_smooth, fps).items():
        features[f'{p}_thumb_{k}'] = v

    # Trajectory is already restricted to [test_start:test_end]
    # so pass full segment boundaries (0, len) to pause features
    seg_len_thumb = len(thumb_smooth)
    for k, v in compute_pause_features(
            thumb_smooth, fps,
            min_frames=pause_min_frames,
            absolute_threshold=PAUSE_ABSOLUTE_THRESHOLD,
            hand_length_m=hand_length,
            test_start=0, test_end=seg_len_thumb).items():
        features[f'{p}_thumb_{k}'] = v

    # T4: local segment tortuosity (per movement between pauses)
    from kinematics_base import compute_derivatives as _cd
    thumb_speed_active = np.nan_to_num(_cd(thumb_smooth, fps)['velocity_mag'], nan=0.0)
    thumb_pauses, _ = detect_pauses(
        thumb_speed_active, fps,
        min_frames=pause_min_frames,
        absolute_threshold=PAUSE_ABSOLUTE_THRESHOLD)
    for k, v in t4_mean_segment_tortuosity(
            thumb_interp, thumb_pauses,
            min_segment_frames=min_movement_segment_frames).items():
        features[f'{p}_thumb_{k}'] = v

    for k, v in compute_stability_features(thumb_smooth, fps).items():
        features[f'{p}_thumb_{k}'] = v

    # ------------------------------------------------------------------
    # INDEX — S1-S4, T1-T3, H1-H2, P1-P3, R1-R2
    # ------------------------------------------------------------------
    for k, v in compute_spatial_features(index_interp, valid_index, fps).items():
        features[f'{p}_index_{k}'] = v

    for k, v in compute_straightness_features(
            index_interp, valid_index, window=straightness_window).items():
        features[f'{p}_index_{k}'] = v

    for k, v in compute_velocity_features(index_smooth, fps).items():
        features[f'{p}_index_{k}'] = v

    seg_len_index = len(index_smooth)
    for k, v in compute_pause_features(
            index_smooth, fps,
            min_frames=pause_min_frames,
            absolute_threshold=PAUSE_ABSOLUTE_THRESHOLD,
            hand_length_m=hand_length,
            test_start=0, test_end=seg_len_index).items():
        features[f'{p}_index_{k}'] = v

    # T4: local segment tortuosity for index (same pause boundaries as thumb)
    for k, v in t4_mean_segment_tortuosity(
            index_interp, thumb_pauses,
            min_segment_frames=min_movement_segment_frames).items():
        features[f'{p}_index_{k}'] = v

    for k, v in compute_stability_features(index_smooth, fps).items():
        features[f'{p}_index_{k}'] = v

    # ------------------------------------------------------------------
    # COORDINATION thumb–index — K1-K3
    # ------------------------------------------------------------------
    for k, v in compute_coordination_features(
            thumb_interp, index_interp,
            thumb_smooth, index_smooth, fps,
            hand_length=hand_length).items():
        features[f'{p}_coord_{k}'] = v

    # ------------------------------------------------------------------
    # Dyn-HaMR exclusive: joint angles D1-D6
    # hand_label determines is_right: pose_body is a DELTA from MANO's
    # mean pose and left/right mirroring flips the sign of axis-angle
    # components 1/2 -- see joint_angle_features.canonicalize_pose_body.
    # ------------------------------------------------------------------
    is_right_hand = (hand_label == 'right')
    for k, v in compute_joint_angle_features(
            pose_body, fps, is_right=is_right_hand).items():
        features[f'{p}_{k}'] = v

    # ------------------------------------------------------------------
    # Dyn-HaMR exclusive: wrist orientation O1-O4
    # Pass test boundaries so O2 drift is computed on active period only
    # ------------------------------------------------------------------
    for k, v in compute_orientation_features(
            root_orient, fps,
            anchor_frames=max(1, int(round(0.20 * fps))),
            min_stable_frames=max(2, int(round(0.40 * fps)))).items():
        features[f'{p}_{k}'] = v
    
    for k, v in compute_sparc_features(thumb_interp, index_interp, fps).items():
        features[f'{p}_{k}'] = v
    
    # Digit Independence Index (DII)
    for k, v in compute_digit_independence_features(
            pose_body, fps, is_right=is_right_hand).items():
        features[f'{p}_{k}'] = v

    # TREMOR — TR1-TR3 (na neglajenih! thumb_interp, ne thumb_smooth)
    for k, v in compute_tremor_features(thumb_interp, fps).items():
        features[f'{p}_thumb_{k}'] = v

    for k, v in compute_tremor_features(index_interp, fps).items():
        features[f'{p}_index_{k}'] = v
    
    # ŠTEVILO PODGIBOV — MU1-MU3 (na glajenih)
    for k, v in compute_movement_unit_features(thumb_smooth, fps).items():
        features[f'{p}_thumb_{k}'] = v

    for k, v in compute_movement_unit_features(index_smooth, fps).items():
        features[f'{p}_index_{k}'] = v

    # ASIMETRIJA GIBA — AI1-AI3 (na glajenih)
    for k, v in compute_asymmetry_features(thumb_smooth, fps).items():
        features[f'{p}_thumb_{k}'] = v

    for k, v in compute_asymmetry_features(index_smooth, fps).items():
        features[f'{p}_index_{k}'] = v
    
    # KINEMATIKA PRIJEMA — GK1-GK5
    for k, v in compute_grasp_kinematics_features(
            thumb_interp, index_interp,
            thumb_smooth, fps,
            hand_length=hand_length,
            min_frames=pause_min_frames).items():
        features[f'{p}_grasp_{k}'] = v

    for k, v in compute_fatigue_features(
            thumb_smooth, fps, min_frames=pause_min_frames).items():
        features[f'{p}_thumb_{k}'] = v

    for k, v in compute_fatigue_features(
            index_smooth, fps, min_frames=pause_min_frames).items():
        features[f'{p}_index_{k}'] = v
        
    return features
    


# ---------------------------------------------------------------------------
# Top-level: one file
# ---------------------------------------------------------------------------

def compute_features_from_file(npz_path, mano_dir, fps=FPS,
                                active_hand=None, batch_size=100,
                                strict_hand_qc=True):
    """
    Compute all features from a single raw Dyn-HaMR .npz file.

    Active-hand selection
    ---------------------
    Per data collection protocol, ALL patients in this dataset performed the
    9HPT with their RIGHT hand, except for patient_005 and patient_027 (left).
    slot is selected deterministically from Dyn-HaMR's `is_right` field.

    If `active_hand` is explicitly provided ('left' or 'right'), it overrides
    the protocol. Patient files use the acquisition protocol. Healthy-platform
    files read the tested side from their filename (step 0 = right, step 1 =
    left). Candidate slots are checked for plausible hand length, sufficient
    valid frames and continuous tracking before activity-based selection.

    Parameters
    ----------
    npz_path    : str or Path
    mano_dir    : str or Path  — dir with MANO_RIGHT.pkl / MANO_LEFT.pkl
    fps         : float
    active_hand : 'left', 'right', or None
    batch_size  : int
    strict_hand_qc : bool
        Reject the recording if no eligible slot passes selection QC.

    Returns
    -------
    dict of all features.

    Raises
    ------
    ValueError
        If the expected hand slot is not present in the Dyn-HaMR output.
        batch_process() catches this and continues with the next file.
    """
    # Patients to handle specially (tested with the non-default hand)
    LEFT_TESTED_PATIENTS = ['patient_005','patient_027']

    npz_path = Path(npz_path)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"fps must be positive and finite, got {fps}")
    data     = np.load(str(npz_path), allow_pickle=True)

    for field in ['trans', 'pose_body', 'root_orient', 'betas']:
        if field not in data:
            raise ValueError(f"Missing field '{field}' in {npz_path.name}")

    trans       = data['trans']         # [K, N, 3]
    root_orient = data['root_orient']   # [K, N, 3]
    betas       = data['betas']         # [K, 10]

    pb_raw = data['pose_body']
    pose_body = pb_raw.reshape(pb_raw.shape[0], pb_raw.shape[1], -1) \
                if pb_raw.ndim == 4 else pb_raw  # → [K, N, 45]

    if trans.ndim != 3 or trans.shape[-1] != 3:
        raise ValueError(f"Invalid trans shape {trans.shape}; expected (K, N, 3)")
    if root_orient.shape != trans.shape:
        raise ValueError(
            f"root_orient shape {root_orient.shape} does not match trans {trans.shape}")
    if pose_body.ndim != 3 or pose_body.shape[:2] != trans.shape[:2] \
            or pose_body.shape[2] != 45:
        raise ValueError(
            f"Invalid pose_body shape {pose_body.shape}; expected (K, N, 45)")
    if betas.ndim != 2 or betas.shape[0] != trans.shape[0]:
        raise ValueError(f"Invalid betas shape {betas.shape}; expected (K, B)")

    K = trans.shape[0]

    # ------------------------------------------------------------------
    # Hand labels per slot (from is_right field)
    # ------------------------------------------------------------------
    if 'is_right' in data:
        ir = data['is_right']
        if ir.ndim == 1 and len(ir) == K:
            ir_per_hand = ir.astype(bool)
        else:
            ir_per_hand = (ir[:K].mean(axis=1) > 0.5).astype(bool)
        hand_labels = {i: ('right' if bool(ir_per_hand[i]) else 'left')
                       for i in range(K)}
    else:
        ir_per_hand = np.array([True, False])[:K]
        hand_labels = {i: f'hand{i}' for i in range(K)}

    # ------------------------------------------------------------------
    # Active hand selection
    # ------------------------------------------------------------------
    patient_id = npz_path.stem.lower()

    is_patient_file = 'patient_' in patient_id or patient_id.startswith('patient')

    if active_hand is not None:
        # Explicit override (e.g. for sensitivity analyses)
        target_label = active_hand
        expected_hand_source = 'explicit'
    elif is_patient_file:
        # Patient acquisition protocol: all listed exceptions used the left
        # hand; the remaining patients used the right hand.
        is_left_tested = any(p in patient_id for p in LEFT_TESTED_PATIENTS)
        target_label = 'left' if is_left_tested else 'right'
        expected_hand_source = 'patient_protocol'
    else:
        target_label = _expected_hand_from_filename(npz_path.stem)
        expected_hand_source = 'healthy_filename' \
            if target_label is not None else 'unknown'

    expected_candidates = [i for i, label in hand_labels.items()
                           if target_label is not None and label == target_label]
    if expected_candidates:
        candidates = expected_candidates
        used_handedness_fallback = False
    else:
        candidates = list(range(K))
        used_handedness_fallback = target_label is not None

    if not candidates:
        available = {i: hand_labels[i] for i in range(K)}
        raise ValueError(
            f"Required hand '{target_label}' not found in {npz_path.stem}. "
            f"Available slots: {available}. "
            f"Dyn-HaMR did not detect the tested hand — excluded from analysis."
        )

    # Compute anatomical/tracking QC before activity-based selection.
    all_candidate_metrics = [
        _candidate_slot_quality(
            i, pose_body, root_orient, trans, betas,
            ir_per_hand[i], mano_dir, fps)
        for i in range(K)
    ]
    candidate_metrics = [item for item in all_candidate_metrics
                         if item['slot_idx'] in candidates]
    passing = [item for item in candidate_metrics if item['qc_pass']]

    if not passing and strict_hand_qc:
        summary = _format_candidate_summary(candidate_metrics, hand_labels)
        raise ValueError(
            f"No eligible hand slot passed QC for {npz_path.stem}. "
            f"Expected={target_label!r} ({expected_hand_source}); {summary}"
        )

    selection_pool = passing if passing else candidate_metrics
    chosen = max(
        selection_pool,
        key=lambda item: (item['finger_activity'], item['wrist_path_m'])
    )
    active_idx = chosen['slot_idx']

    multi_slot_note = ""
    if len(candidates) > 1:
        multi_slot_note = (
            f" [WARN: {len(candidates)} eligible-side slots, chose idx="
            f"{active_idx} after QC by finger/wrist activity]"
        )
    if used_handedness_fallback:
        multi_slot_note += (
            f" [WARN: expected {target_label}, available={hand_labels}; "
            f"using QC fallback]"
        )

    active_label    = hand_labels[active_idx]
    is_right_active = bool(ir_per_hand[active_idx])
    handedness_match = target_label is None or active_label == target_label

    features = {
        'file':                  npz_path.stem,
        'feature_pipeline_version': FEATURE_PIPELINE_VERSION,
        'active_hand':           active_label,
        'active_slot_idx':       active_idx,
        'n_frames':              int(trans.shape[1]),
        'fps_used':              float(fps),
        'K_instances':           K,
        'hand_selection_method': f'{expected_hand_source}_qc_activity',
        'expected_hand':         target_label,
        'expected_hand_source':  expected_hand_source,
        'handedness_match':      bool(handedness_match),
        'multi_right_slot':      len(expected_candidates) > 1,
        'multiple_candidate_slots': K > 1,
        'multiple_eligible_slots': len(candidates) > 1,
        'hand_selection_qc_pass': bool(chosen['qc_pass']),
        'hand_selection_qc_reason': chosen['qc_reason'],
        'hand_selection_valid_fraction': chosen['valid_fraction'],
        'hand_selection_contiguous_fraction': chosen['contiguous_fraction'],
        'hand_selection_hand_length_m': chosen['hand_length_m'],
        'hand_selection_finger_activity': chosen['finger_activity'],
        'hand_selection_wrist_path_m': chosen['wrist_path_m'],
        'hand_selection_wrist_speed_p95_ms': chosen['wrist_speed_p95_ms'],
        'hand_selection_candidates': _format_candidate_summary(
            all_candidate_metrics, hand_labels),
    }

    print(f"  MANO FK: {active_label} ({'R' if is_right_active else 'L'})"
          f"  [K={K}, idx={active_idx}]{multi_slot_note}...")

    joints_21 = run_forward_kinematics(
        pose_body   = pose_body[active_idx],
        root_orient = root_orient[active_idx],
        trans       = trans[active_idx],
        betas       = betas[active_idx],
        is_right    = is_right_active,
        mano_dir    = mano_dir,
        batch_size  = batch_size,
    )

    hand_features = process_one_hand(
        joints_21   = joints_21,
        pose_body   = pose_body[active_idx],
        root_orient = root_orient[active_idx],
        hand_label  = active_label,
        fps         = fps,
    )
    features.update(hand_features)

    return features
# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------

def batch_process(npz_dir, output_csv, mano_dir,
                  fps=FPS, active_hand=None,
                  file_pattern='*.npz', batch_size=100,
                  verbose=True, strict_hand_qc=True):
    """
    Process all .npz files in a directory and save to CSV.

    Parameters
    ----------
    npz_dir      : str or Path
    output_csv   : str or Path
    mano_dir     : str or Path
    fps          : float
    active_hand  : 'left', 'right', or None
    file_pattern : str
    batch_size   : int
    verbose      : bool
    strict_hand_qc : bool
        Exclude recordings for which no eligible slot passes selection QC.

    Returns
    -------
    pd.DataFrame
    """
    npz_dir    = Path(npz_dir)
    output_csv = Path(output_csv)
    files      = sorted(npz_dir.glob(file_pattern))

    if not files:
        raise FileNotFoundError(f"No '{file_pattern}' files in {npz_dir}")

    if verbose:
        print(f"Found {len(files)} files in {npz_dir}\n")

    rows, errors = [], []

    for i, f in enumerate(files):
        if verbose:
            print(f"[{i+1}/{len(files)}] {f.name}")
        try:
            feat = compute_features_from_file(
                npz_path=f, mano_dir=mano_dir,
                fps=fps, active_hand=active_hand,
                batch_size=batch_size,
                strict_hand_qc=strict_hand_qc,
            )
            rows.append(feat)
            if verbose:
                print(f"  ✓ {feat['n_frames']} frames, "
                      f"hand={feat['active_hand']}, "
                      f"{len(feat)} features\n")
        except Exception as e:
            errors.append({'file': f.name, 'error': str(e)})
            if verbose:
                print(f"  ✗ ERROR: {e}\n")

    if not rows:
        raise RuntimeError("No files processed successfully.")

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

    # Never leave failed recordings only in transient console output.
    errors_csv = output_csv.with_name(f'{output_csv.stem}_errors.csv')
    pd.DataFrame(errors, columns=['file', 'error']).to_csv(
        errors_csv, index=False)

    if verbose:
        print(f"Saved {len(df)} rows × {len(df.columns)} features → {output_csv}")
        if errors:
            print(f"\n{len(errors)} file(s) failed:")
            for e in errors:
                print(f"  {e['file']}: {e['error']}")
            print(f"Error report saved to: {errors_csv}")

    return df
