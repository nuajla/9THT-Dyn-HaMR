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
from pathlib import Path

from kinematics_base import (
    FPS, prepare_trajectory, smooth_trajectory, compute_derivatives
)
from spatial_features      import compute_spatial_features
from straightness_features import compute_straightness_features, t4_mean_segment_tortuosity
from velocity_features     import compute_velocity_features
from pause_features import compute_pause_features, PAUSE_ABSOLUTE_THRESHOLD, PAUSE_MIN_FRAMES_DYNHAMR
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

# ---------------------------------------------------------------------------
# Fingertip vertex indices
# Empirically verified on Dyn-HaMR MANO_RIGHT.pkl and MANO_LEFT.pkl
# Methodology: most distal vertex along finger axis from DIP joint
# Both hands share the same indices (mirror topology confirmed)
# Verified: April 2026
# ---------------------------------------------------------------------------
FINGERTIP_VERTEX_IDX = {
    'thumb':  554,   # DIP→tip = 25.3 mm
    'index':  320,   # DIP→tip = 25.0 mm
    'middle': 443,   # DIP→tip = 25.8 mm
    'ring':   671,   # DIP→tip = 21.0 mm
    'pinky':  744,   # DIP→tip = 35.1 mm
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

    Parameters
    ----------
    pose_body   : np.ndarray, shape [N, 15, 3] or [N, 45]
    root_orient : np.ndarray, shape [N, 3]
    trans       : np.ndarray, shape [N, 3]
    betas       : np.ndarray, shape [10]
    is_right    : bool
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
    model_file = mano_dir / ('MANO_RIGHT.pkl' if is_right else 'MANO_LEFT.pkl')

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


# ---------------------------------------------------------------------------
# Valid mask
# ---------------------------------------------------------------------------

def compute_valid_mask(points):
    """
    Mark frames as invalid if:
    - any coordinate is NaN
    - jump to next frame > 0.5 m (initialisation artefact)
    """
    N     = len(points)
    valid = ~np.any(np.isnan(points), axis=1)

    if N > 1:
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        for i in np.where(steps > 0.5)[0]:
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

    # Fingertip and wrist trajectories
    thumb_raw = joints_21[:, 4, :]   # THUMB_TIP  (landmark 4)
    index_raw = joints_21[:, 8, :]   # INDEX_TIP  (landmark 8)
    wrist_raw = joints_21[:, 0, :]   # WRIST      (landmark 0)

    # Valid masks per landmark
    valid_thumb = compute_valid_mask(thumb_raw)
    valid_index = compute_valid_mask(index_raw)

    # Interpolated (for spatial + straightness)
    thumb_interp, _ = prepare_trajectory(thumb_raw, valid_thumb)
    index_interp, _ = prepare_trajectory(index_raw, valid_index)

    # Smoothed (for velocity, pause, stability)
    all_valid    = np.ones(len(thumb_raw), dtype=bool)
    thumb_smooth = smooth_trajectory(thumb_interp, all_valid)
    index_smooth = smooth_trajectory(index_interp, all_valid)

    # Hand length: wrist → middle MCP (landmark 9), for normalisation
    # Computed on full trajectory (not test-bounded) for stability
    middle_mcp  = joints_21[:, 9, :]
    hl_vals     = np.linalg.norm(middle_mcp[valid_thumb] - wrist_raw[valid_thumb], axis=1)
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

    for k, v in compute_straightness_features(thumb_interp, valid_thumb).items():
        features[f'{p}_thumb_{k}'] = v

    for k, v in compute_velocity_features(thumb_smooth, fps).items():
        features[f'{p}_thumb_{k}'] = v

    # Trajectory is already restricted to [test_start:test_end]
    # so pass full segment boundaries (0, len) to pause features
    seg_len_thumb = len(thumb_smooth)
    for k, v in compute_pause_features(
            thumb_smooth, fps,
            min_frames=PAUSE_MIN_FRAMES_DYNHAMR,
            absolute_threshold=PAUSE_ABSOLUTE_THRESHOLD,
            test_start=0, test_end=seg_len_thumb).items():
        features[f'{p}_thumb_{k}'] = v

    # T4: local segment tortuosity (per movement between pauses)
    from kinematics_base import compute_derivatives as _cd
    thumb_speed_active = np.nan_to_num(_cd(thumb_smooth, fps)['velocity_mag'], nan=0.0)
    thumb_pauses, _ = detect_pauses(
        thumb_speed_active, fps,
        min_frames=PAUSE_MIN_FRAMES_DYNHAMR,
        absolute_threshold=PAUSE_ABSOLUTE_THRESHOLD)
    for k, v in t4_mean_segment_tortuosity(thumb_interp, thumb_pauses).items():
        features[f'{p}_thumb_{k}'] = v

    for k, v in compute_stability_features(thumb_smooth, fps).items():
        features[f'{p}_thumb_{k}'] = v

    # ------------------------------------------------------------------
    # INDEX — S1-S4, T1-T3, H1-H2, P1-P3, R1-R2
    # ------------------------------------------------------------------
    for k, v in compute_spatial_features(index_interp, valid_index, fps).items():
        features[f'{p}_index_{k}'] = v

    for k, v in compute_straightness_features(index_interp, valid_index).items():
        features[f'{p}_index_{k}'] = v

    for k, v in compute_velocity_features(index_smooth, fps).items():
        features[f'{p}_index_{k}'] = v

    seg_len_index = len(index_smooth)
    for k, v in compute_pause_features(
            index_smooth, fps,
            min_frames=PAUSE_MIN_FRAMES_DYNHAMR,
            absolute_threshold=PAUSE_ABSOLUTE_THRESHOLD,
            test_start=0, test_end=seg_len_index).items():
        features[f'{p}_index_{k}'] = v

    # T4: local segment tortuosity for index (same pause boundaries as thumb)
    for k, v in t4_mean_segment_tortuosity(index_interp, thumb_pauses).items():
        features[f'{p}_index_{k}'] = v

    for k, v in compute_stability_features(index_smooth, fps).items():
        features[f'{p}_index_{k}'] = v

    # ------------------------------------------------------------------
    # COORDINATION thumb–index — K1-K3
    # ------------------------------------------------------------------
    for k, v in compute_coordination_features(
            thumb_interp, index_interp,
            thumb_smooth, index_smooth, fps).items():
        features[f'{p}_coord_{k}'] = v

    # ------------------------------------------------------------------
    # Dyn-HaMR exclusive: joint angles D1-D6
    # ------------------------------------------------------------------
    for k, v in compute_joint_angle_features(pose_body, fps).items():
        features[f'{p}_{k}'] = v

    # ------------------------------------------------------------------
    # Dyn-HaMR exclusive: wrist orientation O1-O4
    # Pass test boundaries so O2 drift is computed on active period only
    # ------------------------------------------------------------------
    for k, v in compute_orientation_features(
            root_orient, fps).items():
        features[f'{p}_{k}'] = v
    
    for k, v in compute_sparc_features(thumb_interp, index_interp, fps).items():
        features[f'{p}_{k}'] = v
    
    # Digit Independence Index (DII)
    for k, v in compute_digit_independence_features(pose_body, fps).items():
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
            hand_length=hand_length).items():
        features[f'{p}_grasp_{k}'] = v

    for k, v in compute_fatigue_features(thumb_smooth, fps).items():
        features[f'{p}_thumb_{k}'] = v

    for k, v in compute_fatigue_features(index_smooth, fps).items():
        features[f'{p}_index_{k}'] = v
        
    return features
    


# ---------------------------------------------------------------------------
# Top-level: one file
# ---------------------------------------------------------------------------

def compute_features_from_file(npz_path, mano_dir, fps=FPS,
                                active_hand=None, batch_size=100):
    """
    Compute all features from a single raw Dyn-HaMR .npz file.

    Active-hand selection
    ---------------------
    Per data collection protocol, ALL patients in this dataset performed the
    9HPT with their RIGHT hand, except for patient_005 (left). The right-hand
    slot is selected deterministically from Dyn-HaMR's `is_right` field.

    If `active_hand` is explicitly provided ('left' or 'right'), it overrides
    the protocol. If `active_hand=None`, the protocol rule applies:
      - patient_005 -> left slot
      - everyone else -> right slot
      - if the required slot is missing, the patient is excluded (ValueError)

    Parameters
    ----------
    npz_path    : str or Path
    mano_dir    : str or Path  — dir with MANO_RIGHT.pkl / MANO_LEFT.pkl
    fps         : float
    active_hand : 'left', 'right', or None
    batch_size  : int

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

    if active_hand is not None:
        # Explicit override (e.g. for sensitivity analyses)
        target_label = active_hand
    else:
        # Apply protocol rule
        is_left_tested = any(p in patient_id for p in LEFT_TESTED_PATIENTS)
        target_label = 'left' if is_left_tested else 'right'

    candidates = [i for i, l in hand_labels.items() if l == target_label]

    if not candidates:
        available = {i: hand_labels[i] for i in range(K)}
        raise ValueError(
            f"Required hand '{target_label}' not found in {npz_path.stem}. "
            f"Available slots: {available}. "
            f"Dyn-HaMR did not detect the tested hand — excluded from analysis."
        )

    # If multiple slots have the target handedness (rare; tracker may have
    # re-identified the same physical hand under two IDs), pick the slot
    # with the highest finger activity. This is a defensive fallback only.
    if len(candidates) > 1:
        finger_activities = []
        for i in candidates:
            pose_flat = pose_body[i].reshape(pose_body.shape[1], -1)
            valid_mask = ~np.any(np.isnan(pose_flat), axis=1)
            if valid_mask.sum() < 10:
                finger_activities.append(0.0)
            else:
                finger_activities.append(
                    float(pose_flat[valid_mask].std(axis=0).mean()))
        active_idx = candidates[int(np.argmax(finger_activities))]
        multi_slot_note = (
            f" [WARN: {len(candidates)} slots with is_right={target_label=='right'}, "
            f"chose idx={active_idx} by finger activity]")
    else:
        active_idx = candidates[0]
        multi_slot_note = ""

    active_label    = hand_labels[active_idx]
    is_right_active = bool(ir_per_hand[active_idx])

    features = {
        'file':                  npz_path.stem,
        'active_hand':           active_label,
        'active_slot_idx':       active_idx,
        'n_frames':              int(trans.shape[1]),
        'K_instances':           K,
        'hand_selection_method': 'protocol' if active_hand is None else 'explicit',
        'multi_right_slot':      len(candidates) > 1,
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
                  verbose=True):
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

    if verbose:
        print(f"Saved {len(df)} rows × {len(df.columns)} features → {output_csv}")
        if errors:
            print(f"\n{len(errors)} file(s) failed:")
            for e in errors:
                print(f"  {e['file']}: {e['error']}")

    return df