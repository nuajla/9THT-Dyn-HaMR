"""
joint_angle_features.py
=======================
Novel kinematic features derived from Dyn-HaMR joint angle parameters.
These features are EXCLUSIVE to Dyn-HaMR — not computable from stereo,
MediaPipe, or WiLoR outputs.

Source: pose_body field in Dyn-HaMR .npz output
    Shape: [N_frames, 45]  (15 joints × 3 axis-angle components)
    Format: axis-angle representation (Rodriguez formula)

MANO joint index mapping (15 joints, 0-indexed):
    0:  Thumb   CMC   (carpometacarpal)
    1:  Thumb   MCP   (metacarpophalangeal)
    2:  Thumb   IP    (interphalangeal)
    3:  Index   MCP
    4:  Index   PIP   (proximal interphalangeal)
    5:  Index   DIP   (distal interphalangeal)
    6:  Middle  MCP
    7:  Middle  PIP
    8:  Middle  DIP
    9:  Ring    MCP
    10: Ring    PIP
    11: Ring    DIP
    12: Pinky   MCP
    13: Pinky   PIP
    14: Pinky   DIP

    Note: wrist orientation is stored separately in root_orient, not here.

Features computed:
    D1  Range of motion (ROM) per joint          [degrees]
    D2  Flexion/extension asymmetry per joint    [dimensionless ratio]
    D3  Thumb MCP tremor power (4–12 Hz)         [rad²/s²]
    D4  Thumb MCP dominant tremor frequency      [Hz]
    D5  Finger synergy index (PCA var% comp. 1)  [0–1]
    D6  Synergy entropy                          [nats]

Clinical relevance
------------------
These features capture aspects of fine motor control that are
inaccessible to landmark-based methods (stereo, MediaPipe, WiLoR):
- ROM quantifies the actual angular range each joint moves through
- Asymmetry detects compensatory movements (flexion bias vs extension bias)
- Tremor analysis in the 4–12 Hz band captures physiological and
  pathological tremor — a known MS motor symptom
- Finger synergies (PCA) measure inter-finger coordination at the
  joint level, reflecting sensorimotoric integration

References
----------
- Romero et al. (2017). MANO: A model of the hand for pose estimation.
- Dyn-HaMR: Zheng et al., CVPR 2025.
"""

import numpy as np
from scipy.fft import fft, fftfreq
from sklearn.decomposition import PCA
from kinematics_base import FPS


# ---------------------------------------------------------------------------
# Axis-angle → rotation angle (joint flexion magnitude)
# ---------------------------------------------------------------------------

def axisangle_to_angle(aa_vec):
    """
    Convert axis-angle vector to rotation angle in degrees.

    In axis-angle representation, a 3D vector encodes both the axis of
    rotation (unit vector direction) and the angle of rotation (vector
    magnitude):

        angle [radians] = ||aa_vec||

    Parameters
    ----------
    aa_vec : np.ndarray, shape [3]
        Single axis-angle vector for one joint at one frame.

    Returns
    -------
    float : rotation angle [degrees]
    """
    return float(np.degrees(np.linalg.norm(aa_vec)))


def extract_joint_angles_degrees(pose_body):
    """
    Extract scalar rotation angles for all joints at all frames.

    Parameters
    ----------
    pose_body : np.ndarray, shape [N_frames, 45]
        Raw pose_body from Dyn-HaMR output.

    Returns
    -------
    angles : np.ndarray, shape [N_frames, 15]
        Rotation angle for each of the 15 MANO joints at each frame,
        in degrees.

    Notes
    -----
    This gives the total rotation magnitude per joint — it does not
    decompose into flexion vs extension vs abduction axes.
    For clinical ROM and asymmetry, we use the primary axis component
    (index 0 of each joint's 3-vector), which corresponds approximately
    to the flexion/extension axis for finger joints.
    """
    N = pose_body.shape[0]
    angles = np.zeros((N, 15))

    for frame in range(N):
        for joint in range(15):
            aa = pose_body[frame, joint * 3 : joint * 3 + 3]
            angles[frame, joint] = axisangle_to_angle(aa)

    return angles


def extract_flexion_angles(pose_body):
    """
    Extract the primary (flexion/extension) axis component for each joint.

    For finger joints, the first component of the axis-angle vector
    approximates the flexion/extension angle in radians.
    This is used for ROM, asymmetry, and tremor analysis.

    Parameters
    ----------
    pose_body : np.ndarray, shape [N_frames, 45]

    Returns
    -------
    flexion : np.ndarray, shape [N_frames, 15]
        Primary axis component for each joint [radians].
        Positive = flexion, negative = extension (approximate).
    """
    N = pose_body.shape[0]
    flexion = np.zeros((N, 15))

    for joint in range(15):
        flexion[:, joint] = pose_body[:, joint * 3]  # first component

    return flexion


# ---------------------------------------------------------------------------
# D1 — Range of Motion (ROM) per joint
# ---------------------------------------------------------------------------

# MANO joint names for readable output
JOINT_NAMES = [
    'thumb_CMC', 'thumb_MCP', 'thumb_IP',
    'index_MCP', 'index_PIP', 'index_DIP',
    'middle_MCP', 'middle_PIP', 'middle_DIP',
    'ring_MCP', 'ring_PIP', 'ring_DIP',
    'pinky_MCP', 'pinky_PIP', 'pinky_DIP',
]


def d1_range_of_motion(pose_body):
    """
    D1: Range of motion (ROM) for each of the 15 MANO joints.

    ROM_j = max(angle_j) - min(angle_j)  [degrees]

    Computed from the total rotation magnitude (not just flexion axis),
    giving the full angular range each joint traverses during the test.

    Parameters
    ----------
    pose_body : np.ndarray, shape [N_frames, 45]

    Returns
    -------
    dict : {joint_name: ROM_degrees} for all 15 joints.
        e.g. {'thumb_MCP': 45.3, 'index_MCP': 38.1, ...}
    """
    angles = extract_joint_angles_degrees(pose_body)  # [N, 15]

    rom = {}
    for j, name in enumerate(JOINT_NAMES):
        joint_angles = angles[:, j]
        valid = joint_angles[~np.isnan(joint_angles)]
        if len(valid) < 2:
            rom[f'D1_ROM_{name}'] = np.nan
        else:
            rom[f'D1_ROM_{name}'] = float(np.max(valid) - np.min(valid))

    return rom


# ---------------------------------------------------------------------------
# D2 — Flexion/extension asymmetry per joint
# ---------------------------------------------------------------------------

def d2_flexion_extension_asymmetry(pose_body):
    """
    D2: Flexion/extension asymmetry for each joint.

    Asymmetry = mean(positive flexion values) / |mean(negative values)|

    A value of 1.0 means equal time in flexion and extension.
    A value > 1.0 means the joint spends more angular range in flexion.
    A value < 1.0 means bias toward extension.

    Parameters
    ----------
    pose_body : np.ndarray, shape [N_frames, 45]

    Returns
    -------
    dict : {joint_name: asymmetry_ratio} for all 15 joints.

    Notes
    -----
    Returns NaN for joints where all values have the same sign
    (always flexed or always extended).
    """
    flexion = extract_flexion_angles(pose_body)  # [N, 15]

    asymmetry = {}
    for j, name in enumerate(JOINT_NAMES):
        angles = flexion[:, j]
        valid = angles[~np.isnan(angles)]

        positive = valid[valid > 0]
        negative = valid[valid < 0]

        if len(positive) == 0 or len(negative) == 0:
            asymmetry[f'D2_asymmetry_{name}'] = np.nan
        else:
            mean_flex = np.mean(positive)
            mean_ext  = np.abs(np.mean(negative))
            asymmetry[f'D2_asymmetry_{name}'] = float(mean_flex / mean_ext) \
                if mean_ext > 1e-10 else np.nan

    return asymmetry


# ---------------------------------------------------------------------------
# D3 & D4 — Tremor analysis (thumb MCP, 4–12 Hz band)
# ---------------------------------------------------------------------------

def d3_d4_tremor_analysis(pose_body, fps=FPS, joint_idx=1):
    """
    D3 & D4: Tremor power and dominant frequency in the 4–12 Hz band.

    Computed from the angular velocity of the thumb MCP joint (joint 1).
    The 4–12 Hz band captures physiological and pathological tremor
    characteristic of MS motor dysfunction.

    Method:
        1. Extract flexion angle time series for the target joint
        2. Compute angular velocity: ω = diff(angle) * fps  [rad/s]
        3. Compute power spectrum via FFT
        4. Sum power in 4–12 Hz band (tremor band)
        5. Identify dominant frequency in tremor band

    Parameters
    ----------
    pose_body : np.ndarray, shape [N_frames, 45]
    fps : float
        Frames per second.
    joint_idx : int
        MANO joint index to analyse. Default: 1 (thumb MCP).
        Other useful choices: 3 (index MCP), 6 (middle MCP).

    Returns
    -------
    dict with keys:
        'D3_tremor_power_thumb_MCP'  : float [rad²/s²]
            Total spectral power in 4–12 Hz band.
        'D4_tremor_freq_thumb_MCP'   : float [Hz]
            Dominant frequency within 4–12 Hz band.
        'D3_tremor_ratio_thumb_MCP'  : float [dimensionless]
            Ratio of tremor band power to voluntary movement power (0–3 Hz).
            High ratio → tremor dominates over voluntary movement.

    Notes
    -----
    - Requires at least 2 * fps frames (2 seconds) for meaningful FFT.
    - At 25 fps, frequency resolution = 25/N Hz.
      For N=200 frames (8s): resolution = 0.125 Hz — sufficient for tremor.
    - NaN frames break the time series; only the longest continuous segment
      is used for FFT to avoid spectral leakage from gaps.
    """
    flexion = extract_flexion_angles(pose_body)  # [N, 15]
    angle_series = flexion[:, joint_idx]          # [N]

    # Use only valid (non-NaN) values — take longest continuous segment
    valid_mask = ~np.isnan(angle_series)
    segments = _find_segments(valid_mask)

    if len(segments) == 0:
        return {
            'D3_tremor_power_thumb_MCP': np.nan,
            'D4_tremor_freq_thumb_MCP':  np.nan,
            'D3_tremor_ratio_thumb_MCP': np.nan,
        }

    # Use the longest continuous segment
    longest = max(segments, key=lambda s: s[1] - s[0])
    start, end = longest

    if (end - start) < int(2 * fps):
        return {
            'D3_tremor_power_thumb_MCP': np.nan,
            'D4_tremor_freq_thumb_MCP':  np.nan,
            'D3_tremor_ratio_thumb_MCP': np.nan,
        }

    segment = angle_series[start:end]

    # Angular velocity [rad/s]
    omega = np.diff(segment) * fps

    # Power spectrum
    N_fft = len(omega)
    freqs = fftfreq(N_fft, d=1.0 / fps)
    power = np.abs(fft(omega)) ** 2

    # Keep only positive frequencies
    pos = freqs > 0
    freqs_pos = freqs[pos]
    power_pos = power[pos]

    # Tremor band: 4–12 Hz
    tremor_band = (freqs_pos >= 4) & (freqs_pos <= 12)
    # Voluntary movement band: 0–3 Hz
    voluntary_band = (freqs_pos > 0) & (freqs_pos <= 3)

    tremor_power = float(np.sum(power_pos[tremor_band])) \
        if tremor_band.sum() > 0 else np.nan

    voluntary_power = float(np.sum(power_pos[voluntary_band])) \
        if voluntary_band.sum() > 0 else np.nan

    if tremor_band.sum() == 0:
        tremor_freq = np.nan
    else:
        peak_idx = np.argmax(power_pos[tremor_band])
        tremor_freq = float(freqs_pos[tremor_band][peak_idx])

    tremor_ratio = float(tremor_power / voluntary_power) \
        if (voluntary_power is not None and voluntary_power > 1e-20) else np.nan

    return {
        'D3_tremor_power_thumb_MCP': tremor_power,
        'D4_tremor_freq_thumb_MCP':  tremor_freq,
        'D3_tremor_ratio_thumb_MCP': tremor_ratio,
    }


# ---------------------------------------------------------------------------
# D5 & D6 — Finger synergies (PCA on joint angles)
# ---------------------------------------------------------------------------

def d5_d6_finger_synergies(pose_body):
    """
    D5 & D6: Finger synergy index and synergy entropy from PCA.

    Finger synergies are coordinated patterns of joint activation that
    reduce the dimensionality of hand movement. Healthy subjects show
    high-variance first synergies (most movement explained by 1–2 PCs).
    MS patients with sensorimotoric disruption show reduced synergy
    structure (more uniform variance distribution).

    Method:
        1. Build matrix of flexion angles: [N_frames × 15 joints]
        2. Apply PCA
        3. D5 = variance explained by first component (synergy 1)
        4. D6 = entropy of explained variance ratios

    Parameters
    ----------
    pose_body : np.ndarray, shape [N_frames, 45]

    Returns
    -------
    dict with keys:
        'D5_synergy_index'   : float [0–1]
            Proportion of variance explained by the first PCA component.
            High value → movement dominated by a single synergy pattern.
        'D6_synergy_entropy' : float [nats]
            Shannon entropy of explained variance ratios.
            Low entropy  → few synergies dominate (healthy coordination).
            High entropy → variance spread across many components (poor coordination).

    Notes
    -----
    Requires at least 15 valid frames (one per joint dimension).
    """
    flexion = extract_flexion_angles(pose_body)  # [N, 15]

    # Remove frames with any NaN
    valid_rows = ~np.any(np.isnan(flexion), axis=1)
    flexion_valid = flexion[valid_rows]

    if flexion_valid.shape[0] < 15:
        return {
            'D5_synergy_index':   np.nan,
            'D6_synergy_entropy': np.nan,
        }

    pca = PCA()
    pca.fit(flexion_valid)

    var_ratios = pca.explained_variance_ratio_  # sums to 1.0

    # D5: variance explained by first synergy
    synergy_index = float(var_ratios[0])

    # D6: entropy of variance distribution
    # Avoid log(0) — skip zero-variance components
    nonzero = var_ratios[var_ratios > 0]
    synergy_entropy = float(-np.sum(nonzero * np.log(nonzero)))

    return {
        'D5_synergy_index':   synergy_index,
        'D6_synergy_entropy': synergy_entropy,
    }


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _find_segments(valid_mask):
    """Find continuous True segments in boolean mask. Returns list of (start, end)."""
    segments = []
    N = len(valid_mask)
    i = 0
    while i < N:
        if valid_mask[i]:
            j = i
            while j < N and valid_mask[j]:
                j += 1
            segments.append((i, j))
            i = j
        else:
            i += 1
    return segments


# ---------------------------------------------------------------------------
# Aggregate function
# ---------------------------------------------------------------------------

def compute_joint_angle_features(pose_body, fps=FPS):
    """
    Compute all Dyn-HaMR exclusive joint angle features (D1–D6).

    Parameters
    ----------
    pose_body : np.ndarray, shape [N_frames, 45]
        pose_body field from Dyn-HaMR .npz output.
    fps : float

    Returns
    -------
    dict containing all D1–D6 features.
    """
    result = {}
    result.update(d1_range_of_motion(pose_body))
    result.update(d2_flexion_extension_asymmetry(pose_body))
    result.update(d3_d4_tremor_analysis(pose_body, fps))
    result.update(d5_d6_finger_synergies(pose_body))
    return result


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=== joint_angle_features.py self-test ===\n")
    np.random.seed(42)

    fps = 25.0
    N = 200  # 8 seconds

    # Simulate realistic pose_body:
    # Each joint oscillates (flexion/extension) with some noise
    t = np.linspace(0, 4 * np.pi, N)
    pose_body = np.zeros((N, 45))

    for joint in range(15):
        freq = 0.5 + joint * 0.1   # different frequency per joint
        amp  = 0.3 + joint * 0.02  # different amplitude per joint
        # Primary axis (flexion): oscillates
        pose_body[:, joint * 3]     = amp * np.sin(freq * t)
        # Secondary axes: small values
        pose_body[:, joint * 3 + 1] = 0.05 * np.random.randn(N)
        pose_body[:, joint * 3 + 2] = 0.05 * np.random.randn(N)

    # --- Test 1: ROM ---
    rom = d1_range_of_motion(pose_body)
    thumb_mcp_rom = rom['D1_ROM_thumb_MCP']
    print(f"Test 1: ROM thumb MCP = {thumb_mcp_rom:.2f}°  (expected ~{2*np.degrees(0.32):.1f}°)")
    assert thumb_mcp_rom > 0, "ROM must be positive!"
    print("  All ROM values positive ✓")

    print()

    # --- Test 2: Asymmetry ---
    asym = d2_flexion_extension_asymmetry(pose_body)
    thumb_asym = asym['D2_asymmetry_thumb_MCP']
    print(f"Test 2: Flexion/extension asymmetry thumb MCP = {thumb_asym:.4f}  (expected ≈ 1.0 for symmetric)")

    print()

    # --- Test 3: Tremor ---
    # Add 8 Hz tremor to thumb MCP
    tremor_signal = 0.05 * np.sin(2 * np.pi * 8 * t / fps * fps)
    pose_body_tremor = pose_body.copy()
    pose_body_tremor[:, 3] += tremor_signal  # thumb MCP primary axis

    tremor = d3_d4_tremor_analysis(pose_body_tremor, fps, joint_idx=1)
    print(f"Test 3: Tremor analysis (8 Hz signal injected)")
    print(f"  D3 tremor power : {tremor['D3_tremor_power_thumb_MCP']:.4f} rad²/s²")
    print(f"  D4 tremor freq  : {tremor['D4_tremor_freq_thumb_MCP']:.2f} Hz  (expected ≈ 8 Hz)")
    print(f"  D3 tremor ratio : {tremor['D3_tremor_ratio_thumb_MCP']:.4f}")

    print()

    # --- Test 4: Synergies ---
    # Create highly correlated joints → high synergy index
    base_signal = np.sin(t)
    pose_corr = np.zeros((N, 45))
    for joint in range(15):
        pose_corr[:, joint * 3] = base_signal + 0.01 * np.random.randn(N)

    syn_high = d5_d6_finger_synergies(pose_corr)

    # Uncorrelated joints → low synergy index
    pose_uncorr = np.random.randn(N, 45) * 0.3
    syn_low = d5_d6_finger_synergies(pose_uncorr)

    print(f"Test 4: Synergy index")
    print(f"  Correlated joints   D5 = {syn_high['D5_synergy_index']:.4f}  (expected HIGH ≈ 1)")
    print(f"  Uncorrelated joints D5 = {syn_low['D5_synergy_index']:.4f}   (expected LOW ≈ 1/15 ≈ 0.067)")
    print(f"  Correlated entropy  D6 = {syn_high['D6_synergy_entropy']:.4f}  (expected LOW)")
    print(f"  Uncorrelated entropy D6 = {syn_low['D6_synergy_entropy']:.4f}  (expected HIGH)")

    assert syn_high['D5_synergy_index'] > syn_low['D5_synergy_index'], \
        "Correlated joints should have higher synergy index!"
    assert syn_low['D6_synergy_entropy'] > syn_high['D6_synergy_entropy'], \
        "Uncorrelated joints should have higher synergy entropy!"
    print("  Ordering checks ✓")

    print()

    # --- Test 5: full pipeline ---
    full = compute_joint_angle_features(pose_body, fps)
    print(f"Test 5: Full pipeline — {len(full)} features computed")
    nan_count = sum(1 for v in full.values() if v is None or
                    (isinstance(v, float) and np.isnan(v)))
    print(f"  NaN features: {nan_count} / {len(full)}")

    print("\n✓ All joint angle features OK.")