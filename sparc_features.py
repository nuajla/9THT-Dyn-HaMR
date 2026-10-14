"""
sparc_features.py
=================
Spectral Arc Length (SPARC) smoothness metric — Dyn-HaMR exclusive module.

Implements the MODIFIED SPARC measure from:
    Balasubramanian S., Melendez-Calderon A., Roby-Brami A., Burdet E. (2015).
    On the analysis of movement smoothness. Journal of NeuroEngineering and
    Rehabilitation, 12, 112. https://doi.org/10.1186/s12984-015-0090-9

Reference implementation:
    https://github.com/siva82kb/SPARC (author's canonical Python code)

Why MODIFIED (2015) instead of original (2012):
    - The original SPARC is sensitive to temporal scaling: a movement v(t)
      and v(at) yield different smoothness values for any a ≠ 1.
    - In 9HPT context, a patient with EDSS 4 (≈45s test) and a patient with
      EDSS 0 (≈18s test) would have SPARC values confounded by duration.
    - The 2015 version adds an adaptive frequency cutoff (amplitude threshold
      amp_th=0.05) that integrates only over the frequency range where the
      signal has meaningful energy, making SPARC duration-invariant.
    - All modern clinical SPARC papers (Beck et al. 2018 Parkinson,
      Saes et al. 2022 stroke, etc.) use the 2015 modified version.

Why SPARC in addition to jerk (H2 in Zajc et al.):
    - Jerk depends on movement duration → hard to compare across patients
      who complete 9HPT in different times.
    - SPARC is dimensionless and duration-independent (in 2015 version)
      → directly comparable across patients.
    - Expected range for typical clinical signals:
        - Healthy reach-to-grasp:   approx -1.4 to -2.5
        - Mild impairment (MS, mild PD):  approx -3 to -5
        - Severe impairment:        approx -5 to -10

Note on use in 9HPT:
    SPARC was originally validated for SINGLE discrete movements (e.g. one
    reach-to-grasp). 9HPT is a sequence of ~18 sub-movements (9 reach-pick
    + 9 reach-place). Computing SPARC over the full trial is a deliberate
    methodological choice that yields a global "task smoothness" indicator
    rather than the canonical per-movement SPARC. This should be discussed
    in the thesis. An alternative would be per-segment SPARC followed by
    averaging (cf. Melendez-Calderon et al. 2021).

Outputs (prefix added by process_one_hand):
    sparc_thumb     : SPARC of thumb fingertip trajectory
    sparc_index     : SPARC of index fingertip trajectory
    sparc_mean      : mean SPARC across thumb and index (summary metric)
    sparc_asymmetry : |sparc_thumb - sparc_index| — unequal smoothness
                      between fingers is a cortical MS marker
"""

import numpy as np


# Parameters from canonical reference implementation (siva82kb/SPARC)
_SPARC_FC_HZ       = 10.0   # initial low-pass cutoff
_SPARC_AMP_TH      = 0.05   # adaptive cutoff: amplitude threshold (5% of max)
_SPARC_PADLEVEL    = 4      # zero-padding factor (nfft = 2^(ceil(log2(N)) + 4))
_SPARC_MIN_SAMPLES = 16     # minimum samples needed (~0.6 s at 25 fps)


def _sparc_from_speed(speed_1d: np.ndarray,
                       fps: float,
                       fc: float = _SPARC_FC_HZ,
                       amp_th: float = _SPARC_AMP_TH,
                       padlevel: int = _SPARC_PADLEVEL) -> float:
    """
    Compute the modified SPARC (Balasubramanian 2015) from a 1D speed signal.

    This is the core SPARC algorithm. It expects a scalar speed profile,
    NOT a 3D trajectory. Use this function directly when:
        (a) validating against the canonical reference (Gaussian test case),
        (b) computing SPARC from non-positional signals (e.g. angular
            velocity magnitude from Dyn-HaMR pose_body).

    For 3D trajectories, use _sparc_single() instead, which is a thin
    wrapper that first converts trajectory → speed via numerical
    differentiation and then calls this function.

    Parameters
    ----------
    speed_1d : np.ndarray, shape [N]
        Scalar speed signal (any non-negative units, will be normalised
        internally by max amplitude of its spectrum). Balasubramanian
        explicitly recommends using RAW (unsmoothed) speed because SPARC
        is inherently noise-robust through frequency-domain analysis;
        pre-smoothing artificially inflates smoothness.
    fps : float
        Sampling frequency in Hz.
    fc : float
        Initial low-pass cutoff in Hz (default 10 Hz, per reference).
        Removes high-frequency noise before adaptive cutoff search.
    amp_th : float
        Amplitude threshold (default 0.05 = 5% of max normalised
        spectrum). This implements the adaptive cutoff that makes
        SPARC duration-invariant — the key modification of the 2015
        version vs the 2012 original.
    padlevel : int
        Zero-padding factor (default 4 → nfft = 16 * next_pow_2(N)).
        Improves frequency resolution for the adaptive cutoff search.

    Returns
    -------
    float
        SPARC value (always negative; more negative = less smooth).
        np.nan if signal too short or degenerate.

    Notes
    -----
    Reference implementation (siva82kb/SPARC, smoothness.py, function `sparc`):
        nfft = int(pow(2, np.ceil(np.log2(len(movement))) + padlevel))
        f    = np.arange(0, fs, fs / nfft)
        Mf   = abs(np.fft.fft(movement, nfft))
        Mf   = Mf / max(Mf)
        fc_inx = ((f <= fc) * 1).nonzero()
        f_sel  = f[fc_inx]; Mf_sel = Mf[fc_inx]
        inx = ((Mf_sel >= amp_th) * 1).nonzero()[0]
        fc_inx = range(inx[0], inx[-1] + 1)
        f_sel  = f_sel[fc_inx]; Mf_sel = Mf_sel[fc_inx]
        new_sal = -sum(sqrt(pow(diff(f_sel)/(f_sel[-1]-f_sel[0]), 2)
                            + pow(diff(Mf_sel), 2)))
    """
    N = len(speed_1d)
    if N < _SPARC_MIN_SAMPLES:
        return np.nan

    # Guard against degenerate (all-zero or constant) signals
    if np.nanmax(speed_1d) < 1e-9 or np.nanstd(speed_1d) < 1e-9:
        return np.nan

    # 1) Zero-pad to next power of 2, then multiply by 2^padlevel
    #    for higher spectral resolution (needed for adaptive cutoff).
    nfft = int(2 ** (np.ceil(np.log2(N)) + padlevel))

    # 2) Frequency axis (full spectrum, 0 to fs)
    freqs = np.fft.rfftfreq(nfft, d=1.0/fps)

    # 3) Amplitude spectrum, normalised by its MAXIMUM (not by DC bin!).
    #    Dividing by max ensures Mf is bounded in [0, 1] so the adaptive
    #    amplitude threshold (amp_th = 0.05) is meaningful.
    Mf = np.abs(np.fft.rfft(speed_1d, nfft))
    max_Mf = np.max(Mf)
    if max_Mf < 1e-12:
        return np.nan
    Mf = Mf / max_Mf

    # 4) First (fixed) cutoff: low-pass at fc Hz.
    #    Removes obvious high-frequency noise before adaptive search.
    lp_mask = freqs <= fc
    f_sel  = freqs[lp_mask]
    Mf_sel = Mf[lp_mask]

    if len(f_sel) < 4:
        return np.nan

    # 5) Adaptive cutoff (the 2015 modification): keep only the range
    #    from the first to the LAST frequency where spectrum >= amp_th.
    #    Beyond the last such frequency, the signal is just noise and
    #    contributes spurious arc length.
    above_th = np.where(Mf_sel >= amp_th)[0]
    if len(above_th) < 2:
        return np.nan

    start_idx = above_th[0]
    end_idx   = above_th[-1] + 1   # inclusive of last index
    f_sel  = f_sel[start_idx:end_idx]
    Mf_sel = Mf_sel[start_idx:end_idx]

    # 6) Arc length of (f, Mf) curve with frequency axis NORMALISED to [0, 1].
    #    This makes SPARC dimensionless and independent of the absolute
    #    frequency range — both are necessary for cross-subject comparison.
    f_range = f_sel[-1] - f_sel[0]
    if f_range < 1e-9:
        return np.nan

    df_norm = np.diff(f_sel) / f_range
    dM      = np.diff(Mf_sel)
    sparc_value = -float(np.sum(np.sqrt(df_norm ** 2 + dM ** 2)))

    return sparc_value


def _sparc_single(trajectory_3d: np.ndarray,
                   fps: float,
                   use_smooth_input: bool = False) -> float:
    """
    Compute the modified SPARC for a single 3D trajectory.

    Wraps _sparc_from_speed(): converts 3D positions to scalar speed
    via central-difference differentiation, then applies the SPARC
    algorithm.

    Parameters
    ----------
    trajectory_3d : np.ndarray, shape [N, 3]
        3D fingertip trajectory in metres (or any consistent unit;
        SPARC is amplitude-invariant after spectrum normalisation).
    fps : float
        Frames per second.
    use_smooth_input : bool
        If False (default, recommended): assume `trajectory_3d` is RAW
        (or only lightly interpolated). SPARC is designed for raw signals
        and pre-smoothing biases it towards more-smooth values.
        If True: caller has already smoothed the trajectory. This is the
        non-canonical mode; use only for direct comparison with metrics
        that require smoothed input (e.g. jerk H2 in Zajc et al.).

    Returns
    -------
    float
        SPARC value, or np.nan if degenerate.
    """
    trajectory_3d = np.asarray(trajectory_3d, dtype=float)
    valid = np.all(np.isfinite(trajectory_3d), axis=1)
    best_start = best_end = start = 0
    for i, is_valid in enumerate(np.r_[valid, False]):
        if is_valid:
            continue
        if i - start > best_end - best_start:
            best_start, best_end = start, i
        start = i + 1
    trajectory_3d = trajectory_3d[best_start:best_end]
    N = len(trajectory_3d)
    if N < _SPARC_MIN_SAMPLES:
        return np.nan

    # 3D velocity via central differences; then scalar speed magnitude.
    velocity = np.gradient(trajectory_3d, 1.0 / fps, axis=0)   # [N, 3]
    speed    = np.linalg.norm(velocity, axis=1)                # [N]

    return _sparc_from_speed(speed, fps)


def compute_sparc_features(thumb_traj: np.ndarray,
                            index_traj: np.ndarray,
                            fps: float,
                            use_smooth_input: bool = False) -> dict:
    """
    Compute SPARC smoothness features for thumb and index fingertips.

    Called from process_one_hand() in compute_all_features.py.

    Parameters
    ----------
    thumb_traj : np.ndarray, shape [N, 3]
        Thumb fingertip trajectory (restricted to [test_start:test_end]).
        Pass RAW or only-interpolated trajectory (not Savitzky-Golay
        smoothed) — see use_smooth_input parameter.
    index_traj : np.ndarray, shape [N, 3]
        Index fingertip trajectory (same time window).
    fps : float
        Frames per second.
    use_smooth_input : bool
        Forwarded to _sparc_single. Default False = canonical (raw input).

    Returns
    -------
    dict with keys:
        sparc_thumb     : SPARC of thumb trajectory
        sparc_index     : SPARC of index trajectory
        sparc_mean      : mean over thumb and index (NaN-safe)
        sparc_asymmetry : absolute difference |thumb - index|
    """
    s_thumb = _sparc_single(thumb_traj, fps, use_smooth_input=use_smooth_input)
    s_index = _sparc_single(index_traj, fps, use_smooth_input=use_smooth_input)

    # Mean (only over non-NaN values)
    valid = [v for v in (s_thumb, s_index) if not np.isnan(v)]
    s_mean = float(np.mean(valid)) if valid else np.nan

    # Asymmetry: only defined if both values are valid.
    # High asymmetry can reflect lateralised cortical MS lesions.
    if not np.isnan(s_thumb) and not np.isnan(s_index):
        s_asym = float(abs(s_thumb - s_index))
    else:
        s_asym = np.nan

    return {
        'sparc_thumb':     s_thumb,
        'sparc_index':     s_index,
        'sparc_mean':      s_mean,
        'sparc_asymmetry': s_asym,
    }
