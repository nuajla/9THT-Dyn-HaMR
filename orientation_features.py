"""
orientation_features.py
=======================
Novel kinematic features derived from Dyn-HaMR wrist orientation parameters.
These features are EXCLUSIVE to Dyn-HaMR — not computable from stereo,
MediaPipe, or WiLoR outputs.

Source: root_orient field in Dyn-HaMR .npz output
    Shape: [N_frames, 3]  (axis-angle representation of wrist orientation)
    Meaning: global orientation of the hand/wrist in world coordinates

Features computed:
    O1  Wrist orientation stability     [degrees — std of Euler angles]
    O2  Wrist orientation drift         [degrees — total change over test]
    O3  Mean wrist rotation speed       [degrees/s]
    O4  CV of wrist rotation speed      [dimensionless]

Clinical relevance
------------------
The wrist orientation (root_orient) captures how the hand is held and
rotated in 3D space throughout the test. This is fundamentally different
from finger movement — it reflects proximal motor control and postural
stability of the wrist/forearm.

In MS patients:
- Cerebellar involvement leads to postural instability of the wrist
  (high O1 — orientation fluctuates)
- Motor fatigue during the test causes progressive drift in wrist angle
  (high O2 — orientation drifts from start to end)
- Impaired motor control leads to irregular wrist rotation speed (high O4)

None of these features are accessible from stereo or landmark-based methods
because those systems only track fingertip positions, not hand orientation.

References
----------
- Romero et al. (2017). MANO: A model of the hand for pose estimation.
- Dyn-HaMR: Zheng et al., CVPR 2025.
- Karcher mean on SO(3): Moakher (2002), SIAM J. Matrix Anal. Appl.
"""

"""
orientation_features.py — verzija z avtomatsko detekcijo veljavnega okna

Glavne spremembe glede na prejsnjo verzijo:
  1. Avtomatska detekcija "stabilnega" temporalnega okna na podlagi geodetske
     kotne hitrosti (prag 500 stopinj/s). S tem se izognemo Dyn-HaMR
     inicializacijskim/de-inicializacijskim artefaktom, ki sicer napihnejo
     vse orientacijske metrike.
  2. Karcher (Frechet) mean rotacij za O1 in O2 sidra — matematicno
     pravilen pristop na SO(3) namesto mediane axis-angle komponent.
  3. Vse O1-O4 metrike se racunajo SAMO na detektiranem veljavnem oknu.
  4. Diagnosticni stolpci, ki omogocajo preveritev, koliko sekvence je
     izlocene in zakaj.

Vhod: root_orient shape (N, 3) — axis-angle rotacija (smer = os, dolzina = kot
v radianih) za N zaporednih frameov ENE roke (predhodno izbrane v
compute_features_from_file).

Avtor: za Ajlino magistrsko nalogo, junij 2026.
"""

import numpy as np


def axisangle_to_rotmat(aa):
    """Axis-angle (3-vector) -> rotacijska matrika (3x3) preko Rodriguesa."""
    angle = float(np.linalg.norm(aa))
    if angle < 1e-10:
        return np.eye(3)
    axis = aa / angle
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0]
    ])
    return np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * (K @ K)
 
 
def rotmat_to_axisangle(R):
    """Rotacijska matrika -> axis-angle (numericno stabilna)."""
    cos_a = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    angle = float(np.arccos(cos_a))
    if angle < 1e-10:
        return np.zeros(3)
    if np.pi - angle < 1e-6:
        eigvals, eigvecs = np.linalg.eig(R)
        idx = int(np.argmin(np.abs(eigvals - 1.0)))
        axis = np.real(eigvecs[:, idx])
        axis = axis / np.linalg.norm(axis)
        return axis * angle
    axis = np.array([
        R[2, 1] - R[1, 2],
        R[0, 2] - R[2, 0],
        R[1, 0] - R[0, 1]
    ]) / (2.0 * np.sin(angle))
    return axis * angle
 
 
def geodesic_angle(R1, R2):
    """Geodetska razdalja med dvema rotacijama na SO(3), v STOPINJAH."""
    R_rel = R1.T @ R2
    cos_a = float(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_a)))
 
 
def mean_rotation(rotations_aa, n_iter=15, tol=1e-7):
    """Karcher / Frechet mean rotacij na SO(3)."""
    rotations_aa = np.atleast_2d(rotations_aa)
    M = len(rotations_aa)
    if M == 0:
        return np.eye(3)
    if M == 1:
        return axisangle_to_rotmat(rotations_aa[0])
 
    R_mean = axisangle_to_rotmat(rotations_aa[0])
    for _ in range(n_iter):
        delta_sum = np.zeros(3)
        for aa in rotations_aa:
            R_i = axisangle_to_rotmat(aa)
            delta_sum += rotmat_to_axisangle(R_mean.T @ R_i)
        delta_mean = delta_sum / M
        if np.linalg.norm(delta_mean) < tol:
            break
        R_mean = R_mean @ axisangle_to_rotmat(delta_mean)
    return R_mean
 
 
# ---------------------------------------------------------------------------
# Kotna hitrost in detekcija veljavnega okna (POPRAVEK)
# ---------------------------------------------------------------------------
 
def compute_rotation_speed(root_orient, fps=25.0):
    """Geodetska kotna hitrost med zaporednimi frami, v stopinjah/s."""
    N = len(root_orient)
    if N < 2:
        return np.array([])
    omega = np.zeros(N - 1)
    for t in range(N - 1):
        R1 = axisangle_to_rotmat(root_orient[t])
        R2 = axisangle_to_rotmat(root_orient[t + 1])
        omega[t] = geodesic_angle(R1, R2) * fps
    return omega
 
 
def detect_valid_window(root_orient, fps=25.0,
                        max_angular_velocity_dps=500.0,
                        min_stable_frames=10,
                        early_region_frac=0.30,
                        late_region_frac=0.30):
    """
    POPRAVLJENA logika detekcije veljavnega okna.
 
    Najprej poisce VSE skoke (omega >= prag) v sekvenci. Nato:
      - first_stable = (zadnji skok v ZGODNJI regiji) + min_stable_frames
      - last_stable  = (prvi skok v POZNI regiji) - min_stable_frames
    Ce ni skokov v zgodnji/pozni regiji, ustrezno mejo ne premakne.
    Skoki v sredini sekvence NE vplivajo na meje (verjetno legitimni gibi).
 
    Parametri:
      max_angular_velocity_dps : prag (default 500 dps)
      min_stable_frames        : buffer po skoku (default 10 = 0.4s pri 25 FPS)
      early_region_frac        : prvih X% sekvence steje kot "zgodnja"
      late_region_frac         : zadnjih X% sekvence steje kot "pozna"
 
    Vrne (first_stable_frame, last_stable_frame) v indeksih root_orient,
    ali (None, None) ce ni veljavnega okna.
    """
    N = len(root_orient)
    if N < min_stable_frames + 2:
        return None, None
 
    omega = compute_rotation_speed(root_orient, fps)
    n_omega = len(omega)
 
    spike_indices = np.where(omega >= max_angular_velocity_dps)[0]
 
    early_cutoff = int(early_region_frac * n_omega)
    late_cutoff = int((1.0 - late_region_frac) * n_omega)
 
    # first_stable: po zadnjem skoku v zgodnji regiji + buffer
    early_spikes = spike_indices[spike_indices < early_cutoff]
    if len(early_spikes) > 0:
        # omega[k] povezuje frame k in frame k+1; po skoku zacnemo od k+2,
        # potem se dodatno min_stable_frames buffer
        first_stable = int(early_spikes[-1]) + 1 + min_stable_frames
    else:
        first_stable = 0
 
    # last_stable: pred prvim skokom v pozni regiji - buffer
    late_spikes = spike_indices[spike_indices >= late_cutoff]
    if len(late_spikes) > 0:
        last_stable = int(late_spikes[0]) - min_stable_frames
    else:
        last_stable = N - 1
 
    # Sanity check
    if last_stable - first_stable < min_stable_frames:
        return None, None
    if first_stable < 0 or last_stable >= N:
        return None, None
 
    return first_stable, last_stable
 
 
# ---------------------------------------------------------------------------
# Glavna funkcija (nespremenjena glede na verzijo 2)
# ---------------------------------------------------------------------------
 
def compute_orientation_features(root_orient, fps=25.0,
                                 anchor_frames=5,
                                 max_angular_velocity_dps=500.0,
                                 min_stable_frames=10,
                                 early_region_frac=0.30,
                                 late_region_frac=0.30):
    """
    Izracuna O1-O4 z avtomatsko detekcijo veljavnega temporalnega okna.
 
    Izhod: slovar z O1-O4 vrednostmi + diagnostiko.
    Za dokumentacijo polj glej verzijo 2.
 
    Dodatni diagnosticni stolpci:
      _n_spikes_total          : skupno st. detektiranih skokov
      _n_spikes_early          : skoki v zgodnji regiji
      _n_spikes_late           : skoki v pozni regiji
      _n_spikes_middle         : skoki v sredinski regiji (ne premaknejo meja)
    """
    root_orient = np.asarray(root_orient, dtype=float)
    N_total = len(root_orient)
 
    out = {
        'O1_orientation_stability': np.nan,
        'O1_orientation_dispersion_mean': np.nan,
        'O2_orientation_drift': np.nan,
        'O3_mean_rotation_speed': np.nan,
        'O3_median_rotation_speed': np.nan,
        'O4_rotation_speed_cv': np.nan,
        'O4_robust_cv': np.nan,
        '_valid_window_start_frame': np.nan,
        '_valid_window_end_frame': np.nan,
        '_valid_window_duration_s': np.nan,
        '_total_duration_s': N_total / fps if N_total > 0 else np.nan,
        '_fraction_excluded': np.nan,
        '_max_omega_excluded_dps': np.nan,
        '_max_omega_valid_dps': np.nan,
        '_n_spikes_total': np.nan,
        '_n_spikes_early': np.nan,
        '_n_spikes_late': np.nan,
        '_n_spikes_middle': np.nan,
    }
 
    if N_total < min_stable_frames + 2:
        return out
 
    # Predhodna analiza skokov za diagnostiko
    omega_all = compute_rotation_speed(root_orient, fps)
    n_omega = len(omega_all)
    spike_idx = np.where(omega_all >= max_angular_velocity_dps)[0]
    early_cut = int(early_region_frac * n_omega)
    late_cut = int((1.0 - late_region_frac) * n_omega)
 
    out['_n_spikes_total'] = int(len(spike_idx))
    out['_n_spikes_early'] = int((spike_idx < early_cut).sum())
    out['_n_spikes_late'] = int((spike_idx >= late_cut).sum())
    out['_n_spikes_middle'] = int(((spike_idx >= early_cut) & (spike_idx < late_cut)).sum())
 
    # Detekcija veljavnega okna
    first, last = detect_valid_window(
        root_orient, fps,
        max_angular_velocity_dps=max_angular_velocity_dps,
        min_stable_frames=min_stable_frames,
        early_region_frac=early_region_frac,
        late_region_frac=late_region_frac,
    )
    if first is None:
        return out
 
    ro_valid = root_orient[first : last + 1]
    n_valid = len(ro_valid)
    omega_valid = compute_rotation_speed(ro_valid, fps)

    # Remove non-finite frames and both endpoints of every implausible
    # rotation-speed spike, including spikes in the middle of the recording.
    clean_frames = np.all(np.isfinite(ro_valid), axis=1)
    local_spikes = np.where(
        ~np.isfinite(omega_valid) | (omega_valid >= max_angular_velocity_dps)
    )[0]
    clean_frames[local_spikes] = False
    clean_frames[np.minimum(local_spikes + 1, n_valid - 1)] = False
    ro_clean = ro_valid[clean_frames]
    omega_clean = omega_valid[
        np.isfinite(omega_valid) & (omega_valid < max_angular_velocity_dps)
    ]

    if len(ro_clean) < max(2, anchor_frames):
        return out
 
    out['_valid_window_start_frame'] = int(first)
    out['_valid_window_end_frame'] = int(last)
    out['_valid_window_duration_s'] = n_valid / fps
    out['_fraction_excluded'] = 1.0 - n_valid / N_total
 
    excluded_mask = np.ones(len(omega_all), dtype=bool)
    if last > first:
        excluded_mask[first : last] = False
    if excluded_mask.any():
        out['_max_omega_excluded_dps'] = float(np.max(omega_all[excluded_mask]))
    if len(omega_clean) > 0:
        out['_max_omega_valid_dps'] = float(np.max(omega_clean))
 
    # O1: Karcher mean + dispersion
    R_mean = mean_rotation(ro_clean)
    geod_dists = np.array([
        geodesic_angle(R_mean, axisangle_to_rotmat(aa))
        for aa in ro_clean
    ])
    out['O1_orientation_stability'] = float(np.std(geod_dists))
    out['O1_orientation_dispersion_mean'] = float(np.mean(geod_dists))
 
    # O2: drift med Karcher mean sidrnih oken
    k = max(1, min(anchor_frames, len(ro_clean) // 4))
    R_start = mean_rotation(ro_clean[:k])
    R_end = mean_rotation(ro_clean[-k:])
    out['O2_orientation_drift'] = geodesic_angle(R_start, R_end)
 
    # O3 & O4: kotna hitrost
    if len(omega_clean) > 0:
        mean_om = float(np.mean(omega_clean))
        med_om = float(np.median(omega_clean))
        std_om = float(np.std(omega_clean))
        mad_om = float(np.median(np.abs(omega_clean - med_om)))
 
        out['O3_mean_rotation_speed'] = mean_om
        out['O3_median_rotation_speed'] = med_om
        if mean_om > 1e-9:
            out['O4_rotation_speed_cv'] = std_om / mean_om
        if med_om > 1e-9:
            out['O4_robust_cv'] = 1.4826 * mad_om / med_om
 
    return out
 
 
# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
 
if __name__ == '__main__':
    np.random.seed(42)
    fps = 25.0
 
    print("=" * 72)
    print(" SELF-TEST orientation_features.py v3 (popravek detect_valid_window)")
    print("=" * 72)
 
    # Test KRITICEN: simulacija pacient 167
    # Prvih 12 frameov pri IDENTITETI (Dyn-HaMR default), nato skok do
    # orientacije [3,0,0] (rotacija pi okrog X), nato stabilno.
    print("\n[KRITICEN] Pacient 167 simulacija: identity -> skok -> stabilno")
    N = 750
    ro = np.zeros((N, 3))
    ro[0:12] = np.array([0.0, 0.0, 0.0])  # IDENTITY prvih 12 frameov!
    # Skok v 3 framih (frame 12-14): omega bo cca 1.0 rad/frame = 1432 dps
    skok = np.linspace([0.0, 0.0, 0.0], [3.0, 0.0, 0.0], 4)
    ro[12:16] = skok
    # Po skoku: stabilno okrog orientacije pi okrog X
    ro[16:] = np.array([3.0, 0.0, 0.0]) + 0.05 * np.random.randn(N - 16, 3)
    res = compute_orientation_features(ro, fps)
    print(f"    valid window: frame {res['_valid_window_start_frame']} - {res['_valid_window_end_frame']}")
    print(f"    fraction_excluded: {res['_fraction_excluded']*100:.1f}%")
    print(f"    n_spikes total/early/middle/late: "
          f"{res['_n_spikes_total']}/{res['_n_spikes_early']}/"
          f"{res['_n_spikes_middle']}/{res['_n_spikes_late']}")
    print(f"    max_omega_excluded: {res['_max_omega_excluded_dps']:.0f} dps")
    print(f"    max_omega_valid:    {res['_max_omega_valid_dps']:.0f} dps")
    print(f"    O2_drift: {res['O2_orientation_drift']:.2f} stopinj")
    print(f"    PRICAKOVANO: O2 < 10 (skok izrezan), valid_start > 16")
    if res['_valid_window_start_frame'] > 16 and res['O2_orientation_drift'] < 10:
        print(f"    >>> POPRAVEK DELUJE <<<")
    else:
        print(f"    >>> POPRAVEK NE DELUJE — preveri logiko <<<")
 
    # Test 2: cista sekvenca brez artefaktov (kot pacient 018)
    print("\n[2] Cista sekvenca brez artefaktov")
    ro2 = 0.05 * np.random.randn(N, 3)
    res2 = compute_orientation_features(ro2, fps)
    print(f"    fraction_excluded: {res2['_fraction_excluded']*100:.1f}%")
    print(f"    n_spikes: {res2['_n_spikes_total']}")
    print(f"    O2_drift: {res2['O2_orientation_drift']:.2f} stopinj")
    print(f"    PRICAKOVANO: fe=0%, O2 majhen")
 
    # Test 3: skok samo v SREDINI (legitimen gib?)
    print("\n[3] Skok v sredini sekvence (NE bi smel premikati meja)")
    ro3 = 0.05 * np.random.randn(N, 3)
    ro3[350:355] = np.linspace([0.0, 0.0, 0.0], [2.0, 0.0, 0.0], 5)
    ro3[355:] += np.array([2.0, 0.0, 0.0])
    res3 = compute_orientation_features(ro3, fps)
    print(f"    valid window: frame {res3['_valid_window_start_frame']} - {res3['_valid_window_end_frame']}")
    print(f"    fraction_excluded: {res3['_fraction_excluded']*100:.1f}%")
    print(f"    n_spikes early/middle/late: {res3['_n_spikes_early']}/"
          f"{res3['_n_spikes_middle']}/{res3['_n_spikes_late']}")
    print(f"    PRICAKOVANO: vsi skoki v 'middle', fe=0%, valid=cela sekvenca")
 
    # Test 4: skok na koncu (de-inicializacija)
    print("\n[4] Skok na koncu sekvence (de-inicializacija)")
    ro4 = 0.05 * np.random.randn(N, 3)
    ro4[700:705] = np.linspace([0.0, 0.0, 0.0], [3.0, 0.0, 0.0], 5)
    ro4[705:] = np.array([3.0, 0.0, 0.0])
    res4 = compute_orientation_features(ro4, fps)
    print(f"    valid window: frame {res4['_valid_window_start_frame']} - {res4['_valid_window_end_frame']}")
    print(f"    fraction_excluded: {res4['_fraction_excluded']*100:.1f}%")
    print(f"    n_spikes early/middle/late: {res4['_n_spikes_early']}/"
          f"{res4['_n_spikes_middle']}/{res4['_n_spikes_late']}")
    print(f"    O2_drift: {res4['O2_orientation_drift']:.2f} stopinj")
    print(f"    PRICAKOVANO: konec odrezan, O2 majhen")
 
    print("\n" + "=" * 72)
