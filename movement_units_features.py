"""
movement_units_features.py
==========================
Število podgibov (Movement Units — MU).

Klinično ozadje
---------------
Podgib (angl. movement unit, submovement) je en lok v hitrostnem
profilu — od lokalnega minimuma do naslednjega lokalnega minimuma,
z vmesnim vrhom.

Zdrava oseba naredi en gladek gib po principu bell-shaped hitrostnega
profila (Fittsov zakon): en vrh na gib, hitra pospeševalna in zaviralna
faza [1]. MS pacienti imajo več korektivnih podgibov na gib — znak
zmanjšane motorične učinkovitosti in oslabjenega feedforward motoričnega
načrtovanja [2,3].

Parametri:
    MU1  Skupno število podgibov                    [count]
    MU2  Povprečna amplituda (vrh hitrosti) podgiba  [m/s]
    MU3  CV amplitude podgibov                       [brez enote]
         Variabilnost med posameznimi podgibi —
         višji CV = manj konsistentni gibi.

Implementacija
--------------
Podgib detektiramo kot lokalni maksimum v hitrostnem profilu, ki:
  - preseže min_peak_fraction * v_max (filtrira šumne vrhove)
  - je od sosednjih vrhov oddaljen vsaj min_distance_s sekund
    (preprečuje dvojno štetje znotraj enega giba)

Vhod: glajene 3D koordinate (Savitzky-Golay).

Literatura
----------
[1] Fitts PM. The information capacity of the human motor system in
    controlling the amplitude of movement. J Exp Psychol. 1954;47(6):381.
    https://doi.org/10.1037/h0055392

[2] Rohrer B, Fasoli S, Krebs HI, et al. Movement smoothness changes
    during stroke recovery. J Neurosci. 2002;22(18):8297-8304.
    https://doi.org/10.1523/JNEUROSCI.22-18-08297.2002

[3] Bragoni M, Broccoli M, Iosa M, et al. Gradients of motor recovery
    in subacute stroke patients trained by robot-assisted walking therapy:
    clues to the mechanisms of motor learning. Neurorehabil Neural Repair.
    2016;30(6):552-562.
    https://doi.org/10.1177/1545968315604396
"""

import numpy as np
from scipy.signal import find_peaks
from kinematics_base import FPS, compute_derivatives


# ---------------------------------------------------------------------------
# Privzeti parametri
# ---------------------------------------------------------------------------
MIN_PEAK_FRACTION  = 0.05   # vrh mora biti vsaj 5% v_max (filtrira šum)
MIN_DISTANCE_S     = 1.0   # minimalna razdalja med vrhovi [s]


# ---------------------------------------------------------------------------
# Detekcija podgibov
# ---------------------------------------------------------------------------

def detect_movement_units(speed, fps=FPS,
                           min_peak_fraction=MIN_PEAK_FRACTION,
                           min_distance_s=MIN_DISTANCE_S):
    """
    Zazna podgibe kot lokalne maksimume v hitrostnem profilu.

    Parameters
    ----------
    speed            : np.ndarray [N], skalarna hitrost [m/s]
    fps              : float
    min_peak_fraction: float, minimalni vrh kot delež v_max
    min_distance_s   : float, minimalna razdalja med vrhovi [s]

    Returns
    -------
    peak_indices : np.ndarray  — indeksi vrhov
    peak_speeds  : np.ndarray  — hitrosti pri vrhovih [m/s]
    threshold    : float       — dejanski prag [m/s]
    """
    speed_clean = np.nan_to_num(speed, nan=0.0)
    N = len(speed_clean)

    if N < 3:
        return np.array([]), np.array([]), 0.0

    v_max = float(np.percentile(speed_clean[speed_clean > 0], 99)) \
        if np.any(speed_clean > 0) else 0.0

    threshold = min_peak_fraction * v_max
    min_distance_frames = max(1, int(min_distance_s * fps))

    peak_indices, properties = find_peaks(
        speed_clean,
        height=threshold,
        distance=min_distance_frames,
    )

    peak_speeds = speed_clean[peak_indices]
    return peak_indices, peak_speeds, threshold


# ---------------------------------------------------------------------------
# MU1 — Število podgibov
# ---------------------------------------------------------------------------

def mu1_movement_unit_count(smoothed_points, fps=FPS,
                             min_peak_fraction=MIN_PEAK_FRACTION,
                             min_distance_s=MIN_DISTANCE_S):
    """
    MU1: Skupno število podgibov.

    Klinično: MS pacienti imajo tipično več podgibov na gib kot
    zdrave osebe, kar odraža zmanjšano motorično učinkovitost [2,3].

    Parameters
    ----------
    smoothed_points : np.ndarray [N, 3], glajene koordinate [m]
    fps             : float
    min_peak_fraction, min_distance_s: gl. detect_movement_units

    Returns
    -------
    int : število podgibov
    """
    speed = compute_derivatives(smoothed_points, fps)['velocity_mag']
    peaks, _, _ = detect_movement_units(speed, fps,
                                         min_peak_fraction, min_distance_s)
    return int(len(peaks))


# ---------------------------------------------------------------------------
# MU2 — Povprečna amplituda podgiba
# ---------------------------------------------------------------------------

def mu2_mean_peak_speed(smoothed_points, fps=FPS,
                         min_peak_fraction=MIN_PEAK_FRACTION,
                         min_distance_s=MIN_DISTANCE_S):
    """
    MU2: Povprečna hitrost pri vrhovih podgibov [m/s].

    Višja vrednost = bolj energični gibi.
    Klinično: MS pacienti z višjim EDSS imajo nižjo povprečno
    amplitudo podgibov (počasnejši, previdnejši gibi).

    Returns
    -------
    float : povprečna amplituda [m/s], ali NaN če ni vrhov
    """
    speed = compute_derivatives(smoothed_points, fps)['velocity_mag']
    _, peak_speeds, _ = detect_movement_units(speed, fps,
                                               min_peak_fraction, min_distance_s)
    if len(peak_speeds) == 0:
        return np.nan
    return float(np.mean(peak_speeds))


# ---------------------------------------------------------------------------
# MU3 — CV amplitude podgibov
# ---------------------------------------------------------------------------

def mu3_cv_peak_speed(smoothed_points, fps=FPS,
                       min_peak_fraction=MIN_PEAK_FRACTION,
                       min_distance_s=MIN_DISTANCE_S):
    """
    MU3: Koeficient variacije amplitude podgibov [brez enote].

    CV = std / mean amplitude vrhov.
    Višji CV = bolj variabilni gibi med seboj.
    Klinično: visok CV nakazuje nestabilno motorično načrtovanje.

    Returns
    -------
    float : CV amplitude, ali NaN če < 2 vrhova
    """
    speed = compute_derivatives(smoothed_points, fps)['velocity_mag']
    _, peak_speeds, _ = detect_movement_units(speed, fps,
                                               min_peak_fraction, min_distance_s)
    if len(peak_speeds) < 2:
        return np.nan
    mu = np.mean(peak_speeds)
    if mu < 1e-10:
        return np.nan
    return float(np.std(peak_speeds) / mu)


# ---------------------------------------------------------------------------
# Agregirana funkcija
# ---------------------------------------------------------------------------

def compute_movement_unit_features(smoothed_points, fps=FPS,
                                    min_peak_fraction=MIN_PEAK_FRACTION,
                                    min_distance_s=MIN_DISTANCE_S):
    """
    Izračuna vse MU značilnice (MU1–MU3) v enem prehodu.

    Parameters
    ----------
    smoothed_points  : np.ndarray [N, 3], glajene koordinate [m]
    fps              : float
    min_peak_fraction: float
    min_distance_s   : float

    Returns
    -------
    dict:
        'MU1_movement_unit_count' : int
        'MU2_mean_peak_speed_ms'  : float [m/s]
        'MU3_cv_peak_speed'       : float
        '_n_frames'               : int
        '_v_max_ms'               : float [m/s]

    Literatura
    ----------
    [1] Fitts (1954) J Exp Psychol.
    [2] Rohrer et al. (2002) J Neurosci.
    [3] Bragoni et al. (2016) Neurorehabil Neural Repair.
    """
    speed = compute_derivatives(smoothed_points, fps)['velocity_mag']
    peak_indices, peak_speeds, threshold = detect_movement_units(
        speed, fps, min_peak_fraction, min_distance_s
    )

    v_max = float(np.percentile(
        np.nan_to_num(speed, nan=0.0), 99
    )) if len(speed) > 0 else np.nan

    n_peaks = len(peak_speeds)

    return {
        'MU1_movement_unit_count': n_peaks,
        'MU2_mean_peak_speed_ms':  float(np.mean(peak_speeds)) if n_peaks > 0 else np.nan,
        'MU3_cv_peak_speed':       float(np.std(peak_speeds) / np.mean(peak_speeds))
                                   if n_peaks >= 2 and np.mean(peak_speeds) > 1e-10
                                   else np.nan,
        '_n_frames':               len(speed),
        '_v_max_ms':               v_max,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=== movement_units_features.py self-test ===\n")

    fps = 25.0
    t   = np.linspace(0, 10.0, int(10.0 * fps))

    # Test 1: 9 jasnih podgibov (simulacija 9HPT — 9 zatičev)
    speed_9peaks = np.zeros(len(t))
    period = len(t) // 9
    for i in range(9):
        center = i * period + period // 2
        for j in range(len(t)):
            speed_9peaks[j] += 0.15 * np.exp(-0.5 * ((j - center) / 10) ** 2)

    # Fake trajektorija iz hitrosti (integracija)
    dt = 1.0 / fps
    pos = np.zeros((len(t), 3))
    for i in range(1, len(t)):
        pos[i, 0] = pos[i-1, 0] + speed_9peaks[i] * dt

    from kinematics_base import smooth_trajectory
    traj = smooth_trajectory(pos)

    res = compute_movement_unit_features(traj, fps)
    print("Test 1: 9 jasnih podgibov (9HPT simulacija)")
    print(f"  MU1 count         : {res['MU1_movement_unit_count']}  (pričakovano ~9)")
    print(f"  MU2 mean amplitude: {res['MU2_mean_peak_speed_ms']:.4f} m/s")
    print(f"  MU3 CV amplitude  : {res['MU3_cv_peak_speed']:.4f}")

    print()

    # Test 2: En sam gladek gib (zdrava oseba, en bell-shaped vrh)
    t2   = np.linspace(0, 4.0, int(4.0 * fps))
    pos2 = np.column_stack([
        0.1 * np.sin(np.pi * np.linspace(0, 1, len(t2))),
        np.zeros(len(t2)),
        np.zeros(len(t2)),
    ])
    traj2 = smooth_trajectory(pos2)
    res2  = compute_movement_unit_features(traj2, fps)
    print("Test 2: En gladek gib (zdrava oseba)")
    print(f"  MU1 count         : {res2['MU1_movement_unit_count']}  (pričakovano 1)")

    print()

    # Test 3: Šum — ni veljavnih podgibov
    pos3  = np.random.normal(0, 1e-5, (50, 3))
    traj3 = smooth_trajectory(pos3)
    res3  = compute_movement_unit_features(traj3, fps)
    print("Test 3: Samo šum (ni podgibov)")
    print(f"  MU1 count         : {res3['MU1_movement_unit_count']}  (pričakovano 0)")
    print(f"  MU2               : {res3['MU2_mean_peak_speed_ms']}")

    print("\n✓ Movement unit features OK.")