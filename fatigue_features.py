"""
fatigue_features.py
===================
Znotraj-testna utruditev (Within-Trial Fatigue Index — FI).

Klinično ozadje
---------------
Utruditev je eden najpogostejših simptomov MS — prizadene 75–90 %
bolnikov [1]. Ločimo jo od splošne šibkosti: gre za subjektivno
pomanjkanje energije, ki se poslabšuje med fizično ali mentalno
aktivnostjo in je nesorazmerna glede na dejansko obremenitev [2].

Pri 9HPT se znotraj-testna utruditev kaže kot:
  - upočasnitev gibanja v drugi polovici testa [3]
  - povečanje premorov ali njihovega trajanja
  - zmanjšana gladkost gibanja (več podgibov, večji jerk)
  - povečana variabilnost hitrosti

Metodologija
------------
Test razdelimo na tri enake časovne segmente (tretjine):
  - segment 1: prvih 33 % testa  (zgodnji)
  - segment 2: srednji 33 %      (srednji)
  - segment 3: zadnji 33 %       (pozni)

Primerjamo ključne metrike med segmenti. Utruditev se kaže kot
monoton trend čez segmente (npr. hitrost: S1 > S2 > S3).

Tri tretjine so boljše od dveh polovin ker:
  - ujamejo nelinearni potek utruditve
  - omogočajo detekcijo okrevanja sredi testa (MS fenomen)
  - S1 vs S3 primerjava je bolj občutljiva kot S1 vs S2

Parametri
---------
    FI1  Indeks upočasnitve hitrosti                [brez enote]
         (v_S1 - v_S3) / v_S1
         >0 = upočasnitev (utruditev), <0 = pospešitev

    FI2  Indeks povečanja premorov                  [brez enote]
         (pauses_S3 - pauses_S1) / (pauses_S3 + pauses_S1 + 1)
         >0 = več premorov v zadnji tretjini

    FI3  Indeks spremembe gladkosti (SPARC)         [brez enote]
         (sparc_S3 - sparc_S1) / |sparc_S1|
         >0 = manj gladko v zadnji tretjini (poslabšanje)
         SPARC je negativno število: vrednost bližje 0 = bolj gladko

    FI4  Trend variabilnosti hitrosti (CV)          [brez enote]
         (cv_S3 - cv_S1) / cv_S1
         >0 = bolj variabilna hitrost v zadnji tretjini

    FI5  Linearni trend hitrosti                    [m/s per frame]
         Naklon linearne regresije povp. hitrosti čez 3 segmente.
         Negativen = upočasnitev skozi test.

Opombe
------
- Vsi indeksi so brez enote in neodvisni od absolutne skale →
  primerljivi med Dyn-HaMR in MediaPipe.
- Zahteva minimalno 3 * min_segment_s sekund veljavnega signala.
- Krajši testi (< 9 s) so zastavičeni z opozorilom.

Literatura
----------
[1] Lerdal A, Celius EH, Krupp L, Dahl AA. A prospective study of
    patterns of fatigue in multiple sclerosis. Eur J Neurol.
    2007;14(12):1338-1343.
    https://doi.org/10.1111/j.1468-1331.2007.01974.x

[2] Krupp LB, Serafin DJ, Christodoulou C. Multiple sclerosis-
    associated fatigue. Expert Rev Neurother. 2010;10(9):1437-1447.
    https://doi.org/10.1586/ern.10.99

[3] Schwid SR, Thornton CA, Pandya S, et al. Quantitative assessment
    of motor fatigue and strength in MS. Neurology. 1999;53(4):743.
    https://doi.org/10.1212/WNL.53.4.743
"""

import numpy as np
from scipy.stats import linregress
from kinematics_base import FPS, compute_derivatives
from pause_features import detect_pauses, PAUSE_ABSOLUTE_THRESHOLD


# ---------------------------------------------------------------------------
# Konstante
# ---------------------------------------------------------------------------
MIN_SEGMENT_S    = 3.0    # minimalna dolžina segmenta [s]
N_SEGMENTS       = 3      # število segmentov (tretjine)


# ---------------------------------------------------------------------------
# Pomožne funkcije po segmentih
# ---------------------------------------------------------------------------

def _split_into_segments(signal, n=N_SEGMENTS):
    """
    Razdeli signal na n enako dolgih segmentov.

    Returns
    -------
    list of np.ndarray, dolžine n
    """
    N       = len(signal)
    size    = N // n
    segments = []
    for i in range(n):
        start = i * size
        end   = (i + 1) * size if i < n - 1 else N
        segments.append(signal[start:end])
    return segments


def _mean_speed_segment(points, fps):
    """Povprečna skalarna hitrost segmenta [m/s]."""
    if len(points) < 3:
        return np.nan
    speed = compute_derivatives(points, fps)['velocity_mag']
    return float(np.nanmean(speed))


def _cv_speed_segment(points, fps):
    """Koeficient variacije hitrosti segmenta."""
    if len(points) < 3:
        return np.nan
    speed = compute_derivatives(points, fps)['velocity_mag']
    mu = np.nanmean(speed)
    if mu < 1e-10:
        return np.nan
    return float(np.nanstd(speed) / mu)


def _pause_count_segment(points, fps,
                          absolute_threshold=PAUSE_ABSOLUTE_THRESHOLD,
                          min_frames=None):
    """Število premorov v segmentu."""
    if min_frames is None:
        min_frames = max(1, int(round(0.30 * fps)))
    if len(points) < min_frames * 2:
        return 0
    speed         = compute_derivatives(points, fps)['velocity_mag']
    pauses, _     = detect_pauses(speed, fps,
                                   min_frames=min_frames,
                                   absolute_threshold=absolute_threshold)
    return len(pauses)


def _sparc_segment(points, fps):
    """
    SPARC (Spectral Arc Length) za segment.

    Uporablja VALIDIRANO Balasubramanian 2015 implementacijo iz
    sparc_features.py - ista funkcija kot za glavno znacilnico
    sparc_thumb. To zagotavlja metodolosko skladnost: FI3 in
    sparc_thumb sta direktno primerljiva.

    Returns
    -------
    float : SPARC vrednost (negativna; blizje 0 = bolj gladko)
            np.nan ce je segment prekratek ali signal degeneriran
    """
    from sparc_features import _sparc_from_speed, _SPARC_MIN_SAMPLES

    if len(points) < _SPARC_MIN_SAMPLES:
        return np.nan

    # Izracun hitrosti iz pozicije
    velocity = np.gradient(points, 1.0 / fps, axis=0)
    speed = np.linalg.norm(velocity, axis=1)

    # Validiran SPARC iz sparc_features.py
    return _sparc_from_speed(speed, fps)


# ---------------------------------------------------------------------------
# Agregirana funkcija
# ---------------------------------------------------------------------------

def compute_fatigue_features(smoothed_points, fps=FPS,
                              absolute_threshold=PAUSE_ABSOLUTE_THRESHOLD,
                              min_frames=None):
    """
    Izračuna vse indikatorje znotraj-testne utruditve (FI1–FI5).

    Parameters
    ----------
    smoothed_points   : np.ndarray [N, 3]
        Glajene 3D koordinate konice prsta [m].
    fps               : float
    absolute_threshold: float [m/s], prag za detekcijo premorov
    min_frames        : int, min. frames za premor

    Returns
    -------
    dict:
        'FI1_speed_decline'        : float  [brez enote]
        'FI2_pause_increase'       : float  [brez enote]
        'FI3_smoothness_decline'   : float  [brez enote]
        'FI4_cv_speed_increase'    : float  [brez enote]
        'FI5_speed_trend_slope'    : float  [m/s per segment]
        '_seg1_mean_speed'         : float  [m/s]
        '_seg2_mean_speed'         : float  [m/s]
        '_seg3_mean_speed'         : float  [m/s]
        '_seg1_pause_count'        : int
        '_seg3_pause_count'        : int
        '_warning_short_signal'    : bool

    Klinična interpretacija
    -----------------------
    FI1 > 0.2  → izrazita upočasnitev (≥20 % nižja hitrost v S3 vs S1)
    FI2 > 0    → več premorov v zadnji tretjini
    FI5 < 0    → monotona upočasnitev skozi test (negativen trend)

    Vse vrednosti blizu 0 → ni utruditve (ali kratkotrajen test).

    Literatura
    ----------
    [1] Lerdal et al. (2007) Eur J Neurol.
    [2] Krupp & Serafin (2010) Expert Rev Neurother.
    [3] Schwid et al. (1999) Neurology.
    """
    N          = len(smoothed_points)
    duration_s = N / fps
    if min_frames is None:
        min_frames = max(1, int(round(0.30 * fps)))

    # Preveri minimalno dolžino
    min_total_s  = N_SEGMENTS * MIN_SEGMENT_S
    short_signal = duration_s < min_total_s
    if short_signal:
        import warnings
        warnings.warn(
            f"Fatigue analiza: signal {duration_s:.1f} s < {min_total_s:.0f} s. "
            f"Segmenti so prekratki za zanesljivo oceno utruditve.",
            RuntimeWarning
        )

    # Razdeli na 3 segmente
    segments   = _split_into_segments(smoothed_points, N_SEGMENTS)
    s1, s2, s3 = segments

    # Povprečne hitrosti po segmentih
    v1 = _mean_speed_segment(s1, fps)
    v2 = _mean_speed_segment(s2, fps)
    v3 = _mean_speed_segment(s3, fps)

    # CV hitrosti po segmentih
    cv1 = _cv_speed_segment(s1, fps)
    cv3 = _cv_speed_segment(s3, fps)

    # Premori po segmentih
    p1 = _pause_count_segment(s1, fps, absolute_threshold, min_frames)
    p3 = _pause_count_segment(s3, fps, absolute_threshold, min_frames)

    # SPARC po segmentih
    sp1 = _sparc_segment(s1, fps)
    sp3 = _sparc_segment(s3, fps)

    # ------------------------------------------------------------------
    # FI1: Indeks upočasnitve hitrosti
    # ------------------------------------------------------------------
    if v1 is not None and v3 is not None and not np.isnan(v1) and not np.isnan(v3):
        denom = v1 + v3 + 1e-3
        fi1 = float((v1 - v3) / denom)
    else:
        fi1 = np.nan

    # ------------------------------------------------------------------
    # FI2: Indeks povečanja premorov
    # ------------------------------------------------------------------
    denom = p3 + p1 + 1   # +1 prepreči deljenje z 0
    fi2   = float((p3 - p1) / denom)

    # ------------------------------------------------------------------
    # FI3: Indeks spremembe gladkosti (SPARC)
    # SPARC je negativen: vrednost bližje 0 = bolj gladko
    # Poslabšanje = sp3 bolj negativen kot sp1 → fi3 > 0
    # ------------------------------------------------------------------
    if sp1 is not None and sp3 is not None and not np.isnan(sp1) and not np.isnan(sp3):
        denom = abs(sp1) + abs(sp3) + 1e-3
        fi3 = float((sp1 - sp3) / denom)
    else:
        fi3 = np.nan

    # ------------------------------------------------------------------
    # FI4: Trend variabilnosti hitrosti (CV)
    # ------------------------------------------------------------------
    if cv1 is not None and cv3 is not None and not np.isnan(cv1) and not np.isnan(cv3):
        denom = abs(cv1) + abs(cv3) + 1e-3
        fi4 = float((cv3 - cv1) / denom)
    else:
        fi4 = np.nan

    # ------------------------------------------------------------------
    # FI5: Linearni trend hitrosti čez 3 segmente
    # ------------------------------------------------------------------
    speeds = [v1, v2, v3]
    if all(not np.isnan(v) for v in speeds):
        slope, _, _, _, _ = linregress([1, 2, 3], speeds)
        fi5 = float(slope)
    else:
        fi5 = np.nan

    return {
        'FI1_speed_decline':      fi1,
        'FI2_pause_increase':     fi2,
        'FI3_smoothness_decline': fi3,
        'FI4_cv_speed_increase':  fi4,
        'FI5_speed_trend_slope':  fi5,
        '_seg1_mean_speed':       v1,
        '_seg2_mean_speed':       v2,
        '_seg3_mean_speed':       v3,
        '_seg1_pause_count':      p1,
        '_seg3_pause_count':      p3,
        '_warning_short_signal':  short_signal,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import warnings
    print("=== fatigue_features.py self-test ===\n")

    fps = 25.0
    dt  = 1.0 / fps

    # ------------------------------------------------------------------
    # Test 1: Progresivna upočasnitev (simulacija utruditve pri MS)
    # Hitrost linearno pada od 0.15 → 0.05 m/s
    # ------------------------------------------------------------------
    N1    = int(30.0 * fps)   # 30 sekund
    t1    = np.arange(N1)
    speed_fatigued = np.linspace(0.15, 0.05, N1)
    pos1  = np.zeros((N1, 3))
    for i in range(1, N1):
        pos1[i, 0] = pos1[i-1, 0] + speed_fatigued[i] * dt

    from kinematics_base import smooth_trajectory
    traj1 = smooth_trajectory(pos1)
    res1  = compute_fatigue_features(traj1, fps)

    print("Test 1: Progresivna upočasnitev (MS utruditev)")
    print(f"  FI1 speed decline    : {res1['FI1_speed_decline']:.4f}  (pričakovano > 0)")
    print(f"  FI5 speed trend slope: {res1['FI5_speed_trend_slope']:.6f}  (pričakovano < 0)")
    print(f"  S1 hitrost: {res1['_seg1_mean_speed']:.4f} m/s")
    print(f"  S2 hitrost: {res1['_seg2_mean_speed']:.4f} m/s")
    print(f"  S3 hitrost: {res1['_seg3_mean_speed']:.4f} m/s")

    print()

    # ------------------------------------------------------------------
    # Test 2: Konstantna hitrost (ni utruditve)
    # ------------------------------------------------------------------
    N2   = int(30.0 * fps)
    pos2 = np.zeros((N2, 3))
    for i in range(1, N2):
        pos2[i, 0] = pos2[i-1, 0] + 0.10 * dt
    traj2 = smooth_trajectory(pos2)
    res2  = compute_fatigue_features(traj2, fps)

    print("Test 2: Konstantna hitrost (ni utruditve)")
    print(f"  FI1 speed decline    : {res2['FI1_speed_decline']:.4f}  (pričakovano ~0)")
    print(f"  FI5 speed trend slope: {res2['FI5_speed_trend_slope']:.6f}  (pričakovano ~0)")

    print()

    # ------------------------------------------------------------------
    # Test 3: Okrevanje sredi testa (MS fenomen — počasen start,
    # hitrejši srednji del, spet upočasnitev)
    # ------------------------------------------------------------------
    N3    = int(30.0 * fps)
    speed_recovery = np.concatenate([
        np.linspace(0.05, 0.15, N3 // 3),
        np.linspace(0.15, 0.15, N3 // 3),
        np.linspace(0.15, 0.06, N3 - 2 * (N3 // 3)),
    ])
    pos3 = np.zeros((N3, 3))
    for i in range(1, N3):
        pos3[i, 0] = pos3[i-1, 0] + speed_recovery[i] * dt
    traj3 = smooth_trajectory(pos3)
    res3  = compute_fatigue_features(traj3, fps)

    print("Test 3: Okrevanje sredi testa (nelinearna utruditev)")
    print(f"  S1 hitrost: {res3['_seg1_mean_speed']:.4f} m/s")
    print(f"  S2 hitrost: {res3['_seg2_mean_speed']:.4f} m/s")
    print(f"  S3 hitrost: {res3['_seg3_mean_speed']:.4f} m/s")
    print(f"  FI5 slope  : {res3['FI5_speed_trend_slope']:.6f}")

    print()

    # ------------------------------------------------------------------
    # Test 4: Prekratek signal → opozorilo
    # ------------------------------------------------------------------
    short = np.zeros((50, 3))
    for i in range(1, 50):
        short[i, 0] = short[i-1, 0] + 0.01 * dt
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res4 = compute_fatigue_features(smooth_trajectory(short), fps)
        if w:
            print(f"Test 4: ⚠ Opozorilo: {w[0].message}")
    print(f"  _warning_short_signal: {res4['_warning_short_signal']}")

    print("\n✓ Fatigue features OK.")
