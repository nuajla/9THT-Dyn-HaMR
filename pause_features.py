"""
pause_features.py
=================
Movement pause features (P1-P3).

Arhitektura
-----------
DVE LOCENI funkciji za premore, da se ne podre noben obstojeci klic:

  detect_pauses(speed, ...)        -> STARA valley metoda na HITROSTI (1D).
                                      Vrne (pauses, threshold). Uporabljajo
                                      jo T4 in drugi moduli — NEDOTAKNJENA.

  detect_dwell_pauses(points, ...) -> NOVA dwell metoda na POLOZAJU (N,3).
                                      Vrne list[(start,end)]. Uporablja jo
                                      compute_pause_features za P1-P3.

Zakaj dwell za P1-P3
--------------------
Pravi premor = konica FIZICNO obstane na enem mestu (radij < spatial_thresh),
ne le da se giblje pocasi. Pocasno zvezno gibanje se iz krogle izmakne -> NI
premor. Ker merimo polozaj in ne hitrosti, se izognemo glajenju hitrosti pri
Dyn-HaMR. (Sorodno: dispersion-threshold / I-DT, Salvucci & Goldberg 2000 —
po spominu.)

Locljivost: v_crit = 2*spatial_thresh/min_pause_s. Gibanje pocasnejse od v_crit
se lahko napacno prikaze kot premor; prag validiraj na pravih posnetkih.
"""

import numpy as np
from scipy.signal import find_peaks
from kinematics_base import FPS, compute_derivatives


# ---------------------------------------------------------------------------
# Parametri
# ---------------------------------------------------------------------------
# Dwell (P1-P3)
SPATIAL_THRESH_M = 0.008   # radij dwell-krogle [m]
MIN_PAUSE_S      = 0.30    # minimalno trajanje premora [s]
PALM_FRACTION    = 0.09    # ce podana dolzina dlani: prag = PALM_FRACTION*hand_len
V_THRESH         = 0.02    # hitrostni vratar za mirovanje [m/s]

# Valley (stara metoda — za T4 in druge module)
VALLEY_FRACTION      = 0.35
MU_MIN_PEAK_FRACTION = 0.05
MU_MIN_DISTANCE_S    = 1.0

PEAK_PERCENTILE_ROBUST = 95
PEAK_PERCENTILE_ZAJC   = 99

# Backward-kompatibilne konstante (obstojeci import-i)
PAUSE_ABSOLUTE_THRESHOLD   = None
DEFAULT_ABSOLUTE_THRESHOLD = None
PAUSE_MIN_FRAMES_DYNHAMR   = int(round(MIN_PAUSE_S * FPS))


# ---------------------------------------------------------------------------
# Detekcija mej testa (iz hitrostnega profila palca)
# ---------------------------------------------------------------------------

def detect_test_boundaries(speed, fps=FPS,
                           activity_threshold_fraction=0.30,
                           min_active_duration_s=2.0):
    """Zacetek/konec 9HPT iz hitrostnega profila (30 % vrha, >=2 s)."""
    min_frames = int(min_active_duration_s * fps)
    N = len(speed)
    sc = np.nan_to_num(speed, nan=0.0)
    peak = float(np.percentile(sc[sc > 0], 95)) if np.any(sc > 0) else 0.20
    thr = activity_threshold_fraction * peak

    start = 0
    for i in range(max(0, N - min_frames + 1)):
        if sc[i] > thr and np.mean(sc[i:i + min_frames]) > thr / 2:
            start = i; break
    end = N
    for i in range(N - 1, min_frames, -1):
        if sc[i] > thr and np.mean(sc[i - min_frames:i]) > thr / 2:
            end = i + 1; break
    return start, end


def compute_peak_speed(speed, percentile=PEAK_PERCENTILE_ROBUST, skip_initial_frames=3):
    valid = ~np.isnan(speed)
    valid[:skip_initial_frames] = False
    vals = speed[valid]
    if len(vals) < 10:
        return np.nan
    return float(np.percentile(vals, percentile))


# ---------------------------------------------------------------------------
# STARA valley metoda — na HITROSTI (1D). NEDOTAKNJENA. Vrne (pauses, threshold).
# ---------------------------------------------------------------------------

def detect_pauses(speed, fps=FPS,
                  min_frames=None,
                  valley_fraction=VALLEY_FRACTION,
                  min_pause_s=MIN_PAUSE_S,
                  absolute_threshold=None,
                  relative_fraction=None,
                  skip_initial_frames=3):
    """Valley-based detekcija na hitrosti. Vrne (list[(start,end)], avg_threshold)."""
    speed_clean = np.nan_to_num(speed, nan=0.0)
    N = len(speed_clean)
    min_pause_frames = (
        max(1, int(min_frames)) if min_frames is not None
        else max(1, int(round(min_pause_s * fps)))
    )
    if N < 10:
        return [], 0.0

    v_max = float(np.percentile(speed_clean[speed_clean > 0], 99)) \
        if np.any(speed_clean > 0) else 0.0
    min_peak_height = MU_MIN_PEAK_FRACTION * v_max
    min_peak_dist = max(1, int(MU_MIN_DISTANCE_S * fps))

    speed_for_peaks = speed_clean.copy()
    speed_for_peaks[:max(0, int(skip_initial_frames))] = 0.0
    peak_indices, _ = find_peaks(
        speed_for_peaks, height=min_peak_height, distance=min_peak_dist)
    if len(peak_indices) < 2:
        return [], 0.0

    pauses, thresholds = [], []
    for k in range(len(peak_indices) - 1):
        lp, rp = peak_indices[k], peak_indices[k + 1]
        segment = speed_clean[lp:rp + 1]
        if len(segment) < 3:
            continue
        avg_peak = 0.5 * (speed_clean[lp] + speed_clean[rp])
        if absolute_threshold is not None:
            local_thr = float(absolute_threshold)
        elif relative_fraction is not None:
            local_thr = float(relative_fraction) * avg_peak
        else:
            local_thr = valley_fraction * avg_peak
        thresholds.append(local_thr)
        vloc = int(np.argmin(segment))
        if segment[vloc] >= local_thr:
            continue
        vg = lp + vloc
        ps = vg
        while ps > lp and speed_clean[ps - 1] < local_thr:
            ps -= 1
        pe = vg
        while pe < rp and speed_clean[pe + 1] < local_thr:
            pe += 1
        pe += 1
        if (pe - ps) >= min_pause_frames:
            pauses.append((ps, pe))
    return pauses, (float(np.mean(thresholds)) if thresholds else 0.0)


# ---------------------------------------------------------------------------
# NOVA dwell metoda — na POLOZAJU (N,3). Vrne list[(start,end)].
# ---------------------------------------------------------------------------

def _bounding_radius(window):
    c = window.mean(axis=0)
    return float(np.max(np.linalg.norm(window - c, axis=1)))


def detect_dwell_pauses(points, fps=FPS,
                        spatial_thresh=SPATIAL_THRESH_M,
                        min_pause_s=MIN_PAUSE_S,
                        speed=None, v_thresh=V_THRESH,
                        use_velocity_gate=True):
    """Premor = okno, kjer konica ostane znotraj krogle (radij<=spatial_thresh)
    vsaj min_pause_s. Pocasno gibanje se iz krogle izmakne -> ni premor."""
    points = np.asarray(points, dtype=float)
    if points.ndim != 2:
        raise ValueError(f"detect_dwell_pauses pricakuje (N,3) polozaj, dobil obliko {points.shape}")
    N = len(points)
    min_frames_req = max(1, int(round(min_pause_s * fps)))
    if N < min_frames_req:
        return []

    if use_velocity_gate:
        if speed is None:
            raise ValueError("speed je obvezen, ce use_velocity_gate=True")
        speed_clean = np.nan_to_num(speed, nan=np.inf)
    else:
        speed_clean = None

    # Mark every minimum-duration window that is both spatially compact and
    # genuinely slow. Taking the union of overlapping qualifying windows
    # avoids splitting a long dwell into many short pauses.
    dwell_frames = np.zeros(N, dtype=bool)
    for start in range(0, N - min_frames_req + 1):
        end = start + min_frames_req
        window = points[start:end]
        if np.any(~np.isfinite(window)):
            continue
        if _bounding_radius(window) > spatial_thresh:
            continue
        if use_velocity_gate:
            window_speed = speed_clean[start:end]
            finite_speed = window_speed[np.isfinite(window_speed)]
            if len(finite_speed) == 0 or np.median(finite_speed) >= v_thresh:
                continue
        dwell_frames[start:end] = True

    pauses = []
    i = 0
    while i < N:
        if not dwell_frames[i]:
            i += 1
            continue
        start = i
        while i < N and dwell_frames[i]:
            i += 1
        if i - start >= min_frames_req:
            pauses.append((start, i))
    return pauses


# ---------------------------------------------------------------------------
# Agregatna funkcija (P1-P3) — uporablja DWELL
# ---------------------------------------------------------------------------

def compute_pause_features(smoothed_points, fps=FPS,
                           min_frames=None, absolute_threshold=None,
                           test_start=None, test_end=None,
                           spatial_thresh=SPATIAL_THRESH_M,
                           min_pause_s=MIN_PAUSE_S,
                           hand_length_m=None, palm_fraction=PALM_FRACTION,
                           use_velocity_gate=True, v_thresh=V_THRESH,
                           valley_fraction=None, threshold_fraction=None,
                           peak_percentile=None, position_threshold_m=None,
                           pause_window=None, relative_fraction=None):
    smoothed_points = np.asarray(smoothed_points, dtype=float)
    if hand_length_m is not None and hand_length_m > 0:
        spatial_thresh = palm_fraction * float(hand_length_m)

    if position_threshold_m is not None:
        spatial_thresh = float(position_threshold_m)
    if pause_window is not None and min_frames is None:
        min_frames = int(pause_window)
    if min_frames is not None:
        min_pause_s = float(min_frames) / fps
    if absolute_threshold is not None:
        v_thresh = float(absolute_threshold)
        use_velocity_gate = True

    speed = compute_derivatives(smoothed_points, fps)['velocity_mag']

    if test_start is None or test_end is None:
        start, end = detect_test_boundaries(speed, fps)
    else:
        start, end = int(test_start), int(test_end)
    start = max(0, start); end = min(len(smoothed_points), end)

    points_active = smoothed_points[start:end]
    speed_active = speed[start:end]
    active_duration = max(1, (end - start)) / fps

    relative_gate = (
        threshold_fraction if threshold_fraction is not None
        else relative_fraction
    )
    if relative_gate is None and valley_fraction is not None:
        relative_gate = valley_fraction
    if relative_gate is not None and absolute_threshold is None:
        percentile = 95 if peak_percentile is None else float(peak_percentile)
        peak_speed = compute_peak_speed(speed_active, percentile)
        if np.isfinite(peak_speed):
            v_thresh = float(relative_gate) * peak_speed
            use_velocity_gate = True

    pauses = detect_dwell_pauses(points_active, fps,
                                 spatial_thresh=spatial_thresh,
                                 min_pause_s=min_pause_s,
                                 speed=speed_active, v_thresh=v_thresh,
                                 use_velocity_gate=use_velocity_gate)

    v_crit = 2.0 * spatial_thresh / min_pause_s
    max_disp = max((_bounding_radius(points_active[s:e]) for s, e in pauses), default=0.0)

    diag = {
        '_spatial_threshold_m':    float(spatial_thresh),
        '_min_pause_frames':       int(round(min_pause_s * fps)),
        '_critical_drift_speed':   float(v_crit),
        '_peak_speed_p95':         float(compute_peak_speed(speed_active, 95)),
        '_peak_speed_p99':         float(compute_peak_speed(speed_active, 99)),
        '_max_pause_dispersion_m': float(max_disp),
        '_n_pauses':               int(len(pauses)),
        '_pause_threshold':        float(v_thresh) if use_velocity_gate else 0.0,
        '_n_peaks_found':          0,
        '_n_valleys_found':        int(len(pauses)),
    }

    if len(pauses) == 0:
        return {'P1_pause_count': 0, 'P2_total_pause_time': 0.0,
                'P3_mean_pause_duration': np.nan, 'P_pause_fraction': 0.0, **diag}

    durations = [(e - s) / fps for s, e in pauses]
    total = float(np.sum(durations))
    return {'P1_pause_count': len(pauses), 'P2_total_pause_time': total,
            'P3_mean_pause_duration': float(np.mean(durations)),
            'P_pause_fraction': float(total / active_duration), **diag}


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    from kinematics_base import smooth_trajectory
    fps = 25.0; rng = np.random.default_rng(0)

    # backward-compat: detect_pauses(speed) vrne TUPLE
    spd = np.abs(np.sin(np.linspace(0, 30, 750))) * 0.3
    out = detect_pauses(spd, fps)
    print("detect_pauses(speed) vrne:", type(out).__name__,
          "| dolzina:", len(out), "| [0] je list:", isinstance(out[0], list))

    # dwell na (N,3)
    transport_f, hold_f, dist = 20, 15, 0.12
    cur = np.zeros(3); pos = []
    for c in range(9):
        d = rng.standard_normal(3); d /= np.linalg.norm(d)
        tgt = cur + d * dist
        for k in range(1, transport_f + 1): pos.append(cur + (tgt - cur) * k / transport_f)
        cur = tgt
        for _ in range(hold_f): pos.append(cur + rng.standard_normal(3) * 0.001)
    sm = smooth_trajectory(np.array(pos))
    r = compute_pause_features(sm, fps, test_start=0, test_end=len(sm))
    print(f"dwell P1={r['P1_pause_count']} (prick.~9)  P_frac={r['P_pause_fraction']:.2f}")

    def line(v, sec):
        n = int(sec * fps); p = np.zeros((n, 3))
        for i in range(1, n): p[i, 0] = p[i-1, 0] + v / fps
        return p
    r2 = compute_pause_features(smooth_trajectory(line(0.08, 10)), fps, test_start=0, test_end=250)
    print(f"pocasno gibanje 0.08 m/s -> P1={r2['P1_pause_count']} (prick. 0)")

    ok = isinstance(out, tuple) and 8 <= r['P1_pause_count'] <= 10 and r2['P1_pause_count'] == 0
    print("OK" if ok else "PROBLEM")
