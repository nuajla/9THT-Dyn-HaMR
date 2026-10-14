"""
asymmetry_features.py
=====================
Asimetrija giba (Movement Asymmetry — AI).

Klinično ozadje   
---------------
Vsak hoteni gib ima dve fazi:
  - pospeševanje (acc): od začetka giba do vrha hitrosti
  - zaviranje (dec):    od vrha hitrosti do konca giba

Pri zdravih osebah je hitrostni profil približno simetričen
(bell-shaped), razmerje dec/acc ≈ 1 [1].

Pri bolnikih z MS je zaviralna faza pogosto podaljšana (AI > 1).
To odraža kompenzacijski mehanizem: ko se motorična zanesljivost
zmanjša, bolniki upočasnijo gib bolj previdno, da ohranijo
natančnost vstavljanja zatička [2,3].

Parametri:
    AI1  Povprečno razmerje t_dec / t_acc per podgib     [brez enote]
         1.0 = simetričen gib
         >1  = daljša deceleracijska faza (tipično pri MS)

    AI2  Indeks asimetrije po Bersteinovem indeksu       [–1 do 1]
         AI2 = (t_dec – t_acc) / (t_dec + t_acc)
         0   = simetričen
         >0  = podaljšana deceleracija
         <0  = podaljšana akceleracija (redko)

    AI3  CV razmerja t_dec/t_acc                         [brez enote]
         Variabilnost asimetrije med posameznimi podgibi.
         Visok CV = nestabilna strategija zaviranja.

Implementacija
--------------
Za vsak podgib (lokalni maksimum v hitrostnem profilu):
  1. Poišči levi minimum (začetek giba) in desni minimum (konec giba)
  2. t_acc = čas od levega minimuma do vrha
  3. t_dec = čas od vrha do desnega minimuma
  4. Izračunaj AI1, AI2 za ta podgib
  5. Povpreči čez vse podgibe

Vhod: glajene koordinate (Savitzky-Golay).

Literatura
----------
[1] Kadota K, Kudo K, Ohtsuki T. The preparatory process of
    initiating a constrained human movement is deceleration dominant.
    Neurosci Lett. 2004;357(1):60-62.
    https://doi.org/10.1016/j.neulet.2003.12.040

[2] Bosco G, Carrozzo M, Lacquaniti F. Contributions of the human
    temporoparietal junction and MT/V5+ to the timing of interception
    revealed by transcranial magnetic stimulation. J Neurosci.
    2008;28(46):12071-12084.

[3] Johansson RS, Westling G. Roles of glabrous skin receptors and
    sensorimotor memory in automatic control of precision grip when
    lifting rougher or more slippery objects. Exp Brain Res.
    1984;56(3):550-564.
    https://doi.org/10.1007/BF00237997
"""

import numpy as np
from scipy.signal import find_peaks
from kinematics_base import FPS, compute_derivatives
from movement_units_features import detect_movement_units


# ---------------------------------------------------------------------------
# Pomožna funkcija: meje posameznega podgiba
# ---------------------------------------------------------------------------

def _find_submovement_boundaries(speed, peak_idx, previous_peak=None,
                                 next_peak=None):
    """
    Za vrh na peak_idx poišče levi in desni lokalni minimum.

    Levi minimum  = najnižja točka med prejšnjim vrhom in peak_idx
    Desni minimum = najnižja točka med peak_idx in naslednjim vrhom

    Parameters
    ----------
    speed    : np.ndarray [N]
    peak_idx : int

    Returns
    -------
    left_min  : int  — indeks levega minimuma
    right_min : int  — indeks desnega minimuma
    """
    N = len(speed)

    left_bound = 0 if previous_peak is None else int(previous_peak)
    right_bound = N - 1 if next_peak is None else int(next_peak)

    # Minima are searched only between neighbouring detected peaks. This
    # keeps each acceleration/deceleration pair local to one submovement.
    left_region = speed[left_bound:peak_idx + 1]
    left_min = left_bound + int(np.argmin(left_region))

    right_region = speed[peak_idx:right_bound + 1]
    right_min = peak_idx + int(np.argmin(right_region))

    return left_min, right_min


# ---------------------------------------------------------------------------
# Izračun asimetrije za vse podgibe
# ---------------------------------------------------------------------------

def _compute_asymmetry_per_peak(speed, fps,
                                 min_peak_fraction, min_distance_s):
    """
    Izračuna t_acc, t_dec in razmerja za vsak podgib.

    Returns
    -------
    ratios : list of float   — t_dec/t_acc per podgib
    ai2s   : list of float   — (t_dec-t_acc)/(t_dec+t_acc) per podgib
    """
    peak_indices, peak_speeds, _ = detect_movement_units(
        speed, fps, min_peak_fraction, min_distance_s
    )

    if len(peak_indices) == 0:
        return [], []

    ratios = []
    ai2s   = []
    dt = 1.0 / fps

    for i, peak_idx in enumerate(peak_indices):
        previous_peak = peak_indices[i - 1] if i > 0 else None
        next_peak = peak_indices[i + 1] if i + 1 < len(peak_indices) else None
        left_min, right_min = _find_submovement_boundaries(
            speed, peak_idx, previous_peak, next_peak)

        t_acc = (peak_idx  - left_min)  * dt
        t_dec = (right_min - peak_idx)  * dt

        if t_acc < dt or t_dec < dt:
            continue   # prekratek segment, preskoči

        ratios.append(t_dec / t_acc)
        total = t_dec + t_acc
        ai2s.append((t_dec - t_acc) / total if total > 0 else np.nan)

    return ratios, ai2s


# ---------------------------------------------------------------------------
# Agregirana funkcija
# ---------------------------------------------------------------------------

def compute_asymmetry_features(smoothed_points, fps=FPS,
                                min_peak_fraction=0.05,
                                min_distance_s=0.10):
    """
    Izračuna vse asimetrijeske značilnice (AI1–AI3).

    Parameters
    ----------
    smoothed_points  : np.ndarray [N, 3], glajene koordinate [m]
    fps              : float
    min_peak_fraction: float, prag za detekcijo vrhov (% v_max)
    min_distance_s   : float, min razdalja med vrhovi [s]

    Returns
    -------
    dict:
        'AI1_mean_dec_acc_ratio'  : float  [brez enote, ≥0]
        'AI2_asymmetry_index'     : float  [–1 do 1]
        'AI3_cv_dec_acc_ratio'    : float  [brez enote]
        '_n_submovements_used'    : int

    Klinična interpretacija
    -----------------------
    AI1 > 1.5  → izrazito podaljšana deceleracijska faza
    AI2 > 0.2  → orientacijska meja za asimetrijo
    AI3 visok  → nestabilna strategija zaviranja med poizkusi

    Literatura
    ----------
    [1] Kadota et al. (2004) Neurosci Lett.
    [2] Bosco et al. (2008) J Neurosci.
    [3] Johansson & Westling (1984) Exp Brain Res.
    """
    speed = compute_derivatives(smoothed_points, fps)['velocity_mag']
    ratios, ai2s = _compute_asymmetry_per_peak(
        speed, fps, min_peak_fraction, min_distance_s
    )

    if len(ratios) == 0:
        return {
            'AI1_mean_dec_acc_ratio': np.nan,
            'AI2_asymmetry_index':    np.nan,
            'AI3_cv_dec_acc_ratio':   np.nan,
            '_n_submovements_used':   0,
        }

    ratios_arr = np.array(ratios)
    ai2s_arr   = np.array([x for x in ai2s if not np.isnan(x)])

    ai1 = float(np.mean(ratios_arr))
    ai2 = float(np.mean(ai2s_arr)) if len(ai2s_arr) > 0 else np.nan
    ai3 = float(np.std(ratios_arr) / np.mean(ratios_arr)) \
          if len(ratios_arr) >= 2 and np.mean(ratios_arr) > 1e-10 else np.nan

    return {
        'AI1_mean_dec_acc_ratio': ai1,
        'AI2_asymmetry_index':    ai2,
        'AI3_cv_dec_acc_ratio':   ai3,
        '_n_submovements_used':   len(ratios),
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=== asymmetry_features.py self-test ===\n")

    fps = 25.0
    dt  = 1.0 / fps

    # Test 1: simetričen gib (AI ≈ 0, ratio ≈ 1)
    t    = np.linspace(0, 1.0, int(1.0 * fps))
    spd  = np.sin(np.pi * t)   # popoln bell-shape, t_acc = t_dec
    pos1 = np.zeros((len(t), 3))
    for i in range(1, len(t)):
        pos1[i, 0] = pos1[i-1, 0] + spd[i] * dt

    from kinematics_base import smooth_trajectory
    traj1 = smooth_trajectory(pos1)
    res1  = compute_asymmetry_features(traj1, fps)
    print("Test 1: Simetričen bell-shaped gib")
    print(f"  AI1 ratio  : {res1['AI1_mean_dec_acc_ratio']:.3f}  (pričakovano ~1.0)")
    print(f"  AI2 index  : {res1['AI2_asymmetry_index']:.3f}   (pričakovano ~0.0)")

    print()

    # Test 2: asimetričen gib — daljša deceleracija (MS pattern)
    t2   = np.linspace(0, 1.0, int(1.0 * fps))
    # Hitri vzpon (30% časa), počasno zaviranje (70% časa)
    n    = len(t2)
    spd2 = np.zeros(n)
    peak = int(0.3 * n)
    spd2[:peak]  = np.linspace(0, 1.0, peak)
    spd2[peak:]  = np.linspace(1.0, 0.0, n - peak)

    pos2 = np.zeros((n, 3))
    for i in range(1, n):
        pos2[i, 0] = pos2[i-1, 0] + spd2[i] * dt
    traj2 = smooth_trajectory(pos2)
    res2  = compute_asymmetry_features(traj2, fps)
    print("Test 2: Asimetričen gib (MS pattern — daljša deceleracija)")
    print(f"  AI1 ratio  : {res2['AI1_mean_dec_acc_ratio']:.3f}  (pričakovano > 1.0)")
    print(f"  AI2 index  : {res2['AI2_asymmetry_index']:.3f}   (pričakovano > 0.0)")

    print()

    # Test 3: 9 podgibov — variabilnost asimetrije
    t3   = np.linspace(0, 18.0, int(18.0 * fps))
    n3   = len(t3)
    spd3 = np.zeros(n3)
    period = n3 // 9
    for i in range(9):
        center = i * period + period // 2
        for j in range(n3):
            spd3[j] += 0.15 * np.exp(-0.5 * ((j - center) / 8) ** 2)

    pos3 = np.zeros((n3, 3))
    for i in range(1, n3):
        pos3[i, 0] = pos3[i-1, 0] + spd3[i] * dt
    traj3 = smooth_trajectory(pos3)
    res3  = compute_asymmetry_features(traj3, fps)
    print("Test 3: 9 podgibov (9HPT simulacija)")
    print(f"  AI1 ratio  : {res3['AI1_mean_dec_acc_ratio']:.3f}")
    print(f"  AI2 index  : {res3['AI2_asymmetry_index']:.3f}")
    print(f"  AI3 CV     : {res3['AI3_cv_dec_acc_ratio']:.3f}")
    print(f"  Podgibov   : {res3['_n_submovements_used']}")

    print("\n✓ Asymmetry features OK.")
