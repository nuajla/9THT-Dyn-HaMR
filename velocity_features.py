"""
velocity_features.py
====================
Velocity and jerk features — kompatibilen z Zajc et al. (ROSUS 2026)
in razširjen z dimenzijsko pravilno normalizirano verzijo jerka.

Vse metrike se računajo na GLAJENIH trajektorijah (Savitzky-Golay),
ker so odvodi zelo občutljivi na visokofrekvenčni šum.

Značilnice (skupina H — "hitrost in sunkovitost"):
    H1   Koeficient variacije hitrosti           [brezdimenzijsko]
    J1   Povprečni absolutni jerk                [m/s³]   ← KOT V ZAJC ET AL.
    H2   Dimensionally-correct normalised jerk   [brezdimenzijsko]   ← Hogan-Sternad

Ozadje
------
H1 meri, kako spremenljiva je hitrost gibanja čez čas.
Gibanje s konstantno hitrostjo ima CV = 0. Zelo neenakomerna hitrost
ima visok CV.

J1 in H2 oba merita sunkovitost (gladkost) gibanja, ampak na drug način:

J1 = mean(|j_t|)
    - surov povprečni jerk v m/s³
    - to je tisto, kar Zajc et al. uporabljajo kot 'thumb_J1_mean_jerk'
    - prednost: direktno primerljivo z Zajc et al. (ROSUS 2026)
    - slabost: ni brezdimenzijsko, odvisno od trajanja in skale gibanja
    - klinična interpretacija (Zajc et al.): višji EDSS → NIŽJI J1
      (MS pacienti z večjo prizadetostjo se gibajo počasi in "gladko"
      ne zaradi izboljšane kontrole, ampak zaradi zmanjšane motorične
      avtomatizacije in togega/previdnega gibanja)

H2 = sqrt(∫|j(t)|² dt · T⁵ / L²)
    - dimenzijsko brezdimenzijsko (Hogan & Sternad 2009)
    - znano tudi kot Normalised Jerk Number (NJN)
    - sklicuj se nanj v nalogi kot na 'Hogan-Sternad normalised jerk'
    - prednost: invariantno glede na trajanje in skalo gibanja
    - slabost: novejša metrika, manj direktno primerljiva s Zajc et al.

Komentar k prejšnji verziji
---------------------------
Stara formula 'mean(|jerk|) · T²/L' v dokumentaciji opisana kot
brezdimenzijska, V RESNICI NI brezdimenzijska — ima enote 1/s. Zato
ni bila duration-invariantna (test pokazal, da se z 2x počasnejšim
gibanjem prepolovi). Ta verzija to napako popravi z uporabo formalno
pravilne Hogan-Sternad NJN definicije.

Literatura
----------
Hogan N., Sternad D. (2009). Sensitivity of smoothness measures to
movement duration, amplitude, and arrests. Journal of Motor Behavior,
41(6), 529-534. https://doi.org/10.3200/35-09-004-RC

Balasubramanian S., Melendez-Calderon A., Burdet E. (2012). A robust
and sensitive metric for quantifying movement smoothness. IEEE TBME,
59(8), 2126-2136.

Zajc Ž., Bizjak Ž., Brecl Jakob G., Burmen M., Špiclin Ž. (2026).
Kinematični parametri roke kot kvantitativni označevalci invalidnosti
in kognicije pri multipli sklerozi. ROSUS 2026.
"""

import numpy as np
from kinematics_base import FPS, compute_derivatives


# ---------------------------------------------------------------------------
# H1 — Koeficient variacije hitrosti
# ---------------------------------------------------------------------------

def h1_speed_cv(smoothed_points, fps=FPS):
    """
    H1: Koeficient variacije (CV) hitrosti gibanja.

    CV = σ(v) / μ(v)

    kjer je v skalarna hitrost (magnituda vektorja hitrosti) v vsakem framu.

    Visok CV → zelo spremenljiva hitrost (pogosto pospeševanje/upočasnjevanje)
    Nizek CV → relativno konstantna hitrost

    Parameters
    ----------
    smoothed_points : np.ndarray, shape [N, 3]
        Glajene 3D koordinate (izhod smooth_trajectory()).
    fps : float

    Returns
    -------
    float : koeficient variacije hitrosti [brezdimenzijsko]
    """
    derivs = compute_derivatives(smoothed_points, fps)
    speed = derivs['velocity_mag']

    speed_valid = speed[~np.isnan(speed)]
    if len(speed_valid) == 0:
        return np.nan

    mean_speed = np.mean(speed_valid)
    if mean_speed < 1e-10:
        return np.nan

    return float(np.std(speed_valid) / mean_speed)


# ---------------------------------------------------------------------------
# J1 — Povprečni absolutni jerk (Zajc et al.)
# ---------------------------------------------------------------------------

def j1_mean_jerk(smoothed_points, fps=FPS):
    """
    J1: Povprečni absolutni jerk gibanja (Zajc et al. 'thumb_J1_mean_jerk').

    J1 = mean(|j_t|)

    kjer je |j_t| magnituda jerka (tretjega odvoda pozicije) v vsakem framu.

    Enote: m/s³ (predpostavlja, da je vhod v metrih in fps v Hz).

    Klinična interpretacija (po Zajc et al., ROSUS 2026):
        Višji EDSS → nižji J1
        MS pacienti z večjo motorično prizadetostjo izvajajo gibe
        bolj počasi in "gladko" zaradi zmanjšane motorične avtomatizacije
        in kompenzacijske strategije previdnega gibanja, ne zaradi
        boljšega motoričnega nadzora.

    Parameters
    ----------
    smoothed_points : np.ndarray, shape [N, 3]
        Glajene 3D koordinate v METRIH.
    fps : float

    Returns
    -------
    float : povprečni absolutni jerk [m/s³]

    Notes
    -----
    Za neposredno primerljivost z Zajc et al. mora biti vhod v metrih
    in fps mora ustrezati zajemu (25 Hz v izvirni študiji).
    """
    derivs = compute_derivatives(smoothed_points, fps)
    jerk_mag = derivs['jerk_mag']

    jerk_valid = jerk_mag[~np.isnan(jerk_mag)]
    if len(jerk_valid) == 0:
        return np.nan

    return float(np.mean(jerk_valid))


# ---------------------------------------------------------------------------
# H2 — Hogan-Sternad normalised jerk (dimensionally correct)
# ---------------------------------------------------------------------------

def h2_normalised_jerk(smoothed_points, fps=FPS):
    """
    H2: Dimenzijsko pravilno normaliziran jerk po Hogan & Sternad (2009).

    Znan tudi kot Normalised Jerk Number (NJN):

        H2 = sqrt( ∫|j(t)|² dt · T⁵ / L² )

    kjer je:
        ∫|j(t)|² dt  : integral kvadrata jerka [m²/s⁵]
        T            : trajanje gibanja        [s]
        L            : prepotovana pot         [m]

    Dimenzijska analiza:
        [j²]     = m²/s⁶
        [∫j²dt]  = m²/s⁵
        [∫j²dt · T⁵/L²] = (m²/s⁵)·(s⁵/m²) = BREZDIMENZIJSKO ✓

    Visoka vrednost H2 → trzajoče, neenakomerno gibanje
    Nizka vrednost H2 → gladko, tekoče gibanje

    Klinična interpretacija:
        Za zdrave reach-to-grasp gibe v literaturi: ~5-20
        Za 9HPT (večstopno gibanje) so vrednosti bistveno višje (50-500+),
        ker se NJN ne sklicuje na minimum-jerk teorijo za en sam gib.

    Parameters
    ----------
    smoothed_points : np.ndarray, shape [N, 3]
        Glajene 3D koordinate (predpostavka: metri za primerljivost).
    fps : float

    Returns
    -------
    float : Hogan-Sternad NJN [brezdimenzijsko]

    Notes
    -----
    Za razliko od stare formule mean_jerk * T²/L (ki ima enote 1/s),
    je ta verzija RESNIČNO duration-invariantna: gib trajanja T in isti
    gib raztegnjen na 2T dobita ISTO vrednost H2.

    Tudi razlikuje se po POVPREČJU vs INTEGRALU: integral kvadrata
    jerka (uporabljen tukaj) je teoretsko upravičen iz minimum-jerk
    teorije, povprečje absolutnega jerka (stara formula) ni.
    """
    derivs = compute_derivatives(smoothed_points, fps)
    jerk_mag = derivs['jerk_mag']
    speed    = derivs['velocity_mag']

    valid_mask = ~np.isnan(jerk_mag) & ~np.isnan(speed)
    jerk_valid  = jerk_mag[valid_mask]
    speed_valid = speed[valid_mask]

    if len(jerk_valid) == 0:
        return np.nan

    n_valid = valid_mask.sum()
    T = n_valid / fps
    if T < 1e-6:
        return np.nan

    dt = 1.0 / fps

    # Pot L iz hitrosti (numerična ekvivalenca trapeznemu pravilu)
    L = float(np.sum(speed_valid) * dt)
    if L < 1e-10:
        return np.nan

    # Integral kvadrata jerka
    jerk_squared_integral = float(np.sum(jerk_valid ** 2) * dt)

    njn = np.sqrt(jerk_squared_integral * (T ** 5) / (L ** 2))

    return float(njn)


# ---------------------------------------------------------------------------
# Agregatna funkcija
# ---------------------------------------------------------------------------

def compute_velocity_features(smoothed_points, fps=FPS):
    """
    Izračun vseh značilnic skupine H (hitrost in sunkovitost).

    Vrača TRI značilnice:
        H1_speed_cv               : CV hitrosti
        J1_mean_jerk              : povprečni jerk v m/s³  (kot Zajc et al.)
        H2_normalised_jerk        : Hogan-Sternad NJN, brezdimenzijsko

    Pomembno: stara značilnica 'H2_mean_normalised_jerk' (z napačno
    formulo mean_jerk · T²/L) je odstranjena. Če je v starih CSV-jih,
    je treba izbrisati stolpec in ponovno izračunati.
    """
    return {
        'H1_speed_cv':        h1_speed_cv(smoothed_points, fps),
        'J1_mean_jerk':       j1_mean_jerk(smoothed_points, fps),
        'H2_normalised_jerk': h2_normalised_jerk(smoothed_points, fps),
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=== velocity_features.py self-test ===\n")
    np.random.seed(0)

    fps = 25.0
    n = int(8 * fps)
    t = np.linspace(0, 4 * np.pi, n)

    # Test 1: konstantna hitrost (krožno gibanje)
    circle = np.column_stack([0.1 * np.sin(t), 0.1 * np.cos(t), np.zeros(n)])
    res1 = compute_velocity_features(circle, fps)
    print("Test 1: Konstantna hitrost (krožno gibanje)")
    print(f"  H1 = {res1['H1_speed_cv']:.4f}  (pričakovano ~0)")
    print(f"  J1 = {res1['J1_mean_jerk']:.4f} m/s³")
    print(f"  H2 = {res1['H2_normalised_jerk']:.4f}  (Hogan-Sternad NJN)")
    print()

    # Test 2: trzajoče gibanje
    jerky = np.zeros((n, 3))
    for i in range(1, n):
        if i % 20 < 10:
            jerky[i, 0] = jerky[i-1, 0] + 0.005
        else:
            jerky[i, 0] = jerky[i-1, 0]
    res2 = compute_velocity_features(jerky, fps)
    print("Test 2: Trzajoče gibanje")
    print(f"  H1 = {res2['H1_speed_cv']:.4f}  (pričakovano visok)")
    print(f"  J1 = {res2['J1_mean_jerk']:.4f} m/s³  (pričakovano višji od Test 1)")
    print(f"  H2 = {res2['H2_normalised_jerk']:.4f}  (pričakovano višji od Test 1)")

    print("\n✓ Self-test zaključen.")