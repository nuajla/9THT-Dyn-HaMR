"""
grasp_kinematics_features.py
============================
Kinematika prijema (Grasp Kinematics — GK).

Klinično ozadje
---------------
Med 9HPT roka izvede zaporedje: pristop → odpiranje → prijem →
prenos → vstavljanje → sproščanje. Apertura med palcem (landmark[4])
in kazalcem (landmark[8]) se med pristopom poveča (roka se odpre),
nato zapre pri prijemu zatička [1,2].

Pri zdravih osebah je ta vzorec konsistenten in predvidljiv:
maksimalna apertura je proporcionalna velikosti predmeta in se
pojavi pri določenem trenutku med gibom [1].

Pri MS bolnikih so dokumentirane spremembe v kinematiki prijema:
  - zmanjšana maksimalna apertura (togost/spastičnost)
  - podaljšan čas do maksimalne aperture
  - večja variabilnost med poizkusi [3,4]

Parametri:
    GK1  Maksimalna apertura [m]
         Kako široko se roka odpre med 9HPT. Ocenjena kot 95. percentil
         (ne surov max) - robustno na posamezne frame z napačnim
         sledenjem.
         Normalizirana na dolžino dlani za primerjavo med metodami.

    GK2  Čas do maksimalne aperture [s]
         Test je ciklicen (~9 prijemov + ~9 vstavljanj), zato NI čas do
         enega globalnega vrha cele seje, temveč POVPREČJE trajanja
         odpiranja (prejšnji lokalni minimum -> naslednji lokalni
         maksimum aperture) čez vse zaznane posamezne prijeme.

    GK3  Apertura ob minimalnem gibanju [m]
         Povprečna apertura med premori (ko je roka pri miru).
         Odraža osnovno razprtost prstov v mirovanju.

    GK4  CV aperture [brez enote]
         Variabilnost aperture čez celoten test.
         Meri konsistentnost prijema — visok CV = nestabilen prijem.

    GK5  Korelacija apertura–hitrost [Pearson r]
         Ali se apertura odpre (povečuje) ko roka pospeši?
         Pri zdravih: negativna korelacija (hitrost ↑ → apertura ↓
         ko roka zaklene prijem pri vrhu hitrosti).
         Pri MS: oslabljena anti-fazna koordinacija [4].

Implementacija
--------------
Apertura = evklidska razdalja med THUMB_TIP (landmark[4]) in
           INDEX_TIP (landmark[8]).

Izračunano na SUROVIH interpoliranih koordinatah — ne na glajenih,
ker nas zanima geometrija, ne dinamika.

Normalizacija na dolžino dlani (wrist → middle_MCP) je obvezna
za primerjavo med metodami (Dyn-HaMR v metrih, WiLoR normaliziran).

Literatura
----------
[1] Jeannerod M. The timing of natural prehension movements.
    J Mot Behav. 1984;16(3):235-254.
    https://doi.org/10.1080/00222895.1984.10735319

[2] Castiello U. The neuroscience of grasping.
    Nat Rev Neurosci. 2005;6(9):726-736.
    https://doi.org/10.1038/nrn1744

[3] Tomassini V, et al. Cerebellar abnormalities in multiple
    sclerosis: evidence from MRI and novel functional MRI of
    finger movements. Mult Scler. 2005;11(1):48-57.
    https://doi.org/10.1191/1352458505ms1138oa

[4] Brichetto G, et al. Adaptive physical activity and multiple
    sclerosis. Neurodegener Dis Manag. 2013;3(5):401-413.
    https://doi.org/10.2217/nmt.13.44
"""

import numpy as np
from scipy.signal import find_peaks
from scipy.stats import pearsonr
from kinematics_base import FPS, compute_derivatives
from pause_features import detect_pauses, PAUSE_ABSOLUTE_THRESHOLD


# ---------------------------------------------------------------------------
# Apertura palec–kazalec
# ---------------------------------------------------------------------------

def _segment_grasp_events(aperture_norm, fps, min_event_duration_s=0.3):
    """
    Segment the aperture signal into individual open/close grasp cycles.

    9HPT is a REPEATED cyclic test (~9 pick-up + ~9 insertion cycles), so a
    single "time to global max aperture" over the whole recording is just
    the timestamp of one (possibly atypical) cycle, not a characteristic
    reach-to-open duration. Each event here is (start, peak): `start` is
    the nearest preceding local minimum (hand most closed) and `peak` is
    the following local maximum (hand most open) -- the within-cycle
    opening phase whose duration GK2 measures, analogous to the peg-event
    segmentation already used for DII in digit_independence_features.py.

    Parameters
    ----------
    aperture_norm : np.ndarray [N]
    fps : float
    min_event_duration_s : float
        Minimum spacing between consecutive peaks/troughs, and the
        minimum prominence fraction used to reject noise-level wiggles.

    Returns
    -------
    list of (start, peak) frame-index tuples, one per detected cycle.
    """
    N = len(aperture_norm)
    min_frames = max(1, int(round(min_event_duration_s * fps)))
    finite = np.isfinite(aperture_norm)
    if finite.sum() < 2 * min_frames or N < 2 * min_frames:
        return []

    ap_range = float(np.nanmax(aperture_norm) - np.nanmin(aperture_norm))
    if ap_range < 1e-9:
        return []

    ap = np.where(finite, aperture_norm, np.nanmin(aperture_norm))
    prominence = 0.15 * ap_range

    peaks, _ = find_peaks(ap, prominence=prominence, distance=min_frames)
    troughs, _ = find_peaks(-ap, prominence=prominence, distance=min_frames)

    events = []
    for pk in peaks:
        earlier_troughs = troughs[troughs < pk]
        start = int(earlier_troughs[-1]) if len(earlier_troughs) else 0
        if pk - start >= 1:
            events.append((start, int(pk)))
    return events


def _compute_aperture(thumb_raw, index_raw):
    """
    Izračuna aprturo (razdaljo) med palcem in kazalcem frame po frame.

    Parameters
    ----------
    thumb_raw : np.ndarray [N, 3]  — surove/interpolirane koordinate THUMB_TIP
    index_raw : np.ndarray [N, 3]  — surove/interpolirane koordinate INDEX_TIP

    Returns
    -------
    aperture : np.ndarray [N]  — razdalja [m ali norm. enote]
    """
    diff = thumb_raw - index_raw
    return np.linalg.norm(diff, axis=1)


# ---------------------------------------------------------------------------
# Agregirana funkcija
# ---------------------------------------------------------------------------

def compute_grasp_kinematics_features(thumb_interp, index_interp,
                                       thumb_smooth, fps=FPS,
                                       hand_length=None,
                                       absolute_threshold=PAUSE_ABSOLUTE_THRESHOLD,
                                       min_frames=None):
    """
    Izračuna vse GK značilnice (GK1–GK5).

    Parameters
    ----------
    thumb_interp : np.ndarray [N, 3]
        Linearne interpolirane koordinate THUMB_TIP [m].
        Uporabljene za GK1–GK4 (geometrija).
    index_interp : np.ndarray [N, 3]
        Linearne interpolirane koordinate INDEX_TIP [m].
    thumb_smooth : np.ndarray [N, 3]
        Glajene koordinate THUMB_TIP — za izračun hitrosti (GK5).
    fps : float
    hand_length : float or None
        Dolžina dlani [m] za normalizacijo. Če None, brez normalizacije.
        Priporoča se podati za primerjavo med metodami.
    absolute_threshold : float
        Prag za detekcijo premorov [m/s] — za GK3.
    min_frames : int
        Min. število frames za premor.

    Returns
    -------
    dict:
        'GK1_max_aperture_m'          : float [m ali norm.]
        'GK2_time_to_max_aperture_s'  : float [s]
        'GK3_rest_aperture_m'         : float [m ali norm.]
        'GK4_cv_aperture'             : float [brez enote]
        'GK5_aperture_speed_corr'     : float [Pearson r, –1 do 1]
        '_normalized'                 : bool
        '_hand_length_m'              : float or None

    Klinična interpretacija
    -----------------------
    GK1 zmanjšana  → omejena gibljivost / togost prstov
    GK2 podaljšan  → upočasnjen motorični odziv
    GK4 visok      → nestabilen, variabilen prijem
    GK5 negativen  → normalna anti-fazna koordinacija (hitrost ↑, apertura ↓)
    GK5 blizu 0    → oslabljena koordinacija (MS vzorec)

    Literatura
    ----------
    [1] Jeannerod (1984) J Mot Behav.
    [2] Castiello (2005) Nat Rev Neurosci.
    [3] Tomassini et al. (2005) Mult Scler.
    [4] Brichetto et al. (2013) Neurodegener Dis Manag.
    """
    N = len(thumb_interp)
    if min_frames is None:
        min_frames = max(1, int(round(0.30 * fps)))
    if N == 0 or len(index_interp) != N or len(thumb_smooth) != N:
        return {
            'GK1_max_aperture_m': np.nan,
            'GK2_time_to_max_aperture_s': np.nan,
            'GK3_rest_aperture_m': np.nan,
            'GK4_cv_aperture': np.nan,
            'GK5_aperture_speed_corr': np.nan,
            '_normalized': False,
            '_hand_length_m': hand_length,
            '_n_grasp_events': 0,
        }

    # Apertura na surovih koordinatah
    aperture = _compute_aperture(thumb_interp, index_interp)

    # Normalizacija na dolžino dlani (če podana)
    normalized = hand_length is not None and hand_length > 1e-6
    if normalized:
        aperture_norm = aperture / hand_length
    else:
        aperture_norm = aperture

    # ------------------------------------------------------------------
    # GK1: Maksimalna apertura
    # ------------------------------------------------------------------
    if not np.any(np.isfinite(aperture_norm)):
        return {
            'GK1_max_aperture_m': np.nan,
            'GK2_time_to_max_aperture_s': np.nan,
            'GK3_rest_aperture_m': np.nan,
            'GK4_cv_aperture': np.nan,
            'GK5_aperture_speed_corr': np.nan,
            '_normalized': normalized,
            '_hand_length_m': hand_length,
            '_n_grasp_events': 0,
        }
    # 95. percentil namesto surovega max() - en sam frame z napačnim
    # sledenjem (MANO za trenutek zgreši prst) sicer vrže nanmax v
    # fiziološko nesmiselno vrednost (opaženo razmerje do dolžine dlani
    # tudi >8, kar bi pomenilo ~80 cm odprtino roke).
    gk1 = float(np.nanpercentile(aperture_norm, 95))

    # ------------------------------------------------------------------
    # GK2: Čas do maksimalne aperture -- POVPREČJE PO POSAMEZNIH PRIJEMIH
    # ------------------------------------------------------------------
    # 9HPT je ciklicen test (~9 prijemov + ~9 vstavljanj); "čas do
    # globalnega maksimuma aperture" za CEL test je trenutek enega samega,
    # morda nereprezentativnega (ali napačno sledenega) cikla. Namesto
    # tega segmentiramo signal aperture na posamezne cikle odpiranja
    # (_segment_grasp_events: prejšnji lokalni minimum -> naslednji
    # lokalni maksimum) in GK2 porocamo kot povprečje trajanja odpiranja
    # čez vse zaznane cikle.
    grasp_events = _segment_grasp_events(aperture_norm, fps)
    n_grasp_events = len(grasp_events)
    if n_grasp_events >= 3:
        event_times = [(pk - start) / fps for start, pk in grasp_events]
        gk2 = float(np.mean(event_times))
    else:
        # Premalo zaznanih ciklov (prekratek/nenavaden posnetek) -- pade
        # nazaj na prejšnjo robustno oceno za cel test.
        reaching = np.flatnonzero(
            np.isfinite(aperture_norm) & (aperture_norm >= gk1))
        max_idx = int(reaching[0]) if len(reaching) > 0 \
            else int(np.nanargmax(aperture_norm))
        gk2 = float(max_idx / fps)

    # ------------------------------------------------------------------
    # GK3: Apertura med premori (mirovanje roke)
    # ------------------------------------------------------------------
    speed_thumb = compute_derivatives(thumb_smooth, fps)['velocity_mag']
    pauses, _   = detect_pauses(speed_thumb, fps,
                                 min_frames=min_frames,
                                 absolute_threshold=absolute_threshold)

    if len(pauses) > 0:
        pause_frames = []
        for start, end in pauses:
            pause_frames.extend(range(start, end))
        pause_frames = [f for f in pause_frames if f < N]
        gk3 = float(np.nanmean(aperture_norm[pause_frames])) \
              if len(pause_frames) > 0 else np.nan
    else:
        gk3 = np.nan

    # ------------------------------------------------------------------
    # GK4: CV aperture čez celoten test
    # ------------------------------------------------------------------
    mu_ap = np.nanmean(aperture_norm)
    gk4   = float(np.nanstd(aperture_norm) / mu_ap) \
            if mu_ap > 1e-10 else np.nan

    # ------------------------------------------------------------------
    # GK5: Korelacija apertura–hitrost
    # ------------------------------------------------------------------
    valid_corr = np.isfinite(speed_thumb[:N]) & np.isfinite(aperture_norm)
    speed_clean = speed_thumb[:N][valid_corr]
    ap_clean = aperture_norm[valid_corr]

    if (len(speed_clean) >= 10 and np.std(speed_clean) > 1e-12
            and np.std(ap_clean) > 1e-12):
        r, _ = pearsonr(ap_clean, speed_clean)
        gk5  = float(r)
    else:
        gk5 = np.nan

    return {
        'GK1_max_aperture_m':         gk1,
        'GK2_time_to_max_aperture_s': gk2,
        'GK3_rest_aperture_m':        gk3,
        'GK4_cv_aperture':            gk4,
        'GK5_aperture_speed_corr':    gk5,
        '_normalized':                normalized,
        '_hand_length_m':             hand_length,
        '_n_grasp_events':            n_grasp_events,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print("=== grasp_kinematics_features.py self-test ===\n")

    fps = 25.0
    N   = int(20.0 * fps)   # 20 sekund
    t   = np.linspace(0, 20.0, N)

    # Simulacija: palec se oddaljuje in približuje kazalcu (9 ciklov)
    aperture_signal = 0.05 + 0.03 * np.abs(np.sin(np.pi * 9 * t / 20.0))

    # Thumb gre naravnost, index miruje
    thumb = np.column_stack([
        0.1 * np.sin(2 * np.pi * 0.5 * t),
        aperture_signal,
        np.zeros(N),
    ])
    index = np.column_stack([
        0.1 * np.sin(2 * np.pi * 0.5 * t),
        np.zeros(N),
        np.zeros(N),
    ])

    from kinematics_base import smooth_trajectory
    thumb_s = smooth_trajectory(thumb)

    res = compute_grasp_kinematics_features(
        thumb_interp=thumb,
        index_interp=index,
        thumb_smooth=thumb_s,
        fps=fps,
        hand_length=0.10,   # 10 cm dlani
    )

    print("Test 1: Simuliran 9HPT prijem (9 ciklov odpiranje/zapiranje)")
    print(f"  GK1 max apertura      : {res['GK1_max_aperture_m']:.4f}  (norm. na dolžino dlani)")
    print(f"  GK2 čas do max ap.    : {res['GK2_time_to_max_aperture_s']:.2f} s")
    print(f"  GK3 apertura v miru   : {res['GK3_rest_aperture_m']}")
    print(f"  GK4 CV aperture       : {res['GK4_cv_aperture']:.4f}")
    print(f"  GK5 korelacija ap-v   : {res['GK5_aperture_speed_corr']:.4f}")
    print(f"  Normalizirano         : {res['_normalized']}")

    print()

    # Test 2: Brez normalizacije
    res2 = compute_grasp_kinematics_features(
        thumb_interp=thumb,
        index_interp=index,
        thumb_smooth=thumb_s,
        fps=fps,
        hand_length=None,
    )
    print("Test 2: Brez normalizacije (hand_length=None)")
    print(f"  GK1 max apertura [m]  : {res2['GK1_max_aperture_m']:.4f}")
    print(f"  Normalizirano         : {res2['_normalized']}")

    print("\n✓ Grasp kinematics features OK.")
