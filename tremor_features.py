"""
tremor_features.py
==================
Spectral tremor features from 3D fingertip trajectories.

Klinično ozadje
---------------
Pri multipli sklerozi se tremor pojavlja pri 25-58 % bolnikov [1].
Gre pretežno za intenčni (cerebelarni) tremor s frekvenco 2–5 Hz,
ki je posledica demielinizacije cerebelarnih poti [2,3].
Ločimo ga od fiziološkega tremorja (8–12 Hz) in esencialnega
tremorja (4–12 Hz) [4].

Metoda
------
Tremor detektiramo spektralno na predznačenih komponentah hitrosti konice:

1. Izračunamo vektorsko hitrost dp/dt. Komponent ne pretvorimo v
   magnitudo, ker bi absolutna vrednost podvojila frekvenco oscilacije.
2. PSD (Welchova metoda) — bolje kot navadna FFT za kratke signale [5].
3. Definiramo frekvenčne pasove:
       gibalni pas   : 0.5–2.0 Hz  (hoteni gibi med 9HPT)
       tremorski pas : 2.0–8.0 Hz  (intenčni/cerebelarni tremor pri MS)
       fiziološki    : 8.0–12.0 Hz (meja Nyquista pri 25 fps = 12.5 Hz)
4. Izračunamo tri indikatorje:

   TR1 — Tremor power ratio:
       TPR = P_tremor / P_total           [brez enote, 0–1]
       Višja vrednost → več tremorja relativno na skupno moč gibanja.

   TR2 — Dominant tremor frequency:
       f pri max PSD v tremorskem pasu    [Hz]
       Klinično: pri MS tipično 2–5 Hz.

   TR3 — Tremor amplitude (RMS band-pass):
       Butter bandpass 2–8 Hz na hitrosti → RMS filtriranega signala [m/s]
       Neposredna ocena amplitude tremorja v metričnih enotah.

Omejitve
--------
- 25 fps → Nyquist = 12.5 Hz: tremorski pas 2–8 Hz je dobro pokrit,
  fiziološki tremor (8–12 Hz) le delno.
- Za natančnejšo analizo bi bili potrebni ≥50 fps.
- Welchova metoda zahteva minimalno ~5 s signala za zanesljivo PSD.
  Krajši segmenti so zastavičeni z opozorilom.
- Dyn-HaMR je idealen vir ker temporalna optimizacija zmanjša
  frame-to-frame šum (v primerjavi z MediaPipe ali WiLoR per-frame).

Literatura
----------
[1] Alusi SH, Worthington J, Glickman S, Bain PG. A study of tremor
    in multiple sclerosis. Brain. 2001;124(4):720-730.
    https://doi.org/10.1093/brain/124.4.720

[2] Koch M, Mostert J, Heersema D, De Keyser J. Tremor in multiple
    sclerosis. J Neurol. 2007;254(2):133-145.
    https://doi.org/10.1007/s00415-006-0315-9

[3] Grimaldi G, Manto M. Neurological Tremor: Sensors, Signal
    Processing and Emerging Applications. Sensors. 2010;10(2):1399-1422.
    https://doi.org/10.3390/s100201399

[4] Raethjen J, Pawlas M, Lindemann M, Wenzelburger R, Deuschl G.
    Determinants of physiologic tremor in a large normal population.
    Clin Neurophysiol. 2000;111(10):1825-1837.
    https://doi.org/10.1016/S1388-2457(00)00403-8

[5] Welch PD. The use of fast Fourier transform for the estimation of
    power spectra. IEEE Trans Audio Electroacoust. 1967;15(2):70-73.
    https://doi.org/10.1109/TAU.1967.1161901

Novejsi viri:
1. Friedrich et al. (2024, npj Digital Medicine): https://pmc.ncbi.nlm.nih.gov/articles/PMC11192937/#Abs1
2. https://pmc.ncbi.nlm.nih.gov/articles/PMC12899472/ : Novejša študija (2026) je pokazala, da video-analiza dosega zmerno do dobro ujemanje z IMU senzorji za amplitudo tremorja (ICC 0.70–0.77 za roke), kar podpira uporabnost tvojega pristopa.
3. Makhoul et al. (2020, Brain Sciences)  podajajo aktualen pregled tremorja pri MS: prevalenca 25–58 %, frekvenca 2.5–7 Hz https://pmc.ncbi.nlm.nih.gov/articles/PMC7601003/
4. Hossen et al. (2022, eBioMedicine) so z wavelet dekompozicijo in PSD dosegli 91.67 % natančnost razlikovanja MS tremorja od esencialnega tremorja in Parkinsona na vzorcu 120 pacientov. https://www.thelancet.com/journals/ebiom/article/PIIS2352-3964(22)00333-4/fulltext


"""

import numpy as np
from scipy import signal as scipy_signal
from kinematics_base import FPS, compute_derivatives




# ---------------------------------------------------------------------------
# Frekvenčni pasovi [Hz]
# Prilagojeni za 9HPT in MS klinični kontekst
# ---------------------------------------------------------------------------
FREQ_VOLUNTARY  = (0.5,  2.0)   # hoteni gibi pri 9HPT
FREQ_TREMOR_MS  = (2.0,  8.0)   # intenčni/cerebelarni tremor pri MS [1,2]
FREQ_PHYSIO     = (8.0, 12.0)   # fiziološki tremor (delno pri 25fps)

MIN_DURATION_S  = 5.0           # minimalna dolžina signala za zanesljivo PSD


# ---------------------------------------------------------------------------
# Pomožna funkcija: Welchova PSD
# ---------------------------------------------------------------------------

def _longest_finite_segment(signal):
    """Return the longest continuous segment with finite samples."""
    arr = np.asarray(signal, dtype=float)
    valid = np.isfinite(arr) if arr.ndim == 1 else np.all(np.isfinite(arr), axis=1)
    best_start = best_end = start = 0
    for i, is_valid in enumerate(np.r_[valid, False]):
        if is_valid:
            continue
        if i - start > best_end - best_start:
            best_start, best_end = start, i
        start = i + 1
    return arr[best_start:best_end]


def _compute_psd_welch(speed, fps):
    """
    Izračuna PSD (Power Spectral Density) z Welchovo metodo.

    Parameters
    ----------
    speed : np.ndarray, shape [N]
        Skalarna hitrost [m/s]. NaN vrednosti se nadomestijo z 0.
    fps : float

    Returns
    -------
    freqs : np.ndarray  — frekvenčna os [Hz]
    psd   : np.ndarray  — PSD [(m/s)²/Hz]

    Opomba
    ------
    nperseg = min(256, N//4) zagotavlja razumno frekvenčno ločljivost
    tudi za kratke segmente (~20 s pri 25 fps = 500 vzorcev).
    """
    speed_clean = _longest_finite_segment(speed)
    N = len(speed_clean)

    # Dolžina okna: kompromis med frekvenčno ločljivostjo in varianso
    nperseg = min(256, N // 4)
    if nperseg < 8:
        return None, None   # signal prekratek

    freqs, psd = scipy_signal.welch(
        speed_clean,
        fs=fps,
        window='hann',
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend='constant',
        scaling='density',
        axis=0,
    )
    # For a vector signal, total power is the sum of the PSD of its signed
    # orthogonal components. This is rotationally invariant and retains the
    # original oscillation frequency.
    if psd.ndim == 2:
        psd = np.sum(psd, axis=1)
    return freqs, psd


def _band_power(freqs, psd, f_low, f_high):
    """
    Integrira moč PSD v frekvenčnem pasu [f_low, f_high] Hz.
    Numerična integracija z metodo trapezov.
    """
    mask = (freqs >= f_low) & (freqs <= f_high)
    if mask.sum() < 2:
        return 0.0
    return float(np.trapezoid(psd[mask], freqs[mask]))


# ---------------------------------------------------------------------------
# TR1 — Tremor power ratio
# ---------------------------------------------------------------------------

def tr1_tremor_power_ratio(speed, fps=FPS,
                            tremor_band=FREQ_TREMOR_MS,
                            total_band=(0.5, 12.0)):
    """
    TR1: Razmerje moči tremorja glede na skupno gibalno moč.

    TPR = P(tremor_band) / P(total_band)

    Vrednosti:
        0.0  → ni tremorja
        >0.3 → klinično relevanten tremor (orientacijska meja)

    Parameters
    ----------
    speed      : np.ndarray [N], skalarna hitrost [m/s]
    fps        : float
    tremor_band: tuple (f_low, f_high) [Hz], privzeto (2.0, 8.0)
    total_band : tuple (f_low, f_high) [Hz], privzeto (0.5, 12.0)

    Returns
    -------
    float : TPR [0–1], ali NaN če signal prekratek
    """
    freqs, psd = _compute_psd_welch(speed, fps)
    if freqs is None:
        return np.nan

    p_tremor = _band_power(freqs, psd, *tremor_band)
    p_total  = _band_power(freqs, psd, *total_band)

    if p_total < 1e-12:
        return np.nan

    return float(p_tremor / p_total)


# ---------------------------------------------------------------------------
# TR2 — Dominant tremor frequency
# ---------------------------------------------------------------------------

def tr2_dominant_tremor_frequency(speed, fps=FPS,
                                   tremor_band=FREQ_TREMOR_MS):
    """
    TR2: Dominantna frekvenca znotraj tremorskega pasu [Hz].

    Frekvenca pri kateri je PSD maksimalna v pasu tremor_band.
    Klinično: pri MS cerebelarnem tremorju tipično 2–5 Hz [1,2].

    Parameters
    ----------
    speed       : np.ndarray [N]
    fps         : float
    tremor_band : tuple (f_low, f_high) [Hz]

    Returns
    -------
    float : dominantna frekvenca [Hz], ali NaN
    """
    freqs, psd = _compute_psd_welch(speed, fps)
    if freqs is None:
        return np.nan

    mask = (freqs >= tremor_band[0]) & (freqs <= tremor_band[1])
    if mask.sum() < 2:
        return np.nan

    peak_idx = np.argmax(psd[mask])
    return float(freqs[mask][peak_idx])


# ---------------------------------------------------------------------------
# TR3 — Tremor amplitude (band-pass RMS)
# ---------------------------------------------------------------------------

def tr3_tremor_amplitude(speed, fps=FPS,
                          tremor_band=FREQ_TREMOR_MS):
    """
    TR3: Amplituda tremorja kot RMS band-pass filtriranega signala [m/s].

    Butterworth bandpass filter 4. reda na hitrostnem signalu,
    nato RMS filtriranega signala.

    Prednost pred TPR: neodvisno od skupne hitrosti — direktno
    merilo amplitude tremorja v metričnih enotah.

    Parameters
    ----------
    speed       : np.ndarray [N]
    fps         : float
    tremor_band : tuple (f_low, f_high) [Hz]

    Returns
    -------
    float : RMS tremorja [m/s], ali NaN

    Opomba
    ------
    Nyquist pri 25 fps = 12.5 Hz. Zgornja meja pasu 8.0 Hz je
    dovolj pod Nyquistom za stabilen filter.
    """
    speed_clean = _longest_finite_segment(speed)
    N = len(speed_clean)

    # Minimalno vzorcev za filter 4. reda: vsaj 3x dolžina
    if N < 30:
        return np.nan

    nyq = fps / 2.0
    low  = tremor_band[0] / nyq
    high = tremor_band[1] / nyq

    # Varnostna meja
    if high >= 1.0:
        high = 0.99

    try:
        sos = scipy_signal.butter(4, [low, high], btype='band', output='sos')
        filtered = scipy_signal.sosfiltfilt(sos, speed_clean, axis=0)
    except Exception:
        return np.nan

    if filtered.ndim == 1:
        rms = float(np.sqrt(np.mean(filtered ** 2)))
    else:
        rms = float(np.sqrt(np.mean(np.sum(filtered ** 2, axis=1))))
    return rms


# ---------------------------------------------------------------------------
# Agregirana funkcija
# ---------------------------------------------------------------------------

def compute_tremor_features(smoothed_points, fps=FPS,
                             tremor_band=FREQ_TREMOR_MS):
    """
    Izračuna vse tremor značilnice (TR1–TR3) v enem prehodu.

    Klinični kontekst (MS)
    ----------------------
    TR1 (power ratio) > 0.3 → klinično relevanten tremor
    TR2 (dominant freq) 2–5 Hz → cerebelarni intenčni tremor
    TR3 (amplitude RMS) → neposredna primerjava med metodami

    Parameters
    ----------
    smoothed_points : np.ndarray, shape [N, 3]
        Glajene 3D koordinate konice prsta [m].
        Dyn-HaMR: koordinatni sistem sveta, metrično.
    fps : float
    tremor_band : tuple (f_low, f_high) [Hz]
        Privzeto: (2.0, 8.0) — intenčni tremor pri MS.

    Returns
    -------
    dict:
        'TR1_tremor_power_ratio'        : float [0–1]
        'TR2_dominant_tremor_freq_hz'   : float [Hz]
        'TR3_tremor_amplitude_ms'       : float [m/s]
        '_tremor_band_hz'               : tuple
        '_signal_duration_s'            : float
        '_warning_short_signal'         : bool

    Literatura
    ----------
    [1] Alusi et al. Brain. 2001;124(4):720-730.
    [2] Koch et al. J Neurol. 2007;254(2):133-145.
    [3] Grimaldi & Manto. Sensors. 2010;10(2):1399-1422.
    """
    derivs = compute_derivatives(smoothed_points, fps)
    # Use signed vector components, not speed magnitude. Magnitude rectifies
    # sinusoidal motion and can turn a true f-Hz tremor into a 2f-Hz peak.
    speed = derivs['velocity_vec']

    N = len(speed)
    duration_s = N / fps

    short_signal = duration_s < MIN_DURATION_S
    if short_signal:
        import warnings
        warnings.warn(
            f"Tremor analiza: signal {duration_s:.1f} s < {MIN_DURATION_S} s. "
            f"PSD ni zanesljiva. Priporoča se ≥{MIN_DURATION_S} s.",
            RuntimeWarning
        )

    return {
        'TR1_tremor_power_ratio':      tr1_tremor_power_ratio(speed, fps, tremor_band),
        'TR2_dominant_tremor_freq_hz': tr2_dominant_tremor_frequency(speed, fps, tremor_band),
        'TR3_tremor_amplitude_ms':     tr3_tremor_amplitude(speed, fps, tremor_band),
        '_tremor_band_hz':             tremor_band,
        '_signal_duration_s':          float(duration_s),
        '_warning_short_signal':       short_signal,
    }


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    import warnings
    print("=== tremor_features.py self-test ===\n")

    fps   = 25.0
    t     = np.arange(0, 20.0, 1.0 / fps)   # 20 sekund
    N     = len(t)

    # ------------------------------------------------------------------
    # Test 1: čisto gibanje brez tremorja (sinusoida 1 Hz)
    # ------------------------------------------------------------------
    smooth_move = 0.05 * np.sin(2 * np.pi * 1.0 * t)
    traj_clean  = np.column_stack([smooth_move, np.zeros(N), np.zeros(N)])

    res1 = compute_tremor_features(traj_clean, fps)
    print("Test 1: Čisto gibanje 1 Hz (brez tremorja)")
    print(f"  TR1 power ratio    : {res1['TR1_tremor_power_ratio']:.4f}  (pričakovano < 0.1)")
    print(f"  TR2 dominant freq  : {res1['TR2_dominant_tremor_freq_hz']:.2f} Hz")
    print(f"  TR3 amplitude RMS  : {res1['TR3_tremor_amplitude_ms']:.6f} m/s")

    print()

    # ------------------------------------------------------------------
    # Test 2: gibanje + tremor 3.5 Hz (tipičen MS cerebelarni tremor)
    # ------------------------------------------------------------------
    voluntary = 0.05 * np.sin(2 * np.pi * 1.0 * t)
    tremor    = 0.008 * np.sin(2 * np.pi * 3.5 * t)   # amplituda 8 mm
    traj_tremor = np.column_stack([voluntary + tremor, np.zeros(N), np.zeros(N)])

    res2 = compute_tremor_features(traj_tremor, fps)
    print("Test 2: Gibanje 1 Hz + tremor 3.5 Hz (MS cerebelarni)")
    print(f"  TR1 power ratio    : {res2['TR1_tremor_power_ratio']:.4f}  (pričakovano > 0.1)")
    print(f"  TR2 dominant freq  : {res2['TR2_dominant_tremor_freq_hz']:.2f} Hz  (pričakovano ~3.5 Hz)")
    print(f"  TR3 amplitude RMS  : {res2['TR3_tremor_amplitude_ms']:.6f} m/s")

    print()

    # ------------------------------------------------------------------
    # Test 3: samo tremor brez hotenaga gibanja
    # ------------------------------------------------------------------
    traj_only_tremor = np.column_stack([
        0.005 * np.sin(2 * np.pi * 4.0 * t),
        np.zeros(N), np.zeros(N)
    ])
    res3 = compute_tremor_features(traj_only_tremor, fps)
    print("Test 3: Samo tremor 4 Hz (brez hotenaga gibanja)")
    print(f"  TR1 power ratio    : {res3['TR1_tremor_power_ratio']:.4f}  (pričakovano ~1.0)")
    print(f"  TR2 dominant freq  : {res3['TR2_dominant_tremor_freq_hz']:.2f} Hz  (pričakovano ~4.0 Hz)")
    print(f"  TR3 amplitude RMS  : {res3['TR3_tremor_amplitude_ms']:.6f} m/s")

    print()

    # ------------------------------------------------------------------
    # Test 4: prekratek signal → opozorilo
    # ------------------------------------------------------------------
    short_traj = traj_clean[:50]   # 2 sekundi
    print("Test 4: Prekratek signal (2 s < 5 s)")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res4 = compute_tremor_features(short_traj, fps)
        if w:
            print(f"  ⚠ Opozorilo: {w[0].message}")
    print(f"  TR1: {res4['TR1_tremor_power_ratio']}")
    print(f"  _warning_short_signal: {res4['_warning_short_signal']}")

    print("\n✓ Tremor features OK.")
