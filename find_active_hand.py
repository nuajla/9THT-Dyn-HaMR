"""
analyze_finger_range.py
=======================
Sistematicna analiza finger_open_close_range cez vse Dyn-HaMR posnetke.

Cilj
----
Za vsakega pacienta:
  1. Izracunaj finger_open_close_range za vsak slot.
  2. Izracunaj path_length zapestja (kontrola).
  3. Po obeh kriterijih izberi "aktivno" roko.
  4. Pokazi, pri katerih pacientih se kriterija STRINJATA in pri katerih NE.

Output
------
CSV z vsemi metrikami in dvema izbiramo (po path_length, po finger_range).

Opozorilo
---------
Pri pacientih, kjer je en slot "haluciniran" (Dyn-HaMR napacno rekonstruira
roko, ki je v resnici skoraj negibna), lahko finger_range tudi za halucinacijo
vraca visoke vrednosti. Ta skripta je diagnosticna, ni produkcijski izbirnik.
"""

import numpy as np
import glob
import os
import pandas as pd

INPUT_DIR  = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\reconstructed_npz"
OUTPUT_CSV = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\diagnostika_izbira_finger_range.csv"


def compute_valid_mask(points, jump_threshold=0.5):
    """NaN + skoki > threshold med zaporednimi framemi → invalid."""
    valid = ~np.any(np.isnan(points), axis=1)
    if len(points) > 1:
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        for i in np.where(steps > jump_threshold)[0]:
            valid[i + 1] = False
    return valid


def slot_metrics(trans_slot, pose_slot):
    """
    Vrne dict z metrikami za en slot (eno roko).

    Parameters
    ----------
    trans_slot : np.ndarray, shape [N, 3]
    pose_slot  : np.ndarray, shape [N, 15, 3] ali [N, 45]

    Returns
    -------
    dict ali None ce slot ni uporaben
    """
    N = len(trans_slot)
    if N < 50:
        return None

    valid = compute_valid_mask(trans_slot)
    if valid.sum() < 50:
        return None

    # path_length na cistih (brez skokov)
    pts = trans_slot[valid]
    if len(pts) >= 2:
        steps = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        path_length = float(steps.sum())
    else:
        path_length = 0.0

    # pose_body razpon — vse dimenzije, povprecje
    if pose_slot.ndim == 3:
        pose_flat = pose_slot.reshape(N, -1)
    else:
        pose_flat = pose_slot
    pose_valid = pose_flat[valid]

    # Razpon po vsaki dimenziji (max - min), povprecje cez 45 dim
    pose_range_per_dim = pose_valid.max(axis=0) - pose_valid.min(axis=0)
    finger_range_mean = float(pose_range_per_dim.mean())

    # Dodatno: max range (najbolj aktiven sklep)
    finger_range_max = float(pose_range_per_dim.max())

    # Dodatno: std pose_body (alternativa range, manj obcutljiva na outlierje)
    finger_std_mean = float(pose_valid.std(axis=0).mean())

    return {
        'path_length_m':    path_length,
        'finger_range_mean': finger_range_mean,
        'finger_range_max':  finger_range_max,
        'finger_std_mean':   finger_std_mean,
        'n_valid_frames':    int(valid.sum()),
    }


def analyze_one_file(npz_path):
    """Vrne row za CSV: ena vrstica = en pacient."""
    name = os.path.splitext(os.path.basename(npz_path))[0]
    try:
        data = np.load(npz_path, allow_pickle=True)
    except Exception as e:
        return {'file': name, 'error': f'load: {e}'}

    if 'trans' not in data.files or 'pose_body' not in data.files:
        return {'file': name, 'error': 'manjkajo polja'}

    trans = np.asarray(data['trans'])         # (K, N, 3)
    pose  = np.asarray(data['pose_body'])     # (K, N, 15, 3)
    ir    = np.asarray(data['is_right'])      # (K, N)
    K = trans.shape[0]

    row = {'file': name, 'K_slots': K, 'N_frames': trans.shape[1]}

    metrics_per_slot = []
    for i in range(K):
        m = slot_metrics(trans[i], pose[i])
        is_r = bool(ir[i, 0] > 0.5) if ir.shape[0] > i else None
        if m is None:
            row[f'slot{i}_valid'] = False
            metrics_per_slot.append(None)
            continue
        row[f'slot{i}_valid']           = True
        row[f'slot{i}_is_right']        = is_r
        row[f'slot{i}_path_length_m']   = m['path_length_m']
        row[f'slot{i}_finger_range_mean'] = m['finger_range_mean']
        row[f'slot{i}_finger_range_max']  = m['finger_range_max']
        row[f'slot{i}_finger_std_mean']   = m['finger_std_mean']
        m['slot'] = i
        m['is_right'] = is_r
        metrics_per_slot.append(m)

    # Odlocitvena logika (samo ce K >= 2 in oba slota veljavna)
    valid_slots = [m for m in metrics_per_slot if m is not None]

    if K == 1 and len(valid_slots) == 1:
        m = valid_slots[0]
        row['selected_by_path']         = 'right' if m['is_right'] else 'left'
        row['selected_by_finger']       = row['selected_by_path']
        row['agreement_path_vs_finger'] = True
        row['path_ratio']               = np.nan
        row['finger_ratio']             = np.nan
    elif K >= 2 and len(valid_slots) >= 2:
        # Najdi slot z desno in slot z levo (ce sta razlicna)
        right_slots = [m for m in valid_slots if m['is_right']]
        left_slots  = [m for m in valid_slots if not m['is_right']]

        if right_slots and left_slots:
            mR = max(right_slots, key=lambda x: x['path_length_m'])
            mL = max(left_slots,  key=lambda x: x['path_length_m'])

            row['path_ratio']   = (max(mR['path_length_m'], mL['path_length_m']) /
                                   max(min(mR['path_length_m'], mL['path_length_m']), 1e-6))
            row['finger_ratio'] = (max(mR['finger_range_mean'], mL['finger_range_mean']) /
                                   max(min(mR['finger_range_mean'], mL['finger_range_mean']), 1e-6))

            sel_path   = 'right' if mR['path_length_m']   > mL['path_length_m']   else 'left'
            sel_finger = 'right' if mR['finger_range_mean'] > mL['finger_range_mean'] else 'left'

            row['selected_by_path']         = sel_path
            row['selected_by_finger']       = sel_finger
            row['agreement_path_vs_finger'] = (sel_path == sel_finger)
        else:
            # Vsi sloti so iste ročnosti — nepričakovano
            row['selected_by_path']         = 'AMBIG_same_handedness'
            row['selected_by_finger']       = 'AMBIG_same_handedness'
            row['agreement_path_vs_finger'] = None
            row['path_ratio']               = np.nan
            row['finger_ratio']             = np.nan
    else:
        row['selected_by_path']         = 'INVALID'
        row['selected_by_finger']       = 'INVALID'
        row['agreement_path_vs_finger'] = None

    return row


def main():
    files = sorted(glob.glob(os.path.join(INPUT_DIR, "**", "*.npz"), recursive=True))
    if not files:
        files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.npz")))
    print(f"Najdenih datotek: {len(files)}\n")

    rows = []
    for i, fp in enumerate(files):
        row = analyze_one_file(fp)
        rows.append(row)
        if (i + 1) % 20 == 0:
            print(f"  procesiranih {i + 1} / {len(files)}")

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    # --- Analiza ujemanja ---
    print(f"\nCSV shranjen: {OUTPUT_CSV}\n")

    two_slot = df[df['K_slots'] >= 2].copy()
    one_slot = df[df['K_slots'] == 1]

    print(f"K=1 (en slot, brez dileme): {len(one_slot)}")
    print(f"K>=2 (potencialna dilema):  {len(two_slot)}")

    valid = two_slot[two_slot['agreement_path_vs_finger'].notna()]
    if len(valid) > 0:
        agree    = valid[valid['agreement_path_vs_finger'] == True]
        disagree = valid[valid['agreement_path_vs_finger'] == False]
        print(f"\nMed K>=2 pacienti ({len(valid)} veljavnih):")
        print(f"  path in finger STRINJATA: {len(agree):3d} ({100*len(agree)/len(valid):.0f}%)")
        print(f"  path in finger SE NE STRINJATA: {len(disagree):3d} ({100*len(disagree)/len(valid):.0f}%)")

        if len(disagree) > 0:
            print(f"\nPacienti, kjer se kriterija NE STRINJATA:")
            cols_show = ['file', 'path_ratio', 'finger_ratio',
                         'selected_by_path', 'selected_by_finger']
            print(disagree[cols_show].to_string(index=False, max_colwidth=50))

        # distribucija razmerij
        print(f"\nDistribucija path_ratio (samo K>=2):")
        print(valid['path_ratio'].describe())
        print(f"\nDistribucija finger_ratio (samo K>=2):")
        print(valid['finger_ratio'].describe())


if __name__ == '__main__':
    main()
import numpy as np
import glob, os
import pandas as pd
from scipy.signal import find_peaks
from scipy.fft import rfft, rfftfreq

INPUT_DIR = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\reconstructed_npz"
FPS = 25.0

def hand_activity_signals(trans_slot, pose_slot, fps=FPS):
    """
    Za en slot (eno roko) izračuna več signalov,
    ki bi lahko ločevali aktivno od neaktivne.
    """
    N = len(trans_slot)
    if N < 50:
        return None

    # NaN handling
    v = ~np.any(np.isnan(trans_slot), axis=1)
    if v.sum() < 50:
        return None
    trans_clean = trans_slot[v]
    pose_clean = pose_slot[v]

    # 1. vertikalni razpon zapestja (9HPT ima gor-dol komponento)
    z = trans_clean[:, 2]  # ali [:, 1], odvisno od koord. sistema
    z_range = float(np.percentile(z, 95) - np.percentile(z, 5))

    # 2. cikličnost zapestja — FFT na vertikalni komponenti
    # pri 9HPT pričakujemo ~18 ciklov v ~30s = ~0.6 Hz
    z_centered = z - z.mean()
    if len(z_centered) >= 32:
        spectrum = np.abs(rfft(z_centered))
        freqs = rfftfreq(len(z_centered), 1/fps)
        # moc v območju 0.3 - 1.5 Hz (9HPT-podobno)
        band_mask = (freqs > 0.3) & (freqs < 1.5)
        band_power = float(spectrum[band_mask].sum())
        total_power = float(spectrum[1:].sum())
        cyclic_ratio = band_power / max(total_power, 1e-6)
    else:
        cyclic_ratio = 0.0

    # 3. razpon odpiranja prstov
    # vzamemo norm pose_body čez sklepe in pogledamo, ali se razpon
    # gibanja sklepov giblje med "zaprto" in "odprto"
    pose_flat = pose_clean.reshape(len(pose_clean), 45)
    # razpon (max - min) za vsako dimenzijo, povprečje
    pose_range_per_dim = pose_flat.max(axis=0) - pose_flat.min(axis=0)
    finger_open_close_range = float(pose_range_per_dim.mean())

    # 4. število velikih "premikov" zapestja (peakov v hitrosti)
    diffs = np.linalg.norm(np.diff(trans_clean, axis=0), axis=1)
    speed = diffs * fps  # m/s
    # filtriraj artefakte
    speed = speed[speed < 5.0]
    # peaki s pragom 0.2 m/s
    peaks, _ = find_peaks(speed, height=0.2, distance=int(fps * 0.3))
    n_peaks = len(peaks)

    return {
        'z_range_m': z_range,
        'cyclic_ratio_03_15Hz': cyclic_ratio,
        'finger_open_close_range_rad': finger_open_close_range,
        'n_velocity_peaks': n_peaks,
        'mean_speed_mps': float(speed.mean()) if len(speed) > 0 else 0.0,
    }


def analyze_file(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    trans = np.asarray(data['trans'])
    pose = np.asarray(data['pose_body'])
    ir = np.asarray(data['is_right'])
    K = trans.shape[0]

    results = []
    for i in range(K):
        sig = hand_activity_signals(trans[i], pose[i])
        if sig is None:
            continue
        sig['slot'] = i
        sig['is_right'] = float(ir[i, 0]) > 0.5
        results.append(sig)
    return results


# Testni pacienti
test_files = [
    "patient_188camP_2_20230601_14_18_36_000300_world_results.npz",  # tvoj problematični
    "patient_151camP_2_20240111_13_55_07_000300_world_results.npz",  # ekstreme
    "patient_003camP_2_20250116_14_41_23_000300_world_results.npz",  # ambiguen
    "patient_005camP_0_20231006_14_16_38_000300_world_results.npz",  # jasno levo
    "patient_071camP_2_20240924_10_51_22_000300_world_results.npz",  # jasno desno (kontrolni)
]

for fname in test_files:
    matches = glob.glob(os.path.join(INPUT_DIR, "**", fname), recursive=True)
    if not matches:
        print(f"{fname}: NI NAJDENO")
        continue
    fp = matches[0]
    print(f"\n=== {fname[:55]} ===")
    rows = analyze_file(fp)
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if len(df) == 2:
        for col in ['z_range_m', 'cyclic_ratio_03_15Hz',
                    'finger_open_close_range_rad', 'n_velocity_peaks', 'mean_speed_mps']:
            r = df[col].iloc[0] / max(df[col].iloc[1], 1e-6)
            print(f"  razmerje slot0/slot1 {col:30s} : {r:.2f}")