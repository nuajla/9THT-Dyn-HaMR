"""
measure_dynhamr_jitter.py
=========================
Empirična izmera Dyn-HaMR jitter-a iz najpočasnejših segmentov v vseh pacientih.

LOGIKA:
  V najpočasnejših 10% framov je pacient bodisi:
    - mirujoč (zelo nizka hitrost)
    - gibajoč zelo počasi (počasno gibanje)

  V obeh primerih je frame-to-frame premik majhen in nam pove, kakšen je
  inherentni "šum floor" Dyn-HaMR rekonstrukcije. Iz tega lahko empirično
  izberemo pozicijski threshold za pause detekcijo:
      threshold = 3-5 × empirični jitter

Izhod:
  jitter_measurement.csv - mediana, p75, p95 frame-to-frame premika v
                            najpočasnejših segmentih, za vsakega pacienta
  Povzetek v terminalu: priporočen threshold

Uporaba:
  python measure_dynhamr_jitter.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
import traceback

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parents[1]



NPZ_DIR    = str(ROOT / "reconstructed_npz")
MANO_DIR   = str(ROOT / "mano")
OUTPUT_CSV = "jitter_measurement.csv"
FPS        = 25.0


def measure_jitter_one_npz(npz_path, mano_dir, fps):
    """
    Izmeri jitter v najpočasnejših segmentih za enega pacienta.

    Vrne dict z mediano, p75, p95 frame-to-frame premika.
    """
    from compute_all_features import run_forward_kinematics, compute_valid_mask
    from kinematics_base import prepare_trajectory, smooth_trajectory, compute_derivatives

    data = np.load(str(npz_path), allow_pickle=True)
    trans       = data['trans']
    root_orient = data['root_orient']
    betas       = data['betas']

    pb_raw = data['pose_body']
    pose_body = pb_raw.reshape(pb_raw.shape[0], pb_raw.shape[1], -1) \
                if pb_raw.ndim == 4 else pb_raw

    K = trans.shape[0]
    if 'is_right' in data:
        ir = data['is_right']
        if ir.ndim == 1 and len(ir) == K:
            ir_per_hand = ir.astype(bool)
        else:
            ir_per_hand = (ir[:K].mean(axis=1) > 0.5).astype(bool)
    else:
        ir_per_hand = np.array([True, False])[:K]

    path_lengths = []
    for i in range(K):
        v = compute_valid_mask(trans[i])
        pts = trans[i][v]
        path_lengths.append(
            float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
            if len(pts) > 1 else 0.0
        )
    active_idx = int(np.argmax(path_lengths))
    is_right_active = bool(ir_per_hand[active_idx])

    joints_21 = run_forward_kinematics(
        pose_body   = pose_body[active_idx],
        root_orient = root_orient[active_idx],
        trans       = trans[active_idx],
        betas       = betas[active_idx],
        is_right    = is_right_active,
        mano_dir    = mano_dir,
        batch_size  = 100,
    )

    result = {
        'file':         npz_path.stem,
        'active_hand':  'right' if is_right_active else 'left',
    }

    # Za palca in kazalca
    for finger_name, finger_idx in [('thumb', 4), ('index', 8)]:
        positions_raw = joints_21[:, finger_idx, :]
        valid = compute_valid_mask(positions_raw)
        positions_interp, _ = prepare_trajectory(positions_raw, valid)
        all_valid = np.ones(len(positions_raw), dtype=bool)
        positions_smooth = smooth_trajectory(positions_interp, all_valid)

        # Hitrost
        speed = compute_derivatives(positions_smooth, fps)['velocity_mag']
        speed_clean = np.nan_to_num(speed, nan=np.inf)

        # Najdi najpocasnejsi 10% framov
        # Po sortiranju vzemi prvih 10%
        n_slow = max(20, len(speed_clean) // 10)   # vsaj 20 framov
        sorted_indices = np.argsort(speed_clean)
        slow_indices = sorted_indices[:n_slow]

        # Frame-to-frame premiki za vse pare zaporednih najpocasnejsih framov
        # Najprej sortiraj indekse, da so po času
        slow_indices_sorted = np.sort(slow_indices)

        # Izberi samo pare, kjer sta indeksa zaporedna (razlika = 1)
        # To zagotovi, da merimo dejansko frame-to-frame v "miru"
        consecutive_pairs = []
        for i in range(len(slow_indices_sorted) - 1):
            if slow_indices_sorted[i+1] - slow_indices_sorted[i] == 1:
                consecutive_pairs.append(slow_indices_sorted[i])

        if len(consecutive_pairs) < 5:
            # Premalo zaporednih najpocasnejsih - vzemi raje 5-frame okna
            # iz najpocasnejsih obmocij
            displacements = []
            for idx in slow_indices_sorted[:n_slow // 2]:
                if idx + 5 < len(positions_smooth):
                    window = positions_smooth[idx:idx+5]
                    valid_w = ~np.any(np.isnan(window), axis=1)
                    if valid_w.sum() >= 3:
                        valid_pos = window[valid_w]
                        center = np.mean(valid_pos, axis=0)
                        max_dist = np.max(np.linalg.norm(valid_pos - center, axis=1))
                        displacements.append(2 * max_dist)
            displacements = np.array(displacements) if displacements else np.array([np.nan])
        else:
            # Standardni primer: frame-to-frame premiki v najpocasnejsih
            displacements = []
            for idx in consecutive_pairs:
                d = np.linalg.norm(positions_smooth[idx+1] - positions_smooth[idx])
                if not np.isnan(d):
                    displacements.append(d)
            displacements = np.array(displacements) if displacements else np.array([np.nan])

        # Pretvori v mm in shrani statistike
        displacements_mm = displacements * 1000

        result[f'{finger_name}_jitter_median_mm'] = float(np.median(displacements_mm))
        result[f'{finger_name}_jitter_p75_mm']    = float(np.percentile(displacements_mm, 75))
        result[f'{finger_name}_jitter_p95_mm']    = float(np.percentile(displacements_mm, 95))
        result[f'{finger_name}_jitter_max_mm']    = float(np.max(displacements_mm))
        result[f'{finger_name}_n_samples']        = len(displacements_mm)

        # Tudi peak hitrost za primerjavo
        result[f'{finger_name}_peak_speed_p95']   = float(np.percentile(
            speed_clean[speed_clean < np.inf], 95)) if np.any(speed_clean < np.inf) else np.nan

    return result


# ============================================================================
# Batch
# ============================================================================

def batch_measure(npz_dir, mano_dir, output_csv, fps):
    npz_dir = Path(npz_dir)
    files = sorted(npz_dir.glob('*.npz'))

    if not files:
        raise FileNotFoundError(f"Nobenih .npz v {npz_dir}")

    print(f"Najdeno {len(files)} datotek\n")

    rows = []
    errors = []

    for i, f in enumerate(files):
        print(f"[{i+1}/{len(files)}] {f.name[:50]}...", end='')
        try:
            row = measure_jitter_one_npz(f, mano_dir, fps)
            rows.append(row)
            tj = row['thumb_jitter_median_mm']
            ij = row['index_jitter_median_mm']
            print(f"  thumb jitter: {tj:.2f} mm, index: {ij:.2f} mm")
        except Exception as e:
            errors.append({'file': f.name, 'error': str(e)})
            print(f"  NAPAKA: {e}")
            traceback.print_exc()

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"\nShranjeno: {output_csv}  ({len(df)} pacientov)\n")

    return df


def print_summary(df):
    print("\n" + "=" * 70)
    print("DYN-HAMR JITTER - EMPIRIČNA IZMERA")
    print("=" * 70)

    for finger in ['thumb', 'index']:
        print(f"\n--- {finger.upper()} ---\n")

        for stat in ['median', 'p75', 'p95']:
            col = f'{finger}_jitter_{stat}_mm'
            vals = df[col]
            print(f"  Frame-to-frame premik ({stat}) v najpočasnejših:")
            print(f"    razpon:    {vals.min():.2f} - {vals.max():.2f} mm")
            print(f"    mediana:   {vals.median():.2f} mm")
            print(f"    povprečje: {vals.mean():.2f} mm (std {vals.std():.2f})")
            print()

    # ========================================================================
    # PRIPOROČILO ZA THRESHOLD
    # ========================================================================
    print("=" * 70)
    print("PRIPOROČEN THRESHOLD")
    print("=" * 70)

    # Vzemi median jitter čez vse paciente in oba prsta
    all_median_jitter_thumb = df['thumb_jitter_median_mm'].median()
    all_median_jitter_index = df['index_jitter_median_mm'].median()
    overall_median = np.median([all_median_jitter_thumb, all_median_jitter_index])

    all_p95_jitter_thumb = df['thumb_jitter_p95_mm'].median()
    all_p95_jitter_index = df['index_jitter_p95_mm'].median()
    overall_p95 = np.median([all_p95_jitter_thumb, all_p95_jitter_index])

    print(f"\n  Median frame-to-frame jitter čez celotno kohorto:")
    print(f"    thumb:    {all_median_jitter_thumb:.2f} mm")
    print(f"    index:    {all_median_jitter_index:.2f} mm")
    print(f"    skupno:   {overall_median:.2f} mm")

    print(f"\n  P95 jitter (zgornja meja 95% premikov v miru):")
    print(f"    skupno:   {overall_p95:.2f} mm")

    # Priporocila
    thr_3x = overall_median * 3
    thr_5x = overall_median * 3 + overall_p95 / 2   # kombinirana ocena
    thr_p99 = overall_p95 * 1.5

    print(f"\n  PRIPOROČENI THRESHOLD-I (pause detekcija):")
    print(f"    Konservativen   (3× median jitter):     {thr_3x:.1f} mm")
    print(f"    Priporočen      (median + p95):         {thr_5x:.1f} mm")
    print(f"    Liberalen       (1.5× p95):             {thr_p99:.1f} mm")

    print(f"\n  TVOJ TRENUTNI THRESHOLD: 5 mm")
    if overall_median > 5:
        print(f"  → To je MANJ od mediana jitter-ja ({overall_median:.1f} mm)")
        print(f"    Threshold je presub - jitter sam povzroci 'premikanje' v")
        print(f"    pavzah, in to klasificiramo kot 'gibanje'.")
        print(f"    Predlagam threshold {thr_5x:.0f}-{thr_p99:.0f} mm.")
    elif overall_median > 3:
        print(f"  → Je v ravni z median jitter ({overall_median:.1f} mm)")
        print(f"    Threshold morda preprenizek. Razmisli o {thr_5x:.0f} mm.")
    else:
        print(f"  → Je nad mediano jitter ({overall_median:.1f} mm) ✓")
        print(f"    Tukaj problem morda ni jitter, ampak nekaj drugega.")


if __name__ == '__main__':
    print("=" * 70)
    print("DYN-HAMR JITTER MEASUREMENT")
    print("=" * 70)
    print(f"  NPZ:  {NPZ_DIR}")
    print(f"  Out:  {OUTPUT_CSV}")
    print()

    df = batch_measure(NPZ_DIR, MANO_DIR, OUTPUT_CSV, FPS)
    print_summary(df)