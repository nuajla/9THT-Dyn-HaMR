"""
test_pause_features_batch.py
============================
Pažene pause detection na VSEH pacientih (vseh .npz datotekah)
in vrne celovit CSV z diagnostiko za vsakega.

Hitreje od polnega batch_process-a — preskoči vse značilnice razen
pause-related. Idealno za testiranje, ali nova pause detection
strategija deluje smiselno čez celotno kohorto.

Izhod:
  pause_test_results.csv  - vse pause značilnice + diagnostika za
                            palec in kazalec za vsakega pacienta
  Tudi izpis povzetka v terminalu.

Uporaba:
  Spodaj nastavi NPZ_DIR in MANO_DIR. Poženi:
      python test_pause_features_batch.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
import traceback

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parents[1]



# ============================================================================
# NASTAVITVE
# ============================================================================

NPZ_DIR = str(ROOT / "reconstructed_npz")
MANO_DIR = str(ROOT / "mano")
FPS = 25.0
OUTPUT_CSV = "pause_test_results.csv"



# ============================================================================
# Procesiranje enega pacienta
# ============================================================================

def process_one_npz(npz_path, mano_dir, fps):
    """Vrne dict s pause značilnicami za palec in kazalec."""
    from compute_all_features import run_forward_kinematics, compute_valid_mask
    from kinematics_base import prepare_trajectory, smooth_trajectory
    from pause_features import compute_pause_features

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

    # Aktivna roka (najdaljša pot)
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
    active_label = 'right' if is_right_active else 'left'

    # MANO FK
    joints_21 = run_forward_kinematics(
        pose_body   = pose_body[active_idx],
        root_orient = root_orient[active_idx],
        trans       = trans[active_idx],
        betas       = betas[active_idx],
        is_right    = is_right_active,
        mano_dir    = mano_dir,
        batch_size  = 100,
    )

    # Trajektorije za palca in kazalca
    thumb_raw = joints_21[:, 4, :]
    index_raw = joints_21[:, 8, :]

    valid_thumb = compute_valid_mask(thumb_raw)
    valid_index = compute_valid_mask(index_raw)

    thumb_interp, _ = prepare_trajectory(thumb_raw, valid_thumb)
    index_interp, _ = prepare_trajectory(index_raw, valid_index)

    all_valid = np.ones(len(thumb_raw), dtype=bool)
    thumb_smooth = smooth_trajectory(thumb_interp, all_valid)
    index_smooth = smooth_trajectory(index_interp, all_valid)

    N = len(thumb_smooth)

    # Pause features za palca in kazalca
    pause_thumb = compute_pause_features(
        thumb_smooth, fps,
        test_start=0, test_end=N
    )
    pause_index = compute_pause_features(
        index_smooth, fps,
        test_start=0, test_end=N
    )

    # Sestavi izhod s prefiksom thumb_/index_
    result = {
        'file':        npz_path.stem,
        'active_hand': active_label,
        'n_frames':    N,
        'duration_s':  N / fps,
    }
    for k, v in pause_thumb.items():
        result[f'thumb_{k}'] = v
    for k, v in pause_index.items():
        result[f'index_{k}'] = v

    return result


# ============================================================================
# Batch
# ============================================================================

def batch_test(npz_dir, mano_dir, output_csv, fps):
    npz_dir = Path(npz_dir)
    files = sorted(npz_dir.glob('*.npz'))

    if not files:
        raise FileNotFoundError(f"Nobenih .npz datotek v {npz_dir}")

    print(f"Najdeno {len(files)} datotek v {npz_dir}\n")

    rows = []
    errors = []

    for i, f in enumerate(files):
        print(f"[{i+1}/{len(files)}] {f.name}...", end='')
        try:
            row = process_one_npz(f, mano_dir, fps)
            rows.append(row)
            # Hitri povzetek v terminal
            tp = row['thumb_P1_pause_count']
            ip = row['index_P1_pause_count']
            tt = row['thumb__pause_threshold']
            print(f"  thumb: {tp} pavz, index: {ip} pavz, threshold: {tt:.4f} m/s")
        except Exception as e:
            errors.append({'file': f.name, 'error': str(e)})
            print(f"  NAPAKA: {e}")
            traceback.print_exc()

    if not rows:
        raise RuntimeError("Noben pacient ni bil uspešno procesiran.")

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"\nShranjeno: {output_csv}  ({len(df)} pacientov)")

    if errors:
        print(f"\n{len(errors)} pacientov je padlo:")
        for e in errors:
            print(f"  {e['file']}: {e['error']}")

    return df


# ============================================================================
# Povzetek čez vse paciente
# ============================================================================

def print_summary(df):
    print("\n" + "=" * 70)
    print("POVZETEK ČEZ VSE PACIENTE")
    print("=" * 70)

    for finger in ['thumb', 'index']:
        print(f"\n--- {finger.upper()} ---")

        # P1 pause count
        p1 = df[f'{finger}_P1_pause_count']
        print(f"  P1 pause count:")
        print(f"    razpon:        {p1.min()} - {p1.max()}")
        print(f"    mediana:       {p1.median():.1f}")
        print(f"    povprečje:     {p1.mean():.1f} ± {p1.std():.1f}")

        # P2 total pause time
        p2 = df[f'{finger}_P2_total_pause_time']
        print(f"  P2 total pause time [s]:")
        print(f"    razpon:        {p2.min():.2f} - {p2.max():.2f}")
        print(f"    mediana:       {p2.median():.2f}")
        print(f"    povprečje:     {p2.mean():.2f} ± {p2.std():.2f}")

        # P3 mean duration
        p3 = df[f'{finger}_P3_mean_pause_duration'].dropna()
        if len(p3) > 0:
            print(f"  P3 mean pause duration [s]:")
            print(f"    razpon:        {p3.min():.3f} - {p3.max():.3f}")
            print(f"    mediana:       {p3.median():.3f}")
            print(f"    povprečje:     {p3.mean():.3f} ± {p3.std():.3f}")

        # Diagnostika: pct below threshold
        pct = df[f'{finger}__pct_below_threshold']
        print(f"  % framov pod threshold-om:")
        print(f"    razpon:        {pct.min():.1f}% - {pct.max():.1f}%")
        print(f"    mediana:       {pct.median():.1f}%")
        print(f"    povprečje:     {pct.mean():.1f}% ± {pct.std():.1f}%")

        # Diagnostika: peak speeds
        p95 = df[f'{finger}__peak_speed_p95']
        p99 = df[f'{finger}__peak_speed_p99']
        print(f"  Peak speed p95 [m/s]:  mediana {p95.median():.3f}, povprečje {p95.mean():.3f}")
        print(f"  Peak speed p99 [m/s]:  mediana {p99.median():.3f}, povprečje {p99.mean():.3f}")
        print(f"  Razmerje p99/p95:      mediana {(p99/p95).median():.1f}×")

        # Threshold uporabljen
        thr = df[f'{finger}__pause_threshold']
        print(f"  Threshold [m/s]:       mediana {thr.median():.4f}, razpon {thr.min():.4f}-{thr.max():.4f}")

    # Detekcija problematičnih pacientov
    print("\n" + "=" * 70)
    print("PROBLEMATIČNI PACIENTI (potrebujejo pregled)")
    print("=" * 70)

    # Kriterij 1: > 50% framov pod threshold-om → preveč pavz
    problematic_high = df[
        (df['thumb__pct_below_threshold'] > 50) |
        (df['index__pct_below_threshold'] > 50)
    ]
    if len(problematic_high) > 0:
        print(f"\n  > 50% framov pod threshold-om (preveč 'pavz'):")
        for _, row in problematic_high.iterrows():
            print(f"    {row['file']}: thumb {row['thumb__pct_below_threshold']:.0f}%, "
                  f"index {row['index__pct_below_threshold']:.0f}%")
    else:
        print("\n  Noben pacient nima >50% framov pod threshold-om ✓")

    # Kriterij 2: 0 pavz → premalo
    no_pauses = df[
        (df['thumb_P1_pause_count'] == 0) |
        (df['index_P1_pause_count'] == 0)
    ]
    if len(no_pauses) > 0:
        print(f"\n  0 pavz detektiranih:")
        for _, row in no_pauses.iterrows():
            print(f"    {row['file']}: thumb {int(row['thumb_P1_pause_count'])}, "
                  f"index {int(row['index_P1_pause_count'])}")
    else:
        print("\n  Vsak pacient ima vsaj 1 pavzo ✓")

    # Kriterij 3: ekstremen p99/p95 razmerje (>5×) → veliki outlier-ji
    df['_ratio_thumb'] = df['thumb__peak_speed_p99'] / df['thumb__peak_speed_p95']
    df['_ratio_index'] = df['index__peak_speed_p99'] / df['index__peak_speed_p95']
    extreme_outliers = df[
        (df['_ratio_thumb'] > 5) | (df['_ratio_index'] > 5)
    ]
    if len(extreme_outliers) > 0:
        print(f"\n  Ekstremno razmerje p99/p95 (>5×, veliki outlier-ji):")
        for _, row in extreme_outliers.iterrows():
            print(f"    {row['file']}: thumb {row['_ratio_thumb']:.1f}×, "
                  f"index {row['_ratio_index']:.1f}×")
    else:
        print("\n  Noben pacient nima ekstremnega p99/p95 razmerja ✓")

    print("\n" + "=" * 70)
    print("PRIPOROČILA")
    print("=" * 70)
    median_thumb_pauses = df['thumb_P1_pause_count'].median()
    if 5 <= median_thumb_pauses <= 12:
        print(f"  ✓ Mediana pavz pri palcu = {median_thumb_pauses:.0f} - pričakovano za 9HPT")
    elif median_thumb_pauses < 5:
        print(f"  ⚠ Mediana pavz pri palcu = {median_thumb_pauses:.0f} - PREMALO")
        print(f"    Threshold (5%) je morda preprenizek za Dyn-HaMR signal.")
        print(f"    Razmisli o višjem threshold_fraction ali drugem pristopu.")
    else:
        print(f"  ⚠ Mediana pavz pri palcu = {median_thumb_pauses:.0f} - PREVEČ")
        print(f"    Threshold je morda previsok.")
        print(f"    Razmisli o nižjem threshold_fraction.")


# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    print("=" * 70)
    print("BATCH TEST: pause_features.py na vseh pacientih")
    print("=" * 70)
    print(f"  NPZ direktorij: {NPZ_DIR}")
    print(f"  MANO direktorij: {MANO_DIR}")
    print(f"  Izhodni CSV: {OUTPUT_CSV}")
    print()

    df = batch_test(NPZ_DIR, MANO_DIR, OUTPUT_CSV, FPS)
    print_summary(df)

    print("\n" + "=" * 70)
    print("KONČANO")
    print("=" * 70)
    print(f"  Procesiranih: {len(df)} pacientov")
    print(f"  Izhodna datoteka: {OUTPUT_CSV}")
    print(f"\n  Za pregled posameznih pacientov odpri CSV v Excel-u ali:")
    print(f"      pd.read_csv('{OUTPUT_CSV}').describe()")