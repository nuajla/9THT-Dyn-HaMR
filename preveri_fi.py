"""
preveri_fi.py
=============
Preveri distribucijo FI znacilnic (utruditev) po popravku fatigue_features.py.

Pricakovano po popravku:
  - FI1, FI3, FI4 v razponu [-1, +1]
  - Brez outlier-jev (|x| > 1.5)
  - Mediana okoli 0 za vecino pacientov

Uporaba:
  python preveri_fi.py
"""

import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================================
# Pot do features CSV - POPRAVI CE JE TVOJA DRUGACNA
# ============================================================================
FEATURES_CSV = "outputs/features.csv"


def main():
    csv_path = Path(FEATURES_CSV)

    if not csv_path.exists():
        # Probaj najti CSV avtomatsko
        print(f"Datoteka {FEATURES_CSV} ne obstaja. Iscem alternative...")
        candidates = list(Path("outputs").rglob("*.csv"))
        candidates = [c for c in candidates if "feature" in c.name.lower()
                      or "kinematic" in c.name.lower()]
        if candidates:
            print(f"Najdeni CSV-ji:")
            for c in candidates:
                print(f"  {c}")
            print(f"\nUporabljam: {candidates[0]}")
            csv_path = candidates[0]
        else:
            print("Noben CSV najden. Popravi pot v skripti.")
            return

    df = pd.read_csv(csv_path)
    print(f"\nNalozeno: {csv_path}")
    print(f"  Vrstic: {len(df)}, stolpcev: {len(df.columns)}\n")

    # Najdi FI stolpce
    fi_cols = [c for c in df.columns if 'FI' in c]

    if not fi_cols:
        print("Ni FI stolpcev v CSV-ju.")
        return

    print("=" * 100)
    print("DISTRIBUCIJA FI ZNACILNIC")
    print("=" * 100)
    print(f"{'Stolpec':<55} {'min':>10} {'max':>10} {'mediana':>10} {'std':>10} {'N_NaN':>6} {'Outliers':>10}")
    print("-" * 100)

    for col in fi_cols:
        if df[col].dtype not in [np.float64, np.float32, np.int64]:
            continue

        vals = df[col].dropna()
        n_nan = df[col].isna().sum()

        # Outlier: |x| > 1.5 (samo za normalizirane FI1, FI3, FI4)
        if 'FI5' in col or 'speed_trend' in col:
            # FI5 je slope - ni omejen
            n_outliers = '-'
        else:
            n_outliers = (vals.abs() > 1.5).sum()

        # Oznaci sumljive
        warning = ""
        if 'FI5' not in col and 'speed_trend' not in col:
            if vals.max() > 1.5 or vals.min() < -1.5:
                warning = "  <-- OUTLIER!"

        print(f"{col:<55} {vals.min():>10.3f} {vals.max():>10.3f} "
              f"{vals.median():>10.3f} {vals.std():>10.3f} {n_nan:>6} {str(n_outliers):>10}{warning}")

    # ========================================================================
    # Povzetek
    # ========================================================================
    print("\n" + "=" * 100)
    print("POVZETEK")
    print("=" * 100)

    fi3_thumb = next((c for c in fi_cols if 'FI3' in c and 'thumb' in c), None)
    fi3_index = next((c for c in fi_cols if 'FI3' in c and 'index' in c), None)

    if fi3_thumb:
        max_abs = df[fi3_thumb].abs().max()
        if max_abs <= 1.1:
            print(f"  [OK] FI3 thumb: max |x| = {max_abs:.3f} (v razponu [-1, +1])")
        else:
            print(f"  [PROBLEM] FI3 thumb: max |x| = {max_abs:.3f} (NI v razponu [-1, +1])")
            print(f"            -> Popravek robustnega deljenja morda ni stopil v veljavo")

    if fi3_index:
        max_abs = df[fi3_index].abs().max()
        if max_abs <= 1.1:
            print(f"  [OK] FI3 index: max |x| = {max_abs:.3f}")
        else:
            print(f"  [PROBLEM] FI3 index: max |x| = {max_abs:.3f}")

    # Prikazi tudi top 5 najvecjih FI3 vrednosti (ce so outlier-ji, ti pacienti so problem)
    if fi3_thumb:
        print(f"\n  Top 5 najvecjih |{fi3_thumb}|:")
        df_sorted = df.copy()
        df_sorted['_abs_fi3'] = df_sorted[fi3_thumb].abs()
        top5 = df_sorted.nlargest(5, '_abs_fi3')[['_abs_fi3', fi3_thumb]]
        for idx, row in top5.iterrows():
            print(f"    {row[fi3_thumb]:>10.3f}  (vrstica {idx})")


if __name__ == '__main__':
    main()