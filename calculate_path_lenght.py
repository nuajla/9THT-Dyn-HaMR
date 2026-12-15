import numpy as np
import glob, os
import pandas as pd
from pathlib import Path

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parent


INPUT_DIR = str(ROOT / "reconstructed_npz")
OUTPUT_CSV = str(ROOT / "diagnostika_izbira_roke.csv")
FPS = 25.0
MAX_SPEED_MPS = 2.0

def compute_valid_mask(points, fps=FPS, max_speed_mps=MAX_SPEED_MPS):
    N = len(points)
    valid = ~np.any(np.isnan(points), axis=1)
    if N > 1:
        steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
        for i in np.where(steps > max_speed_mps / fps)[0]:
            valid[i + 1] = False
    return valid

def path_length(trans_slot):
    v = compute_valid_mask(trans_slot)
    diffs = np.linalg.norm(np.diff(trans_slot, axis=0), axis=1)
    adjacent_valid = v[:-1] & v[1:]
    return float(np.sum(diffs[adjacent_valid])) if adjacent_valid.any() else 0.0

files = sorted(glob.glob(os.path.join(INPUT_DIR, "**", "*.npz"), recursive=True))
if not files:
    files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.npz")))

rows = []
for fp in files:
    name = os.path.splitext(os.path.basename(fp))[0]
    data = np.load(fp, allow_pickle=True)
    trans = np.asarray(data['trans'])  # (K, N, 3)
    ir = np.asarray(data['is_right'])  # (K, N)
    K = trans.shape[0]

    if K == 1:
        pl0 = path_length(trans[0])
        is_r = bool(ir[0, 0] > 0.5)
        rows.append({'file': name, 'K': K,
                     'path_L': pl0 if not is_r else np.nan,
                     'path_R': pl0 if is_r else np.nan,
                     'ratio': np.nan,
                     'selected_hand': 'right' if is_r else 'left',
                     'ambiguous': False})
    else:
        # najdi slot za levo in desno
        which = [bool(ir[i, 0] > 0.5) for i in range(K)]  # True = right
        pl = [path_length(trans[i]) for i in range(K)]
        # poskusi najti L in R
        pl_R = next((pl[i] for i in range(K) if which[i]), np.nan)
        pl_L = next((pl[i] for i in range(K) if not which[i]), np.nan)
        if np.isnan(pl_R) or np.isnan(pl_L) or min(pl_R, pl_L) < 1e-6:
            ratio = np.nan
            ambiguous = True
        else:
            ratio = max(pl_R, pl_L) / min(pl_R, pl_L)
            ambiguous = ratio < 2.0
        selected = 'right' if pl_R > pl_L else 'left'
        rows.append({'file': name, 'K': K,
                     'path_L': pl_L, 'path_R': pl_R,
                     'ratio': ratio,
                     'selected_hand': selected,
                     'ambiguous': ambiguous})

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)

print(f"Skupno: {len(df)}")
print(f"K=1 (en slot): {(df['K']==1).sum()}")
print(f"K=2+ (vec slotov): {(df['K']>=2).sum()}")
print(f"  ambiguen (razmerje < 2): {df['ambiguous'].sum()}")
print(f"  jasna izbira:            {(df['K']>=2).sum() - df['ambiguous'].sum()}")
print(f"\nCSV: {OUTPUT_CSV}")
print(f"\nDistribucija razmerja path_length pri K>=2:")
print(df.loc[df['K']>=2, 'ratio'].describe())
