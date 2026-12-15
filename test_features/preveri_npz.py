import numpy as np
import pandas as pd
from pathlib import Path

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parents[1]


NPZ_MAPA = str(ROOT / "reconstructed_npz")
IZHOD_CSV = str(ROOT / "validacija_npz.csv")

FPS = 25.0
PRAG = 0.80
PRAG_SKOK = 0.05

def preveri(path):
    try:
        d = np.load(path, allow_pickle=True)
    except Exception as e:
        return {"datoteka": path.name, "status": "NAPAKA_BRANJE", "napaka": str(e),
                "K": 0, "idx": 0, "N": 0, "nan": 0, "skoki": 0, "veljavnih_pct": 0.0, "is_right": ""}

    # trans mora biti (K, N, 3)
    trans_raw = d["trans"]
    if trans_raw.ndim == 2:
        trans_raw = trans_raw[np.newaxis]   # (N,3) → (1,N,3)

    K = trans_raw.shape[0]

    # Izberi instanco: tista kjer je is_right > 0.5
    idx = 0
    is_right_str = ""
    if "is_right" in d.files:
        ir = np.array(d["is_right"])
        if ir.ndim == 2:     # (K, N)
            ir_mean = ir.mean(axis=1)   # (K,)
        elif ir.ndim == 1 and len(ir) == K:
            ir_mean = ir
        else:
            ir_mean = ir.flatten()[:K]
        is_right_str = str(np.round(ir_mean, 2).tolist())
        # Vzemi desno roko (is_right ~ 1.0)
        kandidati = np.where(ir_mean > 0.5)[0]
        if len(kandidati) > 0:
            idx = int(kandidati[0])
        else:
            idx = 0   # ni desne roke — vzemi prvo

    trans = trans_raw[idx]   # (N, 3)
    N = trans.shape[0]

    # NaN
    nan_mask = np.isnan(trans).any(axis=1)
    n_nan = int(nan_mask.sum())

    # Skoki
    diff = np.linalg.norm(np.diff(trans, axis=0), axis=1)
    jump_mask = np.zeros(N, dtype=bool)
    idx_j = np.where(diff > PRAG_SKOK)[0]
    if len(idx_j) > 0:
        jump_mask[idx_j] = True
        jump_mask[np.minimum(idx_j+1, N-1)] = True
    n_skoki = int((diff > PRAG_SKOK).sum())

    invalid = nan_mask | jump_mask
    n_valid = int((~invalid).sum())
    pct = round(n_valid / N, 4) if N > 0 else 0.0

    if pct >= PRAG:
        status = "OK" if n_skoki == 0 else "OK_SKOKI"
    else:
        status = "PREMALO_VELJAVNIH"

    return {
        "datoteka":      path.name,
        "status":        status,
        "napaka":        "" if pct >= PRAG else f"{pct*100:.1f}% < 80%  (NaN={n_nan}, skoki={n_skoki})",
        "K":             K,
        "idx":           idx,
        "N":             N,
        "trajanje_s":    round(N/FPS, 1),
        "nan":           n_nan,
        "skoki":         n_skoki,
        "veljavnih_pct": round(pct*100, 1),
        "is_right":      is_right_str,
    }


files = sorted(Path(NPZ_MAPA).glob("*.npz"))
print(f"\nNajdenih {len(files)} NPZ datotek\n")
print("-" * 95)

rows = []
ok = warn = fail = 0

for f in files:
    r = preveri(f)
    rows.append(r)

    if r["status"] == "OK":
        icon = "OK "; ok += 1
    elif r["status"] == "OK_SKOKI":
        icon = "!! "; warn += 1
    else:
        icon = "XX "; fail += 1

    print(f"{icon} {r['datoteka'][:48].ljust(48)}"
          f"  K={r['K']} idx={r['idx']}"
          f"  N={str(r['N']).rjust(5)}"
          f"  {str(r['veljavnih_pct']).rjust(5)}% veljavnih"
          f"  NaN={str(r['nan']).rjust(4)}"
          f"  skoki={str(r['skoki']).rjust(3)}"
          f"  [{r['status']}]")
    if r["napaka"]:
        print(f"   => {r['napaka']}")

print("\n" + "="*95)
print(f"POVZETEK:  OK={ok}  OPOZORILA(skoki)={warn}  ZAVRNJENI={fail}  SKUPAJ={len(files)}")
print("="*95)

df = pd.DataFrame(rows)
df.to_csv(IZHOD_CSV, index=False, encoding="utf-8-sig")
print(f"\nCSV: {IZHOD_CSV}")

bad = df[~df["status"].isin(["OK","OK_SKOKI"])]
if not bad.empty:
    print(f"\nZAVRŽENI ({len(bad)}):")
    for _, r in bad.iterrows():
        print(f"  XX {r['datoteka']}: {r['napaka']}")