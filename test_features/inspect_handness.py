import numpy as np
import glob, os
from pathlib import Path

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parents[1]


INPUT_DIR = str(ROOT / "reconstructed_npz")
files = sorted(glob.glob(os.path.join(INPUT_DIR, "**", "*.npz"), recursive=True))
if not files:
    files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.npz")))

# preveri 5 datotek, da vidimo vzorec
for fp in files[:5]:
    name = os.path.basename(fp)
    data = np.load(fp, allow_pickle=True)
    ir = np.asarray(data['is_right'])         # (2, N)
    ro = np.asarray(data['root_orient'])      # (2, N, 3)

    print(f"\n=== {name} ===")
    print(f"is_right shape: {ir.shape}")
    print(f"  slot 0: unique={np.unique(ir[0])}, mean={ir[0].mean():.3f}")
    print(f"  slot 1: unique={np.unique(ir[1])}, mean={ir[1].mean():.3f}")

    # ali je slot konstanten skozi cas?
    print(f"  slot 0 konstanten?  {np.all(ir[0] == ir[0, 0])}")
    print(f"  slot 1 konstanten?  {np.all(ir[1] == ir[1, 0])}")

    # ali je root_orient v slotu 0 konstanten (placeholder)?
    ro0_var = np.std(ro[0], axis=0).sum()
    ro1_var = np.std(ro[1], axis=0).sum()
    print(f"  variabilnost root_orient[0]: {ro0_var:.4f}")
    print(f"  variabilnost root_orient[1]: {ro1_var:.4f}")
    if ro0_var < 0.001:
        print(f"  -> slot 0 je PLACEHOLDER (ni aktivne roke)")
    if ro1_var < 0.001:
        print(f"  -> slot 1 je PLACEHOLDER (ni aktivne roke)")