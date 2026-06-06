import numpy as np
import glob
import os

INPUT_DIR = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\reconstructed_npz"

files = sorted(glob.glob(os.path.join(INPUT_DIR, "**", "*.npz"), recursive=True))
if not files:
    files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.npz")))

if not files:
    print(f"Ni .npz datotek v {INPUT_DIR}")
    raise SystemExit

fp = files[0]
print(f"Pregled: {os.path.basename(fp)}\n")
data = np.load(fp, allow_pickle=True)
print(f"Kljuci: {data.files}\n")

for k in data.files:
    arr = np.asarray(data[k])
    print(f"  {k:25s}  shape={str(arr.shape):20s}  dtype={arr.dtype}")

print("\n--- root_orient detajl ---")
ro = np.asarray(data['root_orient'])
print(f"shape: {ro.shape}")
print(f"dtype: {ro.dtype}")
print(f"min, max: {ro.min():.4f}, {ro.max():.4f}")
print(f"prvih 3 frameov:")
print(ro[:3])

if 'is_right' in data.files:
    ir = np.asarray(data['is_right'])
    print(f"\nis_right: shape={ir.shape}, dtype={ir.dtype}, unique={np.unique(ir)}")