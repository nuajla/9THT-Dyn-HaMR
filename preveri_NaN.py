import numpy as np
from pathlib import Path

'''koliko NaN vrednosti dobimo iz npz datotek Dyn-HaMR?
Rezultati: (venv) PS C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR> python .\preveri_NaN.py
NaN delez pri Dyn-HaMR (n=38 rok):
  Mediana: 0.00%
  Max:     0.00%
  Min:     0.00%'''
NPZ_DIR = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\reconstructed_npz"

files = list(Path(NPZ_DIR).glob('*.npz'))
nan_pct_list = []

for f in files[:20]:  # samo prvih 20
    data = np.load(str(f), allow_pickle=True)
    trans = data['trans']
    
    for k in range(trans.shape[0]):
        nan_count = np.sum(np.any(np.isnan(trans[k]), axis=1))
        total = trans[k].shape[0]
        nan_pct_list.append(100 * nan_count / total)

print(f"NaN delez pri Dyn-HaMR (n={len(nan_pct_list)} rok):")
print(f"  Mediana: {np.median(nan_pct_list):.2f}%")
print(f"  Max:     {np.max(nan_pct_list):.2f}%")
print(f"  Min:     {np.min(nan_pct_list):.2f}%")