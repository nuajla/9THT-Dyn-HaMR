# check_vertex_idx.py
# Bypass chumpy z dummy modulom

import sys
import pickle
import numpy as np
from types import ModuleType
from pathlib import Path

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parents[1]


# --- CHUMPY BYPASS ---
# Ustvarimo lažni chumpy modul, da pickle ne pokvari nalaganja
chumpy_mock = ModuleType('chumpy')

class MockArray:
    """Posnema chumpy.array — pretvori se v numpy array."""
    def __new__(cls, *args, **kwargs):
        if args:
            return np.array(args[0])
        return np.array([])

chumpy_mock.array = MockArray
chumpy_mock.ch = MockArray  

# Registriramo mock v sys.modules PRED pickle.load
sys.modules['chumpy'] = chumpy_mock
sys.modules['chumpy.ch'] = chumpy_mock

# --- NALAGANJE ---
def load_mano_raw(pkl_path):
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f, encoding='latin1')
    return data

path_right = str(ROOT / "mano/MANO_RIGHT.pkl")
path_left  = str(ROOT / "mano/MANO_LEFT.pkl")

print("=== DESNA ROKA ===")
rhand = load_mano_raw(path_right)
print("Ključi:", list(rhand.keys()))

v_r = np.array(rhand['v_template'])
print(f"v_template oblika: {v_r.shape}")

candidates = {
    'THUMB':  [744, 745, 746],
    'INDEX':  [316, 317, 318],
    'MIDDLE': [443, 444, 445],
    'RING':   [555, 556, 557],
    'PINKY':  [672, 673, 674],
}

print("\nKandidati fingertip (x, y, z) — desna roka:")
for finger, idxs in candidates.items():
    print(f"  {finger}:")
    for i in idxs:
        print(f"    idx {i:4d}: {v_r[i]}")

print("\n=== LEVA ROKA ===")
lhand = load_mano_raw(path_left)
v_l = np.array(lhand['v_template'])
print(f"v_template oblika: {v_l.shape}")

print("\nKandidati fingertip (x, y, z) — leva roka:")
for finger, idxs in candidates.items():
    print(f"  {finger}:")
    for i in idxs:
        print(f"    idx {i:4d}: {v_l[i]}")

print("\n=== PRIMERJAVA LEVA vs DESNA (isti indeksi) ===")
for finger, idxs in candidates.items():
    i = idxs[1]  # srednji kandidat
    print(f"  {finger} idx {i}: R={v_r[i].round(4)}  L={v_l[i].round(4)}")