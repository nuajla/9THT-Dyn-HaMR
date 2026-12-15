import pandas as pd
from pathlib import Path

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parent


healthy = pd.read_csv(str(ROOT / "Referencne krivulje/features_healthy_25fps_antialias.csv"))
affected = pd.read_csv(str(ROOT / "outputs/features_s_klinicnimi.csv"))

print("Zdravi - hand_length_m:")
print(healthy["hand_hand_length_m"].describe())

print("\nBolni - hand_length_m:")
print(affected["hand_hand_length_m"].describe())