import pandas as pd

healthy = pd.read_csv(r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\Referencne krivulje\features_healthy_25fps_antialias.csv")
affected = pd.read_csv(r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\outputs\features_s_klinicnimi.csv")

print("Zdravi - hand_length_m:")
print(healthy["hand_hand_length_m"].describe())

print("\nBolni - hand_length_m:")
print(affected["hand_hand_length_m"].describe())