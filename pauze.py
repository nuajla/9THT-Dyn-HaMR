import pandas as pd
from scipy.stats import spearmanr

df = pd.read_csv(r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\outputs\features_s_klinicnimi.csv")
sub = df[['hand_O3_median_rotation_speed', 'edss', 'cogeval']].dropna()
r_edss, p_edss = spearmanr(sub['hand_O3_median_rotation_speed'], sub['edss'])
r_cog, p_cog = spearmanr(sub['hand_O3_median_rotation_speed'], sub['cogeval'])
print(f"O3 vs EDSS:   r={r_edss:.3f}, p={p_edss:.4f}")
print(f"O3 vs CogEval: r={r_cog:.3f}, p={p_cog:.4f}")