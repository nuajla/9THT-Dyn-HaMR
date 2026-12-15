import pandas as pd
from pathlib import Path

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parent

df = pd.read_csv(str(ROOT / "outputs/features.csv"))

# Outlierji
outliers = df[['file', 'hand_thumb_P1_pause_count', 'hand_test_duration_s']].copy()
outliers = outliers[(outliers['hand_thumb_P1_pause_count'] > 25) | 
                    (outliers['hand_thumb_P1_pause_count'] < 5)]
outliers = outliers.sort_values('hand_thumb_P1_pause_count', ascending=False)
print(outliers.to_string())