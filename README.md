# Analiza Dyn-HaMR posnetkov 9-HPT

Izracun kinematicnih znacilnic roke iz Dyn-HaMR rekonstrukcij (`.npz`), primerjava
s klinicnimi ocenami (EDSS, CogEval) in starostno odvisne normativne krivulje (GAMLSS)
na zdravih osebah.

## Namestitev

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Vse poti v skriptah so relativne na korensko mapo projekta, zato je skripte mogoce
pognati od koderkoli.

## Podatki, ki niso v repozitoriju

| Mapa / datoteka | Vsebina |
|---|---|
| `reconstructed_npz/` | Dyn-HaMR rekonstrukcije bolnikov (`*_world_results.npz`) |
| `Referencne krivulje/npz zdravih oseb/` | Dyn-HaMR rekonstrukcije zdravih oseb |
| `mano/` | MANO modela `MANO_RIGHT.pkl`, `MANO_LEFT.pkl` (licenca MANO) |
| `../patient_covariates_mean.csv`, `patient_mapping.xlsx` | klinicni podatki bolnikov (za `spoji_klinicne.py`) |

## Potek analize

### 1. Znacilnice
- `run.py` - pozene `compute_all_features.batch_process` na mapi `.npz` in zapise
  `outputs/features_patients.csv` (za zdrave: zakomentiran blok v `run.py`).
- `compute_all_features.py` - glavni pipeline (MANO forward kinematics + vse znacilnice).
- `*_features.py`, `kinematics_base.py` - posamezne skupine znacilnic
  (hitrost, pavze, SPARC, tremor, utrujenost, koordinacija, koti sklepov ...).

### 2. Bolniki in klinicne ocene
1. `spoji_klinicne.py` - spoji znacilnice s klinicnimi podatki -> `outputs/features_s_klinicnimi.csv`.
2. `statistical_analysis.py` - Spearman + FDR, regresije z EDSS/CogEval -> `outputs/statistics/`.
3. `make_regression_plots.py` - grafa korelacij in regresijskih koeficientov.
4. `duration_control_analysis.py` - kontrola vpliva trajanja testa.
5. `spm_visualisation_improved.py` - lokalizirana vizualizacija na mrezi roke.

`patient_identity.py` doloca identiteto bolnika enotno za vse analize,
`excluded_sessions.csv` pa izlocene seje.

### 3. Normativne krivulje (`Referencne krivulje/`)
1. `clean_csv.py` - pripravi `healthy_patients.csv` iz izvoza platforme.
2. `compare_healthy_fps.py` - ponovna obdelava zdravih pri 25 FPS (anti-alias) in primerjava s 40 FPS.
3. `gamlss_normative.py` - GAMLSS norme za cas izvedbe 9-HPT.
4. `gamlss_features_normative.py` - GAMLSS norme za kinematicne znacilnice
   (zdruzena leva in desna roka) -> `normative_features_combinedRandL/`.
5. `gamlss_plot_patients.py` - preslikava bolnikov na normativne krivulje.
6. `gamlss_edss_analysis.py` - povezava normativnih odklonov bolnikov z EDSS.

### Ostalo
- `kalibracija/` - kalibracija kamere.
- `test_features/` - pomozne diagnosticne skripte (niso del koncne analize).
