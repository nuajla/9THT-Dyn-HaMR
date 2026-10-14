"""
spoji_klinicne.py
Spoji features.csv + Excel mapping + klinični CSV v eno datoteko.

Struktura:
  features.csv  → stolpec 'file' vsebuje npr. patient_003camP_2_...
  Excel mapping → stolpca: patient_id (npr. patient_003), patient (ime+priimek)
  klinični CSV  → stolpec 'patient' (ime+priimek), edss, cogeval, age, sex...
"""

import pandas as pd
import unicodedata
import re
from pathlib import Path

# ── NASTAVI POTI ──────────────────────────────────────────────────────────────
FEATURES_CSV  = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\outputs\features_patients.csv"
MAPPING_EXCEL = r"C:\Users\ajlan\Downloads\patient_mapping.xlsx"  # <-- POPRAVI IME
KLINICNI_CSV  = r"C:\Users\ajlan\Desktop\Magistrska naloga\patient_covariates_mean.csv"  # <-- POPRAVI IME
IZHOD_CSV     = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\outputs\features_s_klinicnimi.csv"

# Stolpci v Excel mappingu (popravi če se razlikujeta)
MAPPING_ID_COL   = "Patient ID"
MAPPING_IME_COL  = "Original Patient Name"
# ─────────────────────────────────────────────────────────────────────────────


def normaliziraj(s):
    """Odstrani diakritike, presledke, male/velike → primerljiv string."""
    if pd.isna(s):
        return ""
    s = str(s).upper().strip()
    # Odstrani presledke in vezaje
    s = re.sub(r"[\s\-_]", "", s)
    # Normalizira unicode (diakritike → osnovna črka)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    return s


# ── Naloži datoteke ───────────────────────────────────────────────────────────
print("Nalagam datoteke...")
features = pd.read_csv(FEATURES_CSV)
mapping  = pd.read_excel(MAPPING_EXCEL)
klinicni = pd.read_csv(KLINICNI_CSV)

print(f"  features:  {len(features)} vrstic")
print(f"  mapping:   {len(mapping)} vrstic, stolpci: {list(mapping.columns)}")
print(f"  klinični:  {len(klinicni)} vrstic, stolpci: {list(klinicni.columns)}")

# ── Izvleci patient_XXX iz imena datoteke ─────────────────────────────────────
features["patient_id"] = features["file"].str.extract(r"(patient_\d+)")
print(f"\nPrikazujem prvih 5 patient_id vrednosti iz features:")
print(features["patient_id"].head())

# ── Normalizacija imen za matching ───────────────────────────────────────────
mapping["patient_id_clean"]  = mapping[MAPPING_ID_COL].str.strip().str.lower()
mapping["ime_norm"]          = mapping[MAPPING_IME_COL].apply(normaliziraj)
klinicni["ime_norm"]         = klinicni["patient"].apply(normaliziraj)

# ── Join 1: features + mapping ────────────────────────────────────────────────
features["patient_id_clean"] = features["patient_id"].str.strip().str.lower()
df = features.merge(
    mapping[["patient_id_clean", "ime_norm", MAPPING_IME_COL]],
    on="patient_id_clean",
    how="left"
)

n_brez = df["ime_norm"].isna().sum()
print(f"\nPo joinanju features + mapping: {n_brez} vrstic brez ujemanja")

# ── Join 2: + klinični podatki ────────────────────────────────────────────────
df = df.merge(
    klinicni,
    on="ime_norm",
    how="left",
    suffixes=("", "_klin")
)

# ── Preveri ujemanja ──────────────────────────────────────────────────────────
n_edss   = df["edss"].notna().sum()
n_cogeval = df["cogeval"].notna().sum()
print(f"Ujemanja z EDSS:    {n_edss}/{len(df)}")
print(f"Ujemanja z CogEval: {n_cogeval}/{len(df)}")

# ── Pokaži neujemajoče ───────────────────────────────────────────────────────
neujemajoci = df[df["edss"].isna()][["file", "patient_id", "ime_norm"]]
if len(neujemajoci) > 0:
    print(f"\nNEUJEMAJOČI ({len(neujemajoci)}):")
    print(neujemajoci.to_string())

# ── Shrani ────────────────────────────────────────────────────────────────────
# Odstrani podvojene - obdrži prvo ujemanje
df = df.drop_duplicates(subset=["file"], keep="first")
# Odstrani pomožne stolpce
df = df.drop(columns=["patient_id_clean", "ime_norm"], errors="ignore")
df.to_csv(IZHOD_CSV, index=False, encoding="utf-8-sig")
print(f"\nShranjeno: {IZHOD_CSV}")
print(f"Končni DataFrame: {df.shape[0]} vrstic × {df.shape[1]} stolpcev")