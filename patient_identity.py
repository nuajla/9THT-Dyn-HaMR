"""
patient_identity.py
===================
Skupna dolocitev identitete bolnika za VSE analize na bolnikih
(statistical_analysis, kontrola trajanja, SPM, GAMLSS).

Identiteta osebe = klinicni stolpec 'patient' (ista logika kot grupiranje
v gamlss_plot_patients.load_affected()). En patient_id je ena seja
(posnetek); ista oseba ima lahko vec sej.

Katera seja vstopi v analizo, doloca EKSPLICITEN seznam
excluded_sessions.csv (patient_id, razlog). Po izlocitvi mora imeti vsaka
oseba natanko eno sejo -- sicer se analiza ustavi (brez tihega povprecenja).

Kanonicni kljuc (patient_key) je patient_id preostale seje, zato imena
bolnikov nikoli ne zapustijo tega modula (v loge/izhode gre samo patient_id).
"""

from pathlib import Path

import pandas as pd

EXCLUDED_SESSIONS_CSV = Path(__file__).resolve().parent / "excluded_sessions.csv"
IDENTITY_COL = "patient"


def load_excluded_sessions(path=EXCLUDED_SESSIONS_CSV):
    """Vrne DataFrame (patient_id, razlog) izlocenih sej."""
    excl = pd.read_csv(path, encoding="utf-8-sig")
    excl["patient_id"] = excl["patient_id"].astype(str).str.strip()
    return excl


def find_duplicate_identities(df, id_col="patient_id"):
    """Seznam skupin patient_id, ki pripadajo isti osebi (samo patient_id)."""
    groups = df.groupby(IDENTITY_COL)[id_col].apply(lambda s: sorted(s.unique()))
    return sorted(g for g in groups if len(g) > 1)


def apply_patient_identity(df, id_col="patient_id", verbose=True):
    """
    Izloci seje iz excluded_sessions.csv in doda stolpec 'patient_key'
    (kanonicni patient_id osebe). Preveri, da ima vsaka oseba eno sejo.
    """
    if IDENTITY_COL not in df.columns:
        raise ValueError(f"Manjka stolpec identitete '{IDENTITY_COL}'.")
    if df[IDENTITY_COL].isna().any():
        bad = df.loc[df[IDENTITY_COL].isna(), id_col].tolist()
        raise ValueError(f"Seje brez identitete osebe: {bad}")

    excl = load_excluded_sessions()
    mask = df[id_col].isin(excl["patient_id"])
    if verbose:
        dup = find_duplicate_identities(df, id_col)
        print(f"Identiteta bolnika: {df[id_col].nunique()} sej, "
              f"{df[IDENTITY_COL].nunique()} oseb; vec sej: {dup}")
        for _, r in excl.iterrows():
            print(f"  Izlocena seja {r['patient_id']}: {r['razlog']}"
                  f"{'' if r['patient_id'] in set(df[id_col]) else ' (ni v podatkih)'}")

    out = df.loc[~mask].copy()
    remaining = find_duplicate_identities(out, id_col)
    if remaining:
        raise ValueError(
            "Oseba ima po izlocitvi se vec sej -- dopolni excluded_sessions.csv: "
            f"{remaining}")

    key = out.groupby(IDENTITY_COL)[id_col].transform("first")
    out["patient_key"] = key.values
    if verbose:
        print(f"  V analizo vstopi {out['patient_key'].nunique()} oseb.")
    return out
