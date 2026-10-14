"""
gamlss_edss_analysis.py
=======================
Povezava normativnih odklonov (GAMLSS z-vrednosti bolnikov glede na zdrave)
z EDSS. Vhod: affected_subject_percentiles.csv iz gamlss_plot_patients.py.

Metoda je usklajena s stevilkami v magistrski (preverjeno na stanju pred
deduplikacijo, n = 162):
  1. Mediana |z| na bolnika (cez vse znacilnice)
  2. Spearman mediana |z| ~ EDSS: vsi, starost 24-56 (razpon norme), izven razpona
  3. Povprecna mediana |z| pri EDSS 0 in EDSS >= 4
  4. Obcutljivost: mediana |z| brez GK1, K2, GK4
  5. Po znacilnicah: Spearman |z| ~ EDSS, FDR (BH) cez vse znacilnice
  6. Kontrola trajanja: delna Spearmanova korelacija |z| ~ EDSS
     (kovariata hand_test_duration_s), FDR cez vse znacilnice
  7. GK1 in K2: surove vrednosti ~ EDSS znotraj bolnikov
Dodatno: delez opazovanj izven pasov 10.-90. in 3.-97. centila.

Identiteta bolnika: patient_identity.py (ena seja na osebo).
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from patient_identity import apply_patient_identity  # noqa: E402
from duration_control_analysis import partial_spearman, DURATION_COL  # noqa: E402

PERCENTILES_CSV = Path(__file__).resolve().parent / "normative_features_with_affected" / "affected_subject_percentiles.csv"
CLINICAL_CSV = ROOT / "outputs" / "features_s_klinicnimi.csv"
OUTPUT_DIR = PERCENTILES_CSV.parent
NORM_AGE_RANGE = (24, 56)   # starostni razpon zdravih (healthy_patients.csv)
SENSITIVITY_DROP = ["hand_grasp_GK1_max_aperture_m", "hand_coord_K2_distance_cv",
                    "hand_grasp_GK4_cv_aperture"]
RAW_CHECK = ["hand_grasp_GK1_max_aperture_m", "hand_coord_K2_distance_cv"]
MIN_N = 10


def _fdr(p):
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = ~np.isnan(p)
    if ok.any():
        out[ok] = multipletests(p[ok], method="fdr_bh")[1]
    return out


def _median_abs_z(perc, key):
    return (perc.assign(abs_z=perc["normative_z"].abs())
            .groupby(key).agg(median_abs_z=("abs_z", "median"), age=("age", "first")))


def analyse(perc, clin, raw, key="patient_id", output_dir=OUTPUT_DIR):
    """
    perc: dolga tabela GAMLSS (key, feature, age, percentile, normative_z)
    clin: key, edss, duration (ena vrstica na osebo)
    raw:  surove vrednosti znacilnic + edss (ena vrstica na sejo v analizi)
    """
    perc = perc.dropna(subset=["percentile", "normative_z"])
    res = {
        "n_patients": perc[key].nunique(),
        "m_features": perc["feature"].nunique(),
        "out_10_90": float(((perc["percentile"] < 0.10) | (perc["percentile"] > 0.90)).mean()),
        "out_3_97": float(((perc["percentile"] < 0.03) | (perc["percentile"] > 0.97)).mean()),
    }

    per_pat = _median_abs_z(perc, key).reset_index().merge(clin, on=key, how="left")
    s = per_pat.dropna(subset=["median_abs_z", "edss"])
    in_range = s["age"].between(*NORM_AGE_RANGE)
    for tag, sub in [("all", s), ("24_56", s[in_range]), ("outside", s[~in_range])]:
        r, p = spearmanr(sub["median_abs_z"], sub["edss"])
        res[f"rho_{tag}"], res[f"p_{tag}"], res[f"n_{tag}"] = r, p, len(sub)
    for tag, m in [("edss0", s["edss"] == 0), ("edss_ge4", s["edss"] >= 4)]:
        res[f"mean_median_abs_z_{tag}"] = float(s.loc[m, "median_abs_z"].mean())
        res[f"n_{tag}"] = int(m.sum())

    red = _median_abs_z(perc[~perc["feature"].isin(SENSITIVITY_DROP)], key).reset_index()
    red = red.merge(clin, on=key).dropna(subset=["median_abs_z", "edss"])
    res["rho_without_GK1_K2_GK4"] = spearmanr(red["median_abs_z"], red["edss"])[0]

    for col in RAW_CHECK:
        r = raw[[col, "edss"]].apply(pd.to_numeric, errors="coerce").dropna()
        res[f"raw_rs_{col}"], res[f"raw_n_{col}"] = spearmanr(r[col], r["edss"])[0], len(r)

    rows = []
    long = perc.merge(clin, on=key, how="left").assign(abs_z=lambda d: d["normative_z"].abs())
    for feature, g in long.dropna(subset=["abs_z", "edss"]).groupby("feature"):
        if len(g) < MIN_N:
            continue
        r, p = spearmanr(g["abs_z"], g["edss"])
        gd = g.dropna(subset=["duration"])
        rp, pp = partial_spearman(gd["abs_z"].values, gd["edss"].values, gd["duration"].values)
        rows.append({"feature": feature, "n": len(g), "rho_abs_z": r, "p": p,
                     "rho_partial_duration": rp, "p_partial_duration": pp})
    tab = pd.DataFrame(rows)
    tab["p_fdr"] = _fdr(tab["p"])
    tab["significant"] = tab["p_fdr"] < 0.05
    tab["p_fdr_partial_duration"] = _fdr(tab["p_partial_duration"])
    tab["significant_partial_duration"] = tab["p_fdr_partial_duration"] < 0.05
    tab = tab.sort_values("p_fdr").reset_index(drop=True)
    sig = tab[tab["significant"]]
    res["m_tested"] = len(tab)
    res["n_sig_fdr"] = len(sig)
    res["n_sig_fdr_positive"] = int((sig["rho_abs_z"] > 0).sum())
    res["n_sig_fdr_partial"] = int(tab["significant_partial_duration"].sum())

    if output_dir is not None:
        tab.to_csv(Path(output_dir) / "gamlss_edss.csv", index=False, encoding="utf-8-sig")
        per_pat[[key, "age", "edss", "median_abs_z"]].to_csv(
            Path(output_dir) / "gamlss_patient_median_abs_z.csv", index=False, encoding="utf-8-sig")
        pd.Series(res).to_csv(Path(output_dir) / "gamlss_edss_summary.csv", header=["value"],
                              encoding="utf-8-sig")
    return res, tab


def load_inputs():
    df = apply_patient_identity(pd.read_csv(CLINICAL_CSV, low_memory=False))
    df["edss"] = pd.to_numeric(df["edss"], errors="coerce")
    clin = pd.DataFrame({
        "patient_id": df["patient_key"],
        "edss": df["edss"],
        "duration": pd.to_numeric(df[DURATION_COL], errors="coerce"),
    })
    return clin, df


def print_summary(res, tab):
    print(f"Bolniki: {res['n_patients']}, znacilnice: {res['m_features']}")
    print(f"Delez izven 10.-90. centila: {res['out_10_90']:.1%} (pricakovano 20 %)")
    print(f"Delez izven 3.-97. centila:  {res['out_3_97']:.1%} (pricakovano 6 %)")
    for tag, lab in [("all", "vsi"), ("24_56", "24-56 let"), ("outside", "izven 24-56")]:
        print(f"mediana|z| ~ EDSS, {lab:11s}: rho={res[f'rho_{tag}']:.3f}, "
              f"p={res[f'p_{tag}']:.2g}, n={res[f'n_{tag}']}")
    print(f"povprecna mediana|z|: EDSS 0 (n={res['n_edss0']}) = {res['mean_median_abs_z_edss0']:.3f}; "
          f"EDSS >= 4 (n={res['n_edss_ge4']}) = {res['mean_median_abs_z_edss_ge4']:.3f}")
    print(f"brez GK1, K2, GK4: rho={res['rho_without_GK1_K2_GK4']:.3f}")
    print(f"po znacilnicah: {res['n_sig_fdr']}/{res['m_tested']} znacilnih po FDR, "
          f"od tega {res['n_sig_fdr_positive']} pozitivnih")
    sig = tab[tab["significant"]]
    print("  negativne:", sig.loc[sig["rho_abs_z"] < 0, "feature"].str.replace("hand_", "").tolist())
    top = tab.reindex(tab["rho_abs_z"].abs().sort_values(ascending=False).index).head(7)
    print("  top 7:", [(f.replace("hand_", ""), round(r, 3)) for f, r in top[["feature", "rho_abs_z"]].values])
    sp = tab[tab["significant_partial_duration"]]
    print(f"s kontrolo trajanja (q<0,05): {res['n_sig_fdr_partial']}/{res['m_tested']}:",
          [(f.replace("hand_", ""), round(r, 3), round(q, 4)) for f, r, q in
           sp[["feature", "rho_partial_duration", "p_fdr_partial_duration"]].values])
    for col in RAW_CHECK:
        print(f"{col.replace('hand_', '')} surovo ~ EDSS: r_s={res[f'raw_rs_{col}']:.3f} "
              f"(n={res[f'raw_n_{col}']})")


if __name__ == "__main__":
    clin, raw = load_inputs()
    res, tab = analyse(pd.read_csv(PERCENTILES_CSV), clin, raw)
    print_summary(res, tab)
