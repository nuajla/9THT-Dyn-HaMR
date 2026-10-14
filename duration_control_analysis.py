"""
duration_control_analysis.py
============================
Kontrola trajanja testa: ali povezave kinematskih znacilnic z EDSS/CogEval
ostanejo, ko upostevamo trajanje testa (hand_test_duration_s)?

  1. Delna Spearmanova korelacija (rangi, residuali po trajanju) + FDR
  2. Regresija s trajanjem kot dodatno kovariato
       EDSS    -> ordinalna logisticna (age, sex, trajanje, znacilnica)
       CogEval -> linearna OLS        (age, sex, trajanje, znacilnica)

Predobdelava, identiteta bolnika, pragovi (MIN_N, FDR BH) so ISTI kot v
statistical_analysis.py (funkcije uvozimo od tam). Trajanje samo ni
testirano kot znacilnica (m = koncni nabor - 1).

Uporaba:
  python duration_control_analysis.py
"""

import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import rankdata, t as student_t
from statsmodels.miscmodels.ordinal_model import OrderedModel
from statsmodels.stats.multitest import multipletests

import statistical_analysis as sa

warnings.filterwarnings("ignore")

DURATION_COL = "hand_test_duration_s"
OUTPUT_DIR = os.path.join(sa.OUTPUT_DIR, "duration_control")


def partial_spearman(x, y, covariate):
    """Delna Spearmanova korelacija (Pearson rang-residualov), p iz t (df=n-3)."""
    xr, yr, cr = rankdata(x), rankdata(y), rankdata(covariate)
    design = np.column_stack([np.ones(len(xr)), cr])
    xe = xr - design @ np.linalg.lstsq(design, xr, rcond=None)[0]
    ye = yr - design @ np.linalg.lstsq(design, yr, rcond=None)[0]
    denom = np.linalg.norm(xe) * np.linalg.norm(ye)
    if denom <= np.finfo(float).eps:
        return np.nan, np.nan
    rho = float(np.clip(np.dot(xe, ye) / denom, -1.0, 1.0))
    dof = len(xr) - 3
    if abs(rho) >= 1.0:
        return rho, 0.0
    t_stat = rho * np.sqrt(dof / (1.0 - rho ** 2))
    return rho, float(2.0 * student_t.sf(abs(t_stat), dof))


def _fdr(res_df, sig_col):
    res_df["p_fdr"] = np.nan
    valid = res_df["p"].notna()
    if valid.any():
        res_df.loc[valid, "p_fdr"] = multipletests(res_df.loc[valid, "p"], method="fdr_bh")[1]
    res_df[sig_col] = res_df["p_fdr"] < 0.05
    return res_df.sort_values("p_fdr")


def partial_spearman_analysis(df, feat_cols, target):
    sub = df[df[target].notna() & df[DURATION_COL].notna()]
    rows = []
    for col in feat_cols:
        s = sub[[col, target, DURATION_COL]].dropna()
        if len(s) < 10:
            continue
        r, p = partial_spearman(s[col].values, s[target].values, s[DURATION_COL].values)
        rows.append({"feature": col, "r_partial": r, "p": p, "n": len(s)})
    return _fdr(pd.DataFrame(rows), "significant_fdr")


def regression_with_duration(df, feat_cols, target):
    covs = ["age", "sex_bin", DURATION_COL]
    sub = df[df[target].notna()].dropna(subset=covs)
    rows = []
    for col in feat_cols:
        s = sub[[col, target] + covs].dropna()
        if len(s) < sa.MIN_N:
            continue
        try:
            if target == "edss":
                if s["edss"].nunique() < 3:
                    continue
                fit = OrderedModel(s["edss"], s[covs + [col]], distr="logit").fit(
                    method="bfgs", disp=False)
                rows.append({"feature": col, "coef": fit.params[col],
                             "p": fit.pvalues[col], "n": len(s)})
            else:
                fit = sm.OLS(s[target], sm.add_constant(s[covs + [col]])).fit()
                rows.append({"feature": col, "coef": fit.params[col],
                             "p": fit.pvalues[col], "n": len(s), "r2": fit.rsquared})
        except Exception:
            continue
    return _fdr(pd.DataFrame(rows), "significant")


def run(df_proc, final_feats, output_dir=OUTPUT_DIR):
    os.makedirs(output_dir, exist_ok=True)
    feats = [c for c in final_feats if c != DURATION_COL]
    summary = {}
    for target in ("edss", "cogeval"):
        ps = partial_spearman_analysis(df_proc, feats, target)
        rg = regression_with_duration(df_proc, feats, target)
        ps.to_csv(os.path.join(output_dir, f"partial_spearman_{target}.csv"),
                  index=False, encoding="utf-8-sig")
        rg.to_csv(os.path.join(output_dir, f"regression_duration_{target}.csv"),
                  index=False, encoding="utf-8-sig")
        summary[target] = (ps, rg)
        print(f"\n{target.upper()} (kontrola trajanja, m={len(feats)}):")
        print(f"  Delna Spearman  n={ps['n'].max()}: znacilnih {int(ps['significant_fdr'].sum())}/{len(ps)}")
        print(f"  Regresija       n={rg['n'].max()}: znacilnih {int(rg['significant'].sum())}/{len(rg)}")
    return summary


if __name__ == "__main__":
    print("=" * 60)
    print("KONTROLA TRAJANJA TESTA")
    print("=" * 60)
    df, feat_cols = sa.prepare_data(sa.INPUT_CSV)
    df_pat = sa.aggregate_by_patient(df, feat_cols)
    df_proc, final_feats = sa.preprocess(df_pat, feat_cols)
    assert DURATION_COL in final_feats, f"{DURATION_COL} ni v koncnem naboru"
    run(df_proc, final_feats)
    print("\nRezultati:", OUTPUT_DIR)
