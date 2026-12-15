"""
statistical_analysis.py
=======================
Statistical pipeline for comparing Dyn-HaMR kinematic features
with clinical scores (EDSS, CogEval) — methodology aligned with
the reference patient-level analysis (Žan) and Zajc et al.

Steps:
  1. Preprocessing (log, z-norm, remove correlated)
  2. Patient-level aggregation (mean per patient)
  3. Spearman correlation + FDR correction
  4. Ordinal logistic regression (EDSS, raw ordinal values — no binning)
  5. Linear regression (CogEval)
  6. Visualization of regression weights

Usage:
  python statistical_analysis.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests
from statsmodels.miscmodels.ordinal_model import OrderedModel
import statsmodels.api as sm
import warnings
import os

from patient_identity import apply_patient_identity
from pathlib import Path

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parent

warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────────────────────────
INPUT_CSV  = str(ROOT / "outputs/features_s_klinicnimi.csv")
OUTPUT_DIR = str(ROOT / "outputs/statistics")
MIN_N      = 30   # minimalno število pacientov na značilko (usklajeno z referenco)
# Pricakovano stevilo oseb po izlocitvi druge seje iste osebe (excluded_sessions.csv)
EXPECTED_N_EDSS     = 168   # Spearman EDSS
EXPECTED_N_EDSS_REG = 162   # ordinalna regresija EDSS (z age + sex)
# ─────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================================
# 0. HELPERS
# ============================================================================
def normalize_sex(value):
    """Robustna normalizacija spola v {0.0, 1.0, NaN} -- sprejme vec zapisov."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().upper()
    if text in {"F", "FEMALE", "WOMAN", "W", "Ž", "ŽENSKA"}:
        return 1.0
    if text in {"M", "MALE", "MAN", "MOŠKI"}:
        return 0.0
    return np.nan


# ============================================================================
# 1. LOAD AND PREPARE DATA
# ============================================================================
def prepare_data(csv_path):
    df = pd.read_csv(csv_path)
    print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
    df = apply_patient_identity(df)

    exclude_suffixes = (
        "_warning_short_signal", "__tremor_band_hz", "__n_frames",
        "__v_max_ms", "__n_submovements_used", "__normalized",
        "__hand_length_m", "__pause_threshold", "__peak_speed",
        "__signal_duration_s", "test_start_frame", "test_end_frame",
        "__seg1_mean_speed", "__seg2_mean_speed", "__seg3_mean_speed",
        "__seg1_pause_count", "__seg2_pause_count", "__seg3_pause_count",
        "_pause_threshold", "_peak_speed_p95", "_peak_speed_p99",
        "_n_peaks_found", "_n_valleys_found",
        "_threshold_as_pct_of_peak", "_pct_below_threshold", "_n_below_frames",
        "_hand_length_m",
        "_spatial_threshold_m", "_min_pause_frames", "_critical_drift_speed",
        "_max_pause_dispersion_m", "_n_pauses"
    )
    # QC/procesni metapodatki (ne kinematske znacilnice) -- v trenutnem
    # vzorcu so vecinoma konstantni (npr. fps_used=25 za vse), kar spearmanr
    # vrne kot NaN in podre FDR korekcijo za VSE znacilnice naenkrat
    # (en sam NaN v multipletests() pokvari cel izhodni vektor). Enaka
    # izkljucitev kot v Referencne krivulje/gamlss_features_normative.py.
    exclude_prefixes = (
        "hand_selection_",
        "hand_processing_",
        "hand_sg_",
        "hand_straightness_window_",
        "hand_max_interpolation_",
    )
    exclude_exact = {
        "hand_thumb_valid_raw_fraction",
        "hand_index_valid_raw_fraction",
    }
    feat_cols = [c for c in df.columns
                 if c.startswith("hand_") and
                 "__" not in c and
                 not any(c.endswith(s) for s in exclude_suffixes) and
                 not c.startswith(exclude_prefixes) and
                 c not in exclude_exact]

    clinical = ["edss", "cogeval", "age", "sex"]
    df_work = df[["file", "patient_id", "patient_key"] + feat_cols + clinical].copy()

    df_work["sex_bin"] = df_work["sex"].apply(normalize_sex)
    df_work["age"] = pd.to_numeric(df_work["age"], errors="coerce")
    df_work["edss"] = pd.to_numeric(df_work["edss"], errors="coerce")
    df_work["cogeval"] = pd.to_numeric(df_work["cogeval"], errors="coerce")

    print(f"Kinematic features: {len(feat_cols)}")
    print(f"With EDSS:    {df_work['edss'].notna().sum()}")
    print(f"With CogEval: {df_work['cogeval'].notna().sum()}")
    return df_work, feat_cols


# ============================================================================
# 1b. PATIENT-LEVEL AGGREGATION
# ============================================================================
def aggregate_by_patient(df, feat_cols):
    """
    Ce ima posamezen pacient vec vrstic (npr. vec ponovitev 9HPT), povprecimo
    znacilnice na nivoju pacienta pred regresijo, da ne krsimo predpostavke
    neodvisnosti opazovanj (psevdo-replikacija). Klinicne spremenljivke
    (edss, cogeval, age, sex_bin) so za istega pacienta konstantne, zato jih
    vzamemo z "first". Grupiramo po kanonicni identiteti osebe (patient_key
    iz patient_identity.py), ne po patient_id (ta je enolicen po konstrukciji).
    """
    n_before = len(df)
    dup_patients = df["patient_key"].duplicated().sum()

    if dup_patients == 0:
        print("\nAgregacija po pacientu: ni potrebna (1 vrstica na pacienta).")
        return df.copy()

    agg_dict = {c: "mean" for c in feat_cols}
    agg_dict.update({
        "edss": "first", "cogeval": "first",
        "age": "first", "sex_bin": "first", "sex": "first"
    })
    df_agg = df.groupby("patient_key", as_index=False).agg(agg_dict)

    print(f"\nAgregacija po pacientu:")
    print(f"  Vrstice pred agregacijo: {n_before}")
    print(f"  Pacienti (po agregaciji): {len(df_agg)}")
    return df_agg


# ============================================================================
# 2. PREPROCESSING
# ============================================================================
def preprocess(df, feat_cols, spearman_thresh=0.9):
    """Log-transform + z-normalise + remove highly correlated features."""
    df_proc = df.copy()

    for col in feat_cols:
        df_proc[col] = pd.to_numeric(df_proc[col], errors="coerce")

    for col in feat_cols:
        vals = df_proc[col].dropna()
        if len(vals) == 0:
            continue
        if vals.min() > 0 and vals.skew() > 1:
            df_proc[col] = np.log1p(df_proc[col])

    for col in feat_cols:
        mu = df_proc[col].mean()
        sd = df_proc[col].std()
        if sd > 0:
            df_proc[col] = (df_proc[col] - mu) / sd

    valid = [c for c in feat_cols if df_proc[c].isna().mean() < 0.5]
    removed_nan = len(feat_cols) - len(valid)

    corr_matrix = df_proc[valid].corr(method="spearman").abs()
    upper = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if any(upper[c] > spearman_thresh)]
    final = [c for c in valid if c not in to_drop]

    print(f"\nPreprocessing:")
    print(f"  Input features:              {len(feat_cols)}")
    print(f"  Removed (>50% missing):      {removed_nan}")
    print(f"  Removed (|r|>{spearman_thresh}): {len(to_drop)}")
    print(f"  Final features:              {len(final)}")

    return df_proc, final


# ============================================================================
# 3. SPEARMAN CORRELATION + FDR
# ============================================================================
def spearman_analysis(df, feat_cols, target, output_name):
    """Spearman correlation with FDR correction."""
    sub = df[df[target].notna()].copy()
    n = len(sub)
    if n < 10:
        print(f"  Not enough data for {target} (n={n}), skipped.")
        return pd.DataFrame()

    print(f"\nSpearman analysis — {target} (n={n}):")

    results = []
    for col in feat_cols:
        s = sub[[col, target]].dropna()
        if len(s) < 10:
            continue
        r, p = spearmanr(s[col], s[target])
        results.append({"feature": col, "r": r, "p": p, "n": len(s)})

    if not results:
        return pd.DataFrame()

    res_df = pd.DataFrame(results)

    # En sam NaN p (npr. iz konstantne znacilnice brez variance) podre FDR
    # korekcijo za VSE znacilnice naenkrat (multipletests razsiri NaN na cel
    # izhodni vektor). Korekcijo zato izracunamo samo na veljavnih p-jih in
    # NaN vrstice pustimo kot NaN/neznacilne, namesto da pokvarijo preostale.
    res_df["p_fdr"] = np.nan
    valid_p = res_df["p"].notna()
    if valid_p.any():
        _, p_fdr_valid, _, _ = multipletests(
            res_df.loc[valid_p, "p"], method="fdr_bh")
        res_df.loc[valid_p, "p_fdr"] = p_fdr_valid
    n_invalid = (~valid_p).sum()
    if n_invalid > 0:
        print(f"  Opozorilo: {n_invalid} znacilnic ima NaN p (najverjetneje "
              f"konstantna vrednost) -- izkljucene iz FDR korekcije.")

    res_df["significant_fdr"] = res_df["p_fdr"] < 0.05
    res_df["significant_uncorrected"] = res_df["p"] < 0.05
    res_df = res_df.sort_values("p_fdr")

    out_path = os.path.join(OUTPUT_DIR, f"spearman_{output_name}.csv")
    res_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    n_sig = res_df["significant_fdr"].sum()
    print(f"  Significant (FDR<0.05): {n_sig}/{len(res_df)}")
    if n_sig > 0:
        print("  Top features:")
        for _, row in res_df[res_df["significant_fdr"]].head(5).iterrows():
            print(f"    {row['feature']}: r={row['r']:.3f}, p_fdr={row['p_fdr']:.4f}")

    return res_df


# ============================================================================
# 4. REGRESSION MODELS
# ============================================================================
def regression_edss(df, feat_cols):
    """
    Ordinal logistic regression for EDSS.
    Uporabimo SUROVE ordinalne vrednosti EDSS (brez binninga v kategorije) --
    usklajeno z referencno metodologijo. OrderedModel sam obravnava
    poljubno stevilo ordinalnih nivojev.
    """
    sub = df[df["edss"].notna() & df["age"].notna() & df["sex_bin"].notna()].copy()
    n = len(sub)
    if n < MIN_N:
        print(f"  Not enough data for EDSS regression (n={n}, potrebno >= {MIN_N})")
        return None

    print(f"\nOrdinal logistic regression — EDSS, raw ordinal (n={n}):")

    results = []
    for col in feat_cols:
        s = sub[[col, "edss", "age", "sex_bin"]].dropna()
        if len(s) < MIN_N or s["edss"].nunique() < 3:
            continue
        try:
            X = s[["age", "sex_bin", col]]
            model = OrderedModel(s["edss"], X, distr="logit")
            fit = model.fit(method="bfgs", disp=False)
            results.append({
                "feature": col,
                "coef": fit.params[col],
                "p": fit.pvalues[col],
                "n": len(s)
            })
        except Exception:
            continue

    if not results:
        print("  Noben model ni konvergiral / premalo unikatnih EDSS vrednosti.")
        return None

    res_df = pd.DataFrame(results)
    _, p_fdr, _, _ = multipletests(res_df["p"], method="fdr_bh")
    res_df["p_fdr"] = p_fdr
    res_df["significant"] = p_fdr < 0.05
    res_df = res_df.sort_values("p_fdr")

    res_df.to_csv(os.path.join(OUTPUT_DIR, "regression_edss.csv"),
                  index=False, encoding="utf-8-sig")
    print(f"  Significant (FDR<0.05): {res_df['significant'].sum()}/{len(res_df)}")
    return res_df


def regression_cogeval(df, feat_cols):
    """Linear regression for CogEval (usklajeno: dodan R^2, prag n>=MIN_N)."""
    sub = df[df["cogeval"].notna() & df["age"].notna() & df["sex_bin"].notna()].copy()
    n = len(sub)
    if n < MIN_N:
        print(f"  Not enough data for CogEval regression (n={n}, potrebno >= {MIN_N})")
        return None

    print(f"\nLinear regression — CogEval (n={n}):")

    results = []
    for col in feat_cols:
        s = sub[[col, "cogeval", "age", "sex_bin"]].dropna()
        if len(s) < MIN_N:
            continue
        try:
            X = sm.add_constant(s[["age", "sex_bin", col]])
            model = sm.OLS(s["cogeval"], X).fit()
            results.append({
                "feature": col,
                "coef": model.params[col],
                "p": model.pvalues[col],
                "n": len(s),
                "r2": model.rsquared
            })
        except Exception:
            continue

    if not results:
        return None

    res_df = pd.DataFrame(results)
    _, p_fdr, _, _ = multipletests(res_df["p"], method="fdr_bh")
    res_df["p_fdr"] = p_fdr
    res_df["significant"] = p_fdr < 0.05
    res_df = res_df.sort_values("p_fdr")

    res_df.to_csv(os.path.join(OUTPUT_DIR, "regression_cogeval.csv"),
                  index=False, encoding="utf-8-sig")
    print(f"  Significant (FDR<0.05): {res_df['significant'].sum()}/{len(res_df)}")
    return res_df


# ============================================================================
# 5. VISUALISATION
# ============================================================================
def plot_regression_weights(res_edss, res_cogeval):
    """Horizontal bar chart of regression weights — like Zajc et al. Figure 4."""
    if res_edss is None and res_cogeval is None:
        return

    all_features = set()
    if res_edss is not None:
        all_features.update(res_edss["feature"].tolist())
    if res_cogeval is not None:
        all_features.update(res_cogeval["feature"].tolist())
    all_features = sorted(all_features)

    def shorten(name):
        return name.replace("hand_", "").replace("_mean_", "_")[:50]

    labels = [shorten(f) for f in all_features]
    y = np.arange(len(all_features))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, max(6, len(all_features) * 0.35)))

    for i, feat in enumerate(all_features):
        if res_edss is not None:
            row = res_edss[res_edss["feature"] == feat]
            if len(row) > 0:
                coef = row.iloc[0]["coef"]
                sig  = row.iloc[0]["significant"]
                color = "#c0392b" if sig else "#e07b54"
                ax.barh(i + width/2, coef, width, color=color, alpha=0.85)
                if sig:
                    ax.text(coef + 0.01*np.sign(coef), i + width/2,
                            "*", va="center", fontsize=10, color="#c0392b")

        if res_cogeval is not None:
            row = res_cogeval[res_cogeval["feature"] == feat]
            if len(row) > 0:
                coef = row.iloc[0]["coef"]
                sig  = row.iloc[0]["significant"]
                color = "#1a5276" if sig else "#5b9bd5"
                ax.barh(i - width/2, coef, width, color=color, alpha=0.85)
                if sig:
                    ax.text(coef + 0.01*np.sign(coef), i - width/2,
                            "*", va="center", fontsize=10, color="#1a5276")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Regresijski koeficient")
    ax.set_title("Regresijski koeficienti kinematskih parametrov\n(* = FDR < 0,05)")

    legend = []
    if res_edss is not None:
        legend.append(mpatches.Patch(color="#e07b54", label="EDSS"))
    if res_cogeval is not None:
        legend.append(mpatches.Patch(color="#5b9bd5", label="CogEval"))
    ax.legend(handles=legend, loc="lower right")

    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "regression_weights.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nPlot saved: {out}")


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("STATISTICAL ANALYSIS — Dyn-HaMR kinematics vs EDSS/CogEval")
    print("=" * 60)

    df, feat_cols        = prepare_data(INPUT_CSV)
    df_pat               = aggregate_by_patient(df, feat_cols)
    df_proc, final_feats = preprocess(df_pat, feat_cols)

    n_edss     = int(df_proc["edss"].notna().sum())
    n_edss_reg = int((df_proc["edss"].notna() & df_proc["age"].notna()
                      & df_proc["sex_bin"].notna()).sum())
    n_cog      = int(df_proc["cogeval"].notna().sum())
    n_cog_reg  = int((df_proc["cogeval"].notna() & df_proc["age"].notna()
                      & df_proc["sex_bin"].notna()).sum())
    assert n_edss == EXPECTED_N_EDSS, f"EDSS korelacija: n={n_edss}, pricakovano {EXPECTED_N_EDSS}"
    assert n_edss_reg == EXPECTED_N_EDSS_REG, f"EDSS regresija: n={n_edss_reg}, pricakovano {EXPECTED_N_EDSS_REG}"
    print(f"\nKontrola n: EDSS korelacija {n_edss}, EDSS regresija {n_edss_reg}, "
          f"CogEval korelacija {n_cog}, CogEval regresija {n_cog_reg}")

    res_sp_edss    = spearman_analysis(df_proc, final_feats, "edss",    "edss")
    res_sp_cogeval = spearman_analysis(df_proc, final_feats, "cogeval", "cogeval")

    res_edss    = regression_edss(df_proc, final_feats)
    res_cogeval = regression_cogeval(df_proc, final_feats)

    plot_regression_weights(res_edss, res_cogeval)

    print("\n" + "=" * 60)
    print("Results saved to:", OUTPUT_DIR)
    print("=" * 60)