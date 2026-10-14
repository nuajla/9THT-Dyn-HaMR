"""
Preslikava bolnikov na normativne GAMLSS krivulje (združene roke).

Normo (GAMLSS) fitamo na zdravih ZDRUŽENO (povprečje leve in desne roke).
Razlog: pri majhnem vzorcu ločevanje na roke nima statističnega smisla.
Bolne prav tako preslikamo na to združeno normo, saj nas zanima njihov
odmik od pričakovane vrednosti za njihovo starost, ne glede na to, s 
katero roko so izvajali test.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

from gamlss_features_normative import (
    select_feature_columns,
    fit_model,
    predict_curves,
    MIN_OBSERVATIONS,
    MIN_UNIQUE_AGES,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from patient_identity import apply_patient_identity  # noqa: E402

# ---------------------------------------------------------------
# 0) Poti
# ---------------------------------------------------------------
REF_DIR = Path(r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\Referencne krivulje")
OUT_DIR = Path(r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\outputs")

HEALTHY_FEATURES_CSV = REF_DIR / "features_healthy_25fps_antialias.csv"
HEALTHY_METADATA_CSV = REF_DIR / "healthy_patients.csv"

AFFECTED_CSV = OUT_DIR / "features_s_klinicnimi.csv"  

OUTPUT_DIR = REF_DIR / "normative_features_with_affected"

# Pricakovano stevilo oseb s starostjo (ena seja na osebo, excluded_sessions.csv)
EXPECTED_N_AFFECTED_WITH_AGE = 162


# ---------------------------------------------------------------
# 1) Zdravi - povprecenje po preiskovancu (združeno L+D)
# ---------------------------------------------------------------
def extract_exam_id(filename: str) -> int:
    name = Path(str(filename).replace("\\", "/")).name
    match = re.search(r"^examtest-video-(\d+)-", name)
    if match is None:
        raise ValueError(f"Ne najdem ID-ja seje v imenu: {filename!r}")
    return int(match.group(1))


def load_healthy_combined(
    features_csv: Path, metadata_csv: Path, requested_features: list[str] | None
) -> tuple[pd.DataFrame, list[str]]:
    features = pd.read_csv(features_csv, low_memory=False)
    metadata = pd.read_csv(metadata_csv, low_memory=False)

    required_meta = {"id", "patient", "age"}
    missing_meta = required_meta - set(metadata.columns)
    if missing_meta:
        raise ValueError(f"V {metadata_csv.name} manjkajo stolpci: {sorted(missing_meta)}")

    all_features = select_feature_columns(features)
    feature_columns = requested_features if requested_features else all_features
    feature_columns = [c for c in feature_columns if c in all_features]

    features = features.copy()
    features["exam_id"] = features["file"].map(extract_exam_id)
    for column in feature_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    # active_hand v CSV-ju obstaja, a ga za grupiranje NE uporabljamo več,
    # ker združujemo meritve leve in desne roke v eno samo vrednost.

    meta = metadata[["id", "patient", "age"]].copy()
    meta["id"] = pd.to_numeric(meta["id"], errors="raise").astype(int)
    meta["patient"] = pd.to_numeric(meta["patient"], errors="raise").astype(int)
    meta["age"] = pd.to_numeric(meta["age"], errors="coerce")

    merged = features.merge(
        meta, left_on="exam_id", right_on="id", how="left", validate="many_to_one"
    )
    missing = merged["patient"].isna()
    if missing.any():
        bad_ids = sorted(merged.loc[missing, "exam_id"].unique())
        raise ValueError(f"Za {missing.sum()} posnetkov ni metapodatkov; exam_id: {bad_ids}")

    # KLJUČNA SPREMEMBA: Grupiramo SAMO po patientu (brez hand)
    agg = {column: "mean" for column in feature_columns}
    agg.update({"age": "first", "file": "count"})
    averaged = (
        merged.groupby(["patient"], as_index=False)
        .agg(agg)
        .rename(columns={"file": "n_recordings"})
        .sort_values(["patient"])
        .reset_index(drop=True)
    )
    return averaged, feature_columns


# ---------------------------------------------------------------
# 2) Bolni - povprecenje po preiskovancu (združeno L+D)
# ---------------------------------------------------------------
def load_affected(affected_csv: Path, feature_columns: list[str]) -> pd.DataFrame:
    df = pd.read_csv(affected_csv, low_memory=False)

    required = {"patient", "age"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"V {affected_csv.name} manjkajo stolpci: {sorted(missing)}")

    # Ena seja na osebo (skupna identiteta bolnika); nic vec povprecenja
    # razlicnih sej iste osebe. V izhod gre samo patient_id, ne ime.
    df = apply_patient_identity(df)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    # active_hand ignoriramo za grupiranje

    present_features = [c for c in feature_columns if c in df.columns]
    for column in present_features:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Ena vrstica na osebo (brez hand); patient_key je enolicen po izlocitvi
    assert not df["patient_key"].duplicated().any()
    averaged = (
        df[["patient_key", "age"] + present_features]
        .rename(columns={"patient_key": "patient_id"})
        .sort_values(["patient_id"])
        .reset_index(drop=True)
    )
    return averaged


def subject_percentiles(model, spline, distribution, age, values) -> np.ndarray:
    design = spline.transform(np.asarray(age, dtype=float).reshape(-1, 1))
    theta = model.predict_distribution_parameters(X=design)
    return distribution.cdf(np.asarray(values, dtype=float), theta)


def plot_with_affected(curves, healthy_age, healthy_val, affected_age, affected_val,
                        feature, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.fill_between(curves["age"], curves["p03"], curves["p97"],
                     color="#4C78A8", alpha=0.12, label="3.-97. centil")
    ax.fill_between(curves["age"], curves["p10"], curves["p90"],
                     color="#4C78A8", alpha=0.18, label="10.-90. centil")
    ax.plot(curves["age"], curves["p50"], color="#1F4E79", lw=2.2, label="mediana (zdravi)")
    ax.plot(curves["age"], curves["p25"], color="#4C78A8", lw=1.0)
    ax.plot(curves["age"], curves["p75"], color="#4C78A8", lw=1.0)
    ax.scatter(healthy_age, healthy_val, s=20, alpha=0.35, color="0.4", label="zdrave osebe")
    ax.scatter(affected_age, affected_val, s=40, alpha=0.9, color="#D62728",
               marker="x", label="prizadeti pacienti")
    ax.set_xlabel("Starost (leta)")
    ax.set_ylabel(feature)
    # Posodobljen naslov
    ax.set_title(f"{feature} - združeno (L+D roka)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run(feature_columns: list[str] | None = None) -> None:
    healthy, feature_columns = load_healthy_combined(
        HEALTHY_FEATURES_CSV, HEALTHY_METADATA_CSV, feature_columns
    )
    affected = load_affected(AFFECTED_CSV, feature_columns)
    n_with_age = int(affected["age"].notna().sum())
    assert n_with_age == EXPECTED_N_AFFECTED_WITH_AGE, (
        f"GAMLSS: n={n_with_age}, pricakovano {EXPECTED_N_AFFECTED_WITH_AGE}")
    print(f"GAMLSS bolniki: {len(affected)} oseb, s starostjo {n_with_age}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plots_dir = OUTPUT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[pd.DataFrame] = []
    
    # KLJUČNA SPREMEMBA: Ni več zanke za roke (left/right)
    for feature in feature_columns:
        h_sub = healthy.loc[:, ["patient", "age", feature]].dropna()
        a_sub = affected.loc[:, ["patient_id", "age", feature]].dropna()

        if len(h_sub) < MIN_OBSERVATIONS or h_sub["age"].nunique() < MIN_UNIQUE_AGES:
            print(f"Preskočeno {feature}: premalo zdravih podatkov.")
            continue
        if a_sub.empty:
            print(f"Ni bolnih za {feature} - preskakujem.")
            continue

        try:
            model, spline, distribution, dist_name, knots, degree = fit_model(
                h_sub["age"].to_numpy(), h_sub[feature].to_numpy()
            )
        except Exception as exc:
            print(f"Preskočeno {feature}: {type(exc).__name__}: {exc}")
            continue

        age_grid = np.linspace(
            min(h_sub["age"].min(), a_sub["age"].min()),
            max(h_sub["age"].max(), a_sub["age"].max()),
            200,
        )
        curves = predict_curves(model, spline, distribution, age_grid)

        # Posodobljeno ime datoteke (combined namesto hand)
        plot_with_affected(
            curves,
            h_sub["age"].to_numpy(), h_sub[feature].to_numpy(),
            a_sub["age"].to_numpy(), a_sub[feature].to_numpy(),
            feature, plots_dir / f"{feature}__combined.png",
        )

        percentile = subject_percentiles(
            model, spline, distribution,
            a_sub["age"].to_numpy(), a_sub[feature].to_numpy(),
        )
        percentile = np.clip(percentile, 1e-10, 1 - 1e-10)

        out = a_sub.rename(columns={feature: "value"}).copy()
        out.insert(0, "feature", feature)
        # Stolpec "hand" je odstranjen, ker so podatki združeni
        out["percentile"] = percentile
        out["normative_z"] = norm.ppf(percentile)
        all_rows.append(out)

    if all_rows:
        pd.concat(all_rows, ignore_index=True).to_csv(
            OUTPUT_DIR / "affected_subject_percentiles.csv", index=False
        )
    print(f"Koncano. Izhod: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    run()