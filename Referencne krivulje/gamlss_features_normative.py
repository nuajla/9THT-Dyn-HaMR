r"""
Starostno odvisne GAMLSS norme za kinematicne znacilnice zdravih oseb.

Skripta prebere ``features_healthy.csv``, ga prek ID-ja v imenu posnetka
poveze z ``healthy_patients.csv`` in zgradi ENOTEN normativni model za
vsako znacilnico, pri cemer so podatki ZDRUZENI (ne glede na dominantnost
roke). Ponovitve iste osebe pred fitom povpreci, zato posameznik z vec 
posnetki nima vecje teze.

UTEMELJITEV ZDRUŽITVE PODATKOV (za uporabo v magistrski nalogi):
----------------------------------------------------------------
"Zaradi majhnega vzorca ločevanje na dominantno in nedominantno roko nima 
statističnega smisla, saj število meritev posamezni starostni skupini ne 
bi zadostovalo za stabilen GAMLSS fit. Zato se za vsakega preiskovanca 
izračuna enotno povprečje vseh veljavnih meritev (leva + desna roka). 
To zagotavlja najbolj zanesljivo oceno posameznikove dejanske motorične 
zmogljivosti in poveča število podatkovnih točk za gradnjo normativnega 
modela. Število vključenih preiskovancev po starostnih skupinah je 
prikazano v Tabela X (oz. Slika Y) in potrjuje ustrezno porazdelitev 
vzorca."
----------------------------------------------------------------

Modeli temeljijo samo na lokalnih meritvah zdravih oseb. Skripta ne nalaga,
ne primerja in ne prikazuje norm iz drugih raziskav.

Privzeti izhod je podmapa ``normative_features``:

* ``model_summary.csv`` - uspesni in preskoceni modeli z razlogom,
* ``centile_curves.csv`` - vse starostne centilne krivulje (long format),
* ``subject_percentiles.csv`` - percentil in normativni z za vsako osebo,
* ``patient_averages.csv`` - vhod v modele po povprecenju ponovitev (L+D),
* ``plots/<znacilnica>__combined.png`` - normativni grafi.

Uporaba::

    python gamlss_features_normative.py
    python gamlss_features_normative.py --features hand_sparc_mean hand_DII_mean
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.preprocessing import SplineTransformer

from ondil.distributions import LogNormal, Normal
from ondil.estimators import OnlineDistributionalRegression


HERE = Path(__file__).resolve().parent
DEFAULT_FEATURES_CSV = HERE / "features_healthy_25fps.csv"
DEFAULT_METADATA_CSV = HERE / "healthy_patients.csv"
DEFAULT_OUTPUT_DIR = HERE / "normative_features_combinedRandL"

PERCENTILES = (0.03, 0.10, 0.25, 0.50, 0.75, 0.90, 0.97)
MIN_OBSERVATIONS = 10
MIN_UNIQUE_AGES = 3

# Logika izbire raziskovalnih znacilnic sledi statistical_analysis.py, dodatno
# pa odstrani vhodne parametre obdelave in QC. Stolpci z ``__`` so diagnostika
# oziroma vmesni rezultati pipeline-a.
EXCLUDE_SUFFIXES = (
    "_warning_short_signal", "__tremor_band_hz", "__n_frames",
    "__v_max_ms", "__n_submovements_used", "__normalized",
    "__hand_length_m", "__pause_threshold", "__peak_speed",
    "__signal_duration_s", "test_start_frame", "test_end_frame",
    "__seg1_mean_speed", "__seg2_mean_speed", "__seg3_mean_speed",
    "__seg1_pause_count", "__seg2_pause_count", "__seg3_pause_count",
    "_pause_threshold", "_peak_speed_p95", "_peak_speed_p99",
    "_n_peaks_found", "_n_valleys_found",
    "_threshold_as_pct_of_peak", "_pct_below_threshold", "_n_below_frames",
    "_hand_length_m", "_spatial_threshold_m", "_min_pause_frames",
    "_critical_drift_speed", "_max_pause_dispersion_m", "_n_pauses",
)

EXCLUDE_PREFIXES = (
    "hand_selection_",
    "hand_processing_",
    "hand_sg_",
    "hand_straightness_window_",
    "hand_max_interpolation_",
)

EXCLUDE_EXACT = {
    "hand_thumb_valid_raw_fraction",
    "hand_index_valid_raw_fraction",
}

# Cas izvedbe je obravnavan v gamlss_normative.py in zato ni del te analize.
TEST_DURATION_COLUMNS = {
    "hand_test_duration_s",
    "hand_thumb_S4_duration",
    "hand_index_S4_duration",
}

HAND_CODE_TO_NAME = {"R": "right", "L": "left"}


def extract_exam_id(filename: str) -> int:
    """Vrne ID seje iz ``examtest-video-<ID>-...``."""
    name = Path(str(filename).replace("\\", "/")).name
    match = re.search(r"^examtest-video-(\d+)-", name)
    if match is None:
        raise ValueError(f"Ne najdem ID-ja seje v imenu: {filename!r}")
    return int(match.group(1))


def select_feature_columns(df: pd.DataFrame) -> list[str]:
    """Izbere koncne numericne kinematicne znacilnice, brez QC diagnostike."""
    selected = []
    for column in df.columns:
        if not column.startswith("hand_"):
            continue
        if "__" in column or column in TEST_DURATION_COLUMNS:
            continue
        if column in EXCLUDE_EXACT or column.startswith(EXCLUDE_PREFIXES):
            continue
        if any(column.endswith(suffix) for suffix in EXCLUDE_SUFFIXES):
            continue
        numeric = pd.to_numeric(df[column], errors="coerce")
        if numeric.notna().any():
            selected.append(column)
    return selected


def load_and_prepare(
    features_csv: Path,
    metadata_csv: Path,
    requested_features: list[str] | None = None,
) -> tuple[pd.DataFrame, list[str], dict[str, int]]:
    """Poveze znacilnice z demografijo in pripravi povprecja po preiskovancu."""
    features = pd.read_csv(features_csv, low_memory=False)
    metadata = pd.read_csv(metadata_csv, low_memory=False)

    if "file" not in features:
        raise ValueError("V features_healthy.csv manjka stolpec 'file'.")
    required_meta = {"id", "patient", "age", "gender", "dominant_hand"}
    missing_meta = required_meta - set(metadata.columns)
    if missing_meta:
        raise ValueError(
            f"V healthy_patients.csv manjkajo stolpci: {sorted(missing_meta)}"
        )
    if metadata["id"].duplicated().any():
        raise ValueError("Stolpec healthy_patients.id mora biti enolicen.")

    all_features = select_feature_columns(features)
    if requested_features:
        missing = sorted(set(requested_features) - set(features.columns))
        excluded = sorted(set(requested_features) - set(all_features) - set(missing))
        if missing:
            raise ValueError(f"Neobstojeci zahtevani stolpci: {missing}")
        if excluded:
            raise ValueError(
                "Zahtevani stolpci niso veljavne numericne znacilnice ali so "
                f"namerno izkljuceni: {excluded}"
            )
        feature_columns = list(dict.fromkeys(requested_features))
    else:
        feature_columns = all_features

    features = features.copy()
    features["exam_id"] = features["file"].map(extract_exam_id)
    for column in feature_columns:
        features[column] = pd.to_numeric(features[column], errors="coerce")

    meta = metadata[list(required_meta)].copy()
    meta["id"] = pd.to_numeric(meta["id"], errors="raise").astype(int)
    meta["patient"] = pd.to_numeric(meta["patient"], errors="raise").astype(int)
    meta["age"] = pd.to_numeric(meta["age"], errors="coerce")
    meta["dominant_hand"] = meta["dominant_hand"].astype(str).str.strip().str.upper()

    merged = features.merge(
        meta,
        left_on="exam_id",
        right_on="id",
        how="left",
        validate="many_to_one",
    )
    merged = merged.copy()
    missing_metadata = int(merged["patient"].isna().sum())
    if missing_metadata:
        bad_ids = sorted(merged.loc[merged["patient"].isna(), "exam_id"].unique())
        raise ValueError(
            f"Za {missing_metadata} posnetkov ni metapodatkov; exam_id: {bad_ids}"
        )

    # QC filtri
    qc_mask = pd.Series(True, index=merged.index)
    if "hand_selection_qc_pass" in merged:
        qc_mask &= merged["hand_selection_qc_pass"].fillna(False).astype(bool)
    if "handedness_match" in merged:
        qc_mask &= merged["handedness_match"].fillna(False).astype(bool)
    n_qc_excluded = int((~qc_mask).sum())
    merged = merged.loc[qc_mask].copy()

    # NOV PRISTOP: Povprecenje SAMO po preiskovancu (patient), brez delitve na roko.
    # S tem zdruzimo meritve leve in desne roke v eno samo robustno vrednost.
    agg = {column: "mean" for column in feature_columns}
    agg.update({"age": "first", "gender": "first", "file": "count"})
    
    averaged = (
        merged.groupby(["patient"], as_index=False)
        .agg(agg)
        .rename(columns={"file": "n_recordings"})
        .sort_values(["patient"])
        .reset_index(drop=True)
    )
    
    stats = {
        "raw_rows": len(features),
        "qc_excluded_rows": n_qc_excluded,
        "averaged_rows": len(averaged),
        "n_patients": averaged["patient"].nunique(),
    }
    return averaged, feature_columns, stats


def adaptive_spline_complexity(
    n_unique_ages: int, n_knots: int = 6, degree: int = 3
) -> tuple[int, int]:
    """Zmanjsa kompleksnost zlepka pri majhnem stevilu razlicnih starosti."""
    if n_unique_ages < MIN_UNIQUE_AGES:
        raise ValueError(f"premalo razlicnih starosti ({n_unique_ages})")
    if n_unique_ages < 15:
        degree_cap, knots_cap = 1, 2
    elif n_unique_ages < 40:
        degree_cap, knots_cap = 2, 3
    else:
        degree_cap, knots_cap = 3, 6
    effective_degree = max(1, min(degree, degree_cap))
    rank_max_knots = max(2, n_unique_ages - effective_degree - 1)
    effective_knots = max(2, min(n_knots, knots_cap, rank_max_knots))
    return effective_knots, effective_degree


def choose_distribution(values: np.ndarray):
    """Log-normalna za strogo pozitivne, sicer normalna porazdelitev."""
    if np.all(values > 0):
        return LogNormal(), "lognormal"
    return Normal(), "normal"


def fit_model(age: np.ndarray, values: np.ndarray):
    """Prilagodi lokacijo na starostni zlepek, razprsenost pa kot konstanto."""
    n_knots, degree = adaptive_spline_complexity(len(np.unique(age)))
    spline = SplineTransformer(
        degree=degree,
        n_knots=n_knots,
        include_bias=False,
        extrapolation="linear",
    )
    design = spline.fit_transform(np.asarray(age, dtype=float).reshape(-1, 1))
    distribution, distribution_name = choose_distribution(values)
    model = OnlineDistributionalRegression(
        distribution=distribution,
        equation={0: "all", 1: "intercept"},
        fit_intercept=True,
        method="ols",
        ic="bic",
    )
    model.fit(X=design, y=np.asarray(values, dtype=float))
    return model, spline, distribution, distribution_name, n_knots, degree


def predict_curves(model, spline, distribution, age_grid: np.ndarray) -> pd.DataFrame:
    design = spline.transform(age_grid.reshape(-1, 1))
    theta = model.predict_distribution_parameters(X=design)
    result = {"age": age_grid}
    for percentile in PERCENTILES:
        result[f"p{int(percentile * 100):02d}"] = distribution.ppf(
            np.full(len(age_grid), percentile), theta
        )
    return pd.DataFrame(result)


def subject_percentiles(model, spline, distribution, age, values) -> np.ndarray:
    design = spline.transform(np.asarray(age, dtype=float).reshape(-1, 1))
    theta = model.predict_distribution_parameters(X=design)
    return distribution.cdf(np.asarray(values, dtype=float), theta)


def plot_curves(
    curves: pd.DataFrame,
    ages: np.ndarray,
    values: np.ndarray,
    feature: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(ages, values, s=24, alpha=0.45, color="0.35", label="zdrave osebe")
    ax.fill_between(
        curves["age"], curves["p03"], curves["p97"],
        color="#4C78A8", alpha=0.12, label="3.-97. centil",
    )
    ax.fill_between(
        curves["age"], curves["p10"], curves["p90"],
        color="#4C78A8", alpha=0.18, label="10.-90. centil",
    )
    ax.plot(curves["age"], curves["p50"], color="#1F4E79", lw=2.2, label="mediana")
    ax.plot(curves["age"], curves["p25"], color="#4C78A8", lw=1.0)
    ax.plot(curves["age"], curves["p75"], color="#4C78A8", lw=1.0)
    ax.set_xlabel("Starost (leta)")
    ax.set_ylabel(feature)
    ax.set_title(f"Normativna krivulja")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_models(
    averaged: pd.DataFrame,
    feature_columns: list[str],
    output_dir: Path,
    min_observations: int = MIN_OBSERVATIONS,
) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    summaries: list[dict] = []
    all_curves: list[pd.DataFrame] = []
    all_subjects: list[pd.DataFrame] = []

    total = len(feature_columns)
    completed = 0
    
    for feature in feature_columns:
        completed += 1
        sub = averaged.loc[
            :, ["patient", "age", "gender", "n_recordings", feature]
        ].dropna(subset=["age", feature]).copy()
        
        n = len(sub)
        n_unique_ages = int(sub["age"].nunique())
        n_unique_values = int(sub[feature].nunique())
        
        base = {
            "feature": feature,
            "n": n,
            "n_unique_ages": n_unique_ages,
            "n_unique_values": n_unique_values,
        }
        
        if n < min_observations:
            summaries.append({**base, "status": "skipped", "reason": f"N < {min_observations}"})
            continue
        if n_unique_ages < MIN_UNIQUE_AGES:
            summaries.append({**base, "status": "skipped", "reason": "premalo razlicnih starosti"})
            continue
        if n_unique_values < 2 or np.isclose(sub[feature].std(), 0.0):
            summaries.append({**base, "status": "skipped", "reason": "konstantna znacilnica"})
            continue

        try:
            model, spline, distribution, dist_name, knots, degree = fit_model(
                sub["age"].to_numpy(), sub[feature].to_numpy()
            )
            age_grid = np.linspace(sub["age"].min(), sub["age"].max(), 200)
            curves = predict_curves(model, spline, distribution, age_grid)
            
            # Stolpec "hand" vec ni potreben, saj so podatki zdruzeni
            curves.insert(0, "feature", feature)
            all_curves.append(curves)

            percentiles = subject_percentiles(
                model, spline, distribution,
                sub["age"].to_numpy(), sub[feature].to_numpy(),
            )
            subjects = sub.rename(columns={feature: "value"})
            subjects.insert(0, "feature", feature)
            subjects["percentile"] = percentiles
            subjects["normative_z"] = norm.ppf(np.clip(percentiles, 1e-10, 1 - 1e-10))
            all_subjects.append(subjects)

            plot_curves(
                curves, sub["age"].to_numpy(), sub[feature].to_numpy(),
                feature, plots_dir / f"{feature}__combined.png",
            )
            summaries.append({
                **base,
                "status": "ok",
                "reason": "",
                "distribution": dist_name,
                "n_knots": knots,
                "degree": degree,
                "age_min": sub["age"].min(),
                "age_max": sub["age"].max(),
            })
        except Exception as exc:
            summaries.append({
                **base, "status": "failed",
                "reason": f"{type(exc).__name__}: {exc}",
            })

        if completed % 20 == 0 or completed == total:
            print(f"Obdelano {completed}/{total} znacilnic.")

    summary = pd.DataFrame(summaries)
    summary.to_csv(output_dir / "model_summary.csv", index=False)
    if all_curves:
        pd.concat(all_curves, ignore_index=True).to_csv(
            output_dir / "centile_curves.csv", index=False
        )
    if all_subjects:
        pd.concat(all_subjects, ignore_index=True).to_csv(
            output_dir / "subject_percentiles.csv", index=False
        )
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-csv", type=Path, default=DEFAULT_FEATURES_CSV)
    parser.add_argument("--metadata-csv", type=Path, default=DEFAULT_METADATA_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--features", nargs="+", help="Po zelji modeliraj le nastete stolpce.")
    parser.add_argument("--min-observations", type=int, default=MIN_OBSERVATIONS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    averaged, feature_columns, input_stats = load_and_prepare(
        args.features_csv, args.metadata_csv, args.features
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    
    # Posodobljeno ime datoteke (brez "hand")
    averaged.to_csv(args.output_dir / "patient_averages.csv", index=False)
    
    print(
        f"Vhod: {input_stats['raw_rows']} posnetkov; "
        f"QC izlocenih: {input_stats['qc_excluded_rows']}; "
        f"po povprecenju (zdruzene roke): {input_stats['averaged_rows']} preiskovancev; "
        f"znacilnic: {len(feature_columns)}."
    )
    
    summary = run_models(
        averaged, feature_columns, args.output_dir, args.min_observations
    )
    counts = summary["status"].value_counts().to_dict()
    print(f"Koncano. Statusi modelov: {counts}")
    print(f"Izhod: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()