r"""
Ponovna obdelava zdravih posnetkov pri 25 FPS in parna primerjava s 40 FPS.

Izvorni NPZ-ji in ``features_healthy.csv`` se nikoli ne spreminjajo. Skripta
podpira prvotni test z izbiro najblizjih casovnih vzorcev (``nearest``) in
koncno anti-alias prevzorcenje z nizkoprepustnim polifaznim FIR filtrom
(``polyphase``). Rotacije se filtrirajo kot zvezni kvaternioni. Prevzorceni
NPZ-ji se shranijo loceno, nato se na njih pozene isti feature pipeline.

Privzeti izhodi (v mapi te skripte):

* ``npz zdravih oseb 25fps/`` - loceni prevzorceni NPZ-ji,
* ``features_healthy_25fps.csv`` - znacilnice pri 25 FPS,
* ``features_healthy_25fps_errors.csv`` - morebitne napake pipeline-a,
* ``healthy_fps_resampling_manifest.csv`` - stevilo okvirjev in trajanja,
* ``fps_comparison_25_vs_40.csv`` - parna statistika po znacilnici,
* ``fps_comparison_25_vs_40.png`` - povzetek najbolj obcutljivih znacilnic.

Oznaka ``fps_sensitive`` je eksploratorna, ne klinicna meja. Zahteva prakticno
razliko in bodisi FDR-pomemben parni premik bodisi slabo ohranjen vrstni red.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import resample_poly
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
PROJECT_DIR = HERE.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from compute_all_features import batch_process
from gamlss_features_normative import select_feature_columns


DEFAULT_SOURCE_NPZ_DIR = HERE / "npz zdravih oseb"
DEFAULT_RESAMPLED_NPZ_DIR = HERE / "npz zdravih oseb 25fps"
DEFAULT_FEATURES_40 = HERE / "features_healthy.csv"
DEFAULT_FEATURES_25 = HERE / "features_healthy_25fps.csv"
DEFAULT_MANIFEST = HERE / "healthy_fps_resampling_manifest.csv"
DEFAULT_COMPARISON = HERE / "fps_comparison_25_vs_40.csv"
DEFAULT_PLOT = HERE / "fps_comparison_25_vs_40.png"
DEFAULT_MANO_DIR = PROJECT_DIR / "mano"

SOURCE_FPS = 40.027
TARGET_FPS = 25.0
MIN_PAIRS = 10
FDR_ALPHA = 0.05

# Eksploratorni meji. V tabeli se vedno shranijo tudi neokroglene metrike,
# zato se lahko pragova pred koncno metodolosko odlocitvijo spremenita.
PRACTICAL_SMAPE_PCT = 10.0
PRACTICAL_ROBUST_BIAS = 0.20
MIN_RANK_AGREEMENT = 0.90


def temporal_indices(n_frames: int, source_fps: float, target_fps: float) -> np.ndarray:
    """Indeksi najblizjih izvornih okvirjev na pravilni 25-FPS casovni mrezi."""
    if n_frames < 2:
        return np.arange(n_frames, dtype=int)
    duration = (n_frames - 1) / source_fps
    target_times = np.arange(0.0, duration + 1e-12, 1.0 / target_fps)
    indices = np.rint(target_times * source_fps).astype(int)
    return np.unique(np.clip(indices, 0, n_frames - 1))


def _continuous_quaternions(quaternions: np.ndarray) -> np.ndarray:
    """Odstrani q/-q skoke, ki predstavljajo isto rotacijo."""
    result = np.asarray(quaternions, dtype=float).copy()
    for frame in range(1, result.shape[1]):
        flip = np.sum(result[:, frame - 1] * result[:, frame], axis=-1) < 0
        current = result[:, frame]
        current[flip] *= -1.0
        result[:, frame] = current
    return result


def _resample_rotvec_polyphase(
    values: np.ndarray, up: int, down: int, n_target: int
) -> np.ndarray:
    """Anti-alias prevzorcenje axis-angle rotacij prek kvaternionov."""
    original = np.asarray(values)
    reshaped = original.reshape(original.shape[0], original.shape[1], -1, 3)
    quaternions = Rotation.from_rotvec(reshaped.reshape(-1, 3)).as_quat()
    quaternions = quaternions.reshape(*reshaped.shape[:-1], 4)
    quaternions = _continuous_quaternions(quaternions)
    filtered = resample_poly(
        quaternions, up, down, axis=1,
        window=("kaiser", 5.0), padtype="line",
    )[:, :n_target]
    norms = np.linalg.norm(filtered, axis=-1, keepdims=True)
    filtered = np.divide(
        filtered, norms, out=np.zeros_like(filtered), where=norms > 1e-12
    )
    invalid = np.squeeze(norms <= 1e-12, axis=-1)
    if invalid.any():
        filtered[invalid] = np.array([0.0, 0.0, 0.0, 1.0])
    rotvec = Rotation.from_quat(filtered.reshape(-1, 4)).as_rotvec()
    target_shape = (original.shape[0], n_target, *original.shape[2:])
    return rotvec.reshape(target_shape).astype(original.dtype, copy=False)


def _resample_numeric_polyphase(
    values: np.ndarray, up: int, down: int, n_target: int
) -> np.ndarray:
    original = np.asarray(values)
    filtered = resample_poly(
        original.astype(float), up, down, axis=1,
        window=("kaiser", 5.0), padtype="line",
    )[:, :n_target]
    return filtered.astype(original.dtype, copy=False)


def resample_npz_file(
    source: Path,
    target: Path,
    source_fps: float,
    target_fps: float,
    method: str = "nearest",
) -> dict:
    """Prevzorci vsa polja z obliko [K, N, ...]; statica ostane enaka."""
    if method not in {"nearest", "polyphase"}:
        raise ValueError(f"Neznana metoda prevzorcenja: {method}")
    with np.load(source, allow_pickle=True) as data:
        if "trans" not in data:
            raise ValueError(f"V {source.name} manjka polje 'trans'.")
        n_source = int(data["trans"].shape[1])
        indices = temporal_indices(n_source, source_fps, target_fps)
        n_target = len(indices)
        ratio = Fraction(target_fps / source_fps).limit_denominator(2000)
        up, down = ratio.numerator, ratio.denominator
        resampled = {}
        temporal_fields = []
        for key in data.files:
            value = data[key]
            if value.ndim >= 2 and value.shape[1] == n_source:
                if method == "nearest":
                    resampled[key] = value[:, indices, ...]
                elif key in {
                    "pose_body", "root_orient", "init_body_pose", "latent_pose"
                }:
                    resampled[key] = _resample_rotvec_polyphase(
                        value, up, down, n_target
                    )
                elif key in {"trans", "cam_t"} and np.issubdtype(
                    value.dtype, np.number
                ):
                    resampled[key] = _resample_numeric_polyphase(
                        value, up, down, n_target
                    )
                else:
                    # Kategorije (is_right) in neuporabljene rotacijske
                    # matrike kamere morajo ostati veljavne.
                    resampled[key] = value[:, indices, ...]
                temporal_fields.append(key)
            else:
                resampled[key] = value

    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(target, **resampled)
    return {
        "file": source.stem,
        "source_frames": n_source,
        "target_frames": n_target,
        "source_duration_s": (n_source - 1) / source_fps,
        "target_duration_s": (n_target - 1) / target_fps if n_target > 1 else 0.0,
        "duration_error_ms": 1000.0 * (
            ((n_target - 1) / target_fps if n_target > 1 else 0.0)
            - (n_source - 1) / source_fps
        ),
        "resampling_method": method,
        "polyphase_up": up if method == "polyphase" else np.nan,
        "polyphase_down": down if method == "polyphase" else np.nan,
        "achieved_target_fps": (
            source_fps * up / down if method == "polyphase" else target_fps
        ),
        "temporal_fields": ",".join(temporal_fields),
    }


def resample_directory(
    source_dir: Path,
    target_dir: Path,
    manifest_csv: Path,
    source_fps: float,
    target_fps: float,
    method: str = "nearest",
) -> pd.DataFrame:
    source_resolved = source_dir.resolve()
    target_resolved = target_dir.resolve()
    if source_resolved == target_resolved:
        raise ValueError("Izvorna in ciljna NPZ-mapa ne smeta biti enaki.")

    files = sorted(source_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"V {source_dir} ni NPZ-datotek.")

    records = []
    for index, source in enumerate(files, start=1):
        target = target_dir / source.name
        records.append(
            resample_npz_file(source, target, source_fps, target_fps, method)
        )
        if index % 20 == 0 or index == len(files):
            print(f"Prevzorceno {index}/{len(files)} NPZ-datotek.")

    manifest = pd.DataFrame(records)
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(manifest_csv, index=False)
    return manifest


def benjamini_hochberg(p_values: pd.Series) -> pd.Series:
    """FDR-popravljene p-vrednosti, NaN ostanejo NaN."""
    result = pd.Series(np.nan, index=p_values.index, dtype=float)
    valid = p_values.dropna().sort_values()
    m = len(valid)
    if not m:
        return result
    adjusted = valid.to_numpy() * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    result.loc[valid.index] = np.clip(adjusted, 0.0, 1.0)
    return result


def paired_feature_statistics(values_40: pd.Series, values_25: pd.Series) -> dict:
    pair = pd.DataFrame({"value_40": values_40, "value_25": values_25})
    pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
    x = pair["value_40"].to_numpy(dtype=float)
    y = pair["value_25"].to_numpy(dtype=float)
    difference = y - x
    n = len(pair)

    if n < MIN_PAIRS:
        return {"n_pairs": n, "status": "insufficient_pairs"}

    nonzero = difference[~np.isclose(difference, 0.0)]
    if len(nonzero) == 0:
        p_value = 1.0
    else:
        try:
            p_value = float(wilcoxon(x, y, alternative="two-sided").pvalue)
        except ValueError:
            p_value = np.nan

    if np.unique(x).size > 1 and np.unique(y).size > 1:
        rho = float(spearmanr(x, y, nan_policy="omit").statistic)
    else:
        rho = np.nan

    denominator = (np.abs(x) + np.abs(y)) / 2.0
    symmetric_pct = np.divide(
        np.abs(difference), denominator,
        out=np.zeros_like(difference), where=denominator > 1e-12,
    ) * 100.0
    q25, q75 = np.quantile(x, [0.25, 0.75])
    iqr_40 = q75 - q25
    robust_bias = np.median(difference) / iqr_40 if iqr_40 > 1e-12 else np.nan

    return {
        "n_pairs": n,
        "status": "ok",
        "mean_40": np.mean(x),
        "mean_25": np.mean(y),
        "median_40": np.median(x),
        "median_25": np.median(y),
        "mean_difference_25_minus_40": np.mean(difference),
        "median_difference_25_minus_40": np.median(difference),
        "median_absolute_symmetric_pct_difference": np.median(symmetric_pct),
        "p95_absolute_symmetric_pct_difference": np.quantile(symmetric_pct, 0.95),
        "robust_median_bias_iqr_units": robust_bias,
        "spearman_rho": rho,
        "wilcoxon_p": p_value,
    }


def compare_features(features_40_csv: Path, features_25_csv: Path) -> pd.DataFrame:
    df40 = pd.read_csv(features_40_csv, low_memory=False)
    df25 = pd.read_csv(features_25_csv, low_memory=False)
    if "file" not in df40 or "file" not in df25:
        raise ValueError("Oba feature CSV-ja morata vsebovati stolpec 'file'.")
    if df40["file"].duplicated().any() or df25["file"].duplicated().any():
        raise ValueError("Stolpec 'file' mora biti enolicen v obeh CSV-jih.")

    features_40 = set(select_feature_columns(df40))
    features_25 = set(select_feature_columns(df25))
    common_features = sorted(features_40 & features_25)
    paired = df40[["file", *common_features]].merge(
        df25[["file", *common_features]],
        on="file", how="inner", suffixes=("_40", "_25"), validate="one_to_one",
    )
    print(
        f"Parna primerjava: {len(paired)} skupnih posnetkov, "
        f"{len(common_features)} skupnih znacilnic."
    )

    records = []
    for feature in common_features:
        stats = paired_feature_statistics(
            pd.to_numeric(paired[f"{feature}_40"], errors="coerce"),
            pd.to_numeric(paired[f"{feature}_25"], errors="coerce"),
        )
        records.append({"feature": feature, **stats})

    result = pd.DataFrame(records)
    result["wilcoxon_q_fdr"] = benjamini_hochberg(result["wilcoxon_p"])
    result["statistically_significant_fdr"] = result["wilcoxon_q_fdr"] < FDR_ALPHA
    result["practically_relevant"] = (
        result["median_absolute_symmetric_pct_difference"].ge(PRACTICAL_SMAPE_PCT)
        | result["robust_median_bias_iqr_units"].abs().ge(PRACTICAL_ROBUST_BIAS)
    )
    result["low_rank_agreement"] = result["spearman_rho"].lt(MIN_RANK_AGREEMENT)
    result["fps_sensitive"] = result["practically_relevant"] & (
        result["statistically_significant_fdr"] | result["low_rank_agreement"]
    )
    result["sensitivity_reason"] = ""
    result.loc[
        result["fps_sensitive"] & result["statistically_significant_fdr"],
        "sensitivity_reason",
    ] = "prakticna razlika + FDR-pomemben premik"
    result.loc[
        result["fps_sensitive"] & result["low_rank_agreement"],
        "sensitivity_reason",
    ] += np.where(
        result.loc[result["fps_sensitive"] & result["low_rank_agreement"],
                   "sensitivity_reason"].eq(""),
        "prakticna razlika + rho < 0.90",
        " + rho < 0.90",
    )
    return result.sort_values(
        ["fps_sensitive", "median_absolute_symmetric_pct_difference"],
        ascending=[False, False], na_position="last",
    ).reset_index(drop=True)


def plot_comparison_summary(comparison: pd.DataFrame, output_path: Path) -> None:
    valid = comparison.loc[comparison["status"].eq("ok")].copy()
    valid = valid.sort_values(
        "median_absolute_symmetric_pct_difference", ascending=False
    ).head(30).sort_values("median_absolute_symmetric_pct_difference")
    if valid.empty:
        return

    colors = np.where(valid["fps_sensitive"], "#D62728", "#4C78A8")
    fig, ax = plt.subplots(figsize=(11, max(7, len(valid) * 0.29)))
    ax.barh(
        valid["feature"],
        valid["median_absolute_symmetric_pct_difference"],
        color=colors,
    )
    ax.axvline(
        PRACTICAL_SMAPE_PCT, color="black", ls="--", lw=1,
        label=f"eksploratorni prag {PRACTICAL_SMAPE_PCT:g}%",
    )
    ax.set_xlabel("Mediana absolutne simetricne razlike med 25 in 40 FPS (%)")
    ax.set_title("Znacilnice z najvecjo obcutljivostjo na FPS")
    ax.legend(fontsize=8)
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-npz-dir", type=Path, default=DEFAULT_SOURCE_NPZ_DIR)
    parser.add_argument("--resampled-npz-dir", type=Path, default=DEFAULT_RESAMPLED_NPZ_DIR)
    parser.add_argument("--features-40", type=Path, default=DEFAULT_FEATURES_40)
    parser.add_argument("--features-25", type=Path, default=DEFAULT_FEATURES_25)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--plot", type=Path, default=DEFAULT_PLOT)
    parser.add_argument("--mano-dir", type=Path, default=DEFAULT_MANO_DIR)
    parser.add_argument("--source-fps", type=float, default=SOURCE_FPS)
    parser.add_argument("--target-fps", type=float, default=TARGET_FPS)
    parser.add_argument(
        "--resampling-method", choices=("nearest", "polyphase"),
        default="nearest",
        help="polyphase uporabi anti-alias FIR; nearest je prvotni test.",
    )
    parser.add_argument(
        "--skip-feature-extraction", action="store_true",
        help="Uporabi ze obstojeci features_healthy_25fps.csv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.features_40.resolve() == args.features_25.resolve():
        raise ValueError("40-FPS in 25-FPS feature CSV ne smeta biti ista datoteka.")

    if not args.skip_feature_extraction:
        manifest = resample_directory(
            args.source_npz_dir, args.resampled_npz_dir, args.manifest,
            args.source_fps, args.target_fps, args.resampling_method,
        )
        print(
            "Najvecja absolutna napaka trajanja po prevzorcenju: "
            f"{manifest['duration_error_ms'].abs().max():.2f} ms."
        )
        batch_process(
            npz_dir=args.resampled_npz_dir,
            output_csv=args.features_25,
            mano_dir=args.mano_dir,
            fps=args.target_fps,
            # Windows cp1250 konzola ne podpira Unicode znakov za status,
            # ki jih batch_process izpisuje v verbose nacinu.
            verbose=False,
            strict_hand_qc=True,
        )
    elif not args.features_25.exists():
        raise FileNotFoundError(args.features_25)

    comparison = compare_features(args.features_40, args.features_25)
    args.comparison.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(args.comparison, index=False)
    plot_comparison_summary(comparison, args.plot)

    print("\nPovzetek primerjave:")
    print(comparison["status"].value_counts(dropna=False).to_string())
    print(f"FPS-obcutljivih znacilnic: {int(comparison['fps_sensitive'].sum())}")
    print(f"Tabela: {args.comparison.resolve()}")
    print(f"Graf:   {args.plot.resolve()}")


if __name__ == "__main__":
    main()
