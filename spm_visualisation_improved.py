"""
spm_visualisation_improved.py
=============================

Improved statistical hand mesh visualisation for MS analysis.

Main improvements:
------------------
✓ Continuous effect-size map (not binary thresholded map)
✓ Effect-size visualization (Cohen-like standardized difference)
✓ Significance encoded with transparency
✓ Spatial smoothing of statistics
✓ Median-based group difference (robust to outliers)
✓ Cleaner PyVista rendering
✓ Multi-view publication-style figure
✓ Better colour mapping
✓ Optional movement normalization per patient
✓ Better statistical consistency with Mann-Whitney U

Interpretation:
---------------
RED  = reduced movement in impaired group
BLUE = increased movement in impaired group
Transparent regions = not statistically significant

Author: Ajlan
"""

import numpy as np
import pandas as pd
import torch
import smplx
from pathlib import Path
from scipy.stats import mannwhitneyu
from scipy.ndimage import gaussian_filter1d
from statsmodels.stats.multitest import multipletests
import warnings
import os

warnings.filterwarnings("ignore")

# =============================================================================
# PATHS
# =============================================================================
NPZ_DIR = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\reconstructed_npz"
CLINICAL_CSV = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\outputs\features_z_klinicnimi.csv"
MANO_DIR = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\mano"
OUTPUT_DIR = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\outputs\spm"

# =============================================================================
# PARAMETERS
# =============================================================================
EDSS_LOW_MAX = 1.5
EDSS_HIGH_MIN = 3.5

COGEVAL_LOW_MAX = -1.0
COGEVAL_HIGH_MIN = 0.0

JUMP_THRESH = 0.05
BATCH_SIZE = 50

ALPHA = 0.05
SMOOTH_SIGMA = 1.5

NORMALIZE_PER_PATIENT = True

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# MANO FORWARD KINEMATICS
# =============================================================================
def run_mano(pose_body, root_orient, trans, betas, is_right):

    model_file = Path(MANO_DIR) / (
        "MANO_RIGHT.pkl" if is_right else "MANO_LEFT.pkl"
    )

    N = len(pose_body)
    all_verts = []

    for s in range(0, N, BATCH_SIZE):

        e = min(s + BATCH_SIZE, N)
        b = e - s

        model = smplx.MANO(
            str(model_file),
            use_pca=False,
            flat_hand_mean=False,
            batch_size=b,
        )

        with torch.no_grad():

            out = model(
                betas=torch.tensor(
                    betas,
                    dtype=torch.float32
                ).unsqueeze(0).expand(b, -1),

                global_orient=torch.tensor(
                    root_orient[s:e],
                    dtype=torch.float32
                ),

                hand_pose=torch.tensor(
                    pose_body[s:e],
                    dtype=torch.float32
                ),

                transl=torch.tensor(
                    trans[s:e],
                    dtype=torch.float32
                ),

                return_verts=True,
            )

        all_verts.append(
            out.vertices.detach().cpu().numpy()
        )

    return np.concatenate(all_verts, axis=0)


# =============================================================================
# VERTEX MOTION FEATURE
# =============================================================================
def vertex_path_length(verts):
    """
    Total motion path length per vertex.

    Returns:
        (778,)
    """

    diffs = np.linalg.norm(
        np.diff(verts, axis=0),
        axis=2
    )

    # Remove unrealistic jumps
    wrist_steps = np.linalg.norm(
        np.diff(verts[:, 0, :], axis=0),
        axis=1
    )

    diffs[wrist_steps > JUMP_THRESH] = 0.0

    path_length = diffs.sum(axis=0)

    # Normalize per patient
    if NORMALIZE_PER_PATIENT:

        mean_motion = path_length.mean()

        if mean_motion > 1e-8:
            path_length = path_length / mean_motion

    return path_length


# =============================================================================
# LOAD NPZ
# =============================================================================
def load_npz(path):

    d = np.load(path, allow_pickle=True)

    t = d["trans"]

    if t.ndim == 3:

        ir = np.array(d["is_right"])

        ir_mean = (
            ir.mean(axis=1)
            if ir.ndim == 2
            else ir.flatten()
        )

        idx = (
            int(np.where(ir_mean > 0.5)[0][0])
            if any(ir_mean > 0.5)
            else 0
        )

        trans = t[idx]
        root_orient = d["root_orient"][idx]
        pb = d["pose_body"][idx]
        betas = d["betas"][idx]

        is_right = bool(ir_mean[idx] > 0.5)

    else:

        trans = t
        root_orient = d["root_orient"]
        pb = d["pose_body"]

        betas = d["betas"].flatten()[:10]

        is_right = bool(float(d["is_right"]))

    pose_body = (
        pb.reshape(len(pb), -1)
        if pb.ndim == 3
        else pb
    )

    return (
        trans,
        root_orient,
        pose_body,
        betas,
        is_right,
    )


# =============================================================================
# COMPUTE ALL PATIENTS
# =============================================================================
def compute_all_patients():

    cache_path = os.path.join(
        OUTPUT_DIR,
        "vertex_cache_improved.npz"
    )

    if os.path.exists(cache_path):

        print("Loading cached data...")

        cache = np.load(cache_path, allow_pickle=True)

        return (
            cache["path_lengths"],
            cache["patient_ids"].tolist(),
            cache["edss"].tolist(),
            cache["cogeval"].tolist(),
        )

    clinical = pd.read_csv(CLINICAL_CSV)

    clinical["pid"] = clinical["file"].str.extract(
        r"(patient_\d+)"
    )

    npz_files = sorted(
        Path(NPZ_DIR).glob("*.npz")
    )

    print(f"Found {len(npz_files)} files")

    path_lengths = []
    pids = []
    edss_vals = []
    cogeval_vals = []

    for i, npz in enumerate(npz_files):

        pid = npz.stem[:11]

        row = clinical[
            clinical["pid"] == pid
        ]

        if len(row) == 0:
            continue

        edss = (
            row.iloc[0]["edss"]
            if "edss" in row.columns
            else np.nan
        )

        cogeval = (
            row.iloc[0]["cogeval"]
            if "cogeval" in row.columns
            else np.nan
        )

        print(
            f"[{i+1}/{len(npz_files)}] "
            f"{pid}  "
            f"EDSS={edss}  "
            f"CogEval={cogeval}"
        )

        try:

            (
                trans,
                root_orient,
                pose_body,
                betas,
                is_right,
            ) = load_npz(npz)

            verts = run_mano(
                pose_body,
                root_orient,
                trans,
                betas,
                is_right,
            )

            pl = vertex_path_length(verts)

            path_lengths.append(pl)

            pids.append(pid)

            edss_vals.append(
                float(edss)
                if not pd.isna(edss)
                else np.nan
            )

            cogeval_vals.append(
                float(cogeval)
                if not pd.isna(cogeval)
                else np.nan
            )

        except Exception as e:

            print(f"ERROR: {e}")

    np.savez(
        cache_path,
        path_lengths=np.array(path_lengths),
        patient_ids=np.array(pids),
        edss=np.array(edss_vals),
        cogeval=np.array(cogeval_vals),
    )

    return (
        np.array(path_lengths),
        pids,
        edss_vals,
        cogeval_vals,
    )


# =============================================================================
# EFFECT SIZE
# =============================================================================
def compute_effect_size(A, B):
    """
    Robust Cohen-like effect size.
    """

    median_diff = (
        np.median(A, axis=0)
        - np.median(B, axis=0)
    )

    pooled_std = (
        0.5 * (
            np.std(A, axis=0)
            + np.std(B, axis=0)
        )
        + 1e-8
    )

    effect = median_diff / pooled_std

    return effect


# =============================================================================
# GROUP COMPARISON
# =============================================================================
def group_comparison(
    path_lengths,
    clinical_vals,
    low_max,
    high_min,
    label,
):

    pl = np.array(path_lengths)
    cv = np.array(clinical_vals)

    mask_A = cv <= low_max
    mask_B = cv >= high_min

    A = pl[mask_A]
    B = pl[mask_B]

    print("\n" + "=" * 60)
    print(label)
    print("=" * 60)

    print(
        f"Group A (unaffected): n={len(A)}"
    )

    print(
        f"Group B (affected):   n={len(B)}"
    )

    if len(A) < 5 or len(B) < 5:

        print("Not enough patients.")
        return None, None

    # -------------------------------------------------------------------------
    # EFFECT SIZE
    # -------------------------------------------------------------------------
    effect = compute_effect_size(A, B)

    # -------------------------------------------------------------------------
    # STATISTICAL TEST
    # -------------------------------------------------------------------------
    p_vals = np.array([
        mannwhitneyu(
            A[:, v],
            B[:, v],
            alternative="two-sided"
        )[1]
        for v in range(778)
    ])

    _, p_fdr, _, _ = multipletests(
        p_vals,
        method="fdr_bh"
    )

    # -------------------------------------------------------------------------
    # SPATIAL SMOOTHING
    # -------------------------------------------------------------------------
    effect = gaussian_filter1d(
        effect,
        sigma=SMOOTH_SIGMA
    )

    sig_count = (p_fdr < ALPHA).sum()

    print(
        f"Significant vertices: "
        f"{sig_count}/778"
    )

    return effect, p_fdr


# =============================================================================
# REST POSE
# =============================================================================
def get_rest_mesh(is_right=True):

    model_file = Path(MANO_DIR) / (
        "MANO_RIGHT.pkl"
        if is_right
        else "MANO_LEFT.pkl"
    )

    model = smplx.MANO(
        str(model_file),
        use_pca=False,
        flat_hand_mean=False,
        batch_size=1,
    )

    with torch.no_grad():
        out = model(return_verts=True)

    return (
        out.vertices.squeeze().numpy(),
        model.faces,
    )


# =============================================================================
# VISUALISATION
# =============================================================================
def visualise(
    effect,
    p_fdr,
    verts,
    faces,
    title,
    filename_base,
):

    try:

        _visualise_pyvista(
            effect,
            p_fdr,
            verts,
            faces,
            title,
            filename_base,
        )

    except ImportError:

        print(
            "PyVista not installed."
        )


# =============================================================================
# PYVISTA VISUALISATION
# =============================================================================
def _visualise_pyvista(
    effect,
    p_fdr,
    verts,
    faces,
    title,
    filename_base,
):

    import pyvista as pv

    # -------------------------------------------------------------------------
    # PREPARE MESH
    # -------------------------------------------------------------------------
    faces_pv = np.hstack([
        np.full((len(faces), 1), 3),
        faces
    ])

    mesh = pv.PolyData(
        verts,
        faces_pv
    )

    # Smooth geometry
    mesh = mesh.smooth(
        n_iter=20,
        relaxation_factor=0.1
    )

    # -------------------------------------------------------------------------
    # DATA
    # -------------------------------------------------------------------------
    vmax = np.percentile(
        np.abs(effect),
        98
    )

    mesh["effect"] = effect

    # Transparency:
    # significant = visible
    # non-significant = faded
    alpha = np.where(
        p_fdr < ALPHA,
        1.0,
        0.15
    )

    mesh["opacity"] = alpha

    # -------------------------------------------------------------------------
    # CAMERA VIEWS
    # -------------------------------------------------------------------------
    camera_positions = {

        "palmar": [
            (0, 0, 0.5),
            (0, 0, 0),
            (0, 1, 0),
        ],

        "dorsal": [
            (0, 0, -0.5),
            (0, 0, 0),
            (0, 1, 0),
        ],

        "lateral": [
            (0.5, 0, 0),
            (0, 0, 0),
            (0, 1, 0),
        ],
    }

    # -------------------------------------------------------------------------
    # RENDER
    # -------------------------------------------------------------------------
    for view_name, cam in camera_positions.items():

        pl = pv.Plotter(
            off_screen=True,
            window_size=(1000, 1000)
        )

        pl.set_background("white")

        pl.add_mesh(

            mesh,

            scalars="effect",

            cmap="coolwarm",

            clim=[-vmax, vmax],

            opacity="opacity",

            smooth_shading=True,

            scalar_bar_args={

                "title":
                    "Effect size\n"
                    "(reduced ↔ increased)",

                "vertical": True,

                "position_x": 0.85,

                "position_y": 0.2,

                "height": 0.6,

                "width": 0.08,

                "title_font_size": 16,

                "label_font_size": 12,
            }
        )

        pl.add_text(

            f"{title}\n"
            f"Red = reduced movement in impaired group\n"
            f"Blue = increased movement\n"
            f"Transparent = n.s. (FDR ≥ 0.05)",

            position="upper_left",

            font_size=11,

            color="black",
        )

        pl.add_axes()

        pl.camera_position = cam

        # Better lighting
        pl.enable_eye_dome_lighting()

        out = os.path.join(
            OUTPUT_DIR,
            f"{filename_base}_{view_name}.png"
        )

        pl.screenshot(out)

        pl.close()

        print(f"Saved: {out}")


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":

    print("=" * 60)
    print("IMPROVED SPM HAND VISUALISATION")
    print("=" * 60)

    # -------------------------------------------------------------------------
    # LOAD / COMPUTE
    # -------------------------------------------------------------------------
    (
        path_lengths,
        pids,
        edss_vals,
        cogeval_vals,
    ) = compute_all_patients()

    print(
        f"\nTotal patients: "
        f"{len(path_lengths)}"
    )

    # -------------------------------------------------------------------------
    # REST MESH
    # -------------------------------------------------------------------------
    verts, faces = get_rest_mesh(
        is_right=True
    )

    # -------------------------------------------------------------------------
    # EDSS
    # -------------------------------------------------------------------------
    effect_edss, pfdr_edss = group_comparison(

        path_lengths,
        edss_vals,

        low_max=EDSS_LOW_MAX,
        high_min=EDSS_HIGH_MIN,

        label="EDSS comparison",
    )

    if effect_edss is not None:

        visualise(

            effect_edss,
            pfdr_edss,

            verts,
            faces,

            title=(
                f"Motor disability\n"
                f"EDSS ≤ {EDSS_LOW_MAX} vs ≥ {EDSS_HIGH_MIN}"
            ),

            filename_base="spm_edss_improved",
        )

    # -------------------------------------------------------------------------
    # COGEVAL
    # -------------------------------------------------------------------------
    effect_cog, pfdr_cog = group_comparison(

        path_lengths,
        cogeval_vals,

        low_max=COGEVAL_LOW_MAX,
        high_min=COGEVAL_HIGH_MIN,

        label="CogEval comparison",
    )

    if effect_cog is not None:

        visualise(

            effect_cog,
            pfdr_cog,

            verts,
            faces,

            title=(
                f"Cognitive impairment\n"
                f"CogEval ≤ {COGEVAL_LOW_MAX} vs ≥ {COGEVAL_HIGH_MIN}"
            ),

            filename_base="spm_cogeval_improved",
        )

    print("\n" + "=" * 60)
    print("DONE")
    print("Results saved to:")
    print(OUTPUT_DIR)
    print("=" * 60)