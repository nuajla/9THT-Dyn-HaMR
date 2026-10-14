"""
spm_visualisation_v3.py
=============================

Localized statistical hand-mesh visualisation for MS analysis.

The motion feature is calculated inside the clinical task window and in the
wrist coordinate system, so camera-space translation and rotation are not
misinterpreted as finger motion. At each vertex, a partial Spearman association
with clinical severity is estimated while controlling for the patient's global
mean local motion. Benjamini-Hochberg FDR is used across vertices.

Interpretation:
---------------
RED  = stronger association between worse clinical status and reduced motion
BLUE = stronger association between worse clinical status and increased motion
BLACK BOUNDARY = vertex cluster with FDR q < 0.05

"""

import re
import numpy as np
import pandas as pd
import torch
import smplx
from pathlib import Path
from scipy.stats import rankdata, spearmanr, t as student_t
from statsmodels.stats.multitest import multipletests
import warnings
import os

from patient_identity import apply_patient_identity

warnings.filterwarnings("ignore")

# =============================================================================
# PATHS
# =============================================================================
NPZ_DIR = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\reconstructed_npz"
CLINICAL_CSV = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\outputs\features_s_klinicnimi.csv"
MANO_DIR = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\mano"
OUTPUT_DIR = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\outputs\spm"

# =============================================================================
# PARAMETERS
# =============================================================================
JUMP_THRESH = 0.05          # 5 cm/frame in local coordinates
BATCH_SIZE = 50
FPS = 25                    # vzorcevalna frekvenca videa
CACHE_VERSION = "local_motion_v1"
RHO_LIMIT = 0.45            # fixed scale so EDSS and CogEval are comparable

ALPHA = 0.05

# Minimalno število pacientov z veljavno vrednostjo, da korelacijo sploh
# izračunamo (ne gre za skupinsko delitev, samo za smiselnost statistike)
MIN_N = 10

# Normalizacija: delimo z TRAJANJEM (m -> m/s), da so primerljivi
# posnetki razlicnih dolzin. NE delimo s povprecjem vertexov (ker to
# unici med-pacientno varianco, ki korelira z EDSS).
NORMALIZE_BY_DURATION = True

os.makedirs(OUTPUT_DIR, exist_ok=True)

# =============================================================================
# MANO FORWARD KINEMATICS
# =============================================================================
def run_mano(pose_body, root_orient, trans, betas, is_right):
    # Always MANO_RIGHT: Dyn-HaMR stores pose_body/root_orient/betas in
    # right-hand convention for both hands (confirmed empirically via FK --
    # see compute_all_features.run_forward_kinematics docstring). Using
    # MANO_LEFT for is_right=False recordings produces an anatomically
    # distorted mesh (~2.4x inflated thumb-index aperture).
    model_file = Path(MANO_DIR) / "MANO_RIGHT.pkl"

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

            # Reconstruct in the wrist coordinate system. Estimated root
            # transforms contain camera-space hand/arm motion, which must not
            # be interpreted as motion of individual fingers.
            local_root_orient = torch.zeros((b, 3), dtype=torch.float32)
            local_trans = torch.zeros((b, 3), dtype=torch.float32)

            out = model(
                betas=torch.tensor(
                    betas,
                    dtype=torch.float32
                ).unsqueeze(0).expand(b, -1),

                global_orient=local_root_orient,

                hand_pose=torch.tensor(
                    pose_body[s:e],
                    dtype=torch.float32
                ),

                transl=local_trans,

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

    # Pose failures can affect fingers without moving the wrist. Reject a
    # transition when the robust upper tail of vertex displacement is extreme.
    frame_step_p95 = np.percentile(diffs, 95, axis=1)
    diffs[frame_step_p95 > JUMP_THRESH] = 0.0

    path_length = diffs.sum(axis=0)

    # Normalizacija z TRAJANJEM posnetka (m -> m/s), da so posnetki
    # razlicnih dolzin primerljivi. NE delimo s povprecjem vertexov,
    # ker bi s tem unicili med-pacientno varianco (absolutni obseg
    # gibanja), ki je kljucna za korelacijo z EDSS.
    if NORMALIZE_BY_DURATION:
        n_steps = len(verts) - 1
        duration = n_steps / FPS
        if duration > 0:
            path_length = path_length / duration

    return path_length


# =============================================================================
# LOAD NPZ
# =============================================================================
def load_npz(path, active_slot_idx=None, start_frame=None, end_frame=None):

    d = np.load(path, allow_pickle=True)

    t = d["trans"]

    if t.ndim == 3:

        ir = np.array(d["is_right"])

        ir_mean = (
            ir.mean(axis=1)
            if ir.ndim == 2
            else ir.flatten()
        )

        if active_slot_idx is None or pd.isna(active_slot_idx):
            idx = int(np.argmax(ir_mean))
        else:
            idx = int(active_slot_idx)

        if not 0 <= idx < t.shape[0]:
            raise IndexError(
                f"active_slot_idx={idx} is invalid for {t.shape[0]} hand slots"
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

    n_frames = len(trans)
    start = 0 if start_frame is None or pd.isna(start_frame) else int(start_frame)
    stop = n_frames if end_frame is None or pd.isna(end_frame) else int(end_frame) + 1
    start = max(0, start)
    stop = min(n_frames, stop)

    if stop - start < 2:
        raise ValueError(f"Invalid task window [{start}, {stop}) for {n_frames} frames")

    trans = trans[start:stop]
    root_orient = root_orient[start:stop]
    pose_body = pose_body[start:stop]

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
        f"vertex_cache_{CACHE_VERSION}.npz"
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

    clinical = apply_patient_identity(pd.read_csv(CLINICAL_CSV))

    clinical["pid"] = clinical["file"].str.extract(
        r"(patient_\d+)"
    )
    clinical["file_key"] = clinical["file"].astype(str).map(
        lambda value: Path(value).stem
    )

    npz_files = sorted(
        Path(NPZ_DIR).glob("*.npz")
    )

    print(f"Found {len(npz_files)} files")

    path_lengths = []
    pids = []
    edss_vals = []
    cogeval_vals = []
    is_right_list = []

    for i, npz in enumerate(npz_files):

        m = re.match(r"(patient_\d+)", npz.stem)

        if not m:
            continue

        pid = m.group(1)

        row = clinical[clinical["file_key"] == npz.stem]

        # Safe fallback for older tables: patient-only matching is accepted
        # only when that patient has exactly one recording.
        if len(row) == 0:
            patient_rows = clinical[clinical["pid"] == pid]
            if len(patient_rows) == 1:
                row = patient_rows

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

        active_slot_idx = (
            row.iloc[0]["active_slot_idx"]
            if "active_slot_idx" in row.columns
            else None
        )
        start_frame = (
            row.iloc[0]["hand_test_start_frame"]
            if "hand_test_start_frame" in row.columns
            else None
        )
        end_frame = (
            row.iloc[0]["hand_test_end_frame"]
            if "hand_test_end_frame" in row.columns
            else None
        )

        try:

            (
                trans,
                root_orient,
                pose_body,
                betas,
                is_right,
            ) = load_npz(
                npz,
                active_slot_idx=active_slot_idx,
                start_frame=start_frame,
                end_frame=end_frame,
            )

            print(
                f"[{i+1}/{len(npz_files)}] "
                f"{pid}  "
                f"EDSS={edss}  "
                f"CogEval={cogeval}  "
                f"{'RIGHT' if is_right else 'LEFT'}"
            )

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
            is_right_list.append(is_right)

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

    is_right_arr = np.array(is_right_list)
    n_left = int((~is_right_arr).sum())
    print(f"\nActive hands: right={len(is_right_arr) - n_left}, left={n_left}")

    np.savez(
        cache_path,
        path_lengths=np.array(path_lengths),
        patient_ids=np.array(pids),
        edss=np.array(edss_vals),
        cogeval=np.array(cogeval_vals),
        is_right=is_right_arr,
    )

    return (
        np.array(path_lengths),
        pids,
        edss_vals,
        cogeval_vals,
    )


# =============================================================================
# VERTEX-WISE CONTINUOUS CORRELATION (namesto group_comparison)
# =============================================================================
def _partial_spearman(x, y, covariate):
    """
    Partial Spearman correlation using rank residuals.

    Global motion is included as a covariate instead of being subtracted from
    every vertex. The latter forces each patient map to sum to zero and can
    create an artificial wrist-versus-finger contrast.
    """

    x_rank = rankdata(x)
    y_rank = rankdata(y)
    cov_rank = rankdata(covariate)
    design = np.column_stack([np.ones(len(x_rank)), cov_rank])

    x_resid = x_rank - design @ np.linalg.lstsq(design, x_rank, rcond=None)[0]
    y_resid = y_rank - design @ np.linalg.lstsq(design, y_rank, rcond=None)[0]

    denom = np.linalg.norm(x_resid) * np.linalg.norm(y_resid)
    if denom <= np.finfo(float).eps:
        return 0.0, 1.0

    rho = float(np.dot(x_resid, y_resid) / denom)
    rho = float(np.clip(rho, -1.0, 1.0))
    degrees_freedom = len(x_rank) - design.shape[1] - 1

    if degrees_freedom <= 0 or abs(rho) >= 1.0:
        p_value = 0.0 if abs(rho) >= 1.0 else 1.0
    else:
        t_stat = rho * np.sqrt(degrees_freedom / (1.0 - rho ** 2))
        p_value = float(2.0 * student_t.sf(abs(t_stat), degrees_freedom))

    return rho, p_value


def vertex_correlation(path_lengths, clinical_vals, label):
    """Partial Spearman association at each vertex, controlling global motion."""

    pl = np.array(path_lengths, dtype=float)
    cv = np.array(clinical_vals, dtype=float)

    valid = ~np.isnan(cv)

    pl = pl[valid]
    cv = cv[valid]

    print("\n" + "=" * 60)
    print(label)
    print("=" * 60)
    print(f"Patients with valid value: n={len(cv)}")

    if len(cv) < MIN_N:
        print(f"Not enough patients (need >= {MIN_N}).")
        return None, None

    global_mean = pl.mean(axis=1)  # (n_patients,)
    r_global, p_global = spearmanr(global_mean, cv)
    print(f"Global effect (mean path vs {label}): rho={r_global:.4f}, p={p_global:.6f}")

    n_vertices = pl.shape[1]

    rho = np.zeros(n_vertices)
    p_vals = np.ones(n_vertices)

    for v in range(n_vertices):
        rho[v], p_vals[v] = _partial_spearman(pl[:, v], cv, global_mean)

    print(f"Uncorrected p<0.05: {(p_vals < 0.05).sum()}/{n_vertices}")

    _, p_fdr, _, _ = multipletests(
        p_vals,
        method="fdr_bh"
    )

    sig_count = (p_fdr < ALPHA).sum()

    print(f"Significant vertices: {sig_count}/{n_vertices}")
    print(f"max |rho_k|: {np.abs(rho).max():.4f}")

    return rho, p_fdr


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
        # A neutral open hand keeps fingers from occluding one another. This
        # changes display geometry only; vertex indices remain unchanged.
        flat_hand_mean=True,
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
    rho,
    p_fdr,
    verts,
    faces,
    title,
    filename_base,
):

    try:

        _visualise_pyvista(
            rho,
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
    rho,
    p_fdr,
    verts,
    faces,
    title,
    filename_base,
):

    import pyvista as pv

    faces_pv = np.hstack([
        np.full((len(faces), 1), 3),
        faces
    ])

    mesh = pv.PolyData(
        verts,
        faces_pv
    )

    # Positive values consistently mean that local movement is reduced as
    # clinical severity increases. Show the complete effect map; significance
    # is an outline, not a hard grey/colour cutoff.
    mesh["reduced_motion_association"] = -rho
    sig_mask = p_fdr < ALPHA
    mesh["significant"] = sig_mask.astype(np.uint8)

    center = np.asarray(mesh.center)
    dist = mesh.length * 2.2
    axis_range = np.ptp(verts, axis=0)
    aspect_ratio = 1200 / 900
    front_scale = 1.45 * max(
        axis_range[2] / 2,
        axis_range[0] / (2 * aspect_ratio),
    )
    lateral_scale = 1.45 * max(
        axis_range[2] / 2,
        axis_range[1] / (2 * aspect_ratio),
    )

    camera_positions = {

        # A MANO hand lies primarily in the x-z plane; +/-y are the actual
        # palmar/dorsal directions.
        "palmar": (
            [tuple(center + np.array([0, dist, 0])), tuple(center), (0, 0, 1)],
            front_scale,
        ),

        "dorsal": (
            [tuple(center + np.array([0, -dist, 0])), tuple(center), (0, 0, 1)],
            front_scale,
        ),

        "lateral": (
            [tuple(center + np.array([dist, 0, 0])), tuple(center), (0, 0, 1)],
            lateral_scale,
        ),
    }

    for view_name, (cam, parallel_scale) in camera_positions.items():

        pl = pv.Plotter(
            off_screen=True,
            window_size=(1200, 900)
        )

        pl.set_background("white")

        pl.add_mesh(
            mesh,
            scalars="reduced_motion_association",
            cmap="coolwarm",
            clim=[-RHO_LIMIT, RHO_LIMIT],
            smooth_shading=True,
            scalar_bar_args={

                "title":
                    "Povezanost z zmanjšanim lokalnim gibanjem\n"
                    "Spearmanova korelacija (-rho)",

                "vertical": True,
                "position_x": 0.84,
                "position_y": 0.18,
                "height": 0.65,
                "width": 0.05,
                "title_font_size": 11,
                "label_font_size": 11,
            }
        )

        if sig_mask.any():
            significant_surface = mesh.threshold(
                value=0.5,
                scalars="significant",
                preference="point",
                all_scalars=True,
            ).extract_surface()
            significance_boundary = significant_surface.extract_feature_edges(
                boundary_edges=True,
                feature_edges=False,
                manifold_edges=False,
                non_manifold_edges=False,
            )
            if significance_boundary.n_cells:
                pl.add_mesh(
                    significance_boundary,
                    color="black",
                    line_width=3,
                    render_lines_as_tubes=True,
                )

        pl.add_text(
            title,
            position="upper_left",
            font_size=13,
            color="black",
        )

        pl.camera_position = cam
        pl.camera.parallel_projection = True
        pl.camera.parallel_scale = parallel_scale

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
    print("CONTINUOUS CORRELATION SPM HAND VISUALISATION")
    print("=" * 60)

    (
        path_lengths,
        pids,
        edss_vals,
        cogeval_vals,
    ) = compute_all_patients()

    # Predpomnilnik hrani vse seje (po patient_id); v analizo vstopi samo
    # ena seja na osebo (patient_identity.py / excluded_sessions.csv).
    included = set(apply_patient_identity(pd.read_csv(CLINICAL_CSV))["patient_id"])
    keep = np.array([pid in included for pid in pids])
    path_lengths = np.asarray(path_lengths)[keep]
    pids = [pid for pid, k in zip(pids, keep) if k]
    edss_vals = [v for v, k in zip(edss_vals, keep) if k]
    cogeval_vals = [v for v, k in zip(cogeval_vals, keep) if k]
    assert len(set(pids)) == len(pids) == len(included), (
        f"SPM: {len(pids)} sej, pricakovano {len(included)} oseb")

    print(
        f"\nTotal patients: "
        f"{len(path_lengths)}"
    )

    verts, faces = get_rest_mesh(
        is_right=True
    )

    # -------------------------------------------------------------------------
    # EDSS -- kontinuirana korelacija, vsi pacienti
    # -------------------------------------------------------------------------
    rho_edss, pfdr_edss = vertex_correlation(
        path_lengths,
        edss_vals,
        label="EDSS severity",
    )

    if rho_edss is not None:

        visualise(
            rho_edss,
            pfdr_edss,
            verts,
            faces,
            title=(
                "Lokalno gibanje prstov glede na stopnjo EDSS\n"
                   # Black boundary: FDR q < 0.05
            ),
            filename_base="spm_edss_local_association",
        )

    # -------------------------------------------------------------------------
    # CogEval -- kontinuirana korelacija, vsi pacienti
    # -------------------------------------------------------------------------
    # Negate CogEval so both analyses use the same direction: a larger
    # clinical value means worse status.
    cogeval_severity = -np.asarray(cogeval_vals, dtype=float)
    rho_cog, pfdr_cog = vertex_correlation(
        path_lengths,
        cogeval_severity,
        label="CogEval impairment (-score)",
    )

    if rho_cog is not None:

        visualise(
            rho_cog,
            pfdr_cog,
            verts,
            faces,
            title=(
                "Lokalno gibanje prstov glede na kognitivno prizadetost (CogEval)\n"
                
            ),
            filename_base="spm_cogeval_local_association",
        )

    print("\n" + "=" * 60)
    print("DONE")
    print("Results saved to:")
    print(OUTPUT_DIR)
    print("=" * 60)
