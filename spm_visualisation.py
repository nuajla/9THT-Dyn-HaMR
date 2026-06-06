"""
spm_visualisation.py
====================
Visualises which parts of the hand are most affected by MS.

Compares vertex movement between clinical groups for BOTH:
  - EDSS  (motor disability)
  - CogEval (cognitive impairment)

Group definitions:
  EDSS:    low (<=1.5) vs high (>=3.5)
  CogEval: low (<=-1.0, impaired) vs high (>=0.0, normal/above)

Output: 3D hand mesh coloured by group difference
  RED  = moves significantly LESS in impaired group → affected region
  BLUE = moves significantly MORE in impaired group
  GREY = no significant difference
"""

import numpy as np
import pandas as pd
import torch
import smplx
from pathlib import Path
from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
import warnings, os
warnings.filterwarnings("ignore")

# ── PATHS ─────────────────────────────────────────────────────────────────────
NPZ_DIR      = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\reconstructed_npz"
CLINICAL_CSV = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\outputs\features_z_klinicnimi.csv"
MANO_DIR     = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\mano"
OUTPUT_DIR   = r"C:\Users\ajlan\Desktop\Magistrska naloga\Analyse Dyn-HaMR\outputs\spm"

# Group thresholds
EDSS_LOW_MAX    = 1.5    # Group A: EDSS <= 1.5
EDSS_HIGH_MIN   = 3.5    # Group B: EDSS >= 3.5
COGEVAL_LOW_MAX = -1.0   # Group A: CogEval <= -1.0  (cognitively impaired)
COGEVAL_HIGH_MIN = 0.0   # Group B: CogEval >= 0.0   (cognitively normal)

JUMP_THRESH = 0.05
BATCH_SIZE  = 50
# ─────────────────────────────────────────────────────────────────────────────
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================================
# MANO forward kinematics
# ============================================================================
def run_mano(pose_body, root_orient, trans, betas, is_right):
    model_file = Path(MANO_DIR) / ("MANO_RIGHT.pkl" if is_right else "MANO_LEFT.pkl")
    N, all_verts = len(pose_body), []
    for s in range(0, N, BATCH_SIZE):
        e = min(s + BATCH_SIZE, N); b = e - s
        model = smplx.MANO(str(model_file), use_pca=False,
                           flat_hand_mean=False, batch_size=b)
        with torch.no_grad():
            out = model(
                betas         = torch.tensor(betas, dtype=torch.float32).unsqueeze(0).expand(b,-1),
                global_orient = torch.tensor(root_orient[s:e], dtype=torch.float32),
                hand_pose     = torch.tensor(pose_body[s:e],   dtype=torch.float32),
                transl        = torch.tensor(trans[s:e],       dtype=torch.float32),
                return_verts  = True,
            )
        all_verts.append(out.vertices.detach().cpu().numpy())
    return np.concatenate(all_verts, axis=0)  # (N, 778, 3)


def vertex_path_length(verts):
    """Total path length per vertex, jump-filtered. Returns (778,)."""
    diffs = np.linalg.norm(np.diff(verts, axis=0), axis=2)
    wrist_steps = np.linalg.norm(np.diff(verts[:, 0, :], axis=0), axis=1)
    diffs[wrist_steps > JUMP_THRESH] = 0.0
    return diffs.sum(axis=0)


def load_npz(path):
    d = np.load(path, allow_pickle=True)
    t = d["trans"]
    if t.ndim == 3:
        ir = np.array(d["is_right"])
        ir_mean = ir.mean(axis=1) if ir.ndim == 2 else ir.flatten()
        idx = int(np.where(ir_mean > 0.5)[0][0]) if any(ir_mean > 0.5) else 0
        trans = t[idx]; root_orient = d["root_orient"][idx]
        pb = d["pose_body"][idx]; betas = d["betas"][idx]
        is_right = bool(ir_mean[idx] > 0.5)
    else:
        trans = t; root_orient = d["root_orient"]
        pb = d["pose_body"]; betas = d["betas"].flatten()[:10]
        is_right = bool(float(d["is_right"]))
    pose_body = pb.reshape(len(pb), -1) if pb.ndim == 3 else pb
    return trans, root_orient, pose_body, betas, is_right


# ============================================================================
# Compute per-vertex path length for all patients
# ============================================================================
def compute_all_patients():
    cache_path = os.path.join(OUTPUT_DIR, "vertex_cache.npz")

    # Load from cache if exists
    if os.path.exists(cache_path):
        print("Loading cached vertex data...")
        cache = np.load(cache_path, allow_pickle=True)
        return (cache["path_lengths"],
                cache["patient_ids"].tolist(),
                cache["edss"].tolist(),
                cache["cogeval"].tolist())

    clinical = pd.read_csv(CLINICAL_CSV)
    clinical["pid"] = clinical["file"].str.extract(r"(patient_\d+)")

    npz_files = sorted(Path(NPZ_DIR).glob("*.npz"))
    print(f"Found {len(npz_files)} NPZ files — computing vertex path lengths...")

    path_lengths, pids, edss_vals, cogeval_vals = [], [], [], []

    for i, npz in enumerate(npz_files):
        pid = npz.stem[:11]
        row = clinical[clinical["pid"] == pid]
        if len(row) == 0:
            continue

        edss    = row.iloc[0]["edss"]    if "edss"    in row.columns else np.nan
        cogeval = row.iloc[0]["cogeval"] if "cogeval" in row.columns else np.nan

        print(f"  [{i+1}/{len(npz_files)}] {pid}  EDSS={edss}  CogEval={cogeval}")

        try:
            trans, root_orient, pose_body, betas, is_right = load_npz(npz)
            verts = run_mano(pose_body, root_orient, trans, betas, is_right)
            pl = vertex_path_length(verts)
            path_lengths.append(pl)
            pids.append(pid)
            edss_vals.append(float(edss) if not pd.isna(edss) else np.nan)
            cogeval_vals.append(float(cogeval) if not pd.isna(cogeval) else np.nan)
        except Exception as e:
            print(f"    ERROR: {e}")

    # Save cache so we don't recompute next time
    np.savez(cache_path,
             path_lengths=np.array(path_lengths),
             patient_ids=np.array(pids),
             edss=np.array(edss_vals),
             cogeval=np.array(cogeval_vals))
    print(f"Cached {len(path_lengths)} patients → {cache_path}")
    return (np.array(path_lengths), pids,
            edss_vals, cogeval_vals)


# ============================================================================
# Group comparison: Mann-Whitney U + FDR
# ============================================================================
def group_comparison(path_lengths, clinical_vals, low_max, high_min, label):
    pl = np.array(path_lengths)
    cv = np.array(clinical_vals)

    mask_A = cv <= low_max
    mask_B = cv >= high_min
    A = pl[mask_A]
    B = pl[mask_B]

    print(f"\n{label}")
    print(f"  Group A (unaffected, <={low_max}):  n={len(A)}")
    print(f"  Group B (affected,   >={high_min}): n={len(B)}")

    if len(A) < 5 or len(B) < 5:
        print("  Not enough patients in one group.")
        return None, None

    diff = A.mean(axis=0) - B.mean(axis=0)  # (778,) positive = A moves more

    p_vals = np.array([
        mannwhitneyu(A[:, v], B[:, v], alternative="two-sided")[1]
        for v in range(778)
    ])
    _, p_fdr, _, _ = multipletests(p_vals, method="fdr_bh")

    print(f"  Significant vertices (FDR<0.05): {(p_fdr<0.05).sum()}/778")
    return diff, p_fdr


# ============================================================================
# REST POSE MESH
# ============================================================================
def get_rest_mesh(is_right=True):
    model_file = Path(MANO_DIR) / ("MANO_RIGHT.pkl" if is_right else "MANO_LEFT.pkl")
    model = smplx.MANO(str(model_file), use_pca=False,
                       flat_hand_mean=False, batch_size=1)
    with torch.no_grad():
        out = model(return_verts=True)
    return out.vertices.squeeze().numpy(), model.faces


# ============================================================================
# VISUALISATION
# ============================================================================
def visualise(diff, p_fdr, verts, faces, title, filename_base):
    # Stat map: only significant vertices coloured, rest = 0
    stat_map = np.where(p_fdr < 0.05, diff, 0.0)
    vmax = max(np.abs(stat_map).max(), 0.01)

    try:
        _visualise_pyvista(stat_map, vmax, verts, faces,
                           title, filename_base, p_fdr)
    except ImportError:
        print("  pyvista not found — using matplotlib fallback")
        _visualise_matplotlib(stat_map, vmax, verts,
                              title, filename_base, p_fdr)


def _visualise_pyvista(stat_map, vmax, verts, faces,
                        title, filename_base, p_fdr):
    import pyvista as pv

    faces_pv = np.hstack([np.full((len(faces), 1), 3), faces])
    mesh = pv.PolyData(verts, faces_pv)
    mesh["diff"] = stat_map

    subtitle = (f"RED = moves less in impaired group (affected)\n"
                f"BLUE = moves more | GREY = not significant\n"
                f"Significant vertices: {int((p_fdr<0.05).sum())}/778  (FDR<0.05)")

    camera_positions = {
        "palmar":  [(0, 0,  0.5), (0, 0, 0), (0, 1, 0)],
        "dorsal":  [(0, 0, -0.5), (0, 0, 0), (0, 1, 0)],
        "lateral": [(0.5, 0, 0),  (0, 0, 0), (0, 1, 0)],
    }

    for view_name, cam in camera_positions.items():
        pl = pv.Plotter(off_screen=True, window_size=[700, 900])
        pl.add_mesh(mesh, scalars="diff", cmap="RdBu_r",
                    clim=[-vmax, vmax],
                    scalar_bar_args={
                        "title": "Δ path\nlength (m)",
                        "position_x": 0.85, "width": 0.08, "height": 0.55,
                    })
        pl.add_text(f"{title}\n{subtitle}", position="upper_left",
                    font_size=8, color="black")
        pl.camera_position = cam
        out = os.path.join(OUTPUT_DIR, f"{filename_base}_{view_name}.png")
        pl.screenshot(out)
        pl.close()
        print(f"  Saved: {out}")


def _visualise_matplotlib(stat_map, vmax, verts,
                           title, filename_base, p_fdr):
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm

    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)
    sig = p_fdr < 0.05

    views = [
        (0, 1, "Palmar (X-Y)"),
        (0, 2, "Top (X-Z)"),
        (2, 1, "Lateral (Z-Y)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    for ax, (xi, yi, vname) in zip(axes, views):
        ax.scatter(verts[:, xi], verts[:, yi],
                   c="lightgrey", s=5, zorder=1)
        if sig.any():
            sc = ax.scatter(verts[sig, xi], verts[sig, yi],
                            c=stat_map[sig], cmap="RdBu_r", norm=norm,
                            s=15, zorder=2)
            plt.colorbar(sc, ax=ax, label="Δ path (m)")
        ax.set_title(vname); ax.set_aspect("equal"); ax.axis("off")

    fig.suptitle(
        f"{title}\nRED = moves less in impaired  |  "
        f"Significant: {sig.sum()}/778  (FDR<0.05)", fontsize=11)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, f"{filename_base}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {out}")


# ============================================================================
# MAIN
# ============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("SPM HAND MESH — EDSS & CogEval group comparison")
    print("=" * 60)

    # 1. Compute/load vertex path lengths
    path_lengths, pids, edss_vals, cogeval_vals = compute_all_patients()
    print(f"\nTotal patients with vertex data: {len(path_lengths)}")

    # 2. Get rest-pose mesh
    verts, faces = get_rest_mesh(is_right=True)

    # 3. EDSS comparison
    diff_edss, pfdr_edss = group_comparison(
        path_lengths, edss_vals,
        low_max=EDSS_LOW_MAX, high_min=EDSS_HIGH_MIN,
        label="EDSS group comparison"
    )
    if diff_edss is not None:
        visualise(diff_edss, pfdr_edss, verts, faces,
                  title=f"Motor disability (EDSS ≤{EDSS_LOW_MAX} vs ≥{EDSS_HIGH_MIN})",
                  filename_base="spm_edss")

    # 4. CogEval comparison
    diff_cog, pfdr_cog = group_comparison(
        path_lengths, cogeval_vals,
        low_max=COGEVAL_LOW_MAX, high_min=COGEVAL_HIGH_MIN,
        label="CogEval group comparison"
    )
    if diff_cog is not None:
        visualise(diff_cog, pfdr_cog, verts, faces,
                  title=f"Cognitive impairment (CogEval ≤{COGEVAL_LOW_MAX} vs ≥{COGEVAL_HIGH_MIN})",
                  filename_base="spm_cogeval")

    print("\n" + "=" * 60)
    print("Done. Results saved to:", OUTPUT_DIR)
    print("=" * 60)