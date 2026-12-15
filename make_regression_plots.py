"""
make_regression_plots.py
========================
Pripravi DVA grafa:

  1) Spearman correlations  (vse zna\u010dilne po FDR)
  2) Regression coefficients (ordinalna za EDSS + linearna za CogEval)

Oba grafa imata:
  - Top N zna\u010dilnic (default 25)
  - EDSS (oran\u017en) in CogEval (moder) kot prepleteni stolpci
  - Zvezdice za zna\u010dilne po FDR korekciji
  - Sortirano po pomembnosti

Uporaba:
  Spodaj nastavi STATS_DIR in po\u017eeni:
      python make_regression_plots.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Korenska mapa projekta (vse poti so relativne nanjo)
ROOT = Path(__file__).resolve().parent



# ============================================================================
# NASTAVITVE
# ============================================================================

STATS_DIR = str(ROOT / "outputs/statistics")

# Stevilo top znacilnic za prikaz
TOP_N = 25

# Maksimalni |coef| - vrednosti nad tem se izlocijo kot outlier-ji
MAX_ABS_COEF = 5.0


# ============================================================================
# Nalaganje podatkov
# ============================================================================

def load_csv_safe(path, coef_col):
    """Nalozi CSV in odstrani prazne vrstice."""
    df = pd.read_csv(path)
    df = df.dropna(subset=['feature']).reset_index(drop=True)
    # Odstrani outlier-je
    if coef_col in df.columns:
        mask = df[coef_col].abs() <= MAX_ABS_COEF
        n_removed = (~mask).sum()
        if n_removed > 0:
            print(f"  Outlier-ji odstranjeni (|{coef_col}| > {MAX_ABS_COEF}): {n_removed}")
            for _, row in df[~mask].iterrows():
                print(f"    {row['feature']}: {row[coef_col]:.2f}")
        df = df[mask].reset_index(drop=True)
    return df


def clean_feature_name(name):
    """Pretvori dolg feature name v berljivo obliko."""
    name = name.replace('hand_', '').replace('_', ' ')
    if len(name) > 42:
        name = name[:39] + '...'
    return name


# ============================================================================
# Sestava plot data
# ============================================================================

def build_plot_data(df_edss, df_cog, coef_col, top_n):
    """
    Sestavi tabelo top zna\u010dilnic.
    Strategija: union top N po |coef| iz vsake analize.
    """
    df_edss = df_edss.copy()
    df_cog  = df_cog.copy()

    df_edss['abs_coef'] = df_edss[coef_col].abs()
    df_cog['abs_coef']  = df_cog[coef_col].abs()

    top_edss = df_edss.nlargest(top_n, 'abs_coef')['feature'].tolist()
    top_cog  = df_cog.nlargest(top_n, 'abs_coef')['feature'].tolist()

    # Union top features
    top_features = list(dict.fromkeys(top_edss + top_cog))[:top_n * 2]

    # Sestavi tabelo
    rows = []
    for feat in top_features:
        edss_row = df_edss[df_edss['feature'] == feat]
        cog_row  = df_cog[df_cog['feature'] == feat]

        rows.append({
            'feature':    feat,
            'clean_name': clean_feature_name(feat),
            'edss_coef':  edss_row[coef_col].iloc[0] if len(edss_row) > 0 else 0.0,
            'edss_p_fdr': edss_row['p_fdr'].iloc[0]  if len(edss_row) > 0 else 1.0,
            'cog_coef':   cog_row[coef_col].iloc[0]  if len(cog_row) > 0 else 0.0,
            'cog_p_fdr':  cog_row['p_fdr'].iloc[0]   if len(cog_row) > 0 else 1.0,
        })

    df_plot = pd.DataFrame(rows)

    # Sortiraj po maksimalnem |coef| (najpomembnejse spodaj = bli\u017eje x-osi)
    df_plot['max_abs'] = np.maximum(
        df_plot['edss_coef'].abs(),
        df_plot['cog_coef'].abs(),
    )
    df_plot = df_plot.sort_values('max_abs', ascending=True).reset_index(drop=True)
    return df_plot


# ============================================================================
# Plot funkcija
# ============================================================================

def make_single_plot(df_plot, coef_label, title, output_path):
    """Naredi en graf z dvema serijama (EDSS + CogEval)."""
    n_features = len(df_plot)
    fig_height = max(6, n_features * 0.32)
    fig, ax = plt.subplots(figsize=(12, fig_height), dpi=100)

    y_pos = np.arange(n_features)
    bar_height = 0.38

    # EDSS stolpci (oran\u017eni)
    ax.barh(
        y_pos - bar_height / 2,
        df_plot['edss_coef'],
        bar_height,
        color='#E07B39', alpha=0.88,
        label='EDSS',
        edgecolor='#8B4513', linewidth=0.5,
    )

    # CogEval stolpci (modri)
    ax.barh(
        y_pos + bar_height / 2,
        df_plot['cog_coef'],
        bar_height,
        color='#2E5077', alpha=0.88,
        label='CogEval',
        edgecolor='#1A2F47', linewidth=0.5,
    )

    # Y-os z imeni
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot['clean_name'], fontsize=9)

    # X-os: simetricna okoli 0
    x_min = min(df_plot['edss_coef'].min(), df_plot['cog_coef'].min())
    x_max = max(df_plot['edss_coef'].max(), df_plot['cog_coef'].max())
    abs_lim = max(abs(x_min), abs(x_max)) * 1.15
    ax.set_xlim(-abs_lim, abs_lim)
    ax.axvline(0, color='black', linewidth=0.8)

    # Zvezdice za zna\u010dilne
    def star_str(p):
        if p < 0.001: return '***'
        if p < 0.01:  return '**'
        if p < 0.05:  return '*'
        return ''

    for i, row in df_plot.iterrows():
        star_e = star_str(row['edss_p_fdr'])
        star_c = star_str(row['cog_p_fdr'])

        if star_e:
            x = row['edss_coef']
            ha = 'left' if x >= 0 else 'right'
            offset = abs_lim * 0.012 * (1 if x >= 0 else -1)
            ax.text(x + offset, i - bar_height / 2, star_e,
                   va='center', ha=ha, fontsize=11,
                   color='#8B4513', weight='bold')

        if star_c:
            x = row['cog_coef']
            ha = 'left' if x >= 0 else 'right'
            offset = abs_lim * 0.012 * (1 if x >= 0 else -1)
            ax.text(x + offset, i + bar_height / 2, star_c,
                   va='center', ha=ha, fontsize=11,
                   color='#1A2F47', weight='bold')

    # Naslov + oznake
    ax.set_xlabel(coef_label, fontsize=11)
    ax.set_title(
        f"{title}\n* p_fdr<0.05   ** p_fdr<0.01   *** p_fdr<0.001",
        fontsize=12,
    )

    # Legenda
    ax.legend(loc='lower right', frameon=True, framealpha=0.92)

    # Grid + cleanup
    ax.grid(axis='x', linestyle='--', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Shranjeno: {output_path}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    stats_dir = Path(STATS_DIR)

    print("=" * 70)
    print("Spearman correlations plot")
    print("=" * 70)
    df_spear_edss = load_csv_safe(stats_dir / 'spearman_edss.csv',    'r')
    df_spear_cog  = load_csv_safe(stats_dir / 'spearman_cogeval.csv', 'r')

    # Rename 'r' to coef_col for unified processing
    df_spear_edss = df_spear_edss.rename(columns={'r': 'coef'})
    df_spear_cog  = df_spear_cog.rename(columns={'r': 'coef'})

    df_plot_spear = build_plot_data(df_spear_edss, df_spear_cog, 'coef', TOP_N)

    output_spear = stats_dir / 'plot_spearman_top25.png'
    make_single_plot(
        df_plot_spear,
        coef_label='Spearmanov korelacijski koeficient (r)',
        title=f'Najpomembnejših {len(df_plot_spear)} značilnic: Spearmanove korelacije s kliničnimi ocenami',
        output_path=output_spear,
    )

    print()
    print("=" * 70)
    print("Regression coefficients plot")
    print("=" * 70)

    # Pri regresiji je stolpec lahko 'coef' ali 'beta'
    df_reg_edss_raw = pd.read_csv(stats_dir / 'regression_edss.csv')
    df_reg_cog_raw  = pd.read_csv(stats_dir / 'regression_cogeval.csv')

    # Najdi stolpec s coefficient-om
    coef_col_reg = None
    for candidate in ['coef', 'beta', 'coefficient', 'weight']:
        if candidate in df_reg_edss_raw.columns:
            coef_col_reg = candidate
            break

    if coef_col_reg is None:
        print(f"OPOZORILO: Ne najdem coefficient stolpca v regression_edss.csv")
        print(f"  Stolpci: {list(df_reg_edss_raw.columns)}")
        print(f"  Predpostavljam, da je drugi stolpec coefficient...")
        coef_col_reg = df_reg_edss_raw.columns[1]
        print(f"  Uporabil: {coef_col_reg}")

    df_reg_edss = load_csv_safe(stats_dir / 'regression_edss.csv',    coef_col_reg)
    df_reg_cog  = load_csv_safe(stats_dir / 'regression_cogeval.csv', coef_col_reg)

    df_reg_edss = df_reg_edss.rename(columns={coef_col_reg: 'coef'})
    df_reg_cog  = df_reg_cog.rename(columns={coef_col_reg: 'coef'})

    df_plot_reg = build_plot_data(df_reg_edss, df_reg_cog, 'coef', TOP_N)

    output_reg = stats_dir / 'plot_regression_top25.png'
    make_single_plot(
        df_plot_reg,
        coef_label='Regresijski koeficient',
        title=f'Najpomembnejših {len(df_plot_reg)} značilnic: regresijski koeficienti',
        output_path=output_reg,
    )

    print()
    print("=" * 70)
    print("KONCANO")
    print("=" * 70)
    print(f"  Spearman:    {output_spear}")
    print(f"  Regression:  {output_reg}")


if __name__ == '__main__':
    main()