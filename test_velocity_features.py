"""
test_velocity_features.py
=========================
Validacija nove velocity_features.py (J1 surov jerk + H2 Hogan-Sternad NJN).

Trije ključni testi:
  1) Duration invariance H2: gib in 2x počasnejši gib morata vrniti isto vrednost
  2) J1 ujemanje s pričakovanjem: J1 mora upadati pri počasnejšem gibu
  3) Razlaga obnašanja pri 9HPT-podobnih sintetičnih signalih
"""

import numpy as np


# Mock kinematics_base za testiranje brez tvojega paketa
class MockBase:
    FPS = 25.0

    @staticmethod
    def compute_derivatives(points, fps):
        dt = 1.0 / fps
        velocity = np.gradient(points, dt, axis=0)
        accel    = np.gradient(velocity, dt, axis=0)
        jerk     = np.gradient(accel, dt, axis=0)
        return {
            'velocity':     velocity,
            'velocity_mag': np.linalg.norm(velocity, axis=1),
            'accel_mag':    np.linalg.norm(accel, axis=1),
            'jerk_mag':     np.linalg.norm(jerk, axis=1),
        }


import sys
sys.modules['kinematics_base'] = MockBase
sys.modules['kinematics_base'].FPS = MockBase.FPS
sys.modules['kinematics_base'].compute_derivatives = MockBase.compute_derivatives

from velocity_features import (
    h1_speed_cv,
    j1_mean_jerk,
    h2_normalised_jerk,
    compute_velocity_features,
)


# ============================================================================
# TEST 1: Duration invariance H2 — najpomembnejši test
# ============================================================================
print("=" * 70)
print("TEST 1: Duration invariance (Hogan-Sternad NJN mora biti invariantna)")
print("=" * 70)

fps = 25.0

# Minimum-jerk reach pri T=1s
def make_min_jerk_reach(T, fps, amplitude=0.10):
    N = int(T * fps)
    t = np.linspace(0, T, N)
    tau = t / T
    x = amplitude * (10 * tau**3 - 15 * tau**4 + 6 * tau**5)
    return np.column_stack([x, np.zeros(N), np.zeros(N)])


traj1 = make_min_jerk_reach(T=1.0, fps=fps)
traj2 = make_min_jerk_reach(T=2.0, fps=fps)
traj3 = make_min_jerk_reach(T=3.0, fps=fps)

h2_1 = h2_normalised_jerk(traj1, fps)
h2_2 = h2_normalised_jerk(traj2, fps)
h2_3 = h2_normalised_jerk(traj3, fps)

print(f"  Min-jerk reach, T=1s:  H2 = {h2_1:.4f}")
print(f"  Min-jerk reach, T=2s:  H2 = {h2_2:.4f}")
print(f"  Min-jerk reach, T=3s:  H2 = {h2_3:.4f}")
print()
print(f"  Standardni odklon:    {np.std([h2_1, h2_2, h2_3]):.6f}")
print(f"  Pri stari formuli bi bil ta odklon ~5-10")

passed_invariance = np.std([h2_1, h2_2, h2_3]) < 0.5
print(f"  {'PASS' if passed_invariance else 'FAIL'} (H2 res ne kaže odvisnosti od trajanja)")
print()


# ============================================================================
# TEST 2: J1 (surov jerk) MORA padati s trajanjem
# ============================================================================
print("=" * 70)
print("TEST 2: J1 (surov jerk) mora padati s trajanjem (kot v Zajc et al.)")
print("=" * 70)

j1_1 = j1_mean_jerk(traj1, fps)
j1_2 = j1_mean_jerk(traj2, fps)
j1_3 = j1_mean_jerk(traj3, fps)

print(f"  Min-jerk reach, T=1s:  J1 = {j1_1:.4f} m/s³")
print(f"  Min-jerk reach, T=2s:  J1 = {j1_2:.4f} m/s³")
print(f"  Min-jerk reach, T=3s:  J1 = {j1_3:.4f} m/s³")
print()
print(f"  J1 razmerje T=2s/T=1s: {j1_2/j1_1:.4f}  (teoretsko ~1/8 = 0.125)")
print(f"  J1 razmerje T=3s/T=1s: {j1_3/j1_1:.4f}  (teoretsko ~1/27 = 0.037)")

passed_j1 = j1_2 < j1_1 and j1_3 < j1_2
print(f"  {'PASS' if passed_j1 else 'FAIL'} (J1 mora monotono padati)")
print()


# ============================================================================
# TEST 3: 9HPT-podobne trajektorije
# ============================================================================
print("=" * 70)
print("TEST 3: 9HPT-podobne trajektorije z različnim trajanjem")
print("=" * 70)

def make_9hpt_like(T, fps, n_cycles=9, amplitude=0.10):
    """Cikličen 9HPT-podoben signal z n_cycles ciklusi v T sekundah."""
    N = int(T * fps)
    t = np.linspace(0, T, N)
    freq = n_cycles / T  # tako da je natanko n_cycles ciklov v T sekundah
    return np.column_stack([
        amplitude * np.sin(2 * np.pi * freq * t),
        amplitude * np.cos(2 * np.pi * freq * t),
        np.zeros(N),
    ])


# Zdrav (15s)
traj_h = make_9hpt_like(T=15.0, fps=fps)
# Srednje prizadet (25s)
traj_m = make_9hpt_like(T=25.0, fps=fps)
# Hudo prizadet (45s)
traj_s = make_9hpt_like(T=45.0, fps=fps)

print(f"  Zdrav     (T=15s, EDSS 0):")
print(f"    J1 = {j1_mean_jerk(traj_h, fps):.4f} m/s³")
print(f"    H2 = {h2_normalised_jerk(traj_h, fps):.4f}")
print()
print(f"  Srednje   (T=25s, EDSS 2):")
print(f"    J1 = {j1_mean_jerk(traj_m, fps):.4f} m/s³")
print(f"    H2 = {h2_normalised_jerk(traj_m, fps):.4f}")
print()
print(f"  Hudo      (T=45s, EDSS 4+):")
print(f"    J1 = {j1_mean_jerk(traj_s, fps):.4f} m/s³")
print(f"    H2 = {h2_normalised_jerk(traj_s, fps):.4f}")
print()
print("  INTERPRETACIJA:")
print("    Pri sintetičnih GLADKIH signalih:")
print("      J1 dramatično pada z višjim EDSS  ← kot Zajc et al.")
print("      H2 ostane približno enak          ← duration-invariant")
print()
print("    Pri TVOJIH realnih podatkih:")
print("      J1 najverjetneje pade z EDSS      (preveri po popravku)")
print("      H2 morda raste z EDSS (+1.06)     ← signal pravega")
print("                                          povečanja sunkovitosti")
print("                                          (tremor, ataksija) pri MS")
print()


# ============================================================================
# TEST 4: Aggregate function vrne pravilne ključe
# ============================================================================
print("=" * 70)
print("TEST 4: compute_velocity_features vrne pričakovane ključe")
print("=" * 70)

result = compute_velocity_features(traj_h, fps)
expected_keys = {'H1_speed_cv', 'J1_mean_jerk', 'H2_normalised_jerk'}
actual_keys = set(result.keys())

print(f"  Pričakovani ključi: {sorted(expected_keys)}")
print(f"  Vrnjeni ključi:    {sorted(actual_keys)}")
print(f"  Vrednosti:")
for k, v in result.items():
    print(f"    {k:25s} = {v:.4f}")

passed_keys = actual_keys == expected_keys
print(f"  {'PASS' if passed_keys else 'FAIL'}")
print()


# ============================================================================
# Povzetek
# ============================================================================
print("=" * 70)
print("POVZETEK")
print("=" * 70)
print(f"  TEST 1 (H2 duration invariance):  {'PASS' if passed_invariance else 'FAIL'}")
print(f"  TEST 2 (J1 padanje s časom):      {'PASS' if passed_j1 else 'FAIL'}")
print(f"  TEST 4 (output keys):             {'PASS' if passed_keys else 'FAIL'}")
print()
all_pass = passed_invariance and passed_j1 and passed_keys
print(f"  {'VSI TESTI PRESLI' if all_pass else 'NEKAJ TESTOV NI PRESLO'}")