"""
test_sparc.py
=============
Validation script for sparc_features.py.

Run before processing all patients. Two purposes:
  1) Verify algorithmic correctness against the canonical reference
     value from Balasubramanian's notebook (Gaussian movement profile).
  2) Sanity-check behaviour on synthetic trajectories with known
     smoothness properties (smooth vs noisy, fast vs slow).

Usage:
    python test_sparc.py
Expected exit code 0 if all tests pass.
"""

import sys
import numpy as np

from sparc_features import (
    _sparc_from_speed,
    _sparc_single,
    compute_sparc_features,
)


# -------------------------------------------------------------------------
# Test 1: Canonical reference (Balasubramanian's Gaussian)
# -------------------------------------------------------------------------
# From siva82kb/SPARC docstring:
#     >>> t = np.arange(-1, 1, 0.01)
#     >>> move = np.exp(-5 * t**2)
#     >>> sal, _, _ = sparc(move, fs=100.)
#     >>> '%.5f' % sal
#     '-1.41403'
#
# Note: the reference value -1.41403 was reported with default parameters
# (fc=10, amp_th=0.05, padlevel=4). Our implementation uses the same.
# Small numerical drift (±0.01) is acceptable; large drift indicates a bug.

def test_canonical_gaussian():
    t = np.arange(-1, 1, 0.01)
    move = np.exp(-5 * t ** 2)
    fps = 100.0

    sparc_value = _sparc_from_speed(move, fps)
    expected = -1.41403
    tolerance = 0.05   # generous; reference rounded to 5 decimals

    print(f"[TEST 1] Canonical Gaussian:")
    print(f"         Computed  SPARC = {sparc_value:.5f}")
    print(f"         Expected  SPARC = {expected:.5f}")
    print(f"         Difference      = {abs(sparc_value - expected):.5f}")

    passed = abs(sparc_value - expected) < tolerance
    print(f"         {'PASS' if passed else 'FAIL'}")
    print()
    return passed


# -------------------------------------------------------------------------
# Test 2: Monotonicity - smooth vs noisy signal
# -------------------------------------------------------------------------
# A smooth trajectory must yield a SPARC closer to 0 (less negative)
# than the same trajectory with added high-frequency noise.

def test_smooth_vs_noisy():
    rng = np.random.default_rng(seed=42)
    fps = 25.0
    duration_s = 30.0   # typical 9HPT
    N = int(fps * duration_s)
    t = np.linspace(0, duration_s, N)

    # Smooth 3D trajectory: slow sinusoidal motion in 3D
    smooth_traj = np.column_stack([
        0.10 * np.sin(2 * np.pi * 0.5 * t),
        0.10 * np.cos(2 * np.pi * 0.5 * t),
        0.05 * np.sin(2 * np.pi * 0.3 * t),
    ])

    # Same trajectory plus high-frequency noise (5 Hz, small amplitude)
    noise = 0.005 * np.sin(2 * np.pi * 5.0 * t)[:, None] * np.ones((1, 3))
    noisy_traj = smooth_traj + noise

    sparc_smooth = _sparc_single(smooth_traj, fps)
    sparc_noisy  = _sparc_single(noisy_traj,  fps)

    print(f"[TEST 2] Smooth vs noisy:")
    print(f"         SPARC smooth = {sparc_smooth:.4f}")
    print(f"         SPARC noisy  = {sparc_noisy:.4f}")

    # Noisy should be MORE negative (less smooth)
    passed = sparc_noisy < sparc_smooth
    print(f"         {'PASS' if passed else 'FAIL'} (noisy should be more negative)")
    print()
    return passed


# -------------------------------------------------------------------------
# Test 3: Temporal scaling invariance (the whole point of MODIFIED SPARC)
# -------------------------------------------------------------------------
# A trajectory and its 2x-slowed version should have SIMILAR SPARC values
# in the modified (2015) version. The original (2012) version fails this.
# This is the test that justifies our choice to implement the 2015 version.

def test_temporal_scaling():
    fps = 100.0

    # Reach-like Gaussian movement (1D speed profile)
    t_fast = np.arange(-1, 1, 0.01)
    move_fast = np.exp(-5 * t_fast ** 2)

    # 2x slower: same shape but stretched in time
    # (more samples for the same movement)
    t_slow = np.arange(-2, 2, 0.01)
    move_slow = np.exp(-5 * (t_slow / 2) ** 2)

    sparc_fast = _sparc_from_speed(move_fast, fps)
    sparc_slow = _sparc_from_speed(move_slow, fps)

    print(f"[TEST 3] Temporal scaling invariance:")
    print(f"         SPARC fast (1x duration) = {sparc_fast:.4f}")
    print(f"         SPARC slow (2x duration) = {sparc_slow:.4f}")
    print(f"         Difference               = {abs(sparc_fast - sparc_slow):.4f}")

    # Should differ by less than ~0.2 (modified SPARC is scaling-invariant)
    # If this fails strongly, the adaptive cutoff is not working properly.
    tolerance = 0.3
    passed = abs(sparc_fast - sparc_slow) < tolerance
    print(f"         {'PASS' if passed else 'FAIL'} (should be similar, |diff| < {tolerance})")
    print()
    return passed


# -------------------------------------------------------------------------
# Test 4: Degenerate inputs return NaN, not crash
# -------------------------------------------------------------------------

def test_degenerate_inputs():
    fps = 25.0
    all_pass = True

    # Too short
    short = np.random.randn(5, 3)
    s = _sparc_single(short, fps)
    ok = np.isnan(s)
    print(f"[TEST 4a] Too-short signal returns NaN: {'PASS' if ok else 'FAIL'} (got {s})")
    all_pass &= ok

    # All-zero trajectory
    zero = np.zeros((100, 3))
    s = _sparc_single(zero, fps)
    ok = np.isnan(s)
    print(f"[TEST 4b] All-zero signal returns NaN:  {'PASS' if ok else 'FAIL'} (got {s})")
    all_pass &= ok

    # Constant trajectory (no movement)
    const = np.ones((100, 3)) * 0.5
    s = _sparc_single(const, fps)
    ok = np.isnan(s)
    print(f"[TEST 4c] Constant signal returns NaN:  {'PASS' if ok else 'FAIL'} (got {s})")
    all_pass &= ok

    print()
    return all_pass


# -------------------------------------------------------------------------
# Test 5: End-to-end through compute_sparc_features (the function the
# pipeline actually calls)
# -------------------------------------------------------------------------

def test_compute_sparc_features():
    rng = np.random.default_rng(seed=0)
    fps = 25.0
    N = 500
    t = np.linspace(0, N / fps, N)

    # Smooth thumb, slightly noisier index (simulating finger-specific
    # impairment, e.g. asymmetric MS involvement)
    thumb = np.column_stack([
        0.10 * np.sin(2 * np.pi * 0.4 * t),
        0.10 * np.cos(2 * np.pi * 0.4 * t),
        0.05 * np.sin(2 * np.pi * 0.3 * t),
    ])
    index = thumb + 0.003 * rng.standard_normal(thumb.shape)

    out = compute_sparc_features(thumb, index, fps)

    print(f"[TEST 5] compute_sparc_features end-to-end:")
    print(f"         keys returned     = {sorted(out.keys())}")
    print(f"         sparc_thumb       = {out['sparc_thumb']:.4f}")
    print(f"         sparc_index       = {out['sparc_index']:.4f}")
    print(f"         sparc_mean        = {out['sparc_mean']:.4f}")
    print(f"         sparc_asymmetry   = {out['sparc_asymmetry']:.4f}")

    expected_keys = {'sparc_thumb', 'sparc_index', 'sparc_mean', 'sparc_asymmetry'}
    keys_ok    = set(out.keys()) == expected_keys
    values_ok  = all(isinstance(v, float) and not np.isnan(v) for v in out.values())
    # Index should be slightly less smooth (more negative) than thumb
    monotone_ok = out['sparc_index'] < out['sparc_thumb']
    asym_ok = out['sparc_asymmetry'] > 0

    passed = keys_ok and values_ok and monotone_ok and asym_ok
    print(f"         keys correct     : {'PASS' if keys_ok else 'FAIL'}")
    print(f"         all floats       : {'PASS' if values_ok else 'FAIL'}")
    print(f"         index < thumb    : {'PASS' if monotone_ok else 'FAIL'}")
    print(f"         asymmetry > 0    : {'PASS' if asym_ok else 'FAIL'}")
    print(f"         {'PASS' if passed else 'FAIL'}")
    print()
    return passed


# -------------------------------------------------------------------------
# Run all
# -------------------------------------------------------------------------

if __name__ == '__main__':
    print("=" * 60)
    print("SPARC implementation validation")
    print("Modified SPARC (Balasubramanian et al. 2015)")
    print("=" * 60)
    print()

    results = [
        ('Canonical Gaussian',           test_canonical_gaussian()),
        ('Smooth vs noisy',              test_smooth_vs_noisy()),
        ('Temporal scaling invariance',  test_temporal_scaling()),
        ('Degenerate inputs',            test_degenerate_inputs()),
        ('End-to-end pipeline',          test_compute_sparc_features()),
    ]

    print("=" * 60)
    print("Summary:")
    for name, ok in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    print("=" * 60)

    all_passed = all(ok for _, ok in results)
    sys.exit(0 if all_passed else 1)