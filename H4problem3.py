
import numpy as np
from itertools import product

# units: reciprocal vectors and wave vectors in 2 pi / a, energies in eV, form factors in Ry

RY = 13.605693122994                 # eV
HBAR2_2M = 3.80998211615486          # eV Angstrom^2

# Cohen-Bergstresser GaAs (Ry), keyed by shell |G|^2

A_GAAS = 5.64
VS_GAAS = {3: -0.23, 8: 0.01, 11: 0.06}
VA_GAAS = {3: 0.07, 4: 0.05, 11: 0.01}
CUTOFF = 21

GAMMA = np.array([0.0, 0.0, 0.0])
X = np.array([1.0, 0.0, 0.0])
L = np.array([0.5, 0.5, 0.5])

TAU = np.array([1, 1, 1]) / 8        # tau in units of a; site 1 at -tau, site 2 at +tau

# fcc reciprocal lattice: all-even or all-odd integer triples

NMAX = 7
G_ALL = np.array([g for g in product(range(-NMAX, NMAX + 1), repeat=3)
                  if len({x % 2 for x in g}) == 1])


def phase(G):
    """q.tau for q = (2 pi / a) G: (2 pi)(G . (1,1,1)/8) = (pi/4)(h + k + l)"""
    return 2 * np.pi * np.asarray(G) @ TAU


def form_factor_arrays(VS, VA, V0=0.0, qmax=400):
    """lookup tables indexed by integer |G|^2, in eV; V0 = V^S(0) is the common diagonal offset (eV)"""
    vs, va = np.zeros(qmax), np.zeros(qmax)
    for q2, v in VS.items():
        vs[q2] = v * RY
    for q2, v in VA.items():
        va[q2] = v * RY
    vs[0] = V0
    return vs, va


def basis(kappa, cutoff):
    kappa = np.asarray(kappa, dtype=float)
    return G_ALL[np.sum((G_ALL + kappa) ** 2, axis=1) <= cutoff + 1e-9]


def H_epm(kappa, a, vs, va, cutoff=CUTOFF):
    """plane-wave Hamiltonian, basis {|k + G>: |G + kappa|^2 <= cutoff}, eV
       H_GG' = (hbar^2/2m)(2pi/a)^2 |kappa + G|^2 delta_GG' + V^S cos(dG.tau) + i V^A sin(dG.tau), dG = G - G'"""
    gs = basis(kappa, cutoff)
    dG = gs[:, None, :] - gs[None, :, :]
    q2 = np.sum(dG**2, axis=-1)
    ph = phase(dG)
    H = vs[q2] * np.cos(ph) + 1j * va[q2] * np.sin(ph)
    H[np.diag_indices_from(H)] += HBAR2_2M * (2 * np.pi / a) ** 2 * np.sum((gs + kappa) ** 2, axis=1)
    return H


def hermiticity_dev(H):
    return np.max(np.abs(H - H.conj().T))


if __name__ == "__main__":
    print("units: G and kappa in 2pi/a; tau = (a/8)(1,1,1), site 1 at -tau, site 2 at +tau")
    print(f"1 Ry = {RY} eV, hbar^2/2m = {HBAR2_2M} eV A^2; plane-wave basis |G + kappa|^2 <= {CUTOFF}")

    # numerical check of V(q) = v1 e^{+iq.tau} + v2 e^{-iq.tau} = V^S cos + i V^A sin (task a)

    rng = np.random.default_rng(0)
    v1, v2 = rng.normal(size=(2, 50))
    Gs = G_ALL[rng.choice(len(G_ALL), 50)]
    lhs = v1 * np.exp(1j * phase(Gs)) + v2 * np.exp(-1j * phase(Gs))
    rhs = (v1 + v2) * np.cos(phase(Gs)) + 1j * (v1 - v2) * np.sin(phase(Gs))
    print(f"\nTask (a): 50 random (v1, v2, G): max|sum_j v_j e^(-iq.r_j) - [V^S cos + i V^A sin]| = "
          f"{np.max(np.abs(lhs - rhs)):.3e}")

    # representatives and shell-by-shell extinction (task b)

    print(f"\nTask (b): {'G':>10} {'q^2':>5} {'q.tau/pi':>9} {'cos(q.tau)':>12} {'sin(q.tau)':>12}")
    for G in [(1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1)]:
        p = phase(G)
        print(f"          {str(G):>10} {np.sum(np.square(G)):>5d} {p / np.pi:>9.4f} {np.cos(p):>12.8f} {np.sin(p):>12.8f}")

    q2_all = np.sum(G_ALL**2, axis=1)
    print(f"\n{'shell q^2':>10} {'# vectors':>10} {'max|cos|':>10} {'max|sin|':>10}  survives in")
    for q2 in sorted(set(q2_all[q2_all <= 24])):
        sel = G_ALL[q2_all == q2]
        c, s = np.abs(np.cos(phase(sel))), np.abs(np.sin(phase(sel)))
        tag = ("V^S" if c.max() > 1e-12 else "") + (" and V^A" if s.max() > 1e-12 and c.max() > 1e-12 else
                                                     ("V^A" if s.max() > 1e-12 else ""))
        print(f"{q2:>10d} {len(sel):>10d} {c.max():>10.2e} {s.max():>10.2e}  {tag}")
    s4 = G_ALL[q2_all == 4]
    s8 = G_ALL[q2_all == 8]
    print(f"shell 4 ({len(s4)} vectors): max|cos(q.tau)| = {np.max(np.abs(np.cos(phase(s4)))):.3e}  -> V^S term extinct")
    print(f"shell 8 ({len(s8)} vectors): max|sin(q.tau)| = {np.max(np.abs(np.sin(phase(s8)))):.3e}  -> V^A term extinct")

    # matrix elements, Hermiticity, species exchange (task c)

    vs, va = form_factor_arrays(VS_GAAS, VA_GAAS)
    vs_sw, va_sw = form_factor_arrays(VS_GAAS, {k: -v for k, v in VA_GAAS.items()})
    k_test = np.array([0.31, -0.17, 0.62])
    gs = basis(k_test, CUTOFF)
    H = H_epm(k_test, A_GAAS, vs, va)
    H_sw = H_epm(k_test, A_GAAS, vs_sw, va_sw)
    print(f"\nTask (c): GaAs at kappa = {k_test}, basis size {len(gs)}")
    i0 = int(np.argmin(np.sum(gs**2, axis=1)))
    print(f"  diagonal H[G=0,G=0] = (hbar^2/2m)(2pi/a)^2|kappa|^2 = {H[i0, i0].real:.8f} eV "
          f"(formula {HBAR2_2M * (2 * np.pi / A_GAAS) ** 2 * np.sum(k_test**2):.8f})")
    for G in [(1, 1, 1), (-1, -1, -1), (2, 0, 0), (2, 2, 0)]:
        j = int(np.where((gs == G).all(axis=1))[0][0])
        expect = vs[np.sum(np.square(G))] * np.cos(phase(G)) + 1j * va[np.sum(np.square(G))] * np.sin(phase(G))
        print(f"  H[G=0, G'={str(G):>12}] = {H[i0, j]:.6f} eV  (V(-G') = {np.conj(expect):.6f})")
    print(f"  max|H - H^dag| = {hermiticity_dev(H):.3e}")
    print(f"  species exchange (V^A -> -V^A): max|H_swap - conj(H)| = {np.max(np.abs(H_sw - H.conj())):.3e}, "
          f"max|eig(H_swap) - eig(H)| = {np.max(np.abs(np.linalg.eigvalsh(H_sw) - np.linalg.eigvalsh(H))):.3e} eV")

    # +2 eV common diagonal offset at Gamma, X, L, random point, both V^A signs (task d)

    k_rand = np.round(rng.uniform(-1, 1, 3), 6)
    points = [("Gamma", GAMMA), ("X", X), ("L", L), ("random", k_rand)]
    tol = 1e-10
    print(f"\nTask (d): GaAs, offset V^S(0) = 0 -> +2 eV, random kappa = {k_rand}; tolerance {tol:.0e} eV")
    print(f"{'V^A sign':>9} {'point':>7} {'N_pw':>5} {'max|H-H^dag|':>13} {'max|dE - 2|':>12} "
          f"{'max|d(gap)|':>12} {'E5-E4 (eV)':>11} {'E2-E1 (eV)':>11}")
    worst, spectra = 0.0, {}
    for sign in (+1, -1):
        va_s = {k: sign * v for k, v in VA_GAAS.items()}
        vs0, va0 = form_factor_arrays(VS_GAAS, va_s, V0=0.0)
        vs2, va2 = form_factor_arrays(VS_GAAS, va_s, V0=2.0)
        for name, k in points:
            H0 = H_epm(k, A_GAAS, vs0, va0)
            E0 = np.linalg.eigvalsh(H0)
            E2 = np.linalg.eigvalsh(H_epm(k, A_GAAS, vs2, va2))
            shift_err = np.max(np.abs(E2 - E0 - 2.0))
            gap_err = np.max(np.abs(np.diff(E2) - np.diff(E0)))
            worst = max(worst, shift_err, gap_err)
            spectra[(sign, name)] = E0
            print(f"{'+' if sign > 0 else '-':>9} {name:>7} {len(E0):>5d} {hermiticity_dev(H0):>13.2e} "
                  f"{shift_err:>12.2e} {gap_err:>12.2e} {E0[4] - E0[3]:>11.6f} {E0[1] - E0[0]:>11.6f}")
    print(f"  worst deviation over all points and both signs = {worst:.2e} eV  "
          f"({'PASS' if worst < tol else 'FAIL'} at {tol:.0e} eV)")
    sign_diff = max(np.max(np.abs(spectra[(1, n)] - spectra[(-1, n)])) for n, _ in points)
    print(f"  +V^A vs -V^A: max|eig difference| over the four points = {sign_diff:.2e} eV")
