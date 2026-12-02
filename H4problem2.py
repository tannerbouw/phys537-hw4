
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# GaAs Harrison parameters (Angstrom, eV); site A = Ga, site B = As

a = 5.65
d = np.sqrt(3) * a / 4
hbar2_over_m = 7.619964
ETA = {"ss_sigma": -1.40, "sp_sigma": 1.84, "pp_sigma": 3.24, "pp_pi": -0.81}
V = {key: eta * hbar2_over_m / d**2 for key, eta in ETA.items()}
Vss, Vsp, Vpps, Vppp = V["ss_sigma"], V["sp_sigma"], V["pp_sigma"], V["pp_pi"]

eps_s_Ga, eps_p_Ga = -11.55, -5.67
eps_s_As, eps_p_As = -18.92, -8.98
lam_Ga, lam_As = 0.058, 0.140

# measured values, for comparison only (eV)

GAP_EXP_0K, GAP_EXP_300K, DSO_EXP = 1.519, 1.424, 0.341

ORBS = ["Ga s", "Ga px", "Ga py", "Ga pz", "As s", "As px", "As py", "As pz"]
GA_IDX = [0, 1, 2, 3, 8, 9, 10, 11]          # Ga orbitals, both spins, in the 16-state basis

DELTAS = (a / 4) * np.array([[1, 1, 1],
                             [1, -1, -1],
                             [-1, 1, -1],
                             [-1, -1, 1]], dtype=float)
UNITS = DELTAS / np.linalg.norm(DELTAS, axis=1)[:, None]

h_Ga = np.diag([eps_s_Ga, eps_p_Ga, eps_p_Ga, eps_p_Ga])
h_As = np.diag([eps_s_As, eps_p_As, eps_p_As, eps_p_As])

# dimensionless L matrices in (px, py, pz) and Pauli matrices

LX = np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]])
LY = np.array([[0, 0, 1j], [0, 0, 0], [-1j, 0, 0]])
LZ = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]])
SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
L_VEC, S_VEC = [LX, LY, LZ], [SX, SY, SZ]

# ensure plots will have 600-DPI

def save_png_600dpi(fig, path):
    fig.savefig(path, dpi=600)
    with Image.open(path) as im:
        dpi_tag = im.info.get("dpi", (None, None))
    print(f"  -> saved {path}  (verified embedded DPI metadata: {dpi_tag})")


def t_bond(u):
    """4x4 A->B two-center block; rows = Ga (s, px, py, pz), cols = As (s, px, py, pz)"""
    t = np.zeros((4, 4))
    t[0, 0] = Vss
    t[0, 1:] = Vsp * u
    t[1:, 0] = -Vsp * u
    t[1:, 1:] = Vppp * np.eye(3) + (Vpps - Vppp) * np.outer(u, u)
    return t


T_BONDS = np.array([t_bond(u) for u in UNITS])


def H8(kappa, h_A=h_Ga, h_B=h_As):
    """8x8 spinless Bloch Hamiltonian, basis {Ga: s, px, py, pz; As: s, px, py, pz}, k = (2 pi/a) kappa"""
    phases = np.exp(1j * (2 * np.pi / a) * DELTAS @ np.asarray(kappa, dtype=float))
    T = np.einsum("q,qij->ij", phases, T_BONDS)
    return np.block([[h_A, T], [T.conj().T, h_B]])


def LS_shell():
    """6x6 L.sigma for one p shell, basis (px, py, pz up; px, py, pz down)"""
    return sum(np.kron(s, l) for s, l in zip(S_VEC, L_VEC))


def H_SO(lA=lam_Ga, lB=lam_As):
    """16x16 lambda_Ga L_Ga.sigma + lambda_As L_As.sigma, basis (8 orbitals up; 8 orbitals down)"""
    H = np.zeros((16, 16), dtype=complex)
    for s, l in zip(S_VEC, L_VEC):
        L8 = np.zeros((8, 8), dtype=complex)
        L8[1:4, 1:4] = lA * l
        L8[5:8, 5:8] = lB * l
        H += np.kron(s, L8)
    return H


def H16(kappa, soc=True, h_A=h_Ga, h_B=h_As, lA=lam_Ga, lB=lam_As):
    """16x16 spinful Hamiltonian kron(I2, H8) + H_SO, basis (8 orbitals up; 8 orbitals down)"""
    H = np.kron(np.eye(2), H8(kappa, h_A, h_B))
    return H + H_SO(lA, lB) if soc else H


def hermiticity_dev(H):
    return np.max(np.abs(H - H.conj().T))


def two_site(e1, e2, v):
    """eigenvalues of [[e1, v], [v, e2]]: bonding, antibonding"""
    r = np.sqrt(((e1 - e2) / 2) ** 2 + v**2)
    return (e1 + e2) / 2 - r, (e1 + e2) / 2 + r


def ga_weight_bonding(e_Ga, e_As, v):
    """Ga probability in the bonding eigenvector of [[e_Ga, v], [v, e_As]]"""
    E_b = two_site(e_Ga, e_As, v)[0]
    vec = np.array([v, E_b - e_Ga])
    return vec[0] ** 2 / np.sum(vec**2)


def degenerate_groups(E, tol=1e-8):
    groups, start = [], 0
    for i in range(1, len(E) + 1):
        if i == len(E) or E[i] - E[i - 1] > tol:
            groups.append((np.mean(E[start:i]), i - start))
            start = i
    return groups


if __name__ == "__main__":
    print(f"a = {a} Angstrom, d = sqrt3 a/4 = {d:.6f} Angstrom, hbar^2/(m d^2) = {hbar2_over_m / d**2:.6f} eV")
    print("spinless basis: {Ga: s, px, py, pz; As: s, px, py, pz}  (site A = Ga, site B = As)")
    print("spinful basis : (those 8 orbitals with spin up; the same 8 with spin down)")
    print("energy reference: Harrison free-atom term values (no shift applied)")
    print(f"{'':>10} {'eta':>8} {'V (eV)':>12}")
    for key in ETA:
        print(f"{key:>10} {ETA[key]:>8.2f} {V[key]:>12.6f}")

    # spinless Gamma: one s two-site block, three identical p two-site blocks (task a)

    T0 = H8([0, 0, 0])[:4, 4:]
    print("\nTask (a): T(Gamma), rows = Ga (s,px,py,pz), cols = As (s,px,py,pz)")
    print(np.array2string(T0.real, precision=6, suppress_small=True))
    Vs_G = 4 * Vss
    Vp_G = (4 / 3) * (Vpps + 2 * Vppp)
    print(f"s block: [[{eps_s_Ga}, 4Vss], [4Vss, {eps_s_As}]], 4Vss = {Vs_G:.6f} eV")
    print(f"p block (x3): [[{eps_p_Ga}, P], [P, {eps_p_As}]], P = (4/3)(Vpps + 2Vppp) = {Vp_G:.6f} eV")
    s_b, s_a = two_site(eps_s_Ga, eps_s_As, Vs_G)
    p_b, p_a = two_site(eps_p_Ga, eps_p_As, Vp_G)
    E_ana8 = np.sort([s_b, s_a] + [p_b] * 3 + [p_a] * 3)
    E_num8 = np.sort(np.linalg.eigvalsh(H8([0, 0, 0])))
    print(f"{'':>10} " + " ".join(f"{'E' + str(n + 1):>10}" for n in range(8)))
    print(f"{'eigvalsh':>10} " + " ".join(f"{e:>10.6f}" for e in E_num8))
    print(f"{'analytic':>10} " + " ".join(f"{e:>10.6f}" for e in E_ana8))
    print(f"max|difference| = {np.max(np.abs(E_num8 - E_ana8)):.3e} eV")

    # 16x16 spin Hamiltonian, isolated p shell, j = 3/2 and j = 1/2 blocks (task b)

    comm = max(np.max(np.abs(L_VEC[i] @ L_VEC[j] - L_VEC[j] @ L_VEC[i] - 1j * L_VEC[k]))
               for i, j, k in [(0, 1, 2), (1, 2, 0), (2, 0, 1)])
    L2 = sum(l @ l for l in L_VEC)
    print(f"\nTask (b): max|[L_i, L_j] - i L_k| = {comm:.3e}, L^2 = {np.real(L2[0, 0]):.6f} x I3 "
          f"(dev {np.max(np.abs(L2 - 2 * np.eye(3))):.1e})  -> l = 1")
    print(f"max|H_SO - H_SO^dag| = {hermiticity_dev(H_SO()):.3e}, "
          f"max|H16(Gamma) - H16^dag| = {hermiticity_dev(H16([0, 0, 0])):.3e}")
    for name, lam in [("Ga", lam_Ga), ("As", lam_As)]:
        E_shell = np.linalg.eigvalsh(lam * LS_shell())
        print(f"isolated {name} p shell, eig(lambda L.sigma) = " + ", ".join(f"{e:+.6f}" for e in E_shell)
              + f"   [-2 lambda = {-2 * lam:+.6f} (x2), +lambda = {lam:+.6f} (x4)]")

    # j basis: same L.sigma eigenvectors on both sites -> 2x2 two-site blocks

    e_ls, U_ls = np.linalg.eigh(LS_shell())          # 2 states at -2 (j = 1/2), 4 at +1 (j = 3/2)
    U = np.zeros((16, 16), dtype=complex)
    col = 0
    for spin in (0, 1):                                # s blocks: (Ga s, As s) for each spin
        U[spin * 8 + 0, col] = 1
        U[spin * 8 + 4, col + 1] = 1
        col += 2
    for m in range(6):                                 # p blocks: (Ga |j m>, As |j m>)
        for site_off, c in [(1, col), (5, col + 1)]:
            for idx6 in range(6):
                spin, p = divmod(idx6, 3)
                U[spin * 8 + site_off + p, c] = U_ls[idx6, m]
        col += 2
    Hj = U.conj().T @ H16([0, 0, 0]) @ U
    mask = np.kron(np.eye(8), np.ones((2, 2))).astype(bool)
    print(f"unitarity max|U^dag U - I| = {np.max(np.abs(U.conj().T @ U - np.eye(16))):.3e}; "
          f"largest element outside the eight 2x2 blocks = {np.max(np.abs(Hj[~mask])):.3e} eV")
    block_names = ["s (up)", "s (dn)"] + [f"j=1/2 #{i + 1}" for i in range(2)] + [f"j=3/2 #{i + 1}" for i in range(4)]
    print(f"{'block':>10} {'Hj[Ga,Ga]':>11} {'Hj[As,As]':>11} {'Hj[Ga,As]':>11} {'eig 1':>11} {'eig 2':>11}")
    E_blocks = []
    for b, name in enumerate(block_names):
        blk = Hj[2 * b:2 * b + 2, 2 * b:2 * b + 2]
        E_b = np.linalg.eigvalsh(blk)
        E_blocks += list(E_b)
        print(f"{name:>10} {blk[0, 0].real:>11.6f} {blk[1, 1].real:>11.6f} {blk[0, 1].real:>11.6f} "
              f"{E_b[0]:>11.6f} {E_b[1]:>11.6f}")
    j32 = two_site(eps_p_Ga + lam_Ga, eps_p_As + lam_As, Vp_G)
    j12 = two_site(eps_p_Ga - 2 * lam_Ga, eps_p_As - 2 * lam_As, Vp_G)
    print(f"analytic j=3/2: [[eps_p+lam]] -> {j32[0]:.6f}, {j32[1]:.6f};  "
          f"j=1/2: [[eps_p-2lam]] -> {j12[0]:.6f}, {j12[1]:.6f}")
    E16_G, vec16_G = np.linalg.eigh(H16([0, 0, 0]))
    E_ana16 = np.sort([s_b, s_a] * 2 + list(j12) * 2 + list(j32) * 4)
    print(f"max|eig(H16 Gamma) - sorted block eigenvalues| = {np.max(np.abs(E16_G - np.sort(E_blocks))):.3e} eV, "
          f"vs analytic = {np.max(np.abs(E16_G - E_ana16)):.3e} eV")

    # gaps, split-off, Ga weight of the valence edge (task c)

    E8_G, vec8_G = np.linalg.eigh(H8([0, 0, 0]))
    gap_noSO = E8_G[4] - E8_G[3]
    gap_SO = E16_G[8] - E16_G[7]
    print("\nTask (c): Gamma levels (8 valence electrons -> 4 spatial / 8 spin states occupied)")
    print("  no SOC (spinless, each x2 for spin): " + ", ".join(f"{e:.6f} (x{2 * n})" for e, n in degenerate_groups(E8_G)))
    print("  with SOC                           : " + ", ".join(f"{e:.6f} (x{n})" for e, n in degenerate_groups(E16_G)))
    print(f"  degeneracy check, valence edge E[4..7] spread = {np.ptp(E16_G[4:8]):.2e} eV, "
          f"E[7] - E[3] = {E16_G[7] - E16_G[3]:.6f} eV")
    dso = np.mean(E16_G[4:8]) - np.mean(E16_G[2:4])
    print(f"  direct Gamma gap, no SOC   = {gap_noSO:.6f} eV")
    print(f"  direct Gamma gap, with SOC = {gap_SO:.6f} eV   (change {gap_SO - gap_noSO:+.6f} eV)")
    print(f"  split-off separation Delta_so = E(j=3/2 VB) - E(j=1/2 VB) = {dso:.6f} eV")
    w_SO = np.sum(np.abs(vec16_G[GA_IDX, 4:8]) ** 2, axis=0)
    w_noSO = np.sum(np.abs(vec8_G[:4, 1:4]) ** 2, axis=0)
    print(f"  Ga weight of the 4 valence-edge states (SOC): " + ", ".join(f"{w:.6f}" for w in w_SO)
          + f"; mean = {np.mean(w_SO):.6f}")
    print(f"  analytic, Ga weight of j=3/2 bonding state = {ga_weight_bonding(eps_p_Ga + lam_Ga, eps_p_As + lam_As, Vp_G):.6f}")
    print(f"  no-SOC comparison, Ga weight of the p-bonding triplet = {np.mean(w_noSO):.6f}")
    print(f"  measured GaAs (comparison only): Eg = {GAP_EXP_0K} eV (T -> 0), {GAP_EXP_300K} eV (300 K), "
          f"Delta_so = {DSO_EXP} eV")
    print(f"  model - measured: Eg {gap_SO - GAP_EXP_0K:+.3f} eV (vs 0 K), Delta_so {dso - DSO_EXP:+.3f} eV")

    # Hermiticity and E(k) = E(-k) at ten reproducible random points (task d)

    rng = np.random.default_rng(537)
    k_rand = rng.uniform(-1, 1, size=(10, 3))
    print(f"\nTask (d): ten random kappa (units 2pi/a), numpy default_rng seed 537")
    print(f"{'kappa':>30} {'max|H-H^dag|':>13} {'max|E(k)-E(-k)|':>16} {'min gap E(k)':>13} {'min gap, Ga=As':>15}")
    for k in k_rand:
        Hk = H16(k)
        Ek, Emk = np.linalg.eigvalsh(Hk), np.linalg.eigvalsh(H16(-k))
        E_inv = np.linalg.eigvalsh(H16(k, h_A=h_As, h_B=h_As, lA=lam_As, lB=lam_As))
        print(f"{np.array2string(k, precision=4, floatmode='fixed'):>30} {hermiticity_dev(Hk):>13.2e} "
              f"{np.max(np.abs(Ek - Emk)):>16.2e} {np.min(np.diff(Ek)):>13.6f} {np.min(np.diff(E_inv)):>15.2e}")
    print("  'min gap E(k)' = smallest spacing of adjacent levels at one k in zincblende GaAs;")
    print("  'min gap, Ga=As' = same with both sites As (inversion-symmetric control): Kramers pairs at every k")

    # figure: Gamma-level comparison (atoms, crystal without and with SOC)

    groups_noSO = [(e, 2 * n) for e, n in degenerate_groups(E8_G)]
    groups_SO = degenerate_groups(E16_G)
    atom_Ga = [(eps_s_Ga, 2, "s"), (eps_p_Ga + lam_Ga, 4, "p$_{3/2}$"), (eps_p_Ga - 2 * lam_Ga, 2, "p$_{1/2}$")]
    atom_As = [(eps_s_As, 2, "s"), (eps_p_As + lam_As, 4, "p$_{3/2}$"), (eps_p_As - 2 * lam_As, 2, "p$_{1/2}$")]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 6.5), gridspec_kw={"width_ratios": [1.5, 1]})
    cols = {"Ga atom\n(with SOC)": 0, "GaAs $\\Gamma$\nno SOC": 1, "GaAs $\\Gamma$\nwith SOC": 2, "As atom\n(with SOC)": 3}
    half = 0.32

    def draw(ax, x, levels, color, min_sep, fs=8):
        y_prev = -np.inf
        for e, n, lab in sorted(levels):
            ax.hlines(e, x - half, x + half, color=color, lw=2)
            y_txt = max(e, y_prev + min_sep)
            y_prev = y_txt
            ax.text(x + half + 0.03, y_txt, f"{lab} (x{n})", va="center", fontsize=fs, color=color, clip_on=True)

    def crystal_levels(groups, valence_count):
        out, count = [], 0
        for e, n in groups:
            out.append((e, n, "VB" if count < valence_count else "CB"))
            count += n
        return out

    for ax, ylim, sep in [(ax1, (-25, -2.5), 0.55), (ax2, (-11.1, -3.7), 0.17)]:
        draw(ax, 0, atom_Ga, "tab:green", sep)
        draw(ax, 1, crystal_levels(groups_noSO, 8), "tab:gray", sep)
        draw(ax, 2, crystal_levels(groups_SO, 8), "tab:purple", sep)
        draw(ax, 3, atom_As, "tab:brown", sep)
        ax.set_xticks(list(cols.values()))
        ax.set_xticklabels(list(cols.keys()), fontsize=9)
        ax.set_xlim(-0.5, 3.9)
        ax.set_ylim(*ylim)
        ax.set_ylabel("E (eV, Harrison free-atom reference)")
    ax1.set_title("GaAs $\\Gamma$ levels, 16-state basis (Ga/As s,p) x (up, down)")
    ax2.set_title("Zoom: band edges")
    ax2.annotate("", xy=(2, E16_G[8]), xytext=(2, E16_G[7]),
                 arrowprops=dict(arrowstyle="<->", color="tab:purple"))
    ax2.text(2.05, 0.5 * (E16_G[7] + E16_G[8]), f"$E_g$ = {gap_SO:.3f} eV", ha="left", color="tab:purple", fontsize=9)
    ax2.annotate("", xy=(1, E8_G[4]), xytext=(1, E8_G[3]),
                 arrowprops=dict(arrowstyle="<->", color="tab:gray"))
    ax2.text(0.95, 0.5 * (E8_G[3] + E8_G[4]) - 0.4, f"$E_g$ = {gap_noSO:.3f} eV", ha="right", color="tab:gray", fontsize=9)
    ax2.annotate("", xy=(1.75, E16_G[7]), xytext=(1.75, E16_G[3]),
                 arrowprops=dict(arrowstyle="<->", color="tab:red", lw=0.8))
    ax2.text(1.72, E16_G[3] - 0.05, f"$\\Delta_{{so}}$ = {dso:.3f} eV", ha="right", va="top", color="tab:red", fontsize=8)
    fig.tight_layout()
    save_png_600dpi(fig, "problem2_gamma_levels.png")
