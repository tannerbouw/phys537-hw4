
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# silicon Harrison parameters (Angstrom, eV)

d = 2.35
a = 4 * d / np.sqrt(3)
eps_s, eps_p = -14.79, -7.59
hbar2_over_m = 7.619964                               # eV Angstrom^2
ETA = {"ss_sigma": -1.40, "sp_sigma": 1.84, "pp_sigma": 3.24, "pp_pi": -0.81}
V = {key: eta * hbar2_over_m / d**2 for key, eta in ETA.items()}
Vss, Vsp, Vpps, Vppp = V["ss_sigma"], V["sp_sigma"], V["pp_sigma"], V["pp_pi"]

BASIS = ["A s", "A px", "A py", "A pz", "B s", "B px", "B py", "B pz"]

# four A -> B bond vectors and their unit directions

DELTAS = (a / 4) * np.array([[1, 1, 1],
                             [1, -1, -1],
                             [-1, 1, -1],
                             [-1, -1, 1]], dtype=float)
UNITS = DELTAS / np.linalg.norm(DELTAS, axis=1)[:, None]

h0 = np.diag([eps_s, eps_p, eps_p, eps_p])

# high-symmetry points in units of 2 pi / a

GAMMA = np.array([0.0, 0.0, 0.0])
X = np.array([0.0, 1.0, 0.0])
L = np.array([0.5, 0.5, 0.5])
U = np.array([0.25, 1.0, 0.25])
K = np.array([0.75, 0.75, 0.0])

# ensure plots will have 600-DPI

def save_png_600dpi(fig, path):
    fig.savefig(path, dpi=600)
    with Image.open(path) as im:
        dpi_tag = im.info.get("dpi", (None, None))
    print(f"  -> saved {path}  (verified embedded DPI metadata: {dpi_tag})")


def t_bond(u):
    """4x4 A->B two-center block for unit direction u; rows = A (s, px, py, pz), cols = B (s, px, py, pz)"""
    t = np.zeros((4, 4))
    t[0, 0] = Vss
    t[0, 1:] = Vsp * u
    t[1:, 0] = -Vsp * u
    t[1:, 1:] = Vppp * np.eye(3) + (Vpps - Vppp) * np.outer(u, u)
    return t


T_BONDS = np.array([t_bond(u) for u in UNITS])


def T_of_k(kappa):
    """T(k) = sum_q t(u_q) exp(i k.delta_q), k = (2 pi / a) kappa"""
    phases = np.exp(1j * (2 * np.pi / a) * DELTAS @ np.asarray(kappa, dtype=float))
    return np.einsum("q,qij->ij", phases, T_BONDS)


def H_of_k(kappa):
    """8x8 Bloch Hamiltonian, basis order {A: s, px, py, pz; B: s, px, py, pz}"""
    T = T_of_k(kappa)
    return np.block([[h0, T], [T.conj().T, h0]])


def hermiticity_dev(H):
    return np.max(np.abs(H - H.conj().T))


def E_delta_analytic(xi):
    """eight analytic energies along k = (2 pi / a)(0, xi, 0), sorted; theta = pi xi / 2"""
    th = np.pi * np.asarray(xi, dtype=float) / 2
    c, s = np.cos(th), np.sin(th)
    S = 4 * Vss
    R = 4 * Vsp / np.sqrt(3)
    P = (4 / 3) * (Vpps + 2 * Vppp)
    Q = (4 / 3) * (Vpps - Vppp)
    branches = []
    for sign in (+1, -1):            # A + B and A - B sublattice combinations of the (s, py) block
        avg = 0.5 * (eps_s + eps_p + sign * (S + P) * c)
        half = 0.5 * (eps_s - eps_p + sign * (S - P) * c)
        root = np.sqrt(half**2 + (R * s) ** 2)
        branches += [avg - root, avg + root]
    trans = np.sqrt((P * c) ** 2 + (Q * s) ** 2)
    branches += [eps_p - trans, eps_p - trans, eps_p + trans, eps_p + trans]
    return np.sort(np.stack(branches, axis=-1), axis=-1)


def k_path(segments, n_per_seg):
    """segments = list of (start, end); returns k-points, plotted distance, tick positions; consecutive
       segments that do not share an endpoint (U|K) are joined without adding distance"""
    ks, dist, ticks = [], [], [0.0]
    s0 = 0.0
    for p, q in segments:
        f = np.linspace(0, 1, n_per_seg + 1)[:, None]
        ks.append(p + f * (q - p))
        dist.append(s0 + f[:, 0] * np.linalg.norm(q - p))
        s0 += np.linalg.norm(q - p)
        ticks.append(s0)
    return ks, dist, np.array(ticks)


if __name__ == "__main__":
    print(f"d = {d} Angstrom, a = 4d/sqrt3 = {a:.6f} Angstrom")
    print("basis order: {A: s, px, py, pz; B: s, px, py, pz}")
    print("energy reference: free-atom energy zero of the Harrison on-site values (no shift applied)")

    # hoppings, T(k), H(k) and Hermiticity (tasks a, c)

    print(f"\nTask (c) hoppings: V = eta hbar^2/(m d^2), hbar^2/(m d^2) = {hbar2_over_m / d**2:.6f} eV")
    print(f"{'':>10} {'eta':>8} {'V (eV)':>12}")
    for key in ETA:
        print(f"{key:>10} {ETA[key]:>8.2f} {V[key]:>12.6f}")

    print("\nTask (a): t(u_1) for u_1 = (1,1,1)/sqrt3, rows = A (s,px,py,pz), cols = B (s,px,py,pz)")
    print(np.array2string(T_BONDS[0], precision=6, suppress_small=True))
    asym = max(np.max(np.abs(T_BONDS[q][0, 1:] + T_BONDS[q][1:, 0])) for q in range(4))
    print(f"max|t_(s,p) + t_(p,s)| over the 4 bonds = {asym:.3e}  (s-p entries opposite in sign)")
    t_rev = max(np.max(np.abs(t_bond(-u) - t_bond(u).T)) for u in UNITS)
    print(f"max|t(-u) - t(u)^T| = {t_rev:.3e}  (B->A bond reverses u, i.e. transposes the block)")
    k_test = np.array([0.13, 0.41, -0.27])
    T_rev = sum(t_bond(-u) * np.exp(-1j * (2 * np.pi / a) * dq @ k_test) for u, dq in zip(UNITS, DELTAS))
    print(f"at kappa = {k_test}: max|T(k)^dag - sum_q t(-u_q) e^(-ik.delta_q)| = "
          f"{np.max(np.abs(T_of_k(k_test).conj().T - T_rev)):.3e}")
    rng = np.random.default_rng(0)
    k_rand = rng.uniform(-1, 1, size=(1000, 3))
    print(f"1000 random k: max|H - H^dag| = {max(hermiticity_dev(H_of_k(k)) for k in k_rand):.3e}")

    # T along Delta and the block structure used in (b)

    xi_test = 0.37
    print(f"\nTask (b): T(k) at kappa = (0, {xi_test}, 0), rows = A (s,px,py,pz), cols = B (s,px,py,pz)")
    print(np.array2string(T_of_k([0, xi_test, 0]), precision=6, suppress_small=True))
    th = np.pi * xi_test / 2
    print(f"theta = pi xi/2 = {th:.6f}; expected T_ss = 4Vss cos = {4 * Vss * np.cos(th):.6f}, "
          f"T_s,py = i(4/sqrt3)Vsp sin = {4 * Vsp / np.sqrt(3) * np.sin(th):.6f}i, "
          f"T_px,pz = i(4/3)(Vpps-Vppp) sin = {(4 / 3) * (Vpps - Vppp) * np.sin(th):.6f}i")

    # eight energies at Gamma and X, numerical and analytic (task c)

    print(f"\nTask (c): {'point':>6} {'source':>9} " + " ".join(f"{'E' + str(n + 1):>10}" for n in range(8)))
    for name, xi in [("Gamma", 0.0), ("X", 1.0)]:
        E_num = np.sort(np.linalg.eigvalsh(H_of_k([0, xi, 0])))
        print(f"          {name:>6} {'eigvalsh':>9} " + " ".join(f"{e:>10.6f}" for e in E_num))
        print(f"          {'':>6} {'analytic':>9} " + " ".join(f"{e:>10.6f}" for e in E_delta_analytic(xi)))

    xi_grid = np.linspace(0, 1, 801)
    E_num_delta = np.array([np.sort(np.linalg.eigvalsh(H_of_k([0, x, 0]))) for x in xi_grid])
    E_ana_delta = E_delta_analytic(xi_grid)
    print(f"801 xi in [0, 1]: max|E_eigvalsh - E_analytic| = {np.max(np.abs(E_num_delta - E_ana_delta)):.3e} eV")

    # bands along L-Gamma-X-U|K-Gamma, four occupied spatial bands (task d)

    segments = [(L, GAMMA), (GAMMA, X), (X, U), (K, GAMMA)]
    seg_names = [("L", "Gamma"), ("Gamma", "X"), ("X", "U"), ("K", "Gamma")]
    ks, dist, ticks = k_path(segments, 200)
    bands = [np.array([np.sort(np.linalg.eigvalsh(H_of_k(k))) for k in seg]) for seg in ks]

    vb_seg = [np.argmax(b[:, 3]) for b in bands]
    cb_seg = [np.argmin(b[:, 4]) for b in bands]
    i_vb = int(np.argmax([b[i, 3] for b, i in zip(bands, vb_seg)]))
    i_cb = int(np.argmin([b[i, 4] for b, i in zip(bands, cb_seg)]))
    E_vbm = bands[i_vb][vb_seg[i_vb], 3]
    E_cbm = bands[i_cb][cb_seg[i_cb], 4]
    k_vbm = ks[i_vb][vb_seg[i_vb]]
    k_cbm = ks[i_cb][cb_seg[i_cb]]
    print(f"\nTask (d): path L-Gamma-X-U|K-Gamma, 200 intervals per segment, bands 1-4 occupied")
    print(f"  VBM = {E_vbm:.6f} eV at kappa = {np.round(k_vbm, 4)} (segment {'-'.join(seg_names[i_vb])})")
    print(f"  CBM = {E_cbm:.6f} eV at kappa = {np.round(k_cbm, 4)} (segment {'-'.join(seg_names[i_cb])})")
    print(f"  path-sampled gap = {E_cbm - E_vbm:.6f} eV")

    print(f"  orbital character of band 5 (lowest conduction), s weight = |c_As|^2 + |c_Bs|^2:")
    for name, k in [("Gamma", GAMMA), ("X", X), ("L", L), ("0.85 X", 0.85 * X)]:
        E, vec = np.linalg.eigh(H_of_k(k))
        w = np.abs(vec[:, 4]) ** 2
        print(f"    {name:>7}: E5 = {E[4]:>10.6f} eV, s weight = {w[0] + w[4]:.6f}, p weight = {1 - w[0] - w[4]:.6f}")

    # figure: eight bands, occupied shaded, analytic Delta line overlaid

    fig, ax = plt.subplots(figsize=(8, 6))
    for n in range(8):
        color = "tab:blue" if n < 4 else "tab:red"
        for s_seg, b in zip(dist, bands):
            ax.plot(s_seg, b[:, n], color=color, lw=1.5,
                    label=("occupied (bands 1-4)" if n < 4 else "empty (bands 5-8)")
                    if (s_seg is dist[0] and n in (0, 4)) else None)
    s_delta = ticks[1] + xi_grid * np.linalg.norm(X - GAMMA)
    for n in range(8):
        ax.plot(s_delta[::25], E_ana_delta[::25, n], "k.", ms=3,
                label="analytic $\\Delta$ branches" if n == 0 else None)
    for x in ticks:
        ax.axvline(x, color="gray", lw=0.8)
    s_vbm = dist[i_vb][vb_seg[i_vb]]
    s_cbm = dist[i_cb][cb_seg[i_cb]]
    ax.axhspan(E_vbm, E_cbm, color="gold", alpha=0.25, label=f"path gap = {E_cbm - E_vbm:.3f} eV")
    ax.plot(s_vbm, E_vbm, "o", color="tab:blue", ms=6, mec="k")
    ax.plot(s_cbm, E_cbm, "o", color="tab:red", ms=6, mec="k")
    ax.set_xticks(ticks)
    ax.set_xticklabels(["L", r"$\Gamma$", "X", "U|K", r"$\Gamma$"])
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_xlabel(r"wave vector (path length in units of $2\pi/a$)")
    ax.set_ylabel("E (eV, Harrison free-atom reference)")
    ax.set_title("Si, Harrison sp$^3$ bands, basis {A: s,p$_x$,p$_y$,p$_z$; B: s,p$_x$,p$_y$,p$_z$}")
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    save_png_600dpi(fig, "problem1_bands.png")
