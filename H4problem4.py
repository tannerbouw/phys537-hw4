
import time
import numpy as np
from itertools import product
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# units: G and kappa in 2 pi / a, a in Angstrom, form factors in Ry, energies in eV

RY = 13.605693122994
HBAR2_2M = 3.80998211615486

# Cohen-Bergstresser table: a, (V^S_3, V^S_8, V^S_11), (V^A_3, V^A_4, V^A_11), group

MATERIALS = {
    "Si":    (5.43, (-0.21, 0.04, 0.08), (0.00, 0.00, 0.00), "IV"),
    "Ge":    (5.66, (-0.23, 0.01, 0.06), (0.00, 0.00, 0.00), "IV"),
    "α-Sn":  (6.49, (-0.20, 0.00, 0.04), (0.00, 0.00, 0.00), "IV"),
    "GaP":   (5.44, (-0.22, 0.03, 0.07), (0.12, 0.07, 0.02), "III-V"),
    "GaAs":  (5.64, (-0.23, 0.01, 0.06), (0.07, 0.05, 0.01), "III-V"),
    "AlSb":  (6.13, (-0.21, 0.02, 0.06), (0.06, 0.04, 0.02), "III-V"),
    "InP":   (5.86, (-0.23, 0.01, 0.06), (0.07, 0.05, 0.01), "III-V"),
    "GaSb":  (6.12, (-0.22, 0.00, 0.05), (0.06, 0.05, 0.01), "III-V"),
    "InAs":  (6.04, (-0.22, 0.00, 0.05), (0.08, 0.05, 0.03), "III-V"),
    "InSb":  (6.48, (-0.20, 0.00, 0.04), (0.06, 0.05, 0.01), "III-V"),
    "ZnS":   (5.41, (-0.22, 0.03, 0.07), (0.24, 0.14, 0.04), "II-VI"),
    "ZnSe":  (5.65, (-0.23, 0.01, 0.06), (0.18, 0.12, 0.03), "II-VI"),
    "ZnTe":  (6.07, (-0.22, 0.00, 0.05), (0.13, 0.10, 0.01), "II-VI"),
    "CdTe":  (6.41, (-0.20, 0.00, 0.04), (0.15, 0.09, 0.04), "II-VI"),
}

# approximate low-temperature measured gaps (eV) and their k location, comparison only, never an input

EXP_GAP = {"Si": (1.17, "X-ish"), "Ge": (0.74, "L"), "α-Sn": (0.00, "Gamma"), "GaP": (2.35, "X-ish"),
           "GaAs": (1.52, "Gamma"), "AlSb": (1.69, "X-ish"), "InP": (1.42, "Gamma"), "GaSb": (0.81, "Gamma"),
           "InAs": (0.42, "Gamma"), "InSb": (0.24, "Gamma"), "ZnS": (3.84, "Gamma"), "ZnSe": (2.82, "Gamma"),
           "ZnTe": (2.39, "Gamma"), "CdTe": (1.61, "Gamma")}

GROUP_COLOR = {"IV": "tab:blue", "III-V": "tab:green", "II-VI": "tab:purple"}

GAMMA = np.array([0.0, 0.0, 0.0])
X = np.array([1.0, 0.0, 0.0])
L = np.array([0.5, 0.5, 0.5])
U = np.array([1.0, 0.25, 0.25])
K = np.array([0.75, 0.75, 0.0])
SEGMENTS = [(L, GAMMA), (GAMMA, X), (X, U), (K, GAMMA)]
SEG_NAMES = [("L", "Gamma"), ("Gamma", "X"), ("X", "U"), ("K", "Gamma")]
TICK_LABELS = ["L", r"$\Gamma$", "X", "U|K", r"$\Gamma$"]

TAU = np.array([1, 1, 1]) / 8
NMAX = 8
G_ALL = np.array([g for g in product(range(-NMAX, NMAX + 1), repeat=3)
                  if len({x % 2 for x in g}) == 1])
N_BANDS = 10
ZERO_TOL = 1e-6          # eV: |gap| below this is a degenerate contact, not a gap

# ensure plots will have 600-DPI

def save_png_600dpi(fig, path):
    fig.savefig(path, dpi=600)
    with Image.open(path) as im:
        dpi_tag = im.info.get("dpi", (None, None))
    print(f"  -> saved {path}  (verified embedded DPI metadata: {dpi_tag})")


def form_factor_arrays(name, qmax=600):
    """V^S and V^A in eV, indexed by integer |G|^2; V^S(0) = 0 and every unlisted shell = 0"""
    _, VS, VA, _ = MATERIALS[name]
    vs, va = np.zeros(qmax), np.zeros(qmax)
    vs[[3, 8, 11]] = np.array(VS) * RY
    va[[3, 4, 11]] = np.array(VA) * RY
    return vs, va


def basis(kappa, cutoff):
    return G_ALL[np.sum((G_ALL + kappa) ** 2, axis=1) <= cutoff + 1e-9]


def H_epm(kappa, a, vs, va, cutoff):
    """full plane-wave Hamiltonian (no Lowdin reduction), basis {|k + G>: |G + kappa|^2 <= cutoff}, eV"""
    kappa = np.asarray(kappa, dtype=float)
    gs = basis(kappa, cutoff)
    dG = gs[:, None, :] - gs[None, :, :]
    q2 = np.sum(dG**2, axis=-1)
    ph = 2 * np.pi * dG @ TAU
    H = vs[q2] * np.cos(ph) + 1j * va[q2] * np.sin(ph)
    H[np.diag_indices_from(H)] += HBAR2_2M * (2 * np.pi / a) ** 2 * np.sum((gs + kappa) ** 2, axis=1)
    return H


def lowest_bands(kappa, name, cutoff, n=N_BANDS):
    a = MATERIALS[name][0]
    vs, va = form_factor_arrays(name)
    return np.linalg.eigvalsh(H_epm(kappa, a, vs, va, cutoff))[:n]


def path_bands(name, n_per_seg, cutoff):
    """bands (list of (n_per_seg+1, 10) arrays, one per segment), k-points and plotted distance"""
    ks, dist, bands, s0 = [], [], [], 0.0
    for p, q in SEGMENTS:
        f = np.linspace(0, 1, n_per_seg + 1)[:, None]
        seg = p + f * (q - p)
        ks.append(seg)
        dist.append(s0 + f[:, 0] * np.linalg.norm(q - p))
        bands.append(np.array([lowest_bands(k, name, cutoff) for k in seg]))
        s0 += np.linalg.norm(q - p)
    return ks, dist, bands


def describe_k(kappa):
    for lab, P in [("Gamma", GAMMA), ("X", X), ("L", L), ("U", U), ("K", K)]:
        if np.allclose(kappa, P, atol=1e-9):
            return lab
    return "(" + ", ".join(f"{x:.4f}" for x in kappa) + ")"


def gap_analysis(ks, bands):
    """path VBM (band 4), path CBM (band 5), their k-points and segments"""
    all_k = np.vstack(ks)
    seg_id = np.concatenate([np.full(len(k), i) for i, k in enumerate(ks)])
    E = np.vstack(bands)
    iv, ic = int(np.argmax(E[:, 3])), int(np.argmin(E[:, 4]))
    return E[iv, 3], E[ic, 4], all_k[iv], all_k[ic], seg_id[iv], seg_id[ic]


def classify(gap):
    if abs(gap) < ZERO_TOL:
        return "zero-gap contact"
    return "gap" if gap > 0 else "overlap (negative)"


if __name__ == "__main__":
    t0 = time.time()
    print("units: G, kappa in 2pi/a; energies in eV; form factors converted with 1 Ry = 13.605693122994 eV")
    print("energy reference for tables: path valence maximum (top of band 4) = 0 for each material")

    # basis cutoff vs transfer shells (task a)

    q2_all = np.sum(G_ALL**2, axis=1)
    print(f"\nTask (a): G_ALL contains {len(G_ALL)} fcc reciprocal vectors with |h|,|k|,|l| <= {NMAX}")
    max_comp = max(np.max(np.abs(basis(P, 27))) for P in [GAMMA, X, L, U, K])
    print(f"          largest |component| used by any cutoff-27 basis at Gamma, X, L, U, K = {max_comp} "
          f"(< {NMAX}, so G_ALL never truncates a basis)")
    print(f"{'kappa':>8} {'N_pw (cut 21)':>14} {'N_pw (cut 27)':>14}")
    for lab, P in [("Gamma", GAMMA), ("X", X), ("L", L), ("U", U), ("K", K)]:
        print(f"{lab:>8} {len(basis(P, 21)):>14d} {len(basis(P, 27)):>14d}")
    gs = basis(GAMMA, 21)
    dq2 = np.sum((gs[:, None, :] - gs[None, :, :]) ** 2, axis=-1)
    vs, va = form_factor_arrays("GaAs")
    nz = np.abs(vs[dq2]) + np.abs(va[dq2]) > 0
    print(f"at Gamma, cutoff 21: {len(gs)} plane waves -> {len(gs) ** 2} matrix elements; distinct |G - G'|^2 values "
          f"{len(set(dq2.ravel()))} (max {dq2.max()}); nonzero potential only for |G - G'|^2 in "
          f"{sorted(int(x) for x in set(dq2[nz].ravel()))} ({np.count_nonzero(nz)} elements)")
    for cut in (21, 27):
        n_on = np.count_nonzero(q2_all == cut)
        print(f"cutoff {cut}: {n_on} reciprocal vectors lie exactly on |G|^2 = {cut} "
              + ("(a complete shell sits on the cutoff sphere at Gamma -> basis jumps as kappa leaves Gamma)"
                 if n_on else "(no shell on the cutoff sphere at Gamma)"))
    H_G = H_epm(GAMMA, MATERIALS["GaAs"][0], vs, va, 21)
    print(f"GaAs Gamma: max|H - H^dag| = {np.max(np.abs(H_G - H_G.conj().T)):.2e}")

    # band atlas along L-Gamma-X-U|K-Gamma, 160 intervals per segment, cutoff 21 (tasks b, c)

    results = {}
    for name in MATERIALS:
        ks, dist, bands = path_bands(name, 160, 21)
        E_v, E_c, k_v, k_c, s_v, s_c = gap_analysis(ks, bands)
        E_G = lowest_bands(GAMMA, name, 21)
        results[name] = dict(ks=ks, dist=dist, bands=bands, E_v=E_v, E_c=E_c, k_v=k_v, k_c=k_c,
                             s_v=s_v, s_c=s_c, E_G=E_G)

    print(f"\nTask (c): cutoff 21, 160 intervals per segment, gap = min(E5) - max(E4) on the path; "
          f"zero tolerance {ZERO_TOL:.0e} eV")
    hdr = (f"{'material':>8} {'group':>6} {'VBM at':>8} {'CBM at':>24} {'CBM segment':>12} {'path gap (eV)':>14} "
           f"{'class':>18} {'direct Gamma':>13} {'exp. (approx)':>14}")
    print(hdr)
    for name, r in results.items():
        gap = r["E_c"] - r["E_v"]
        gG = r["E_G"][4] - r["E_G"][3]
        exp_gap, exp_loc = EXP_GAP[name]
        print(f"{name:>8} {MATERIALS[name][3]:>6} {describe_k(r['k_v']):>8} {describe_k(r['k_c']):>24} "
              f"{'-'.join(SEG_NAMES[r['s_c']]):>12} {gap:>14.6e} {classify(gap):>18} {gG:>13.6f} "
              f"{exp_gap:>7.2f} {exp_loc:>6}")
    print("  'exp. (approx)' = approximate low-temperature measured gap and its location, for comparison only")
    print("\n  Gamma levels E1..E8 relative to E4(Gamma), with degeneracies (contact diagnosis):")
    for name in ["α-Sn", "InSb", "InAs", "GaSb", "Ge"]:
        E = results[name]["E_G"] - results[name]["E_G"][3]
        print(f"  {name:>6}: " + " ".join(f"{e:+9.5f}" for e in E[:8])
              + f"   E5 - E4 = {E[4]:.3e} eV, E4 - E3 = {E[3] - E[2]:.3e} eV")

    # figure: 14-panel atlas plus a gap summary

    fig = plt.figure(figsize=(14, 15))
    gsp = fig.add_gridspec(4, 4, hspace=0.35, wspace=0.25)
    E_lo = min(np.min(np.vstack(r["bands"])[:, 0] - r["E_v"]) for r in results.values())
    E_hi = max(np.max(np.vstack(r["bands"])[:, N_BANDS - 1] - r["E_v"]) for r in results.values())
    for idx, (name, r) in enumerate(results.items()):
        ax = fig.add_subplot(gsp[idx // 4, idx % 4])
        col = GROUP_COLOR[MATERIALS[name][3]]
        ticks = [r["dist"][0][0]] + [d[-1] for d in r["dist"]]
        for d_seg, b in zip(r["dist"], r["bands"]):
            for n in range(N_BANDS):
                ax.plot(d_seg, b[:, n] - r["E_v"], color=col if n < 4 else "tab:red", lw=0.9)
        gap = r["E_c"] - r["E_v"]
        if gap > ZERO_TOL:
            ax.axhspan(0, gap, color="gold", alpha=0.3)
        for x in ticks:
            ax.axvline(x, color="gray", lw=0.6)
        ax.axhline(0, color="k", lw=0.6, ls="--")
        ax.set_xticks(ticks)
        ax.set_xticklabels(TICK_LABELS, fontsize=8)
        ax.set_xlim(ticks[0], ticks[-1])
        ax.set_ylim(E_lo - 0.5, E_hi + 0.5)
        ax.tick_params(axis="y", labelsize=8)
        if idx % 4 == 0:
            ax.set_ylabel("E - E$_{VBM}$ (eV)", fontsize=9)
        lab = f"{gap:.3f} eV" if abs(gap) >= ZERO_TOL else "0 (contact)"
        ax.set_title(f"{name}  ({MATERIALS[name][3]}),  a = {MATERIALS[name][0]} Å\npath gap {lab}, "
                     f"CBM at {describe_k(r['k_c'])}", fontsize=9)

    axg = fig.add_subplot(gsp[3, 2:])
    names = list(results)
    xpos = np.arange(len(names))
    path_gap = [results[n]["E_c"] - results[n]["E_v"] for n in names]
    direct_G = [results[n]["E_G"][4] - results[n]["E_G"][3] for n in names]
    axg.bar(xpos - 0.27, path_gap, 0.27, color="tab:orange", label="path-sampled gap")
    axg.bar(xpos, direct_G, 0.27, color="tab:cyan", label=r"direct $\Gamma$ gap")
    axg.bar(xpos + 0.27, [EXP_GAP[n][0] for n in names], 0.27, color="lightgray", edgecolor="k", lw=0.5,
            label="measured (approx., comparison)")
    axg.set_xticks(xpos)
    axg.set_xticklabels(names, rotation=60, fontsize=8)
    axg.set_ylabel("gap (eV)", fontsize=9)
    axg.tick_params(axis="y", labelsize=8)
    axg.set_title("Gap summary, cutoff $|\\mathbf{G}+\\kappa|^2 \\leq 21$", fontsize=9)
    axg.legend(fontsize=8)
    fig.suptitle("Cohen-Bergstresser local pseudopotential band atlas (no SOC): 4 occupied (group color) + "
                 "6 empty (red) bands, path L-$\\Gamma$-X-U|K-$\\Gamma$, 160 intervals/segment",
                 fontsize=11, y=0.995)
    fig.subplots_adjust(top=0.95, bottom=0.05, left=0.05, right=0.98)
    save_png_600dpi(fig, "problem4_atlas.png")

    # cutoff 21 vs 27 at 40 intervals per segment (task d)

    print(f"\nTask (d): 40 intervals per segment, cutoff 21 vs 27; energies on the absolute scale (V^S(0) = 0)")
    print(f"{'material':>8} {'pt':>5} {'E5-E4 (21)':>11} {'E5-E4 (27)':>11} {'diff (eV)':>10}")
    conv = {}
    for name in MATERIALS:
        ks21, _, b21 = path_bands(name, 40, 21)
        ks27, _, b27 = path_bands(name, 40, 27)
        B21, B27 = np.vstack(b21), np.vstack(b27)
        g21, g27 = gap_analysis(ks21, b21), gap_analysis(ks27, b27)
        conv[name] = (np.max(np.abs(B27 - B21), axis=0), (g21[1] - g21[0]), (g27[1] - g27[0]), g27)
        for lab, P in [("Gamma", GAMMA), ("X", X), ("L", L)]:
            e21, e27 = lowest_bands(P, name, 21), lowest_bands(P, name, 27)
            d21, d27 = e21[4] - e21[3], e27[4] - e27[3]
            print(f"{name if lab == 'Gamma' else '':>8} {lab:>5} {d21:>11.6f} {d27:>11.6f} {d27 - d21:>+10.6f}")

    print(f"\n  max over the 40-interval path of |E_n(27) - E_n(21)| (eV), band by band, and the path gap:")
    print(f"{'material':>8} " + " ".join(f"{'n=' + str(n + 1):>7}" for n in range(N_BANDS))
          + f" {'gap21':>9} {'gap27':>9} {'d(gap)':>9}")
    for name, (dmax, g21, g27, _) in conv.items():
        print(f"{name:>8} " + " ".join(f"{x:>7.4f}" for x in dmax) + f" {g21:>9.5f} {g27:>9.5f} {g27 - g21:>+9.5f}")

    print(f"\n  cutoff-27 path extrema (40 intervals):")
    print(f"{'material':>8} {'VBM at':>26} {'CBM at':>26} {'gap27 (eV)':>13} {'class':>18}")
    for name, (_, _, g27, ga) in conv.items():
        print(f"{name:>8} {describe_k(ga[2]):>26} {describe_k(ga[3]):>26} {g27:>13.6e} {classify(g27):>18}")
    print("  alpha-Sn at Gamma, E5 - E4 vs distance from Gamma along Gamma-X (contact vs basis-jump artifact):")
    print(f"{'kappa_x':>10} {'E4 (21)':>11} {'E5-E4 (21)':>11} {'E4 (27)':>11} {'E5-E4 (27)':>11} {'N_pw 27':>8}")
    for kx in [0.0, 1e-6, 1e-3, 0.025]:
        e21, e27 = lowest_bands([kx, 0, 0], "α-Sn", 21), lowest_bands([kx, 0, 0], "α-Sn", 27)
        print(f"{kx:>10.0e} {e21[3]:>11.6f} {e21[4] - e21[3]:>11.2e} {e27[3]:>11.6f} {e27[4] - e27[3]:>11.2e} "
              f"{len(basis(np.array([kx, 0, 0]), 27)):>8d}")
    print(f"\nrun time {time.time() - t0:.1f} s")
