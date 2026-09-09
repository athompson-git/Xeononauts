"""Compare our W_1-based xenon ionization cross section with the RRPA result of
Chen, Chi, Liu & Wu [arXiv:1610.04177], Fig. 2 (pp solar neutrinos).

Their figure plots the *flux-averaged* differential cross section <dsigma/dT> in Mb/eV
against the deposited energy T, so we fold in the pp neutrino spectrum (Eq. 7 of that
paper) and work in the same variable and units.  The axes here deliberately mirror
theirs -- log abscissa, linear ordinate in 10^-31 Mb/eV -- so the curves can be
overlaid on the original directly.

Produces, in plots/ and tagged by which response tables were used:
    nu_eves_chen_rrpa_comparison_<source>.{png,pdf}

Run from this directory:  python plot_chen_comparison.py
"""

import os

import numpy as np
import matplotlib.pyplot as plt

from nu_eves_ionization import (HBARC2_CM2_KEV2, PPNeutrinoFlux, SMNuElectron,
                                XRAY_EDGES_XE, XeIonization)

# --------------------------------------------------------------------------- #
plt.style.use("custom.mplstyle")

INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8983"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]

SOURCE = "darkart"           # "darkarc" reproduces the original figure
OUTDIR = "plots"
MB_PER_EV = 1e-18 * 1e3      # cm^2/keV per (Mb/eV)
UNIT = 1e-31                 # plot in units of 1e-31 Mb/eV, as they do
DOTTED = 0.25                # keV, below which Chen et al. leave their points unjoined

# Chen et al. do not quote their weak mixing angle; 0.2312 (MS-bar at M_Z) reproduces
# their stepping-FEA curve to 0.3%, whereas our default low-energy effective value
# 0.23863 sits 2.5% high.  Use theirs so the comparison isolates the atomic physics.
SIN2W_CHEN = 0.2312

flux = PPNeutrinoFlux()
sm = SMNuElectron("e", sin2w=SIN2W_CHEN)
ion = XeIonization("all", source=SOURCE)
os.makedirs(OUTDIR, exist_ok=True)

# Plot out to the top of the tabulated k' grid, T = k'^2/2m_e (61 keV for the
# DarkART tables), which runs well past where Chen et al. Fig. 2 stops.
W_MAX = ion.responses["5p"].TMax if SOURCE == "darkart" else 30.0

# Shaded caveat band, as in the other figures.  For DarkART the l' sum is converged,
# so the band is empty and only the "no reference data" band below is drawn.
if SOURCE == "darkarc":
    TRUNC, TRUNC_TXT = 1.0, "tabulated $l'$-sum truncated"
else:
    TRUNC, TRUNC_TXT = W_MAX, "beyond tabulated $k'$ grid"


def to_mb_per_ev(x):
    return x * HBARC2_CM2_KEV2 / MB_PER_EV / UNIT


# --------------------------------------------------------------------------- #
#  Digitized reference
# --------------------------------------------------------------------------- #
dig = np.genfromtxt("data/chen2016_fig2_rrpa.csv", delimiter=",")
T_d, rrpa_d, fea_d = dig[:, 1], dig[:, 2] / UNIT, dig[:, 3] / UNIT
joined = T_d >= DOTTED          # the region they draw as continuous lines
RRPA_MAX = T_d[joined].max()    # their Fig. 2 stops here (~30.8 keV)

# --------------------------------------------------------------------------- #
#  Our calculation
# --------------------------------------------------------------------------- #
w = np.logspace(np.log10(0.105), np.log10(W_MAX), 100)
ours = to_mb_per_ev(ion.dsigma_dw_fluxavg(w, sm, flux, nE=81))
sfea = to_mb_per_ev(ion.dsigma_dw_free_fluxavg(w, sm, flux, stepping=True,
                                               edges=XRAY_EDGES_XE))
# their RRPA interpolated onto our grid (log-x), for the residual panel
rrpa_i = np.interp(np.log10(w), np.log10(T_d[joined]), rrpa_d[joined],
                   left=np.nan, right=np.nan)

# --------------------------------------------------------------------------- #
#  Figure
# --------------------------------------------------------------------------- #
fig, (ax, axr) = plt.subplots(2, 1, figsize=(7.8, 7.0), sharex=True,
                              gridspec_kw={"height_ratios": [3.0, 1.35]})

ax.plot(T_d[joined], rrpa_d[joined], color=INK, lw=2.2,
        label=r"RRPA (Chen \textit{et al})", zorder=6)
# Below ~250 eV the paper leaves its RRPA points unjoined, so in that region the
# "lowest curve" we track is sometimes the dashed FEA instead.  Keep only the columns
# that sit clearly below the FEA, i.e. the genuine unjoined RRPA points.
sfea_at_d = to_mb_per_ev(ion.dsigma_dw_free_fluxavg(T_d, sm, flux, stepping=True,
                                                    edges=XRAY_EDGES_XE))
real_dots = (~joined) & (rrpa_d < 0.97 * sfea_at_d)
ax.plot(T_d[real_dots], rrpa_d[real_dots], ".", ms=4.0, color=INK, alpha=0.6,
        zorder=5)
ax.plot(w, sfea, color=SERIES[1], ls=(0, (5, 3)), lw=1.5,
        label="FEA", zorder=4)
ax.plot(T_d[np.isfinite(fea_d)], fea_d[np.isfinite(fea_d)], ".", ms=2.0,
        color=SERIES[1], alpha=0.55,
        zorder=3)
ax.plot(w, ours, color=SERIES[0], lw=2.0,
        label=r"RHF (\texttt{DarkART}) (this work)", zorder=7)

ax.set_yscale("linear")
ax.set_ylim(0, 6.0)
ax.set_ylabel(r"$\langle \mathrm{d}\sigma/\mathrm{d}T\rangle_{pp}$"
              "\n" r"[$10^{-31}$ Mb/eV]")
ax.set_title(r"Xe ionization by solar $pp$ neutrinos: comparison with RRPA",
             loc="left", color=INK, pad=10)
ax.legend(loc="upper left", ncol=1, fontsize=14)
ax.axvspan(TRUNC, W_MAX, color="#eeede9", alpha=0.7, zorder=0, lw=0)
if TRUNC < W_MAX:
    ax.text(TRUNC * 1.12, 0.16, TRUNC_TXT, color=INK3, fontsize=12,
            ha="left", va="bottom")
# Beyond the extent of their Fig. 2 there is simply no reference curve to compare to.
# Past RRPA_MAX the black curve simply ends -- that is marking enough.

# --- residual panel: % difference from the stepping FEA -------------------- #
# The FEA is the reference here, so it is the zero line and drops out; our result
# (blue) runs the full range, while the RRPA (black) stops where their Fig. 2 does.
axr.axhline(0.0, color=INK3, lw=0.9, ls=":", zorder=2)
good = sfea > 0
axr.plot(w[good], 100 * (ours[good] - sfea[good]) / sfea[good],
         color=SERIES[0], zorder=4)
ok = np.isfinite(rrpa_i) & good
axr.plot(w[ok], 100 * (rrpa_i[ok] - sfea[ok]) / sfea[ok],
         color=INK, lw=1.6, zorder=3)
axr.set_xscale("log")
axr.set_xlim(0.1, W_MAX)
axr.set_ylim(-60, 12)
axr.set_yticks([0, -20, -40, -60])
axr.set_xlabel(r"deposited energy  $T = |E_B| + T_e$  [keV]")
axr.set_ylabel("difference from\nstepping FEA [\\%]", fontsize=12)
axr.axvspan(TRUNC, W_MAX, color="#eeede9", alpha=0.7, zorder=0, lw=0)

fig.subplots_adjust(left=0.155, right=0.975, top=0.925, bottom=0.095, hspace=0.08)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(
        OUTDIR, "nu_eves_chen_rrpa_comparison_%s.%s" % (SOURCE, ext)), dpi=200)
print("wrote plots/nu_eves_chen_rrpa_comparison_%s.png / .pdf" % SOURCE)

# --------------------------------------------------------------------------- #
#  Table view
# --------------------------------------------------------------------------- #
print()
print("Flux-averaged <dsigma/dT> for solar pp neutrinos  [1e-31 Mb/eV]")
print("  %-9s %-11s %-11s %-11s %-9s %-9s"
      % ("T[keV]", "Chen RRPA", "ours (W1)", "steppingFEA", "ours/RRPA", "SFEA/RRPA"))
for wi in [0.15, 0.3, 0.5, 0.8, 1.5, 3.0, 6.0, 12.0, 25.0]:
    o = to_mb_per_ev(ion.dsigma_dw_fluxavg(wi, sm, flux, nE=81))
    s = to_mb_per_ev(ion.dsigma_dw_free_fluxavg(wi, sm, flux, stepping=True,
                                                edges=XRAY_EDGES_XE))
    j = np.argmin(abs(T_d - wi))
    r = rrpa_d[j]
    print("  %-9.3g %-11.3f %-11.3f %-11.3f %-9.3f %-9.3f"
          % (wi, r, o, s, o / r, s / r))
print()
print("Validation of the pp flux + free cross section against their dashed curve:")
m = np.isfinite(fea_d) & (T_d > 1.2)
sf = to_mb_per_ev(ion.dsigma_dw_free_fluxavg(T_d[m], sm, flux, stepping=True,
                                             edges=XRAY_EDGES_XE))
rel = sf / fea_d[m] - 1.0
print("  ours/theirs - 1 over %d digitized columns (T > 1.2 keV):"
      " mean %+.2f%%, max |dev| %.2f%%" % (m.sum(), 100 * rel.mean(), 100 * abs(rel).max()))
print("  <E_nu>_pp = %.1f keV (literature ~267 keV), endpoint Q = %.0f keV"
      % (flux.mean_energy(), flux.Q))

# --------------------------------------------------------------------------- #
#  End-to-end check against their Table II event rates (1 ton-yr, 2-30 keV)
# --------------------------------------------------------------------------- #
from scipy.integrate import simpson

N0_PER_TON = 6.02e29 / 131.293      # xenon atoms per ton
YEAR_S = 3.1557e7
P_EE = 0.553                        # MSW-LMA survival probability (their Eq. 8)

sm_mu = SMNuElectron("mu", sin2w=SIN2W_CHEN)
Tg = np.logspace(np.log10(2.0), np.log10(30.0), 400)


def fe_nostep(x):
    """Free-electron (no stepping) flux-averaged dsigma/dT, all Z electrons."""
    return Z_FE * np.array([flux.flux_average(
        lambda E: (x.dsigma_dT(t, E) if t <= x.T_max(E) else 0.0), npoints=401)
        for t in Tg])


Z_FE = 54
fe_e, fe_mu = fe_nostep(sm), fe_nostep(sm_mu)
xs_fe = P_EE * fe_e + (1 - P_EE) * fe_mu
N_fe = N0_PER_TON * YEAR_S * flux.PHI_TOTAL * simpson(xs_fe * HBARC2_CM2_KEV2, x=Tg)

# their RRPA, as a flavour-independent suppression factor applied to the FE result
rrpa_g = np.interp(np.log10(Tg), np.log10(T_d[joined]), rrpa_d[joined])
rrpa_g = rrpa_g * UNIT * MB_PER_EV / HBARC2_CM2_KEV2
supp = rrpa_g / fe_e
N_rr = N0_PER_TON * YEAR_S * flux.PHI_TOTAL * simpson(
    supp * xs_fe * HBARC2_CM2_KEV2, x=Tg)

print()
print("End-to-end check vs Chen et al. Table II (solar pp, 1 ton-yr, 2-30 keV):")
print("  free electron, no stepping : ours %5.1f   paper 80.7   (%+.1f%%)"
      % (N_fe, 100 * (N_fe / 80.7 - 1)))
print("  RRPA (digitized)           : ours %5.1f   paper 57.8   (%+.1f%%)"
      % (N_rr, 100 * (N_rr / 57.8 - 1)))
print("  atomic suppression         : ours %.1f%%   paper -28%%"
      % (100 * (N_rr / N_fe - 1)))
