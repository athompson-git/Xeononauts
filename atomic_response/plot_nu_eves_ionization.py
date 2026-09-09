"""Plot the SM neutrino--electron ionization cross section of xenon.

Produces, in plots/ and tagged by which response tables were used:
    nu_eves_dsigma_dTe_Xe_<source>.{png,pdf}   -- the headline dsigma/dT_e
    nu_eves_validation_Xe_<source>.{png,pdf}   -- orbital decomposition + stepping FEA

Set SOURCE below to "darkart" (converged l' sum, k' <= 250 keV) or "darkarc"
(the original l'_max = 7 tables, k' <= 1000 keV).

Run from this directory:  python plot_nu_eves_ionization.py
"""

import os

import numpy as np
import matplotlib.pyplot as plt

from xe_response import BINDING_ENERGY_KEV, OCCUPANCY, SHELLS
from nu_eves_ionization import HBARC2_CM2_KEV2, SMNuElectron, XeIonization, Z_XENON

# --------------------------------------------------------------------------- #
#  Style sheet governs fonts, ticks, grid and line widths.
#  Colours are the documented, pre-validated reference-palette slots.
# --------------------------------------------------------------------------- #
plt.style.use("custom.mplstyle")

INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8983"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]                          # cat. slots 1-3
ORDINAL = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]   # blue 250 -> 650

SOURCE = "darkart"             # "darkarc" reproduces the original figures
OUTDIR = "plots"
CM2 = HBARC2_CM2_KEV2          # keV^-2 -> cm^2, so dsigma/dT comes out in cm^2/keV

sm = SMNuElectron(flavor="e")
ion = XeIonization("all", source=SOURCE)
os.makedirs(OUTDIR, exist_ok=True)


def out(name):
    return os.path.join(OUTDIR, "%s_%s" % (name, SOURCE))


# Shaded caveat band: for DarkARC it flags where the l' sum was truncated; for the
# converged DarkART tables the only limit left is the top of the tabulated k' grid.
if SOURCE == "darkarc":
    TRUNC, TRUNC_TXT = 1.0, "tabulated $l'$-sum\ntruncated"
else:
    TRUNC, TRUNC_TXT = ion.responses["5p"].TMax, "beyond tabulated\n$k'$ grid"

# Top of the tabulated k' grid, T = k'^2/2m_e (140 keV for the current DarkART run).
TMAX = ion.responses["5p"].TMax if SOURCE == "darkart" else 100.0


def pos(y):
    """Mask non-positive values so log axes don't warn."""
    y = np.asarray(y, dtype=float)
    return np.where(y > 0, y, np.nan)


# ========================================================================== #
#  Figure 1:  dsigma / dT_e
# ========================================================================== #
ENU_LIST = [50.0, 200.0, 862.0]
ENU_LABEL = [r"$E_\nu = 50$ keV", r"$E_\nu = 200$ keV (reactor peak)",
             r"$E_\nu = 862$ keV ($^7$Be line)"]

Te = np.logspace(-3, np.log10(TMAX), 100)      # 1 eV -> top of the k' grid

fig, (ax, axr) = plt.subplots(2, 1, figsize=(7.6, 6.8), sharex=True,
                              gridspec_kw={"height_ratios": [3.0, 1.35], "hspace": 0.08})
for Enu, lab, col in zip(ENU_LIST, ENU_LABEL, SERIES):
    yi = ion.dsigma_dT(Te, Enu, sm) * CM2
    yf = ion.dsigma_dT_free(Te, Enu, sm) * CM2
    ax.plot(Te, pos(yi), color=col, label=lab, zorder=4)
    ax.plot(Te, pos(yf), color=col, ls=(0, (5, 3)), lw=1.1, alpha=0.8, zorder=3)
    # percentage difference of the bound calculation relative to the FEA
    ok = (yf > 0) & (yi > 0)
    axr.plot(Te[ok], 100.0 * (yi[ok] - yf[ok]) / yf[ok], color=col, zorder=4)

# Style keys, carried by line style rather than by an extra colour.
ax.plot([], [], color=INK3, lw=1.8, label=r"bound electrons (DarkART $W_1$)")
ax.plot([], [], color=INK3, ls=(0, (5, 3)), lw=1.1,
        label=r"free-electron approx. ($Z=54$)")

ax.set_yscale("log")
ax.set_ylim(1e-47, 1.1e-45)
ax.set_ylabel(r"$\mathrm{d}\sigma/\mathrm{d}T_e$  [cm$^2$ keV$^{-1}$]")
ax.set_title(r"SM $\nu_e$--$e$ elastic scattering with atomic ionization of Xe",
             loc="left", color=INK, pad=10)
ax.legend(loc="lower left")
ax.axvspan(TRUNC, TMAX, color="#eeede9", alpha=0.7, zorder=0, lw=0)
ax.text(TRUNC * 1.3, 1.25e-47, TRUNC_TXT, color=INK3, fontsize=12,
        ha="left", va="bottom")

axr.axhline(0.0, color=INK3, lw=0.9, ls=":", zorder=2)
axr.set_xscale("log")
axr.set_xlim(1e-3, TMAX); axr.set_ylim(-105, 25)
axr.set_yticks([0, -25, -50, -75, -100])
axr.set_xlabel(r"electron kinetic energy  $T_e$  [keV]")
axr.set_ylabel("bound $-$ free\n[\\% of free]", fontsize=12)
axr.axvspan(TRUNC, TMAX, color="#eeede9", alpha=0.7, zorder=0, lw=0)

fig.subplots_adjust(left=0.145, right=0.975, top=0.925, bottom=0.095, hspace=0.08)
for ext in ("png", "pdf"):
    fig.savefig("%s.%s" % (out("nu_eves_dsigma_dTe_Xe"), ext), dpi=200)
print("wrote %s.png / .pdf" % out("nu_eves_dsigma_dTe_Xe"))


# ========================================================================== #
#  Figure 2:  orbital decomposition, deposited-energy spectrum, benchmark
# ========================================================================== #
ENU = 400.0
fig2 = plt.figure(figsize=(12.6, 5.6))
gs = fig2.add_gridspec(2, 2, width_ratios=[1.0, 1.0], height_ratios=[3.0, 1.35],
                       hspace=0.09, wspace=0.26)
axa = fig2.add_subplot(gs[:, 0])          # (a) spans both rows
axb = fig2.add_subplot(gs[0, 1])          # (b) deposited-energy spectrum
axc = fig2.add_subplot(gs[1, 1], sharex=axb)   # (c) % difference below it

# --- (a) contribution of each principal shell ----------------------------- #
_, parts = ion.dsigma_dT(Te, ENU, sm, per_shell=True)
groups = [("$n=1$", ["1s"]), ("$n=2$", ["2s", "2p"]), ("$n=3$", ["3s", "3p", "3d"]),
          ("$n=4$", ["4s", "4p", "4d"]), ("$n=5$", ["5s", "5p"])]
axa.plot(Te, pos(sum(parts.values()) * CM2), color=INK, lw=2.4, label="total", zorder=6)
for (glab, shells), col in zip(groups, ORDINAL):
    axa.plot(Te, pos(sum(parts[s] for s in shells) * CM2), color=col,
             label=glab, zorder=4)
axa.set_xscale("log"); axa.set_yscale("log")
axa.set_xlim(1e-3, TMAX); axa.set_ylim(3e-49, 1.6e-45)
axa.set_xlabel(r"electron kinetic energy  $T_e$  [keV]")
axa.set_ylabel(r"$\mathrm{d}\sigma/\mathrm{d}T_e$  [cm$^2$ keV$^{-1}$]")
axa.set_title(r"(a) by principal shell, $E_\nu=400$ keV", loc="left", color=INK)
axa.legend(loc="lower left", ncol=2)
axa.axvspan(TRUNC, TMAX, color="#eeede9", alpha=0.7, zorder=0, lw=0)

# --- (b) deposited-energy spectrum vs stepping FEA ------------------------ #
w = np.logspace(-2, np.log10(TMAX), 140)
axb.plot(w, pos(ion.dsigma_dw(w, ENU, sm) * CM2), color=SERIES[0],
         label=r"ionization ($W_1$, this work)", zorder=4)
axb.plot(w, pos(ion.dsigma_dw_free(w, ENU, sm) * CM2), color=INK3,
         ls=(0, (5, 3)), lw=1.4, label="stepping FEA (Hsieh Eq. 7)", zorder=3)
axb.set_yscale("log")
axb.set_ylim(4e-47, 9e-46)
axb.set_ylabel(r"$\mathrm{d}\sigma/\mathrm{d}\omega$  [cm$^2$ keV$^{-1}$]")
axb.set_title(r"(b) deposited-energy spectrum, $E_\nu=400$ keV", loc="left", color=INK)
axb.legend(loc="lower right")
axb.axvspan(TRUNC, TMAX, color="#eeede9", alpha=0.7, zorder=0, lw=0)
plt.setp(axb.get_xticklabels(), visible=False)

# --- (c) % difference from the stepping FEA, vs the sum-rule deficit ------ #
wr = np.logspace(-2, np.log10(TMAX), 70)
pdiff, srdiff = [], []
for wi in wr:
    a = ion.dsigma_dw(wi, ENU, sm)
    b = ion.dsigma_dw_free(wi, ENU, sm)
    pdiff.append(100.0 * (a - b) / b if b > 0 else np.nan)
    sr, _ = ion.sum_rule_saturation(wi)
    opn = [s for s in SHELLS if BINDING_ENERGY_KEV[s] < wi]
    ne = sum(OCCUPANCY[s] for s in opn)
    srdiff.append(100.0 * (sum(sr[s] for s in opn) / ne - 1.0) if ne else np.nan)

axc.plot(wr, pdiff, color=SERIES[0], label="ionization $-$ stepping FEA", zorder=4)
axc.plot(wr, srdiff, color=SERIES[1], ls=(0, (2, 2)), lw=1.6,
         label=r"tabulated sum-rule deficit  $S/N_e-1$", zorder=3)
axc.axhline(0.0, color=INK3, lw=0.9, ls=":", zorder=2)
axc.set_xscale("log")
axc.set_xlim(1e-2, TMAX); axc.set_ylim(-100, 22)
axc.set_yticks([0, -25, -50, -75, -100])
axc.set_xlabel(r"deposited energy  $\omega = |E_B| + T_e$  [keV]")
axc.set_ylabel("difference\n[\\% of FEA]", fontsize=12)
axc.legend(loc="lower left", fontsize=8.6)
axc.axvspan(TRUNC, TMAX, color="#eeede9", alpha=0.7, zorder=0, lw=0)

for ext in ("png", "pdf"):
    fig2.savefig("%s.%s" % (out("nu_eves_validation_Xe"), ext), dpi=200)
print("wrote %s.png / .pdf" % out("nu_eves_validation_Xe"))


# ========================================================================== #
#  Table view: the numbers behind the curves
# ========================================================================== #
print()
print("dsigma/dT_e  [cm^2/keV]   (SM nu_e + Xe, bound electrons)")
print("  %-12s %-13s %-13s %-13s" % ("T_e [keV]", "E_nu=50", "E_nu=200", "E_nu=862"))
for T in [1e-3, 1e-2, 5e-2, 0.1, 0.5, 1.0, 5.0, 20.0]:
    print("  %-12.4g" % T
          + "".join(" %-13.4e" % (ion.dsigma_dT(T, E, sm) * CM2) for E in ENU_LIST))
print()
print("Benchmark in deposited energy, E_nu = 400 keV")
print("  %-11s %-13s %-13s %-9s %-9s"
      % ("w [keV]", "ionization", "steppingFEA", "ratio", "S/N_e"))
for wi in [0.03, 0.05, 0.1, 0.5, 1.0, 5.0, 20.0]:
    a = ion.dsigma_dw(wi, ENU, sm) * CM2
    b = ion.dsigma_dw_free(wi, ENU, sm) * CM2
    sr, _ = ion.sum_rule_saturation(wi)
    opn = [s for s in SHELLS if BINDING_ENERGY_KEV[s] < wi]
    ne = sum(OCCUPANCY[s] for s in opn)
    print("  %-11.4g %-13.4e %-13.4e %-9.3f %-9.3f"
          % (wi, a, b, a / b, sum(sr[s] for s in opn) / ne))
