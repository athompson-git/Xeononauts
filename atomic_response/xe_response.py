# Provide interpolating functions and integrals of the atomic response functions from DarkARC / DarkART
#
# The tables in data/ are the first atomic response function W_1(k', q) (a.k.a. the ionization
# form factor |f^{nl}_ion(k', q)|^2) of Catena, Emken, Spaldin & Tarantino, PRResearch 2 (2020)
# 033195 [arXiv:1912.08204].  They are dimensionless and already contain the DarkART prefactor
# 4 k'^3 / (2 pi)^3 as well as the sums over the magnetic/angular quantum numbers m, l', m'.
#
# Grid layout (rows = final electron momentum k', cols = momentum transfer q):
#     k' in logspace(0.1 keV, 1000 keV, 100)
#     q  in logspace(1.0 keV, 1000 keV, 100)

import os
import re

import numpy as np
from numpy import sqrt, exp, log10, log, pi, interp
from scipy.integrate import simpson
from scipy.interpolate import RegularGridInterpolator

# Data lives next to this module, so the class works from any working directory.
_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
_DARKART_DIR = os.path.join(_DATA_DIR, "darkart_output")

SHELLS = ["1s", "2s", "2p", "3s", "3p", "3d", "4s", "4p", "4d", "5s", "5p"]

# Occupation numbers of the neutral xenon ground state (Z = 54)
OCCUPANCY = {"1s": 2, "2s": 2, "2p": 6, "3s": 2, "3p": 6, "3d": 10,
             "4s": 2, "4p": 6, "4d": 10, "5s": 2, "5p": 6}

# Binding energies |E_B^{nl}| in keV, read off the first line of the DarkART RHF coefficient
# tables (Bunge, Barrientos & Bunge, ADNDT 53 (1993) 113) and converted from Hartree.
BINDING_ENERGY_KEV = {"1s": 33.317561, "2s": 5.152207, "2p": 4.837707,
                      "3s": 1.093235, "3p": 0.958430, "3d": 0.710730,
                      "4s": 0.213781, "4p": 0.163495, "4d": 0.075590,
                      "5s": 0.025699, "5p": 0.012443}


def _read_darkart_table(shell):
    """Read one DarkART ``Xe_<shell>_1_Table.txt``.

    Returns ``(data, (k_min, k_max), (q_min, q_max))`` with the grid ranges in keV,
    parsed from the three ``//`` header lines DarkART writes, e.g.

        // Rows correspond to values of k' [keV] in [0.1,250] (log steps)

    Reading the ranges from the file (rather than hardcoding them) is what keeps a
    re-tabulation on a different grid from silently mis-mapping every row.
    """
    path = os.path.join(_DARKART_DIR, "Xe_%s_1_Table.txt" % shell)
    ranges = []
    with open(path) as f:
        for line in f:
            if not line.startswith("//"):
                break
            m = re.search(r"\[\s*([0-9.eE+-]+)\s*,\s*([0-9.eE+-]+)\s*\]", line)
            if m:
                ranges.append((float(m.group(1)), float(m.group(2))))
    if len(ranges) != 2:
        raise ValueError("Could not parse k'/q ranges from the header of %s" % path)
    return np.genfromtxt(path, comments="//"), ranges[0], ranges[1]


class XeResponse:
    """Interpolator for the tabulated xenon atomic response function W_1(k', q).

    Parameters
    ----------
    shell : str
        One of ``SHELLS``, or ``"total"`` for the sum over all 11 occupied orbitals.
    keV : float
        Numerical value of 1 keV in the unit system the caller works in.
        ``keV=1.0`` -> everything in keV; ``keV=1e-3`` -> everything in MeV.
    loglog : bool
        If True (default), interpolate log10(W_1) bilinearly in (log10 k', log10 q).
        W_1 spans ~16 orders of magnitude, so this is much more faithful than
        linear interpolation of W_1 itself.
    """

    def __init__(self, shell, keV=1.0, loglog=True, source="darkarc"):
        if shell != "total" and shell not in SHELLS:
            raise ValueError("Unknown shell '%s'; expected 'total' or one of %s" % (shell, SHELLS))
        if source not in ("darkarc", "darkart"):
            raise ValueError("source must be 'darkarc' or 'darkart', not '%s'" % source)
        self.shell = shell
        self.source = source

        if source == "darkart":
            # DarkART writes one file per orbital and no summed table, so build
            # "total" by summing the shells (which is what the DarkARC total is).
            if shell == "total":
                loaded = [_read_darkart_table(s) for s in SHELLS]
                self.data = sum(d for d, _, _ in loaded)
                _, krange, qrange = loaded[0]
            else:
                self.data, krange, qrange = _read_darkart_table(shell)
        else:
            self.data = np.genfromtxt(os.path.join(_DATA_DIR, "Xe_%s.txt" % shell))
            krange, qrange = (0.1, 1000.0), (1.0, 1000.0)

        self.keV = keV
        self.me = 511 * self.keV
        self.qMin = qrange[0] * self.keV
        self.qMax = qrange[1] * self.keV
        self.kMin = krange[0] * self.keV
        self.kMax = krange[1] * self.keV
        # Electron kinetic energies spanned by the k' grid, T = k'^2 / (2 m_e)
        self.TMin = self.kMin**2 / (2 * self.me)
        self.TMax = self.kMax**2 / (2 * self.me)
        self.gridsize = self.data.shape[0]
        self.qGrid = np.logspace(np.log10(self.qMin), np.log10(self.qMax), self.data.shape[1])
        self.kGrid = np.logspace(np.log10(self.kMin), np.log10(self.kMax), self.data.shape[0])
        self.TGrid = self.kGrid**2 / (2 * self.me)
        self.dlnq = log10(self.qGrid[1]) - log10(self.qGrid[0])
        self.dlnk = log10(self.kGrid[1]) - log10(self.kGrid[0])
        self.qGrid_edges = np.logspace(log10(self.qMin) - self.dlnq / 2, log10(self.qMax) + self.dlnq / 2, 101)
        self.kGrid_edges = np.logspace(log10(self.kMin) - self.dlnk / 2, log10(self.kMax) + self.dlnk / 2, 101)
        self.delq = self.qGrid_edges[1:] - self.qGrid_edges[:-1]
        self.delk = self.kGrid_edges[1:] - self.kGrid_edges[:-1]

        # Shell bookkeeping (None for the summed "total" table)
        self.occupancy = OCCUPANCY.get(shell)
        self.binding_energy = (BINDING_ENERGY_KEV[shell] * self.keV
                               if shell in BINDING_ENERGY_KEV else None)

        # Build the interpolator once, rather than on every evaluation.
        self.loglog = loglog
        if loglog:
            self._interp = RegularGridInterpolator(
                (log10(self.kGrid), log10(self.qGrid)),
                log10(np.maximum(self.data, 1e-300)),
                bounds_error=False, fill_value=None)   # fill_value=None -> linear extrapolation
        else:
            self._interp = RegularGridInterpolator(
                (self.kGrid, self.qGrid), self.data,
                bounds_error=False, fill_value=None)

    # ------------------------------------------------------------------ #
    #  Response function
    # ------------------------------------------------------------------ #
    def W1_of_k(self, k, q):
        """W_1(k', q), vectorised; k' is the final-state electron momentum."""
        k, q = np.broadcast_arrays(np.atleast_1d(np.asarray(k, dtype=float)),
                                   np.atleast_1d(np.asarray(q, dtype=float)))

        # W_1 vanishes as q^2 for q -> 0: the q-independent piece of the transition
        # operator exp(i q.r) -> 1 is killed by orthogonality of the atomic states.
        # So rescale from the lowest tabulated q rather than extrapolating blindly.
        q_eval = np.where(q < self.qMin, self.qMin, q)
        lowq_scaling = (q / self.qMin)**2

        # Clip k' into the tabulated window; outside it the response is zeroed below.
        k_eval = np.clip(k, self.kMin, self.kMax)

        pts = (np.stack([log10(k_eval), log10(q_eval)], axis=-1) if self.loglog
               else np.stack([k_eval, q_eval], axis=-1))
        vals = self._interp(pts)
        if self.loglog:
            vals = 10.0**vals

        vals = np.where(q < self.qMin, vals * lowq_scaling, vals)
        vals = np.where(q > self.qMax, 0.0, vals)
        vals = np.where((k < self.kMin) | (k > self.kMax), 0.0, vals)
        return vals

    def W1(self, T, q):
        """W_1 as a function of the electron kinetic energy T = k'^2 / (2 m_e)."""
        T = np.asarray(T, dtype=float)
        k = sqrt(2 * self.me * np.maximum(T, 0.0))
        out = self.W1_of_k(k, q)
        return out if np.ndim(T) or np.ndim(q) else float(out[0])

    # ------------------------------------------------------------------ #
    #  Integrals
    # ------------------------------------------------------------------ #
    def QIntegrateGrid(self, T, wgtfunc, q_low, q_high, npoints=513):
        """Deterministic replacement for ``QIntegrate``: Simpson quadrature in ln q of

            (1 / 4T) * int_{q_low}^{q_high} dq  W_1(T, q) * wgtfunc(q)

        Note the 1/(4T).  With the DarkART normalisation of W_1 the ionisation cross
        section is dsigma/dln E_e = (1/4) int dq (dsigma_free/dq) W_1; see Catena et al.
        Eqs. (30)-(35), or Dutta et al. [arXiv:2209.13566] Eq. (3.2).  The legacy
        ``QIntegrate`` below carries 1/(8T) instead, i.e. a factor of two less.
        """
        # Guard the degenerate case q_high -> q_low, which happens at the very bottom
        # of a neutrino-energy integration (there q_max = 2E_nu - omega collapses onto
        # q_min = omega) and would otherwise give a log grid of zero width.
        if T <= 0.0 or q_high <= q_low * (1.0 + 1e-9):
            return 0.0
        n = npoints if npoints % 2 == 1 else npoints + 1
        lnq = np.linspace(log(q_low), log(q_high), n)
        q = np.exp(lnq)
        integrand = q * self.W1(T, q) * np.asarray(wgtfunc(q), dtype=float)  # dq = q dlnq
        return simpson(integrand, x=lnq) / (4 * T)

    # -- Monte-Carlo versions, kept for backwards compatibility -------- #
    def DblIntegrate(self, wgtfunc, q_low, q_high, T_low, T_high, nsamples=1000):
        # We use logarithmic MC integration here
        def f(T, q):
            return T * q * self.W1(T, q) * wgtfunc(T, q)

        integrand = np.vectorize(f)

        dq_grid = 10**np.random.uniform(log10(q_low), log10(q_high), nsamples)
        dT_grid = 10**np.random.uniform(log10(T_low), log10(T_high), nsamples)

        volume = (log10(q_high) - log10(q_low)) * (log10(T_high) - log10(T_low)) * log(10)**2

        return volume * np.sum(integrand(dT_grid, dq_grid)) / nsamples

    def TIntegrate(self, q, wgtfunc, T_low, T_high, nsamples=1000):
        # We use logarithmic MC integration here
        def f(T):
            return T * self.W1(T, q) * (1 / (8 * T)) * wgtfunc(T)  # factor of T for log-MC

        integrand = np.vectorize(f)

        dT_grid = 10**np.random.uniform(log10(T_low), log10(T_high), nsamples)

        volume = (log10(T_high) - log10(T_low)) * log(10)

        return np.sum(volume * integrand(dT_grid) / nsamples)

    def QIntegrate(self, T, wgtfunc, q_low, q_high, nsamples=1000):
        # We use logarithmic MC integration here
        def f(q):
            return q * self.W1(T, q) * (1 / (8 * T)) * wgtfunc(q)  # factor of q for log-MC

        integrand = np.vectorize(f)

        dq_grid = 10**np.random.uniform(log10(q_low), log10(q_high), nsamples)

        volume = (log10(q_high) - log10(q_low)) * log(10)

        return np.sum(volume * integrand(dq_grid) / nsamples)
