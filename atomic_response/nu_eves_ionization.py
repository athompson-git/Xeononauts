"""Neutrino--electron elastic scattering (nu-EvES) off *bound* xenon electrons.

The free-electron approximation (FEA), in which the target is treated as Z electrons at
rest, fails once the energy/momentum transferred to the electron becomes comparable to
atomic scales (q ~ Z_eff alpha m_e, omega ~ |E_B|).  For reactor/solar neutrinos with
E_nu ~ O(100 keV) and sub-keV electron recoils this is exactly the relevant regime.

The many-body atomic physics is factorised into the first atomic response function
W_1(k', q) = |f^{nl}_ion(k', q)|^2 (the "ionization form factor"), tabulated by
DarkARC/DarkART [Catena, Emken, Spaldin & Tarantino, PRResearch 2 (2020) 033195,
arXiv:1912.08204] and wrapped by ``xe_response.XeResponse``.  The ionization cross
section per orbital is then

    dsigma^{nl}_ion / d ln T = (1/4) int dq (dsigma_free/dq)(q; E_nu) W_1^{nl}(T, q)

  =>  dsigma^{nl}_ion / dT    = 1/(4T) int dq (dsigma_free/dq)(q; E_nu) W_1^{nl}(T, q)

where T = k'^2/(2 m_e) is the kinetic energy of the ejected electron.  See Catena et al.
Eqs. (30)-(35), or Dutta, Ghosh, Li, Thompson & Verma [arXiv:2209.13566] Eq. (3.2).

Everything about the *particle* physics sits in ``dsigma_free/dq``, which is supplied as a
pluggable object, so non-standard interactions (light scalar/vector mediators, neutrino
magnetic moments, ...) drop straight in without touching the atomic-physics machinery.

Units: keV throughout (``KEV = 1``), i.e. cross sections come out in keV^-2 per keV.
Multiply by ``HBARC2_CM2_KEV2`` to convert keV^-2 -> cm^2.

Adrian Thompson et al., "Xenonauts".
"""

import numpy as np
from numpy import pi, sqrt
from scipy.integrate import simpson

from xe_response import BINDING_ENERGY_KEV, OCCUPANCY, SHELLS, XeResponse

# --------------------------------------------------------------------------- #
#  Constants (natural units, base unit = keV)
# --------------------------------------------------------------------------- #
KEV = 1.0
MEV = 1.0e3 * KEV
GEV = 1.0e6 * KEV

M_ELECTRON = 510.99895 * KEV
G_FERMI = 1.1663787e-5 / GEV**2          # = 1.1663787e-17 keV^-2
SIN2_THETA_W = 0.23863                   # low-energy (MS-bar) effective value, PDG

# (hbar c)^2 = (1.9732698e-8 keV cm)^2 ; converts keV^-2 -> cm^2
HBARC2_CM2_KEV2 = (1.9732698e-8)**2      # 3.8937e-16 cm^2 keV^2

Z_XENON = 54

# Relativistic subshell binding energies of xenon in X-ray notation, from the "edge"
# row of Table I of Chen, Chi, Liu & Wu [arXiv:1610.04177] (in eV, converted below).
# The K edge is not quoted there, so its Dirac-Hartree-Fock single-particle value is
# used.  Entries are (label, binding energy [keV], occupancy); they sum to Z = 54.
XRAY_EDGES_XE = [
    (34.7593 * KEV, 2),    # K     1s
    (5.4528 * KEV, 2),     # L_I   2s
    (5.1037 * KEV, 2),     # L_II  2p_1/2
    (4.7822 * KEV, 4),     # L_III 2p_3/2
    (1.1487 * KEV, 2),     # M_I   3s
    (1.0021 * KEV, 2),     # M_II  3p_1/2
    (0.9406 * KEV, 4),     # M_III 3p_3/2
    (0.6890 * KEV, 4),     # M_IV  3d_3/2
    (0.6764 * KEV, 6),     # M_V   3d_5/2
    (0.2132 * KEV, 2),     # N_I   4s
    (0.1467 * KEV, 2),     # N_II  4p_1/2
    (0.1455 * KEV, 4),     # N_III 4p_3/2
    (0.0695 * KEV, 4),     # N_IV  4d_3/2
    (0.0675 * KEV, 6),     # N_V   4d_5/2
    (0.0233 * KEV, 2),     # O_I   5s
    (0.0134 * KEV, 2),     # O_II  5p_1/2
    (0.0121 * KEV, 4),     # O_III 5p_3/2
]


# --------------------------------------------------------------------------- #
#  Free (unbound) neutrino-electron cross sections
# --------------------------------------------------------------------------- #
class FreeCrossSection:
    """Base class for a free neutrino--electron differential cross section.

    A subclass only has to provide :meth:`dsigma_dT`, the cross section differential in
    the kinetic energy T of a *free electron initially at rest*.  The conversion to the
    momentum-transfer differential ``dsigma/dq`` needed by the ionization formula is done
    here using free-electron kinematics, which is the same convention in which the
    atomic response W_1 is tabulated.

    Two conventions for the free-electron q <-> T mapping are available:

    ``kinematics="nonrel"``  T = q^2 / (2 m_e),           dT/dq = q / m_e
    ``kinematics="rel"``     T = sqrt(m_e^2 + q^2) - m_e,  dT/dq = q / (m_e + T)

    ``nonrel`` is the default because the DarkART final states are non-relativistic
    Coulomb waves labelled by T = k'^2/(2 m_e).
    """

    kinematics = "nonrel"

    def dsigma_dT(self, T, Enu):
        raise NotImplementedError

    # -- free-electron kinematics ------------------------------------------ #
    def T_of_q(self, q):
        q = np.asarray(q, dtype=float)
        if self.kinematics == "rel":
            return sqrt(M_ELECTRON**2 + q**2) - M_ELECTRON
        return q**2 / (2 * M_ELECTRON)

    def dT_dq(self, q):
        q = np.asarray(q, dtype=float)
        if self.kinematics == "rel":
            return q / sqrt(M_ELECTRON**2 + q**2)
        return q / M_ELECTRON

    def T_max(self, Enu):
        """Largest recoil kinematically available to a free electron at rest."""
        return 2 * Enu**2 / (M_ELECTRON + 2 * Enu)

    def q_max_free(self, Enu):
        """Momentum transfer corresponding to ``T_max``."""
        Tm = self.T_max(Enu)
        if self.kinematics == "rel":
            return sqrt(Tm**2 + 2 * M_ELECTRON * Tm)
        return sqrt(2 * M_ELECTRON * Tm)

    def dsigma_dq(self, q, Enu):
        """dsigma/dq for a free electron at rest; zero outside the allowed T range."""
        q = np.asarray(q, dtype=float)
        T = self.T_of_q(q)
        allowed = (T > 0.0) & (T <= self.T_max(Enu))
        Tsafe = np.where(allowed, T, 1.0)
        return np.where(allowed, self.dT_dq(q) * self.dsigma_dT(Tsafe, Enu), 0.0)


class SMNuElectron(FreeCrossSection):
    """Standard Model nu-e elastic scattering (W and Z exchange).

        dsigma/dT = (G_F^2 m_e / 2 pi) [ (g_v + g_a)^2 + (g_v - g_a)^2 (1 - T/E_nu)^2
                                         - (g_v^2 - g_a^2) m_e T / E_nu^2 ]

    with, for nu_e,        g_v = 1/2 + 2 sin^2(theta_W),  g_a = +1/2
    and, for nu_{mu,tau},  g_v = -1/2 + 2 sin^2(theta_W), g_a = -1/2.
    For antineutrinos g_a -> -g_a, which interchanges the two chiral terms.
    (Dutta et al. Eqs. 2.1-2.3.)
    """

    def __init__(self, flavor="e", antineutrino=False, sin2w=SIN2_THETA_W,
                 kinematics="nonrel"):
        if flavor not in ("e", "mu", "tau"):
            raise ValueError("flavor must be 'e', 'mu' or 'tau'")
        self.flavor = flavor
        self.antineutrino = antineutrino
        self.sin2w = sin2w
        self.kinematics = kinematics

        if flavor == "e":
            self.gv, self.ga = 0.5 + 2 * sin2w, +0.5
        else:
            self.gv, self.ga = -0.5 + 2 * sin2w, -0.5
        if antineutrino:
            self.ga = -self.ga

    def dsigma_dT(self, T, Enu):
        T = np.asarray(T, dtype=float)
        gv, ga = self.gv, self.ga
        pref = G_FERMI**2 * M_ELECTRON / (2 * pi)
        return pref * ((gv + ga)**2
                       + (gv - ga)**2 * (1 - T / Enu)**2
                       - (gv**2 - ga**2) * M_ELECTRON * T / Enu**2)

    def __repr__(self):
        return "SMNuElectron(%s%s, gv=%.4f, ga=%+.1f)" % (
            "nubar_" if self.antineutrino else "nu_", self.flavor, self.gv, self.ga)


class ScalarMediatorNSI(FreeCrossSection):
    """SM + a light scalar phi coupling to neutrinos and electrons.

        dsigma/dT - dsigma_SM/dT = g_nu^2 g_e^2 T m_e^2 / [4 pi E_nu^2 (2 T m_e + m_phi^2)^2]

    There is no SM interference term for a scalar (Dutta et al. Eq. 2.5).
    """

    def __init__(self, g_nu, g_e, m_phi, sm=None, kinematics="nonrel"):
        self.g_nu, self.g_e, self.m_phi = g_nu, g_e, m_phi
        self.sm = sm if sm is not None else SMNuElectron(kinematics=kinematics)
        self.kinematics = kinematics

    def dsigma_dT(self, T, Enu):
        T = np.asarray(T, dtype=float)
        new = (self.g_nu**2 * self.g_e**2 * T * M_ELECTRON**2
               / (4 * pi * Enu**2 * (2 * T * M_ELECTRON + self.m_phi**2)**2))
        return self.sm.dsigma_dT(T, Enu) + new


class VectorMediatorNSI(FreeCrossSection):
    """SM + a light vector A' coupling to neutrinos and electrons.

        dsigma/dT - dsigma_SM/dT = sqrt(2) G_F m_e g_v g_nu g_e / [pi (2 m_e T + m_A'^2)]
                                   + m_e g_nu^2 g_e^2 / [2 pi (2 m_e T + m_A'^2)^2]

    The first term is the interference with the SM neutral current (Dutta et al. Eq. 2.7).
    """

    def __init__(self, g_nu, g_e, m_Ap, sm=None, kinematics="nonrel"):
        self.g_nu, self.g_e, self.m_Ap = g_nu, g_e, m_Ap
        self.sm = sm if sm is not None else SMNuElectron(kinematics=kinematics)
        self.kinematics = kinematics

    def dsigma_dT(self, T, Enu):
        T = np.asarray(T, dtype=float)
        denom = 2 * M_ELECTRON * T + self.m_Ap**2
        interf = (sqrt(2.0) * G_FERMI * M_ELECTRON * self.sm.gv
                  * self.g_nu * self.g_e / (pi * denom))
        pure = M_ELECTRON * self.g_nu**2 * self.g_e**2 / (2 * pi * denom**2)
        return self.sm.dsigma_dT(T, Enu) + interf + pure


class CallableCrossSection(FreeCrossSection):
    """Wrap an arbitrary ``f(T, Enu) -> dsigma/dT`` into a FreeCrossSection."""

    def __init__(self, func, kinematics="nonrel"):
        self.func = func
        self.kinematics = kinematics

    def dsigma_dT(self, T, Enu):
        return np.asarray(self.func(T, Enu), dtype=float)


# --------------------------------------------------------------------------- #
#  Solar pp neutrino spectrum
# --------------------------------------------------------------------------- #
class PPNeutrinoFlux:
    """Solar pp neutrino spectrum, in the standard allowed beta-decay form.

    For p + p -> d + e^+ + nu_e the energy released is shared between the positron and
    the neutrino, so with the positron total energy E_e = Q + m_e - E_nu,

        dphi/dE_nu  =  A (Q + m_e - E_nu) [(Q + m_e - E_nu)^2 - m_e^2]^{1/2} E_nu^2 F ,

    which vanishes at the endpoint E_nu = Q.  This is Eq. (7) of Chen, Chi, Liu & Wu
    [arXiv:1610.04177], with Q = 420 keV and the Fermi function F ~= 1; they note it
    agrees with an explicit solar-model spectrum to within 1% for E_nu > ~10 keV.

    ``A`` is fixed by the integrated flux, so ``dphi_dE`` is returned in
    cm^-2 s^-1 keV^-1 and ``normalized_dphi_dE`` integrates to unity.
    """

    Q = 420.0 * KEV
    PHI_TOTAL = 5.98e10          # cm^-2 s^-1, SSM (Chen et al. Eq. 6)

    def __init__(self, Q=None, phi_total=None):
        if Q is not None:
            self.Q = Q
        if phi_total is not None:
            self.PHI_TOTAL = phi_total
        self._norm = self._raw_integral()

    def _shape(self, Enu):
        """Unnormalized spectral shape; zero outside 0 < E_nu < Q."""
        E = np.asarray(Enu, dtype=float)
        Ee = self.Q + M_ELECTRON - E                       # positron total energy
        arg = Ee**2 - M_ELECTRON**2                        # = p_e^2
        ok = (E > 0.0) & (E < self.Q) & (arg > 0.0)
        return np.where(ok, Ee * np.sqrt(np.where(ok, arg, 0.0)) * E**2, 0.0)

    def _raw_integral(self, npoints=4001):
        E = np.linspace(0.0, self.Q, npoints)
        return simpson(self._shape(E), x=E)

    def normalized_dphi_dE(self, Enu):
        """Spectrum normalized to unit integral, i.e. a probability density in E_nu."""
        return self._shape(Enu) / self._norm

    def dphi_dE(self, Enu):
        """Absolute differential flux [cm^-2 s^-1 keV^-1]."""
        return self.PHI_TOTAL * self.normalized_dphi_dE(Enu)

    @property
    def A(self):
        """The normalization constant of Eq. (7), for comparison with the paper."""
        return self.PHI_TOTAL / self._norm

    def mean_energy(self, npoints=4001):
        E = np.linspace(0.0, self.Q, npoints)
        return simpson(E * self.normalized_dphi_dE(E), x=E)

    def flux_average(self, func, E_low=0.0, npoints=161):
        """<func> = integral dE_nu p(E_nu) func(E_nu), with p the normalized spectrum.

        ``func`` must accept a scalar neutrino energy.  The average is over the *whole*
        spectrum (the normalization is the total flux), so a quantity that only receives
        contributions from part of the spectrum is correspondingly diluted -- this is the
        convention of Chen et al. Fig. 2.
        """
        n = npoints if npoints % 2 == 1 else npoints + 1
        E = np.linspace(max(E_low, 1e-6), self.Q, n)
        w = self.normalized_dphi_dE(E)
        vals = np.array([func(Ei) for Ei in E], dtype=float)
        return simpson(w * vals, x=E)


# --------------------------------------------------------------------------- #
#  Ionization of xenon
# --------------------------------------------------------------------------- #
class XeIonization:
    """Neutrino-induced ionization of atomic xenon, orbital by orbital.

    Parameters
    ----------
    shells : sequence of str or "all" or "total"
        Which orbitals to include.  ``"all"`` uses the 11 occupied orbitals
        individually, which is what you want because each carries its own binding
        energy and hence its own kinematic threshold.  ``"total"`` uses the
        pre-summed table (faster, but then all binding energies are set to zero).
    """

    def __init__(self, shells="all", source="darkarc"):
        if shells == "all":
            shells = list(SHELLS)
        elif shells == "total":
            shells = ["total"]
        elif isinstance(shells, str):
            shells = [shells]
        self.shells = list(shells)
        self.source = source
        self.responses = {s: XeResponse(s, keV=KEV, source=source) for s in self.shells}
        self.binding = {s: BINDING_ENERGY_KEV.get(s, 0.0) * KEV for s in self.shells}
        self.occupancy = {s: OCCUPANCY.get(s, Z_XENON) for s in self.shells}

    # -- kinematics -------------------------------------------------------- #
    @staticmethod
    def q_limits(T, Enu, EB):
        """Momentum-transfer range for a massless neutrino depositing omega = EB + T.

        The neutrino goes E_nu -> E_nu - omega with |p| = E_nu, |p'| = E_nu - omega, so
        q^2 = E_nu^2 + (E_nu - omega)^2 - 2 E_nu (E_nu - omega) cos(theta) and hence

            q_min = omega           (forward scattering)
            q_max = 2 E_nu - omega  (backward scattering)

        For a *bound* electron q and omega are independent, which is precisely why the
        free-electron relation q^2 = 2 m_e T no longer holds.
        """
        omega = EB + T
        if omega <= 0.0 or omega >= Enu:
            return None
        return omega, 2 * Enu - omega

    # -- differential cross section ---------------------------------------- #
    def dsigma_dT_shell(self, shell, T, Enu, xsec, npoints=513):
        """dsigma_ion/dT for one orbital, at a single (T, E_nu)."""
        resp = self.responses[shell]
        lims = self.q_limits(T, Enu, self.binding[shell])
        if lims is None or T <= 0.0:
            return 0.0
        qlo, qhi = lims
        # The response table only extends to q = 1 MeV; W_1 is utterly negligible there.
        qhi = min(qhi, resp.qMax)
        # dsigma_free/dq vanishes above the free kinematic endpoint anyway.
        qhi = min(qhi, xsec.q_max_free(Enu))
        if qhi <= qlo:
            return 0.0

        return resp.QIntegrateGrid(T, lambda q: xsec.dsigma_dq(q, Enu),
                                   qlo, qhi, npoints=npoints)

    def dsigma_dT(self, T, Enu, xsec, per_shell=False, npoints=513):
        """Total (summed over orbitals) dsigma_ion/dT.

        Parameters
        ----------
        T : float or array
            Kinetic energy of the ejected electron [keV].
        Enu : float
            Incident neutrino energy [keV].
        xsec : FreeCrossSection
            The free nu-e cross section defining the particle physics.
        per_shell : bool
            If True, also return a dict {shell: array} of the individual contributions.

        Returns
        -------
        array (and optionally the per-shell dict), in keV^-2 per keV.
        """
        Tarr = np.atleast_1d(np.asarray(T, dtype=float))
        parts = {s: np.zeros_like(Tarr) for s in self.shells}
        for s in self.shells:
            for i, Ti in enumerate(Tarr):
                parts[s][i] = self.dsigma_dT_shell(s, Ti, Enu, xsec, npoints=npoints)
        total = sum(parts.values())

        if np.ndim(T) == 0:
            total = float(total[0])
            parts = {s: float(v[0]) for s, v in parts.items()}
        return (total, parts) if per_shell else total

    # -- deposited energy -------------------------------------------------- #
    def dsigma_dw(self, w, Enu, xsec, per_shell=False, npoints=513):
        """dsigma_ion/d(omega), differential in the *deposited* energy.

        Ionizing orbital nl and ejecting an electron of kinetic energy T deposits
        omega = |E_B^{nl}| + T in the detector, so at fixed omega each orbital is
        sampled at its own T = omega - |E_B^{nl}| (and contributes only if positive):

            dsigma/d(omega) = sum_{nl} theta(omega - |E_B^{nl}|)
                              * dsigma^{nl}_ion/dT |_{T = omega - |E_B^{nl}|}

        This is the quantity a calorimetric detector actually measures, and the one to
        compare against the stepping free-electron approximation.
        """
        warr = np.atleast_1d(np.asarray(w, dtype=float))
        parts = {s: np.zeros_like(warr) for s in self.shells}
        for s in self.shells:
            EB = self.binding[s]
            for i, wi in enumerate(warr):
                T = wi - EB
                if T > 0.0:
                    parts[s][i] = self.dsigma_dT_shell(s, T, Enu, xsec, npoints=npoints)
        total = sum(parts.values())

        if np.ndim(w) == 0:
            total = float(total[0])
            parts = {s: float(v[0]) for s, v in parts.items()}
        return (total, parts) if per_shell else total

    # -- free-electron references ------------------------------------------ #
    def dsigma_dT_free(self, T, Enu, xsec, stepping=False):
        """Free-electron approximation (FEA), differential in electron kinetic energy.

        ``stepping=False``  ->  Z * dsigma_free/dT   (all 54 electrons free)
        ``stepping=True``   ->  sum_i theta(T - B_i) dsigma_free/dT, the "stepping FEA"
                                of Hsieh et al. [arXiv:1903.06085] Eq. (7), which counts
                                only electrons whose binding energy is below T.

        Note that the stepping FEA is naturally a statement about the *deposited*
        energy; see :meth:`dsigma_dw_free`.
        """
        Tarr = np.atleast_1d(np.asarray(T, dtype=float))
        allowed = (Tarr > 0) & (Tarr <= xsec.T_max(Enu))
        base = np.where(allowed, xsec.dsigma_dT(np.where(allowed, Tarr, 1.0), Enu), 0.0)

        if stepping:
            Ne = np.zeros_like(Tarr)
            for s in SHELLS:
                Ne += np.where(BINDING_ENERGY_KEV[s] < Tarr, OCCUPANCY[s], 0.0)
        else:
            Ne = float(Z_XENON)

        out = Ne * base
        return float(out[0]) if np.ndim(T) == 0 else out

    def dsigma_dw_free(self, w, Enu, xsec, stepping=True):
        """Stepping free-electron approximation in the deposited energy omega.

            dsigma/d(omega) = sum_{i=1}^{Z} theta(omega - B_i) dsigma_free/dT|_{T=omega}

        This is exactly Eq. (7) of Hsieh et al. [arXiv:1903.06085].
        """
        return self.dsigma_dT_free(w, Enu, xsec, stepping=stepping)

    # -- flux-averaged quantities ------------------------------------------ #
    def dsigma_dw_fluxavg(self, w, xsec, flux, npoints=513, nE=81):
        """Flux-averaged <dsigma_ion/d(omega)>, the quantity plotted by Chen et al. Fig. 2.

            <dsigma/d(omega)>(omega) = integral dE_nu p(E_nu) dsigma_ion/d(omega)(omega,E_nu)

        with ``p`` the normalized neutrino spectrum.  Note that, unlike the free case,
        there is no requirement that omega be below the free-electron endpoint
        T_max(E_nu): a bound electron lets the atom absorb momentum, so the only
        constraint is omega < E_nu.  The E_nu integration therefore starts at omega.
        """
        warr = np.atleast_1d(np.asarray(w, dtype=float))
        out = np.zeros_like(warr)
        for i, wi in enumerate(warr):
            out[i] = flux.flux_average(
                lambda E: self.dsigma_dw(wi, E, xsec, npoints=npoints),
                E_low=wi, npoints=nE)
        return float(out[0]) if np.ndim(w) == 0 else out

    def dsigma_dw_free_fluxavg(self, w, xsec, flux, stepping=True, nE=401,
                               edges=None):
        """Flux-averaged stepping free-electron approximation, Chen et al. Eq. (9).

        ``edges`` optionally overrides the shell list with ``[(binding_keV, occupancy)]``;
        pass :data:`XRAY_EDGES_XE` to use the relativistic subshell edges of Chen et al.
        Table I rather than the non-relativistic RHF shells.
        """
        warr = np.atleast_1d(np.asarray(w, dtype=float))
        table = edges if edges is not None else [
            (BINDING_ENERGY_KEV[s] * KEV, OCCUPANCY[s]) for s in SHELLS]

        def one(wi):
            Ne = sum(occ for B, occ in table if B < wi) if stepping else float(Z_XENON)
            if Ne == 0:
                return 0.0
            return Ne * flux.flux_average(
                lambda E: (xsec.dsigma_dT(wi, E) if wi <= xsec.T_max(E) else 0.0),
                E_low=0.0, npoints=nE)

        out = np.array([one(wi) for wi in warr])
        return float(out[0]) if np.ndim(w) == 0 else out

    # -- diagnostics -------------------------------------------------------- #
    def effective_electron_number(self, T, Enu, xsec, npoints=513):
        """dsigma_ion/dT divided by the single-free-electron dsigma_free/dT.

        In the impulse (high-T) regime this should approach the number of electrons
        that are effectively free, and is the cleanest check of the overall
        normalisation of W_1 and of the 1/(4T) prefactor.
        """
        num = self.dsigma_dT(T, Enu, xsec, npoints=npoints)
        den = self.dsigma_dT_free(T, Enu, xsec) / Z_XENON
        den = np.where(np.asarray(den) > 0, den, np.nan)
        return num / den

    def sum_rule_saturation(self, T, npoints=1025):
        """Impulse-approximation sum rule, per orbital.

            S^{nl}(k') = int dq  q W_1^{nl}(k', q) / (2 k'^2)

        For an electron that responds as if free this equals 1, so S^{nl} should
        approach the orbital occupancy 2(2l+1).  Two things spoil it:

        * the *physical* deficit, because bound-bound excitations are not part of the
          ionization response (this is a modest, few-to-20% effect);
        * the *numerical* truncation of the tabulated partial-wave sum at l'_max ~ 7,
          which sets in once k' r_orbital > l'_max.  Since r_orbital grows with n, the
          outer orbitals lose the sum rule first: 5p above k' ~ 10 keV, 4d above
          ~40 keV, ..., 1s only above ~500 keV.

        Use this to decide where the tables can be trusted.  Returns
        ``{shell: S}`` together with the summed value.
        """
        out = {}
        for s in self.shells:
            resp = self.responses[s]
            k = sqrt(2 * M_ELECTRON * T)
            lnq = np.linspace(np.log(resp.qMin), np.log(resp.qMax), npoints)
            q = np.exp(lnq)
            from scipy.integrate import simpson
            out[s] = simpson(resp.W1_of_k(k, q) * q**2, x=lnq) / (2 * k**2)
        return out, sum(out.values())
