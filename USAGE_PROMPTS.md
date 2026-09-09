# Hand-off prompts for the `atomic_response` code

Three self-contained prompts for someone picking up the neutrino--electron ionization
code built on `xe_response.py`. Each one is meant to be handed over verbatim.

All three assume the response tables in `atomic_response/data/darkart_output/`
(DarkART, converged $\ell'$ sum, $k' \le 378$ keV). Passing `source="darkarc"` anywhere
falls back to the original DarkARC tables with $\ell'_{\max} = 7$ — useful for showing
what the truncation cost, but not for physics.

---

## Prompt 1 — Differential cross section

> I have a Python package at `atomic_response/` that computes neutrino–electron elastic
> scattering off **bound** xenon electrons, using the DarkART/DarkARC atomic response
> function W₁(k′,q) (the ionization form factor). Please compute and plot differential
> cross sections with it.
>
> **Setup.** Work from inside `atomic_response/` (the scripts assume that CWD). The two
> modules you need are `xe_response.py` (loads the tabulated W₁) and
> `nu_eves_ionization.py` (the physics). Units are **keV throughout**; multiply by
> `HBARC2_CM2_KEV2` to convert keV⁻² → cm².
>
> **The calculation.** For each occupied orbital,
> `dσ/dT_e = 1/(4·T_e) ∫dq (dσ_free/dq)(q;E_ν) · W₁(k′,q)`, with `k′ = √(2 mₑ T_e)`,
> integrated over `q ∈ [ω, 2E_ν − ω]` where `ω = |E_B| + T_e` is the energy transfer. The
> q and ω limits are independent for a bound electron — that's the whole point, and it's
> why the free relation q² = 2mₑT no longer holds.
>
> **What to do:**
> ```python
> from nu_eves_ionization import (SMNuElectron, XeIonization, HBARC2_CM2_KEV2)
> sm  = SMNuElectron(flavor="e")            # also: antineutrino=True, flavor="mu"/"tau"
> ion = XeIonization("all", source="darkart")   # all 11 orbitals; "darkarc" = older tables
> T   = np.logspace(-3, 2, 100)             # keV
> xs  = ion.dsigma_dT(T, 200.0, sm) * HBARC2_CM2_KEV2   # cm^2/keV, E_nu = 200 keV
> ```
> Then produce:
> 1. `dσ/dT_e` vs T_e for a few E_ν (say 50, 200, 862 keV), against the free-electron
>    approximation `ion.dsigma_dT_free(T, Enu, sm)` (all Z=54 electrons) — with a **lower
>    sub-panel showing the percent difference** from the FEA.
> 2. The per-orbital breakdown via `ion.dsigma_dT(T, Enu, sm, per_shell=True)`, which
>    returns `(total, {shell: array})`.
> 3. `dσ/dω` vs the **deposited** energy `ω = |E_B| + T_e` using `ion.dsigma_dw(...)` —
>    this is what a calorimetric detector actually measures, and the step structure is the
>    atomic ionization thresholds. Compare against
>    `ion.dsigma_dw_free(w, Enu, sm, stepping=True)`, the stepping FEA.
>
> **Validity.** The DarkART tables span k′ ∈ [0.1, 378] keV, i.e. T_e up to **140 keV**;
> the result is zero outside that. Above T_e ≈ 50 keV the non-relativistic Coulomb-wave
> formalism is degrading (k′/mₑ ≳ 0.45), so treat the high end as indicative. There's also
> a known ±5–10% interpolation jitter above ~20 keV from bilinear interpolation of the
> sharp q ≈ k′ ridge — an artifact, not physics.
>
> **Sanity check before trusting anything:** `ion.sum_rule_saturation(T)` returns
> `({shell: S}, total)`, where `S` should approach the orbital occupancy 2(2ℓ+1). At
> T = 50 eV expect 80–97% per orbital (48.8/54 total); the residual is real bound–bound
> excitation strength. Use `atomic_response/plot_nu_eves_ionization.py` as a worked
> reference, and `custom.mplstyle` for plot styling.

---

## Prompt 2 — A different free cross section

> Same package as above (`atomic_response/`, keV units). **All** of the particle physics is
> isolated in one pluggable object, so a non-standard interaction drops in without touching
> the atomic machinery. I want you to explore a new `dσ_free/dT`.
>
> **The interface.** Subclass `FreeCrossSection` from `nu_eves_ionization.py` and implement
> exactly one method:
> ```python
> class MyModel(FreeCrossSection):
>     def dsigma_dT(self, T, Enu):
>         # free electron initially at rest; return in keV^-2 per keV
>         # must be vectorised over T (use np.asarray)
>         ...
> ```
> The base class handles the rest: `dsigma_dq` (the q-differential form the ionization
> integral needs), `T_max(Enu) = 2E_ν²/(mₑ+2E_ν)`, and zeroing above the kinematic
> endpoint. It converts via free-electron kinematics with `kinematics="nonrel"`
> (T = q²/2mₑ, the default and the convention W₁ is tabulated in) or `"rel"`.
>
> For a quick one-off, skip subclassing entirely:
> ```python
> from nu_eves_ionization import CallableCrossSection
> xsec = CallableCrossSection(lambda T, Enu: ...)
> ```
>
> **Already implemented, use as templates:** `SMNuElectron(flavor, antineutrino, sin2w)`;
> `ScalarMediatorNSI(g_nu, g_e, m_phi)` (adds `g_ν²g_e²Tmₑ²/[4πE_ν²(2Tmₑ+m_φ²)²]`, no SM
> interference); `VectorMediatorNSI(g_nu, g_e, m_Ap)` (adds both an SM-interference and a
> pure term). Both NSI classes take an optional `sm=` so you control the SM baseline.
>
> **What to do:** drop your model into `ion.dsigma_dT(T, Enu, xsec)` exactly as the SM one,
> and compare shapes against `SMNuElectron`. Light-mediator models rise steeply at low T —
> which is precisely where atomic binding matters, so the bound-vs-free difference is the
> interesting part. Plot the ratio to SM, and check
> `ion.effective_electron_number(T, Enu, xsec)` behaves sensibly (it should be O(40–50) at
> low T).
>
> **Two traps.** (i) Return keV⁻² per keV, not cm²; convert only at plot time with
> `HBARC2_CM2_KEV2`. (ii) If your dσ/dT has structure on a scale finer than the q-grid,
> raise `npoints` in `dsigma_dT` (default 513 Simpson nodes in ln q).
>
> Useful constants exported by the module: `M_ELECTRON`, `G_FERMI`, `SIN2_THETA_W`,
> `KEV`/`MEV`/`GEV`, `Z_XENON`.

---

## Prompt 3 — Convolving with the pp neutrino flux

> Same package (`atomic_response/`, keV units). I want flux-averaged cross sections for
> **solar pp neutrinos**, so they can be compared directly against Chen, Chi, Liu & Wu,
> [arXiv:1610.04177] Fig. 2, and turned into event rates.
>
> **The flux.** `PPNeutrinoFlux` implements the allowed β-decay spectrum,
> `dφ/dE_ν ∝ (Q + mₑ − E_ν)·[(Q + mₑ − E_ν)² − mₑ²]^½ · E_ν²` with Q = 420 keV, normalized
> to φ_pp = 5.98×10¹⁰ cm⁻²s⁻¹. Check it with `flux.mean_energy()` → should be ≈ 266 keV.
> Methods: `dphi_dE` (absolute), `normalized_dphi_dE` (unit integral), and
> `flux_average(func, E_low=0.0, npoints=161)` for ⟨·⟩ = ∫dE_ν p(E_ν)·func(E_ν).
>
> **What to do:**
> ```python
> from nu_eves_ionization import (PPNeutrinoFlux, SMNuElectron, XeIonization,
>                                 XRAY_EDGES_XE, HBARC2_CM2_KEV2)
> flux = PPNeutrinoFlux()
> sm   = SMNuElectron("e", sin2w=0.2312)     # see note below
> ion  = XeIonization("all", source="darkart")
> w    = np.logspace(np.log10(0.105), np.log10(139.8), 100)   # deposited energy, keV
> ours = ion.dsigma_dw_fluxavg(w, sm, flux)                    # bound
> sfea = ion.dsigma_dw_free_fluxavg(w, sm, flux, stepping=True, edges=XRAY_EDGES_XE)
> ```
> Plot both in Chen et al.'s units and axes — **10⁻³¹ Mb/eV on a linear y, log x** — so they
> overlay on the original. Convert with `HBARC2_CM2_KEV2 / (1e-18 * 1e3) / 1e-31`. Add a
> residual panel showing percent difference from the stepping FEA. There's a digitization of
> their Fig. 2 at `data/chen2016_fig2_rrpa.csv` (columns: pixel, T_keV, rrpa_Mb_per_eV,
> pp_steppingFEA_Mb_per_eV) — their curve ends at 30.8 keV, ours continues to 140 keV.
>
> **Three things that matter:**
> 1. Their T is the **deposited** energy ω = |E_B| + T_e, so use `dsigma_dw_*`, not
>    `dsigma_dT`. Getting this wrong shifts everything by a shell binding energy.
> 2. Pass `edges=XRAY_EDGES_XE` for the stepping FEA — those are their relativistic
>    subshell edges from Table I. The non-relativistic RHF shells give a visibly different
>    step pattern.
> 3. Use **`sin2w=0.2312`** (MS-bar at M_Z) for this comparison. The package default
>    0.23863 (low-energy effective) sits a uniform 2.5% high relative to their curves;
>    0.2312 reproduces their stepping FEA to 0.1%, so the comparison then isolates atomic
>    physics rather than a coupling convention.
>
> **Expected result:** ours/RRPA should land at 1.16, 1.08, 1.04, 1.03, 1.00, 1.02, 1.05 at
> T = 0.3, 0.5, 0.8, 1.5, 3, 12, 25 keV. If you're far from that, something is wrong.
>
> **Event rates.** For a 1 ton-yr exposure over 2–30 keV, fold in the MSW-LMA survival
> probability P_ee = 0.553 and both flavors (ν_μ/ν_τ have no charged-current diagram — use
> `SMNuElectron("mu")`), with N₀ = 6.02×10²⁹/131.293 atoms per ton. This should reproduce
> their Table II: 80.7 events for the unstepped free-electron model and 57.8 for RRPA.
> `plot_chen_comparison.py` has this check already written and passing to 0.2% / 1.9%.

---

## Reference: what lives where

| File | Role |
|---|---|
| `atomic_response/xe_response.py` | `XeResponse` — loads and interpolates the tabulated W₁(k′,q); `source=` selects DarkARC or DarkART tables |
| `atomic_response/nu_eves_ionization.py` | `FreeCrossSection` + models, `PPNeutrinoFlux`, `XeIonization` (the master formula) |
| `atomic_response/plot_nu_eves_ionization.py` | Worked example: dσ/dT_e, orbital breakdown, stepping-FEA benchmark |
| `atomic_response/plot_chen_comparison.py` | Worked example: pp flux average vs the RRPA of arXiv:1610.04177 |
| `atomic_response/digitize_chen_fig2.py` | Digitizer for Fig. 2 of that paper (writes `data/chen2016_fig2_rrpa.csv`) |
| `atomic_response/data/darkart_output/` | DarkART tables, converged ℓ′, k′ ≤ 378 keV (T_e ≤ 140 keV) |
| `atomic_response/data/Xe_*.txt` | Original DarkARC tables, ℓ′max = 7, k′ ≤ 1000 keV |
| `atomic_response/tex-notes/` | Full write-up of the formalism, validation and the RRPA comparison |
| `atomic_response/plots/` | Generated figures, tagged `_darkart` / `_darkarc` |
