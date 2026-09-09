"""Digitize Fig. 2 of Chen, Chi, Liu & Wu, arXiv:1610.04177v2.

That figure shows the *flux-averaged* differential cross section for neutrino ionization
of xenon, <dsigma/dT>, in Mb/eV, for solar pp and 7Be(862, 384 keV) electron neutrinos.
Solid lines are the ab initio RRPA calculation; dashed lines are the stepping
free-electron approximation.

The figure is embedded in the PDF as a 1200x744 bitmap, so we extract it and
digitize by colour.  Axis calibration comes from the tick marks themselves:

    x:  7 major ticks (0.2, 0.5, 1, 2, 5, 10, 20 keV) -> 394.69 px/decade
    y:  6 major ticks (1..6 x 10^-31 Mb/eV), linear; the bottom frame lands on ~0

Both fits have sub-pixel residuals (see ``--report``).

What we extract: the *lowest* curve cluster in each pixel column, over the union of the
black/red/blue curve colours.  The pp RRPA curve is the lowest of all six curves
everywhere it is resolved, and below ~1 keV the three sources are degenerate to within
the line width (the paper notes the trends show "little dependence on neutrino sources").
We also extract the black-only upper cluster, which is the pp stepping-FEA curve, and use
it as a cross-check on the analytic stepping FEA.

Usage
-----
    python digitize_chen_fig2.py            # writes data/chen2016_fig2_rrpa.csv
    python digitize_chen_fig2.py --report   # also prints the calibration report
    python digitize_chen_fig2.py --overlay  # writes an overlay PNG for visual QA
"""

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
PDF = os.path.join(_HERE, os.pardir, "references", "Chen_solar_nu_RRPA_1610.04177v2.pdf")
PAGE = 7                    # 0-indexed page carrying Fig. 2
OUT_CSV = os.path.join(_HERE, "data", "chen2016_fig2_rrpa.csv")

# --- figure geometry, measured from the bitmap ---------------------------- #
FRAME = dict(left=169, right=1151, top=50, bottom=657)
LEGEND = dict(r0=353, r1=638, c0=665, c1=1128)     # padded legend rectangle

X_TICK_PX = np.array([287.5, 444.5, 563.5, 682.5, 839.5, 958.5, 1076.5])
X_TICK_T = np.array([0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0])          # keV
Y_TICK_PX = np.array([49.5, 151.5, 252.5, 354.5, 455.5, 557.5])
Y_TICK_V = np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0]) * 1e-31          # Mb/eV

# Mb/eV -> cm^2/keV :  1 Mb = 1e-18 cm^2, and per eV -> per keV is x1e3
MBPEREV_TO_CM2PERKEV = 1e-18 * 1e3


def load_bitmap():
    import fitz
    doc = fitz.open(PDF)
    xref = doc[PAGE].get_images(full=True)[0][0]
    pix = fitz.Pixmap(doc, xref)
    arr = np.frombuffer(pix.samples, dtype=np.uint8)
    arr = arr.reshape(pix.height, pix.width, pix.n)[:, :, :3].astype(int)
    return arr


def calibration():
    ax = np.polyfit(np.log10(X_TICK_T), X_TICK_PX, 1)     # px = a*log10 T + b
    ay = np.polyfit(Y_TICK_PX, Y_TICK_V, 1)               # val = a*row + b
    return ax, ay


def colour_masks(a):
    """Boolean masks for the black, red and blue curve inks."""
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    mx = a.max(axis=2)
    spread = mx - a.min(axis=2)
    black = (mx < 100) & (spread < 25)                    # grey shell-edge lines are >120
    red = (R.astype(int) - np.maximum(G, B)) > 40
    blue = (B.astype(int) - np.maximum(R, G)) > 40
    return black, red, blue


def clusters(rows, gap=2):
    """Group sorted row indices into contiguous runs; return their centres."""
    if len(rows) == 0:
        return []
    out, cur = [], [rows[0]]
    for r in rows[1:]:
        if r - cur[-1] <= gap:
            cur.append(r)
        else:
            out.append(cur)
            cur = [r]
    out.append(cur)
    return [float(np.mean(c)) for c in out]


def digitize():
    a = load_bitmap()
    black, red, blue = colour_masks(a)
    union = black | red | blue

    # Blank the frame, its inward-pointing tick marks (they reach ~10 px into the
    # panel on all four sides and are the same black as the curves) and the legend.
    for m in (black, union):
        m[: FRAME["top"] + 11, :] = False
        m[FRAME["bottom"] - 10:, :] = False
        m[:, : FRAME["left"] + 7] = False
        m[:, FRAME["right"] - 6:] = False
        m[LEGEND["r0"]:LEGEND["r1"], LEGEND["c0"]:LEGEND["c1"]] = False

    ax, ay = calibration()
    recs = []
    for c in range(FRAME["left"] + 7, FRAME["right"] - 6):
        cu = clusters(np.where(union[:, c])[0])
        if not cu:
            continue
        bl = clusters(np.where(black[:, c])[0])
        T = 10.0 ** ((c - ax[1]) / ax[0])
        rrpa = ay[0] * max(cu) + ay[1]                    # lowest curve = pp RRPA
        # pp stepping-FEA: the upper of the two black clusters, when both are resolved
        fea = ay[0] * min(bl) + ay[1] if len(bl) >= 2 else np.nan
        recs.append((c, T, rrpa, fea))
    return np.array(recs), a, (black, union), (ax, ay)


def main():
    recs, a, masks, (ax, ay) = digitize()
    col, T, rrpa, fea = recs.T

    if "--report" in sys.argv:
        print("x fit:  px = %.4f*log10(T/keV) + %.4f" % tuple(ax))
        print("        residuals [px]:",
              np.round(X_TICK_PX - np.polyval(ax, np.log10(X_TICK_T)), 3))
        print("        frame spans T = %.4f .. %.3f keV"
              % (10 ** ((FRAME["left"] - ax[1]) / ax[0]),
                 10 ** ((FRAME["right"] - ax[1]) / ax[0])))
        print("y fit:  val = %.6e*row + %.6e  [Mb/eV]" % tuple(ay))
        print("        residuals [1e-31]:",
              np.round((Y_TICK_V - np.polyval(ay, Y_TICK_PX)) / 1e-31, 4))
        print("        bottom frame -> %.4f e-31 (should be ~0)"
              % (np.polyval(ay, FRAME["bottom"]) / 1e-31))
        print("digitized %d columns, T = %.4f .. %.2f keV" % (len(T), T.min(), T.max()))
        print("RRPA range: %.3f .. %.3f e-31 Mb/eV" % (rrpa.min() / 1e-31, rrpa.max() / 1e-31))
        print("black-dashed (stepping FEA) recovered in %d columns" % np.isfinite(fea).sum())

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    hdr = ("Digitized from Fig. 2 of Chen, Chi, Liu & Wu, arXiv:1610.04177v2.\n"
           "Flux-averaged <dsigma/dT> for neutrino ionization of Xe.\n"
           "col_px, T_keV, rrpa_Mb_per_eV, pp_steppingFEA_Mb_per_eV (nan where unresolved)\n"
           "rrpa = lowest resolved curve = pp RRPA (the three sources are degenerate\n"
           "below ~1 keV); T < 0.25 keV are the paper's unjoined dotted points.")
    np.savetxt(OUT_CSV, np.column_stack([col, T, rrpa, fea]),
               delimiter=",", header=hdr, fmt="%.6g")
    print("wrote %s (%d rows)" % (OUT_CSV, len(T)))

    if "--overlay" in sys.argv:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axx = plt.subplots(figsize=(13, 8))
        axx.imshow(a)
        rows_r = (rrpa - ay[1]) / ay[0]
        rows_f = (fea - ay[1]) / ay[0]
        axx.plot(col, rows_r, ".", ms=2.2, color="#00ff00", label="extracted RRPA (lowest)")
        axx.plot(col, rows_f, ".", ms=2.2, color="#ff00ff", label="extracted pp stepping FEA")
        for t in X_TICK_T:
            axx.axvline(np.polyval(ax, np.log10(t)), color="#00ffff", lw=0.5)
        for v in Y_TICK_V:
            axx.axhline((v - ay[1]) / ay[0], color="#00ffff", lw=0.5)
        axx.legend(loc="lower left")
        axx.set_title("digitization QA overlay")
        fig.tight_layout()
        fig.savefig(os.path.join(_HERE, "chen_fig2_digitization_qa.png"), dpi=110)
        print("wrote chen_fig2_digitization_qa.png")


if __name__ == "__main__":
    main()
