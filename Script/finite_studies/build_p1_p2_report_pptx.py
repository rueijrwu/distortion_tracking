"""Build the simplified 4-slide, large-font P1_P2_Report.pptx.

Slides:
  1. Simple corneal biometry diagram (no rays, large font)
  2. Matched +1.0000 um P1 shift table (black-and-white style, large font)
  3. Zero-translation calibration protocol defining the forward model (large font)
  4. 4x1 time-series simulation separating alpha = 1 arcmin and y = 1 um (large font)

Run from the repository root:
  python Script/finite_studies build_p1_p2_report_pptx
"""

from __future__ import annotations

import posixpath
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import least_squares

SCRIPT_DIR = Path(__file__).resolve().parents[1]
FINITE_DIR = Path(__file__).resolve().parent
for p in (str(SCRIPT_DIR), str(FINITE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from p1_p2_3d_pose_separation import FD_STEP, NONZERO_CONIC, forward_3d

ROOT = SCRIPT_DIR.parent
TEMPLATE_PPTX = ROOT / "Dual Purkinje image via P1 and P2.pptx"
OUTPUT_PPTX = ROOT / "P1_P2_Report.pptx"
RUN_DIR = ROOT / "runs" / "build_p1_p2_report_pptx"

EMU_PER_INCH = 914400
SLIDE_W_IN = 13.333333333333334
SLIDE_H_IN = 7.5
SLIDE_W_EMU = 12192000
SLIDE_H_EMU = 6858000


def emu(inches: float) -> int:
    return int(round(inches * EMU_PER_INCH))


def setup_mpl():
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 14,
        "axes.edgecolor": "#000000",
        "axes.linewidth": 1.2,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


# ---------------------------------------------------------------------------
# 1. Slide 1 Figure: Simple Corneal Biometry Only (No Rays, Large Font)
# ---------------------------------------------------------------------------
def make_fig1_eye_biometry(path: Path):
    setup_mpl()
    fig, ax = plt.subplots(figsize=(12.23, 6.25), dpi=300)

    R1, K1, t, R2, K2 = 7.77, -0.15, 0.55, 6.40, -0.275
    y_a = np.linspace(-4.8, 4.8, 400)
    z1 = (y_a**2) / (R1 + np.sqrt(R1**2 - (1 + K1) * y_a**2))
    y_b = np.linspace(-4.5, 4.5, 400)
    z2 = t + (y_b**2) / (R2 + np.sqrt(R2**2 - (1 + K2) * y_b**2))
    z1_on_b = (y_b**2) / (R1 + np.sqrt(R1**2 - (1 + K1) * y_b**2))

    # Corneal tissue cross-section (clean minimal B&W / neutral gray)
    ax.fill_betweenx(y_b, z1_on_b, z2, color="#E4E9EC", alpha=0.95)
    ax.plot(z1, y_a, color="#000000", lw=3.2)
    ax.plot(z2, y_b, color="#4A4A4A", lw=3.0, ls="--")

    # Optical axis
    ax.axhline(0.0, color="#666666", ls=":", lw=1.4)
    ax.text(14.9, -0.32, "Optical axis (+Z)", fontsize=14, color="#333333", ha="right", va="top")

    # Surface & stroma biometry labels (large, placed cleanly outside curves)
    ax.annotate("Anterior cornea (P1)\n$R_1 = 7.77$ mm, $K_1 = -0.150$",
                xy=(0.42, 2.55), xytext=(-4.20, 3.70),
                arrowprops=dict(arrowstyle="-|>", color="#000000", lw=1.6),
                fontsize=14.5, fontweight="bold", color="#000000", ha="left", va="center")

    ax.annotate("Posterior cornea (P2)\n$R_2 = 6.40$ mm, $K_2 = -0.275$",
                xy=(1.12, 2.55), xytext=(2.85, 3.95),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.6),
                fontsize=14.5, fontweight="bold", color="#222222", ha="left", va="center")

    ax.annotate("Cornea thickness\n$t = 0.55$ mm, $n = 1.36873$",
                xy=(0.35, -1.10), xytext=(-4.20, -3.35),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.5),
                fontsize=14.5, fontweight="bold", color="#222222", ha="left", va="center")

    # Key axial points: C2 (6.95 mm), C1 (7.77 mm), C_rot (13.80 mm)
    ax.scatter([6.95, 7.77, 13.80], [0.0, 0.0, 0.0], s=[130, 130, 150],
               c=["#555555", "#000000", "#000000"], zorder=5, edgecolors="white", linewidths=1.2)

    ax.annotate("$C_2$ (posterior center)\n$z = 6.95$ mm",
                xy=(6.95, 0.14), xytext=(5.15, 1.85),
                arrowprops=dict(arrowstyle="-", color="#444444", lw=1.4),
                fontsize=14.5, fontweight="bold", color="#222222", ha="center", va="bottom")

    ax.annotate("$C_1$ (anterior center)\n$z = 7.77$ mm",
                xy=(7.77, 0.14), xytext=(9.65, 1.85),
                arrowprops=dict(arrowstyle="-", color="#000000", lw=1.4),
                fontsize=14.5, fontweight="bold", color="#000000", ha="center", va="bottom")

    ax.annotate("$C_{\\mathrm{rot}}$ (rotation center)\n$z = 13.80$ mm",
                xy=(13.80, 0.16), xytext=(13.10, 1.85),
                arrowprops=dict(arrowstyle="-", color="#000000", lw=1.4),
                fontsize=14.5, fontweight="bold", color="#000000", ha="center", va="bottom")

    # 0.82 mm center offset bracket
    ax.annotate("", xy=(6.95, -1.25), xytext=(7.77, -1.25),
                arrowprops=dict(arrowstyle="<->", color="#000000", lw=2.0))
    ax.text(7.36, -1.55, "0.82 mm center offset", fontsize=14.5, fontweight="bold",
            color="#000000", ha="center", va="top")

    # Lever arms from C_rot
    ax.annotate("", xy=(7.77, -2.85), xytext=(13.80, -2.85),
                arrowprops=dict(arrowstyle="<->", color="#000000", lw=1.8))
    ax.text(10.78, -2.65, "$L_1 = 6.03$ mm ($C_1$ to $C_{\\mathrm{rot}}$)",
            fontsize=14.5, fontweight="bold", color="#000000", ha="center", va="bottom")

    ax.annotate("", xy=(6.95, -4.15), xytext=(13.80, -4.15),
                arrowprops=dict(arrowstyle="<->", color="#444444", lw=1.8))
    ax.text(10.38, -3.95, "$L_2 = 6.85$ mm ($C_2$ to $C_{\\mathrm{rot}}$)",
            fontsize=14.5, fontweight="bold", color="#333333", ha="center", va="bottom")

    ax.set_xlim(-4.5, 15.2)
    ax.set_ylim(-5.2, 5.2)
    ax.set_xlabel("Axial depth from anterior corneal apex, z (mm)", fontsize=15.5, fontweight="bold", color="#000000", labelpad=8)
    ax.set_ylabel("Transverse height (mm)", fontsize=15.5, fontweight="bold", color="#000000", labelpad=8)
    ax.tick_params(labelsize=14, colors="#000000")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#DCDCDC", lw=0.7)

    fig.subplots_adjust(left=0.085, right=0.985, top=0.96, bottom=0.13)
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. Slide 4 Simulation & 4x1 Large-Font Figure
# ---------------------------------------------------------------------------
def run_step_simulation():
    """Simulate frames t = 0..20 and invert every frame blindly using the 3D forward model."""
    frames = np.arange(21, dtype=int)
    alpha_true = np.where((frames >= 5) & (frames < 10), 1.0, 0.0)  # arcmin
    y_true = np.where(frames >= 15, 1.0, 0.0)                        # um

    poses_true = np.column_stack((
        alpha_true / 60.0,
        np.zeros_like(frames, dtype=float),
        np.zeros_like(frames, dtype=float),
        y_true * 1e-3,
        np.zeros_like(frames, dtype=float),
    ))
    xy0, _ = forward_3d(np.zeros(5), NONZERO_CONIC)
    obs_all, _ = forward_3d(poses_true, NONZERO_CONIC)  # (21, 8, 2) mm

    # Sensor Y shift on Cam 1, F1 (in um)
    p1_y_um = (obs_all[:, 0, 1] - xy0[0, 1]) * 1000.0
    p2_y_um = (obs_all[:, 4, 1] - xy0[4, 1]) * 1000.0

    # Blind 5-DOF forward-model inversion per frame starting from neutral (0, 0, 0, 0, 0)
    offsets5 = np.vstack((np.zeros(5), np.diag(FD_STEP), -np.diag(FD_STEP)))
    bounds_lo = np.array([-25.0, -25.0, -1.0, -1.0, -1.0])
    bounds_hi = np.array([25.0, 25.0, 1.0, 1.0, 1.0])

    alpha_est = np.zeros(len(frames), dtype=float)
    y_est = np.zeros(len(frames), dtype=float)

    for i, obs in enumerate(obs_all):
        cache = [None, None, None]

        def eval_rj(q):
            if cache[0] is not None and np.array_equal(cache[0], q):
                return cache[1], cache[2]
            xy_b, _ = forward_3d(q[None, :] + offsets5, NONZERO_CONIC)
            r_um = (1000.0 * (xy_b[0] - obs)).ravel()
            d_um = 1000.0 * (xy_b[1:6] - xy_b[6:11])
            J = np.moveaxis(d_um, 0, -1).reshape(16, 5) / (2.0 * FD_STEP[None, :])
            cache[0], cache[1], cache[2] = q.copy(), r_um, J
            return r_um, J

        fit = least_squares(
            lambda q: eval_rj(q)[0],
            np.zeros(5),
            jac=lambda q: eval_rj(q)[1],
            bounds=(bounds_lo, bounds_hi),
            x_scale="jac",
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
        )
        assert fit.success, f"Inverse solve failed at frame {i}"
        alpha_est[i] = fit.x[0] * 60.0    # arcmin
        y_est[i] = fit.x[3] * 1000.0      # um

    max_a_err = float(np.max(np.abs(alpha_est - alpha_true)))
    max_y_err = float(np.max(np.abs(y_est - y_true)))
    assert max_a_err < 1e-6 and max_y_err < 1e-6, f"Recovery error too large: {max_a_err}, {max_y_err}"
    print(f"Step simulation verified: max |alpha err| = {max_a_err:.2e} arcmin, max |y err| = {max_y_err:.2e} um", flush=True)
    return frames, p1_y_um, p2_y_um, alpha_true, alpha_est, y_true, y_est


def make_fig4_step_simulation(path: Path):
    setup_mpl()
    frames, p1_y, p2_y, a_true, a_est, y_true, y_est = run_step_simulation()

    fig, axes = plt.subplots(4, 1, figsize=(12.23, 6.28), dpi=300, sharex=True,
                             gridspec_kw={"hspace": 0.22})

    # Subtle shaded bands marking the two commanded intervals
    for ax in axes:
        ax.axvspan(5, 10, color="#F2F2F2", zorder=0)
        ax.axvspan(15, 20, color="#EAEAEA", zorder=0)
        for xv in (5, 10, 15):
            ax.axvline(xv, color="#888888", ls=":", lw=1.2, zorder=1)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#DDDDDD", lw=0.7, zorder=0)
        ax.tick_params(labelsize=14, colors="#000000")

    # Extend final step visually to 20.4 so frame 20 plateau is clear
    t_ext = np.append(frames.astype(float), 20.5)

    def plot_step_and_pts(ax, y_vals, color, lw=2.8, label=None):
        ax.step(t_ext, np.append(y_vals, y_vals[-1]), where="post", color=color, lw=lw, zorder=3, label=label)
        ax.plot(frames, y_vals, "o", color=color, ms=6.0, zorder=4)

    # Panel 1: P1 Y shift
    plot_step_and_pts(axes[0], p1_y, "#000000")
    axes[0].set_ylabel("P1 Y (µm)", fontsize=15, fontweight="bold", color="#000000")
    axes[0].set_ylim(-0.56, 0.14)
    axes[0].set_yticks([-0.4, -0.2, 0.0])
    axes[0].text(7.5, 0.03, "α = 1 arcmin", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color="#333333")
    axes[0].text(17.5, 0.03, "y = 1 µm", ha="center", va="bottom", fontsize=13.5, fontweight="bold", color="#333333")
    axes[0].text(7.5, -0.39, "−0.349 µm", ha="center", va="top", fontsize=13.5, fontweight="bold", color="#000000")
    axes[0].text(17.5, -0.24, "−0.199 µm", ha="center", va="top", fontsize=13.5, fontweight="bold", color="#000000")

    # Panel 2: P2 Y shift
    plot_step_and_pts(axes[1], p2_y, "#000000")
    axes[1].set_ylabel("P2 Y (µm)", fontsize=15, fontweight="bold", color="#000000")
    axes[1].set_ylim(-0.72, 0.14)
    axes[1].set_yticks([-0.5, -0.25, 0.0])
    axes[1].text(7.5, -0.51, "−0.464 µm  (1.33 × P1)", ha="center", va="top", fontsize=13.5, fontweight="bold", color="#000000")
    axes[1].text(17.5, -0.26, "−0.211 µm  (1.06 × P1)", ha="center", va="top", fontsize=13.5, fontweight="bold", color="#000000")

    # Panel 3: Recovered alpha
    axes[2].step(t_ext, np.append(a_true, a_true[-1]), where="post", color="#888888", ls="--", lw=2.0, zorder=2, label="True")
    plot_step_and_pts(axes[2], a_est, "#000000", label="Forward model estimate")
    axes[2].set_ylabel("α (arcmin)", fontsize=15, fontweight="bold", color="#000000")
    axes[2].set_ylim(-0.22, 1.32)
    axes[2].set_yticks([0.0, 0.5, 1.0])
    axes[2].legend(loc="upper right", ncol=2, fontsize=12.5, frameon=False)

    # Panel 4: Recovered y
    axes[3].step(t_ext, np.append(y_true, y_true[-1]), where="post", color="#888888", ls="--", lw=2.0, zorder=2, label="True")
    plot_step_and_pts(axes[3], y_est, "#000000", label="Forward model estimate")
    axes[3].set_ylabel("y (µm)", fontsize=15, fontweight="bold", color="#000000")
    axes[3].set_xlabel("Frame (t)", fontsize=16, fontweight="bold", color="#000000", labelpad=6)
    axes[3].set_ylim(-0.22, 1.32)
    axes[3].set_yticks([0.0, 0.5, 1.0])
    axes[3].set_xlim(-0.4, 20.6)
    axes[3].set_xticks([0, 5, 10, 15, 20])

    fig.subplots_adjust(left=0.11, right=0.985, top=0.96, bottom=0.11)
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. Clean Black-and-White OOXML Shape Builders (Large Font)
# ---------------------------------------------------------------------------
def _rpr(sz_pt: float, bold: bool = False, color_hex: str = "000000") -> str:
    b_attr = ' b="1"' if bold else ""
    return (
        f'<a:rPr lang="en-US" sz="{int(round(sz_pt * 100))}"{b_attr} dirty="0">'
        f'<a:solidFill><a:srgbClr val="{color_hex}"/></a:solidFill>'
        f'<a:latin typeface="Arial"/><a:cs typeface="Arial"/></a:rPr>'
    )


def xml_title_shape(shape_id: int, text: str) -> str:
    x, y, cx, cy = emu(0.45), emu(0.20), emu(12.43), emu(0.56)
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="Title 1"/>'
        f'<p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="title"/></p:nvPr></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm></p:spPr>'
        f'<p:txBody><a:bodyPr anchor="ctr"><a:noAutofit/></a:bodyPr><a:lstStyle/>'
        f'<a:p><a:pPr algn="ctr"/>'
        f'<a:r>{_rpr(28.0, bold=True, color_hex="000000")}<a:t>{escape(text)}</a:t></a:r>'
        f'</a:p></p:txBody></p:sp>'
    )


def xml_bw_table(shape_id: int, x_in: float, y_in: float, w_in: float, h_in: float,
                 col_fracs: list[float], rows: list[list[str]], font_pt: float = 18.0,
                 col_aligns: list[str] | None = None) -> str:
    """Pure black-and-white booktabs-style PowerPoint table (white fills, black rules & text)."""
    x, y, cx, cy = emu(x_in), emu(y_in), emu(w_in), emu(h_in)
    frac_sum = sum(col_fracs)
    col_emus = [int(round(cx * f / frac_sum)) for f in col_fracs]
    col_emus[-1] += cx - sum(col_emus)

    n_rows = len(rows)
    row_h = cy // n_rows
    row_hs = [row_h] * n_rows
    row_hs[-1] += cy - sum(row_hs)
    col_aligns = col_aligns or ["l"] * len(col_fracs)

    grid_cols = "".join(f'<a:gridCol w="{w}"/>' for w in col_emus)
    tr_xml = []
    for r_i, row in enumerate(rows):
        is_hdr = (r_i == 0)
        is_last = (r_i == n_rows - 1)
        tcs = []
        for c_i, val in enumerate(row):
            algn = "ctr" if is_hdr else col_aligns[c_i]
            lines = val.split("\n")
            p_xml = "".join(
                f'<a:p><a:pPr algn="{algn}"><a:buNone/></a:pPr>'
                f'<a:r>{_rpr(font_pt, bold=is_hdr, color_hex="000000")}<a:t>{escape(ln)}</a:t></a:r></a:p>'
                for ln in lines
            )
            ln_l = '<a:lnL w="0"><a:noFill/></a:lnL>'
            ln_r = '<a:lnR w="0"><a:noFill/></a:lnR>'
            if is_hdr:
                ln_t = '<a:lnT w="22860"><a:solidFill><a:srgbClr val="000000"/></a:solidFill></a:lnT>'
                ln_b = '<a:lnB w="15875"><a:solidFill><a:srgbClr val="000000"/></a:solidFill></a:lnB>'
            else:
                ln_t = '<a:lnT w="6350"><a:solidFill><a:srgbClr val="BFBFBF"/></a:solidFill></a:lnT>' if r_i > 1 else '<a:lnT w="0"><a:noFill/></a:lnT>'
                ln_b = ('<a:lnB w="22860"><a:solidFill><a:srgbClr val="000000"/></a:solidFill></a:lnB>'
                        if is_last else '<a:lnB w="6350"><a:solidFill><a:srgbClr val="BFBFBF"/></a:solidFill></a:lnB>')
            tcs.append(
                f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{p_xml}</a:txBody>'
                f'<a:tcPr marL="65000" marR="65000" marT="45000" marB="45000" anchor="ctr">'
                f'{ln_l}{ln_r}{ln_t}{ln_b}'
                f'<a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill></a:tcPr></a:tc>'
            )
        tr_xml.append(f'<a:tr h="{row_hs[r_i]}">' + "".join(tcs) + "</a:tr>")

    return (
        f'<p:graphicFrame><p:nvGraphicFramePr><p:cNvPr id="{shape_id}" name="Table {shape_id}"/>'
        f'<p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
        f'<p:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></p:xfrm>'
        f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
        f'<a:tbl><a:tblPr/><a:tblGrid>{grid_cols}</a:tblGrid>' + "".join(tr_xml)
        + '</a:tbl></a:graphicData></a:graphic></p:graphicFrame>'
    )


def xml_protocol_box(shape_id: int, x_in: float, y_in: float, w_in: float, h_in: float,
                     heading: str, lines: list[str], head_pt: float = 20.0, body_pt: float = 18.0) -> str:
    x, y, cx, cy = emu(x_in), emu(y_in), emu(w_in), emu(h_in)
    paras = [
        f'<a:p><a:pPr><a:spcAft><a:spcPts val="450"/></a:spcAft></a:pPr>'
        f'<a:r>{_rpr(head_pt, bold=True, color_hex="000000")}<a:t>{escape(heading)}</a:t></a:r></a:p>'
    ]
    for line in lines:
        paras.append(
            f'<a:p><a:pPr><a:lnSpc><a:spcPct val="118000"/></a:lnSpc>'
            f'<a:spcAft><a:spcPts val="250"/></a:spcAft></a:pPr>'
            f'<a:r>{_rpr(body_pt, bold=False, color_hex="000000")}<a:t>{escape(line)}</a:t></a:r></a:p>'
        )
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="Step {shape_id}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="roundRect"><a:avLst><a:gd name="adj" fmla="val 3500"/></a:avLst></a:prstGeom>'
        f'<a:solidFill><a:srgbClr val="FFFFFF"/></a:solidFill>'
        f'<a:ln w="19050"><a:solidFill><a:srgbClr val="000000"/></a:solidFill></a:ln></p:spPr>'
        f'<p:txBody><a:bodyPr wrap="square" anchor="ctr" lIns="182880" rIns="182880" tIns="91440" bIns="91440">'
        f'<a:noAutofit/></a:bodyPr><a:lstStyle/>' + "".join(paras) + '</p:txBody></p:sp>'
    )


def xml_arrow_text(shape_id: int, y_in: float, h_in: float = 0.34) -> str:
    x, y, cx, cy = emu(5.66), emu(y_in), emu(2.0), emu(h_in)
    return (
        f'<p:sp><p:nvSpPr><p:cNvPr id="{shape_id}" name="Arrow {shape_id}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr>'
        f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/></p:spPr>'
        f'<p:txBody><a:bodyPr anchor="ctr" lIns="0" rIns="0" tIns="0" bIns="0"><a:noAutofit/></a:bodyPr>'
        f'<a:lstStyle/><a:p><a:pPr algn="ctr"/>'
        f'<a:r>{_rpr(22.0, bold=True, color_hex="000000")}<a:t>↓</a:t></a:r>'
        f'</a:p></p:txBody></p:sp>'
    )


def xml_picture(shape_id: int, rel_id: str, x_in: float, y_in: float, w_in: float, h_in: float,
                img_path: Path) -> str:
    with Image.open(img_path) as im:
        iw, ih = im.size
    box_ar = w_in / h_in
    img_ar = iw / ih
    if img_ar > box_ar:
        draw_w = w_in
        draw_h = w_in / img_ar
    else:
        draw_h = h_in
        draw_w = h_in * img_ar
    draw_x = x_in + 0.5 * (w_in - draw_w)
    draw_y = y_in + 0.5 * (h_in - draw_h)
    x, y, cx, cy = emu(draw_x), emu(draw_y), emu(draw_w), emu(draw_h)
    return (
        f'<p:pic><p:nvPicPr><p:cNvPr id="{shape_id}" name="{escape(img_path.stem)}"/>'
        f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
        f'<p:blipFill><a:blip r:embed="{rel_id}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
        f'<p:spPr><a:xfrm><a:off x="{x}" y="{y}"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>'
    )


def wrap_slide_xml(shapes_xml: list[str]) -> str:
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\r\n'
        '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
        '<p:cSld><p:spTree>'
        '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
        '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/>'
        '<a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
        + "".join(shapes_xml)
        + '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'
    )


def wrap_slide_rels(image_rels: list[tuple[str, str]]) -> str:
    rels = [
        '<Relationship Id="rId1" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" '
        'Target="../slideLayouts/slideLayout6.xml"/>'
    ]
    for r_id, media_name in image_rels:
        rels.append(
            f'<Relationship Id="{r_id}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            f'Target="../media/{media_name}"/>'
        )
    return (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\r\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(rels) + '</Relationships>'
    )


# ---------------------------------------------------------------------------
# 4. Assemble the 4 Minimalist, Large-Font Slides
# ---------------------------------------------------------------------------
def build_slides(fig1: Path, fig4: Path):
    titles, xmls, rels, media = [], [], [], {}

    def add(title: str, shapes: list[str], imgs: list[tuple[str, str, Path]]):
        titles.append(title)
        xmls.append(wrap_slide_xml(shapes))
        rp = []
        for rid, name, src in imgs:
            media[name] = src
            rp.append((rid, name))
        rels.append(wrap_slide_rels(rp))

    # Slide 1: Simple Eye Biometry Only (No Rays)
    t1 = "Corneal Biometry for P1 and P2 Tracking"
    add(t1, [
        xml_title_shape(2, t1),
        xml_picture(3, "rId2", 0.55, 0.92, 12.23, 6.25, fig1),
    ], [("rId2", "fig1_eye_biometry.png", fig1)])

    # Slide 2: Table Only (Black-and-White Style, Large Font)
    t2 = "P2 Shift at Matched +1.0000 µm P1 Shift"
    rows2 = [
        ["Motion", "Axis", "Input", "Cam 1 P1 (µm)", "Cam 1 P2 (µm)", "Cam 2 P1 (µm)", "Cam 2 P2 (µm)"],
        ["Tx", "X", "−3.8744 µm", "+1.0000", "+1.1267", "+1.0000", "+1.1267"],
        ["β", "X", "+2.2112 arcmin", "+1.0000", "+1.4049", "+1.0000", "+1.4049"],
        ["Ty", "Y", "−5.0234 µm", "+1.0000", "+1.0606", "+1.0005", "+1.0611"],
        ["Tz", "Y", "−2.3633 µm", "+1.0000", "+0.9991", "−1.0000", "−0.9991"],
        ["α", "Y", "−2.8675 arcmin", "+1.0000", "+1.3293", "+1.0022", "+1.3320"],
    ]
    add(t2, [
        xml_title_shape(2, t2),
        xml_bw_table(3, 0.50, 1.30, 12.33, 5.35, [1.20, 0.90, 2.35, 1.97, 1.97, 1.97, 1.97],
                     rows2, font_pt=18.0, col_aligns=["ctr", "ctr", "r", "r", "r", "r", "r"]),
    ], [])

    # Slide 3: Zero-Translation Calibration Protocol Defines the Forward Model
    t3 = "Calibration Protocol: Zero Translation Defines the Forward Model"
    add(t3, [
        xml_title_shape(2, t3),
        xml_protocol_box(
            3, 0.75, 1.05, 11.83, 1.48,
            "Step 1. Record Fixations at Zero Translation (Tx = Ty = Tz = 0)",
            ["Measure P1 and P2 sensor spots at known gaze angles (α, β) with head and glasses stationary."],
            head_pt=20.0, body_pt=18.0,
        ),
        xml_arrow_text(4, 2.57, 0.34),
        xml_protocol_box(
            5, 0.75, 2.95, 11.83, 1.82,
            "Step 2. Fit Six Corneal Biometry Parameters",
            [
                "• From P1 spots: fit anterior radius R1, conic K1, and rotation-center depth L.",
                "• From P2 spots (R1, K1, L fixed): fit posterior radius R2, conic K2, and thickness t.",
            ],
            head_pt=20.0, body_pt=18.0,
        ),
        xml_arrow_text(6, 4.81, 0.34),
        xml_protocol_box(
            7, 0.75, 5.19, 11.83, 1.75,
            "Step 3. Freeze Biometry → Forward Model Separates Rotation and Translation",
            ["The calibrated 3D forward model predicts exact P1 and P2 gains for both eye rotation (α, β) and unknown frame translation (Tx, Ty, Tz) on every frame."],
            head_pt=20.0, body_pt=18.0,
        ),
    ], [])

    # Slide 4: 4x1 Simulation Separating alpha = 1 arcmin and y = 1 um
    t4 = "Forward-Model Separation of Rotation (α) and Translation (y)"
    add(t4, [
        xml_title_shape(2, t4),
        xml_picture(3, "rId2", 0.55, 0.90, 12.23, 6.30, fig4),
    ], [("rId2", "fig4_step_simulation.png", fig4)])

    return titles, xmls, rels, media


# ---------------------------------------------------------------------------
# 5. Package Clean OOXML PPTX
# ---------------------------------------------------------------------------
def build_pptx(template_path: Path, out_path: Path, slide_titles: list[str],
               slide_xmls: list[str], slide_rels: list[str], media_map: dict[str, Path]):
    n_slides = len(slide_xmls)
    tmp_path = RUN_DIR / (out_path.name + ".tmp")

    with zipfile.ZipFile(template_path, "r") as zin:
        orig_pres = zin.read("ppt/presentation.xml").decode("utf-8")
        dts_start = orig_pres.find("<p:defaultTextStyle>")
        dts_end = orig_pres.find("</p:defaultTextStyle>") + len("</p:defaultTextStyle>")
        default_text_style = orig_pres[dts_start:dts_end]

        sld_ids = "".join(f'<p:sldId id="{257 + i}" r:id="rId{2 + i}"/>' for i in range(n_slides))
        pres_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\r\n'
            '<p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" saveSubsetFonts="1">'
            '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId1"/></p:sldMasterIdLst>'
            f'<p:sldIdLst>{sld_ids}</p:sldIdLst>'
            f'<p:sldSz cx="{SLIDE_W_EMU}" cy="{SLIDE_H_EMU}"/>'
            '<p:notesSz cx="6858000" cy="9144000"/>'
            f'{default_text_style}</p:presentation>'
        )

        pres_rels_entries = [
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="slideMasters/slideMaster1.xml"/>'
        ]
        for i in range(n_slides):
            pres_rels_entries.append(
                f'<Relationship Id="rId{2 + i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="slides/slide{i + 1}.xml"/>'
            )
        base_r = 2 + n_slides
        pres_rels_entries.extend([
            f'<Relationship Id="rId{base_r}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/presProps" Target="presProps.xml"/>',
            f'<Relationship Id="rId{base_r + 1}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/viewProps" Target="viewProps.xml"/>',
            f'<Relationship Id="rId{base_r + 2}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="theme/theme1.xml"/>',
            f'<Relationship Id="rId{base_r + 3}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/tableStyles" Target="tableStyles.xml"/>',
        ])
        pres_rels_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\r\n'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(pres_rels_entries) + '</Relationships>'
        )

        titles_xml = "".join(f'<vt:lpstr>{escape(t)}</vt:lpstr>' for t in slide_titles)
        app_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\r\n'
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
            'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
            '<Application>Microsoft Office PowerPoint</Application>'
            '<PresentationFormat>Widescreen</PresentationFormat>'
            f'<Slides>{n_slides}</Slides><Notes>0</Notes><HiddenSlides>0</HiddenSlides><MMClips>0</MMClips>'
            '<ScaleCrop>false</ScaleCrop>'
            '<HeadingPairs><vt:vector size="6" baseType="variant">'
            '<vt:variant><vt:lpstr>Fonts Used</vt:lpstr></vt:variant><vt:variant><vt:i4>3</vt:i4></vt:variant>'
            '<vt:variant><vt:lpstr>Theme</vt:lpstr></vt:variant><vt:variant><vt:i4>1</vt:i4></vt:variant>'
            f'<vt:variant><vt:lpstr>Slide Titles</vt:lpstr></vt:variant><vt:variant><vt:i4>{n_slides}</vt:i4></vt:variant>'
            '</vt:vector></HeadingPairs>'
            f'<TitlesOfParts><vt:vector size="{4 + n_slides}" baseType="lpstr">'
            '<vt:lpstr>Aptos</vt:lpstr><vt:lpstr>Aptos Display</vt:lpstr><vt:lpstr>Arial</vt:lpstr>'
            f'<vt:lpstr>Office Theme</vt:lpstr>{titles_xml}</vt:vector></TitlesOfParts>'
            '<Company></Company><LinksUpToDate>false</LinksUpToDate><SharedDoc>false</SharedDoc>'
            '<HyperlinksChanged>false</HyperlinksChanged><AppVersion>16.0000</AppVersion></Properties>'
        )

        overrides = [
            ("/ppt/presentation.xml", "application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"),
            ("/ppt/slideMasters/slideMaster1.xml", "application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"),
            ("/ppt/presProps.xml", "application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"),
            ("/ppt/viewProps.xml", "application/vnd.openxmlformats-officedocument.presentationml.viewProps+xml"),
            ("/ppt/theme/theme1.xml", "application/vnd.openxmlformats-officedocument.theme+xml"),
            ("/ppt/tableStyles.xml", "application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"),
            ("/docProps/core.xml", "application/vnd.openxmlformats-package.core-properties+xml"),
            ("/docProps/app.xml", "application/vnd.openxmlformats-officedocument.extended-properties+xml"),
        ]
        if "docMetadata/LabelInfo.xml" in zin.namelist():
            overrides.append(("/docMetadata/LabelInfo.xml", "application/vnd.ms-office.classificationlabels+xml"))
        for i in range(1, 12):
            overrides.append((f"/ppt/slideLayouts/slideLayout{i}.xml", "application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"))
        for i in range(1, n_slides + 1):
            overrides.append((f"/ppt/slides/slide{i}.xml", "application/vnd.openxmlformats-officedocument.presentationml.slide+xml"))

        ct_xml = (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\r\n'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="jpeg" ContentType="image/jpeg"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="svg" ContentType="image/svg+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            + "".join(f'<Override PartName="{p}" ContentType="{ct}"/>' for p, ct in overrides)
            + '</Types>'
        )

        skip_prefixes = ("ppt/slides/", "ppt/media/", "ppt/changesInfos/")
        skip_exact = {
            "[Content_Types].xml", "ppt/presentation.xml", "ppt/_rels/presentation.xml.rels",
            "docProps/app.xml", "ppt/revisionInfo.xml",
        }

        with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                name = item.filename
                if name in skip_exact or any(name.startswith(pref) for pref in skip_prefixes):
                    continue
                zout.writestr(name, zin.read(name))

            zout.writestr("[Content_Types].xml", ct_xml.encode("utf-8"))
            zout.writestr("ppt/presentation.xml", pres_xml.encode("utf-8"))
            zout.writestr("ppt/_rels/presentation.xml.rels", pres_rels_xml.encode("utf-8"))
            zout.writestr("docProps/app.xml", app_xml.encode("utf-8"))

            for i, (sx, sr) in enumerate(zip(slide_xmls, slide_rels), 1):
                zout.writestr(f"ppt/slides/slide{i}.xml", sx.encode("utf-8"))
                zout.writestr(f"ppt/slides/_rels/slide{i}.xml.rels", sr.encode("utf-8"))

            for media_name, src_path in media_map.items():
                zout.writestr(f"ppt/media/{media_name}", src_path.read_bytes())

    tmp_path.replace(out_path)


# ---------------------------------------------------------------------------
# 6. Automated XML Audit & 1600x900 Visual Proof Renderer
# ---------------------------------------------------------------------------
def _load_font(pt: float, bold: bool = False, scale: float = 120.0 / 72.0):
    px = max(8, int(round(pt * scale)))
    font_file = "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf"
    try:
        return ImageFont.truetype(font_file, px)
    except OSError:
        return ImageFont.load_default()


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_w_px: int) -> list[str]:
    words = text.split(" ")
    lines, cur = [], ""
    for w in words:
        cand = w if not cur else f"{cur} {w}"
        if draw.textlength(cand, font=font) <= max_w_px or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines or [""]


def verify_and_render_proofs(pptx_path: Path, out_dir: Path, expected_slides: int = 4):
    ns = {
        "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
        "p": "http://schemas.openxmlformats.org/presentationml/2006/main",
        "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
        "rel": "http://schemas.openxmlformats.org/package/2006/relationships",
    }
    dpi_px = 120.0
    W_PX, H_PX = int(round(SLIDE_W_IN * dpi_px)), int(round(SLIDE_H_IN * dpi_px))

    with zipfile.ZipFile(pptx_path, "r") as z:
        names = set(z.namelist())
        for fn in names:
            if fn.endswith(".xml") or fn.endswith(".rels"):
                root = ET.fromstring(z.read(fn))
                if fn.endswith(".rels"):
                    base_dir = posixpath.dirname(posixpath.dirname(fn))
                    for rel in root.findall("rel:Relationship", ns):
                        if rel.attrib.get("TargetMode") == "External":
                            continue
                        target = posixpath.normpath(posixpath.join(base_dir, rel.attrib["Target"]))
                        assert target in names, f"Broken relationship in {fn}: {target}"

        pres = ET.fromstring(z.read("ppt/presentation.xml"))
        sld_ids = pres.findall(".//p:sldId", ns)
        assert len(sld_ids) == expected_slides, f"Expected {expected_slides} slides, got {len(sld_ids)}"

        for idx in range(1, expected_slides + 1):
            s_xml = ET.fromstring(z.read(f"ppt/slides/slide{idx}.xml"))
            r_xml = ET.fromstring(z.read(f"ppt/slides/_rels/slide{idx}.xml.rels"))
            rmap = {rel.attrib["Id"]: posixpath.normpath(posixpath.join("ppt/slides", rel.attrib["Target"]))
                    for rel in r_xml.findall("rel:Relationship", ns)}

            boxes = []
            img = Image.new("RGB", (W_PX, H_PX), "white")
            draw = ImageDraw.Draw(img)
            sp_tree = s_xml.find(".//p:spTree", ns)

            for child in list(sp_tree):
                tag = child.tag.split("}")[-1]
                if tag not in ("sp", "pic", "graphicFrame"):
                    continue
                xfrm = child.find("p:xfrm", ns) if tag == "graphicFrame" else child.find("p:spPr/a:xfrm", ns)
                off, ext = xfrm.find("a:off", ns), xfrm.find("a:ext", ns)
                x0 = int(off.attrib["x"]) / EMU_PER_INCH
                y0 = int(off.attrib["y"]) / EMU_PER_INCH
                w = int(ext.attrib["cx"]) / EMU_PER_INCH
                h = int(ext.attrib["cy"]) / EMU_PER_INCH
                x1, y1 = x0 + w, y0 + h
                assert -0.01 <= x0 and x1 <= SLIDE_W_IN + 0.01 and -0.01 <= y0 and y1 <= SLIDE_H_IN + 0.01
                for bx0, by0, bx1, by1, btag in boxes:
                    ov_x = min(x1, bx1) - max(x0, bx0)
                    ov_y = min(y1, by1) - max(y0, by0)
                    assert not (ov_x > 0.04 and ov_y > 0.04), (
                        f"Slide {idx} shape overlap between {tag} and {btag}: {ov_x:.2f}x{ov_y:.2f} in"
                    )
                boxes.append((x0, y0, x1, y1, tag))

                px0, py0, px1, py1 = int(x0 * dpi_px), int(y0 * dpi_px), int(x1 * dpi_px), int(y1 * dpi_px)
                if tag == "pic":
                    blip = child.find(".//a:blip", ns)
                    target = rmap[blip.attrib[f"{{{ns['r']}}}embed"]]
                    with z.open(target) as f_im:
                        im_el = Image.open(f_im).convert("RGBA")
                        im_el = im_el.resize((max(1, px1 - px0), max(1, py1 - py0)), Image.Resampling.LANCZOS)
                        img.paste(im_el, (px0, py0), im_el)
                elif tag == "sp":
                    sf = child.find("p:spPr/a:solidFill/a:srgbClr", ns)
                    ln = child.find("p:spPr/a:ln/a:solidFill/a:srgbClr", ns)
                    if sf is not None or ln is not None:
                        draw.rounded_rectangle([px0, py0, px1, py1], radius=8,
                                               fill=f"#{sf.attrib['val']}" if sf is not None else "#FFFFFF",
                                               outline=f"#{ln.attrib['val']}" if ln is not None else None, width=2)
                    pad_x = 22 if ln is not None else 4
                    rendered_lines = []
                    for p_el in child.findall(".//a:p", ns):
                        ppr = p_el.find("a:pPr", ns)
                        algn = ppr.attrib.get("algn", "l") if ppr is not None else "l"
                        runs = p_el.findall("a:r", ns)
                        full_txt = "".join((r.find("a:t", ns).text or "") for r in runs)
                        first_rpr = runs[0].find("a:rPr", ns) if runs else None
                        sz_pt = int(first_rpr.attrib.get("sz", "1800")) / 100.0 if first_rpr is not None else 18.0
                        is_b = first_rpr is not None and first_rpr.attrib.get("b") == "1"
                        clr_el = first_rpr.find("a:solidFill/a:srgbClr", ns) if first_rpr is not None else None
                        clr = f"#{clr_el.attrib['val']}" if clr_el is not None else "#000000"
                        fnt = _load_font(sz_pt, bold=is_b)
                        lh = int(round(sz_pt * 120.0 / 72.0 * 1.22))
                        for wln in _wrap_text(draw, full_txt, fnt, max(40, (px1 - px0) - 2 * pad_x)):
                            rendered_lines.append((wln, fnt, clr, algn, lh))
                        rendered_lines.append(("", fnt, clr, algn, 6))
                    if rendered_lines and rendered_lines[-1][0] == "":
                        rendered_lines.pop()
                    tot_h = sum(item[4] for item in rendered_lines)
                    cur_y = py0 + max(8, ((py1 - py0) - tot_h) // 2)
                    for wln, fnt, clr, algn, lh in rendered_lines:
                        if wln:
                            tw = draw.textlength(wln, font=fnt)
                            tx = px0 + pad_x if algn != "ctr" else px0 + max(0, ((px1 - px0) - tw) // 2)
                            draw.text((tx, cur_y), wln, fill=clr, font=fnt)
                        cur_y += lh
                elif tag == "graphicFrame":
                    cols = [int(c.attrib["w"]) / EMU_PER_INCH * dpi_px for c in child.findall(".//a:gridCol", ns)]
                    cy_pos = py0
                    for tr in child.findall(".//a:tr", ns):
                        rh = int(tr.attrib["h"]) / EMU_PER_INCH * dpi_px
                        cx_pos = px0
                        for c_idx, tc in enumerate(tr.findall("a:tc", ns)):
                            cw = cols[c_idx]
                            tcPr = tc.find("a:tcPr", ns)
                            sf = tcPr.find("a:solidFill/a:srgbClr", ns)
                            bg = f"#{sf.attrib['val']}" if sf is not None else "#FFFFFF"
                            draw.rectangle([cx_pos, cy_pos, cx_pos + cw, cy_pos + rh], fill=bg)
                            # Draw explicit top/bottom horizontal borders
                            for edge_tag, y_edge in (("a:lnT", cy_pos), ("a:lnB", cy_pos + rh)):
                                ln_el = tcPr.find(edge_tag, ns)
                                if ln_el is not None and ln_el.find("a:solidFill/a:srgbClr", ns) is not None:
                                    w_px = max(1, int(round(int(ln_el.attrib.get("w", "6350")) / 9525.0)))
                                    c_hex = f"#{ln_el.find('a:solidFill/a:srgbClr', ns).attrib['val']}"
                                    draw.line([(cx_pos, y_edge), (cx_pos + cw, y_edge)], fill=c_hex, width=w_px)
                            p_els = tc.findall(".//a:p", ns)
                            lines_drawn = []
                            for p_el in p_els:
                                r = p_el.find("a:r", ns)
                                if r is None:
                                    continue
                                rpr = r.find("a:rPr", ns)
                                sz_pt = int(rpr.attrib.get("sz", "1800")) / 100.0
                                is_b = rpr.attrib.get("b") == "1"
                                clr_el = rpr.find("a:solidFill/a:srgbClr", ns)
                                clr = f"#{clr_el.attrib['val']}" if clr_el is not None else "#000000"
                                algn = p_el.find("a:pPr", ns).attrib.get("algn", "l")
                                fnt = _load_font(sz_pt, bold=is_b)
                                for wln in _wrap_text(draw, r.find("a:t", ns).text or "", fnt, max(20, int(cw) - 16)):
                                    lines_drawn.append((wln, fnt, clr, algn, sz_pt))
                            lh = int(round(lines_drawn[0][4] * 120.0 / 72.0 * 1.15)) if lines_drawn else 18
                            ty = cy_pos + max(4, (rh - lh * len(lines_drawn)) / 2)
                            for wln, fnt, clr, algn, _ in lines_drawn:
                                tw = draw.textlength(wln, font=fnt)
                                if algn == "r":
                                    tx = cx_pos + cw - 10 - tw
                                elif algn == "ctr":
                                    tx = cx_pos + max(4, (cw - tw) / 2)
                                else:
                                    tx = cx_pos + 10
                                draw.text((tx, ty), wln, fill=clr, font=fnt)
                                ty += lh
                            cx_pos += cw
                        cy_pos += rh

            img.save(out_dir / f"proof_slide_{idx}.png")
    print(f"XML & layout audit PASSED on {pptx_path.name} ({expected_slides} slides, zero broken rels, zero overlaps).", flush=True)


def main():
    t0 = time.perf_counter()
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    # Remove stale PNG proofs/figures from earlier runs
    for old in RUN_DIR.glob("*.png"):
        old.unlink()

    fig1 = RUN_DIR / "fig1_eye_biometry.png"
    fig4 = RUN_DIR / "fig4_step_simulation.png"
    print("Rendering Slide 1 simple eye biometry figure (no rays)...", flush=True)
    make_fig1_eye_biometry(fig1)
    print("Running 21-frame forward-model step simulation & rendering 4x1 figure...", flush=True)
    make_fig4_step_simulation(fig4)

    print("Building 4-slide P1_P2_Report.pptx...", flush=True)
    titles, xmls, rels, media = build_slides(fig1, fig4)
    build_pptx(TEMPLATE_PPTX, OUTPUT_PPTX, titles, xmls, rels, media)

    print("Auditing OOXML integrity & rendering 4 visual proofs...", flush=True)
    verify_and_render_proofs(OUTPUT_PPTX, RUN_DIR, expected_slides=4)
    print(f"Done in {time.perf_counter() - t0:.2f} s -> {OUTPUT_PPTX} ({OUTPUT_PPTX.stat().st_size:,} bytes)", flush=True)


if __name__ == "__main__":
    main()
