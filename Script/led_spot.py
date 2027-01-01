"""Pixel image of P1 and P2 for a fiber source. Uses the C++ Canon model. Output: runs/led_spot.

flux of one ray = L(x, y) * I(angle) * solid angle.   L: near field of the fiber, I: far field.
The rays are summed on the sensor, blurred by diffraction (Airy pattern of the stop) and summed in the pixels.
Source: Thorlabs M850F3 with a 0.400 mm, 0.39 NA fiber, bare flat tip. The core is evenly bright and
the far field is a top hat (Thorlabs multimode_fiber_beam_lab_fact.pdf, pages 7 and 8). Assumed: the width w of the top
hat is the NA edge, and the tip points from the fitted
LED position to the cornea vertex at A = 0, X = 0. Coatings and glass losses are not included.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import fftconvolve
from scipy.special import j1
from canon_native import CanonModel

PIXEL, WAVE, R_STOP = 0.0055, 0.00085, 1.28879093963221     # mm
FINE = 5                                                     # samples per pixel


CORE, NA = 0.400, 0.39                                       # fiber: core diameter (mm), numerical aperture


def near_field(x, y):                   # L(x, y), mm from the core centre: evenly bright round core
    return (np.hypot(x, y) <= CORE / 2).astype(float)


def far_field(theta_deg):               # I(angle to the fiber axis): top hat, Thorlabs fit exp(-2 (x / w)^16), w at the NA edge
    x = np.tan(np.radians(np.minimum(theta_deg, 89))) / np.tan(np.arcsin(NA))
    return np.exp(-2 * x ** 16)


def tip_axis(model):
    """Unit vector from the fitted LED position to the cornea vertex at A = 0, X = 0. The fiber tip points along it."""
    v = model.pose(0.0)[:3] + np.array(model.lens.cornea_mm) - np.array(model.lens.led_mm)
    return v / np.linalg.norm(v)


def rays(model, a, x_mm, axis, emit=near_field, extent=CORE / 2, n_chip=24, n_stop=400, seed=0):
    """Sensor points (mm), flux and sensor cone (NA). extent: half size of the emitter grid in mm."""
    rng, tip = np.random.default_rng(seed), np.array(model.lens.led_mm)
    right = np.cross([0.0, 1.0, 0.0], axis)              # the fiber face is at a right angle to its axis
    right /= np.linalg.norm(right)
    up = np.cross(axis, right)
    points, flux, grid = [], [], (np.arange(n_chip) + 0.5) / n_chip * 2 * extent - extent
    try:
        for dx in grid:
            for dy in grid:
                level = float(emit(dx, dy))
                if not level:
                    continue
                model.lens.led_mm[:] = tip + dx * right + dy * up
                r, q = R_STOP * np.sqrt(rng.random(n_stop)), 2 * np.pi * rng.random(n_stop)
                t, solid = model.aim(a, x_mm, np.c_[r * np.cos(q), r * np.sin(q)])
                state, kind = model.trace(a, x_mm, t)
                d = np.c_[t, np.ones(n_stop)] / np.sqrt(1 + (t ** 2).sum(1))[:, None]
                theta = np.degrees(np.arccos(np.clip(d @ axis, -1, 1)))
                ok = kind == 0
                points.append(state[ok, 16, :2])
                flux.append((level * far_field(theta) * solid)[ok])
    finally:
        model.lens.led_mm[:] = tip
    e = state[ok, 16, 3:]
    na = np.sqrt(1 - (e @ e.mean(0) / np.linalg.norm(e.mean(0))).min() ** 2)
    return np.concatenate(points), np.concatenate(flux) / (len(points) * n_stop), na


def image(points, flux, na, centre, half=24, diffraction=True):
    """Pixels around `centre` (whole pixel). Sum = LED flux on the sensor (relative)."""
    n, px = (2 * half + 1) * FINE, points / PIXEL + [936, 416]
    edge = [np.linspace(c - half - 0.5, c + half + 0.5, n + 1) for c in centre]
    fine = np.histogram2d(px[:, 1], px[:, 0], bins=(edge[1], edge[0]), weights=flux)[0]
    if diffraction:
        g = np.arange(-half * FINE, half * FINE + 1) * PIXEL / FINE
        v = np.maximum(2 * np.pi / WAVE * na * np.hypot(*np.meshgrid(g, g)), 1e-9)
        airy = (2 * j1(v) / v) ** 2
        fine = np.clip(fftconvolve(fine, airy / airy.sum(), mode="same"), 0, None)
    return fine.reshape(2 * half + 1, FINE, 2 * half + 1, FINE).sum((1, 3))


def gauss_sigma(img):
    """Sigma x and y (px) of a 2D Gaussian with background, fitted as for the camera spots."""
    h = img.shape[0] // 2
    y, x = np.mgrid[-h:h + 1, -h:h + 1]
    def model(p):
        return p[0] * np.exp(-((x - p[1]) / p[3]) ** 2 / 2 - ((y - p[2]) / p[4]) ** 2 / 2) + p[5]
    fit = least_squares(lambda p: (model(p) - img / img.max()).ravel(), [1, 0, 0, 2, 2, 0])
    return np.abs(fit.x[3:5])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    out = Path(__file__).resolve().parents[1] / "runs" / "led_spot"
    out.mkdir(parents=True, exist_ok=True)
    blue = LinearSegmentedColormap.from_list("blue", ["#fcfcfb", "#86b6ef", "#2a78d6", "#0d366b"])
    fig, axes = plt.subplots(2, 3, figsize=(10, 7.2), facecolor="#fcfcfb", layout="constrained")
    titles = "Point source, rays only", "Fiber core 0.4 mm, rays only", "Fiber core + diffraction"
    for row, spot in enumerate((1, 2)):
        model = CanonModel(spot)
        zero = model.spots(0, 0)
        axis = tip_axis(model)
        centre = np.round(zero["centroid_mm"] / PIXEL + [936, 416]).astype(int)
        point = rays(model, 0, 0, axis, lambda x, y: 1.0, 0.0, 1, 40000)
        fiber = rays(model, 0, 0, axis)
        for ax, title, img in zip(axes[row], titles, (image(*point, centre, diffraction=False), image(*fiber, centre, diffraction=False), image(*fiber, centre))):
            h = img.shape[0] // 2
            y, x = np.mgrid[-h:h + 1, -h:h + 1]
            c = np.array([(x * img).sum(), (y * img).sum()]) / img.sum()
            width = gauss_sigma(img)
            ax.imshow(img / img.max(), cmap=blue, vmin=0, vmax=1, extent=(-h - .5, h + .5, h + .5, -h - .5))
            ax.set(xlim=(-16, 16), ylim=(16, -16), xlabel="x from pixel %d" % centre[0], ylabel="y from pixel %d" % centre[1])
            ax.set_title(f"P{spot}: {title}\nGaussian sigma {width[0]:.2f} x {width[1]:.2f} px", fontsize=9.5, color="#0b0b0b")
            ax.tick_params(labelsize=8, colors="#52514e")
            print(f"P{spot} {title}: centroid {c + centre}, sigma x, y {width[0]:.2f}, {width[1]:.2f} px, peak share {img.max() / img.sum():.3f}, flux {img.sum():.3e}, Airy radius {0.61 * WAVE / point[2] / PIXEL:.1f} px")
    fig.colorbar(axes[0, 0].images[0], ax=axes, shrink=0.6, label="Relative intensity (each image: maximum = 1)")
    fig.suptitle("Simulated spots at A = 0, X = 0, 0.400 mm, 0.39 NA fiber, top hat", fontsize=11)
    fig.savefig(out / "led_spot.png", dpi=130)


if __name__ == "__main__":
    main()
