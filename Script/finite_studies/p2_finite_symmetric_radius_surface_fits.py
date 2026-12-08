"""Fit P1 and P2 image positions separately as functions of the measured midpoint."""

import numpy as np

from p2_finite_quadratic_geometry_fit import basis
from p2_finite_symmetric_radius_coefficients import (
    RADII, REF, TABLE, TARGETS, plot_quadratic_terms, predict, read_calibration, train_models,
    write_table,
)


OUTPUTS = ("P1x", "P1y", "P2x", "P2y")
SURFACE_TABLE = TABLE.with_name("p2_finite_symmetric_radius_p1_p2_coefficients_by_gaze.csv")


def fit_surfaces(cal_mm, shift0):
    """Fit each surface mean to [1,u,v,u²,uv,v²] with the common reference origin."""
    p1 = cal_mm[..., :2, :].mean(axis=-2)
    p2 = cal_mm[..., 2:, :].mean(axis=-2)
    midpoint = (p1 + p2) / 2
    origin = midpoint[REF, :, :, shift0]
    design = basis(midpoint - origin[None, :, :, None, :])
    if np.any(np.linalg.matrix_rank(design) != design.shape[-1]):
        raise ValueError("Degenerate midpoint design in at least one gaze/radius block")
    pinv = np.linalg.pinv(design)
    c1 = pinv @ (1000 * p1)
    c2 = pinv @ (1000 * p2)
    # P1 + P2 must reproduce twice the measured image midpoint (in µm).
    expected = np.zeros_like(c1)
    expected[..., 0, :] = 2000 * origin
    expected[..., 1, 0] = 2000
    expected[..., 2, 1] = 2000
    np.testing.assert_allclose(c1 + c2, expected, rtol=0, atol=1e-7)
    return np.concatenate((c1, c2), axis=-1)


def main():
    axis, cal, shift0 = read_calibration()
    c = fit_surfaces(cal, shift0)
    params = train_models(c)
    predictions = predict(RADII[TARGETS], params)
    write_table(axis, c, params, predictions, path=SURFACE_TABLE, outputs=OUTPUTS)
    for i, surface in enumerate(("P1", "P2")):
        xy = slice(2 * i, 2 * i + 2)
        figure = SURFACE_TABLE.with_name(f"p2_finite_symmetric_radius_{surface.lower()}_quadratic_terms.svg")
        plot_quadratic_terms(axis, c[..., xy], tuple(p[..., xy] for p in params),
                             path=figure, label=surface)
    scale = np.sqrt(np.mean((c[TARGETS] - c[REF])**2, axis=(0, 1, 2)))
    for name, values in predictions.items():
        err = np.sqrt(np.mean((values - c[TARGETS])**2, axis=(0, 1, 2)))
        print(name, "relative RMS error (%) in u², uv, v²; columns", OUTPUTS)
        print(np.round(100 * err[3:] / scale[3:], 4))


if __name__ == "__main__":
    main()
