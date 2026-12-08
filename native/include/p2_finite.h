#ifndef P2_FINITE_H
#define P2_FINITE_H

#include <stdint.h>

#if defined(_WIN32)
#  ifdef P2F_BUILD
#    define P2F_API __declspec(dllexport)
#  else
#    define P2F_API __declspec(dllimport)
#  endif
#else
#  define P2F_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct p2f_tracker p2f_tracker;

/* Independent principal meridians in the calibrated, unrotated eye frame.
 * Both rotation-axis depths are measured from the anterior apex along +z.
 * Positive ADE is about x (vertical gaze), positive BDE about y (horizontal gaze). */
typedef struct {
    double front_rx_mm, front_ry_mm, front_kx, front_ky;
    double back_rx_mm, back_ry_mm, back_kx, back_ky;
    double thickness_mm, index, ade_depth_mm, bde_depth_mm, clear_radius_mm;
} p2f_biconic_cornea;
typedef struct {
    double front_radius_mm, front_conic, thickness_mm, back_radius_mm, back_conic;
    double index, pivot_depth_mm, clear_radius_mm;
} p2f_cornea;
typedef struct { double ade_deg, bde_deg, xde_mm, yde_mm; } p2f_pose;
typedef enum {
    P2F_OK = 0, P2F_BAD_INPUT = 1, P2F_INSUFFICIENT_SPOTS = 2,
    P2F_NO_POSE = 3, P2F_RAY_FAILURE = 4, P2F_INTERNAL_ERROR = 5
} p2f_status;
typedef struct {
    p2f_pose pose;
    double residual_rms_um, gaze_rms_arcmin, translation_rms_um;
    uint32_t rank, used_mask, iterations, used_previous;
} p2f_result;

P2F_API uint32_t p2f_abi_version(void);
P2F_API const char *p2f_status_message(p2f_status status);
/* Create once after calibration. The model and its lookup are immutable and shareable. */
P2F_API p2f_status p2f_create(const p2f_cornea *cornea, p2f_tracker **out);
P2F_API p2f_status p2f_create_biconic(const p2f_biconic_cornea *cornea, p2f_tracker **out);
P2F_API void p2f_destroy(p2f_tracker *tracker);
/* Eight native sensor XY pairs in mm: P11/F1,F2, P12/F1,F2, P21/F1,F2, P22/F1,F2.
   Bit i of the returned mask is set when spot i is inside the prescribed apertures. */
P2F_API p2f_status p2f_predict(const p2f_tracker *tracker, const p2f_pose *pose,
                              double xy_mm[16], uint32_t *visible_mask);
/* Same forward result plus row-major 16-by-4 Jacobian in sensor micrometres per
   [arcminute ADE, arcminute BDE, micrometre XDE, micrometre YDE]. */
P2F_API p2f_status p2f_linearize(const p2f_tracker *tracker, const p2f_pose *pose,
                                double xy_mm[16], uint32_t *visible_mask, double jacobian[64]);
/* Bits 0..7 select measured spots; a nonfinite XY pair also excludes that spot.
   Pass NULL for a blind estimate or supply a previous frame's estimated pose.
   noise_nm is the per-coordinate detector SD; -1 omits conditional uncertainty.
   All output uncertainty and residual fields refer to the reported pose. */
P2F_API p2f_status p2f_estimate(const p2f_tracker *tracker, const double xy_mm[16],
                               uint32_t measured_mask, const p2f_pose *previous,
                               double noise_nm, p2f_result *out);

#ifdef __cplusplus
}
#endif
#endif
