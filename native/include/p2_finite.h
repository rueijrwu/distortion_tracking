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

#define P2F_MAX_SPOTS 16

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

/* Source and camera geometry in the neutral corneal-apex frame (S2, +z into the eye).
 * Angles (ade_deg, bde_deg, cde_deg) use CODE V local-to-bench tilt order:
 * v_bench = Rx(-ADE) * Ry(-BDE) * Rz(-CDE) * v_local, with local +z toward the eye. */
typedef struct {
    double xyz_mm[3];
    double ade_deg, bde_deg, cde_deg;
} p2f_source;

typedef struct {
    double stop_xyz_mm[3];
    double ade_deg, bde_deg, cde_deg;
    double sensor_scale_mm;
} p2f_camera;

typedef struct {
    p2f_source source;
    p2f_camera camera;
    uint32_t posterior; /* 0 = anterior P1 reflection, 1 = posterior P2 reflection */
} p2f_channel;

typedef struct {
    uint32_t spot_count; /* 2 .. P2F_MAX_SPOTS */
    const p2f_channel *channels;
} p2f_rig;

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
/* Populate the nominal 8-zoom (+-35 deg Y/X cross, F1) source/camera preset. */
P2F_API void p2f_default_rig(p2f_channel channels_out[8], p2f_rig *rig_out);
/* Create once after calibration. The model, rig, and lookup are immutable and shareable. */
P2F_API p2f_status p2f_create(const p2f_cornea *cornea, p2f_tracker **out);
P2F_API p2f_status p2f_create_with_rig(const p2f_cornea *cornea, const p2f_rig *rig,
                                       p2f_tracker **out);
P2F_API p2f_status p2f_create_biconic(const p2f_biconic_cornea *cornea, p2f_tracker **out);
P2F_API p2f_status p2f_create_biconic_with_rig(const p2f_biconic_cornea *cornea,
                                               const p2f_rig *rig, p2f_tracker **out);
P2F_API uint32_t p2f_spot_count(const p2f_tracker *tracker);
P2F_API void p2f_destroy(p2f_tracker *tracker);
/* Predict spot_count native sensor XY pairs in mm (2 * spot_count doubles).
 * Bit i of visible_mask is set when spot i lies inside the prescribed corneal apertures. */
P2F_API p2f_status p2f_predict(const p2f_tracker *tracker, const p2f_pose *pose,
                               double *xy_mm, uint32_t *visible_mask);
/* Same forward result plus row-major (2 * spot_count)-by-4 Jacobian (8 * spot_count doubles)
 * in sensor micrometres per [arcminute ADE, arcminute BDE, micrometre XDE, micrometre YDE]. */
P2F_API p2f_status p2f_linearize(const p2f_tracker *tracker, const p2f_pose *pose,
                                 double *xy_mm, uint32_t *visible_mask, double *jacobian);
/* Bits 0..(spot_count - 1) select measured spots; a nonfinite XY pair also excludes that spot.
 * Pass NULL for a blind estimate or supply a previous frame's estimated pose.
 * noise_nm is the per-coordinate detector SD; -1 omits conditional uncertainty.
 * All output uncertainty and residual fields refer to the reported pose. */
P2F_API p2f_status p2f_estimate(const p2f_tracker *tracker, const double *xy_mm,
                                uint32_t measured_mask, const p2f_pose *previous,
                                double noise_nm, p2f_result *out);

#ifdef __cplusplus
}
#endif
#endif
