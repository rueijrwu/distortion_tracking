/* Forward trace of one Purkinje spot through the full Canon lens and its real stop (surface S16).
 *
 * The equations are the same at every pose. Only the cornea, the lens and the stop limit the rays. A spot that is
 * blocked gives NaN. The comparison with CODE V used P1 and P2 with the built-in lens (S9 = 24.21582086309779 mm,
 * 850 nm), A from -25 to +25 deg and X from -1.5 to +1.0 mm. p2f_canon_spot.validated = 1 marks this range. */
#ifndef P2_CANON_H
#define P2_CANON_H

#include "p2_finite.h"

#ifdef __cplusplus
extern "C" {
#endif

#define P2F_CANON_SURFACES 23 /* S0 to S22 of the CODE V model */
#define P2F_CANON_TRACED 17   /* S4, S5, S6, S9 to S22, in this order */

typedef struct {
    uint32_t struct_size; /* sizeof(p2f_canon_lens) */
    uint32_t spot;        /* 1 = P1, 2 = P2 */
    double led_xy_mm[2];
    double thickness_mm[P2F_CANON_SURFACES], curvature_per_mm[P2F_CANON_SURFACES], conic[P2F_CANON_SURFACES];
    double index[P2F_CANON_SURFACES];           /* medium after the surface */
    double clear_radius_mm[P2F_CANON_SURFACES]; /* infinity: no limit. [16] is the camera stop */
    double pivot_offset_mm;                     /* XOD of S3 */
    double translation_axis[3];                 /* eye movement for +1 mm of X */
    /* S8. Tilt (ADE, BDE, CDE): v_parent = Rx(-ADE) * Ry(-BDE) * Rz(+CDE) * v_local. p2_finite.h uses Rz(-CDE). */
    double camera_decenter_mm[3], camera_tilt_deg[3];
} p2f_canon_lens;

typedef struct {
    double launch[2];                   /* direction tangents of the chief ray at the LED */
    double chief_mm[2], centroid_mm[2]; /* on the sensor S22. Centroid: equal weight for equal stop area */
    double flux_centroid_mm[2];         /* weight: source solid angle per stop area */
    double rms_diameter_mm, solid_angle_sr;
    double eye_radius_mm[3];            /* S4, S5, S6: largest crossing radius of the 96 sample rays */
    int32_t status;                     /* P2F_OK, or P2F_RAY_FAILURE and all values NaN */
    int32_t validated;                  /* information only. 1: built-in lens, pose in the range compared with CODE V */
} p2f_canon_spot;

/* Built-in lens of a spot, generated from the CODE V model with this SHA-256. */
P2F_API p2f_status p2f_canon_default_lens(uint32_t spot, p2f_canon_lens *lens);
P2F_API const char *p2f_canon_model_sha256(void);
/* SHA-256 of the source files that this library was built from (native/CMakeLists.txt). */
P2F_API const char *p2f_source_sha256(void);

/* Chief ray, centroids and spot size for pose_count poses (A deg, X mm). */
P2F_API p2f_status p2f_canon_spots(const p2f_canon_lens *lens, uint32_t pose_count, const double *poses,
                                   p2f_canon_spot *spots);

/* Launch tangents (count x 2) of the rays through the points stop_xy_mm (count x 2) of S16. weight may be
 * NULL; else it gets the source solid angle per stop area (sr/mm2). NaN: the ray was not found. */
P2F_API p2f_status p2f_canon_aim(const p2f_canon_lens *lens, const double pose[2], uint32_t count,
                                 const double *stop_xy_mm, double *launch, double *weight);

/* Explicit rays. state: ray_count x P2F_CANON_TRACED x 6 = position (mm) and direction after the surface,
 * in the frame of the surface. ray_class: 0 passed. -16 outside the stop S16: the state is right, but the ray is not
 * light on the sensor. Any other class: the ray is invalid and its state is NaN. It misses the cornea or is outside
 * its clear radius (4, -4, -5), is lost at surface k (k), or goes away from the lens after the eye (9). CODE V can
 * give another number for an invalid ray.
 * For P1 the surfaces S4, S5 and S6 are one mirror: the direction at S4 is the one before the reflection. */
P2F_API p2f_status p2f_canon_trace(const p2f_canon_lens *lens, const double pose[2], uint32_t ray_count,
                                   const double *launch, double *state, int32_t *ray_class);

/* All functions are thread-safe. They keep no state and allocate no memory. */

#ifdef __cplusplus
}
#endif
#endif
