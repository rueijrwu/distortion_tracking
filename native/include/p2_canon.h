/* Forward trace of one Purkinje spot through the full Canon lens and its real stop (surface S16).
 *
 * Every body is placed from one point O, as in the CODE V file. In the built-in lens O is in
 * line with the front cornea vertex at A = 0, X = 0, which is at (0, 0, cornea_mm[2]).
 * +z goes into the eye, +y is up, x = y cross z; the camera is on the -x side. Lengths in mm, angles in deg.
 * A place is an origin and three tilts (ADE, BDE, CDE) with the CODE V signs:
 *     v_parent = origin + Rx(-ADE) * Ry(-BDE) * Rz(+CDE) * v_local          (p2_finite.h uses Rz(-CDE))
 * Only the cornea, the lens and the stop limit the rays. A spot that is blocked gives NaN.
 * Surface numbers here, and in codev_finite_pupil/p2_canon_model.seq: S4, S5, S6 are the same (cornea), S9 = none
 * (a help plane fixed to the camera), S10 to S22 = S8 to S20 (lens, stop, sensor). The eye is S3 of the file, O is S2.
 */
#ifndef P2_CANON_H
#define P2_CANON_H

#include "p2_finite.h"

#ifdef __cplusplus
extern "C" {
#endif

#define P2F_CANON_SURFACES 23 /* S0 to S22 */
#define P2F_CANON_TRACED 17   /* S4, S5, S6, S9 to S22, in this order */

typedef struct {
    uint32_t struct_size; /* sizeof(p2f_canon_lens) */
    uint32_t spot;        /* 1 = P1, 2 = P2 */
    double led_mm[3];                        /* S0, from O */
    double cornea_mm[3], cornea_tilt_deg[3]; /* S4: front vertex, from the rotation centre of the eye */
    double rear_mm[2], rear_tilt_deg[3];     /* S5: x, y of the rear vertex, in S4. Its depth is thickness_mm[4]. P1: 0 */
    double camera_mm[3], camera_tilt_deg[3]; /* vertex of the first lens surface S10, from O. Local -z: into the lens */
    double thickness_mm[P2F_CANON_SURFACES], curvature_per_mm[P2F_CANON_SURFACES], conic[P2F_CANON_SURFACES];
    double index[P2F_CANON_SURFACES];           /* medium after the surface */
    double clear_radius_mm[P2F_CANON_SURFACES]; /* infinity: no limit. [16] is the camera stop */
} p2f_canon_lens;

typedef struct {
    double launch[2];                   /* direction tangents of the chief ray at the LED */
    double chief_mm[2], centroid_mm[2]; /* on the sensor S22. Centroid: equal weight for equal stop area */
    double flux_centroid_mm[2];         /* weight: source solid angle per stop area */
    double rms_diameter_mm, solid_angle_sr;
    double eye_radius_mm[3];            /* S4, S5, S6: largest crossing radius of the 96 sample rays */
    int32_t status;                     /* P2F_OK, or P2F_RAY_FAILURE and all values NaN */
    int32_t reserved;
} p2f_canon_spot;

/* Built-in lens of a spot, generated from the CODE V model with this SHA-256. */
P2F_API p2f_status p2f_canon_default_lens(uint32_t spot, p2f_canon_lens *lens);
P2F_API const char *p2f_canon_model_sha256(void);
/* SHA-256 of the source files that this library was built from (native/CMakeLists.txt). */
P2F_API const char *p2f_source_sha256(void);

/* A pose is the place of the eye from O, six numbers: x, y, z of the rotation centre (-cornea_mm[0], -cornea_mm[1], 0 at
 * X = 0), then ADE (+: looks down),
 * BDE (+: looks to +x, away from the camera) and CDE (torsion). */

/* Chief ray, centroids and spot size for pose_count poses. */
P2F_API p2f_status p2f_canon_spots(const p2f_canon_lens *lens, uint32_t pose_count, const double *poses,
                                   p2f_canon_spot *spots);

/* Launch tangents (count x 2) of the rays through the points stop_xy_mm (count x 2) of S16. weight may be
 * NULL; else it gets the source solid angle per stop area (sr/mm2). NaN: the ray was not found. */
P2F_API p2f_status p2f_canon_aim(const p2f_canon_lens *lens, const double pose[6], uint32_t count,
                                 const double *stop_xy_mm, double *launch, double *weight);

/* Explicit rays. state: ray_count x P2F_CANON_TRACED x 6 = position (mm) and direction after the surface,
 * in the frame of the surface. ray_class: 0 passed. -16 outside the stop S16: the state is right, but the ray is not
 * light on the sensor. Any other class: the ray is invalid and its state is NaN. It misses the cornea or is outside
 * its clear radius (4, -4, -5), is lost at surface k (k), or goes away from the lens after the eye (9). CODE V can
 * give another number for an invalid ray.
 * For P1 the surfaces S4, S5 and S6 are one mirror: the direction at S4 is the one before the reflection. */
P2F_API p2f_status p2f_canon_trace(const p2f_canon_lens *lens, const double pose[6], uint32_t ray_count,
                                   const double *launch, double *state, int32_t *ray_class);

/* All functions are thread-safe. They keep no state and allocate no memory. */

#ifdef __cplusplus
}
#endif
#endif
