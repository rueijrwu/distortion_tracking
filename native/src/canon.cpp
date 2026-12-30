// Forward trace through the full Canon lens. Geometry and rules: CURRENT_PLAN.md, Sections 22 and 23.
#include "p2_canon.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <iterator>
#include <limits>

namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
constexpr double kPi = 3.14159265358979323846;
#include "canon_lens.inc"  // generated: kModelSha256, kLens

constexpr int kTraced[P2F_CANON_TRACED] = {4, 5, 6, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22};
constexpr int kPupil = 9, kStop = 16, kSensor = 22;
constexpr double kStep = 1e-6, kTolerance = 1e-11;  // launch tangent, mm

// Stop points: 6 rings of 16 points. Gauss-Legendre nodes and weights in the stop area.
constexpr int kRings = 6, kSpokes = 16;
constexpr double kNode[kRings] = {-0.9324695142031521, -0.6612093864662645, -0.2386191860831969,
                                  0.2386191860831969, 0.6612093864662645, 0.9324695142031521};
constexpr double kWeight[kRings] = {0.1713244923791704, 0.3607615730481386, 0.4679139345726910,
                                    0.4679139345726910, 0.3607615730481386, 0.1713244923791704};

struct Matrix { double m[3][3]; };

Matrix operator*(const Matrix &a, const Matrix &b) {
    Matrix r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < 3; ++k) r.m[i][j] += a.m[i][k] * b.m[k][j];
    return r;
}

// Local to parent, CODE V signs: Rx(-ADE) Ry(-BDE) Rz(+CDE). The tracker uses Rz(-CDE).
Matrix codev_rotation(double ade, double bde, double cde) {
    const double a = -ade * kPi / 180, b = -bde * kPi / 180, c = cde * kPi / 180;
    const Matrix x{{{1, 0, 0}, {0, std::cos(a), -std::sin(a)}, {0, std::sin(a), std::cos(a)}}};
    const Matrix y{{{std::cos(b), 0, std::sin(b)}, {0, 1, 0}, {-std::sin(b), 0, std::cos(b)}}};
    const Matrix z{{{std::cos(c), -std::sin(c), 0}, {std::sin(c), std::cos(c), 0}, {0, 0, 1}}};
    return x * y * z;
}

struct Ray { double q[3], e[3]; };  // position and direction in the frame of the current surface

// One lens at one pose: the LED in the eye frame, and the step from the eye frame to the camera frame.
struct System {
    const p2f_canon_lens &lens;
    double led[3], eye[3][3], camera[3][3], shift[3];

    System(const p2f_canon_lens &l, double angle, double x) : lens(l) {
        const double *t = l.thickness_mm;
        const Matrix e = codev_rotation(0, angle, 0);
        const Matrix c = codev_rotation(l.camera_tilt_deg[0], l.camera_tilt_deg[1], l.camera_tilt_deg[2]);
        double s4[3], s9[3];
        for (int i = 0; i < 3; ++i) {
            s4[i] = x * l.translation_axis[i] - e.m[i][0] * l.pivot_offset_mm + e.m[i][2] * t[3];
            s9[i] = l.camera_decenter_mm[i] + c.m[i][2] * t[8];
        }
        s4[0] += l.pivot_offset_mm;
        s4[2] += t[1] + t[2];
        s9[2] += t[1] + t[7];  // S7 returns to S2
        const double source[3] = {l.led_xy_mm[0] - s4[0], l.led_xy_mm[1] - s4[1], -t[0] - s4[2]};
        for (int i = 0; i < 3; ++i) {
            led[i] = shift[i] = 0;
            for (int j = 0; j < 3; ++j) {
                led[i] += e.m[j][i] * source[j];
                shift[i] += c.m[j][i] * (s4[j] + (t[4] + t[5]) * e.m[j][2] - s9[j]);  // S6 seen from S9
                eye[i][j] = e.m[j][i];
                camera[i][j] = 0;
                for (int k = 0; k < 3; ++k) camera[i][j] += c.m[k][i] * e.m[k][j];
            }
        }
    }
};

void normalize(double *v) {
    const double n = 1 / std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    for (int i = 0; i < 3; ++i) v[i] *= n;
}

// Crossing with surface k and the new direction. S5 is the mirror. False: the ray is lost.
bool cross_surface(const p2f_canon_lens &l, int k, double n1, Ray &r) {
    double *q = r.q, *e = r.e;
    const double c = l.curvature_per_mm[k], kk = 1 + l.conic[k], n2 = l.index[k];
    // Start at the point nearest to the vertex (flat surface: on the plane). A ray at any angle to the axis keeps its precision.
    const double s0 = c == 0 ? q[2] / e[2] : q[0] * e[0] + q[1] * e[1] + q[2] * e[2];
    for (int i = 0; i < 3; ++i) q[i] -= s0 * e[i];
    if (c == 0) {
        q[2] = 0;
    } else {
        const double a = c * (e[0] * e[0] + e[1] * e[1] + kk * e[2] * e[2]);
        const double b = c * (q[0] * e[0] + q[1] * e[1] + kk * q[2] * e[2]) - e[2];
        const double g = c * (q[0] * q[0] + q[1] * q[1] + kk * q[2] * q[2]) - 2 * q[2];
        const double w = std::sqrt(b * b - a * g);
        // Root (-b - w) / a or (-b + w) / a: the side that the light comes from. Each in the form without cancellation.
        const double s = k < 6 ? (b > 0 ? (-b - w) / a : g / (w - b)) : (b < 0 ? (w - b) / a : g / (-b - w));
        for (int i = 0; i < 3; ++i) q[i] += s * e[i];
        if (!(c * kk * q[2] < 1)) return false;                // the vertex half, also for NaN
    }
    if (k == 5 || n1 != n2) {
        double n[3] = {c * q[0], c * q[1], c * kk * q[2] - 1};
        normalize(n);
        double dn = e[0] * n[0] + e[1] * n[1] + e[2] * n[2];
        if (k == 5) {
            for (int i = 0; i < 3; ++i) e[i] -= 2 * dn * n[i];
        } else {
            const double sign = dn < 0 ? -1 : 1, mu = n1 / n2;
            dn *= sign;
            const double f = sign * (std::sqrt(1 - mu * mu * (1 - dn * dn)) - mu * dn);
            for (int i = 0; i < 3; ++i) e[i] = mu * e[i] + f * n[i];
        }
        normalize(e);
    }
    return std::isfinite(q[0] + q[1] + q[2] + e[0] + e[1] + e[2]);
}

// Trace to surface `last`. at(i, k, ray) is called after each surface kTraced[i] = k. Returns the class: 0 passed,
// -kStop outside the stop, any other number for an invalid ray.
template <class F>
int trace(const System &s, double tx, double ty, int last, F &&at) {
    const p2f_canon_lens &l = s.lens;
    double d[3] = {tx, ty, 1}, n1 = 1;
    normalize(d);
    Ray r;
    for (int i = 0; i < 3; ++i) {
        r.q[i] = s.led[i];
        r.e[i] = s.eye[i][0] * d[0] + s.eye[i][1] * d[1] + s.eye[i][2] * d[2];
    }
    int event = 0;
    for (int i = 0; i < P2F_CANON_TRACED && kTraced[i] <= last; ++i) {
        const int k = kTraced[i];
        if (k == kPupil) {
            const Ray p = r;
            for (int j = 0; j < 3; ++j) {
                r.q[j] = s.shift[j];
                r.e[j] = 0;
                for (int m = 0; m < 3; ++m) {
                    r.q[j] += s.camera[j][m] * p.q[m];
                    r.e[j] += s.camera[j][m] * p.e[m];
                }
            }
        } else if (k != 4) {
            r.q[2] -= l.thickness_mm[k - 1];
        }
        const bool lost = !cross_surface(l, k, n1, r) || (k == kPupil && r.e[2] >= 0);  // or it goes away from the lens
        if (lost) return event && event != -kStop ? event : k;
        n1 = l.index[k];
        if (!event && std::hypot(r.q[0], r.q[1]) > l.clear_radius_mm[k]) event = -k;
        at(i, k, r);
    }
    return event;
}

bool crossing(const System &s, const double *t, int k, double *xy) {
    bool found = false;
    trace(s, t[0], t[1], k, [&](int, int surface, const Ray &r) {
        if (surface == k) { xy[0] = r.q[0]; xy[1] = r.q[1]; found = true; }
    });
    return found;
}

struct Slope {  // d(crossing) / d(launch)
    double xx, xy, yx, yy;
    double det() const { return xx * yy - xy * yx; }
    void solve(double x, double y, double *t) const {
        t[0] = (yy * x - xy * y) / det();
        t[1] = (xx * y - yx * x) / det();
    }
};

// Newton search for the launch t that crosses surface k at (x, y).
bool aim(const System &s, int k, double x, double y, double *t, Slope &j) {
    for (int step = 0; step < 40; ++step) {
        double q[2], p[4][2], d[2];
        const double around[4][2] = {{t[0] + kStep, t[1]}, {t[0] - kStep, t[1]}, {t[0], t[1] + kStep}, {t[0], t[1] - kStep}};
        if (!crossing(s, t, k, q)) return false;
        for (int i = 0; i < 4; ++i)
            if (!crossing(s, around[i], k, p[i])) return false;
        j = {(p[0][0] - p[1][0]) / (2 * kStep), (p[2][0] - p[3][0]) / (2 * kStep),
             (p[0][1] - p[1][1]) / (2 * kStep), (p[2][1] - p[3][1]) / (2 * kStep)};
        if (std::abs(q[0] - x) < kTolerance && std::abs(q[1] - y) < kTolerance) return true;
        j.solve(q[0] - x, q[1] - y, d);
        t[0] -= d[0];
        t[1] -= d[1];
    }
    return false;
}

// Chief ray: start from the mirror law at the sphere of S5 alone, aim at the centre of S9, then of S16.
bool direct_chief_ray(const System &s, double *t, Slope &j) {
    const p2f_canon_lens &l = s.lens;
    const double radius = 1 / l.curvature_per_mm[5], centre = l.thickness_mm[4] + radius;
    double led[3], u[3], v[3], n[3], d[3] = {};
    for (int i = 0; i < 3; ++i) {  // LED and centre of S9 seen from the centre of the sphere, in the eye frame
        led[i] = u[i] = s.led[i] - (i == 2 ? centre : 0);
        v[i] = i == 2 ? l.thickness_mm[4] + l.thickness_mm[5] - centre : 0;
        for (int k = 0; k < 3; ++k) v[i] -= s.camera[k][i] * s.shift[k];
    }
    normalize(u);
    normalize(v);
    for (int i = 0; i < 3; ++i) n[i] = u[i] + v[i];
    normalize(n);
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k) d[i] += s.eye[k][i] * (radius * n[k] - led[k]);  // LED to mirror point, bench
    t[0] = d[0] / d[2];
    t[1] = d[1] / d[2];
    return aim(s, kPupil, 0, 0, t, j) && aim(s, kStop, 0, 0, t, j);
}

// Chief ray at any pose. If the direct start fails, follow the ray from A = 0 in steps of 1 deg.
bool chief_ray(const System &s, double angle, double x, double *t, Slope &j) {
    if (direct_chief_ray(s, t, j)) return true;
    if (!(std::abs(angle) <= 180) || !direct_chief_ray(System(s.lens, 0, x), t, j)) return false;
    const int steps = int(std::ceil(std::abs(angle)));
    for (int i = 1; i <= steps; ++i)
        if (!aim(i == steps ? s : System(s.lens, angle * i / steps, x), kStop, 0, 0, t, j)) return false;
    return steps > 0;
}

// Launch through a point of S16, started from the chief ray. weight: source solid angle per stop area.
bool stop_ray(const System &s, const double *chief, const Slope &j0, double x, double y, double *t, double &weight) {
    Slope j;
    j0.solve(x, y, t);
    t[0] += chief[0];
    t[1] += chief[1];
    if (!aim(s, kStop, x, y, t, j)) return false;
    weight = std::pow(1 + t[0] * t[0] + t[1] * t[1], -1.5) / std::abs(j.det());
    return true;
}

bool spot(const System &s, double angle, double x_mm, p2f_canon_spot &o) {
    Slope j;
    double chief[2], sensor[2] = {}, sum = 0, flux = 0, m[5] = {};
    if (!chief_ray(s, angle, x_mm, chief, j)) return false;
    if (trace(s, chief[0], chief[1], kSensor, [&](int, int k, const Ray &r) {
            if (k == kSensor) { sensor[0] = r.q[0]; sensor[1] = r.q[1]; }
        }) != 0) return false;
    const double stop = s.lens.clear_radius_mm[kStop];
    double largest[3] = {};
    for (int i = 0; i < kRings * kSpokes; ++i) {
        const double a = (i % kSpokes + 0.5) * 2 * kPi / kSpokes, w = kWeight[i / kSpokes];
        const double radius = stop * std::sqrt((1 + kNode[i / kSpokes]) / 2);
        double t[2], solid, x = 0, y = 0;
        if (!stop_ray(s, chief, j, radius * std::cos(a), radius * std::sin(a), t, solid)) return false;
        if (trace(s, t[0], t[1], kSensor, [&](int n, int k, const Ray &r) {
                if (n < 3) largest[n] = std::max(largest[n], std::hypot(r.q[0], r.q[1]));
                if (k == kSensor) { x = r.q[0] - sensor[0]; y = r.q[1] - sensor[1]; }
            }) != 0) return false;
        const double f = w * solid;
        sum += w; flux += f;
        m[0] += w * x; m[1] += w * y; m[2] += w * (x * x + y * y); m[3] += f * x; m[4] += f * y;
    }
    for (int i = 0; i < 2; ++i) {
        o.launch[i] = chief[i];
        o.chief_mm[i] = sensor[i];
        o.centroid_mm[i] = sensor[i] + m[i] / sum;
        o.flux_centroid_mm[i] = sensor[i] + m[3 + i] / flux;
    }
    o.rms_diameter_mm = 2 * std::sqrt(m[2] / sum - (m[0] * m[0] + m[1] * m[1]) / (sum * sum));
    o.solid_angle_sr = kPi * stop * stop * flux / sum;
    std::copy_n(largest, 3, o.eye_radius_mm);
    return true;
}

bool usable(const p2f_canon_lens *l) { return l && l->struct_size == sizeof(p2f_canon_lens) && l->curvature_per_mm[5] != 0; }

bool validated(const p2f_canon_lens &l, double angle, double x) {
    constexpr double margin = 1e-9;  // rounding of a grid step
    if (!(std::abs(angle) <= 25 + margin && x >= -1.5 - margin && x <= 1 + margin)) return false;
    return std::any_of(std::begin(kLens), std::end(kLens), [&](const p2f_canon_lens &k) { return !std::memcmp(&k, &l, sizeof l); });
}

}  // namespace

p2f_status p2f_canon_default_lens(uint32_t number, p2f_canon_lens *lens) {
    for (const p2f_canon_lens &k : kLens)
        if (lens && k.spot == number) { *lens = k; return P2F_OK; }
    return P2F_BAD_INPUT;
}

const char *p2f_canon_model_sha256(void) { return kModelSha256; }
const char *p2f_source_sha256(void) { return P2F_SOURCE_SHA256; }

p2f_status p2f_canon_spots(const p2f_canon_lens *lens, uint32_t count, const double *poses, p2f_canon_spot *spots) {
    if (!usable(lens) || (count && (!poses || !spots))) return P2F_BAD_INPUT;
    for (uint32_t i = 0; i < count; ++i) {
        const double angle = poses[2 * std::size_t(i)], x = poses[2 * std::size_t(i) + 1];
        p2f_canon_spot &o = spots[i];
        if (spot(System(*lens, angle, x), angle, x, o)) {
            o.status = P2F_OK;
            o.validated = validated(*lens, angle, x);
        } else {
            o = {{kNaN, kNaN}, {kNaN, kNaN}, {kNaN, kNaN}, {kNaN, kNaN}, kNaN, kNaN, {kNaN, kNaN, kNaN}, P2F_RAY_FAILURE, 0};
        }
    }
    return P2F_OK;
}

p2f_status p2f_canon_aim(const p2f_canon_lens *lens, const double *pose, uint32_t count, const double *stop_xy,
                         double *launch, double *weight) {
    if (!usable(lens) || !pose || (count && (!stop_xy || !launch))) return P2F_BAD_INPUT;
    const System s(*lens, pose[0], pose[1]);
    Slope j;
    double chief[2];
    if (!chief_ray(s, pose[0], pose[1], chief, j)) return P2F_RAY_FAILURE;
    for (std::size_t i = 0; i < count; ++i) {
        double w = kNaN, *t = launch + 2 * i;
        if (!stop_ray(s, chief, j, stop_xy[2 * i], stop_xy[2 * i + 1], t, w)) t[0] = t[1] = w = kNaN;
        if (weight) weight[i] = w;
    }
    return P2F_OK;
}

p2f_status p2f_canon_trace(const p2f_canon_lens *lens, const double *pose, uint32_t count, const double *launch,
                           double *state, int32_t *ray_class) {
    if (!usable(lens) || !pose || (count && (!launch || !state || !ray_class))) return P2F_BAD_INPUT;
    const System s(*lens, pose[0], pose[1]);
    for (std::size_t i = 0; i < count; ++i) {
        double *o = state + i * P2F_CANON_TRACED * 6;
        const int kind = ray_class[i] = trace(s, launch[2 * i], launch[2 * i + 1], kSensor, [&](int n, int, const Ray &r) {
            std::copy_n(r.q, 3, o + 6 * n);
            std::copy_n(r.e, 3, o + 6 * n + 3);
        });
        if (kind && kind != -kStop) std::fill_n(o, P2F_CANON_TRACED * 6, kNaN);
    }
    return P2F_OK;
}
