// Forward trace through the full Canon lens. Geometry and rules: p2_canon.h and CURRENT_PLAN.md, Section 25.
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

struct Ray { double q[3], e[3]; };  // position and direction

// Place of a body in its parent frame, as one CODE V surface: origin (mm), then the tilts (deg).
struct Place {
    Matrix m;
    double o[3];

    Place(double x, double y, double z, const double *tilt) : m(codev_rotation(tilt[0], tilt[1], tilt[2])), o{x, y, z} {}

    Ray in(const Ray &r) const {  // parent to local
        const double q[3] = {r.q[0] - o[0], r.q[1] - o[1], r.q[2] - o[2]};
        Ray p{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) { p.q[i] += m.m[j][i] * q[j]; p.e[i] += m.m[j][i] * r.e[j]; }
        return p;
    }
    Ray out(const Ray &r) const {  // local to parent
        Ray p{{o[0], o[1], o[2]}, {}};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) { p.q[i] += m.m[i][j] * r.q[j]; p.e[i] += m.m[i][j] * r.e[j]; }
        return p;
    }
};

// One lens at one pose.
struct System {
    const p2f_canon_lens &lens;
    const Place eye, front, rear, camera;  // eye from O, S4 in the eye, S5 in S4, first lens vertex from O

    System(const p2f_canon_lens &l, const double *p)
        : lens(l), eye(p[0], p[1], p[2], p + 3), front(l.cornea_mm[0], l.cornea_mm[1], l.cornea_mm[2], l.cornea_tilt_deg),
          rear(l.rear_mm[0], l.rear_mm[1], l.thickness_mm[4], l.rear_tilt_deg),
          camera(l.camera_mm[0], l.camera_mm[1], l.camera_mm[2], l.camera_tilt_deg) {}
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
    double n1 = 1;
    Ray r{{l.led_mm[0], l.led_mm[1], l.led_mm[2]}, {tx, ty, 1}};
    normalize(r.e);
    int event = 0;
    for (int i = 0; i < P2F_CANON_TRACED && kTraced[i] <= last; ++i) {
        const int k = kTraced[i];
        if (k == 4) r = s.front.in(s.eye.in(r));
        else if (k == 5) r = s.rear.in(r);
        else if (k == 6) r = s.rear.out(r);  // S6 is S4 again
        else if (k == kPupil) r = s.camera.in(s.eye.out(s.front.out(r)));
        if (k >= kPupil) r.q[2] -= l.thickness_mm[k - 1];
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
    const double radius = 1 / s.lens.curvature_per_mm[5];
    const Ray c = s.eye.out(s.front.out(s.rear.out({{0, 0, radius}, {}})));    // centre of the sphere
    const Ray pupil = s.camera.out({{0, 0, s.lens.thickness_mm[kPupil - 1]}, {}});
    double u[3], v[3], n[3], d[3];
    for (int i = 0; i < 3; ++i) { u[i] = s.lens.led_mm[i] - c.q[i]; v[i] = pupil.q[i] - c.q[i]; }
    normalize(u);
    normalize(v);
    for (int i = 0; i < 3; ++i) n[i] = u[i] + v[i];
    normalize(n);
    for (int i = 0; i < 3; ++i) d[i] = c.q[i] + radius * n[i] - s.lens.led_mm[i];  // LED to mirror point
    t[0] = d[0] / d[2];
    t[1] = d[1] / d[2];
    return aim(s, kPupil, 0, 0, t, j) && aim(s, kStop, 0, 0, t, j);
}

// Chief ray at any pose. If the direct start fails, follow the ray from the straight eye in steps of 1 deg.
bool chief_ray(const System &s, const double *pose, double *t, Slope &j) {
    if (direct_chief_ray(s, t, j)) return true;
    const double most = std::max({std::abs(pose[3]), std::abs(pose[4]), std::abs(pose[5])});
    if (!(most > 0 && most <= 180)) return false;
    const int steps = int(std::ceil(most));
    for (int i = 0; i <= steps; ++i) {
        const double f = double(i) / steps, part[6] = {pose[0], pose[1], pose[2], f * pose[3], f * pose[4], f * pose[5]};
        const System p(s.lens, i == steps ? pose : part);
        if (!(i ? aim(p, kStop, 0, 0, t, j) : direct_chief_ray(p, t, j))) return false;
    }
    return true;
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

bool spot(const System &s, const double *pose, p2f_canon_spot &o) {
    Slope j;
    double chief[2], sensor[2] = {}, sum = 0, flux = 0, m[5] = {};
    if (!chief_ray(s, pose, chief, j)) return false;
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
        const double *pose = poses + 6 * std::size_t(i);
        if (spot(System(*lens, pose), pose, spots[i])) spots[i].status = P2F_OK;
        else spots[i] = {{kNaN, kNaN}, {kNaN, kNaN}, {kNaN, kNaN}, {kNaN, kNaN}, kNaN, kNaN, {kNaN, kNaN, kNaN}, P2F_RAY_FAILURE, 0};
    }
    return P2F_OK;
}

p2f_status p2f_canon_aim(const p2f_canon_lens *lens, const double *pose, uint32_t count, const double *stop_xy,
                         double *launch, double *weight) {
    if (!usable(lens) || !pose || (count && (!stop_xy || !launch))) return P2F_BAD_INPUT;
    const System s(*lens, pose);
    Slope j;
    double chief[2];
    if (!chief_ray(s, pose, chief, j)) return P2F_RAY_FAILURE;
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
    const System s(*lens, pose);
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
