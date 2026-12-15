#include "optics.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

namespace optics {
namespace {
// Fixed-size forward derivatives. Two directions solve the ray slope; six give
// the implicit slope derivative with respect to all four pose parameters.
template<int N> struct Dual {
    double v;
    std::array<double, N> d{};
    Dual(double value = 0.) : v(value) {}
    friend Dual operator+(const Dual& a, const Dual& b) {
        Dual r(a.v + b.v); for (int i = 0; i < N; ++i) r.d[i] = a.d[i] + b.d[i]; return r;
    }
    friend Dual operator-(const Dual& a, const Dual& b) {
        Dual r(a.v - b.v); for (int i = 0; i < N; ++i) r.d[i] = a.d[i] - b.d[i]; return r;
    }
    friend Dual operator*(const Dual& a, const Dual& b) {
        Dual r(a.v * b.v); for (int i = 0; i < N; ++i) r.d[i] = a.d[i] * b.v + a.v * b.d[i]; return r;
    }
    friend Dual operator/(const Dual& a, const Dual& b) {
        const double inv = 1. / b.v; Dual r(a.v * inv);
        for (int i = 0; i < N; ++i) r.d[i] = (a.d[i] - r.v * b.d[i]) * inv;
        return r;
    }
    friend Dual operator-(const Dual& a) { return Dual(0.) - a; }
};
double value(double x) { return x; }
template<int N> double value(const Dual<N>& x) { return x.v; }
double root(double x) { return std::sqrt(x); }
template<int N> Dual<N> root(const Dual<N>& a) {
    Dual<N> r(std::sqrt(a.v)); const double s = .5 / r.v;
    for (int i = 0; i < N; ++i) r.d[i] = s * a.d[i];
    return r;
}

template<class T> struct V {
    T x, y, z;
    friend V operator+(const V& a, const V& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
    friend V operator-(const V& a, const V& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
    friend V operator*(const V& a, const T& b) { return {a.x * b, a.y * b, a.z * b}; }
};
template<class T> T dot(const V<T>& a, const V<T>& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
template<class T> V<T> unit(const V<T>& a) { return a * (T(1) / root(dot(a, a))); }
template<class T, class G> V<T> lift(const V<G>& a) { return {T(a.x), T(a.y), T(a.z)}; }

Vec3 rot_x(const Vec3& v, double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    return {v.x, c * v.y - s * v.z, s * v.y + c * v.z};
}
Vec3 rot_y(const Vec3& v, double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    return {c * v.x + s * v.z, v.y, -s * v.x + c * v.z};
}
Vec3 rot_z(const Vec3& v, double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    return {c * v.x - s * v.y, s * v.x + c * v.y, v.z};
}
// CODE V bench-frame tilt convention: v_bench = Rx(-ADE) * Ry(-BDE) * Rz(-CDE) * v_local.
void frame_from_angles(double ade_deg, double bde_deg, double cde_deg,
                       Vec3& ax, Vec3& ay, Vec3& az) {
    const double a = -ade_deg * pi / 180.;
    const double b = -bde_deg * pi / 180.;
    const double c = -cde_deg * pi / 180.;
    auto to_bench = [&](const Vec3& v) { return rot_x(rot_y(rot_z(v, c), b), a); };
    ax = to_bench({1., 0., 0.});
    ay = to_bench({0., 1., 0.});
    az = to_bench({0., 0., 1.});
}

template<class T> struct EyeBasis {
    V<T> origin, ex, ey, ez;
};

template<class T> struct PosedChannel {
    V<T> source, led_x, led_y, led_z;
    V<T> stop, cam_x, cam_y, cam_z;
};

void differentiate(double&, int, double) {}
template<int N> void differentiate(Dual<N>& x, int i, double d) { x.d[i] = d; }

template<class T> EyeBasis<T> make_basis(const Eye& c, const State& p) {
    const double a = p[0] * pi / 180., b = p[1] * pi / 180.;
    T sa(std::sin(a)), ca(std::cos(a)), sb(std::sin(b)), cb(std::cos(b)), tx(p[2]), ty(p[3]);
    const double rad_per_arcmin = pi / 10800.;
    differentiate(sa, 2, rad_per_arcmin * value(ca));
    differentiate(ca, 2, -rad_per_arcmin * value(sa));
    differentiate(sb, 3, rad_per_arcmin * value(cb));
    differentiate(cb, 3, -rad_per_arcmin * value(sb));
    differentiate(tx, 4, .001);
    differentiate(ty, 5, .001);
    // Columns of Ry(BDE) Rx(ADE), converting bench vectors into the eye frame.
    const V<T> ex{cb, T(0), -sb}, ey{sb * sa, ca, cb * sa}, ez{sb * ca, -sa, cb * ca};
    // Two nested rotations about their own axial stations. At neutral both
    // pivot translations cancel, leaving the anterior apex at its reference.
    const double separation = c.bde_depth - c.pivot_depth_mm;
    const V<T> origin = V<T>{-sb * T(separation), T(0),
                             T(c.pivot_depth_mm) + (T(1) - cb) * T(separation)}
                        - ex * tx - ey * ty - ez * T(c.pivot_depth_mm);
    return {origin, ex, ey, ez};
}

template<class T> V<T> to_eye_vec(const EyeBasis<T>& basis, const Vec3& v) {
    return basis.ex * T(v.x) + basis.ey * T(v.y) + basis.ez * T(v.z);
}

template<class T> PosedChannel<T> pose_channel(const EyeBasis<T>& basis, const Channel& ch) {
    PosedChannel<T> out{};
    out.source = basis.origin + to_eye_vec(basis, ch.source);
    out.led_x = to_eye_vec(basis, ch.led_x);
    out.led_y = to_eye_vec(basis, ch.led_y);
    out.led_z = to_eye_vec(basis, ch.led_z);
    out.stop = basis.origin + to_eye_vec(basis, ch.stop);
    out.cam_x = to_eye_vec(basis, ch.cam_x);
    out.cam_y = to_eye_vec(basis, ch.cam_y);
    out.cam_z = to_eye_vec(basis, ch.cam_z);
    return out;
}

// Intersect the vertex sheet of x^2+y^2+(1+K)z^2-2Rz=0 (z relative to vertex).
// Differentiate its implicit equation at the accepted root. This also avoids
// differentiating a cancellation-prone quadratic formula at grazing incidence.
template<class T> bool hit(const V<T>& o, const V<T>& d, double zv, double radius, double conic,
                           V<T>& p, V<T>& normal) {
    const double k = 1. + conic, x = value(o.x), y = value(o.y), z = value(o.z) - zv;
    const double dx = value(d.x), dy = value(d.y), dz = value(d.z);
    const double dd = dx * dx + dy * dy + dz * dz;
    if (!(dd > 0.)) return false;
    const double t0 = -(x * dx + y * dy + (z - radius) * dz) / dd;
    const double ox = x + t0 * dx, oy = y + t0 * dy, oz = z + t0 * dz;
    const double a = dx * dx + dy * dy + k * dz * dz;
    const double b = ox * dx + oy * dy + (k * oz - radius) * dz;
    const double cc = ox * ox + oy * oy + oz * (k * oz - 2. * radius);
    const double disc = b * b - a * cc;
    if (!(disc > 0.)) return false;
    const double q = -b - std::copysign(std::sqrt(disc), b);
    double t = std::numeric_limits<double>::infinity();
    auto consider = [&](double candidate) {
        if (candidate > 1e-9 && candidate < t && radius - k * (z + candidate * dz) > 0.) t = candidate;
    };
    if (std::abs(a) > 1e-15) consider(t0 + q / a);
    if (q != 0.) consider(t0 + cc / q);
    if (!std::isfinite(t)) return false;
    V<T> h = o + d * T(t);
    const double nx = value(h.x), ny = value(h.y), nz = k * (value(h.z) - zv) - radius;
    const double denom = nx * dx + ny * dy + nz * dz;
    if (std::abs(denom) < 1e-12) return false;
    if constexpr (!std::is_same_v<T, double>) {
        for (std::size_t i = 0; i < h.x.d.size(); ++i) {
            const double dt = -(nx * h.x.d[i] + ny * h.y.d[i] + nz * h.z.d[i]) / denom;
            h.x.d[i] += dx * dt; h.y.d[i] += dy * dt; h.z.d[i] += dz * dt;
        }
    }
    p = h;
    normal = unit(V<T>{h.x, h.y, T(k) * (h.z - T(zv)) - T(radius)});
    return true;
}

// CODE V AAS with zero polynomial coefficients. The square root selects the
// vertex sheet. Its derivatives give the surface normal and the ray Jacobian.
template<class T> bool biconic_sag(T x, T y, double cx, double cy, double ax, double ay,
                                   T& sag, T& gx, T& gy) {
    const T radicand = T(1) - T(ax) * x * x - T(ay) * y * y;
    if (!(value(radicand) > 0.)) return false;
    const T w = root(radicand);
    const T inv = T(1) / (T(1) + w);
    sag = (T(cx) * x * x + T(cy) * y * y) * inv;
    gx = x * inv * (T(2 * cx) + sag * T(ax) / w);
    gy = y * inv * (T(2 * cy) + sag * T(ay) / w);
    return true;
}

template<class T> bool surface_hit(const V<T>& o, const V<T>& d, double zv,
                                   double rx, double ry, double kx, double ky,
                                   V<T>& point, V<T>& normal) {
    if (rx == ry && kx == ky) return hit(o, d, zv, ry, ky, point, normal);
    const V<double> origin{value(o.x), value(o.y), value(o.z)};
    const V<double> dir{value(d.x), value(d.y), value(d.z)};
    const double cx = 1. / rx, cy = 1. / ry, ax = (1 + kx) * cx * cx, ay = (1 + ky) * cy * cy;
    V<double> seed{}, seed_normal{};
    double t;
    if (hit(origin, dir, zv, ry, ky, seed, seed_normal)) {
        t = dot(seed - origin, dir) / dot(dir, dir);
    } else if (std::abs(dir.z) > 1e-12) {
        t = (zv - origin.z) / dir.z;
    } else {
        return false;
    }
    for (int i = 0; i < 20; ++i) {
        const V<double> p = origin + dir * t;
        double sag, gx, gy;
        if (!(t > 1e-9) || !biconic_sag(p.x, p.y, cx, cy, ax, ay, sag, gx, gy)) return false;
        const double error = p.z - zv - sag, slope = dir.z - gx * dir.x - gy * dir.y;
        if (std::abs(slope) < 1e-12) return false;
        if (std::abs(error) < 2e-14) {
            V<T> h = o + d * T(t);
            if constexpr (!std::is_same_v<T, double>) {
                for (std::size_t j = 0; j < h.x.d.size(); ++j) {
                    const double dt = (gx * h.x.d[j] + gy * h.y.d[j] - h.z.d[j]) / slope;
                    h.x.d[j] += dir.x * dt; h.y.d[j] += dir.y * dt; h.z.d[j] += dir.z * dt;
                }
            }
            T hs, hx, hy;
            if (!biconic_sag(h.x, h.y, cx, cy, ax, ay, hs, hx, hy)) return false;
            point = h;
            normal = unit(V<T>{hx, hy, T(-1)});
            return true;
        }
        t -= error / slope;
    }
    return false;
}

template<class T> bool refract(V<T>& d, const V<T>& n, double ratio) {
    const T dn = dot(d, n);
    const double sign = value(dn) > 0. ? -1. : 1.;
    const T cosine = dn * T(-sign);
    const T k = T(1) - T(ratio * ratio) * (T(1) - cosine * cosine);
    if (!(value(k) > 0.)) return false;
    d = d * T(ratio) + n * (T(sign) * (T(ratio) * cosine - root(k)));
    return true;
}

template<class T, class G> bool miss(const PosedChannel<G>& ch, const Eye& c, bool posterior,
                                     const T& sx, const T& sy, T& fx, T& fy, bool& clear) {
    V<T> p, n, d = unit(lift<T>(ch.cam_x) * sx + lift<T>(ch.cam_y) * sy + lift<T>(ch.cam_z));
    if (!surface_hit(lift<T>(ch.stop), d, 0., c.front_rx, c.front_radius_mm, c.front_kx,
                     c.front_conic, p, n)) return false;
    const auto radial = [](const V<T>& pt) { return value(pt.x) * value(pt.x) + value(pt.y) * value(pt.y); };
    const double aperture2 = c.clear_radius_mm * c.clear_radius_mm;
    if (posterior) {
        if (!refract(d, n, 1. / c.index) ||
            !surface_hit(p, d, c.thickness_mm, c.back_rx, c.back_radius_mm, c.back_kx,
                         c.back_conic, p, n)) return false;
        clear = radial(p) <= aperture2;
        d = d - n * (T(2) * dot(d, n));
        if (!surface_hit(p, d, 0., c.front_rx, c.front_radius_mm, c.front_kx,
                         c.front_conic, p, n) ||
            !refract(d, n, c.index)) return false;
        clear = clear && radial(p) <= aperture2;
    } else {
        clear = radial(p) <= aperture2;
        d = d - n * (T(2) * dot(d, n));
    }
    const V<T> delta = p - lift<T>(ch.source), nz = lift<T>(ch.led_z);
    const T denom = dot(d, nz);
    if (std::abs(value(denom)) < 1e-10) return false;
    const T length = -dot(delta, nz) / denom;
    if (!(value(length) > 0.)) return false;
    const V<T> error = delta + d * length;
    fx = dot(error, lift<T>(ch.led_x));
    fy = dot(error, lift<T>(ch.led_y));
    return std::isfinite(value(fx)) && std::isfinite(value(fy));
}

bool solve2(double a, double b, double c, double d, double u, double v, double& x, double& y) {
    const double det = a * d - b * c;
    if (std::abs(det) < 1e-15 || !std::isfinite(det)) return false;
    x = (d * u - b * v) / det;
    y = (a * v - c * u) / det;
    return true;
}

// Fermat's condition on the Y-meridian reference conic supplies a starting
// slope. Spherical-center bisector seeding and path-length backtracking ensure
// convergence even for oblique peripheral reflections.
bool mirror_seed(const PosedChannel<double>& ch, const p2f_cornea& c, bool back,
                 double& sx, double& sy) {
    const double radius = back ? c.back_radius_mm : c.front_radius_mm;
    const double k = 1. + (back ? c.back_conic : c.front_conic);
    const double zv = back ? c.thickness_mm : 0.;
    const V<double> center{0., 0., zv + radius};
    const V<double> bis = unit(ch.stop - center) + unit(ch.source - center);
    const double bis_len = std::sqrt(dot(bis, bis));
    double x = 0., y = 0.;
    if (bis_len > 1e-12) {
        x = radius * bis.x / bis_len;
        y = radius * bis.y / bis_len;
        if (k > 0.) {
            const double max_r = 0.85 * radius / std::sqrt(k);
            const double r0 = std::hypot(x, y);
            if (r0 > max_r) {
                x *= max_r / r0;
                y *= max_r / r0;
            }
        }
    }
    auto path_len = [&](double cx, double cy) {
        const double rr = cx * cx + cy * cy, disc = radius * radius - k * rr;
        if (!(disc > 0.)) return std::numeric_limits<double>::infinity();
        const double w = std::sqrt(disc);
        const V<double> pt{cx, cy, zv + rr / (radius + w)};
        const V<double> d1 = pt - ch.stop, d2 = pt - ch.source;
        return std::sqrt(dot(d1, d1)) + std::sqrt(dot(d2, d2));
    };
    V<double> last_p{};
    double last_gmax = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 60; ++i) {
        const double rr = x * x + y * y, disc = radius * radius - k * rr;
        if (!(disc > 0.)) return false;
        const double w = std::sqrt(disc), zx = x / w, zy = y / w;
        const V<double> p{x, y, zv + rr / (radius + w)}, tx{1., 0., zx}, ty{0., 1., zy};
        double gx = 0., gy = 0., xx = 0., yy = 0., xy = 0., uz = 0., cur_len = 0.;
        for (const V<double>* end : {&ch.stop, &ch.source}) {
            const auto delta = p - *end;
            const double dist = std::sqrt(dot(delta, delta));
            if (!(dist > 1e-15)) return false;
            cur_len += dist;
            const double inv = 1. / dist;
            const auto u = delta * inv;
            const double ux = dot(u, tx), uy = dot(u, ty);
            gx += ux; gy += uy; uz += u.z;
            xx += (1. + zx * zx - ux * ux) * inv;
            yy += (1. + zy * zy - uy * uy) * inv;
            xy += (zx * zy - ux * uy) * inv;
        }
        const double gmax = std::max(std::abs(gx), std::abs(gy));
        last_p = p;
        last_gmax = gmax;
        if (gmax < 1e-13) {
            const auto ray = p - ch.stop;
            const double zcam = dot(ray, ch.cam_z);
            if (!(zcam > 0.)) return false;
            sx = dot(ray, ch.cam_x) / zcam;
            sy = dot(ray, ch.cam_y) / zcam;
            return true;
        }
        const double factor = uz * k / (w * w * w);
        xx += uz / w + factor * x * x;
        yy += uz / w + factor * y * y;
        xy += factor * x * y;
        const double lam_min = 0.5 * (xx + yy) - std::hypot(0.5 * (xx - yy), xy);
        if (lam_min < 1e-6) {
            const double reg = 1e-6 - lam_min;
            xx += reg;
            yy += reg;
        }
        double dx = 0., dy = 0.;
        if (!solve2(xx, xy, xy, yy, gx, gy, dx, dy)) return false;
        const double step = std::max(1., std::hypot(dx, dy) / (0.3 * radius));
        dx /= step; dy /= step;
        bool accepted = false;
        const double len_tol = 1e-13 * (1. + cur_len);
        for (int bt = 0; bt < 30; ++bt) {
            if (path_len(x - dx, y - dy) <= cur_len + len_tol) {
                x -= dx; y -= dy;
                accepted = true;
                break;
            }
            dx *= 0.5; dy *= 0.5;
        }
        if (!accepted) {
            if (gmax < 1e-7) {
                const auto ray = p - ch.stop;
                const double zcam = dot(ray, ch.cam_z);
                if (!(zcam > 0.)) return false;
                sx = dot(ray, ch.cam_x) / zcam;
                sy = dot(ray, ch.cam_y) / zcam;
                return true;
            }
            return false;
        }
    }
    if (last_gmax < 1e-7) {
        const auto ray = last_p - ch.stop;
        const double zcam = dot(ray, ch.cam_z);
        if (!(zcam > 0.)) return false;
        sx = dot(ray, ch.cam_x) / zcam;
        sy = dot(ray, ch.cam_y) / zcam;
        return true;
    }
    return false;
}

bool shoot(const PosedChannel<double>& ch, const Eye& c, bool back,
           double& sx, double& sy, bool& clear) {
    for (int i = 0; i < 20; ++i) {
        Dual<2> x(sx), y(sy), u, v; x.d[0] = 1.; y.d[1] = 1.;
        if (!miss(ch, c, back, x, y, u, v, clear)) return false;
        if (std::max(std::abs(u.v), std::abs(v.v)) < 5e-12) return true;
        double dx = 0., dy = 0.;
        if (!solve2(u.d[0], u.d[1], v.d[0], v.d[1], u.v, v.v, dx, dy)) return false;
        const double scale = std::max(1., std::max(std::abs(dx), std::abs(dy)) / .15);
        sx -= dx / scale; sy -= dy / scale;
        if (scale == 1. && std::max(std::abs(dx), std::abs(dy)) < 1e-14 &&
            std::max(std::abs(u.v), std::abs(v.v)) < 1e-9) {
            return true;
        }
    }
    return false;
}
}  // namespace

bool build_rig(const p2f_rig& config, Rig& out) {
    if (!config.channels || config.spot_count < 2u || config.spot_count > max_spots) return false;
    out = Rig{};
    out.spot_count = config.spot_count;
    for (uint32_t i = 0; i < config.spot_count; ++i) {
        const p2f_channel& src = config.channels[i];
        if (src.posterior > 1u) return false;
        for (double v : {src.source.xyz_mm[0], src.source.xyz_mm[1], src.source.xyz_mm[2],
                         src.source.ade_deg, src.source.bde_deg, src.source.cde_deg,
                         src.camera.stop_xyz_mm[0], src.camera.stop_xyz_mm[1], src.camera.stop_xyz_mm[2],
                         src.camera.ade_deg, src.camera.bde_deg, src.camera.cde_deg,
                         src.camera.sensor_scale_mm}) {
            if (!std::isfinite(v)) return false;
        }
        if (!(std::abs(src.camera.sensor_scale_mm) > 0.)) return false;
        Channel& dst = out.channels[i];
        dst.source = {src.source.xyz_mm[0], src.source.xyz_mm[1], src.source.xyz_mm[2]};
        frame_from_angles(src.source.ade_deg, src.source.bde_deg, src.source.cde_deg,
                          dst.led_x, dst.led_y, dst.led_z);
        dst.stop = {src.camera.stop_xyz_mm[0], src.camera.stop_xyz_mm[1], src.camera.stop_xyz_mm[2]};
        frame_from_angles(src.camera.ade_deg, src.camera.bde_deg, src.camera.cde_deg,
                          dst.cam_x, dst.cam_y, dst.cam_z);
        dst.sensor_scale_mm = src.camera.sensor_scale_mm;
        dst.posterior = src.posterior != 0u;
    }
    return true;
}

bool evaluate(const Eye& c, const Rig& rig, const State& p, uint32_t requested,
              const Spots* hint, bool need_jacobian, Rays& out) {
    const auto basis = make_basis<double>(c, p);
    EyeBasis<Dual<6>> deriv_basis{};
    if (need_jacobian) deriv_basis = make_basis<Dual<6>>(c, p);
    out.visible = 0;
    for (uint32_t i = 0; i < rig.spot_count; ++i) {
        if (!(requested & (1u << i))) continue;
        const Channel& ch_cfg = rig.channels[i];
        const auto ch = pose_channel(basis, ch_cfg);
        const double scale_mm = ch_cfg.sensor_scale_mm;
        double sx = 0., sy = 0.;
        bool clear = false, solved = false;
        if (hint) {
            sx = (*hint)[2 * i] / scale_mm;
            sy = (*hint)[2 * i + 1] / scale_mm;
            if (std::isfinite(sx) && std::isfinite(sy)) {
                solved = shoot(ch, c, ch_cfg.posterior, sx, sy, clear);
            }
        }
        if (!solved && (!mirror_seed(ch, c, ch_cfg.posterior, sx, sy) ||
                        !shoot(ch, c, ch_cfg.posterior, sx, sy, clear))) {
            return false;
        }
        out.xy[2 * i] = scale_mm * sx;
        out.xy[2 * i + 1] = scale_mm * sy;
        if (clear) out.visible |= 1u << i;
        if (need_jacobian) {
            const auto dch = pose_channel(deriv_basis, ch_cfg);
            Dual<6> x(sx), y(sy), u, v; x.d[0] = 1.; y.d[1] = 1.;
            if (!miss(dch, c, ch_cfg.posterior, x, y, u, v, clear)) return false;
            for (int k = 0; k < 4; ++k) {
                double dx = 0., dy = 0.;
                if (!solve2(u.d[0], u.d[1], v.d[0], v.d[1], -u.d[k + 2], -v.d[k + 2], dx, dy)) {
                    return false;
                }
                out.jac[2 * i][k] = 1000. * scale_mm * dx;
                out.jac[2 * i + 1][k] = 1000. * scale_mm * dy;
            }
        }
    }
    return true;
}
}  // namespace optics
