// Energy-independent stationary-value families for transverse quadrature.
// Shared by scalar patches and the acoustic model's pyramid faces.
#pragma once

#include "line_tools.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace tres_serols::line
{

class TurningCurves
{
public:
    // W at the family's points at outer position x, ordered by position
    using Slice = std::function<void(double, std::vector<double>&)>;

    explicit TurningCurves(Slice slice, int n_samples = 32)
        : slice_(std::move(slice))
    {
        std::vector<double> xs;
        for (int j = 0; j <= n_samples; ++j)
            xs.push_back(double(j) / n_samples);
        std::vector<std::vector<double>> ws(xs.size());
        for (std::size_t j = 0; j < xs.size(); ++j)
            slice_(xs[j], ws[j]);
        std::vector<double> extra;
        for (std::size_t j = 0; j + 1 < xs.size(); ++j)
            if (ws[j].size() != ws[j + 1].size()) {
                // the number of points changes: bracket where
                double a = xs[j], b = xs[j + 1];
                const std::size_t na = ws[j].size();
                std::vector<double> w;
                for (int it = 0; it < 50 && b - a > 1e-13; ++it) {
                    const double m = 0.5 * (a + b);
                    slice_(m, w);
                    (w.size() == na ? a : b) = m;
                }
                extra.push_back(a);
                extra.push_back(b);
            }
        for (std::size_t j = 1; j + 1 < xs.size(); ++j) {
            const auto &l = ws[j - 1], &m = ws[j], &r = ws[j + 1];
            if (l.size() != m.size() || m.size() != r.size())
                continue;
            for (std::size_t k = 0; k < m.size(); ++k)
                if ((m[k] - l[k]) * (r[k] - m[k]) < 0.0) {
                    const double x0 = extremum(xs[j - 1], xs[j + 1], k,
                                               m.size(), m[k] < l[k]);
                    extra.push_back(x0);
                    // its value and curvature, for the near misses
                    std::vector<double> wl, w0, wr;
                    const double d = 1e-3;
                    slice_(x0 - d, wl);
                    slice_(x0, w0);
                    slice_(x0 + d, wr);
                    if (wl.size() == m.size() &&
                        w0.size() == m.size() && wr.size() == m.size())
                        extrema_.push_back(
                            {x0, w0[k],
                             (wl[k] - 2.0 * w0[k] + wr[k]) / (d * d)});
                }
        }
        // each branch's value and slope at the two ends, for the near
        // misses just past them
        for (double x0 : {0.0, 1.0}) {
            std::vector<double> w0, w1;
            const double d = x0 == 0.0 ? 1e-3 : -1e-3;
            slice_(x0, w0);
            slice_(x0 + d, w1);
            if (w0.size() == w1.size())
                for (std::size_t k = 0; k < w0.size(); ++k)
                    ends_.push_back({x0, w0[k], (w1[k] - w0[k]) / d});
        }
        x_ = xs;
        x_.insert(x_.end(), extra.begin(), extra.end());
        std::sort(x_.begin(), x_.end());
        x_.erase(std::unique(x_.begin(), x_.end()), x_.end());
        w_.resize(x_.size());
        for (std::size_t j = 0; j < x_.size(); ++j)
            slice_(x_[j], w_[j]);
    }

    // Near misses of E: a branch that comes close to E without reaching it,
    // at an extremum inside (W ~ h0 + h''/2 (x - x0)^2, a conjugate pair x0
    // +- i sqrt(2 |h0 - E| / |h''|)) or just past an end (W ~ h + h' (x -
    // x0), crossing at a distance |h - E| / |h'| outside): appends (x, how
    // far its singular point lies beyond x) for those within `reach`. A
    // branch that reaches E exactly at an extremum or at an end gives (x,
    // 0), a turning point there.
    void near_misses(double E, double reach,
                     std::vector<std::pair<double, double>>& out) const
    {
        for (const Point& p : extrema_) {
            // a minimum above E or a maximum below it: not reached (and
            // reached exactly, or missed by a pair at rounding distance:
            // a double turning point at x0, s = 0)
            if (p.d > 0.0 ? p.h < E : p.d < 0.0 && p.h > E)
                continue;
            double s =
                std::sqrt(2.0 * std::abs(p.h - E) / std::abs(p.d));
            if (s < DOUBLE_ROOT)
                s = 0.0;
            if (s < reach)
                out.emplace_back(p.x, s);
        }
        for (const Point& p : ends_) {
            if (p.d == 0.0)
                continue;
            // the crossing of the tangent, outside the end (x0 = 0: at
            // negative distance from it), or at it (a turning point at the
            // end, which the sign changes of breakpoints do not see)
            const double t = (E - p.h) / p.d;
            const bool outside = p.x == 0.0 ? t <= 0.0 : t >= 0.0;
            if (outside && std::abs(t) < reach)
                out.emplace_back(p.x, std::abs(t));
        }
    }

    // The energies E at which near_misses(E, reach) can append anything,
    // as one interval [lo, hi] (empty: lo > hi); outside it, nothing.
    void near_window(double reach, double& lo, double& hi) const
    {
        lo = std::numeric_limits<double>::infinity();
        hi = -lo;
        auto add = [&](double h, double half) {
            lo = std::min(lo, h - half);
            hi = std::max(hi, h + half);
        };
        for (const Point& p : extrema_)
            add(p.h, 0.5 * std::abs(p.d) * reach * reach);
        for (const Point& p : ends_)
            if (p.d != 0.0)
                add(p.h, reach * std::abs(p.d));
    }

    bool empty() const
    {
        for (const auto& w : w_)
            if (!w.empty())
                return false;
        return true;
    }

    // the x where a branch's W crosses E, appended to `out`
    void breakpoints(double E, std::vector<double>& out) const
    {
        std::vector<double> w;
        for (std::size_t j = 0; j + 1 < x_.size(); ++j) {
            const auto &a = w_[j], &b = w_[j + 1];
            if (a.size() != b.size())
                continue;
            for (std::size_t k = 0; k < a.size(); ++k) {
                // a sample on E exactly (an exact coincidence: a level
                // curve tangent to an edge) is a turning point itself
                if (a[k] == E)
                    out.push_back(x_[j]);
                if (j + 2 == x_.size() && b[k] == E)
                    out.push_back(x_[j + 1]);
                // (compared, not multiplied: the product of the two
                // differences underflows to -0 next to a subnormal E)
                if (!((a[k] < E && b[k] > E) || (a[k] > E && b[k] < E)))
                    continue;
                double lo = x_[j], hi = x_[j + 1];
                const bool rising = a[k] < E;
                for (int it = 0; it < 60 && hi - lo > 1e-14; ++it) {
                    const double m = 0.5 * (lo + hi);
                    slice_(m, w);
                    if (w.size() != a.size())
                        break;
                    ((w[k] < E) == rising ? lo : hi) = m;
                }
                out.push_back(0.5 * (lo + hi));
            }
        }
    }

private:
    // the extremum of branch k (minimum if `minimum`) on [a, b]
    double extremum(double a, double b, std::size_t k, std::size_t n,
                    bool minimum) const
    {
        const double g = 0.5 * (std::sqrt(5.0) - 1.0);
        std::vector<double> w;
        auto f = [&](double x) {
            slice_(x, w);
            if (w.size() != n)
                return minimum
                           ? std::numeric_limits<double>::infinity()
                           : -std::numeric_limits<double>::infinity();
            return minimum ? w[k] : -w[k];
        };
        double c = b - g * (b - a), d = a + g * (b - a);
        double fc = f(c), fd = f(d);
        for (int it = 0; it < 80 && b - a > 1e-13; ++it) {
            if (fc < fd) {
                b = d;
                d = c;
                fd = fc;
                c = b - g * (b - a);
                fc = f(c);
            }
            else {
                a = c;
                c = d;
                fc = fd;
                d = a + g * (b - a);
                fd = f(d);
            }
        }
        return 0.5 * (a + b);
    }

    // a branch's position, value h and derivative d there (the second at
    // an extremum, the first at an end)
    struct Point
    {
        double x, h, d;
    };

    Slice slice_;
    std::vector<double> x_;
    std::vector<std::vector<double>> w_;
    std::vector<Point> extrema_, ends_;
};

// The 6-point Gauss-Legendre rule after the smoothstep substitution on
// [a, b] (x and w overwritten).
inline void smoothstep6(double a, double b, double x[6], double w[6])
{
    const double h = b - a;
    for (int i = 0; i < 6; ++i) {
        const double t = 0.5 * (line::GL6_X[i] + 1.0);
        x[i] = a + h * t * t * (3.0 - 2.0 * t);
        w[i] = 0.5 * line::GL6_W[i] * h * 6.0 * t * (1.0 - t);
    }
}

} // namespace tres_serols::line
