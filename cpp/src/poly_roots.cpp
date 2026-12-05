#include "poly_roots.hpp"

#include <boost/math/constants/constants.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

using boost::math::double_constants::pi;

namespace tres_serols
{

namespace
{

constexpr double EPS8 = 8.0 * std::numeric_limits<double>::epsilon();

// p(z) and p'(z) for a monic-normalized real polynomial b[0..n], by Horner.
void horner(const double* b, int n, std::complex<double> z,
            std::complex<double>& p, std::complex<double>& dp)
{
    p = b[n];
    dp = 0.0;
    for (int i = n - 1; i >= 0; --i) {
        dp = dp * z + p;
        p = p * z + b[i];
    }
}

// sum_i |b_i| |z|^i: the scale of the rounding in evaluating p at z.
double rounding_bound(const double* b, int n, double az)
{
    double bound = std::abs(b[n]);
    for (int i = n - 1; i >= 0; --i)
        bound = bound * az + std::abs(b[i]);
    return bound;
}

// The roots of a monic linear or quadratic polynomial (the quadratic
// formula in its stable form).
void low_degree_roots(const double* b, int n,
                      std::complex<double>* roots)
{
    if (n == 1) {
        roots[0] = -b[0];
        return;
    }
    const std::complex<double> disc =
        std::sqrt(std::complex<double>(b[1] * b[1] - 4.0 * b[0]));
    const std::complex<double> q =
        -0.5 * (b[1] + (b[1] >= 0.0 ? disc : -disc));
    if (std::abs(q) == 0.0) {
        roots[0] = roots[1] = 0.0;
    }
    else {
        roots[0] = q;
        roots[1] = b[0] / q;
    }
}

// Initial guesses: points on a circle around the roots' centroid with the
// Fujiwara bound as radius; an irrational-ish angular offset avoids
// starting symmetric with respect to the real axis.
void cold_start(const double* b, int n, std::complex<double>* roots)
{
    double radius = 0.0;
    for (int i = 0; i < n; ++i)
        radius =
            std::max(radius, std::pow(std::abs(b[i]), 1.0 / (n - i)));
    radius = std::max(2.0 * radius, 1e-12);
    const double center = -b[n - 1] / n;
    for (int k = 0; k < n; ++k) {
        const double angle = 2.0 * pi * k / n + 0.4;
        roots[k] =
            center + radius * std::complex<double>(std::cos(angle),
                                                   std::sin(angle));
    }
}

// Aberth-Ehrlich, Gauss-Seidel style (each update uses the freshest
// estimates of the other roots). A root is converged -- and frozen -- once
// |p(z)| is at the rounding level of evaluating p at z (backward error ~
// machine epsilon), or its step is negligible; waiting for every step to
// vanish instead never ends near clustered roots, where rounding keeps the
// steps above that level. Returns whether all converged.
bool aberth(const double* b, int n, std::complex<double>* roots,
            int max_iter)
{
    bool done[POLY_ROOTS_MAX_DEGREE];
    std::fill(done, done + n, false);
    for (int iter = 0; iter < max_iter; ++iter) {
        bool all_done = true;
        for (int k = 0; k < n; ++k) {
            if (done[k])
                continue;
            std::complex<double> p, dp;
            horner(b, n, roots[k], p, dp);
            if (std::abs(p) <=
                EPS8 * rounding_bound(b, n, std::abs(roots[k]))) {
                done[k] = true;
                continue;
            }
            all_done = false;
            const std::complex<double> ratio = p / dp;
            std::complex<double> s = 0.0;
            for (int j = 0; j < n; ++j)
                if (j != k)
                    s += 1.0 / (roots[k] - roots[j]);
            const std::complex<double> step = ratio / (1.0 - ratio * s);
            if (!std::isfinite(step.real()) ||
                !std::isfinite(step.imag()))
                continue;
            roots[k] -= step;
            if (std::abs(step) <= 1e-15 * (1.0 + std::abs(roots[k])))
                done[k] = true;
        }
        if (all_done)
            return true;
    }
    return false;
}

// The same iteration exploiting the real coefficients: a conjugation-
// symmetric set of estimates stays symmetric, so only the real ones (in
// real arithmetic) and one member of each complex pair are updated, the
// other mirrored. The estimates are first made exactly symmetric; false if
// they do not have that structure. Where the structure has to change along
// a warm start (the previous polynomial's roots), it is changed: a pair
// that reaches the real axis splits into two real estimates, and two real
// estimates that do not converge halfway join into a pair (if wrongly, it
// reaches the axis again and splits back); at most MAX_CHANGES times, then
// false.
class SymmetricAberth
{
public:
    SymmetricAberth(const double* b, int n, std::complex<double>* roots)
        : b_(b), n_(n), roots_(roots)
    {
    }

    bool run(int max_iter)
    {
        if (!make_symmetric())
            return false;
        std::fill(done_, done_ + n_, false);
        int changes = 0;
        for (int iter = 0; iter < max_iter; ++iter) {
            if (iter == max_iter / 2 && changes < MAX_CHANGES) {
                bool all = true;
                for (int k = 0; k < n_; ++k)
                    all = all && done_[k];
                if (!all && join())
                    ++changes;
            }
            bool all_done = true;
            for (int k = 0; k < n_; ++k) {
                if (done_[k] || kind_[k] == LOWER)
                    continue;
                if (kind_[k] == REAL) {
                    all_done = real_step(k) && all_done;
                    continue;
                }
                double half;
                const Pair r = pair_step(k, half);
                if (r == Pair::Converged)
                    continue;
                all_done = false;
                // a pair collapsing onto the real axis: two real roots
                if (r == Pair::Collapsed) {
                    if (changes++ >= MAX_CHANGES)
                        return false;
                    split(k, half);
                }
            }
            if (all_done)
                return true;
        }
        return false;
    }

private:
    static constexpr int MAX_CHANGES = 4;
    enum Kind
    {
        REAL,
        UPPER, // the member of a pair with Im z > 0
        LOWER
    };
    enum class Pair
    {
        Converged,
        Stepped,
        Collapsed
    };

    // Real estimates made exactly real, and each upper member paired with
    // the lower one closest to its conjugate, made exactly its conjugate;
    // false if some member has no partner.
    bool make_symmetric()
    {
        for (int k = 0; k < n_; ++k) {
            partner_[k] = -1;
            const bool real = std::abs(roots_[k].imag()) <=
                              1e-9 * (1.0 + std::abs(roots_[k].real()));
            kind_[k] =
                real ? REAL : (roots_[k].imag() > 0.0 ? UPPER : LOWER);
            if (real)
                roots_[k] = roots_[k].real();
        }
        // a pair that close to the axis has just become two equal real
        // estimates (a near-double root of the previous polynomial):
        // moved apart, as separate() does, or Aberth's correction would
        // stop both at once, wherever they are
        for (int k = 0; k < n_; ++k)
            for (int j = 0; j < k; ++j)
                if (kind_[k] == REAL && kind_[j] == REAL &&
                    roots_[k] == roots_[j])
                    roots_[k] +=
                        1e-7 * (1.0 + std::abs(roots_[k])) * (k + 1);
        for (int k = 0; k < n_; ++k) {
            if (kind_[k] != UPPER)
                continue;
            const std::complex<double> target = std::conj(roots_[k]);
            for (int j = 0; j < n_; ++j)
                if (kind_[j] == LOWER && partner_[j] < 0 &&
                    std::abs(roots_[j] - target) <=
                        1e-8 * (1.0 + std::abs(target))) {
                    partner_[k] = j;
                    partner_[j] = k;
                    roots_[j] = target;
                    break;
                }
            if (partner_[k] < 0)
                return false;
        }
        for (int k = 0; k < n_; ++k)
            if (kind_[k] == LOWER && partner_[k] < 0)
                return false;
        return true;
    }

    // A pair (upper member k) onto the real axis: two real estimates x +-
    // half.
    void split(int k, double half)
    {
        const int j = partner_[k];
        const double x = roots_[k].real();
        roots_[k] = x + half;
        roots_[j] = x - half;
        kind_[k] = kind_[j] = REAL;
        partner_[k] = partner_[j] = -1;
        done_[k] = done_[j] = false;
    }

    // The two closest unconverged real estimates into a pair; false if
    // there are none.
    bool join()
    {
        int bi = -1, bj = -1;
        double best = std::numeric_limits<double>::infinity();
        for (int i = 0; i < n_; ++i)
            for (int j = i + 1; j < n_; ++j)
                if (kind_[i] == REAL && kind_[j] == REAL &&
                    !(done_[i] && done_[j])) {
                    const double d =
                        std::abs(roots_[i].real() - roots_[j].real());
                    if (d < best) {
                        best = d;
                        bi = i;
                        bj = j;
                    }
                }
        if (bi < 0)
            return false;
        const double x = 0.5 * (roots_[bi].real() + roots_[bj].real());
        const double h =
            std::max(0.5 * best, 1e-8 * (1.0 + std::abs(x)));
        roots_[bi] = std::complex<double>(x, h);
        roots_[bj] = std::complex<double>(x, -h);
        kind_[bi] = UPPER;
        kind_[bj] = LOWER;
        partner_[bi] = bj;
        partner_[bj] = bi;
        done_[bi] = done_[bj] = false;
        return true;
    }

    // One step of real estimate k, in real arithmetic; true if it had
    // already converged.
    bool real_step(int k)
    {
        const double x = roots_[k].real();
        double p = b_[n_], dp = 0.0, bound = std::abs(b_[n_]);
        const double ax = std::abs(x);
        for (int i = n_ - 1; i >= 0; --i) {
            dp = dp * x + p;
            p = p * x + b_[i];
            bound = bound * ax + std::abs(b_[i]);
        }
        if (std::abs(p) <= EPS8 * bound) {
            done_[k] = true;
            return true;
        }
        // sum over the others: real, or a pair 2 Re 1/(x - z)
        double s = 0.0;
        for (int j = 0; j < n_; ++j) {
            if (j == k || kind_[j] == LOWER)
                continue;
            if (kind_[j] == REAL)
                s += 1.0 / (x - roots_[j].real());
            else
                s += 2.0 * (1.0 / (x - roots_[j])).real();
        }
        // an estimate equal to another: the correction is undefined (it
        // would come out as a zero step, taken for convergence)
        if (!std::isfinite(s))
            return false;
        const double ratio = p / dp;
        const double step = ratio / (1.0 - ratio * s);
        if (!std::isfinite(step))
            return false;
        roots_[k] = x - step;
        if (std::abs(step) <= 1e-15 * (1.0 + std::abs(x - step)))
            done_[k] = true;
        return false;
    }

    // One step of the pair whose upper member is k, its lower member
    // mirrored; for a pair that reaches the real axis, the half distance
    // of the two real estimates it is to split into.
    Pair pair_step(int k, double& half)
    {
        std::complex<double> p, dp;
        horner(b_, n_, roots_[k], p, dp);
        if (std::abs(p) <=
            EPS8 * rounding_bound(b_, n_, std::abs(roots_[k]))) {
            done_[k] = done_[partner_[k]] = true;
            return Pair::Converged;
        }
        std::complex<double> s = 0.0;
        for (int j = 0; j < n_; ++j)
            if (j != k)
                s += 1.0 / (roots_[k] - roots_[j]);
        const std::complex<double> ratio = p / dp;
        const std::complex<double> step = ratio / (1.0 - ratio * s);
        if (!std::isfinite(step.real()) || !std::isfinite(step.imag()))
            return Pair::Stepped;
        const double before = roots_[k].imag();
        roots_[k] -= step;
        if (roots_[k].imag() <= 0.0) {
            half = std::max(before,
                            1e-8 * (1.0 + std::abs(roots_[k].real())));
            return Pair::Collapsed;
        }
        roots_[partner_[k]] = std::conj(roots_[k]);
        if (std::abs(step) <= 1e-15 * (1.0 + std::abs(roots_[k])))
            done_[k] = done_[partner_[k]] = true;
        return Pair::Stepped;
    }

    const double* b_;
    int n_;
    std::complex<double>* roots_;
    Kind kind_[POLY_ROOTS_MAX_DEGREE];
    int partner_[POLY_ROOTS_MAX_DEGREE];
    bool done_[POLY_ROOTS_MAX_DEGREE];
};

// Coincident estimates (equal, or to rounding: the exact double root of a
// previous polynomial, split by rounding) moved apart: Aberth's correction
// 1 / (z_k - z_j) of two such would stop both, or move each by about
// their distance, a step negligible enough to take them for converged.
// Along the real axis, or also off it.
void separate(std::complex<double>* roots, int n, bool off_axis)
{
    for (int k = 0; k < n; ++k)
        for (int j = 0; j < k; ++j)
            if (std::abs(roots[k] - roots[j]) <=
                1e-12 * (1.0 + std::abs(roots[k]))) {
                if (off_axis)
                    roots[k] += std::complex<double>(
                        1e-7 * (1.0 + std::abs(roots[k])),
                        1e-7 * (k + 1));
                else
                    roots[k] +=
                        1e-7 * (1.0 + std::abs(roots[k])) * (k + 1);
            }
}

} // namespace

int poly_roots(const double* a, int degree, std::complex<double>* roots,
               double trim_tol, int n_initial)
{
    if (degree > POLY_ROOTS_MAX_DEGREE)
        throw std::invalid_argument("poly_roots: degree too large");

    double amax = 0.0;
    for (int i = 0; i <= degree; ++i)
        amax = std::max(amax, std::abs(a[i]));
    if (amax == 0.0)
        return 0;

    int n = degree;
    while (n > 0 && std::abs(a[n]) <= trim_tol * amax)
        --n;
    if (n == 0)
        return 0;

    double b[POLY_ROOTS_MAX_DEGREE + 1];
    for (int i = 0; i <= n; ++i)
        b[i] = a[i] / a[n];
    if (n <= 2) {
        low_degree_roots(b, n, roots);
        return n;
    }

    // Warm start from the caller's guesses (an exact double root among
    // them, say), symmetric first, then general; a cold start if neither
    // converges quickly.
    if (n_initial == n) {
        separate(roots, n, false);
        std::complex<double> guesses[POLY_ROOTS_MAX_DEGREE];
        std::copy(roots, roots + n, guesses);
        if (SymmetricAberth(b, n, roots).run(20))
            return n;
        std::copy(guesses, guesses + n, roots);
        separate(roots, n, true);
        if (aberth(b, n, roots, 60))
            return n;
    }
    cold_start(b, n, roots);
    aberth(b, n, roots, 500);
    return n;
}

} // namespace tres_serols
