#include "poly_roots.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tres_serols
{

namespace
{

using C = std::complex<double>;

// p(z) and p'(z) for a monic-normalized real polynomial b[0..n], by Horner.
void horner(const double* b, int n, C z, C& p, C& dp)
{
    p = b[n];
    dp = 0.0;
    for (int i = n - 1; i >= 0; --i) {
        dp = dp * z + p;
        p = p * z + b[i];
    }
}

} // namespace

int poly_roots(const double* a, int degree, C* roots, double trim_tol,
               int n_initial)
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

    if (n == 1) {
        roots[0] = -b[0];
        return 1;
    }
    if (n == 2) {
        // Numerically stable quadratic formula.
        const C disc = std::sqrt(C(b[1] * b[1] - 4.0 * b[0]));
        const C q = -0.5 * (b[1] + (b[1] >= 0.0 ? disc : -disc));
        if (std::abs(q) == 0.0) {
            roots[0] = roots[1] = 0.0;
        }
        else {
            roots[0] = q;
            roots[1] = b[0] / q;
        }
        return 2;
    }

    // Initial guesses: points on a circle around the roots' centroid with
    // the Fujiwara bound as radius; an irrational-ish angular offset avoids
    // starting symmetric with respect to the real axis.
    auto cold_start = [&]() {
        double radius = 0.0;
        for (int i = 0; i < n; ++i)
            radius = std::max(radius,
                              std::pow(std::abs(b[i]), 1.0 / (n - i)));
        radius = std::max(2.0 * radius, 1e-12);
        const double centre = -b[n - 1] / n;
        for (int k = 0; k < n; ++k) {
            const double angle = 2.0 * M_PI * k / n + 0.4;
            roots[k] =
                centre + radius * C(std::cos(angle), std::sin(angle));
        }
    };

    // Aberth-Ehrlich, Gauss-Seidel style (each update uses the freshest
    // estimates of the other roots). A root is converged -- and frozen --
    // once |p(z)| is at the rounding level of evaluating p at z (backward
    // error ~ machine epsilon), or its step is negligible; waiting for every
    // step to vanish instead never ends near clustered roots, where rounding
    // keeps the steps above that level. Returns whether all converged.
    bool done[POLY_ROOTS_MAX_DEGREE];
    auto iterate = [&](int max_iter) {
        std::fill(done, done + n, false);
        for (int iter = 0; iter < max_iter; ++iter) {
            bool all_done = true;
            for (int k = 0; k < n; ++k) {
                if (done[k])
                    continue;
                C p, dp;
                horner(b, n, roots[k], p, dp);
                const double az = std::abs(roots[k]);
                double bound = std::abs(b[n]);
                for (int i = n - 1; i >= 0; --i)
                    bound = bound * az + std::abs(b[i]);
                if (std::abs(p) <=
                    8.0 * std::numeric_limits<double>::epsilon() *
                        bound) {
                    done[k] = true;
                    continue;
                }
                all_done = false;
                const C ratio = p / dp;
                C s = 0.0;
                for (int j = 0; j < n; ++j)
                    if (j != k)
                        s += 1.0 / (roots[k] - roots[j]);
                const C step = ratio / (1.0 - ratio * s);
                if (!std::isfinite(step.real()) ||
                    !std::isfinite(step.imag()))
                    continue;
                roots[k] -= step;
                if (std::abs(step) <=
                    1e-15 * (1.0 + std::abs(roots[k])))
                    done[k] = true;
            }
            if (all_done)
                return true;
        }
        return false;
    };

    // The same iteration exploiting the real coefficients: a conjugation-
    // symmetric set of estimates stays symmetric, so only the real ones
    // (in real arithmetic) and one member of each complex pair are
    // updated, the other mirrored. The estimates are first made exactly
    // symmetric; false if they do not have that structure. Where the
    // structure has to change along a warm start (the previous polynomial's
    // roots), it is changed: a pair that reaches the real axis splits into
    // two real estimates, and two real estimates that do not converge
    // halfway join into a pair (if wrongly, it reaches the axis again and
    // splits back); at most MAX_CHANGES times, then false.
    constexpr int MAX_CHANGES = 4;
    auto iterate_symmetric = [&](int max_iter) {
        // kind: 0 real, 1 upper member of a pair, 2 lower member
        int kind[POLY_ROOTS_MAX_DEGREE], partner[POLY_ROOTS_MAX_DEGREE];
        for (int k = 0; k < n; ++k) {
            partner[k] = -1;
            const bool real = std::abs(roots[k].imag()) <=
                              1e-9 * (1.0 + std::abs(roots[k].real()));
            kind[k] = real ? 0 : (roots[k].imag() > 0.0 ? 1 : 2);
            if (real)
                roots[k] = roots[k].real();
        }
        for (int k = 0; k < n; ++k) {
            if (kind[k] != 1)
                continue;
            const C target = std::conj(roots[k]);
            for (int j = 0; j < n; ++j)
                if (kind[j] == 2 && partner[j] < 0 &&
                    std::abs(roots[j] - target) <=
                        1e-8 * (1.0 + std::abs(target))) {
                    partner[k] = j;
                    partner[j] = k;
                    roots[j] = target;
                    break;
                }
            if (partner[k] < 0)
                return false;
        }
        for (int k = 0; k < n; ++k)
            if (kind[k] == 2 && partner[k] < 0)
                return false;

        std::fill(done, done + n, false);
        const double eps8 =
            8.0 * std::numeric_limits<double>::epsilon();
        int changes = 0;
        // a pair (upper member k) onto the real axis: two real estimates
        // x +- half
        auto split = [&](int k, double half) {
            const int j = partner[k];
            const double x = roots[k].real();
            roots[k] = x + half;
            roots[j] = x - half;
            kind[k] = kind[j] = 0;
            partner[k] = partner[j] = -1;
            done[k] = done[j] = false;
        };
        // the two closest unconverged real estimates into a pair
        auto join = [&]() {
            int bi = -1, bj = -1;
            double best = std::numeric_limits<double>::infinity();
            for (int i = 0; i < n; ++i)
                for (int j = i + 1; j < n; ++j)
                    if (kind[i] == 0 && kind[j] == 0 &&
                        !(done[i] && done[j])) {
                        const double d =
                            std::abs(roots[i].real() - roots[j].real());
                        if (d < best) {
                            best = d;
                            bi = i;
                            bj = j;
                        }
                    }
            if (bi < 0)
                return false;
            const double x =
                0.5 * (roots[bi].real() + roots[bj].real());
            const double h =
                std::max(0.5 * best, 1e-8 * (1.0 + std::abs(x)));
            roots[bi] = C(x, h);
            roots[bj] = C(x, -h);
            kind[bi] = 1;
            kind[bj] = 2;
            partner[bi] = bj;
            partner[bj] = bi;
            done[bi] = done[bj] = false;
            return true;
        };
        for (int iter = 0; iter < max_iter; ++iter) {
            if (iter == max_iter / 2 && changes < MAX_CHANGES) {
                bool all = true;
                for (int k = 0; k < n; ++k)
                    all = all && done[k];
                if (!all && join())
                    ++changes;
            }
            bool all_done = true;
            for (int k = 0; k < n; ++k) {
                if (done[k] || kind[k] == 2)
                    continue;
                if (kind[k] == 0) {
                    const double x = roots[k].real();
                    double p = b[n], dp = 0.0, bound = std::abs(b[n]);
                    const double ax = std::abs(x);
                    for (int i = n - 1; i >= 0; --i) {
                        dp = dp * x + p;
                        p = p * x + b[i];
                        bound = bound * ax + std::abs(b[i]);
                    }
                    if (std::abs(p) <= eps8 * bound) {
                        done[k] = true;
                        continue;
                    }
                    all_done = false;
                    // sum over the others: real, or a pair 2 Re 1/(x - z)
                    double s = 0.0;
                    for (int j = 0; j < n; ++j) {
                        if (j == k || kind[j] == 2)
                            continue;
                        if (kind[j] == 0)
                            s += 1.0 / (x - roots[j].real());
                        else
                            s += 2.0 * (1.0 / (x - roots[j])).real();
                    }
                    const double ratio = p / dp;
                    const double step = ratio / (1.0 - ratio * s);
                    if (!std::isfinite(step))
                        continue;
                    roots[k] = x - step;
                    if (std::abs(step) <=
                        1e-15 * (1.0 + std::abs(x - step)))
                        done[k] = true;
                }
                else {
                    C p, dp;
                    horner(b, n, roots[k], p, dp);
                    const double az = std::abs(roots[k]);
                    double bound = std::abs(b[n]);
                    for (int i = n - 1; i >= 0; --i)
                        bound = bound * az + std::abs(b[i]);
                    if (std::abs(p) <= eps8 * bound) {
                        done[k] = done[partner[k]] = true;
                        continue;
                    }
                    all_done = false;
                    C s = 0.0;
                    for (int j = 0; j < n; ++j)
                        if (j != k)
                            s += 1.0 / (roots[k] - roots[j]);
                    const C ratio = p / dp;
                    const C step = ratio / (1.0 - ratio * s);
                    if (!std::isfinite(step.real()) ||
                        !std::isfinite(step.imag()))
                        continue;
                    const double before = roots[k].imag();
                    roots[k] -= step;
                    // a pair collapsing onto the real axis: two real roots
                    if (roots[k].imag() <= 0.0) {
                        if (changes++ >= MAX_CHANGES)
                            return false;
                        split(k,
                              std::max(
                                  before,
                                  1e-8 * (1.0 +
                                          std::abs(roots[k].real()))));
                        all_done = false;
                        continue;
                    }
                    roots[partner[k]] = std::conj(roots[k]);
                    if (std::abs(step) <=
                        1e-15 * (1.0 + std::abs(roots[k])))
                        done[k] = done[partner[k]] = true;
                }
            }
            if (all_done)
                return true;
        }
        return false;
    };

    // Warm start from the caller's guesses (an exact double root among
    // them, say): Aberth needs distinct starting points (the correction
    // 1 / (z_k - z_j) of two equal ones would stop both), so exact
    // coincidences are separated first, along the real axis for the
    // symmetric iteration, then also off it for the general one; fall back
    // to a cold start if neither converges quickly.
    // Guesses for another effective degree (the nearby polynomial's
    // leading coefficients trimmed where this one's are not, or the other
    // way round) are adapted rather than dropped: the roots that went to
    // infinity are the largest ones, so the n smallest guesses are kept,
    // or the missing ones added -- centred so that the sum of all the
    // guesses is the roots' sum, -b[n-1] (one missing root lands on it),
    // and spread on a conjugation-symmetric circle of the Fujiwara radius.
    if (n_initial > 0 && n_initial != n &&
        n_initial <= POLY_ROOTS_MAX_DEGREE) {
        if (n_initial > n) {
            int order[POLY_ROOTS_MAX_DEGREE];
            for (int k = 0; k < n_initial; ++k)
                order[k] = k;
            std::stable_sort(
                order, order + n_initial, [&](int i, int j) {
                    return std::abs(roots[i]) < std::abs(roots[j]);
                });
            std::sort(order, order + n);
            for (int k = 0; k < n; ++k)
                roots[k] = roots[order[k]];
        }
        else {
            const int m = n - n_initial;
            C sum = 0.0;
            for (int k = 0; k < n_initial; ++k)
                sum += roots[k];
            const double centre = (-b[n - 1] - sum.real()) / m;
            double radius = 0.0;
            for (int i = 0; i < n; ++i)
                radius = std::max(
                    radius, std::pow(std::abs(b[i]), 1.0 / (n - i)));
            int k = n_initial;
            if (m % 2 == 1)
                roots[k++] = centre;
            for (int j = 0; j < m / 2; ++j) {
                const double angle = M_PI * (j + 0.5) / (m / 2 + 1);
                const C z = centre + radius * C(std::cos(angle),
                                                std::sin(angle));
                roots[k++] = z;
                roots[k++] = std::conj(z);
            }
        }
        n_initial = n;
    }
    if (n_initial == n) {
        for (int k = 0; k < n; ++k)
            for (int j = 0; j < k; ++j)
                if (roots[k] == roots[j])
                    roots[k] +=
                        1e-7 * (1.0 + std::abs(roots[k])) * (k + 1);
        C guesses[POLY_ROOTS_MAX_DEGREE];
        std::copy(roots, roots + n, guesses);
        if (iterate_symmetric(20))
            return n;
        std::copy(guesses, guesses + n, roots);
        for (int k = 0; k < n; ++k)
            for (int j = 0; j < k; ++j)
                if (roots[k] == roots[j])
                    roots[k] += C(1e-7 * (1.0 + std::abs(roots[k])),
                                  1e-7 * (k + 1));
        if (iterate(60))
            return n;
    }
    cold_start();
    iterate(500);
    return n;
}

} // namespace tres_serols
