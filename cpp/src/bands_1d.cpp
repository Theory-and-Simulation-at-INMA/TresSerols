#include "tres_serols/bands_1d.hpp"

#include "segment_1d.hpp"
#include "tres_serols/errors.hpp"

#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tres_serols
{

BandGrid1D::BandGrid1D(StridedView<const double, 2> values,
                       StridedView<const double, 2> gradients)
    : values_(values), gradients_(gradients)
{
    if (gradients.shape(0) != values.shape(0) ||
        gradients.shape(1) != values.shape(1))
        throw InvalidInput(
            "gradients must have the shape of values, (n_bands, N)");
    if (values.shape(0) < 1)
        throw InvalidInput("there must be at least one band");
    if (values.shape(1) < 2)
        throw InvalidInput("the grid must have at least 2 nodes");
    for (Index b = 0; b < values.shape(0); ++b)
        for (Index i = 0; i < values.shape(1); ++i)
            if (!std::isfinite(values(b, i)) ||
                !std::isfinite(gradients(b, i)))
                throw InvalidInput(
                    "the values and gradients must be finite");
}

namespace
{

// N, g and (with want_re_g) Re G of every band at every energy, unscaled
// (one state per band over the zone).
void scan(const BandGrid1D& bands, const Eigen::VectorXd& energies,
          const SpectraOptions& options, const BandSegmentMask* mask,
          bool want_re_g, BandArray& N, BandArray& dos, BandArray& re_g)
{
    const Index n_bands = bands.n_bands(), n = bands.n_nodes(),
                n_e = energies.size();
    if (mask && (mask->shape(0) != n_bands || mask->shape(1) != n))
        throw InvalidInput("the mask must have shape (n_bands, N)");
    N = BandArray::Zero(n_bands, n_e);
    dos = BandArray::Zero(n_bands, n_e);
    re_g = BandArray::Zero(n_bands, n_e);
    const double h = 1.0 / double(n);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(options.num_threads > 0 ? options.num_threads          \
                                        : omp_get_max_threads())
#endif
    for (Index b = 0; b < n_bands; ++b)
        for (Index i = 0; i < n; ++i) {
            if (mask && !(*mask)(b, i))
                continue;
            const Index j = (i + 1) % n;
            double A[4];
            // derivatives with respect to x = (u - u_i) / h
            segment_1d::hermite(bands.value(b, i), bands.value(b, j),
                                h * bands.gradient(b, i),
                                h * bands.gradient(b, j), A);
            cubic_line::FarLine far(A, 0.0, 1.0);
            for (Index w = 0; w < n_e; ++w) {
                double sn, sg, sr;
                segment_1d::integrals(A, energies[w], want_re_g, far,
                                      sn, sg, sr);
                // du = h dx; delta(W - A) du = h dx / |dA/dx|
                N(b, w) += h * sn;
                dos(b, w) += h * sg;
                re_g(b, w) += h * sr;
            }
        }
}

void check_options(const SpectraOptions& options)
{
    if (!(options.volume_prefactor > 0.0) ||
        !(options.degeneracy > 0.0))
        throw InvalidInput(
            "volume_prefactor and degeneracy must be positive");
}

} // namespace

BandDos band_dos(const BandGrid1D& bands,
                 const Eigen::Ref<const Eigen::VectorXd>& energies,
                 const SpectraOptions& options,
                 const BandSegmentMask* mask)
{
    check_options(options);
    BandDos out;
    out.energies = energies;
    BandArray re_g;
    scan(bands, out.energies, options, mask, false, out.N, out.dos,
         re_g);
    const double scale = options.volume_prefactor * options.degeneracy;
    out.N *= scale;
    out.dos *= scale;
    return out;
}

BandGreens band_greens(
    const BandGrid1D& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options, const BandSegmentMask* mask)
{
    check_options(options);
    BandGreens out;
    out.energies = energies;
    BandArray N, dos;
    scan(bands, out.energies, options, mask, true, N, dos, out.re_g);
    const double scale = options.volume_prefactor * options.degeneracy;
    out.re_g *= scale;
    out.im_g = -M_PI * scale * dos;
    return out;
}

BandVelocityDos band_velocity_dos(
    const BandGrid1D& bands,
    const Eigen::Ref<const Eigen::VectorXd>& energies,
    const SpectraOptions& options, const BandSegmentMask* mask)
{
    check_options(options);
    const Index n_bands = bands.n_bands(), n = bands.n_nodes(),
                n_e = energies.size();
    if (mask && (mask->shape(0) != n_bands || mask->shape(1) != n))
        throw InvalidInput("the mask must have shape (n_bands, N)");
    BandArray t = BandArray::Zero(n_bands, n_e);
    BandArray dos = BandArray::Zero(n_bands, n_e);
    const double h = 1.0 / double(n);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic)                             \
    num_threads(options.num_threads > 0 ? options.num_threads          \
                                        : omp_get_max_threads())
#endif
    for (Index b = 0; b < n_bands; ++b)
        for (Index i = 0; i < n; ++i) {
            if (mask && !(*mask)(b, i))
                continue;
            const Index j = (i + 1) % n;
            double A[4];
            segment_1d::hermite(bands.value(b, i), bands.value(b, j),
                                h * bands.gradient(b, i),
                                h * bands.gradient(b, j), A);
            const double lo = std::min(bands.value(b, i),
                                       bands.value(b, j)),
                         hi = std::max(bands.value(b, i),
                                       bands.value(b, j));
            // the segment's range: its end values and interior extrema
            double r_lo = lo, r_hi = hi;
            {
                std::complex<double> z[3];
                const double dA[4] = {A[1], 2.0 * A[2], 3.0 * A[3],
                                      0.0};
                const int nz = segment_1d::roots(dA, 0.0, z);
                for (int k = 0; k < nz; ++k)
                    if (std::abs(z[k].imag()) < 1e-12 &&
                        z[k].real() > 0.0 && z[k].real() < 1.0) {
                        const double x = z[k].real();
                        const double v =
                            A[0] + x * (A[1] + x * (A[2] + x * A[3]));
                        r_lo = std::min(r_lo, v);
                        r_hi = std::max(r_hi, v);
                    }
            }
            for (Index w = 0; w < n_e; ++w) {
                const double W = energies[w];
                if (W < r_lo || W > r_hi)
                    continue;
                std::complex<double> z[3];
                const int nz = segment_1d::roots(A, W, z);
                double x[3];
                const int nx = segment_1d::crossings(z, nz, x);
                for (int r = 0; r < nx; ++r) {
                    // dA/dx at the crossing; du = h dx, dE/du = A'/h, so
                    // (dE/du)^2 delta(W - E) du = |A'| / h and
                    // delta(W - E) du = h / |A'|
                    const double d = std::abs(
                        A[1] + x[r] * (2.0 * A[2] + 3.0 * A[3] * x[r]));
                    if (!(d > 0.0))
                        continue;
                    t(b, w) += d / h;
                    dos(b, w) += h / d;
                }
            }
        }
    const double scale = options.volume_prefactor * options.degeneracy;
    BandVelocityDos out;
    out.energies = energies;
    out.tensor.push_back(scale * t);
    out.dos = scale * dos;
    return out;
}

} // namespace tres_serols
