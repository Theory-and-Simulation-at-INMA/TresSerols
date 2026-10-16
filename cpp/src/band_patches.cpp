#include "band_patches.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tres_serols
{

BandPatches::BandPatches(const BandGrid& bands, int num_threads)
    : bands_(bands),
      shape_(bands.shape()),
      mixed_(4 * static_cast<std::size_t>(bands.n_bands() *
                                          shape_.n_nodes()))
{
    const GridShape& s = shape_;
    const double h[3] = {s.spacing(0), s.spacing(1), s.spacing(2)};
    const Index nb = bands.n_bands();
#ifdef _OPENMP
    const int nthreads =
        num_threads > 0 ? num_threads : omp_get_max_threads();
#else
    (void)num_threads;
#endif
    // periodic central difference of gradient component `c` along `axis`
    auto dgrad = [&](Index b, Index i, Index j, Index k, int c,
                     int axis) {
        Index p[3] = {i, j, k}, m[3] = {i, j, k};
        p[axis] = s.wrap(p[axis] + 1, axis);
        m[axis] = s.wrap(m[axis] - 1, axis);
        return (bands.gradient(b, p[0], p[1], p[2], c) -
                bands.gradient(b, m[0], m[1], m[2], c)) /
               (2.0 * h[axis]);
    };
#ifdef _OPENMP
#pragma omp parallel for collapse(2) num_threads(nthreads)
#endif
    for (Index b = 0; b < nb; ++b)
        for (Index i = 0; i < s[0]; ++i)
            for (Index j = 0; j < s[1]; ++j)
                for (Index k = 0; k < s[2]; ++k) {
                    double* m = mixed_.data() +
                                4 * (b * s.n_nodes() + s.flat(i, j, k));
                    m[0] = 0.5 * (dgrad(b, i, j, k, 0, 1) +
                                  dgrad(b, i, j, k, 1, 0));
                    m[1] = 0.5 * (dgrad(b, i, j, k, 1, 2) +
                                  dgrad(b, i, j, k, 2, 1));
                    m[2] = 0.5 * (dgrad(b, i, j, k, 2, 0) +
                                  dgrad(b, i, j, k, 0, 2));
                }
    // third mixed partial: central difference of the symmetrized d2/dudv
#ifdef _OPENMP
#pragma omp parallel for collapse(2) num_threads(nthreads)
#endif
    for (Index b = 0; b < nb; ++b)
        for (Index i = 0; i < s[0]; ++i)
            for (Index j = 0; j < s[1]; ++j)
                for (Index k = 0; k < s[2]; ++k) {
                    double* m = mixed_.data() +
                                4 * (b * s.n_nodes() + s.flat(i, j, k));
                    const double up = mixed(b, s.flat(i, j, k + 1))[0];
                    const double down =
                        mixed(b, s.flat(i, j, k - 1))[0];
                    m[3] = (up - down) / (2.0 * h[2]);
                }
}

hermite::Coefficients BandPatches::patch(Index band, Index cube) const
{
    const GridShape& s = shape_;
    const auto [i0, j0, k0] = s.unflat(cube);
    const double hu = s.spacing(0), hv = s.spacing(1),
                 hw = s.spacing(2);
    hermite::CornerData data;
    int row = 0;
    for (const auto& c : hermite::CORNERS) {
        const Index i = s.wrap(i0 + c[0], 0), j = s.wrap(j0 + c[1], 1),
                    k = s.wrap(k0 + c[2], 2);
        const double* m = mixed(band, s.flat(i, j, k));
        // derivatives with respect to u scaled to cube-local ones (x h_a)
        data[row++] = bands_.value(band, i, j, k);
        data[row++] = bands_.gradient(band, i, j, k, 0) * hu;
        data[row++] = bands_.gradient(band, i, j, k, 1) * hv;
        data[row++] = bands_.gradient(band, i, j, k, 2) * hw;
        data[row++] = m[0] * (hu * hv);
        data[row++] = m[1] * (hv * hw);
        data[row++] = m[2] * (hw * hu);
        data[row++] = m[3] * (hu * hv * hw);
    }
    return hermite::coefficients(data);
}

} // namespace tres_serols
