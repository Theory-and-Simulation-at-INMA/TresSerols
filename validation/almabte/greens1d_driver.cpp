// almaBTE's Green1d_factory on a line through a crystal's zone, for
// validation/almabte_line_crosscheck.py.
// Usage: greens1d_driver POSCAR FORCE_CONSTANTS na nb nc q0_1 q0_2 q0_3
//        G_1 G_2 G_3 nq ncells omega...
// (q0 in reduced coordinates; G integer, in the reciprocal basis; na nb nc
// the FORCE_CONSTANTS' diagonal supercell). Prints, per omega [rad/ps], the
// diagonal of G (ndof * ncells entries, re im) and then the diagonal of the
// block (cell 0, cell ncells - 1) if ncells > 1.
//
// Build it with the compile and link lines of almaBTE's own green1d_test
// (build/test/CMakeFiles/green1d_test.dir/{flags.make,link.txt}), without
// gtest.
#include <boost/mpi.hpp>
#include <dynamical_matrix.hpp>
#include <green1d.hpp>
#include <symmetry.hpp>
#include <vasp_io.hpp>

#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv)
{
    boost::mpi::environment env;
    if (argc < 15) {
        std::fprintf(stderr, "usage: see the source\n");
        return 1;
    }
    auto poscar = alma::load_POSCAR(argv[1]);
    auto syms = alma::Symmetry_operations(*poscar);
    auto fcs = alma::load_FORCE_CONSTANTS(
        argv[2], *poscar, std::atoi(argv[3]), std::atoi(argv[4]),
        std::atoi(argv[5]));
    Eigen::Vector3d q0r(std::atof(argv[6]), std::atof(argv[7]),
                        std::atof(argv[8]));
    Eigen::VectorXd q0 = poscar->rlattvec * q0r;
    Eigen::VectorXi normal(3);
    normal << std::atoi(argv[9]), std::atoi(argv[10]),
        std::atoi(argv[11]);
    const std::size_t nq = std::atoi(argv[12]),
                      ncells = std::atoi(argv[13]);
    auto builder = alma::Dynamical_matrix_builder(*poscar, syms, *fcs);
    auto gff = alma::Green1d_factory(*poscar, q0, normal, nq, builder);
    for (int k = 14; k < argc; ++k) {
        const double omega = std::atof(argv[k]);
        const Eigen::MatrixXcd G = gff.build(omega, ncells);
        const auto n = static_cast<Eigen::Index>(gff.ndof);
        std::printf("%.10g", omega);
        for (Eigen::Index i = 0; i < G.rows(); ++i)
            std::printf(" %.12e %.12e", G(i, i).real(), G(i, i).imag());
        if (ncells > 1) {
            const auto last = n * static_cast<Eigen::Index>(ncells - 1);
            for (Eigen::Index i = 0; i < n; ++i)
                std::printf(" %.12e %.12e", G(i, last + i).real(),
                            G(i, last + i).imag());
        }
        std::printf("\n");
    }
    return 0;
}
