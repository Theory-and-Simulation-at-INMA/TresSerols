# libtres_serols: the C++ core (and its C API), independent of Python.
add_library(tres_serols
    src/acoustic_2d.cpp
    src/band_patches.cpp
    src/bands.cpp
    src/bands_1d.cpp
    src/bands_2d.cpp
    src/bernstein_bridge.cpp
    src/block_patches.cpp
    src/block3_quadrature.cpp
    src/blocks.cpp
    src/c_api.cpp
    src/degeneracy.cpp
    src/cardano.cpp
    src/gamma.cpp
    src/gamma_quadrature.cpp
    src/gauge.cpp
    src/grid.cpp
    src/hermite.cpp
    src/pair_quadrature.cpp
    src/pairs_2d.cpp
    src/phonons.cpp
    src/phonons_1d.cpp
    src/phonons_2d.cpp
    src/polar_gamma.cpp
    src/poly_roots.cpp
    src/projected.cpp
    src/quadrature.cpp
    src/sectors_2d.cpp
    src/subperiodic.cpp
    src/three_phonon.cpp
    src/three_phonon_2d.cpp
)
add_library(tres_serols::tres_serols ALIAS tres_serols)
set_target_properties(tres_serols PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)
target_include_directories(tres_serols
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
# no fused multiply-adds: results round the same on every machine
target_compile_options(tres_serols PRIVATE -O3 -ffp-contract=off)
if(TRES_SEROLS_NATIVE)
    # public: Eigen's vectorization and alignment appear in our headers, so
    # every translation unit that includes them must use the same target
    target_compile_options(tres_serols PUBLIC -march=native)
endif()
# the quadratures and their root finders: complex multiply and divide
# inline (range-reduced division, no NaN recovery) instead of libgcc calls
set_source_files_properties(
    src/pair_quadrature.cpp src/block3_quadrature.cpp src/quadrature.cpp
    src/gamma_quadrature.cpp src/polar_gamma.cpp src/poly_roots.cpp
    src/cardano.cpp
    PROPERTIES COMPILE_OPTIONS -fcx-fortran-rules)
target_compile_definitions(tres_serols PRIVATE
    TRES_SEROLS_VERSION="${TRES_SEROLS_VERSION_FULL}")
# Eigen appears in the public C++ headers (results are Eigen arrays). The
# build-tree-only (BUILD_INTERFACE) dependencies are not part of the
# installed package: the installed shared library carries OpenBLAS, fmt and
# the OpenMP runtime inside it, and its C++ users provide Eigen.
target_link_libraries(tres_serols PUBLIC $<BUILD_INTERFACE:tres_serols_eigen>)
target_link_libraries(tres_serols PRIVATE fmt::fmt)
# in the sources and internal headers only, not in the public headers
target_link_libraries(tres_serols PRIVATE
    $<BUILD_INTERFACE:tres_serols_boost_math>)
if(TRES_SEROLS_WITH_OPENBLAS)
    # public: every translation unit that sees Eigen through our headers must
    # be compiled with the same backend settings (one definition rule)
    target_link_libraries(tres_serols PUBLIC
        $<BUILD_INTERFACE:${TRES_SEROLS_OPENBLAS_TARGET}>)
    target_compile_definitions(tres_serols PUBLIC EIGEN_USE_BLAS EIGEN_USE_LAPACKE)
endif()
target_link_libraries(tres_serols PRIVATE OpenMP::OpenMP_CXX)
target_link_libraries(tres_serols PUBLIC
    $<BUILD_INTERFACE:OpenMP::OpenMP_CXX>)

if(TRES_SEROLS_BUILD_PYTHON)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_core python/bindings.cpp)
    target_include_directories(_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(_core PRIVATE tres_serols tres_serols_eigen
        tres_serols_boost_math fmt::fmt)
    target_compile_options(_core PRIVATE -O3 -ffp-contract=off)
    install(TARGETS _core DESTINATION tres_serols)
endif()
