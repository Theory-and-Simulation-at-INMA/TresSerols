# Third-party C/C++ dependencies, fetched at pinned versions (tarball + SHA256)
# into the build directory. Nothing is read from or written to the system.
include(FetchContent)

# --- Eigen (header-only linear algebra) ------------------------------------
FetchContent_Declare(
    eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz
    URL_HASH SHA256=e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR do-not-configure # headers only: skip Eigen's own CMake
)
FetchContent_MakeAvailable(eigen)
add_library(tres_serols_eigen INTERFACE)
target_include_directories(tres_serols_eigen SYSTEM INTERFACE
    $<BUILD_INTERFACE:${eigen_SOURCE_DIR}>)
target_compile_definitions(tres_serols_eigen INTERFACE EIGEN_MPL2_ONLY)

# --- fmt (string formatting, as C++20 std::format / C++23 std::print) --------
set(FMT_INSTALL OFF CACHE BOOL "" FORCE)
set(FMT_TEST OFF CACHE BOOL "" FORCE)
set(FMT_DOC OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    fmt
    URL https://github.com/fmtlib/fmt/archive/refs/tags/12.2.0.tar.gz
    URL_HASH SHA256=8b852bb5aa6e7d8564f9e81394055395dd1d1936d38dfd3a17792a02bebd7af0
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
# static, linked into libtres_serols (whatever BUILD_SHARED_LIBS says)
set(_tsrls_shared ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)
FetchContent_MakeAvailable(fmt)
set(BUILD_SHARED_LIBS ${_tsrls_shared})
set_target_properties(fmt PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- spglib (C library for crystal symmetry) --------------------------------
set(SPGLIB_WITH_Python OFF CACHE BOOL "" FORCE)
set(SPGLIB_WITH_Fortran OFF CACHE BOOL "" FORCE)
set(SPGLIB_WITH_TESTS OFF CACHE BOOL "" FORCE)
set(SPGLIB_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(SPGLIB_INSTALL OFF CACHE BOOL "" FORCE)
set(SPGLIB_WARNINGS OFF CACHE BOOL "" FORCE)
set(SPGLIB_INFO OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    spglib
    URL https://github.com/spglib/spglib/archive/refs/tags/v2.7.0.tar.gz
    URL_HASH SHA256=b22fc9abae9716c574fbc6d55cfc53ed654a714fccc5657a26ff5d18114bd8bd
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(spglib)
# static, but linked into a shared library and the Python module
set_target_properties(Spglib_symspg PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- OpenBLAS (BLAS/LAPACK behind Eigen) ------------------------------------
# Built as an isolated external project (its own options and test suite stay
# out of this build), from source without a Fortran compiler (LAPACK from its
# C translation), static and position independent, SINGLE-THREADED and
# WITH LOCKING (docs/guide/parallelization.md): the library parallelizes
# over cubes with OpenMP, and a multithreaded BLAS chooses its summation
# order by the context of its first call, which made results depend on what
# ran first in a process (the quadrature amplifies rounding-level
# differences to ~1e-7); and Eigen calls BLAS and LAPACK also from inside
# the library's parallel loops, which a single-threaded OpenBLAS survives
# only with USE_LOCKING (without it, its shared work buffers race: "BLAS :
# Bad memory unallocation!", or wrong results).
if(TRES_SEROLS_WITH_OPENBLAS)
    include(ExternalProject)
    set(_ob_prefix ${CMAKE_BINARY_DIR}/_deps/openblas-install)
    set(_ob_lib ${_ob_prefix}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}openblas${CMAKE_STATIC_LIBRARY_SUFFIX})
    ExternalProject_Add(openblas_external
        URL https://github.com/OpenMathLib/OpenBLAS/releases/download/v0.3.34/OpenBLAS-0.3.34.tar.gz
        URL_HASH SHA256=cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        PREFIX ${CMAKE_BINARY_DIR}/_deps/openblas
        INSTALL_DIR ${_ob_prefix}
        CMAKE_ARGS
            -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
            -DCMAKE_INSTALL_LIBDIR=lib
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
            -DCMAKE_POSITION_INDEPENDENT_CODE=ON
            -DBUILD_SHARED_LIBS=OFF
            -DBUILD_STATIC_LIBS=ON
            -DC_LAPACK=ON
            -DNOFORTRAN=ON
            -DUSE_OPENMP=OFF
            -DUSE_THREAD=OFF
            -DUSE_LOCKING=ON
            -DBUILD_TESTING=OFF
            -DBUILD_BENCHMARKS=OFF
            -DDYNAMIC_ARCH=${TRES_SEROLS_OPENBLAS_DYNAMIC_ARCH}
        BUILD_BYPRODUCTS ${_ob_lib}
    )
    file(MAKE_DIRECTORY ${_ob_prefix}/include/openblas)
    add_library(tres_serols_openblas STATIC IMPORTED GLOBAL)
    set_target_properties(tres_serols_openblas PROPERTIES
        IMPORTED_LOCATION ${_ob_lib}
        INTERFACE_INCLUDE_DIRECTORIES ${_ob_prefix}/include/openblas
    )
    add_dependencies(tres_serols_openblas openblas_external)
    find_package(Threads REQUIRED)
    target_link_libraries(tres_serols_openblas INTERFACE Threads::Threads m)
    set(TRES_SEROLS_OPENBLAS_TARGET tres_serols_openblas)
endif()

# --- GoogleTest (C++ unit tests) --------------------------------------------
if(TRES_SEROLS_BUILD_TESTS)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)
    set(BUILD_GMOCK OFF CACHE BOOL "" FORCE)
    FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.tar.gz
        URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(googletest)
endif()
