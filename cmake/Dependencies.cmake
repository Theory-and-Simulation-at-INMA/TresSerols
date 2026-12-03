# Third-party C/C++ dependencies, fetched at pinned versions (tarball + SHA256)
# into the build directory. Nothing is read from or written to the system,
# except the archives in TRES_SEROLS_DOWNLOAD_DIR when it is set.
include(FetchContent)

# Where the archives are kept: an archive already there with the right
# SHA256 is not downloaded again (offline builds, a CI cache). Empty: in
# the build directory. The environment variable of the same name is the
# default (it reaches builds started by pip or uv too).
set(TRES_SEROLS_DOWNLOAD_DIR "$ENV{TRES_SEROLS_DOWNLOAD_DIR}" CACHE PATH
    "Directory for the dependencies' archives (empty: the build directory)")
set(_tsrls_download)
if(TRES_SEROLS_DOWNLOAD_DIR)
    set(_tsrls_download DOWNLOAD_DIR ${TRES_SEROLS_DOWNLOAD_DIR})
endif()

# --- Eigen (header-only linear algebra) ------------------------------------
FetchContent_Declare(
    eigen
    URL https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz
    URL_HASH SHA256=e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec
    DOWNLOAD_NAME eigen-5.0.1.tar.gz
    ${_tsrls_download}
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
    DOWNLOAD_NAME fmt-12.2.0.tar.gz
    ${_tsrls_download}
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
# static, linked into libtres_serols (whatever BUILD_SHARED_LIBS says)
set(_tsrls_shared ${BUILD_SHARED_LIBS})
set(BUILD_SHARED_LIBS OFF)
FetchContent_MakeAvailable(fmt)
set(BUILD_SHARED_LIBS ${_tsrls_shared})
set_target_properties(fmt PROPERTIES POSITION_INDEPENDENT_CODE ON)

# --- Boost.Math (header-only; its mathematical constants) -------------------
# Standalone: without the rest of Boost, which need not be installed.
FetchContent_Declare(
    boost_math
    URL https://github.com/boostorg/math/archive/refs/tags/boost-1.90.0.tar.gz
    URL_HASH SHA256=7d043e9ef0ac4b2242debc55a6fcd63fdcee1f09e8b695d19a73fbc23506356d
    DOWNLOAD_NAME boost-math-1.90.0.tar.gz
    ${_tsrls_download}
    DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    SOURCE_SUBDIR do-not-configure # headers only: skip its own CMake
)
FetchContent_MakeAvailable(boost_math)
add_library(tres_serols_boost_math INTERFACE)
target_include_directories(tres_serols_boost_math SYSTEM INTERFACE
    $<BUILD_INTERFACE:${boost_math_SOURCE_DIR}/include>)
target_compile_definitions(tres_serols_boost_math INTERFACE
    BOOST_MATH_STANDALONE)

# --- OpenBLAS (BLAS/LAPACK behind Eigen) ------------------------------------
# Built as an isolated external project (its own options and test suite stay
# out of this build), from source without a Fortran compiler (LAPACK from its
# C translation), static and position independent, SINGLE-THREADED and
# WITH LOCKING (docs/guide/parallelization.md): the library parallelizes
# over cubes with OpenMP, and a multithreaded BLAS chooses its summation
# order by the context of its first call, which makes results depend on what
# ran first in a process (the quadrature amplifies rounding-level
# differences to ~1e-7); and Eigen calls BLAS and LAPACK also from inside
# the library's parallel loops, which a single-threaded OpenBLAS survives
# only with USE_LOCKING (without it, its shared work buffers race: "BLAS :
# Bad memory unallocation!", or wrong results).
if(TRES_SEROLS_WITH_OPENBLAS)
    include(ExternalProject)
    set(_ob_prefix ${CMAKE_BINARY_DIR}/_deps/openblas-install)
    set(_ob_lib ${_ob_prefix}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}openblas${CMAKE_STATIC_LIBRARY_SUFFIX})
    # Intel's C compiler: the precise floating-point model, as for the
    # library (CMakeLists.txt), after any flags of the caller's own
    set(_ob_c_flags ${CMAKE_C_FLAGS})
    if(CMAKE_C_COMPILER_ID STREQUAL "IntelLLVM")
        string(APPEND _ob_c_flags " ${TRES_SEROLS_INTEL_PRECISE}")
    endif()
    ExternalProject_Add(openblas_external
        # the release archive, and SourceForge's identical copy if GitHub
        # fails (tried in order; the hash holds for both)
        URL https://github.com/OpenMathLib/OpenBLAS/releases/download/v0.3.34/OpenBLAS-0.3.34.tar.gz
            https://downloads.sourceforge.net/project/openblas/v0.3.34/OpenBLAS-0.3.34.tar.gz
        URL_HASH SHA256=cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed
        DOWNLOAD_NAME OpenBLAS-0.3.34.tar.gz
        ${_tsrls_download}
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
        PREFIX ${CMAKE_BINARY_DIR}/_deps/openblas
        INSTALL_DIR ${_ob_prefix}
        CMAKE_ARGS
            -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
            -DCMAKE_INSTALL_LIBDIR=lib
            -DCMAKE_BUILD_TYPE=Release
            -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
            "-DCMAKE_C_FLAGS=${_ob_c_flags}"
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
        DOWNLOAD_NAME googletest-1.18.0.tar.gz
        ${_tsrls_download}
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(googletest)
endif()
