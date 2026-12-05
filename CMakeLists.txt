cmake_minimum_required(VERSION 3.24)
project(tres_serols VERSION 1.0.2 LANGUAGES C CXX)
# The pre-release suffix (PEP 440, as the Python package's version, e.g.
# "b1"; empty for a release), which CMake's numeric VERSION cannot carry;
# the library and its interfaces report the full version
set(TRES_SEROLS_VERSION_SUFFIX "")
set(TRES_SEROLS_VERSION_FULL "${PROJECT_VERSION}${TRES_SEROLS_VERSION_SUFFIX}")

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(TRES_SEROLS_BUILD_PYTHON "Build the Python extension module" OFF)
option(TRES_SEROLS_BUILD_TESTS "Build the C++ unit tests" ${PROJECT_IS_TOP_LEVEL})
option(TRES_SEROLS_WITH_OPENBLAS "Use OpenBLAS (built from source) behind Eigen" ON)
option(TRES_SEROLS_OPENBLAS_DYNAMIC_ARCH
       "Build OpenBLAS kernels for all CPUs (for redistributable binaries)" OFF)
option(BUILD_SHARED_LIBS "Build libtres_serols as a shared library" ON)
# -march=native: the build machine's instruction set, fixed at compile time
# (no run-time dispatch), so only for binaries that run where they are built;
# redistributable binaries (wheels) must leave it OFF
option(TRES_SEROLS_NATIVE
       "Compile for the build machine's CPU (-march=native)" OFF)

option(TRES_SEROLS_BUILD_FORTRAN
       "Build the Fortran interface (needs a Fortran 2018 compiler)" OFF)

if(TRES_SEROLS_BUILD_PYTHON)
    # the extension module carries the library inside it
    set(BUILD_SHARED_LIBS OFF)
    set(TRES_SEROLS_BUILD_TESTS OFF)
    set(TRES_SEROLS_BUILD_FORTRAN OFF)
endif()

# Intel's compilers (icx, icpx, ifx) default to fast floating point
# (reassociation, no NaN or infinity, denormals flushed to zero), under
# which the root finders and quadratures miss their tolerances (by up to
# 5e-7 in the tests); their precise model rounds as GCC and clang do. Every
# target here, and OpenBLAS (cmake/Dependencies.cmake).
set(TRES_SEROLS_INTEL_PRECISE "-fp-model=precise")
add_compile_options(
    "$<$<COMPILE_LANG_AND_ID:C,IntelLLVM>:${TRES_SEROLS_INTEL_PRECISE}>"
    "$<$<COMPILE_LANG_AND_ID:CXX,IntelLLVM>:${TRES_SEROLS_INTEL_PRECISE}>"
    "$<$<COMPILE_LANG_AND_ID:Fortran,IntelLLVM>:${TRES_SEROLS_INTEL_PRECISE}>")

find_package(OpenMP REQUIRED COMPONENTS CXX)
include(GNUInstallDirs)

include(cmake/Dependencies.cmake)
add_subdirectory(cpp)

if(TRES_SEROLS_BUILD_TESTS)
    enable_testing()
    add_subdirectory(cpp/tests)
endif()

if(TRES_SEROLS_BUILD_FORTRAN)
    enable_language(Fortran)
    add_subdirectory(fortran)
endif()

# --- installation: the shared library, its headers, the Fortran modules and
# a CMake package (find_package(tres_serols CONFIG): targets
# tres_serols::tres_serols and, if built, tres_serols::fortran)
if(BUILD_SHARED_LIBS AND NOT TRES_SEROLS_BUILD_PYTHON)
    include(CMakePackageConfigHelpers)
    set(_tsrls_targets tres_serols)
    if(TRES_SEROLS_BUILD_FORTRAN)
        list(APPEND _tsrls_targets tres_serols_fortran)
    endif()
    install(TARGETS ${_tsrls_targets} EXPORT tres_serolsTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(DIRECTORY cpp/include/tres_serols
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    if(TRES_SEROLS_BUILD_FORTRAN)
        # module files are specific to the Fortran compiler
        install(DIRECTORY ${TRES_SEROLS_FORTRAN_MODULE_DIR}/
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/tres_serols/fortran)
    endif()
    set(_tsrls_cmake_dir ${CMAKE_INSTALL_LIBDIR}/cmake/tres_serols)
    install(EXPORT tres_serolsTargets NAMESPACE tres_serols::
        DESTINATION ${_tsrls_cmake_dir})
    configure_package_config_file(cmake/tres_serolsConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/tres_serolsConfig.cmake
        INSTALL_DESTINATION ${_tsrls_cmake_dir})
    write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/tres_serolsConfigVersion.cmake
        COMPATIBILITY SameMinorVersion)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/tres_serolsConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/tres_serolsConfigVersion.cmake
        DESTINATION ${_tsrls_cmake_dir})
    # the licenses of the library and of what it compiles in (NOTICE)
    install(FILES LICENSE NOTICE DESTINATION ${CMAKE_INSTALL_DOCDIR})
    install(DIRECTORY licenses DESTINATION ${CMAKE_INSTALL_DOCDIR})
endif()
