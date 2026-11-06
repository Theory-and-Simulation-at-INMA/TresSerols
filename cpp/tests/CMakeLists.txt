include(GoogleTest)
add_executable(tres_serols_tests
    test_bands.cpp
    test_bands_1d.cpp
    test_bands_2d.cpp
    test_phonons_1d.cpp
    test_phonons_2d.cpp
    test_projected_1d.cpp
    test_projected_2d.cpp
    test_pairs_2d.cpp
    test_sectors_2d.cpp
    test_subperiodic.cpp
    test_blocks.cpp
    test_degeneracy.cpp
    test_gamma.cpp
    test_phonons.cpp
    test_three_phonon.cpp
    test_three_phonon_2d.cpp
    test_pair_quadrature.cpp
    test_bernstein.cpp
)
target_include_directories(tres_serols_tests PRIVATE ${PROJECT_SOURCE_DIR}/cpp/src)
target_link_libraries(tres_serols_tests PRIVATE
    tres_serols tres_serols_eigen fmt::fmt GTest::gtest_main)
target_compile_definitions(tres_serols_tests PRIVATE
    TRES_SEROLS_TEST_VERSION="${PROJECT_VERSION}")
gtest_discover_tests(tres_serols_tests)

# An independent reference for the certified leaves' transverse quadrature
# (an analysis tool, not a test): see transverse_oracle.cpp. Off by
# default: it needs GCC's __float128 and libquadmath (not portable).
option(TRES_SEROLS_BUILD_ORACLE
    "Build tres_serols_oracle (needs __float128 and libquadmath)" OFF)
if(TRES_SEROLS_BUILD_ORACLE)
    include(CheckCXXSourceCompiles)
    set(CMAKE_REQUIRED_LIBRARIES quadmath)
    check_cxx_source_compiles("
        #include <quadmath.h>
        int main() { __float128 x = 2; return sqrtq(x) > 1 ? 0 : 1; }"
        TRES_SEROLS_HAVE_QUADMATH)
    unset(CMAKE_REQUIRED_LIBRARIES)
    if(NOT TRES_SEROLS_HAVE_QUADMATH)
        message(FATAL_ERROR
            "TRES_SEROLS_BUILD_ORACLE needs __float128 and libquadmath")
    endif()
    add_executable(tres_serols_oracle transverse_oracle.cpp)
    target_include_directories(tres_serols_oracle PRIVATE
        ${PROJECT_SOURCE_DIR}/cpp/src)
    target_link_libraries(tres_serols_oracle PRIVATE
        tres_serols tres_serols_eigen fmt::fmt quadmath)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(tres_serols_oracle PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()
