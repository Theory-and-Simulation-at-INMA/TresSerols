include(GoogleTest)
add_executable(tres_serols_tests
    test_average_degenerate.cpp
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
    test_rational_line.cpp
    test_bernstein.cpp
    test_poly_roots.cpp
)
target_include_directories(tres_serols_tests PRIVATE ${PROJECT_SOURCE_DIR}/cpp/src)
target_link_libraries(tres_serols_tests PRIVATE
    tres_serols tres_serols_eigen fmt::fmt GTest::gtest_main)
target_compile_definitions(tres_serols_tests PRIVATE
    TRES_SEROLS_TEST_VERSION="${TRES_SEROLS_VERSION_FULL}")
gtest_discover_tests(tres_serols_tests)

# An independent reference for the certified leaves' transverse quadrature
# (an analysis tool, not a test): see transverse_oracle.cpp. Off by
# default: it needs Boost.Multiprecision (header-only).
option(TRES_SEROLS_BUILD_ORACLE
    "Build tres_serols_oracle (needs Boost.Multiprecision)" OFF)
if(TRES_SEROLS_BUILD_ORACLE)
    find_package(Boost 1.71 REQUIRED CONFIG)
    add_executable(tres_serols_oracle transverse_oracle.cpp)
    target_include_directories(tres_serols_oracle PRIVATE
        ${PROJECT_SOURCE_DIR}/cpp/src)
    target_link_libraries(tres_serols_oracle PRIVATE
        tres_serols tres_serols_eigen fmt::fmt Boost::headers)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(tres_serols_oracle PRIVATE OpenMP::OpenMP_CXX)
    endif()
endif()
