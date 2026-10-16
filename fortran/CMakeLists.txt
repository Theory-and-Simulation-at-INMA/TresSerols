# libtres_serols_fortran: the Fortran interface over the C one.
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU"
   AND CMAKE_Fortran_COMPILER_VERSION VERSION_LESS 13)
    # finalizers of derived types are reliable from gfortran 13 on
    message(FATAL_ERROR "the Fortran interface needs gfortran >= 13 "
                        "(found ${CMAKE_Fortran_COMPILER_VERSION})")
endif()

add_library(tres_serols_fortran
    src/tres_serols_c.f90
    src/tres_serols.f90
)
add_library(tres_serols::fortran ALIAS tres_serols_fortran)
# .mod files are compiler-specific: users of the library compile with the
# same Fortran compiler
set(TRES_SEROLS_FORTRAN_MODULE_DIR ${CMAKE_CURRENT_BINARY_DIR}/modules)
set_target_properties(tres_serols_fortran PROPERTIES
    Fortran_MODULE_DIRECTORY ${TRES_SEROLS_FORTRAN_MODULE_DIR}
    POSITION_INDEPENDENT_CODE ON
    VERSION ${PROJECT_VERSION}
    SOVERSION ${PROJECT_VERSION_MAJOR}
)
target_include_directories(tres_serols_fortran PUBLIC
    $<BUILD_INTERFACE:${TRES_SEROLS_FORTRAN_MODULE_DIR}>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/tres_serols/fortran>)
# installed as tres_serols::fortran, next to libtres_serols, which it finds
# there
set_target_properties(tres_serols_fortran PROPERTIES
    EXPORT_NAME fortran
    INSTALL_RPATH "$ORIGIN")
set(TRES_SEROLS_FORTRAN_MODULE_DIR ${TRES_SEROLS_FORTRAN_MODULE_DIR}
    PARENT_SCOPE)
if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
    target_compile_options(tres_serols_fortran PRIVATE
        -std=f2018 -Wall -Wextra -pedantic)
endif()
target_link_libraries(tres_serols_fortran PUBLIC tres_serols)

add_executable(tres_serols_tight_binding
    ${PROJECT_SOURCE_DIR}/examples/fortran/tight_binding.f90)
target_link_libraries(tres_serols_tight_binding PRIVATE tres_serols_fortran)

if(TRES_SEROLS_BUILD_TESTS)
    foreach(name IN ITEMS test_c_interface test_bands test_bands_1d test_bands_2d test_phonons_1d test_phonons_2d
                          test_projected_low test_subperiodic
                          test_error_stop
                          test_phonons test_symmetry_copy test_three_phonon_2d)
        add_executable(fortran_${name} tests/${name}.f90)
        target_link_libraries(fortran_${name} PRIVATE tres_serols_fortran)
        if(CMAKE_Fortran_COMPILER_ID STREQUAL "GNU")
            target_compile_options(fortran_${name} PRIVATE
                -std=f2018 -Wall -Wextra -pedantic -fcheck=all
                -Wno-compare-reals) # exact comparisons are intended
        endif()
    endforeach()
    add_test(NAME Fortran.c_interface
             COMMAND fortran_test_c_interface ${PROJECT_VERSION})
    add_test(NAME Fortran.bands COMMAND fortran_test_bands)
    add_test(NAME Fortran.bands_1d COMMAND fortran_test_bands_1d)
    add_test(NAME Fortran.bands_2d COMMAND fortran_test_bands_2d)
    add_test(NAME Fortran.phonons_1d COMMAND fortran_test_phonons_1d)
    add_test(NAME Fortran.phonons_2d COMMAND fortran_test_phonons_2d)
    add_test(NAME Fortran.projected_low COMMAND fortran_test_projected_low)
    add_test(NAME Fortran.subperiodic COMMAND fortran_test_subperiodic)
    add_test(NAME Fortran.error_stop COMMAND fortran_test_error_stop)
    set_tests_properties(Fortran.error_stop PROPERTIES
        PASS_REGULAR_EXPRESSION "tres_serols: gradients must have shape"
        FAIL_REGULAR_EXPRESSION "not stopped")
    add_test(NAME Fortran.phonons COMMAND fortran_test_phonons)
    add_test(NAME Fortran.three_phonon_2d COMMAND fortran_test_three_phonon_2d)
    add_test(NAME Fortran.example COMMAND tres_serols_tight_binding)
    set_tests_properties(Fortran.example PROPERTIES
        PASS_REGULAR_EXPRESSION
        "states in the full band: +(2\\.00000000|1\\.99999999)")
    add_test(NAME Fortran.symmetry_copy COMMAND fortran_test_symmetry_copy)
    set_tests_properties(Fortran.symmetry_copy PROPERTIES
        PASS_REGULAR_EXPRESSION "a crystal_symmetry cannot be copied"
        FAIL_REGULAR_EXPRESSION "not stopped")
endif()
