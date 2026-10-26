!> The C interface of libtres_serols (tres_serols.h), transcribed with
!> iso_c_binding: the structures as interoperable derived types, the
!> functions as bind(C) interfaces, the opaque handles as type(c_ptr).
!>
!> Most programs should use the module tres_serols instead, which takes
!> Fortran arrays in their natural order, manages the handles and reports
!> errors through stat and errmsg. This module is for those who want the C
!> interface itself: pointers and strides in elements are those of the C
!> header, indices are 0-based, and the arguments the header allows to be
!> NULL are optional (absent: NULL).
module tres_serols_c
    use, intrinsic :: iso_c_binding, only: c_char, c_double, c_double_complex, c_int, c_int8_t, c_int64_t, &
                                                                              c_null_ptr, c_ptr, c_size_t, c_associated, c_f_pointer
    implicit none
    private

    ! tsrls_status
    integer(c_int), parameter, public :: tsrls_ok = 0
    integer(c_int), parameter, public :: tsrls_invalid_input = 1
    integer(c_int), parameter, public :: tsrls_error = 2
    integer(c_int), parameter, public :: tsrls_out_of_memory = 3

    public :: tsrls_band_grid, tsrls_band_grid_1d, tsrls_band_grid_2d, tsrls_spectra_options, &
              tsrls_phonon_grid, tsrls_phonon_grid_1d, tsrls_phonon_grid_2d, &
              tsrls_phonon_options
    public :: tsrls_last_error, tsrls_version
    public :: tsrls_spectra_options_default, tsrls_band_dos, tsrls_band_greens, &
              tsrls_band_dos_1d, tsrls_band_greens_1d, tsrls_band_dos_2d, tsrls_band_greens_2d
    public :: tsrls_band_velocity_dos, tsrls_band_velocity_dos_2d, &
              tsrls_band_velocity_dos_1d
    public :: tsrls_band_delta_weights, tsrls_band_delta_weights_2d, &
              tsrls_band_weights_free, tsrls_band_weights_count, &
              tsrls_band_weights_get
    public :: tsrls_three_phonon_options, tsrls_three_phonon_options_default, &
              tsrls_three_phonon_weights, tsrls_three_phonon_result_free, &
              tsrls_three_phonon_result_count, tsrls_three_phonon_result_get, &
              tsrls_three_phonon_result_stats, tsrls_three_phonon_integrator_create, &
              tsrls_three_phonon_integrator_free, tsrls_three_phonon_integrator_weights, &
              tsrls_three_phonon_weights_2d, tsrls_three_phonon_integrator_2d_create, &
              tsrls_three_phonon_integrator_2d_free, &
              tsrls_three_phonon_integrator_2d_weights
    public :: tsrls_symmetry_from_cell, tsrls_symmetry_free
    public :: tsrls_phonon_options_default, tsrls_phonon_dos, &
              tsrls_phonon_greens, tsrls_phonon_pdos, tsrls_phonon_greens_matrix, &
              tsrls_phonon_delta_weights, tsrls_phonon_dos_1d, tsrls_phonon_greens_1d, &
              tsrls_phonon_dos_2d, tsrls_phonon_greens_2d, tsrls_phonon_pdos_1d, &
              tsrls_phonon_greens_matrix_1d, tsrls_phonon_delta_weights_1d, &
              tsrls_phonon_pdos_2d, tsrls_phonon_greens_matrix_2d, &
              tsrls_phonon_delta_weights_2d, tsrls_phonon_velocity_dos
    public :: tsrls_phonon_result_velocity_dos, &
              tsrls_phonon_velocity_dos_1d, tsrls_phonon_velocity_dos_2d
    public :: tsrls_phonon_result_free, tsrls_phonon_result_n_channels, &
              tsrls_phonon_result_channel, tsrls_phonon_result_dos, &
              tsrls_phonon_result_greens, tsrls_phonon_result_pdos, &
              tsrls_phonon_result_matrix_dim, tsrls_phonon_result_greens_matrix, &
              tsrls_phonon_result_summary, tsrls_phonon_result_n_delta_weights, &
              tsrls_phonon_result_delta_weights
    public :: tsrls_reduced_gradients, tsrls_reduced_velocity_matrices, &
              tsrls_zone_section, tsrls_section_vectors
    public :: c_string

    !> A band structure on a periodic Na x Nb x Nc grid: values[b, i, j, k]
    !> and gradients[b, i, j, k, a], strides in elements.
    type, bind(c) :: tsrls_band_grid
        integer(c_int64_t) :: n_bands = 0
        integer(c_int64_t) :: shape(3) = 0
        type(c_ptr) :: values = c_null_ptr
        integer(c_int64_t) :: values_strides(4) = 0
        type(c_ptr) :: gradients = c_null_ptr
        integer(c_int64_t) :: gradients_strides(5) = 0
    end type tsrls_band_grid

    !> A band structure on a periodic grid of N nodes: values[b, i] and
    !> gradients[b, i], strides in elements.
    type, bind(c) :: tsrls_band_grid_1d
        integer(c_int64_t) :: n_bands = 0
        integer(c_int64_t) :: n_nodes = 0
        type(c_ptr) :: values = c_null_ptr
        integer(c_int64_t) :: values_strides(2) = 0
        type(c_ptr) :: gradients = c_null_ptr
        integer(c_int64_t) :: gradients_strides(2) = 0
    end type tsrls_band_grid_1d

    !> A band structure on a periodic Na x Nb grid: values[b, i, j] and
    !> gradients[b, i, j, a], strides in elements.
    type, bind(c) :: tsrls_band_grid_2d
        integer(c_int64_t) :: n_bands = 0
        integer(c_int64_t) :: shape(2) = 0
        type(c_ptr) :: values = c_null_ptr
        integer(c_int64_t) :: values_strides(3) = 0
        type(c_ptr) :: gradients = c_null_ptr
        integer(c_int64_t) :: gradients_strides(4) = 0
    end type tsrls_band_grid_2d

    type, bind(c) :: tsrls_spectra_options
        integer(c_int) :: max_depth
        real(c_double) :: volume_prefactor
        real(c_double) :: degeneracy
        integer(c_int) :: num_threads
    end type tsrls_spectra_options

    !> Options of tsrls_three_phonon_weights.
    type, bind(c) :: tsrls_three_phonon_options
        integer(c_int) :: max_depth
        integer(c_int) :: cone_panels
        real(c_double) :: volume_prefactor
        integer(c_int) :: num_threads
        integer(c_int) :: n_flexural
        integer(c_int) :: gamma_acoustic_radius
    end type tsrls_three_phonon_options

    !> The phonon bands plus optional eigenvectors[i, j, k, r, n] and
    !> velocities[i, j, k, a, m, n] (complex, strides in complex elements).
    type, bind(c) :: tsrls_phonon_grid
        type(tsrls_band_grid) :: bands
        type(c_ptr) :: eigenvectors = c_null_ptr
        integer(c_int64_t) :: eigenvectors_strides(5) = 0
        type(c_ptr) :: velocities = c_null_ptr
        integer(c_int64_t) :: velocities_strides(6) = 0
        real(c_double) :: offset(3) = 0
    end type tsrls_phonon_grid

    !> The phonon bands on a one-dimensional grid, plus optionally
    !> eigenvectors[i, r, n] and velocities[i, r, n] (complex, strides in
    !> complex elements), and the reduced position of node 0.
    type, bind(c) :: tsrls_phonon_grid_1d
        type(tsrls_band_grid_1d) :: bands
        type(c_ptr) :: eigenvectors = c_null_ptr
        integer(c_int64_t) :: eigenvectors_strides(3) = 0
        type(c_ptr) :: velocities = c_null_ptr
        integer(c_int64_t) :: velocities_strides(3) = 0
        real(c_double) :: offset = 0
    end type tsrls_phonon_grid_1d

    !> The phonon bands on a two-dimensional grid: bands, optionally
    !> eigenvectors[i, j, r, n] and velocities[i, j, a, r, n] (complex,
    !> strides in complex elements), and the reduced coordinates of node
    !> (0, 0).
    type, bind(c) :: tsrls_phonon_grid_2d
        type(tsrls_band_grid_2d) :: bands
        type(c_ptr) :: eigenvectors = c_null_ptr
        integer(c_int64_t) :: eigenvectors_strides(4) = 0
        type(c_ptr) :: velocities = c_null_ptr
        integer(c_int64_t) :: velocities_strides(5) = 0
        real(c_double) :: offset(2) = 0
        type(c_ptr) :: mirror = c_null_ptr
        integer(c_int64_t) :: mirror_strides(2) = 0
    end type tsrls_phonon_grid_2d

    type, bind(c) :: tsrls_phonon_options
        integer(c_int) :: max_depth
        integer(c_int) :: pair_max_depth
        integer(c_int) :: acoustic_max_depth
        real(c_double) :: alpha
        integer(c_int64_t) :: max_point_span
        real(c_double) :: min_overlap
        real(c_double) :: volume_prefactor
        integer(c_int) :: num_threads
        integer(c_int) :: fd_order
        type(c_ptr) :: allowed_pairs
        integer(c_int64_t) :: n_allowed_pairs
        integer(c_int) :: symmetry_dilate
        integer(c_int) :: dof_per_atom
        integer(c_int) :: gamma_acoustic_radius
        real(c_double) :: projected_memory_mb
        type(c_ptr) :: flexural_bands
        integer(c_int64_t) :: n_flexural_bands
        integer(c_int) :: n_flexural
    end type tsrls_phonon_options

    interface
        function tsrls_last_error() bind(c, name="tsrls_last_error")
            import :: c_ptr
            implicit none
            type(c_ptr) :: tsrls_last_error
        end function tsrls_last_error

        function tsrls_version() bind(c, name="tsrls_version")
            import :: c_ptr
            implicit none
            type(c_ptr) :: tsrls_version
        end function tsrls_version

        subroutine tsrls_spectra_options_default(options) &
            bind(c, name="tsrls_spectra_options_default")
            import :: tsrls_spectra_options
            implicit none
            type(tsrls_spectra_options), intent(out) :: options
        end subroutine tsrls_spectra_options_default

        function tsrls_band_dos(bands, energies, n_energies, options, mask, &
                                n, dos) bind(c, name="tsrls_band_dos")
            import :: c_int, c_int8_t, c_int64_t, c_double, &
                tsrls_band_grid, tsrls_spectra_options
            implicit none
            type(tsrls_band_grid), intent(in) :: bands
            real(c_double), intent(in) :: energies(*)
            integer(c_int64_t), value, intent(in) :: n_energies
            type(tsrls_spectra_options), intent(in), optional :: options
            integer(c_int8_t), intent(in), optional :: mask(*)
            real(c_double), intent(out) :: n(*), dos(*)
            integer(c_int) :: tsrls_band_dos
        end function tsrls_band_dos

        function tsrls_band_greens(bands, energies, n_energies, options, &
                                   mask, re_g, im_g) &
            bind(c, name="tsrls_band_greens")
            import :: c_int, c_int8_t, c_int64_t, c_double, &
                tsrls_band_grid, tsrls_spectra_options
            implicit none
            type(tsrls_band_grid), intent(in) :: bands
            real(c_double), intent(in) :: energies(*)
            integer(c_int64_t), value, intent(in) :: n_energies
            type(tsrls_spectra_options), intent(in), optional :: options
            integer(c_int8_t), intent(in), optional :: mask(*)
            real(c_double), intent(out) :: re_g(*), im_g(*)
            integer(c_int) :: tsrls_band_greens
        end function tsrls_band_greens

        function tsrls_band_delta_weights(bands, energies, n_energies, &
                                          options, mask, out) &
            bind(c, name="tsrls_band_delta_weights")
            import :: c_int, c_int8_t, c_int64_t, c_double, c_ptr, &
                tsrls_band_grid, tsrls_spectra_options
            implicit none
            type(tsrls_band_grid), intent(in) :: bands
            real(c_double), intent(in) :: energies(*)
            integer(c_int64_t), value, intent(in) :: n_energies
            type(tsrls_spectra_options), intent(in), optional :: options
            integer(c_int8_t), intent(in), optional :: mask(*)
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_band_delta_weights
        end function tsrls_band_delta_weights

        function tsrls_band_delta_weights_2d(bands, energies, n_energies, &
                                             options, mask, out) &
            bind(c, name="tsrls_band_delta_weights_2d")
            import :: c_int, c_int8_t, c_int64_t, c_double, c_ptr, &
                tsrls_band_grid_2d, tsrls_spectra_options
            implicit none
            type(tsrls_band_grid_2d), intent(in) :: bands
            real(c_double), intent(in) :: energies(*)
            integer(c_int64_t), value, intent(in) :: n_energies
            type(tsrls_spectra_options), intent(in), optional :: options
            integer(c_int8_t), intent(in), optional :: mask(*)
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_band_delta_weights_2d
        end function tsrls_band_delta_weights_2d

        subroutine tsrls_band_weights_free(weights) &
            bind(c, name="tsrls_band_weights_free")
            import :: c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: weights
        end subroutine tsrls_band_weights_free

        function tsrls_band_weights_count(weights) &
            bind(c, name="tsrls_band_weights_count")
            import :: c_int64_t, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: weights
            integer(c_int64_t) :: tsrls_band_weights_count
        end function tsrls_band_weights_count

        function tsrls_band_weights_get(weights, start, band, node, value) &
            bind(c, name="tsrls_band_weights_get")
            import :: c_int, c_int64_t, c_double, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: weights
            integer(c_int64_t), intent(out), optional :: start(*), band(*), &
                                                         node(*)
            real(c_double), intent(out), optional :: value(*)
            integer(c_int) :: tsrls_band_weights_get
        end function tsrls_band_weights_get

        subroutine tsrls_three_phonon_options_default(options) &
            bind(c, name="tsrls_three_phonon_options_default")
            import :: tsrls_three_phonon_options
            implicit none
            type(tsrls_three_phonon_options), intent(out) :: options
        end subroutine tsrls_three_phonon_options_default

        function tsrls_three_phonon_weights(grid, q, sign, omega, n, options, &
                                            out) &
            bind(c, name="tsrls_three_phonon_weights")
            import :: c_int, c_int64_t, c_double, c_ptr, tsrls_phonon_grid, &
                tsrls_three_phonon_options
            implicit none
            type(tsrls_phonon_grid), intent(in) :: grid
            integer(c_int64_t), intent(in) :: q(3)
            integer(c_int), value, intent(in) :: sign
            real(c_double), intent(in) :: omega(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_three_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_three_phonon_weights
        end function tsrls_three_phonon_weights

        subroutine tsrls_three_phonon_result_free(result) &
            bind(c, name="tsrls_three_phonon_result_free")
            import :: c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
        end subroutine tsrls_three_phonon_result_free

        function tsrls_three_phonon_result_count(result) &
            bind(c, name="tsrls_three_phonon_result_count")
            import :: c_int64_t, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
            integer(c_int64_t) :: tsrls_three_phonon_result_count
        end function tsrls_three_phonon_result_count

        function tsrls_three_phonon_result_get(result, start, second, third, &
                                               node, value) &
            bind(c, name="tsrls_three_phonon_result_get")
            import :: c_int, c_int64_t, c_double, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
            integer(c_int64_t), intent(out), optional :: start(*), second(*), &
                                                         third(*), node(*)
            real(c_double), intent(out), optional :: value(*)
            integer(c_int) :: tsrls_three_phonon_result_get
        end function tsrls_three_phonon_result_get

        function tsrls_three_phonon_result_stats(result, n_cone_cells, &
                                                 n_cone_cells_integrated, &
                                                 model_residual) &
            bind(c, name="tsrls_three_phonon_result_stats")
            import :: c_int, c_int64_t, c_double, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
            integer(c_int64_t), intent(out), optional :: n_cone_cells, &
                                                         n_cone_cells_integrated
            real(c_double), intent(out), optional :: model_residual
            integer(c_int) :: tsrls_three_phonon_result_stats
        end function tsrls_three_phonon_result_stats

        ! acoustic_velocities: interleaved complex numbers (c_loc of a
        ! complex(c_double_complex) array)
        function tsrls_three_phonon_integrator_create(grid, acoustic_velocities, &
                                                      acoustic_velocities_strides, &
                                                      options, out) &
            bind(c, name="tsrls_three_phonon_integrator_create")
            import :: c_int, c_int64_t, c_ptr, tsrls_phonon_grid, &
                tsrls_three_phonon_options
            implicit none
            type(tsrls_phonon_grid), intent(in) :: grid
            type(c_ptr), value, intent(in) :: acoustic_velocities
            integer(c_int64_t), intent(in) :: acoustic_velocities_strides(6)
            type(tsrls_three_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_three_phonon_integrator_create
        end function tsrls_three_phonon_integrator_create

        subroutine tsrls_three_phonon_integrator_free(integrator) &
            bind(c, name="tsrls_three_phonon_integrator_free")
            import :: c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: integrator
        end subroutine tsrls_three_phonon_integrator_free

        function tsrls_three_phonon_integrator_weights(integrator, q, sign, &
                                                       omega, n, out) &
            bind(c, name="tsrls_three_phonon_integrator_weights")
            import :: c_int, c_int64_t, c_double, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: integrator
            integer(c_int64_t), intent(in) :: q(3)
            integer(c_int), value, intent(in) :: sign
            real(c_double), intent(in) :: omega(*)
            integer(c_int64_t), value, intent(in) :: n
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_three_phonon_integrator_weights
        end function tsrls_three_phonon_integrator_weights

        function tsrls_three_phonon_weights_2d(grid, q, sign, omega, n, &
                                               options, out) &
            bind(c, name="tsrls_three_phonon_weights_2d")
            import :: c_int, c_int64_t, c_double, c_ptr, &
                tsrls_phonon_grid_2d, tsrls_three_phonon_options
            implicit none
            type(tsrls_phonon_grid_2d), intent(in) :: grid
            integer(c_int64_t), intent(in) :: q(2)
            integer(c_int), value, intent(in) :: sign
            real(c_double), intent(in) :: omega(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_three_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_three_phonon_weights_2d
        end function tsrls_three_phonon_weights_2d

        function tsrls_three_phonon_integrator_2d_create( &
            grid, acoustic_velocities, box, acoustic_velocities_strides, &
            options, out) &
            bind(c, name="tsrls_three_phonon_integrator_2d_create")
            import :: c_int, c_int64_t, c_ptr, tsrls_phonon_grid_2d, &
                tsrls_three_phonon_options
            implicit none
            type(tsrls_phonon_grid_2d), intent(in) :: grid
            type(c_ptr), value, intent(in) :: acoustic_velocities
            integer(c_int64_t), value, intent(in) :: box
            integer(c_int64_t), intent(in) :: acoustic_velocities_strides(5)
            type(tsrls_three_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_three_phonon_integrator_2d_create
        end function tsrls_three_phonon_integrator_2d_create

        subroutine tsrls_three_phonon_integrator_2d_free(integrator) &
            bind(c, name="tsrls_three_phonon_integrator_2d_free")
            import :: c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: integrator
        end subroutine tsrls_three_phonon_integrator_2d_free

        function tsrls_three_phonon_integrator_2d_weights(integrator, q, &
                                                          sign, omega, n, out) &
            bind(c, name="tsrls_three_phonon_integrator_2d_weights")
            import :: c_int, c_int64_t, c_double, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: integrator
            integer(c_int64_t), intent(in) :: q(2)
            integer(c_int), value, intent(in) :: sign
            real(c_double), intent(in) :: omega(*)
            integer(c_int64_t), value, intent(in) :: n
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_three_phonon_integrator_2d_weights
        end function tsrls_three_phonon_integrator_2d_weights

        function tsrls_band_dos_1d(bands, energies, n_energies, options, &
                                   mask, n, dos) bind(c, name="tsrls_band_dos_1d")
            import :: c_int, c_int8_t, c_int64_t, c_double, &
                tsrls_band_grid_1d, tsrls_spectra_options
            implicit none
            type(tsrls_band_grid_1d), intent(in) :: bands
            real(c_double), intent(in) :: energies(*)
            integer(c_int64_t), value, intent(in) :: n_energies
            type(tsrls_spectra_options), intent(in), optional :: options
            integer(c_int8_t), intent(in), optional :: mask(*)
            real(c_double), intent(out) :: n(*), dos(*)
            integer(c_int) :: tsrls_band_dos_1d
        end function tsrls_band_dos_1d

        function tsrls_band_greens_1d(bands, energies, n_energies, options, &
                                      mask, re_g, im_g) &
            bind(c, name="tsrls_band_greens_1d")
            import :: c_int, c_int8_t, c_int64_t, c_double, &
                tsrls_band_grid_1d, tsrls_spectra_options
            implicit none
            type(tsrls_band_grid_1d), intent(in) :: bands
            real(c_double), intent(in) :: energies(*)
            integer(c_int64_t), value, intent(in) :: n_energies
            type(tsrls_spectra_options), intent(in), optional :: options
            integer(c_int8_t), intent(in), optional :: mask(*)
            real(c_double), intent(out) :: re_g(*), im_g(*)
            integer(c_int) :: tsrls_band_greens_1d
        end function tsrls_band_greens_1d

        function tsrls_band_dos_2d(bands, energies, n_energies, options, &
                                   mask, n, dos) bind(c, name="tsrls_band_dos_2d")
            import :: c_int, c_int8_t, c_int64_t, c_double, &
                tsrls_band_grid_2d, tsrls_spectra_options
            implicit none
            type(tsrls_band_grid_2d), intent(in) :: bands
            real(c_double), intent(in) :: energies(*)
            integer(c_int64_t), value, intent(in) :: n_energies
            type(tsrls_spectra_options), intent(in), optional :: options
            integer(c_int8_t), intent(in), optional :: mask(*)
            real(c_double), intent(out) :: n(*), dos(*)
            integer(c_int) :: tsrls_band_dos_2d
        end function tsrls_band_dos_2d

        function tsrls_band_greens_2d(bands, energies, n_energies, options, &
                                      mask, re_g, im_g) &
            bind(c, name="tsrls_band_greens_2d")
            import :: c_int, c_int8_t, c_int64_t, c_double, &
                tsrls_band_grid_2d, tsrls_spectra_options
            implicit none
            type(tsrls_band_grid_2d), intent(in) :: bands
            real(c_double), intent(in) :: energies(*)
            integer(c_int64_t), value, intent(in) :: n_energies
            type(tsrls_spectra_options), intent(in), optional :: options
            integer(c_int8_t), intent(in), optional :: mask(*)
            real(c_double), intent(out) :: re_g(*), im_g(*)
            integer(c_int) :: tsrls_band_greens_2d
        end function tsrls_band_greens_2d

        function tsrls_band_velocity_dos(bands, energies, n_energies, &
                                         options, mask, tensor, dos) &
            bind(c, name="tsrls_band_velocity_dos")
            import :: c_int, c_int8_t, c_int64_t, c_double, &
                tsrls_band_grid, tsrls_spectra_options
            implicit none
            type(tsrls_band_grid), intent(in) :: bands
            real(c_double), intent(in) :: energies(*)
            integer(c_int64_t), value, intent(in) :: n_energies
            type(tsrls_spectra_options), intent(in), optional :: options
            integer(c_int8_t), intent(in), optional :: mask(*)
            real(c_double), intent(out) :: tensor(*), dos(*)
            integer(c_int) :: tsrls_band_velocity_dos
        end function tsrls_band_velocity_dos

        function tsrls_band_velocity_dos_2d(bands, energies, n_energies, &
                                            options, mask, tensor, dos) &
            bind(c, name="tsrls_band_velocity_dos_2d")
            import :: c_int, c_int8_t, c_int64_t, c_double, &
                tsrls_band_grid_2d, tsrls_spectra_options
            implicit none
            type(tsrls_band_grid_2d), intent(in) :: bands
            real(c_double), intent(in) :: energies(*)
            integer(c_int64_t), value, intent(in) :: n_energies
            type(tsrls_spectra_options), intent(in), optional :: options
            integer(c_int8_t), intent(in), optional :: mask(*)
            real(c_double), intent(out) :: tensor(*), dos(*)
            integer(c_int) :: tsrls_band_velocity_dos_2d
        end function tsrls_band_velocity_dos_2d

        function tsrls_band_velocity_dos_1d(bands, energies, n_energies, &
                                            options, mask, tensor, dos) &
            bind(c, name="tsrls_band_velocity_dos_1d")
            import :: c_int, c_int8_t, c_int64_t, c_double, &
                tsrls_band_grid_1d, tsrls_spectra_options
            implicit none
            type(tsrls_band_grid_1d), intent(in) :: bands
            real(c_double), intent(in) :: energies(*)
            integer(c_int64_t), value, intent(in) :: n_energies
            type(tsrls_spectra_options), intent(in), optional :: options
            integer(c_int8_t), intent(in), optional :: mask(*)
            real(c_double), intent(out) :: tensor(*), dos(*)
            integer(c_int) :: tsrls_band_velocity_dos_1d
        end function tsrls_band_velocity_dos_1d

        function tsrls_symmetry_from_cell(lattice, positions, n_atoms, &
                                          numbers, symprec, out) &
            bind(c, name="tsrls_symmetry_from_cell")
            import :: c_int, c_int64_t, c_double, c_ptr
            implicit none
            real(c_double), intent(in) :: lattice(*), positions(*)
            integer(c_int64_t), value, intent(in) :: n_atoms
            integer(c_int), intent(in) :: numbers(*)
            real(c_double), value, intent(in) :: symprec
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_symmetry_from_cell
        end function tsrls_symmetry_from_cell

        subroutine tsrls_symmetry_free(symmetry) &
            bind(c, name="tsrls_symmetry_free")
            import :: c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: symmetry
        end subroutine tsrls_symmetry_free

        subroutine tsrls_phonon_options_default(options) &
            bind(c, name="tsrls_phonon_options_default")
            import :: tsrls_phonon_options
            implicit none
            type(tsrls_phonon_options), intent(out) :: options
        end subroutine tsrls_phonon_options_default

        ! symmetry: a handle from tsrls_symmetry_from_cell, or c_null_ptr
        function tsrls_phonon_dos(grid, omega, n, options, symmetry, out) &
            bind(c, name="tsrls_phonon_dos")
            import :: c_int, c_int64_t, c_double, c_ptr, tsrls_phonon_grid, &
                tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid), intent(in) :: grid
            real(c_double), intent(in) :: omega(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), value, intent(in) :: symmetry
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_dos
        end function tsrls_phonon_dos

        function tsrls_phonon_velocity_dos(grid, omega, n, options, symmetry, &
                                           out) &
            bind(c, name="tsrls_phonon_velocity_dos")
            import :: c_int, c_int64_t, c_double, c_ptr, tsrls_phonon_grid, &
                tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid), intent(in) :: grid
            real(c_double), intent(in) :: omega(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), value, intent(in) :: symmetry
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_velocity_dos
        end function tsrls_phonon_velocity_dos

        function tsrls_phonon_velocity_dos_1d(grid, omega, n, options, out) &
            bind(c, name="tsrls_phonon_velocity_dos_1d")
            import :: c_int, c_int64_t, c_double, c_ptr, tsrls_phonon_grid_1d, &
                tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid_1d), intent(in) :: grid
            real(c_double), intent(in) :: omega(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_velocity_dos_1d
        end function tsrls_phonon_velocity_dos_1d

        function tsrls_phonon_velocity_dos_2d(grid, omega, n, options, out) &
            bind(c, name="tsrls_phonon_velocity_dos_2d")
            import :: c_int, c_int64_t, c_double, c_ptr, tsrls_phonon_grid_2d, &
                tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid_2d), intent(in) :: grid
            real(c_double), intent(in) :: omega(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_velocity_dos_2d
        end function tsrls_phonon_velocity_dos_2d

        function tsrls_phonon_greens(grid, w, n, options, symmetry, out) &
            bind(c, name="tsrls_phonon_greens")
            import :: c_int, c_int64_t, c_double, c_ptr, tsrls_phonon_grid, &
                tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid), intent(in) :: grid
            real(c_double), intent(in) :: w(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), value, intent(in) :: symmetry
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_greens
        end function tsrls_phonon_greens

        function tsrls_phonon_pdos(grid, omega, n, options, symmetry, out) &
            bind(c, name="tsrls_phonon_pdos")
            import :: c_int, c_int64_t, c_double, c_ptr, tsrls_phonon_grid, &
                tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid), intent(in) :: grid
            real(c_double), intent(in) :: omega(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), value, intent(in) :: symmetry
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_pdos
        end function tsrls_phonon_pdos

        function tsrls_phonon_greens_matrix(grid, w, n, supercell, options, &
                                            symmetry, out) &
            bind(c, name="tsrls_phonon_greens_matrix")
            import :: c_int, c_int64_t, c_double, c_ptr, tsrls_phonon_grid, &
                tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid), intent(in) :: grid
            real(c_double), intent(in) :: w(*)
            integer(c_int64_t), value, intent(in) :: n
            integer(c_int), intent(in) :: supercell(3)
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), value, intent(in) :: symmetry
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_greens_matrix
        end function tsrls_phonon_greens_matrix

        function tsrls_phonon_delta_weights(grid, w, n, options, symmetry, &
                                            out) &
            bind(c, name="tsrls_phonon_delta_weights")
            import :: c_int, c_int64_t, c_double, c_ptr, tsrls_phonon_grid, &
                tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid), intent(in) :: grid
            real(c_double), intent(in) :: w(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), value, intent(in) :: symmetry
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_delta_weights
        end function tsrls_phonon_delta_weights

        function tsrls_phonon_dos_1d(grid, omega, n, options, out) &
            bind(c, name="tsrls_phonon_dos_1d")
            import :: c_int, c_int64_t, c_double, c_ptr, &
                tsrls_phonon_grid_1d, tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid_1d), intent(in) :: grid
            real(c_double), intent(in) :: omega(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_dos_1d
        end function tsrls_phonon_dos_1d

        function tsrls_phonon_greens_1d(grid, w, n, options, out) &
            bind(c, name="tsrls_phonon_greens_1d")
            import :: c_int, c_int64_t, c_double, c_ptr, &
                tsrls_phonon_grid_1d, tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid_1d), intent(in) :: grid
            real(c_double), intent(in) :: w(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_greens_1d
        end function tsrls_phonon_greens_1d

        function tsrls_phonon_dos_2d(grid, omega, n, options, out) &
            bind(c, name="tsrls_phonon_dos_2d")
            import :: c_int, c_int64_t, c_double, c_ptr, &
                tsrls_phonon_grid_2d, tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid_2d), intent(in) :: grid
            real(c_double), intent(in) :: omega(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_dos_2d
        end function tsrls_phonon_dos_2d

        function tsrls_phonon_greens_2d(grid, w, n, options, out) &
            bind(c, name="tsrls_phonon_greens_2d")
            import :: c_int, c_int64_t, c_double, c_ptr, &
                tsrls_phonon_grid_2d, tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid_2d), intent(in) :: grid
            real(c_double), intent(in) :: w(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_greens_2d
        end function tsrls_phonon_greens_2d

        function tsrls_phonon_pdos_1d(grid, omega, n, options, out) &
            bind(c, name="tsrls_phonon_pdos_1d")
            import :: c_int, c_int64_t, c_double, c_ptr, &
                tsrls_phonon_grid_1d, tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid_1d), intent(in) :: grid
            real(c_double), intent(in) :: omega(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_pdos_1d
        end function tsrls_phonon_pdos_1d

        function tsrls_phonon_greens_matrix_1d(grid, w, n, supercell, options, &
                                               out) &
            bind(c, name="tsrls_phonon_greens_matrix_1d")
            import :: c_int, c_int64_t, c_double, c_ptr, &
                tsrls_phonon_grid_1d, tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid_1d), intent(in) :: grid
            real(c_double), intent(in) :: w(*)
            integer(c_int64_t), value, intent(in) :: n
            integer(c_int), value, intent(in) :: supercell
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_greens_matrix_1d
        end function tsrls_phonon_greens_matrix_1d

        function tsrls_phonon_delta_weights_1d(grid, w, n, options, out) &
            bind(c, name="tsrls_phonon_delta_weights_1d")
            import :: c_int, c_int64_t, c_double, c_ptr, &
                tsrls_phonon_grid_1d, tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid_1d), intent(in) :: grid
            real(c_double), intent(in) :: w(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_delta_weights_1d
        end function tsrls_phonon_delta_weights_1d

        function tsrls_phonon_pdos_2d(grid, omega, n, options, out) &
            bind(c, name="tsrls_phonon_pdos_2d")
            import :: c_int, c_int64_t, c_double, c_ptr, &
                tsrls_phonon_grid_2d, tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid_2d), intent(in) :: grid
            real(c_double), intent(in) :: omega(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_pdos_2d
        end function tsrls_phonon_pdos_2d

        function tsrls_phonon_greens_matrix_2d(grid, w, n, supercell, options, &
                                               out) &
            bind(c, name="tsrls_phonon_greens_matrix_2d")
            import :: c_int, c_int64_t, c_double, c_ptr, &
                tsrls_phonon_grid_2d, tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid_2d), intent(in) :: grid
            real(c_double), intent(in) :: w(*)
            integer(c_int64_t), value, intent(in) :: n
            integer(c_int), intent(in) :: supercell(2)
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_greens_matrix_2d
        end function tsrls_phonon_greens_matrix_2d

        function tsrls_phonon_delta_weights_2d(grid, w, n, options, out) &
            bind(c, name="tsrls_phonon_delta_weights_2d")
            import :: c_int, c_int64_t, c_double, c_ptr, &
                tsrls_phonon_grid_2d, tsrls_phonon_options
            implicit none
            type(tsrls_phonon_grid_2d), intent(in) :: grid
            real(c_double), intent(in) :: w(*)
            integer(c_int64_t), value, intent(in) :: n
            type(tsrls_phonon_options), intent(in), optional :: options
            type(c_ptr), intent(out) :: out
            integer(c_int) :: tsrls_phonon_delta_weights_2d
        end function tsrls_phonon_delta_weights_2d

        subroutine tsrls_phonon_result_free(result) &
            bind(c, name="tsrls_phonon_result_free")
            import :: c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
        end subroutine tsrls_phonon_result_free

        function tsrls_phonon_result_n_channels(result) &
            bind(c, name="tsrls_phonon_result_n_channels")
            import :: c_int64_t, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
            integer(c_int64_t) :: tsrls_phonon_result_n_channels
        end function tsrls_phonon_result_n_channels

        function tsrls_phonon_result_channel(result, c, bands) &
            bind(c, name="tsrls_phonon_result_channel")
            import :: c_int64_t, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
            integer(c_int64_t), value, intent(in) :: c
            integer(c_int64_t), intent(out) :: bands(*)
            integer(c_int64_t) :: tsrls_phonon_result_channel
        end function tsrls_phonon_result_channel

        function tsrls_phonon_result_dos(result, n, dos) &
            bind(c, name="tsrls_phonon_result_dos")
            import :: c_int, c_double, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
            real(c_double), intent(out), optional :: n(*), dos(*)
            integer(c_int) :: tsrls_phonon_result_dos
        end function tsrls_phonon_result_dos

        function tsrls_phonon_result_velocity_dos(result, tensor, dos) &
            bind(c, name="tsrls_phonon_result_velocity_dos")
            import :: c_int, c_double, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
            real(c_double), intent(out), optional :: tensor(*), dos(*)
            integer(c_int) :: tsrls_phonon_result_velocity_dos
        end function tsrls_phonon_result_velocity_dos

        function tsrls_phonon_result_greens(result, re_g, im_g) &
            bind(c, name="tsrls_phonon_result_greens")
            import :: c_int, c_double, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
            real(c_double), intent(out), optional :: re_g(*), im_g(*)
            integer(c_int) :: tsrls_phonon_result_greens
        end function tsrls_phonon_result_greens

        function tsrls_phonon_result_pdos(result, pdos) &
            bind(c, name="tsrls_phonon_result_pdos")
            import :: c_int, c_double, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
            real(c_double), intent(out) :: pdos(*)
            integer(c_int) :: tsrls_phonon_result_pdos
        end function tsrls_phonon_result_pdos

        function tsrls_phonon_result_matrix_dim(result) &
            bind(c, name="tsrls_phonon_result_matrix_dim")
            import :: c_int64_t, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
            integer(c_int64_t) :: tsrls_phonon_result_matrix_dim
        end function tsrls_phonon_result_matrix_dim

        ! gamma_pv, gamma_delta: n * dim * dim interleaved complex numbers
        ! (e.g. c_loc of a complex(c_double_complex) array), or c_null_ptr
        function tsrls_phonon_result_greens_matrix(result, gamma_pv, &
                                                   gamma_delta) &
            bind(c, name="tsrls_phonon_result_greens_matrix")
            import :: c_int, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result, gamma_pv, gamma_delta
            integer(c_int) :: tsrls_phonon_result_greens_matrix
        end function tsrls_phonon_result_greens_matrix

        function tsrls_phonon_result_n_delta_weights(result) &
            bind(c, name="tsrls_phonon_result_n_delta_weights")
            import :: c_int64_t, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
            integer(c_int64_t) :: tsrls_phonon_result_n_delta_weights
        end function tsrls_phonon_result_n_delta_weights

        ! value: interleaved complex numbers (e.g. c_loc of a
        ! complex(c_double_complex) array), or c_null_ptr
        function tsrls_phonon_result_delta_weights(result, start, node, row, &
                                                   col, value) &
            bind(c, name="tsrls_phonon_result_delta_weights")
            import :: c_int, c_int64_t, c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
            integer(c_int64_t), intent(out), optional :: start(*), node(*), &
                                                         row(*), col(*)
            type(c_ptr), value, intent(in) :: value
            integer(c_int) :: tsrls_phonon_result_delta_weights
        end function tsrls_phonon_result_delta_weights

        function tsrls_phonon_result_summary(result) &
            bind(c, name="tsrls_phonon_result_summary")
            import :: c_ptr
            implicit none
            type(c_ptr), value, intent(in) :: result
            type(c_ptr) :: tsrls_phonon_result_summary
        end function tsrls_phonon_result_summary

        function tsrls_reduced_gradients(n, omega, v, d, b, out) &
            bind(c, name="tsrls_reduced_gradients")
            import :: c_int, c_int64_t, c_double
            implicit none
            integer(c_int64_t), value, intent(in) :: n
            real(c_double), intent(in) :: omega(*), v(*), b(*)
            integer(c_int), value, intent(in) :: d
            real(c_double), intent(out) :: out(*)
            integer(c_int) :: tsrls_reduced_gradients
        end function tsrls_reduced_gradients

        function tsrls_reduced_velocity_matrices(n, n_bands, cartesian, d, b, &
                                                 out) &
            bind(c, name="tsrls_reduced_velocity_matrices")
            import :: c_int, c_int64_t, c_double, c_double_complex
            implicit none
            integer(c_int64_t), value, intent(in) :: n, n_bands
            complex(c_double_complex), intent(in) :: cartesian(*)
            integer(c_int), value, intent(in) :: d
            real(c_double), intent(in) :: b(*)
            complex(c_double_complex), intent(out) :: out(*)
            integer(c_int) :: tsrls_reduced_velocity_matrices
        end function tsrls_reduced_velocity_matrices

        function tsrls_zone_section(q0, d, G, shape, points) &
            bind(c, name="tsrls_zone_section")
            import :: c_int, c_int64_t, c_double
            implicit none
            real(c_double), intent(in) :: q0(3)
            integer(c_int), value, intent(in) :: d
            integer(c_int), intent(in) :: G(*)
            integer(c_int64_t), intent(in) :: shape(*)
            real(c_double), intent(out) :: points(*)
            integer(c_int) :: tsrls_zone_section
        end function tsrls_zone_section

        function tsrls_section_vectors(d, G, B, out) &
            bind(c, name="tsrls_section_vectors")
            import :: c_int, c_double
            implicit none
            integer(c_int), value, intent(in) :: d
            integer(c_int), intent(in) :: G(*)
            real(c_double), intent(in) :: B(*)
            real(c_double), intent(out) :: out(*)
            integer(c_int) :: tsrls_section_vectors
        end function tsrls_section_vectors
    end interface

    interface
        function c_strlen(s) bind(c, name="strlen")
            import :: c_ptr, c_size_t
            implicit none
            type(c_ptr), value, intent(in) :: s
            integer(c_size_t) :: c_strlen
        end function c_strlen
    end interface

contains

    !> A copy of the NUL-terminated C string at s ("" for a null pointer).
    function c_string(s) result(f)
        type(c_ptr), intent(in) :: s
        character(:), allocatable :: f
        character(kind=c_char), pointer :: chars(:)
        integer :: i, n

        if (.not. c_associated(s)) then
            f = ""
            return
        end if
        n = int(c_strlen(s))
        call c_f_pointer(s, chars, [n])
        allocate (character(n) :: f)
        do i = 1, n
            f(i:i) = chars(i)
        end do
    end function c_string

end module tres_serols_c
