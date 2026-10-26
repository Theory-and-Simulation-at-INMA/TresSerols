!> The Fortran interface of libtres_serols.
!>
!> Arrays are taken in their natural Fortran order and read in place (a
!> non-contiguous section is copied by the compiler first):
!> - values(Na, Nb, Nc, n_bands): E_b at node (i-1)/Na, (j-1)/Nb, (k-1)/Nc
!> - gradients(3, Na, Nb, Nc, n_bands): dE_b/du_a (reduced coordinates)
!>
!> and for phonons (W = omega^2 as the values, n = n_bands), optionally
!> - eigenvectors(n, n, Na, Nb, Nc): column (:, b, i, j, k) is band b's
!>   eigenvector at node (i, j, k), in a gauge periodic in reduced
!>   coordinates
!> - velocities(n, n, 3, Na, Nb, Nc): (:, :, a, i, j, k) is U^H (dD/du_a) U
!>   there, U = eigenvectors(:, :, i, j, k)
!>
!> Results are (energy, band) or (energy, channel): each spectrum is
!> contiguous. Indices (bands, channels, modes) are 1-based.
!>
!> Errors: every procedure that can fail takes optional stat and errmsg,
!> as the intrinsic allocate does. With stat present, a failure sets it to
!> a nonzero code (tsrls_invalid_input, tsrls_error, tsrls_out_of_memory) and
!> errmsg to its description, and the outputs are left unallocated; with
!> stat absent, a failure stops the program (error stop) with the
!> description. On success stat = 0 and errmsg = "".
module tres_serols
    use, intrinsic :: iso_c_binding, only: c_double, c_double_complex, c_int, c_int8_t, c_int64_t, c_loc, c_ptr, &
                                                                              c_null_ptr, c_associated
    use tres_serols_c
    implicit none
    private

    public :: tsrls_ok, tsrls_invalid_input, tsrls_error, tsrls_out_of_memory
    public :: version
    public :: spectra_options_t, band_dos, band_greens, band_delta_weights, &
              band_delta_weights_result_t, band_velocity_dos
    public :: three_phonon_options_t, three_phonon_weights_result_t, &
              three_phonon_weights, three_phonon_integrator_t

    !> The band paths, for a three-dimensional grid (values(Na, Nb, Nc,
    !> n_bands), gradients(3, Na, Nb, Nc, n_bands)), a two-dimensional one
    !> (values(Na, Nb, n_bands), gradients(2, Na, Nb, n_bands)) or a
    !> one-dimensional one (values(N, n_bands), gradients(N, n_bands)).
    interface band_dos
        module procedure band_dos_3d, band_dos_2d, band_dos_1d
    end interface band_dos
    interface band_greens
        module procedure band_greens_3d, band_greens_2d, band_greens_1d
    end interface band_greens
    interface band_velocity_dos
        module procedure band_velocity_dos_3d, band_velocity_dos_2d, &
            band_velocity_dos_1d
    end interface band_velocity_dos
    interface band_delta_weights
        module procedure band_delta_weights_3d, band_delta_weights_2d
    end interface band_delta_weights
    interface three_phonon_weights
        module procedure three_phonon_weights_3d, three_phonon_weights_2d
    end interface three_phonon_weights

    !> The phonon DOS and Green's-function paths, for a three-dimensional
    !> grid, a two-dimensional one (values(Na, Nb, n_bands), gradients(2, Na, Nb,
    !> n_bands), offset(2) the reduced coordinates of node (1, 1)) or a
    !> one-dimensional one (values(N, n_bands), gradients(N, n_bands),
    !> offset the reduced position of node 1).
    interface phonon_dos
        module procedure phonon_dos_3d, phonon_dos_2d, phonon_dos_1d
    end interface phonon_dos
    interface phonon_velocity_dos
        module procedure phonon_velocity_dos_3d, phonon_velocity_dos_2d, &
            phonon_velocity_dos_1d
    end interface phonon_velocity_dos
    interface phonon_greens
        module procedure phonon_greens_3d, phonon_greens_2d, phonon_greens_1d
    end interface phonon_greens
    interface phonon_pdos
        module procedure phonon_pdos_3d, phonon_pdos_2d, phonon_pdos_1d
    end interface phonon_pdos
    interface phonon_greens_matrix
        module procedure phonon_greens_matrix_3d, phonon_greens_matrix_2d, &
            phonon_greens_matrix_1d
    end interface phonon_greens_matrix
    interface phonon_delta_weights
        module procedure phonon_delta_weights_3d, phonon_delta_weights_2d, &
            phonon_delta_weights_1d
    end interface phonon_delta_weights
    public :: phonon_options_t, crystal_symmetry_t, phonon_channel_t, phonon_run_t, &
              phonon_dos_result_t, phonon_greens_result_t, phonon_pdos_result_t, &
              phonon_greens_matrix_result_t, phonon_delta_weights_result_t
    public :: phonon_velocity_dos, phonon_velocity_dos_result_t
    public :: phonon_dos, phonon_greens, phonon_pdos, phonon_greens_matrix, &
              phonon_delta_weights
    public :: reduced_gradients, reduced_velocity_matrices, zone_section, &
              section_vectors

    !> Options of band_dos and band_greens.
    type :: spectra_options_t
        !> the depth of the cubes' subdivision
        integer :: max_depth = 6
        real(c_double) :: volume_prefactor = 1
        !> states per band and wave vector
        real(c_double) :: degeneracy = 1
        !> 0: OpenMP's default
        integer :: num_threads = 0
    end type spectra_options_t

    !> band_delta_weights: the quadrature weights of delta(E - E_b) at the
    !> nodes, with no smearing. The entries of energy w are first(w) ..
    !> first(w + 1) - 1, sorted by band and node; entry e is the weight of
    !> band bands(e) at node nodes(:, e) = (i, j, k) ((i, j) on a
    !> two-dimensional grid), so that for any f_b interpolated trilinearly
    !> (bilinearly) between the nodes
    !>   int f_b(k) delta(E_w - E_b(k)) d^3k (d^2k)
    !>     = sum over the entries e of w with bands(e) = b of
    !>       weights(e) f_b(nodes(:, e)).
    type :: band_delta_weights_result_t
        integer, allocatable :: first(:), nodes(:, :), bands(:)
        real(c_double), allocatable :: weights(:)
    end type band_delta_weights_result_t

    !> Options of three_phonon_weights (the defaults of the C library).
    type :: three_phonon_options_t
        !> the depth of the cubes' subdivision
        integer :: max_depth = 6
        !> radial panels of the pyramids around a cone
        integer :: cone_panels = 10
        real(c_double) :: volume_prefactor = 1
        !> 0: OpenMP's default
        integer :: num_threads = 0
        !> two dimensions only: the flexural acoustic bands (a layer's ZA, 1),
        !> modelled with no terms of degree 2
        integer :: n_flexural = 0
        !> two dimensions only, three_phonon_weights: the acoustic model's
        !> window, in steps around Gamma (the integrator takes it from the
        !> shape of acoustic_velocities)
        integer :: gamma_acoustic_radius = 2
    end type three_phonon_options_t

    !> three_phonon_weights: the quadrature weights of delta(omega -
    !> E_jk(q')), E_jk(q') = omega_k(q + s q') - s omega_j(q'), at the nodes
    !> q', with no smearing. The entries of frequency w are first(w) ..
    !> first(w + 1) - 1, sorted by bands and node; entry e is the weight of
    !> the second phonon of band bands(1, e) at node nodes(:, e) = (i, j, k)
    !> and the third of band bands(2, e) at q + s q', so that for any f_jk
    !> interpolated trilinearly between the nodes
    !>   int f_jk(q') delta(omega_w - E_jk(q')) d^3q'
    !>     = sum over the entries e of w with bands(:, e) = (j, k) of
    !>       weights(e) f_jk(nodes(:, e)).
    !> Also the cells around the cones (built, and integrated) and the
    !> relative RMS misfit of the acoustic block's model.
    type :: three_phonon_weights_result_t
        integer, allocatable :: first(:), nodes(:, :), bands(:, :)
        real(c_double), allocatable :: weights(:)
        integer(c_int64_t) :: n_cone_cells = 0, n_cone_cells_integrated = 0
        real(c_double) :: model_residual = 0
    end type three_phonon_weights_result_t

    !> The grid prepared once for many incoming nodes and signs (the
    !> frequencies, their patches and the acoustic models): `init` sets it
    !> up from a three- or two-dimensional grid (generic by the rank of the
    !> arrays) and the acoustic velocity blocks around Gamma, `weights`
    !> answers a query as three_phonon_weights (q of the grid's dimension),
    !> `free` releases it (also on finalization). It cannot be copied once
    !> set.
    type :: three_phonon_integrator_t
        private
        ! allocated while set; the size of grid_shape is the dimension
        type(c_ptr), allocatable :: handle
        integer, allocatable :: grid_shape(:)
    contains
        procedure, private :: integrator_init, integrator_init_2d
        generic :: init => integrator_init, integrator_init_2d
        procedure :: weights => integrator_weights
        procedure :: free => integrator_free
        procedure :: is_set => integrator_is_set
        procedure, private :: integrator_assign
        generic :: assignment(=) => integrator_assign
        final :: integrator_final
    end type three_phonon_integrator_t

    !> Options of the phonon paths (the defaults of the C library).
    type :: phonon_options_t
        !> octant subdivision depth: per-band cubes, pair cubes, acoustic
        !> block
        integer :: max_depth = 6
        integer :: pair_max_depth = 1
        integer :: acoustic_max_depth = 2
        !> detection of touching bands
        real(c_double) :: alpha = 1
        integer :: max_point_span = 5
        !> a block's cube keeps its treatment only if the block's subspace
        !> turns by less than acos(min_overlap) between adjacent nodes
        real(c_double) :: min_overlap = 0.5_c_double
        real(c_double) :: volume_prefactor = 1
        !> 0: OpenMP's default
        integer :: num_threads = 0
        !> finite-difference order (2 or 4) for the blocks' gradients
        !> without velocities
        integer :: fd_order = 4
        !> the pair treatment only for the pairs (p, p + 1) with p in
        !> allowed_pairs; unallocated: any pair
        integer, allocatable :: allowed_pairs(:)
        integer :: symmetry_dilate = 0
        integer :: dof_per_atom = 3
        !> the acoustic treatment at Gamma: patches up to this many cubes
        !> from Gamma (< 2: the model's box only); negative: off
        integer :: gamma_acoustic_radius = -1
        !> projected paths: memory for the per-node weights held at once
        real(c_double) :: projected_memory_mb = 512
        !> one and two dimensions only: the flexural acoustic bands, whose
        !> model at Gamma has no q**2 term (needs gamma_acoustic_radius);
        !> unallocated: none
        integer, allocatable :: flexural_bands(:)
        !> instead of flexural_bands: this many acoustic bands are flexural,
        !> those growing fastest next to Gamma (1 for a layer, 2 for a tube)
        integer :: n_flexural = 0
    end type phonon_options_t

    !> A crystal's symmetry (from spglib), for detecting where bands touch.
    !> Set up with init; released by free or when it goes out of scope. It
    !> cannot be copied (assignment stops the program): pass it by argument.
    type :: crystal_symmetry_t
        private
        ! allocated while set (an allocatable component needs no default
        ! initialization, which compilers finalize under Fortran 2008)
        type(c_ptr), allocatable :: handle
    contains
        procedure :: init => symmetry_init
        procedure :: free => symmetry_free
        procedure :: is_set => symmetry_is_set
        procedure, private :: symmetry_assign
        generic :: assignment(=) => symmetry_assign
        final :: symmetry_final
    end type crystal_symmetry_t

    !> The bands integrated together: one band, a touching pair, or the
    !> acoustic bands at Gamma.
    type :: phonon_channel_t
        integer, allocatable :: bands(:)
    end type phonon_channel_t

    !> What every phonon path returns besides its values.
    type :: phonon_run_t
        !> sorted by (lowest band, size)
        type(phonon_channel_t), allocatable :: channels(:)
        !> the diagnosis, the plan, the symmetry contacts and any warnings
        character(:), allocatable :: summary
    end type phonon_run_t

    !> phonon_dos: N(omega) and g(omega), (n_omega, n_channels) each.
    type, extends(phonon_run_t) :: phonon_dos_result_t
        real(c_double), allocatable :: n(:, :), dos(:, :)
    contains
        procedure :: total_n => dos_total_n
        procedure :: total_dos => dos_total_dos
    end type phonon_dos_result_t

    !> phonon_velocity_dos: per channel the symmetric tensor M_ab(omega) =
    !> sum over the channel's modes of int (d omega/du_a)(d omega/du_b)
    !> delta(omega - omega_lambda) d^3u in reduced coordinates, tensor(3, 3,
    !> n_omega, n_channels), and g(omega) from the same points, dos(n_omega,
    !> n_channels). The Cartesian tensor in grad_k omega is A^T M A /
    !> (2 pi)^2, with the direct lattice vectors as the rows of A.
    type, extends(phonon_run_t) :: phonon_velocity_dos_result_t
        real(c_double), allocatable :: tensor(:, :, :, :), dos(:, :)
    end type phonon_velocity_dos_result_t

    !> phonon_greens: Re G(W) and Im G(W), (n_W, n_channels) each.
    type, extends(phonon_run_t) :: phonon_greens_result_t
        real(c_double), allocatable :: re_g(:, :), im_g(:, :)
    contains
        procedure :: total_re_g => greens_total_re_g
        procedure :: total_im_g => greens_total_im_g
    end type phonon_greens_result_t

    !> phonon_pdos: per mode (a row of the eigenvectors), the DOS weighted
    !> by |U(mode, b)|^2, (n_omega, n_modes).
    type, extends(phonon_run_t) :: phonon_pdos_result_t
        real(c_double), allocatable :: pdos(:, :)
    end type phonon_pdos_result_t

    !> phonon_greens_matrix: G = (W - D)^-1 between the modes of the
    !> supercell, G = gamma_pv - i pi gamma_delta, both Hermitian, (dim,
    !> dim, n_W) with dim = n_bands * product(supercell).
    type, extends(phonon_run_t) :: phonon_greens_matrix_result_t
        complex(c_double_complex), allocatable :: gamma_pv(:, :, :), &
                                                  gamma_delta(:, :, :)
    end type phonon_greens_matrix_result_t

    !> phonon_delta_weights: the one-cell gamma_pv and gamma_delta (n_bands,
    !> n_bands, n_W), and the quadrature weights of delta(W - D) at the
    !> nodes, with no smearing. The entries of energy w are first(w) ..
    !> first(w + 1) - 1; entry e is element (bands(1, e), bands(2, e)) of the
    !> Hermitian band-space matrix Wt at node nodes(:, e) = (i, j, k) ((i,
    !> j) in two dimensions, (i) in one, where only diagonal entries
    !> appear), in the basis of that node's eigenvectors U, so that for any
    !> matrix A
    !> interpolated trilinearly between the nodes
    !>   int Tr[A(q) delta(W - D(q))] d^3q
    !>     = sum_e weights(e) (U^H A U)(bands(2, e), bands(1, e))
    !> (U and A at node nodes(:, e)); gamma_delta = sum_e weights(e)
    !> U(:, bands(1, e)) U(:, bands(2, e))^H.
    type, extends(phonon_run_t) :: phonon_delta_weights_result_t
        complex(c_double_complex), allocatable :: gamma_pv(:, :, :), &
                                                  gamma_delta(:, :, :)
        integer, allocatable :: first(:), nodes(:, :), bands(:, :)
        complex(c_double_complex), allocatable :: weights(:)
    end type phonon_delta_weights_result_t

    ! the band paths, by what they compute
    integer, parameter :: band_dos_path = 1, band_greens_path = 2, &
                          band_velocity_path = 3

    ! the phonon paths, by what they compute
    integer, parameter :: path_dos = 1, path_greens = 2, path_pdos = 3, &
                          path_greens_matrix = 4, path_delta_weights = 5, &
                          path_velocity_dos = 6

contains

    !> The library version, e.g. "0.6.0".
    function version()
        character(:), allocatable :: version
        version = c_string(tsrls_version())
    end function version

    !> The DOS path: per band, N(E) and g(E) at the energies, each
    !> (size(energies), n_bands). mask(Na, Nb, Nc, n_bands), if present,
    !> selects the (cube, band) pairs integrated (cube (i, j, k): the one
    !> with node (i, j, k) as its lowest corner).
    subroutine band_dos_3d(values, gradients, energies, n, dos, options, &
                           mask, &
                           stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        real(c_double), intent(in), contiguous :: energies(:)
        real(c_double), allocatable, intent(out) :: n(:, :), dos(:, :)
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :, :, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        real(c_double), allocatable :: out1(:, :), out2(:, :)
        integer(c_int) :: status

        call band_call(values, gradients, energies, options, mask, band_dos_path, &
                       out1, out2, status, stat, errmsg)
        if (status == tsrls_ok) then
            call move_alloc(out1, n)
            call move_alloc(out2, dos)
        end if
    end subroutine band_dos_3d

    !> The Green's-function path: per band, Re G(E) and Im G(E) = -pi g(E),
    !> each (size(energies), n_bands); mask as for band_dos.
    subroutine band_greens_3d(values, gradients, energies, re_g, im_g, &
                              options, &
                              mask, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        real(c_double), intent(in), contiguous :: energies(:)
        real(c_double), allocatable, intent(out) :: re_g(:, :), im_g(:, :)
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :, :, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        real(c_double), allocatable :: out1(:, :), out2(:, :)
        integer(c_int) :: status

        call band_call(values, gradients, energies, options, mask, band_greens_path, &
                       out1, out2, status, stat, errmsg)
        if (status == tsrls_ok) then
            call move_alloc(out1, re_g)
            call move_alloc(out2, im_g)
        end if
    end subroutine band_greens_3d

    !> The delta-function weights of the bands at the nodes, at the
    !> energies (see band_delta_weights_result_t), on a three-dimensional
    !> grid; mask as for band_dos.
    subroutine band_delta_weights_3d(values, gradients, energies, result, &
                                     options, mask, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        real(c_double), intent(in), contiguous :: energies(:)
        type(band_delta_weights_result_t), intent(out) :: result
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :, :, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(tsrls_band_grid) :: grid
        type(tsrls_spectra_options) :: c_options
        integer(c_int8_t), allocatable :: c_mask(:, :, :, :)
        integer(c_int64_t), allocatable :: node(:)
        integer(c_int64_t) :: n_e, nb, nc, e
        integer(c_int) :: status
        type(c_ptr) :: h

        status = band_grid(values, gradients, grid, stat, errmsg)
        if (status /= tsrls_ok) return
        if (present(mask)) then
            if (any(shape(mask) /= shape(values))) then
                status = fail(tsrls_invalid_input, &
                              "mask must have the shape of values", &
                              stat, errmsg)
                return
            end if
            c_mask = row_major_mask(mask)
        end if
        c_options = spectra_options_c(options)
        n_e = size(energies, kind=c_int64_t)
        if (allocated(c_mask)) then
            status = tsrls_band_delta_weights(grid, energies, n_e, c_options, &
                                              c_mask, h)
        else
            status = tsrls_band_delta_weights(grid, energies, n_e, c_options, &
                                              out=h)
        end if
        if (finish(status, stat, errmsg) /= tsrls_ok) return
        status = read_band_weights(h, n_e, result, node, stat, errmsg)
        if (status /= tsrls_ok) return
        ! 1-based: C's flat node index (i Nb + j) Nc + k
        nb = size(values, 2)
        nc = size(values, 3)
        allocate (result%nodes(3, size(node)))
        do e = 1, size(node)
            result%nodes(:, e) = int([node(e) / (nb * nc), &
                                      modulo(node(e) / nc, nb), &
                                      modulo(node(e), nc)]) + 1
        end do
    end subroutine band_delta_weights_3d

    !> The delta-function weights on a two-dimensional grid (values(Na, Nb,
    !> n_bands), gradients(2, Na, Nb, n_bands)): nodes(:, e) = (i, j); mask
    !> as for band_dos_2d.
    subroutine band_delta_weights_2d(values, gradients, energies, result, &
                                     options, mask, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        real(c_double), intent(in), contiguous :: energies(:)
        type(band_delta_weights_result_t), intent(out) :: result
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(tsrls_band_grid_2d) :: grid
        type(tsrls_spectra_options) :: c_options
        integer(c_int8_t), allocatable :: c_mask(:, :, :)
        integer(c_int64_t), allocatable :: node(:)
        integer(c_int64_t) :: n_e, nb, e
        integer(c_int) :: status
        type(c_ptr) :: h

        status = band_grid_2d(values, gradients, mask, grid, c_mask, stat, &
                              errmsg)
        if (status /= tsrls_ok) return
        c_options = spectra_options_c(options)
        n_e = size(energies, kind=c_int64_t)
        if (allocated(c_mask)) then
            status = tsrls_band_delta_weights_2d(grid, energies, n_e, &
                                                 c_options, c_mask, h)
        else
            status = tsrls_band_delta_weights_2d(grid, energies, n_e, &
                                                 c_options, out=h)
        end if
        if (finish(status, stat, errmsg) /= tsrls_ok) return
        status = read_band_weights(h, n_e, result, node, stat, errmsg)
        if (status /= tsrls_ok) return
        ! 1-based: C's flat node index i Nb + j
        nb = size(values, 2)
        allocate (result%nodes(2, size(node)))
        do e = 1, size(node)
            result%nodes(:, e) = int([node(e) / nb, modulo(node(e), nb)]) + 1
        end do
    end subroutine band_delta_weights_2d

    !> The delta-function weights of the three-phonon processes of the
    !> incoming node q = (i, j, k) with sign +1 (absorption) or -1
    !> (emission), at the frequencies omega (see
    !> three_phonon_weights_result_t). The grid as for the phonon paths
    !> (W = omega^2 as the values), with the eigenvectors and the velocity
    !> matrices, on a grid through Gamma (offset).
    subroutine three_phonon_weights_3d(values, gradients, eigenvectors, &
                                       velocities, q, sign, omega, result, &
                                       offset, options, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        complex(c_double_complex), intent(in), contiguous, target :: &
            eigenvectors(:, :, :, :, :), velocities(:, :, :, :, :, :)
        integer, intent(in) :: q(3), sign
        real(c_double), intent(in), contiguous :: omega(:)
        type(three_phonon_weights_result_t), intent(out) :: result
        real(c_double), intent(in), optional :: offset(3)
        type(three_phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(tsrls_phonon_grid) :: grid
        integer(c_int64_t) :: n_w
        integer(c_int) :: status
        type(c_ptr) :: h

        status = phonon_grid(values, gradients, eigenvectors, velocities, &
                             offset, grid, stat, errmsg)
        if (status /= tsrls_ok) return
        n_w = size(omega, kind=c_int64_t)
        status = tsrls_three_phonon_weights(grid, int(q - 1, c_int64_t), &
                                            int(sign, c_int), omega, n_w, &
                                            three_phonon_options_c(options), h)
        if (finish(status, stat, errmsg) /= tsrls_ok) return
        status = read_three_phonon_result(h, n_w, shape(values(:, :, :, 1)), &
                                          result, stat, errmsg)
    end subroutine three_phonon_weights_3d

    !> The same on a two-dimensional grid (a layer): values(Na, Nb,
    !> n_bands), gradients(2, Na, Nb, n_bands), eigenvectors(n, n, Na, Nb),
    !> velocities(n, n, 2, Na, Nb), q = (i, j), offset(2), nodes(2, :) in the
    !> result; mirror(n, n), the horizontal mirror's representation on the
    !> modes, makes the composite bands from the bands sorted within its
    !> sectors (the weights still in the grid's band numbering).
    subroutine three_phonon_weights_2d(values, gradients, eigenvectors, &
                                       velocities, q, sign, omega, result, &
                                       offset, options, stat, errmsg, mirror)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        complex(c_double_complex), intent(in), contiguous, target :: &
            eigenvectors(:, :, :, :), velocities(:, :, :, :, :)
        integer, intent(in) :: q(2), sign
        real(c_double), intent(in), contiguous :: omega(:)
        type(three_phonon_weights_result_t), intent(out) :: result
        real(c_double), intent(in), optional :: offset(2)
        type(three_phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        real(c_double), intent(in), contiguous, target, optional :: &
            mirror(:, :)

        type(tsrls_phonon_grid_2d) :: grid
        integer(c_int64_t) :: n_w
        integer(c_int) :: status
        type(c_ptr) :: h

        status = phonon_grid_2d(values, gradients, offset, grid, stat, &
                                errmsg, eigenvectors, velocities, mirror)
        if (status /= tsrls_ok) return
        n_w = size(omega, kind=c_int64_t)
        status = tsrls_three_phonon_weights_2d(grid, int(q - 1, c_int64_t), &
                                               int(sign, c_int), omega, n_w, &
                                               three_phonon_options_c(options), &
                                               h)
        if (finish(status, stat, errmsg) /= tsrls_ok) return
        status = read_three_phonon_result(h, n_w, shape(values(:, :, 1)), &
                                          result, stat, errmsg)
    end subroutine three_phonon_weights_2d

    ! Copies the C result h into result (1-based nodes and bands; nodes(3, :)
    ! or nodes(2, :) by the size of grid_shape, the grid's (Na, Nb[, Nc])) and
    ! releases h.
    function read_three_phonon_result(h, n_w, grid_shape, result, stat, &
                                      errmsg) result(status)
        type(c_ptr), intent(in) :: h
        integer(c_int64_t), intent(in) :: n_w
        integer, intent(in) :: grid_shape(:)
        type(three_phonon_weights_result_t), intent(inout) :: result
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        integer(c_int) :: status

        integer(c_int64_t), allocatable :: start(:), second(:), third(:), &
                                           node(:)
        integer(c_int64_t) :: nnz, e, nb, nc

        nnz = tsrls_three_phonon_result_count(h)
        allocate (start(n_w + 1), second(nnz), third(nnz), node(nnz), &
                  result%weights(nnz))
        status = tsrls_three_phonon_result_get(h, start, second, third, node, &
                                               result%weights)
        if (status == tsrls_ok) &
            status = tsrls_three_phonon_result_stats( &
                     h, result%n_cone_cells, result%n_cone_cells_integrated, &
                     result%model_residual)
        call tsrls_three_phonon_result_free(h)
        status = finish(status, stat, errmsg)
        if (status /= tsrls_ok) then
            deallocate (result%weights)
            return
        end if
        ! 1-based: C's flat node index (i Nb + j) Nc + k, or i Nb + j, and
        ! bands
        result%first = int(start) + 1
        nb = grid_shape(2)
        allocate (result%nodes(size(grid_shape), nnz), result%bands(2, nnz))
        do e = 1, nnz
            if (size(grid_shape) == 3) then
                nc = grid_shape(3)
                result%nodes(:, e) = int([node(e) / (nb * nc), &
                                          modulo(node(e) / nc, nb), &
                                          modulo(node(e), nc)]) + 1
            else
                result%nodes(:, e) = int([node(e) / nb, &
                                          modulo(node(e), nb)]) + 1
            end if
            result%bands(:, e) = int([second(e), third(e)]) + 1
        end do
    end function read_three_phonon_result

    !> Prepare the grid once for many queries (see
    !> three_phonon_integrator_t): values, gradients and eigenvectors as for
    !> three_phonon_weights (no velocity matrices), and
    !> acoustic_velocities(3, 3, 3, 5, 5, 5): element (m, n, a, i, j, k) of
    !> the acoustic block of U^H (dD/du_a) U, in the basis of `eigenvectors`,
    !> at the node Gamma + (i - 3, j - 3, k - 3). The arrays are not needed
    !> afterwards.
    subroutine integrator_init(self, values, gradients, eigenvectors, &
                               acoustic_velocities, offset, options, stat, &
                               errmsg)
        class(three_phonon_integrator_t), intent(inout) :: self
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        complex(c_double_complex), intent(in), contiguous, target :: &
            eigenvectors(:, :, :, :, :), acoustic_velocities(:, :, :, :, :, :)
        real(c_double), intent(in), optional :: offset(3)
        type(three_phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(tsrls_phonon_grid) :: grid
        type(tsrls_three_phonon_options) :: c_options
        type(c_ptr) :: h
        integer(c_int) :: status

        call self%free()
        if (any(shape(acoustic_velocities) /= [3, 3, 3, 5, 5, 5])) then
            status = fail(tsrls_invalid_input, "acoustic_velocities must "// &
                          "have shape (3, 3, 3, 5, 5, 5)", stat, errmsg)
            return
        end if
        status = phonon_grid(values, gradients, eigenvectors, offset=offset, &
                             grid=grid, stat=stat, errmsg=errmsg)
        if (status /= tsrls_ok) return
        c_options = three_phonon_options_c(options)
        ! C's indices (i, j, k, a, m, n)
        status = tsrls_three_phonon_integrator_create( &
                 grid, c_loc(acoustic_velocities), &
                 [27_c_int64_t, 135_c_int64_t, 675_c_int64_t, 9_c_int64_t, &
                  1_c_int64_t, 3_c_int64_t], c_options, h)
        if (finish(status, stat, errmsg) == tsrls_ok) then
            self%handle = h
            self%grid_shape = shape(values(:, :, :, 1))
        end if
    end subroutine integrator_init

    !> Prepare a two-dimensional grid (a layer) once for many queries:
    !> values, gradients, eigenvectors, offset and mirror as for
    !> three_phonon_weights_2d (no velocity matrices), and
    !> acoustic_velocities(3, 3, 2, 2r + 1, 2r + 1), r >= 1: element (m, n,
    !> a, i, j) of the block of the three lowest bands of U^H (dD/du_a) U, in
    !> the basis of `eigenvectors`, at the node Gamma + (i - r - 1, j - r -
    !> 1).
    subroutine integrator_init_2d(self, values, gradients, eigenvectors, &
                                  acoustic_velocities, offset, options, stat, &
                                  errmsg, mirror)
        class(three_phonon_integrator_t), intent(inout) :: self
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        complex(c_double_complex), intent(in), contiguous, target :: &
            eigenvectors(:, :, :, :), acoustic_velocities(:, :, :, :, :)
        real(c_double), intent(in), optional :: offset(2)
        type(three_phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        real(c_double), intent(in), contiguous, target, optional :: &
            mirror(:, :)

        type(tsrls_phonon_grid_2d) :: grid
        type(c_ptr) :: h
        integer(c_int64_t) :: box
        integer(c_int) :: status

        call self%free()
        box = size(acoustic_velocities, 4, c_int64_t)
        if (any(shape(acoustic_velocities, kind=c_int64_t) /= &
                [3_c_int64_t, 3_c_int64_t, 2_c_int64_t, box, box]) .or. &
            modulo(box, 2_c_int64_t) /= 1 .or. box < 3) then
            status = fail(tsrls_invalid_input, "acoustic_velocities must "// &
                          "have shape (3, 3, 2, 2r + 1, 2r + 1), r >= 1", &
                          stat, errmsg)
            return
        end if
        status = phonon_grid_2d(values, gradients, offset, grid, stat, &
                                errmsg, eigenvectors, mirror=mirror)
        if (status /= tsrls_ok) return
        ! C's indices (i, j, a, m, n)
        status = tsrls_three_phonon_integrator_2d_create( &
                 grid, c_loc(acoustic_velocities), box, &
                 [18_c_int64_t, 18 * box, 9_c_int64_t, 1_c_int64_t, &
                  3_c_int64_t], three_phonon_options_c(options), h)
        if (finish(status, stat, errmsg) == tsrls_ok) then
            self%handle = h
            self%grid_shape = shape(values(:, :, 1))
        end if
    end subroutine integrator_init_2d

    !> The weights of the incoming node q = (i, j, k), or (i, j) on a
    !> two-dimensional grid, with sign +1 or -1 at the frequencies omega, as
    !> three_phonon_weights.
    subroutine integrator_weights(self, q, sign, omega, result, stat, errmsg)
        class(three_phonon_integrator_t), intent(in) :: self
        integer, intent(in) :: q(:), sign
        real(c_double), intent(in), contiguous :: omega(:)
        type(three_phonon_weights_result_t), intent(out) :: result
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(c_ptr) :: h
        integer(c_int64_t) :: n_w
        integer(c_int) :: status

        if (.not. allocated(self%handle)) then
            status = fail(tsrls_invalid_input, "the three-phonon "// &
                          "integrator is not set", stat, errmsg)
            return
        end if
        if (size(q) /= size(self%grid_shape)) then
            status = fail(tsrls_invalid_input, "q must have the grid's "// &
                          "dimension", stat, errmsg)
            return
        end if
        n_w = size(omega, kind=c_int64_t)
        if (size(q) == 3) then
            status = tsrls_three_phonon_integrator_weights( &
                     self%handle, int(q - 1, c_int64_t), int(sign, c_int), &
                     omega, n_w, h)
        else
            status = tsrls_three_phonon_integrator_2d_weights( &
                     self%handle, int(q - 1, c_int64_t), int(sign, c_int), &
                     omega, n_w, h)
        end if
        if (finish(status, stat, errmsg) /= tsrls_ok) return
        status = read_three_phonon_result(h, n_w, self%grid_shape, result, &
                                          stat, errmsg)
    end subroutine integrator_weights

    !> Release the integrator (nothing if not set).
    subroutine integrator_free(self)
        class(three_phonon_integrator_t), intent(inout) :: self
        if (allocated(self%handle)) then
            if (size(self%grid_shape) == 3) then
                call tsrls_three_phonon_integrator_free(self%handle)
            else
                call tsrls_three_phonon_integrator_2d_free(self%handle)
            end if
            deallocate (self%handle)
        end if
        if (allocated(self%grid_shape)) deallocate (self%grid_shape)
    end subroutine integrator_free

    logical function integrator_is_set(self)
        class(three_phonon_integrator_t), intent(in) :: self
        integrator_is_set = allocated(self%handle)
    end function integrator_is_set

    ! Only an unset integrator can be assigned (two copies of a set one
    ! would release it twice).
    subroutine integrator_assign(lhs, rhs)
        class(three_phonon_integrator_t), intent(inout) :: lhs
        type(three_phonon_integrator_t), intent(in) :: rhs
        if (allocated(rhs%handle)) &
            error stop "tres_serols: a three_phonon_integrator cannot be copied"
        call lhs%free()
    end subroutine integrator_assign

    subroutine integrator_final(self)
        type(three_phonon_integrator_t), intent(inout) :: self
        call self%free()
    end subroutine integrator_final

    ! The C options of three-phonon processes.
    function three_phonon_options_c(options) result(c_options)
        type(three_phonon_options_t), intent(in), optional :: options
        type(tsrls_three_phonon_options) :: c_options

        call tsrls_three_phonon_options_default(c_options)
        if (present(options)) then
            c_options%max_depth = int(options%max_depth, c_int)
            c_options%cone_panels = int(options%cone_panels, c_int)
            c_options%volume_prefactor = options%volume_prefactor
            c_options%num_threads = int(options%num_threads, c_int)
            c_options%n_flexural = int(options%n_flexural, c_int)
            c_options%gamma_acoustic_radius = &
                int(options%gamma_acoustic_radius, c_int)
        end if
    end function three_phonon_options_c

    !> The DOS path in one dimension: values(N, n_bands) at the nodes u =
    !> (i-1)/N, gradients(N, n_bands) = dE/du (reduced coordinate); per
    !> band, N(E) and g(E), each (size(energies), n_bands). mask(N,
    !> n_bands), if present, selects the (segment, band) pairs integrated
    !> (segment i joins nodes i and i + 1).
    subroutine band_dos_1d(values, gradients, energies, n, dos, options, &
                           mask, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :)
        real(c_double), intent(in), contiguous :: energies(:)
        real(c_double), allocatable, intent(out) :: n(:, :), dos(:, :)
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        real(c_double), allocatable :: out1(:, :), out2(:, :)
        integer(c_int) :: status

        call band_call_1d(values, gradients, energies, options, mask, &
                          band_dos_path, out1, out2, status, stat, errmsg)
        if (status == tsrls_ok) then
            call move_alloc(out1, n)
            call move_alloc(out2, dos)
        end if
    end subroutine band_dos_1d

    !> The Green's-function path in one dimension: Re G(E) and Im G(E) =
    !> -pi g(E), each (size(energies), n_bands); arrays as for band_dos_1d.
    subroutine band_greens_1d(values, gradients, energies, re_g, im_g, &
                              options, mask, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :)
        real(c_double), intent(in), contiguous :: energies(:)
        real(c_double), allocatable, intent(out) :: re_g(:, :), im_g(:, :)
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        real(c_double), allocatable :: out1(:, :), out2(:, :)
        integer(c_int) :: status

        call band_call_1d(values, gradients, energies, options, mask, &
                          band_greens_path, out1, out2, status, stat, errmsg)
        if (status == tsrls_ok) then
            call move_alloc(out1, re_g)
            call move_alloc(out2, im_g)
        end if
    end subroutine band_greens_1d

    !> The DOS path in two dimensions: values(Na, Nb, n_bands) at the nodes
    !> u = ((i-1)/Na, (j-1)/Nb), gradients(2, Na, Nb, n_bands) = dE/du_a
    !> (reduced coordinates); per band, N(E) and g(E), each
    !> (size(energies), n_bands). mask(Na, Nb, n_bands), if present, selects
    !> the (square, band) pairs integrated (square (i, j): the one with node
    !> (i, j) as its lowest corner).
    subroutine band_dos_2d(values, gradients, energies, n, dos, options, &
                           mask, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        real(c_double), intent(in), contiguous :: energies(:)
        real(c_double), allocatable, intent(out) :: n(:, :), dos(:, :)
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        real(c_double), allocatable :: out1(:, :), out2(:, :)
        integer(c_int) :: status

        call band_call_2d(values, gradients, energies, options, mask, &
                          band_dos_path, out1, out2, status, stat, errmsg)
        if (status == tsrls_ok) then
            call move_alloc(out1, n)
            call move_alloc(out2, dos)
        end if
    end subroutine band_dos_2d

    !> The Green's-function path in two dimensions: Re G(E) and Im G(E) =
    !> -pi g(E), each (size(energies), n_bands); arrays as for band_dos_2d.
    subroutine band_greens_2d(values, gradients, energies, re_g, im_g, &
                              options, mask, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        real(c_double), intent(in), contiguous :: energies(:)
        real(c_double), allocatable, intent(out) :: re_g(:, :), im_g(:, :)
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        real(c_double), allocatable :: out1(:, :), out2(:, :)
        integer(c_int) :: status

        call band_call_2d(values, gradients, energies, options, mask, &
                          band_greens_path, out1, out2, status, stat, errmsg)
        if (status == tsrls_ok) then
            call move_alloc(out1, re_g)
            call move_alloc(out2, im_g)
        end if
    end subroutine band_greens_2d

    !> The velocity-weighted DOS: per band, the symmetric tensor
    !> M_ab(E) = int (dE/du_a)(dE/du_b) delta(E - E_b(u)) d^3u in reduced
    !> coordinates, tensor(3, 3, size(energies), n_bands), and g(E) from the
    !> same quadrature points, dos(size(energies), n_bands); arrays and mask
    !> as for band_dos. The Cartesian tensor in grad_k E (k = 2 pi q) is
    !> A^T M A / (2 pi)^2, with the direct lattice vectors as the rows of A.
    subroutine band_velocity_dos_3d(values, gradients, energies, tensor, dos, &
                                    options, mask, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :, :)
        real(c_double), intent(in), contiguous :: energies(:)
        real(c_double), allocatable, intent(out) :: tensor(:, :, :, :), &
                                                    dos(:, :)
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :, :, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        real(c_double), allocatable :: out1(:, :), out2(:, :)
        integer(c_int) :: status

        call band_call(values, gradients, energies, options, mask, &
                       band_velocity_path, out1, out2, status, stat, errmsg)
        if (status == tsrls_ok) then
            call velocity_tensor(out1, size(energies), 3, tensor)
            call move_alloc(out2, dos)
        end if
    end subroutine band_velocity_dos_3d

    !> The velocity-weighted DOS in two dimensions: tensor(2, 2,
    !> size(energies), n_bands) and dos(size(energies), n_bands), as for
    !> band_velocity_dos_3d; arrays and mask as for band_dos_2d.
    subroutine band_velocity_dos_2d(values, gradients, energies, tensor, dos, &
                                    options, mask, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        real(c_double), intent(in), contiguous :: energies(:)
        real(c_double), allocatable, intent(out) :: tensor(:, :, :, :), &
                                                    dos(:, :)
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        real(c_double), allocatable :: out1(:, :), out2(:, :)
        integer(c_int) :: status

        call band_call_2d(values, gradients, energies, options, mask, &
                          band_velocity_path, out1, out2, status, stat, errmsg)
        if (status == tsrls_ok) then
            call velocity_tensor(out1, size(energies), 2, tensor)
            call move_alloc(out2, dos)
        end if
    end subroutine band_velocity_dos_2d

    !> The velocity-weighted DOS in one dimension: tensor(1, 1,
    !> size(energies), n_bands), int (dE/du)^2 delta(E - E_b(u)) du, and
    !> dos(size(energies), n_bands); arrays and mask as for band_dos_1d.
    subroutine band_velocity_dos_1d(values, gradients, energies, tensor, dos, &
                                    options, mask, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :)
        real(c_double), intent(in), contiguous :: energies(:)
        real(c_double), allocatable, intent(out) :: tensor(:, :, :, :), &
                                                    dos(:, :)
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        real(c_double), allocatable :: out1(:, :), out2(:, :)
        integer(c_int) :: status

        call band_call_1d(values, gradients, energies, options, mask, &
                          band_velocity_path, out1, out2, status, stat, errmsg)
        if (status == tsrls_ok) then
            call velocity_tensor(out1, size(energies), 1, tensor)
            call move_alloc(out2, dos)
        end if
    end subroutine band_velocity_dos_1d

    ! --- phonons --------------------------------------------------------------
    !
    ! Every path takes the grid as values (W = omega^2), gradients and
    ! optionally eigenvectors, velocities (see the module's description) and
    ! offset (the reduced position of node (1, 1, 1), default 0); options
    ! (default: phonon_options()); symmetry (default: numerical detection
    ! only); stat and errmsg.

    !> The DOS path at frequencies omega (negative for imaginary modes,
    !> W = -omega^2): N(omega) and g(omega) per channel.
    subroutine phonon_dos_3d(values, gradients, omega, result, &
                             eigenvectors, &
                             velocities, offset, options, symmetry, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        real(c_double), intent(in), contiguous :: omega(:)
        type(phonon_dos_result_t), intent(out) :: result
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :, :, :), &
                        velocities(:, :, :, :, :, :)
        real(c_double), intent(in), optional :: offset(3)
        type(phonon_options_t), intent(in), optional :: options
        type(crystal_symmetry_t), intent(in), optional :: symmetry
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(c_ptr) :: h
        integer(c_int) :: status
        integer :: n_ch

        if (phonon_call(path_dos, values, gradients, omega, eigenvectors, &
                        velocities, offset, options, symmetry, h, stat, &
                        errmsg) /= tsrls_ok) return
        call read_run(h, result)
        n_ch = size(result%channels)
        allocate (result%n(size(omega), n_ch), result%dos(size(omega), n_ch))
        status = tsrls_phonon_result_dos(h, result%n, result%dos)
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) &
            deallocate (result%channels, result%summary, result%n, result%dos)
    end subroutine phonon_dos_3d

    !> The velocity-weighted DOS at frequencies omega:
    !> per channel the tensor of phonon_velocity_dos_result_t and g(omega)
    !> from the same quadrature points.
    subroutine phonon_velocity_dos_3d(values, gradients, omega, result, &
                                      eigenvectors, velocities, offset, &
                                      options, symmetry, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        real(c_double), intent(in), contiguous :: omega(:)
        type(phonon_velocity_dos_result_t), intent(out) :: result
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :, :, :), &
                        velocities(:, :, :, :, :, :)
        real(c_double), intent(in), optional :: offset(3)
        type(phonon_options_t), intent(in), optional :: options
        type(crystal_symmetry_t), intent(in), optional :: symmetry
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        integer, parameter :: ca(6) = [1, 2, 3, 2, 1, 1], &
                              cb(6) = [1, 2, 3, 3, 3, 2]
        real(c_double), allocatable :: comps(:, :, :)
        type(c_ptr) :: h
        integer(c_int) :: status
        integer :: n_ch, q

        if (phonon_call(path_velocity_dos, values, gradients, omega, &
                        eigenvectors, velocities, offset, options, symmetry, &
                        h, stat, errmsg) /= tsrls_ok) return
        call read_run(h, result)
        n_ch = size(result%channels)
        ! C's (channel, component, point) row-major: (point, component,
        ! channel) here
        allocate (comps(size(omega), 6, n_ch), result%dos(size(omega), n_ch))
        status = tsrls_phonon_result_velocity_dos(h, comps, result%dos)
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) then
            deallocate (result%channels, result%summary, result%dos)
            return
        end if
        allocate (result%tensor(3, 3, size(omega), n_ch))
        do q = 1, 6
            result%tensor(ca(q), cb(q), :, :) = comps(:, q, :)
            result%tensor(cb(q), ca(q), :, :) = comps(:, q, :)
        end do
    end subroutine phonon_velocity_dos_3d

    !> The velocity-weighted DOS of a wire: tensor(1, 1, n_omega,
    !> n_channels) and dos; arrays as for phonon_dos_1d.
    subroutine phonon_velocity_dos_1d(values, gradients, omega, result, &
                                      offset, &
                                      options, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :)
        real(c_double), intent(in), contiguous :: omega(:)
        type(phonon_velocity_dos_result_t), intent(out) :: result
        real(c_double), intent(in), optional :: offset
        type(phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        integer, parameter :: ca(1) = [1], cb(1) = [1]
        real(c_double), allocatable :: comps(:, :, :)
        type(c_ptr) :: h
        integer(c_int) :: status
        integer :: n_ch, q

        if (phonon_call_1d(path_velocity_dos, values, gradients, omega, offset, &
                           options, h, stat, errmsg) /= tsrls_ok) &
            return
        call read_run(h, result)
        n_ch = size(result%channels)
        allocate (comps(size(omega), 1, n_ch), result%dos(size(omega), n_ch))
        status = tsrls_phonon_result_velocity_dos(h, comps, result%dos)
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) then
            deallocate (result%channels, result%summary, result%dos)
            return
        end if
        allocate (result%tensor(1, 1, size(omega), n_ch))
        do q = 1, 1
            result%tensor(ca(q), cb(q), :, :) = comps(:, q, :)
            result%tensor(cb(q), ca(q), :, :) = comps(:, q, :)
        end do
    end subroutine phonon_velocity_dos_1d

    !> The velocity-weighted DOS of a layer: tensor(2, 2, n_omega,
    !> n_channels) and dos; arrays as for phonon_dos_2d.
    subroutine phonon_velocity_dos_2d(values, gradients, omega, result, &
                                      eigenvectors, &
                                      velocities, offset, options, stat, &
                                      errmsg, mirror)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        real(c_double), intent(in), contiguous :: omega(:)
        type(phonon_velocity_dos_result_t), intent(out) :: result
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :, :), velocities(:, :, :, :, :)
        real(c_double), intent(in), optional :: offset(2)
        type(phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        real(c_double), intent(in), contiguous, target, optional :: &
            mirror(:, :)

        integer, parameter :: ca(3) = [1, 2, 1], cb(3) = [1, 2, 2]
        real(c_double), allocatable :: comps(:, :, :)
        type(c_ptr) :: h
        integer(c_int) :: status
        integer :: n_ch, q

        if (phonon_call_2d(path_velocity_dos, values, gradients, omega, offset, &
                           options, h, stat, errmsg, eigenvectors, &
                           velocities=velocities, mirror=mirror) /= tsrls_ok) &
            return
        call read_run(h, result)
        n_ch = size(result%channels)
        allocate (comps(size(omega), 3, n_ch), result%dos(size(omega), n_ch))
        status = tsrls_phonon_result_velocity_dos(h, comps, result%dos)
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) then
            deallocate (result%channels, result%summary, result%dos)
            return
        end if
        allocate (result%tensor(2, 2, size(omega), n_ch))
        do q = 1, 3
            result%tensor(ca(q), cb(q), :, :) = comps(:, q, :)
            result%tensor(cb(q), ca(q), :, :) = comps(:, q, :)
        end do
    end subroutine phonon_velocity_dos_2d

    !> The Green's-function path at values W: Re G(W) and Im G(W) per channel.
    subroutine phonon_greens_3d(values, gradients, w, result, &
                                eigenvectors, &
                                velocities, offset, options, symmetry, stat, &
                                errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        real(c_double), intent(in), contiguous :: w(:)
        type(phonon_greens_result_t), intent(out) :: result
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :, :, :), &
                        velocities(:, :, :, :, :, :)
        real(c_double), intent(in), optional :: offset(3)
        type(phonon_options_t), intent(in), optional :: options
        type(crystal_symmetry_t), intent(in), optional :: symmetry
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(c_ptr) :: h
        integer(c_int) :: status
        integer :: n_ch

        if (phonon_call(path_greens, values, gradients, w, eigenvectors, &
                        velocities, offset, options, symmetry, h, stat, &
                        errmsg) /= tsrls_ok) return
        call read_run(h, result)
        n_ch = size(result%channels)
        allocate (result%re_g(size(w), n_ch), result%im_g(size(w), n_ch))
        status = tsrls_phonon_result_greens(h, result%re_g, result%im_g)
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) &
            deallocate (result%channels, result%summary, result%re_g, &
                        result%im_g)
    end subroutine phonon_greens_3d

    !> The DOS path in one dimension, at frequencies omega: N(omega) and
    !> g(omega) per band (channel c is band c), with the acoustic model at
    !> Gamma if options%gamma_acoustic_radius >= 1 (of the options, only
    !> volume_prefactor, num_threads, gamma_acoustic_radius and
    !> flexural_bands apply).
    subroutine phonon_dos_1d(values, gradients, omega, result, offset, &
                             options, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :)
        real(c_double), intent(in), contiguous :: omega(:)
        type(phonon_dos_result_t), intent(out) :: result
        real(c_double), intent(in), optional :: offset
        type(phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(c_ptr) :: h
        integer(c_int) :: status
        integer :: n_ch

        if (phonon_call_1d(path_dos, values, gradients, omega, offset, &
                           options, h, stat, errmsg) /= tsrls_ok) return
        call read_run(h, result)
        n_ch = size(result%channels)
        allocate (result%n(size(omega), n_ch), result%dos(size(omega), n_ch))
        status = tsrls_phonon_result_dos(h, result%n, result%dos)
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) &
            deallocate (result%channels, result%summary, result%n, result%dos)
    end subroutine phonon_dos_1d

    !> The Green's-function path in one dimension, at values W: Re G(W) and
    !> Im G(W) per band; arguments as for phonon_dos_1d.
    subroutine phonon_greens_1d(values, gradients, w, result, offset, &
                                options, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :)
        real(c_double), intent(in), contiguous :: w(:)
        type(phonon_greens_result_t), intent(out) :: result
        real(c_double), intent(in), optional :: offset
        type(phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(c_ptr) :: h
        integer(c_int) :: status
        integer :: n_ch

        if (phonon_call_1d(path_greens, values, gradients, w, offset, options, &
                           h, stat, errmsg) /= tsrls_ok) return
        call read_run(h, result)
        n_ch = size(result%channels)
        allocate (result%re_g(size(w), n_ch), result%im_g(size(w), n_ch))
        status = tsrls_phonon_result_greens(h, result%re_g, result%im_g)
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) &
            deallocate (result%channels, result%summary, result%re_g, &
                        result%im_g)
    end subroutine phonon_greens_1d

    !> The DOS path in two dimensions, at frequencies omega: N(omega) and
    !> g(omega) per channel (a band, or the acoustic bands together when
    !> modelled jointly), with the acoustic models at Gamma if
    !> options%gamma_acoustic_radius >= 1: with the eigenvectors (and,
    !> better, the velocities, U^H dD/du_a U, (n, n, 2, Na, Nb)) the
    !> acoustic bands' block (of the options, only max_depth,
    !> volume_prefactor, num_threads, gamma_acoustic_radius and
    !> flexural_bands apply).
    subroutine phonon_dos_2d(values, gradients, omega, result, eigenvectors, &
                             velocities, offset, options, stat, errmsg, &
                             mirror)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        real(c_double), intent(in), contiguous :: omega(:)
        type(phonon_dos_result_t), intent(out) :: result
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :, :), velocities(:, :, :, :, :)
        real(c_double), intent(in), optional :: offset(2)
        type(phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        real(c_double), intent(in), contiguous, target, optional :: &
            mirror(:, :)

        type(c_ptr) :: h
        integer(c_int) :: status
        integer :: n_ch

        if (phonon_call_2d(path_dos, values, gradients, omega, offset, &
                           options, h, stat, errmsg, eigenvectors, &
                           velocities=velocities, mirror=mirror) /= tsrls_ok) &
            return
        call read_run(h, result)
        n_ch = size(result%channels)
        allocate (result%n(size(omega), n_ch), result%dos(size(omega), n_ch))
        status = tsrls_phonon_result_dos(h, result%n, result%dos)
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) &
            deallocate (result%channels, result%summary, result%n, result%dos)
    end subroutine phonon_dos_2d

    !> The Green's-function path in two dimensions, at values W: Re G(W) and
    !> Im G(W) per band; arguments as for phonon_dos_2d.
    subroutine phonon_greens_2d(values, gradients, w, result, eigenvectors, &
                                velocities, offset, options, stat, errmsg, &
                                mirror)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        real(c_double), intent(in), contiguous :: w(:)
        type(phonon_greens_result_t), intent(out) :: result
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :, :), velocities(:, :, :, :, :)
        real(c_double), intent(in), optional :: offset(2)
        type(phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        real(c_double), intent(in), contiguous, target, optional :: &
            mirror(:, :)

        type(c_ptr) :: h
        integer(c_int) :: status
        integer :: n_ch

        if (phonon_call_2d(path_greens, values, gradients, w, offset, options, &
                           h, stat, errmsg, eigenvectors, &
                           velocities=velocities, mirror=mirror) /= tsrls_ok) &
            return
        call read_run(h, result)
        n_ch = size(result%channels)
        allocate (result%re_g(size(w), n_ch), result%im_g(size(w), n_ch))
        status = tsrls_phonon_result_greens(h, result%re_g, result%im_g)
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) &
            deallocate (result%channels, result%summary, result%re_g, &
                        result%im_g)
    end subroutine phonon_greens_2d

    !> The projected DOS path at frequencies omega: per mode, the DOS
    !> weighted by |U(mode, b)|^2. Needs the eigenvectors.
    subroutine phonon_pdos_3d(values, gradients, omega, result, eigenvectors, &
                              velocities, offset, options, symmetry, stat, &
                              errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        real(c_double), intent(in), contiguous :: omega(:)
        type(phonon_pdos_result_t), intent(out) :: result
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :, :, :), &
                        velocities(:, :, :, :, :, :)
        real(c_double), intent(in), optional :: offset(3)
        type(phonon_options_t), intent(in), optional :: options
        type(crystal_symmetry_t), intent(in), optional :: symmetry
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(c_ptr) :: h
        integer(c_int) :: status

        if (.not. present(eigenvectors)) then
            status = fail(tsrls_invalid_input, &
                          "phonon_pdos needs the eigenvectors", stat, errmsg)
            return
        end if
        if (phonon_call(path_pdos, values, gradients, omega, eigenvectors, &
                        velocities, offset, options, symmetry, h, stat, &
                        errmsg) /= tsrls_ok) return
        call read_run(h, result)
        ! C's (mode, point) row-major is Fortran's (point, mode)
        allocate (result%pdos(size(omega), size(values, 4)))
        status = tsrls_phonon_result_pdos(h, result%pdos)
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) &
            deallocate (result%channels, result%summary, result%pdos)
    end subroutine phonon_pdos_3d

    !> The supercell Green's matrix path at values W, for a supercell of
    !> supercell(1) x supercell(2) x supercell(3) unit cells. Needs the
    !> eigenvectors.
    subroutine phonon_greens_matrix_3d(values, gradients, w, supercell, result, &
                                       eigenvectors, velocities, offset, &
                                       options, symmetry, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        real(c_double), intent(in), contiguous :: w(:)
        integer, intent(in) :: supercell(3)
        type(phonon_greens_matrix_result_t), intent(out) :: result
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :, :, :), &
                        velocities(:, :, :, :, :, :)
        real(c_double), intent(in), optional :: offset(3)
        type(phonon_options_t), intent(in), optional :: options
        type(crystal_symmetry_t), intent(in), optional :: symmetry
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(c_ptr) :: h
        integer(c_int) :: status

        if (.not. present(eigenvectors)) then
            status = fail(tsrls_invalid_input, &
                          "phonon_greens_matrix needs the eigenvectors", &
                          stat, errmsg)
            return
        end if
        if (phonon_call(path_greens_matrix, values, gradients, w, &
                        eigenvectors, velocities, offset, options, symmetry, &
                        h, stat, errmsg, supercell) /= tsrls_ok) return
        call read_run(h, result)
        status = read_greens_matrices(h, size(w), result%gamma_pv, &
                                      result%gamma_delta)
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) &
            deallocate (result%channels, result%summary, result%gamma_pv, &
                        result%gamma_delta)
    end subroutine phonon_greens_matrix_3d

    !> The delta-function weights path at values W: the one-cell gamma_pv
    !> and gamma_delta, and the quadrature weights of delta(W - D) at the
    !> grid's nodes (see phonon_delta_weights_result). Needs the
    !> eigenvectors.
    subroutine phonon_delta_weights_3d(values, gradients, w, result, &
                                       eigenvectors, velocities, offset, &
                                       options, symmetry, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        real(c_double), intent(in), contiguous :: w(:)
        type(phonon_delta_weights_result_t), intent(out), target :: result
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :, :, :), &
                        velocities(:, :, :, :, :, :)
        real(c_double), intent(in), optional :: offset(3)
        type(phonon_options_t), intent(in), optional :: options
        type(crystal_symmetry_t), intent(in), optional :: symmetry
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(c_ptr) :: h
        integer(c_int) :: status

        if (.not. present(eigenvectors)) then
            status = fail(tsrls_invalid_input, &
                          "phonon_delta_weights needs the eigenvectors", &
                          stat, errmsg)
            return
        end if
        if (phonon_call(path_delta_weights, values, gradients, w, &
                        eigenvectors, velocities, offset, options, symmetry, &
                        h, stat, errmsg) /= tsrls_ok) return
        call read_delta_weights(h, size(w), shape(values(:, :, :, 1)), &
                                result, stat, errmsg)
    end subroutine phonon_delta_weights_3d

    ! The result of a delta weights path (any dimension; grid: the grid's
    ! shape) from the C result h, which it frees.
    subroutine read_delta_weights(h, n_w, grid, result, stat, errmsg)
        type(c_ptr), intent(in) :: h
        integer, intent(in) :: n_w, grid(:)
        type(phonon_delta_weights_result_t), intent(inout), target :: result
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(c_ptr) :: value
        integer(c_int) :: status
        integer(c_int64_t), allocatable :: start(:), node(:), row(:), col(:)
        integer(c_int64_t) :: nnz, e, flat
        integer :: a

        call read_run(h, result)
        nnz = tsrls_phonon_result_n_delta_weights(h)
        allocate (start(n_w + 1), node(nnz), row(nnz), col(nnz), &
                  result%weights(nnz))
        status = read_greens_matrices(h, n_w, result%gamma_pv, &
                                      result%gamma_delta)
        if (status == tsrls_ok) then
            value = c_null_ptr
            if (nnz > 0) value = c_loc(result%weights)
            status = tsrls_phonon_result_delta_weights(h, start, node, row, &
                                                       col, value)
        end if
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) then
            deallocate (result%channels, result%summary)
            if (allocated(result%gamma_pv)) &
                deallocate (result%gamma_pv, result%gamma_delta)
            if (allocated(result%weights)) deallocate (result%weights)
            return
        end if
        ! 1-based: C's row-major flat node index (e.g. (i Nb + j) Nc + k) and
        ! bands
        result%first = int(start) + 1
        allocate (result%nodes(size(grid), nnz), result%bands(2, nnz))
        do e = 1, nnz
            flat = node(e)
            do a = size(grid), 1, -1
                result%nodes(a, e) = int(modulo(flat, int(grid(a), &
                                                          c_int64_t))) + 1
                flat = flat / grid(a)
            end do
            result%bands(:, e) = int([row(e), col(e)]) + 1
        end do
    end subroutine read_delta_weights

    ! The projected paths in one and two dimensions: eigenvectors(n, n, N)
    ! or (n, n, Na, Nb), column (:, b, ...) band b's (see phonon_pdos_3d
    ! and its siblings for the results; the options as for phonon_dos_1d
    ! and phonon_dos_2d, plus projected_memory_mb).

    !> The projected DOS path in one dimension. Needs the eigenvectors.
    subroutine phonon_pdos_1d(values, gradients, omega, result, &
                              eigenvectors, offset, options, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :)
        real(c_double), intent(in), contiguous :: omega(:)
        type(phonon_pdos_result_t), intent(out) :: result
        complex(c_double_complex), intent(in), contiguous, target :: &
            eigenvectors(:, :, :)
        real(c_double), intent(in), optional :: offset
        type(phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(c_ptr) :: h

        if (phonon_call_1d(path_pdos, values, gradients, omega, offset, &
                           options, h, stat, errmsg, eigenvectors) /= tsrls_ok) &
            return
        call read_pdos(h, size(omega), size(values, 2), result, stat, &
                       errmsg)
    end subroutine phonon_pdos_1d

    !> The projected DOS path in two dimensions. Needs the eigenvectors;
    !> the velocities, if given, improve the acoustic block's fit.
    subroutine phonon_pdos_2d(values, gradients, omega, result, &
                              eigenvectors, velocities, offset, options, &
                              stat, errmsg, mirror)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        real(c_double), intent(in), contiguous :: omega(:)
        type(phonon_pdos_result_t), intent(out) :: result
        complex(c_double_complex), intent(in), contiguous, target :: &
            eigenvectors(:, :, :, :)
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: velocities(:, :, :, :, :)
        real(c_double), intent(in), optional :: offset(2)
        type(phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        real(c_double), intent(in), contiguous, target, optional :: &
            mirror(:, :)

        type(c_ptr) :: h

        if (phonon_call_2d(path_pdos, values, gradients, omega, offset, &
                           options, h, stat, errmsg, eigenvectors, &
                           velocities=velocities, mirror=mirror) /= tsrls_ok) &
            return
        call read_pdos(h, size(omega), size(values, 3), result, stat, &
                       errmsg)
    end subroutine phonon_pdos_2d

    !> The supercell Green's matrix path in one dimension, for a supercell
    !> of `supercell` cells. Needs the eigenvectors.
    subroutine phonon_greens_matrix_1d(values, gradients, w, supercell, &
                                       result, eigenvectors, offset, &
                                       options, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :)
        real(c_double), intent(in), contiguous :: w(:)
        integer, intent(in) :: supercell
        type(phonon_greens_matrix_result_t), intent(out) :: result
        complex(c_double_complex), intent(in), contiguous, target :: &
            eigenvectors(:, :, :)
        real(c_double), intent(in), optional :: offset
        type(phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(c_ptr) :: h

        if (phonon_call_1d(path_greens_matrix, values, gradients, w, offset, &
                           options, h, stat, errmsg, eigenvectors, &
                           supercell) /= tsrls_ok) return
        call read_matrices(h, size(w), result, stat, errmsg)
    end subroutine phonon_greens_matrix_1d

    !> The supercell Green's matrix path in two dimensions, for a supercell
    !> of supercell(1) x supercell(2) cells. Needs the eigenvectors.
    subroutine phonon_greens_matrix_2d(values, gradients, w, supercell, &
                                       result, eigenvectors, velocities, &
                                       offset, options, stat, errmsg, mirror)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        real(c_double), intent(in), contiguous :: w(:)
        integer, intent(in) :: supercell(2)
        type(phonon_greens_matrix_result_t), intent(out) :: result
        complex(c_double_complex), intent(in), contiguous, target :: &
            eigenvectors(:, :, :, :)
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: velocities(:, :, :, :, :)
        real(c_double), intent(in), optional :: offset(2)
        type(phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        real(c_double), intent(in), contiguous, target, optional :: &
            mirror(:, :)

        type(c_ptr) :: h

        if (phonon_call_2d(path_greens_matrix, values, gradients, w, offset, &
                           options, h, stat, errmsg, eigenvectors, &
                           supercell, velocities, mirror) /= tsrls_ok) return
        call read_matrices(h, size(w), result, stat, errmsg)
    end subroutine phonon_greens_matrix_2d

    !> The delta-function weights path in one dimension. Needs the
    !> eigenvectors.
    subroutine phonon_delta_weights_1d(values, gradients, w, result, &
                                       eigenvectors, offset, options, stat, &
                                       errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :)
        real(c_double), intent(in), contiguous :: w(:)
        type(phonon_delta_weights_result_t), intent(out), target :: result
        complex(c_double_complex), intent(in), contiguous, target :: &
            eigenvectors(:, :, :)
        real(c_double), intent(in), optional :: offset
        type(phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(c_ptr) :: h

        if (phonon_call_1d(path_delta_weights, values, gradients, w, offset, &
                           options, h, stat, errmsg, eigenvectors) /= tsrls_ok) &
            return
        call read_delta_weights(h, size(w), [size(values, 1)], result, stat, &
                                errmsg)
    end subroutine phonon_delta_weights_1d

    !> The delta-function weights path in two dimensions. Needs the
    !> eigenvectors.
    subroutine phonon_delta_weights_2d(values, gradients, w, result, &
                                       eigenvectors, velocities, offset, &
                                       options, stat, errmsg, mirror)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        real(c_double), intent(in), contiguous :: w(:)
        type(phonon_delta_weights_result_t), intent(out), target :: result
        complex(c_double_complex), intent(in), contiguous, target :: &
            eigenvectors(:, :, :, :)
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: velocities(:, :, :, :, :)
        real(c_double), intent(in), optional :: offset(2)
        type(phonon_options_t), intent(in), optional :: options
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        real(c_double), intent(in), contiguous, target, optional :: &
            mirror(:, :)

        type(c_ptr) :: h

        if (phonon_call_2d(path_delta_weights, values, gradients, w, offset, &
                           options, h, stat, errmsg, eigenvectors, &
                           velocities=velocities, mirror=mirror) /= tsrls_ok) &
            return
        call read_delta_weights(h, size(w), shape(values(:, :, 1)), result, &
                                stat, errmsg)
    end subroutine phonon_delta_weights_2d

    ! The projected DOS (n_points, n_modes) from the C result h, which it
    ! frees.
    subroutine read_pdos(h, n_points, n_modes, result, stat, errmsg)
        type(c_ptr), intent(in) :: h
        integer, intent(in) :: n_points, n_modes
        type(phonon_pdos_result_t), intent(inout) :: result
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        integer(c_int) :: status

        call read_run(h, result)
        ! C's (mode, point) row-major is Fortran's (point, mode)
        allocate (result%pdos(n_points, n_modes))
        status = tsrls_phonon_result_pdos(h, result%pdos)
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) &
            deallocate (result%channels, result%summary, result%pdos)
    end subroutine read_pdos

    ! The supercell's matrices from the C result h, which it frees.
    subroutine read_matrices(h, n_points, result, stat, errmsg)
        type(c_ptr), intent(in) :: h
        integer, intent(in) :: n_points
        type(phonon_greens_matrix_result_t), intent(inout) :: result
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        integer(c_int) :: status

        call read_run(h, result)
        status = read_greens_matrices(h, n_points, result%gamma_pv, &
                                      result%gamma_delta)
        call tsrls_phonon_result_free(h)
        if (finish(status, stat, errmsg) /= tsrls_ok) &
            deallocate (result%channels, result%summary, result%gamma_pv, &
                        result%gamma_delta)
    end subroutine read_matrices

    function dos_total_n(self) result(total)
        class(phonon_dos_result_t), intent(in) :: self
        real(c_double), allocatable :: total(:)
        total = sum(self%n, dim=2)
    end function dos_total_n

    function dos_total_dos(self) result(total)
        class(phonon_dos_result_t), intent(in) :: self
        real(c_double), allocatable :: total(:)
        total = sum(self%dos, dim=2)
    end function dos_total_dos

    function greens_total_re_g(self) result(total)
        class(phonon_greens_result_t), intent(in) :: self
        real(c_double), allocatable :: total(:)
        total = sum(self%re_g, dim=2)
    end function greens_total_re_g

    function greens_total_im_g(self) result(total)
        class(phonon_greens_result_t), intent(in) :: self
        real(c_double), allocatable :: total(:)
        total = sum(self%im_g, dim=2)
    end function greens_total_im_g

    !> The symmetry of a crystal: lattice(:, i) the i-th lattice vector
    !> (Cartesian), positions(3, n_atoms) the fractional positions,
    !> numbers(n_atoms) the species; symprec spglib's tolerance (default
    !> 1e-5, in the lattice's units). Replaces any previous symmetry.
    subroutine symmetry_init(self, lattice, positions, numbers, symprec, &
                             stat, errmsg)
        class(crystal_symmetry_t), intent(inout) :: self
        real(c_double), intent(in) :: lattice(3, 3)
        real(c_double), intent(in), contiguous :: positions(:, :)
        integer, intent(in) :: numbers(:)
        real(c_double), intent(in), optional :: symprec
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(c_ptr) :: h
        real(c_double) :: eps
        integer(c_int) :: status

        call self%free()
        if (size(positions, 1) /= 3 .or. &
            size(positions, 2) /= size(numbers)) then
            status = fail(tsrls_invalid_input, "positions must have shape "// &
                          "(3, n_atoms), numbers (n_atoms)", stat, errmsg)
            return
        end if
        eps = 1e-5_c_double
        if (present(symprec)) eps = symprec
        ! C's row-major (atom, axis) is Fortran's (axis, atom)
        status = tsrls_symmetry_from_cell(lattice, positions, &
                                          size(numbers, kind=c_int64_t), &
                                          int(numbers, c_int), eps, h)
        if (finish(status, stat, errmsg) == tsrls_ok) self%handle = h
    end subroutine symmetry_init

    !> Release the symmetry (nothing if not set).
    subroutine symmetry_free(self)
        class(crystal_symmetry_t), intent(inout) :: self
        if (allocated(self%handle)) then
            call tsrls_symmetry_free(self%handle)
            deallocate (self%handle)
        end if
    end subroutine symmetry_free

    logical function symmetry_is_set(self)
        class(crystal_symmetry_t), intent(in) :: self
        symmetry_is_set = allocated(self%handle)
    end function symmetry_is_set

    ! Only an unset symmetry can be assigned (two copies of a set one would
    ! release it twice).
    subroutine symmetry_assign(lhs, rhs)
        class(crystal_symmetry_t), intent(inout) :: lhs
        type(crystal_symmetry_t), intent(in) :: rhs
        if (allocated(rhs%handle)) &
            error stop "tres_serols: a crystal_symmetry cannot be copied"
        call lhs%free()
    end subroutine symmetry_assign

    subroutine symmetry_final(self)
        type(crystal_symmetry_t), intent(inout) :: self
        call self%free()
    end subroutine symmetry_final

    ! --- internals ----------------------------------------------------------

    ! Runs a phonon path: on success, h owns the C result.
    function phonon_call(path, values, gradients, points, eigenvectors, &
                         velocities, offset, options, symmetry, h, stat, &
                         errmsg, supercell) result(status)
        integer, intent(in) :: path
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        real(c_double), intent(in), contiguous :: points(:)
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :, :, :), &
                        velocities(:, :, :, :, :, :)
        real(c_double), intent(in), optional :: offset(3)
        type(phonon_options_t), intent(in), optional :: options
        type(crystal_symmetry_t), intent(in), optional :: symmetry
        type(c_ptr), intent(out) :: h
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        integer, intent(in), optional :: supercell(3)
        integer(c_int) :: status

        type(tsrls_phonon_grid) :: grid
        type(tsrls_phonon_options) :: c_options
        integer(c_int64_t), allocatable, target :: pairs(:), flexural(:)
        type(c_ptr) :: sym
        integer(c_int64_t) :: n_points

        h = c_null_ptr
        status = phonon_grid(values, gradients, eigenvectors, velocities, &
                             offset, grid, stat, errmsg)
        if (status /= tsrls_ok) return

        call phonon_options_c(options, c_options, pairs, flexural)
        sym = c_null_ptr
        if (present(symmetry)) then
            if (allocated(symmetry%handle)) sym = symmetry%handle
        end if
        n_points = size(points, kind=c_int64_t)
        select case (path)
        case (path_dos)
            status = tsrls_phonon_dos(grid, points, n_points, c_options, sym, h)
        case (path_greens)
            status = tsrls_phonon_greens(grid, points, n_points, c_options, &
                                         sym, h)
        case (path_pdos)
            status = tsrls_phonon_pdos(grid, points, n_points, c_options, sym, &
                                       h)
        case (path_greens_matrix)
            status = tsrls_phonon_greens_matrix(grid, points, n_points, &
                                                int(supercell, c_int), &
                                                c_options, sym, h)
        case (path_delta_weights)
            status = tsrls_phonon_delta_weights(grid, points, n_points, &
                                                c_options, sym, h)
        case (path_velocity_dos)
            status = tsrls_phonon_velocity_dos(grid, points, n_points, &
                                               c_options, sym, h)
        end select
        status = finish(status, stat, errmsg)
        if (status /= tsrls_ok) h = c_null_ptr
    end function phonon_call

    ! The C description of the phonon grid: values(Na, Nb, Nc, n_bands),
    ! gradients(3, Na, Nb, Nc, n_bands), and optionally eigenvectors(n, n,
    ! Na, Nb, Nc), velocities(n, n, 3, Na, Nb, Nc) and offset.
    function phonon_grid(values, gradients, eigenvectors, velocities, &
                         offset, grid, stat, errmsg) result(status)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :, :, :), &
                        velocities(:, :, :, :, :, :)
        real(c_double), intent(in), optional :: offset(3)
        type(tsrls_phonon_grid), intent(out) :: grid
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        integer(c_int) :: status

        integer(c_int64_t) :: n, na, nb, nc

        status = band_grid(values, gradients, grid%bands, stat, errmsg)
        if (status /= tsrls_ok) return
        n = grid%bands%n_bands
        na = grid%bands%shape(1)
        nb = grid%bands%shape(2)
        nc = grid%bands%shape(3)
        ! C's indices: eigenvectors (i, j, k, r, b), velocities (i, j, k,
        ! a, m, b)
        if (present(eigenvectors)) then
            if (any(shape(eigenvectors, kind=c_int64_t) /= &
                    [n, n, na, nb, nc])) then
                status = fail(tsrls_invalid_input, "eigenvectors must have "// &
                              "shape (n_bands, n_bands, Na, Nb, Nc)", stat, &
                              errmsg)
                return
            end if
            grid%eigenvectors = c_loc(eigenvectors)
            grid%eigenvectors_strides = [n * n, n * n * na, n * n * na * nb, &
                                         1_c_int64_t, n]
        end if
        if (present(velocities)) then
            if (any(shape(velocities, kind=c_int64_t) /= &
                    [n, n, 3_c_int64_t, na, nb, nc])) then
                status = fail(tsrls_invalid_input, "velocities must have "// &
                              "shape (n_bands, n_bands, 3, Na, Nb, Nc)", &
                              stat, errmsg)
                return
            end if
            grid%velocities = c_loc(velocities)
            grid%velocities_strides = [3 * n * n, 3 * n * n * na, &
                                       3 * n * n * na * nb, n * n, &
                                       1_c_int64_t, n]
        end if
        if (present(offset)) grid%offset = offset
    end function phonon_grid

    ! Runs a one-dimensional phonon path: on success, h owns the C result.
    function phonon_call_1d(path, values, gradients, points, offset, &
                            options, h, stat, errmsg, eigenvectors, &
                            supercell) result(status)
        integer, intent(in) :: path
        real(c_double), intent(in), contiguous, target :: values(:, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :)
        real(c_double), intent(in), contiguous :: points(:)
        real(c_double), intent(in), optional :: offset
        type(phonon_options_t), intent(in), optional :: options
        type(c_ptr), intent(out) :: h
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :)
        integer, intent(in), optional :: supercell
        integer(c_int) :: status

        type(tsrls_phonon_grid_1d) :: grid
        type(tsrls_phonon_options) :: c_options
        integer(c_int64_t), allocatable, target :: pairs(:), flexural(:)
        integer(c_int64_t) :: n, nb, n_points

        h = c_null_ptr
        if (any(shape(gradients) /= shape(values))) then
            status = fail(tsrls_invalid_input, "gradients must have the "// &
                          "shape of values, (N, n_bands)", stat, errmsg)
            return
        end if
        n = size(values, 1)
        nb = size(values, 2)
        grid%bands%n_bands = nb
        grid%bands%n_nodes = n
        grid%bands%values = c_loc(values)
        grid%bands%values_strides = [n, 1_c_int64_t]
        grid%bands%gradients = c_loc(gradients)
        grid%bands%gradients_strides = [n, 1_c_int64_t]
        if (present(offset)) grid%offset = offset
        if (present(eigenvectors)) then
            if (any(shape(eigenvectors, kind=c_int64_t) /= [nb, nb, n])) then
                status = fail(tsrls_invalid_input, "eigenvectors must have "// &
                              "shape (n_bands, n_bands, N)", stat, errmsg)
                return
            end if
            ! C's (i, a, b)
            grid%eigenvectors = c_loc(eigenvectors)
            grid%eigenvectors_strides = [nb * nb, 1_c_int64_t, nb]
        end if
        call phonon_options_c(options, c_options, pairs, flexural)
        n_points = size(points, kind=c_int64_t)
        select case (path)
        case (path_dos)
            status = tsrls_phonon_dos_1d(grid, points, n_points, c_options, h)
        case (path_greens)
            status = tsrls_phonon_greens_1d(grid, points, n_points, c_options, h)
        case (path_pdos)
            status = tsrls_phonon_pdos_1d(grid, points, n_points, c_options, h)
        case (path_greens_matrix)
            status = tsrls_phonon_greens_matrix_1d(grid, points, n_points, &
                                                   int(supercell, c_int), &
                                                   c_options, h)
        case (path_velocity_dos)
            status = tsrls_phonon_velocity_dos_1d(grid, points, n_points, &
                                                  c_options, h)
        case default
            status = tsrls_phonon_delta_weights_1d(grid, points, n_points, &
                                                   c_options, h)
        end select
        status = finish(status, stat, errmsg)
        if (status /= tsrls_ok) h = c_null_ptr
    end function phonon_call_1d

    ! Runs a two-dimensional phonon path: on success, h owns the C result.
    function phonon_call_2d(path, values, gradients, points, offset, &
                            options, h, stat, errmsg, eigenvectors, &
                            supercell, velocities, mirror) result(status)
        integer, intent(in) :: path
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        real(c_double), intent(in), contiguous :: points(:)
        real(c_double), intent(in), optional :: offset(2)
        type(phonon_options_t), intent(in), optional :: options
        type(c_ptr), intent(out) :: h
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :, :)
        integer, intent(in), optional :: supercell(2)
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: velocities(:, :, :, :, :)
        real(c_double), intent(in), contiguous, target, optional :: &
            mirror(:, :)
        integer(c_int) :: status

        type(tsrls_phonon_grid_2d) :: grid
        type(tsrls_phonon_options) :: c_options
        integer(c_int64_t), allocatable, target :: pairs(:), flexural(:)
        integer(c_int64_t) :: n_points

        h = c_null_ptr
        status = phonon_grid_2d(values, gradients, offset, grid, stat, &
                                errmsg, eigenvectors, velocities, mirror)
        if (status /= tsrls_ok) return
        call phonon_options_c(options, c_options, pairs, flexural)
        n_points = size(points, kind=c_int64_t)
        select case (path)
        case (path_dos)
            status = tsrls_phonon_dos_2d(grid, points, n_points, c_options, h)
        case (path_greens)
            status = tsrls_phonon_greens_2d(grid, points, n_points, c_options, h)
        case (path_pdos)
            status = tsrls_phonon_pdos_2d(grid, points, n_points, c_options, h)
        case (path_greens_matrix)
            status = tsrls_phonon_greens_matrix_2d(grid, points, n_points, &
                                                   int(supercell, c_int), &
                                                   c_options, h)
        case (path_velocity_dos)
            status = tsrls_phonon_velocity_dos_2d(grid, points, n_points, &
                                                  c_options, h)
        case default
            status = tsrls_phonon_delta_weights_2d(grid, points, n_points, &
                                                   c_options, h)
        end select
        status = finish(status, stat, errmsg)
        if (status /= tsrls_ok) h = c_null_ptr
    end function phonon_call_2d

    ! The C description of a two-dimensional phonon grid: values(Na, Nb,
    ! n), gradients(2, Na, Nb, n), and optionally eigenvectors(n, n, Na,
    ! Nb), velocities(n, n, 2, Na, Nb) and mirror(n, n).
    function phonon_grid_2d(values, gradients, offset, grid, stat, errmsg, &
                            eigenvectors, velocities, mirror) result(status)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        real(c_double), intent(in), optional :: offset(2)
        type(tsrls_phonon_grid_2d), intent(out) :: grid
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        complex(c_double_complex), intent(in), contiguous, target, &
            optional :: eigenvectors(:, :, :, :), velocities(:, :, :, :, :)
        real(c_double), intent(in), contiguous, target, optional :: &
            mirror(:, :)
        integer(c_int) :: status

        integer(c_int64_t) :: na, nb, n

        if (size(gradients, 1) /= 2 .or. &
            any(shape(gradients(1, :, :, :)) /= shape(values))) then
            status = fail(tsrls_invalid_input, "gradients must have shape "// &
                          "(2, Na, Nb, n_bands), values (Na, Nb, n_bands)", &
                          stat, errmsg)
            return
        end if
        status = tsrls_ok
        na = size(values, 1)
        nb = size(values, 2)
        grid%bands%n_bands = size(values, 3)
        grid%bands%shape = [na, nb]
        grid%bands%values = c_loc(values)
        grid%bands%values_strides = [na * nb, 1_c_int64_t, na]
        grid%bands%gradients = c_loc(gradients)
        grid%bands%gradients_strides = [2 * na * nb, 2_c_int64_t, 2 * na, 1_c_int64_t]
        if (present(offset)) grid%offset = offset
        n = size(values, 3)
        if (present(eigenvectors)) then
            if (any(shape(eigenvectors, kind=c_int64_t) /= [n, n, na, nb])) &
                then
                status = fail(tsrls_invalid_input, "eigenvectors must have "// &
                              "shape (n_bands, n_bands, Na, Nb)", stat, errmsg)
                return
            end if
            ! C's (i, j, a, b)
            grid%eigenvectors = c_loc(eigenvectors)
            grid%eigenvectors_strides = [n * n, n * n * na, 1_c_int64_t, n]
        end if
        if (present(velocities)) then
            if (any(shape(velocities, kind=c_int64_t) &
                    /= [n, n, 2_c_int64_t, na, nb])) then
                status = fail(tsrls_invalid_input, "velocities must have "// &
                              "shape (n_bands, n_bands, 2, Na, Nb)", stat, &
                              errmsg)
                return
            end if
            ! C's (i, j, a, r, s)
            grid%velocities = c_loc(velocities)
            grid%velocities_strides = [2 * n * n, 2 * n * n * na, n * n, 1_c_int64_t, n]
        end if
        if (present(mirror)) then
            if (any(shape(mirror, kind=c_int64_t) /= [n, n])) then
                status = fail(tsrls_invalid_input, "the mirror must have "// &
                              "shape (n_bands, n_bands)", stat, errmsg)
                return
            end if
            ! C's (r, c) is mirror(r, c)
            grid%mirror = c_loc(mirror)
            grid%mirror_strides = [1_c_int64_t, n]
        end if
    end function phonon_grid_2d

    ! The Green's matrices (dim, dim, n_points) of the C result h.
    function read_greens_matrices(h, n_points, pv, delta) result(status)
        type(c_ptr), intent(in) :: h
        integer, intent(in) :: n_points
        complex(c_double_complex), allocatable, target, intent(out) :: &
            pv(:, :, :), delta(:, :, :)
        integer(c_int) :: status
        integer :: dim, p

        dim = int(tsrls_phonon_result_matrix_dim(h))
        allocate (pv(dim, dim, n_points), delta(dim, dim, n_points))
        status = tsrls_ok
        if (dim == 0 .or. n_points == 0) return
        status = tsrls_phonon_result_greens_matrix(h, c_loc(pv), c_loc(delta))
        ! C's (point, row, column) row-major is Fortran's (column, row,
        ! point)
        do p = 1, n_points
            pv(:, :, p) = transpose(pv(:, :, p))
            delta(:, :, p) = transpose(delta(:, :, p))
        end do
    end function read_greens_matrices

    ! options (default if absent) as C options; pairs and flexural hold the
    ! allowed pairs and the flexural bands they point to.
    subroutine phonon_options_c(options, c, pairs, flexural)
        type(phonon_options_t), intent(in), optional :: options
        type(tsrls_phonon_options), intent(out) :: c
        integer(c_int64_t), allocatable, target, intent(out) :: pairs(:), &
                                                                flexural(:)

        if (present(options)) then
            call convert(options)
        else
            call convert(phonon_options_t())
        end if

    contains

        subroutine convert(o)
            type(phonon_options_t), intent(in) :: o

            call tsrls_phonon_options_default(c)
            c%max_depth = o%max_depth
            c%pair_max_depth = o%pair_max_depth
            c%acoustic_max_depth = o%acoustic_max_depth
            c%alpha = o%alpha
            c%max_point_span = o%max_point_span
            c%min_overlap = o%min_overlap
            c%volume_prefactor = o%volume_prefactor
            c%num_threads = o%num_threads
            c%fd_order = o%fd_order
            if (allocated(o%allowed_pairs)) then
                ! 0-based lower bands
                pairs = int(o%allowed_pairs - 1, c_int64_t)
                c%n_allowed_pairs = size(pairs, kind=c_int64_t)
                if (size(pairs) > 0) c%allowed_pairs = c_loc(pairs)
            end if
            c%symmetry_dilate = o%symmetry_dilate
            c%dof_per_atom = o%dof_per_atom
            c%gamma_acoustic_radius = o%gamma_acoustic_radius
            c%projected_memory_mb = o%projected_memory_mb
            if (allocated(o%flexural_bands)) then
                ! 0-based bands
                flexural = int(o%flexural_bands - 1, c_int64_t)
                c%n_flexural_bands = size(flexural, kind=c_int64_t)
                if (size(flexural) > 0) c%flexural_bands = c_loc(flexural)
            end if
            c%n_flexural = o%n_flexural
        end subroutine convert

    end subroutine phonon_options_c

    ! The channels and the summary of the C result h.
    subroutine read_run(h, run)
        type(c_ptr), intent(in) :: h
        class(phonon_run_t), intent(inout) :: run
        integer(c_int64_t) :: bands(3), m
        integer :: c

        allocate (run%channels(tsrls_phonon_result_n_channels(h)))
        do c = 1, size(run%channels)
            m = tsrls_phonon_result_channel(h, int(c - 1, c_int64_t), bands)
            run%channels(c)%bands = int(bands(1:m)) + 1
        end do
        run%summary = c_string(tsrls_phonon_result_summary(h))
    end subroutine read_run

    ! The full symmetric tensor(d, d, n_e, n_bands) from C's components
    ! (M00, M11, M22, M12, M02, M01), (M00, M11, M01) or M00, stored as
    ! comps(energy + n_e * component, band).
    subroutine velocity_tensor(comps, n_e, d, tensor)
        real(c_double), intent(in) :: comps(:, :)
        integer, intent(in) :: n_e, d
        real(c_double), allocatable, intent(out) :: tensor(:, :, :, :)

        integer, parameter :: a3(6) = [1, 2, 3, 2, 1, 1], &
                              b3(6) = [1, 2, 3, 3, 3, 2], &
                              a2(3) = [1, 2, 1], b2(3) = [1, 2, 2]
        integer :: c, a, b, n_c

        n_c = d * (d + 1) / 2
        allocate (tensor(d, d, n_e, size(comps, 2)))
        do c = 1, n_c
            select case (d)
            case (3)
                a = a3(c)
                b = b3(c)
            case (2)
                a = a2(c)
                b = b2(c)
            case default
                a = 1
                b = 1
            end select
            tensor(a, b, :, :) = comps((c - 1) * n_e + 1:c * n_e, :)
            tensor(b, a, :, :) = tensor(a, b, :, :)
        end do
    end subroutine velocity_tensor

    ! The body of band_dos, band_greens and band_velocity_dos (path: which
    ! of them; for band_velocity_dos, out1 is C's (band, component,
    ! energy) as (energy + n_e * component, band)).
    subroutine band_call(values, gradients, energies, options, mask, path, &
                         out1, out2, status, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        real(c_double), intent(in), contiguous :: energies(:)
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :, :, :)
        integer, intent(in) :: path
        real(c_double), allocatable, intent(out) :: out1(:, :), out2(:, :)
        integer(c_int), intent(out) :: status
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(tsrls_band_grid) :: grid
        type(tsrls_spectra_options) :: c_options
        integer(c_int8_t), allocatable :: c_mask(:, :, :, :)
        integer(c_int64_t) :: n_e
        integer :: n_bands

        status = band_grid(values, gradients, grid, stat, errmsg)
        if (status /= tsrls_ok) return
        if (present(mask)) then
            if (any(shape(mask) /= shape(values))) then
                status = fail(tsrls_invalid_input, &
                              "mask must have the shape of values", &
                              stat, errmsg)
                return
            end if
            c_mask = row_major_mask(mask)
        end if
        c_options = spectra_options_c(options)

        n_bands = size(values, 4)
        n_e = size(energies, kind=c_int64_t)
        allocate (out1(n_e * merge(6, 1, path == band_velocity_path), n_bands), &
                  out2(n_e, n_bands))
        ! C's (band, energy) row-major is Fortran's (energy, band)
        if (path == band_greens_path) then
            if (allocated(c_mask)) then
                status = tsrls_band_greens(grid, energies, n_e, c_options, &
                                           c_mask, out1, out2)
            else
                status = tsrls_band_greens(grid, energies, n_e, c_options, &
                                           re_g=out1, im_g=out2)
            end if
        else if (path == band_velocity_path) then
            if (allocated(c_mask)) then
                status = tsrls_band_velocity_dos(grid, energies, n_e, c_options, &
                                                 c_mask, out1, out2)
            else
                status = tsrls_band_velocity_dos(grid, energies, n_e, c_options, &
                                                 tensor=out1, dos=out2)
            end if
        else
            if (allocated(c_mask)) then
                status = tsrls_band_dos(grid, energies, n_e, c_options, &
                                        c_mask, out1, out2)
            else
                status = tsrls_band_dos(grid, energies, n_e, c_options, &
                                        n=out1, dos=out2)
            end if
        end if
        status = finish(status, stat, errmsg)
        if (status /= tsrls_ok) deallocate (out1, out2)
    end subroutine band_call

    ! The body of band_dos_1d, band_greens_1d and band_velocity_dos_1d: C's
    ! indices (b, i) of Fortran arrays (i, b), the mask in the same layout.
    subroutine band_call_1d(values, gradients, energies, options, mask, &
                            path, out1, out2, status, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :)
        real(c_double), intent(in), contiguous :: energies(:)
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :)
        integer, intent(in) :: path
        real(c_double), allocatable, intent(out) :: out1(:, :), out2(:, :)
        integer(c_int), intent(out) :: status
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(tsrls_band_grid_1d) :: grid
        type(tsrls_spectra_options) :: c_options
        integer(c_int8_t), allocatable :: c_mask(:, :)
        integer(c_int64_t) :: n_e, n

        if (any(shape(gradients) /= shape(values))) then
            status = fail(tsrls_invalid_input, "gradients must have the "// &
                          "shape of values, (N, n_bands)", stat, errmsg)
            return
        end if
        n = size(values, 1)
        grid%n_bands = size(values, 2)
        grid%n_nodes = n
        grid%values = c_loc(values)
        grid%values_strides = [n, 1_c_int64_t]
        grid%gradients = c_loc(gradients)
        grid%gradients_strides = [n, 1_c_int64_t]
        if (present(mask)) then
            if (any(shape(mask) /= shape(values))) then
                status = fail(tsrls_invalid_input, &
                              "mask must have the shape of values", &
                              stat, errmsg)
                return
            end if
            c_mask = merge(1_c_int8_t, 0_c_int8_t, mask)
        end if
        c_options = spectra_options_c(options)
        n_e = size(energies, kind=c_int64_t)
        allocate (out1(n_e, size(values, 2)), out2(n_e, size(values, 2)))
        if (path == band_greens_path) then
            if (allocated(c_mask)) then
                status = tsrls_band_greens_1d(grid, energies, n_e, c_options, &
                                              c_mask, out1, out2)
            else
                status = tsrls_band_greens_1d(grid, energies, n_e, c_options, &
                                              re_g=out1, im_g=out2)
            end if
        else if (path == band_velocity_path) then
            if (allocated(c_mask)) then
                status = tsrls_band_velocity_dos_1d(grid, energies, n_e, c_options, &
                                                    c_mask, out1, out2)
            else
                status = tsrls_band_velocity_dos_1d(grid, energies, n_e, c_options, &
                                                    tensor=out1, dos=out2)
            end if
        else
            if (allocated(c_mask)) then
                status = tsrls_band_dos_1d(grid, energies, n_e, c_options, &
                                           c_mask, out1, out2)
            else
                status = tsrls_band_dos_1d(grid, energies, n_e, c_options, &
                                           n=out1, dos=out2)
            end if
        end if
        status = finish(status, stat, errmsg)
        if (status /= tsrls_ok) deallocate (out1, out2)
    end subroutine band_call_1d

    ! The body of band_dos_2d, band_greens_2d and band_velocity_dos_2d:
    ! values(Na, Nb, n_bands) and
    ! gradients(2, Na, Nb, n_bands) described with C's indices (b, i, j[,
    ! a]).
    subroutine band_call_2d(values, gradients, energies, options, mask, &
                            path, out1, out2, status, stat, errmsg)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        real(c_double), intent(in), contiguous :: energies(:)
        type(spectra_options_t), intent(in), optional :: options
        logical, intent(in), optional :: mask(:, :, :)
        integer, intent(in) :: path
        real(c_double), allocatable, intent(out) :: out1(:, :), out2(:, :)
        integer(c_int), intent(out) :: status
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        type(tsrls_band_grid_2d) :: grid
        type(tsrls_spectra_options) :: c_options
        integer(c_int8_t), allocatable :: c_mask(:, :, :)
        integer(c_int64_t) :: n_e

        status = band_grid_2d(values, gradients, mask, grid, c_mask, stat, &
                              errmsg)
        if (status /= tsrls_ok) return
        c_options = spectra_options_c(options)
        n_e = size(energies, kind=c_int64_t)
        allocate (out1(n_e * merge(3, 1, path == band_velocity_path), &
                       size(values, 3)), out2(n_e, size(values, 3)))
        if (path == band_greens_path) then
            if (allocated(c_mask)) then
                status = tsrls_band_greens_2d(grid, energies, n_e, c_options, &
                                              c_mask, out1, out2)
            else
                status = tsrls_band_greens_2d(grid, energies, n_e, c_options, &
                                              re_g=out1, im_g=out2)
            end if
        else if (path == band_velocity_path) then
            if (allocated(c_mask)) then
                status = tsrls_band_velocity_dos_2d(grid, energies, n_e, c_options, &
                                                    c_mask, out1, out2)
            else
                status = tsrls_band_velocity_dos_2d(grid, energies, n_e, c_options, &
                                                    tensor=out1, dos=out2)
            end if
        else
            if (allocated(c_mask)) then
                status = tsrls_band_dos_2d(grid, energies, n_e, c_options, &
                                           c_mask, out1, out2)
            else
                status = tsrls_band_dos_2d(grid, energies, n_e, c_options, &
                                           n=out1, dos=out2)
            end if
        end if
        status = finish(status, stat, errmsg)
        if (status /= tsrls_ok) deallocate (out1, out2)
    end subroutine band_call_2d

    ! The C description of values(Na, Nb, n_bands) and gradients(2, Na, Nb,
    ! n_bands), with C's indices (b, i, j[, a]), and of mask(Na, Nb, n_bands)
    ! as C's row-major (band, i, j) flags (left unallocated without mask).
    function band_grid_2d(values, gradients, mask, grid, c_mask, stat, &
                          errmsg) result(status)
        real(c_double), intent(in), contiguous, target :: values(:, :, :)
        real(c_double), intent(in), contiguous, target :: gradients(:, :, :, :)
        logical, intent(in), optional :: mask(:, :, :)
        type(tsrls_band_grid_2d), intent(out) :: grid
        integer(c_int8_t), allocatable, intent(out) :: c_mask(:, :, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        integer(c_int) :: status

        integer(c_int64_t) :: na, nb
        integer :: i, j, b

        if (size(gradients, 1) /= 2 .or. &
            any(shape(gradients(1, :, :, :)) /= shape(values))) then
            status = fail(tsrls_invalid_input, "gradients must have shape "// &
                          "(2, Na, Nb, n_bands), values (Na, Nb, n_bands)", &
                          stat, errmsg)
            return
        end if
        status = tsrls_ok
        na = size(values, 1)
        nb = size(values, 2)
        grid%n_bands = size(values, 3)
        grid%shape = [na, nb]
        grid%values = c_loc(values)
        grid%values_strides = [na * nb, 1_c_int64_t, na]
        grid%gradients = c_loc(gradients)
        grid%gradients_strides = [2 * na * nb, 2_c_int64_t, 2 * na, 1_c_int64_t]
        if (present(mask)) then
            if (any(shape(mask) /= shape(values))) then
                status = fail(tsrls_invalid_input, &
                              "mask must have the shape of values", &
                              stat, errmsg)
                return
            end if
            allocate (c_mask(size(mask, 2), size(mask, 1), size(mask, 3)))
            do b = 1, size(mask, 3)
                do i = 1, size(mask, 1)
                    do j = 1, size(mask, 2)
                        c_mask(j, i, b) = merge(1_c_int8_t, 0_c_int8_t, &
                                                mask(i, j, b))
                    end do
                end do
            end do
        end if
    end function band_grid_2d

    ! Copies the C weights h into first, bands (1-based) and weights, with
    ! node the 0-based flat node index, and releases h.
    function read_band_weights(h, n_e, result, node, stat, errmsg) &
        result(status)
        type(c_ptr), intent(in) :: h
        integer(c_int64_t), intent(in) :: n_e
        type(band_delta_weights_result_t), intent(inout) :: result
        integer(c_int64_t), allocatable, intent(out) :: node(:)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        integer(c_int) :: status

        integer(c_int64_t), allocatable :: start(:), band(:)
        integer(c_int64_t) :: nnz

        nnz = tsrls_band_weights_count(h)
        allocate (start(n_e + 1), band(nnz), node(nnz), result%weights(nnz))
        status = tsrls_band_weights_get(h, start, band, node, result%weights)
        call tsrls_band_weights_free(h)
        status = finish(status, stat, errmsg)
        if (status /= tsrls_ok) then
            deallocate (result%weights)
            return
        end if
        result%first = int(start) + 1
        result%bands = int(band) + 1
    end function read_band_weights

    ! The C description of values(Na, Nb, Nc, n_bands) and gradients(3, Na,
    ! Nb, Nc, n_bands): C's indices (b, i, j, k[, a]).
    function band_grid(values, gradients, grid, stat, errmsg) result(status)
        real(c_double), intent(in), contiguous, target :: values(:, :, :, :)
        real(c_double), intent(in), contiguous, target :: &
            gradients(:, :, :, :, :)
        type(tsrls_band_grid), intent(out) :: grid
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        integer(c_int) :: status

        integer(c_int64_t) :: na, nb, nc

        if (size(gradients, 1) /= 3 .or. &
            any(shape(gradients(1, :, :, :, :)) /= shape(values))) then
            status = fail(tsrls_invalid_input, "gradients must have shape "// &
                          "(3, Na, Nb, Nc, n_bands), values (Na, Nb, Nc, "// &
                          "n_bands)", stat, errmsg)
            return
        end if
        status = tsrls_ok
        na = size(values, 1)
        nb = size(values, 2)
        nc = size(values, 3)
        grid%n_bands = size(values, 4)
        grid%shape = [na, nb, nc]
        grid%values = c_loc(values)
        grid%values_strides = [na * nb * nc, 1_c_int64_t, na, na * nb]
        grid%gradients = c_loc(gradients)
        grid%gradients_strides = [3 * na * nb * nc, 3_c_int64_t, 3 * na, &
                                  3 * na * nb, 1_c_int64_t]
    end function band_grid

    ! mask(Na, Nb, Nc, n_bands) as C's row-major (band, i, j, k) flags.
    function row_major_mask(mask) result(c_mask)
        logical, intent(in) :: mask(:, :, :, :)
        integer(c_int8_t), allocatable :: c_mask(:, :, :, :)
        integer :: i, j, k, b

        allocate (c_mask(size(mask, 3), size(mask, 2), size(mask, 1), &
                         size(mask, 4)))
        do b = 1, size(mask, 4)
            do i = 1, size(mask, 1)
                do j = 1, size(mask, 2)
                    do k = 1, size(mask, 3)
                        c_mask(k, j, i, b) = merge(1_c_int8_t, 0_c_int8_t, &
                                                   mask(i, j, k, b))
                    end do
                end do
            end do
        end do
    end function row_major_mask

    function spectra_options_c(options) result(c)
        type(spectra_options_t), intent(in), optional :: options
        type(tsrls_spectra_options) :: c
        type(spectra_options_t) :: o

        if (present(options)) o = options
        c%max_depth = o%max_depth
        c%volume_prefactor = o%volume_prefactor
        c%degeneracy = o%degeneracy
        c%num_threads = o%num_threads
    end function spectra_options_c

    ! The outcome of a C call that returned `status`: success, or a failure
    ! described by tsrls_last_error.
    ! --- subperiodic systems and sections of a zone (subperiodic.hpp) ------
    !
    ! b(3, d) holds the d periodic reciprocal vectors as columns, in the
    ! units of the wave vector the derivatives are taken with respect to:
    ! for phonopy's group velocities (THz Angstrom), the b_j with a_i . b_j
    ! = delta_ij (no factor 2 pi), a_i the lattice vectors.

    !> dW/du_a = 2 |omega| v . b_a for W = omega |omega| at n points:
    !> omega(n), v(3, n) the Cartesian group velocities, dw(d, n). For a
    !> grid, omega(Na, Nb, n_bands) and v(3, Na, Nb, n_bands) flattened
    !> (reshape) give dw reshaped to gradients(d, Na, Nb, n_bands).
    subroutine reduced_gradients(omega, v, b, dw, stat, errmsg)
        real(c_double), intent(in), contiguous :: omega(:), v(:, :), b(:, :)
        real(c_double), allocatable, intent(out) :: dw(:, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        real(c_double), allocatable :: out(:, :)
        integer(c_int) :: status

        if (size(v, 1) /= 3 .or. size(v, 2) /= size(omega) .or. &
            size(b, 1) /= 3) then
            if (fail(tsrls_invalid_input, "reduced_gradients needs v(3, n) "// &
                     "and b(3, d)", stat, errmsg) /= tsrls_ok) return
        end if
        allocate (out(size(b, 2), size(omega)))
        status = tsrls_reduced_gradients(int(size(omega), c_int64_t), omega, &
                                         v, int(size(b, 2), c_int), b, out)
        if (finish(status, stat, errmsg) /= tsrls_ok) return
        call move_alloc(out, dw)
    end subroutine reduced_gradients

    !> U^H (dD/du_a) U = sum_c b(c, a) U^H (dD/dq_c) U at n points:
    !> cartesian(n_bands, n_bands, 3, n) to reduced(n_bands, n_bands, d, n),
    !> the velocities of the grids.
    subroutine reduced_velocity_matrices(cartesian, b, reduced, stat, errmsg)
        complex(c_double_complex), intent(in), contiguous :: &
            cartesian(:, :, :, :)
        real(c_double), intent(in), contiguous :: b(:, :)
        complex(c_double_complex), allocatable, intent(out) :: &
            reduced(:, :, :, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        complex(c_double_complex), allocatable :: out(:, :, :, :)
        integer(c_int) :: status

        ! (the C interface reads each matrix transposed, which commutes with
        ! the linear combination)
        if (size(cartesian, 1) /= size(cartesian, 2) .or. &
            size(cartesian, 3) /= 3 .or. size(b, 1) /= 3) then
            if (fail(tsrls_invalid_input, "reduced_velocity_matrices needs "// &
                     "cartesian(n, n, 3, :) and b(3, d)", stat, errmsg) &
                /= tsrls_ok) return
        end if
        allocate (out(size(cartesian, 1), size(cartesian, 1), size(b, 2), &
                      size(cartesian, 4)))
        status = tsrls_reduced_velocity_matrices( &
                 int(size(cartesian, 4), c_int64_t), &
                 int(size(cartesian, 1), c_int64_t), cartesian, &
                 int(size(b, 2), c_int), b, out)
        if (finish(status, stat, errmsg) /= tsrls_ok) return
        call move_alloc(out, reduced)
    end subroutine reduced_velocity_matrices

    !> The nodes of a section of a crystal's zone, in its reduced
    !> coordinates: q0 + sum_a ((i_a - 1) / n_a) G(:, a) for the linearly
    !> independent integer vectors G(3, d) and the grid sizes n(d), as
    !> points(3, n_1 * ... * n_d) with i_1 fastest (reshape to (3, n_1,
    !> ..., n_d) for the grids' nodes). Node 1 is q0, so Gamma is a node
    !> (offset 0) when q0 = 0.
    subroutine zone_section(q0, G, n, points, stat, errmsg)
        real(c_double), intent(in) :: q0(3)
        integer, intent(in) :: G(:, :), n(:)
        real(c_double), allocatable, intent(out) :: points(:, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        real(c_double), allocatable :: out(:, :)
        integer(c_int), allocatable :: Gr(:, :)
        integer(c_int64_t), allocatable :: nr(:)
        integer(c_int) :: status
        integer :: d

        d = size(n)
        if (size(G, 1) /= 3 .or. size(G, 2) /= d .or. d < 1 .or. d > 3 .or. &
            any(n < 1)) then
            if (fail(tsrls_invalid_input, "zone_section needs G(3, d) and "// &
                     "n(d) >= 1, d <= 3", stat, errmsg) /= tsrls_ok) return
        end if
        ! the C layout is row-major: the axes reversed put i_1 fastest
        Gr = int(G(:, d:1:-1), c_int)
        nr = int(n(d:1:-1), c_int64_t)
        allocate (out(3, product(n)))
        status = tsrls_zone_section(q0, int(d, c_int), Gr, nr, out)
        if (finish(status, stat, errmsg) /= tsrls_ok) return
        call move_alloc(out, points)
    end subroutine zone_section

    !> The section's Cartesian reciprocal vectors, vectors(:, a) = sum_i
    !> G(i, a) recip(:, i), from the crystal's reciprocal vectors as the
    !> columns of recip(3, 3): the b of reduced_gradients for the section.
    subroutine section_vectors(G, recip, vectors, stat, errmsg)
        integer, intent(in) :: G(:, :)
        real(c_double), intent(in) :: recip(3, 3)
        real(c_double), allocatable, intent(out) :: vectors(:, :)
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg

        real(c_double), allocatable :: out(:, :)
        integer(c_int) :: status

        if (size(G, 1) /= 3) then
            if (fail(tsrls_invalid_input, "section_vectors needs G(3, d)", &
                     stat, errmsg) /= tsrls_ok) return
        end if
        allocate (out(3, size(G, 2)))
        status = tsrls_section_vectors(int(size(G, 2), c_int), &
                                       int(G, c_int), recip, out)
        if (finish(status, stat, errmsg) /= tsrls_ok) return
        call move_alloc(out, vectors)
    end subroutine section_vectors

    function finish(status, stat, errmsg) result(s)
        integer(c_int), intent(in) :: status
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        integer(c_int) :: s

        if (status == tsrls_ok) then
            s = tsrls_ok
            if (present(stat)) stat = 0
            if (present(errmsg)) errmsg = ""
        else
            s = fail(status, c_string(tsrls_last_error()), stat, errmsg)
        end if
    end function finish

    ! A failure: reported through stat and errmsg, or error stop without
    ! stat. Returns code.
    function fail(code, message, stat, errmsg) result(s)
        integer(c_int), intent(in) :: code
        character(*), intent(in) :: message
        integer, intent(out), optional :: stat
        character(:), allocatable, intent(out), optional :: errmsg
        integer(c_int) :: s

        if (.not. present(stat)) error stop "tres_serols: "//message
        s = code
        stat = code
        if (present(errmsg)) errmsg = message
    end function fail

end module tres_serols
