"""
Tests for tres_serols.symmetry: symmetry operations and their representation
on displacement patterns, irreducibility of degenerate sets, and
symmetry-enforced contacts on a Gamma-centred grid. Uses spring crystals
(fixtures.SpringCrystal), whose dynamical matrices have the full symmetry of
their structure by construction.
"""

import numpy as np
import pytest
from fixtures import (
    cscl_crystal,
    per_band,
    phonon_both,
    simple_cubic_crystal,
)

from tres_serols import PhononGrid
from tres_serols.symmetry import (
    CrystalSymmetry,
    check_grid_symmetry,
    degenerate_sets,
    hermitian_commutant,
    invariant_decomposition,
    little_groups_on_grid,
    operator_matrices,
    symmetry_contacts,
)


def sym_of(crystal):
    return CrystalSymmetry.from_cell(
        crystal.lattice, crystal.positions, crystal.numbers
    )


def test_operations_and_atom_mapping():
    sc, cs = sym_of(simple_cubic_crystal()), sym_of(cscl_crystal())
    assert (sc.n_ops, sc.number) == (48, 221) and (cs.n_ops, cs.number) == (
        48,
        221,
    )
    for sym in (sc, cs):
        # R r_a + t = r_sigma(a) + L_a
        img = (
            np.einsum("kij,aj->kai", sym.rotations, sym.positions)
            + sym.translations[:, None]
        )
        assert np.allclose(
            img, sym.positions[sym.permutation] + sym.lattice_shifts
        )
        assert np.allclose(
            np.einsum("kji,kjl->kil", sym.rotations_cart, sym.rotations_cart),
            np.eye(3),
        )


@pytest.mark.parametrize("make", [simple_cubic_crystal, cscl_crystal])
def test_representation_commutes_with_the_dynamical_matrix(make):
    crystal = make()
    sym = sym_of(crystal)
    N = 4
    uni, anti = little_groups_on_grid(sym, N)
    assert uni[0, 0, 0].all() and anti[0, 0, 0].all()
    for node in np.ndindex(N, N, N):
        q = np.array(node) / N
        D = crystal.dynmat(q)[0]
        for op in np.flatnonzero(uni[node]):
            G = sym.representation(q, op)
            assert np.allclose(G @ D, D @ G, atol=1e-12)
            assert np.allclose(G @ np.conj(G.T), np.eye(len(G)))
        for op in np.flatnonzero(anti[node]):  # T {R|t}: G D* = D G
            G = sym.representation(-q, op)
            assert np.allclose(G @ np.conj(D), D @ G, atol=1e-12)


def test_hermitian_commutant_detects_reducibility():
    # the 2D irrep of C3v-like rotation matrices is irreducible; a diagonal
    # (reducible) representation is not
    c, s = np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)
    rot = np.array([[c, -s], [s, c]], complex)
    mirror = np.array([[1, 0], [0, -1]], complex)
    assert len(hermitian_commutant([rot, mirror])) == 1
    assert len(hermitian_commutant([mirror])) == 2
    parts = invariant_decomposition([mirror])
    assert sorted(p.shape[1] for p in parts) == [1, 1]
    # complex 1D irreps paired by an antiunitary operation become irreducible
    w = np.exp(2j * np.pi / 3)
    assert len(hermitian_commutant([np.diag([w, np.conj(w)])])) == 2
    assert (
        len(
            hermitian_commutant(
                [np.diag([w, np.conj(w)])],
                [np.array([[0, 1], [1, 0]], complex)],
            )
        )
        == 1
    )


@pytest.mark.parametrize(
    "make, accidental", [(cscl_crystal, False), (simple_cubic_crystal, True)]
)
def test_degenerate_sets_at_nodes(make, accidental):
    # CsCl: every degeneracy at the nodes is enforced by symmetry. The simple
    # cubic spring model (with these particular springs) also has accidental
    # ones, e.g. at q = (1/3, 1/3, 1/2): two bands equal to 5.0 that belong to
    # different one-dimensional irreducible representations -- they must be
    # recognized as reducible.
    crystal = make()
    sym = sym_of(crystal)
    N = 6
    W, gW, U, V = crystal.grid_data(N)
    uni, anti = little_groups_on_grid(sym, N)
    enforced = reducible = 0
    for node in np.ndindex(N, N, N):
        q = np.array(node) / N
        for s in degenerate_sets(W[(slice(None),) + node]):
            if len(s) > 1:
                Mu, Ma = operator_matrices(
                    sym,
                    q,
                    U[node][:, s],
                    np.flatnonzero(uni[node]),
                    np.flatnonzero(anti[node]),
                )
                if len(hermitian_commutant(Mu, Ma)) == 1:
                    enforced += 1
                else:
                    reducible += 1
                    assert len(invariant_decomposition(Mu, Ma)) == len(s)
    assert enforced > 0
    assert (reducible > 0) == accidental


def test_grid_symmetry_check():
    crystal = cscl_crystal()
    sym = sym_of(crystal)
    W, *_ = crystal.grid_data(6)
    assert check_grid_symmetry(sym, W) < 1e-10
    Ws, *_ = crystal.grid_data(6, delta=0.037)
    assert check_grid_symmetry(sym, Ws) > 1e-3


def test_symmetry_contacts_on_simple_cubic():
    crystal = simple_cubic_crystal()
    sym = sym_of(crystal)
    N = 6
    W, gW, U, V = crystal.grid_data(N)
    sc = symmetry_contacts(sym, W, U)
    assert sc.accidental_nodes > 0  # see test_degenerate_sets_at_nodes
    assert sc.node_sets.get(3, 0) >= 1  # the acoustic triplet at Gamma
    assert sc.triple_cubes[0, 0, 0] and sc.triple_cubes[-1, -1, -1]
    assert sc.pair_cubes and sc.n_pair_segments > 0
    # the transverse doublet along the cube axis (q = (x, 0, 0)): the cubes
    # containing the segment from (1,0,0) to (2,0,0) need a pair
    needed = [m[1, 0, 0] or m[1, -1, -1] for m in sc.pair_cubes.values()]
    assert any(needed)


def test_auto_with_symmetry():
    crystal = cscl_crystal()
    sym = sym_of(crystal)
    N = 6
    W, gW, U, V = crystal.grid_data(N)
    data = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
    Wq = np.linspace(-0.1, W.max() * 1.05, 40)
    r = phonon_both(data, Wq, symmetry=sym, max_depth=3)
    assert r.sum_rule_error() < 1e-9
    assert "operations" in r.symmetry_summary
    old = per_band(data, Wq, max_depth=3)
    assert np.abs(r.N.total - old.N.total).max() < 2e-2
    with pytest.raises(ValueError, match="not invariant"):
        Ws, gWs, Us, _ = crystal.grid_data(N, delta=0.037)
        phonon_both(
            PhononGrid(Ws, gWs, eigenvectors=Us),
            Wq,
            symmetry=sym,
        )
