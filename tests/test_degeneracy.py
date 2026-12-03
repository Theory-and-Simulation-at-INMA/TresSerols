"""
Tests for tres_serols._degeneracy: detecting touching band pairs, planning
the per-cube treatment, and the phonon driver.
"""

import numpy as np
import pytest
from fixtures import (
    DELTA,
    TWO_PI,
    CosineBranch,
    TouchingPairModel,
    per_band,
    phonon_both,
)

from tres_serols import BandGrid, PhononGrid
from tres_serols._degeneracy import (
    DegeneracyReport,
    PairContact,
    diagnose_degeneracies,
    periodic_components,
    plan_channels,
)

THIRD = CosineBranch(0.8, 0.1, 0.05, 6.0)


class PointContactModel(TouchingPairModel):
    """Same as TouchingPairModel but with a complex off-diagonal term, so the
    gap 2 sqrt(d**2 + c**2 + e**2) vanishes only where all of sin(2 pi w),
    sin(2 pi u) and sin(2 pi v) do: isolated points (Weyl-like contacts)."""

    def dynmat(self, q):
        u, v, w = q[:, 0], q[:, 1], q[:, 2]
        m = 0.5 * (self.a.value(u, v, w) + self.b.value(u, v, w))
        d = self.beta * np.sin(TWO_PI * w)
        c = self.gamma * np.sin(TWO_PI * u)
        e = self.gamma * np.sin(TWO_PI * v)
        H = np.zeros((len(q), 2, 2), dtype=complex)
        H[:, 0, 0], H[:, 1, 1] = m + d, m - d
        H[:, 0, 1], H[:, 1, 0] = c + 1j * e, c - 1j * e
        return H


def data_of(model, N):
    W, gW = model.bands_on_grid(N)
    return BandGrid(W, gW)


def eig_of(model, N):
    return model.eigenvectors_on_grid(N)


# --- periodic connected components ---------------------------------------


def test_components_merge_across_the_periodic_boundary():
    m = np.zeros((6, 6, 6), dtype=bool)
    m[0, 2, 2] = m[5, 2, 2] = True  # neighbors through the boundary
    m[3, 3, 3] = True  # separate
    labels, n = periodic_components(m)
    assert n == 2
    assert labels[0, 2, 2] == labels[5, 2, 2] != labels[3, 3, 3]


def test_components_line_wrapping_the_cell_is_one_component():
    m = np.zeros((8, 8, 8), dtype=bool)
    m[:, 1, 1] = True
    labels, n = periodic_components(m)
    assert n == 1 and np.all(labels[:, 1, 1] == 1)


# --- diagnosis --------------------------------------------------------------


def test_line_contacts_are_extended_and_separated_bands_are_not():
    rep = diagnose_degeneracies(
        data_of(TouchingPairModel(third_band=THIRD, mixing_seed=4), 8)
    )
    assert [c.kind for c in rep.contacts] == ["extended", "none"]
    assert rep.extended_pairs == ((0, 1),)
    assert "extended contact" in rep.summary()


def test_isolated_contacts_are_points():
    rep = diagnose_degeneracies(data_of(PointContactModel(), 8))
    (c,) = rep.contacts
    assert c.n_flagged > 0 and c.kind == "point"
    assert not c.extended_mask.any()


# --- per-cube plan ------------------------------------------------------------


def _report_with(masks, distances, triple_distance, N=6):
    contacts = tuple(
        PairContact(
            pair=(n, n + 1),
            min_gap=0.0,
            min_distance=0.0,
            n_flagged=int(m.sum()),
            components=(),
            extended_mask=m,
            distance=d,
        )
        for n, (m, d) in enumerate(zip(masks, distances))
    )
    return DegeneracyReport(
        grid_shape=(N, N, N),
        alpha=1.0,
        max_point_span=5,
        contacts=contacts,
        triple_distance=tuple(triple_distance),
    )


def _every_band_cube_covered_once(plan):
    covered = plan.single_cubes.astype(int)
    for (a, b), m in plan.pair_cubes.items():
        covered[a] += m
        covered[b] += m
    return np.all(covered == 1)


def test_plan_pairs_an_isolated_contact():
    N = 6
    far = np.full((N, N, N), 10.0)
    m01 = np.zeros((N, N, N), dtype=bool)
    m01[1, 1, 1] = True
    d01 = np.where(m01, 0.3, 10.0)
    plan = plan_channels(
        _report_with([m01, np.zeros_like(m01)], [d01, far], [far], N),
        n_bands=3,
    )
    cubes = plan.pair_cubes[(0, 1)]
    assert set(plan.pair_cubes) == {(0, 1)}
    assert (
        cubes.sum() == 8 and cubes[1, 1, 1] and cubes[0, 0, 0]
    )  # the 8 cubes around the node
    assert not plan.triple_cubes.any() and not plan.conflict_cubes.any()
    assert _every_band_cube_covered_once(plan)


def test_plan_two_contacts_sharing_a_band_is_a_conflict_not_a_triple_contact():
    # (0,1) and (1,2) both reach the cubes around node (3,3,3) but at different
    # places: the three-band spread says the bands do not all meet there.
    N = 6
    m = np.zeros((N, N, N), dtype=bool)
    m[3, 3, 3] = True
    d01 = np.where(m, 0.2, 10.0)
    d12 = np.where(m, 0.7, 10.0)
    far = np.full((N, N, N), 10.0)
    plan = plan_channels(_report_with([m, m], [d01, d12], [far], N), n_bands=3)
    assert not plan.pair_cubes  # neither pair is isolated there
    assert not plan.triple_cubes.any()
    assert plan.conflict_cubes.sum() == 8
    assert plan.single_cubes.all()
    assert "different places" in plan.summary()


def test_plan_genuine_triple_contact_stays_per_band():
    N = 6
    m = np.zeros((N, N, N), dtype=bool)
    m[3, 3, 3] = True
    d = np.where(m, 0.2, 10.0)
    triple = np.where(m, 0.4, 10.0)  # all three bands meet near node (3,3,3)
    plan = plan_channels(_report_with([m, m], [d, d], [triple], N), n_bands=3)
    assert not plan.pair_cubes
    assert plan.triple_cubes.sum() == 8 and not plan.conflict_cubes.any()
    assert plan.single_cubes.all()
    assert "three bands meet" in plan.summary()


def test_allowed_pairs_restricts_the_pair_treatment():
    N = 6
    m = np.zeros((N, N, N), dtype=bool)
    m[1, 1, 1] = True
    d = np.where(m, 0.3, 10.0)
    far = np.full((N, N, N), 10.0)
    plan = plan_channels(
        _report_with([m, np.zeros_like(m)], [d, far], [far], N),
        n_bands=3,
        allowed_pairs=[(1, 2)],
    )
    assert not plan.pair_cubes and plan.single_cubes.all()


# --- selective scan and driver ------------------------------------------------


def test_selective_scan_matches_full_scan_when_everything_is_selected():
    data = data_of(TouchingPairModel(third_band=THIRD, mixing_seed=4), 6)
    Wq = np.linspace(0.5, 7.0, 7)
    full = per_band(data, Wq, max_depth=3)
    sel = per_band(
        data, Wq, max_depth=3, mask=np.ones(data.values.shape, bool)
    )
    for a, b in ((full.N, sel.N), (full.dos, sel.dos), (full.re_g, sel.re_g)):
        assert np.allclose(a.per_band, b.per_band, rtol=1e-12, atol=0.0)


@pytest.fixture(scope="module")
def auto_result():
    model = TouchingPairModel(third_band=THIRD, mixing_seed=4)
    data = data_of(model, 8)
    Wq = np.linspace(data.values.min() - 0.3, data.values.max() + 0.3, 50)
    return (
        data,
        Wq,
        phonon_both(
            PhononGrid(
                data.values, data.gradients, eigenvectors=eig_of(model, 8)
            ),
            Wq,
            max_depth=3,
        ),
    )


def test_auto_sum_rule_and_bookkeeping(auto_result):
    data, _, r = auto_result
    assert r.sum_rule_error() < 1e-9
    assert (0, 1) in r.channels and r.stats
    assert np.allclose(r.N.total, r.N.per_channel.sum(axis=0))
    assert np.allclose(r.im_g.total, -np.pi * r.dos.total)
    assert r.dos.total.min() >= 0.0


def test_auto_total_is_close_to_per_band(auto_result):
    # both approximate the same integral; the difference is the per-band
    # kink error near the contact lines, which is small in N(W)
    data, Wq, r = auto_result
    one_by_one = per_band(data, Wq, max_depth=3)
    assert np.abs(r.N.total - one_by_one.N.total).max() < 5e-3


def test_auto_without_contacts_is_exactly_the_per_band_path():
    model = TouchingPairModel(third_band=THIRD, mixing_seed=4)
    data = data_of(model, 6)
    only_third = BandGrid(data.values[2:], data.gradients[2:])
    Wq = np.linspace(4.0, 9.0, 12)
    r = phonon_both(only_third, Wq, max_depth=3)
    one_by_one = per_band(only_third, Wq, max_depth=3)
    assert r.channels == ((0,),) and not r.plan.pair_cubes
    assert np.allclose(
        r.re_g.total, one_by_one.re_g.total, rtol=1e-12, atol=0.0
    )


def test_auto_without_eigenvectors_falls_back_with_a_warning():
    data = data_of(TouchingPairModel(), 6)
    Wq = np.linspace(0.0, 5.0, 10)
    with pytest.warns(UserWarning, match="no eigenvectors"):
        r = phonon_both(data, Wq, max_depth=3)
    one_by_one = per_band(data, Wq, max_depth=3)
    # the same engine; phonon_both's W (through omega and back) can differ
    # by an ulp, which can move a turning-point breakpoint: ~1e-12
    assert np.allclose(
        r.re_g.total, one_by_one.re_g.total, rtol=1e-10, atol=0.0
    )


def test_auto_rejects_cubes_where_the_pair_subspace_jumps(auto_result):
    # every (band, cube) covered exactly once, rejected cubes included
    _, _, r = auto_result
    plan = r.plan
    covered = plan.single_cubes.astype(int)
    for (a, b), m in plan.pair_cubes.items():
        covered[a] += m
        covered[b] += m
    assert np.all(covered == 1)
    for p, m in plan.rejected_cubes.items():
        assert not (m & plan.pair_cubes.get(p, np.zeros_like(m))).any()
