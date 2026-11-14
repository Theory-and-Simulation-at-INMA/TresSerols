"""The driver's plans with and without resolve_conflicts against the
harness: the cubes each gives to pairs, scored by the gain the harness
measures there (the share of the per-band error removed), and the
prediction of the rule rebuilt in the harness.

usage: check_plan.py silicon|bas|tinisn ..."""

import sys

import numpy as np
from harness import (
    LOADERS,
    best_pairs,
    corner_gaps,
    measure,
    pair_needs,
    resolve,
)

from tres_serols import BlockOptions, phonon_greens, phonopy_grid


def driver_plan(grid, resolve_conflicts):
    r = phonon_greens(
        grid,
        np.array([1.0]),
        max_depth=3,
        gamma_acoustic_radius=2,
        blocks=BlockOptions(resolve_conflicts=resolve_conflicts),
    )
    return r.plan


def as_array(cubes, n, nc):
    """{pair: (Na, Nb, Nc) mask} -> (n_pairs, n_cubes)."""
    out = np.zeros((n - 1, nc), bool)
    for (b, _), m in cubes.items():
        out[b] = np.asarray(m, bool).reshape(-1)
    return out


def main(name):
    m = measure(name)
    W, shape, gain = m["W"], m["shape"], m["gain"]
    n = W.shape[0]
    nc = int(np.prod(shape))
    total = m["e_band"].sum()
    best = best_pairs(np.maximum(gain, 0))
    g_best = (np.maximum(gain, 0) * best).sum()

    grid = phonopy_grid(LOADERS[name](), 12)
    gaps = corner_gaps(W, shape)
    need = pair_needs(m["report"], shape)

    def by_gap(b, both):
        f = np.zeros(nc, bool)
        return gaps[b] <= gaps[b + 1], gaps[b + 1] < gaps[b], f

    predicted, _, _ = resolve(need, by_gap)
    print(f"\n=== {name}")
    for label, flag in (("per band", False), ("resolve_conflicts", True)):
        plan = driver_plan(grid, flag)
        sel = as_array(plan.pair_cubes, n, nc)
        g = (gain * sel).sum()
        line = (
            f"  {label:>17}: pair cubes {int(sel.sum()):5d}, removes "
            f"{100 * g / total:6.2f} % ({100 * g / g_best:5.1f} % of the "
            f"best)"
        )
        if flag:
            # the driver also gives Gamma's cubes to the acoustic block and
            # rejects cubes failing the isolation guard: compare elsewhere
            rejected = as_array(plan.rejected_cubes, n, nc)
            acoustic = (
                np.asarray(plan.acoustic_cubes, bool).reshape(-1)
                if plan.acoustic_cubes is not None
                else np.zeros(nc, bool)
            )
            mine = (sel | rejected)[:, ~acoustic]
            theirs = predicted[:, ~acoustic]
            line += (
                f"; matches the prediction in "
                f"{100 * (mine == theirs).mean():.2f} % of (pair, cube)"
            )
        print(line)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        main(name)
