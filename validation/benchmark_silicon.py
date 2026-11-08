"""
Timing and memory benchmark on silicon (phonopy force constants,
examples/si_phonopy_data): phonopy's tetrahedron DOS on a Gamma-centred
32^3 mesh against TresSerols on a Gamma-centred 12^3 grid, with the
settings of validation/phonopy_silicon_demo.py (max_depth 3, the acoustic
block within 2 cubes of Gamma), along both of TresSerols' paths:

- the DOS path (tres_serols.phonon_dos: N and g), at 1000 frequencies over
  0-1.05 omega_max, as many as phonopy's DOS: the comparison with phonopy;
- the Green's-function path (tres_serols.phonon_greens: Re G and Im G), at
  999 values of W, 800 over 0-1.05 W_max plus 199 below W = 450
  (rad/ps)^2, as in the demo.

Each workload runs in its own process, so its peak resident memory
(ru_maxrss) is its own:

- phonopy: the 32^3 mesh (frequencies at the irreducible q-points) and the
  tetrahedron DOS at 1000 frequencies;
- dos, greens: the phonon calculation on the 12^3 grid (frequencies and
  group velocities; eigenvectors and velocity matrices, both from phonopy),
  then phonon_dos or phonon_greens end to end;
- stages_dos, stages_greens: the same work, stage by stage, through the
  library's building blocks (detection and plan, the Gamma treatment, the
  pairs' patches and integrals, the per-band scan), checked to add up to
  the driver's totals.

Run from the repository root:  uv run python validation/benchmark_silicon.py
Writes benchmark_silicon.json in the current directory.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MESH_PHONOPY = 32
N = 12
MAX_DEPTH = 3
GAMMA_RADIUS = 2
LOW_W_MAX = 450.0
N_FREQUENCIES = 1000


def peak_mib() -> float:
    """Peak resident memory of this process so far, MiB."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


class Clock:
    def __init__(self):
        self.times, self.memory = {}, {}

    def __call__(self, name, f, *args, **kw):
        t = time.perf_counter()
        out = f(*args, **kw)
        self.times[name] = time.perf_counter() - t
        self.memory[name] = peak_mib()
        return out


def frequencies(W_max):
    """The DOS path's points: omega (rad/ps)."""
    return np.linspace(0.0, np.sqrt(W_max) * 1.05, N_FREQUENCIES)


def energies(W_max):
    """The Green's-function path's points: W = omega^2 ((rad/ps)^2)."""
    return np.concatenate(
        [
            np.linspace(0.0, W_max * 1.05, 800),
            np.linspace(0.0, LOW_W_MAX, 200)[1:],
        ]
    )


def run_phonopy():
    from phonopy_silicon_demo import load_silicon_calculator

    clock = Clock()
    ph = clock("load", load_silicon_calculator)
    base = peak_mib()
    clock(
        "mesh",
        ph.run_mesh,
        [MESH_PHONOPY] * 3,
        is_gamma_center=True,
    )
    f_max = ph.mesh.frequencies.max() * 1.05
    clock(
        "tetrahedron_dos",
        ph.run_total_dos,
        freq_min=0.0,
        freq_max=f_max,
        freq_pitch=f_max / (N_FREQUENCIES - 1),
        use_tetrahedron_method=True,
    )
    return dict(
        times=clock.times,
        peak_mib=clock.memory,
        baseline_mib=base,
        n_irreducible_q=int(len(ph.mesh.qpoints)),
        n_frequencies=int(len(ph.total_dos.frequency_points)),
    )


def phonon_data(clock, ph):
    from phonopy_silicon_demo import (
        grid_eigenvectors_and_velocity_matrices,
        sample_bands_on_grid,
    )

    W, gW = clock("bands_and_group_velocities", sample_bands_on_grid, ph, N)
    U, V = clock(
        "eigenvectors_and_velocity_matrices",
        grid_eigenvectors_and_velocity_matrices,
        ph,
        N,
    )
    return W, gW, U, V


def run_driver(greens):
    from phonopy_silicon_demo import load_silicon_calculator

    from tres_serols import PhononGrid, phonon_dos, phonon_greens

    clock = Clock()
    ph = clock("load", load_silicon_calculator)
    base = peak_mib()
    W, gW, U, V = phonon_data(clock, ph)
    grid = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
    points = energies(W.max()) if greens else frequencies(W.max())
    name = "phonon_greens" if greens else "phonon_dos"
    r = clock(
        name,
        phonon_greens if greens else phonon_dos,
        grid,
        points,
        max_depth=MAX_DEPTH,
        gamma_acoustic_radius=GAMMA_RADIUS,
    )
    arrays = dict(
        W_and_gradients=W.nbytes + gW.nbytes,
        eigenvectors=U.nbytes,
        velocity_matrices=V.nbytes,
    )
    out = dict(
        times=clock.times,
        peak_mib=clock.memory,
        baseline_mib=base,
        input_mib={k: v / 2**20 for k, v in arrays.items()},
        n_points=int(len(points)),
        plan=r.plan.summary(),
        stats={str(k): v for k, v in r.stats.items()},
    )
    if not greens:
        out["sum_rule_error"] = r.sum_rule_error()
    return out


def run_stages(greens):
    """The work of phonon_dos or phonon_greens, stage by stage (see the
    module doc), in W (the DOS path at W = omega^2 of its frequencies)."""
    from phonopy_silicon_demo import load_silicon_calculator

    from tres_serols import (
        BandGrid,
        PhononGrid,
        band_dos,
        band_greens,
        phonon_dos,
        phonon_greens,
    )
    from tres_serols._acoustic import (
        GAMMA_BOX,
        acoustic_block_patches,
        check_gamma_isolation,
        enforce_acoustic_zero,
        fit_gamma_model,
        gamma_box_cubes,
        gamma_node,
        gamma_region,
        integrate_block3_patches,
        integrate_gamma_cubes,
    )
    from tres_serols._degeneracy import diagnose_degeneracies, plan_channels
    from tres_serols._pairs import (
        PairGridData,
        integrate_pair_patches,
        pair_patches,
    )

    ph = load_silicon_calculator()
    W, gW, U, V = phonon_data(Clock(), ph)
    grid = PhononGrid(W, gW, eigenvectors=U, velocity_matrices=V)
    opts = dict(max_depth=MAX_DEPTH, gamma_acoustic_radius=GAMMA_RADIUS)
    # the driver's own plan and totals, to check against: N and Re G
    # (Green's-function path), or N and g_W = g(omega) / (2 omega) (DOS
    # path, omega > 0)
    if greens:
        Wq = energies(W.max())
        r = phonon_greens(grid, Wq, **opts)
        ref = dict(re_g=r.re_g.total, dos=-r.im_g.total / np.pi)
    else:
        omega = frequencies(W.max())
        Wq = omega * omega
        r = phonon_dos(grid, omega, **opts)
        with np.errstate(divide="ignore", invalid="ignore"):
            ref = dict(N=r.N.total, dos=r.dos.total / (2.0 * omega))
    plan = r.plan
    clock = Clock()
    t = {}

    node = gamma_node(W.shape[1:], 0.0)
    data = enforce_acoustic_zero(BandGrid(W, gW), node)

    def detection():
        report = diagnose_degeneracies(data)
        return plan_channels(report, data.n_bands)

    clock("detection", detection)

    def gamma():
        check_gamma_isolation(data, U, node, GAMMA_BOX + GAMMA_RADIUS)
        model = fit_gamma_model(data, U, V, node)
        box = gamma_box_cubes(data.shape, node)
        region = gamma_region(data.shape, 0.0, GAMMA_RADIUS) | box
        patches = acoustic_block_patches(data, U, region & ~box, V)
        keep = plan.acoustic_cubes[tuple(patches.cubes.T)]
        t0 = time.perf_counter()
        a = integrate_gamma_cubes(
            model, data.shape, Wq, extent=GAMMA_BOX, want_re_g=greens
        )
        t["gamma_model_integral"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        b = integrate_block3_patches(
            patches.coeffs[keep],
            Wq,
            data.shape,
            max_depth=2,
            want_re_g=greens,
        )
        t["gamma_block_patches_integral"] = time.perf_counter() - t0
        return [a, b]

    parts = clock("gamma", gamma)

    def pairs():
        out = []
        t["pair_patches"] = 0.0
        # every planned pair gets patches (some are then rejected entirely)
        for p in sorted(set(plan.pair_cubes) | set(plan.rejected_cubes)):
            cubes = plan.pair_cubes.get(p, np.zeros(data.shape, bool))
            planned = cubes | plan.rejected_cubes.get(p, False)
            t0 = time.perf_counter()
            S_c, V_c, _ = pair_patches(
                PairGridData.from_band_data(data, U, p, V), cube_mask=planned
            )
            t["pair_patches"] += time.perf_counter() - t0
            if cubes.any():
                out.append(
                    integrate_pair_patches(
                        S_c, V_c, Wq, p, cube_mask=cubes, want_re_g=greens
                    )
                )
        return out

    parts += clock("pairs", pairs)
    s = clock(
        "per_band",
        band_greens if greens else band_dos,
        data,
        Wq,
        max_depth=MAX_DEPTH,
        mask=plan.single_cubes,
    )
    total = dict(dos=sum(p.dos for p in parts))
    if greens:
        total["re_g"] = sum(p.re_g for p in parts) + s.re_g.total
        total["dos"] += -s.im_g.total / np.pi
    else:
        total["N"] = sum(p.N for p in parts) + s.N.total
        total["dos"] += s.dos.total
    check = {}
    for k, want in ref.items():
        ok = np.isfinite(want)
        check[k] = float(
            np.abs(total[k][ok] - want[ok]).max() / np.abs(want[ok]).max()
        )
    return dict(times=clock.times, sub_times=t, check_vs_driver=check)


WORKLOADS = dict(
    phonopy=run_phonopy,
    dos=lambda: run_driver(False),
    greens=lambda: run_driver(True),
    stages_dos=lambda: run_stages(False),
    stages_greens=lambda: run_stages(True),
)


def main():
    if len(sys.argv) > 1:
        print(json.dumps(WORKLOADS[sys.argv[1]]()))
        return
    results = {}
    for name in WORKLOADS:
        print(f"running {name} ...", flush=True)
        p = subprocess.run(
            [sys.executable, os.path.abspath(__file__), name],
            capture_output=True,
            text=True,
            check=True,
        )
        results[name] = json.loads(p.stdout.strip().splitlines()[-1])
        print(json.dumps(results[name], indent=1))
    with open("benchmark_silicon.json", "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
