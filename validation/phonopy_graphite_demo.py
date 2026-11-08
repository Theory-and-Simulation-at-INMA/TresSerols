"""
Example: graphite (Bernal, AB stacking), with the same two comparisons as
for silicon, on a Gamma-centred 160 x 160 x 12 grid:

1. Over the whole spectrum (as phonopy_silicon_demo.py): the DOS vs omega,
   Im G and Re G vs W, and Im G at low W, against phonopy's tetrahedron
   method on the same grid and on a 320 x 320 x 36 grid (the reference).
   -> tres_serols_phonopy_graphite_demo.png / .pdf
2. At low frequency (as phonopy_silicon_low_frequency_demo.py): omega from
   0.01 to 1.75 rad/ps against the self-checking contour-integral reference
   from the exact dynamical matrix (the article's supplement, on the low-frequency reference).
   -> tres_serols_phonopy_graphite_low_frequency_demo.png / .pdf

Why so dense a grid: the acoustic treatment at Gamma reads the nodes within
two steps of Gamma, and no acoustic band may meet another band there
(the calculation is rejected otherwise). In graphite the interlayer shear mode, at W ~ 73 (rad/ps)^2 at
Gamma, crosses the stiff in-plane acoustic branches at |q| ~ 0.0065
1/Angstrom, so two in-plane steps must stay below that: 160 per axis (144
fails the check). Along c, 12 steps pass (8 do not).

Graphite is a harder case than silicon near Gamma. Its flexural (ZA-like)
branch is linear only below |k| of about 0.01-0.02 1/Angstrom, with a very
small sound velocity set by the weak interlayer shear, and quadratic
(W ~ k^4) above. The transverse branches along c are soft too (they reach
the zone boundary A at about 4.4 rad/ps), and there are optical interlayer
modes at 1.36 THz (shear) and 3.44 THz (breathing). The Brillouin zone is
thin along c (its inradius is 0.076 1/Angstrom), which, with the slow
velocity along c, is why the low-frequency reference stops at 1.75 rad/ps:
every acoustic pole must fit inside the inner ball, well within the zone.

Data (NOT distributed with TresSerols): validation/graphite_data/POSCAR and
FORCE_CONSTANTS (phonopy format, 5 x 5 x 3 supercell), from
https://github.com/xinqian-mit/API_Phonons, directory
Example_Scripts/APTSymm-SecSound. That repository has no license, so the
files are not part of this project; download them there yourself.

Runtime and memory, on a 20-core machine: the low-frequency part takes
about an hour (the reference and its self-checks 45 minutes, TresSerols on
the 307 200-node grid about 18 minutes, 12 GB peak); the whole-spectrum part,
skipped with --low-frequency-only, takes several hours (every cube for
every W value).

Run from the repository root:  python3 validation/phonopy_graphite_demo.py [--low-frequency-only] [--eta-check]
(needs the optional "phonopy" dependency: pip install -e ".[phonopy-example]")
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import phonopy
from phonopy_silicon_demo import global_comparison
from phonopy_silicon_low_frequency_demo import (
    ReferenceSettings,
    low_frequency_comparison,
)

_DATA_DIR = os.path.join(os.path.dirname(__file__), "graphite_data")
_OUTPUT_STEM = "tres_serols_phonopy_graphite"

# The acoustic bands must not meet another band within the nodes the Gamma
# treatment reads (2 steps from Gamma; the article, on the acoustic bands at Gamma). In
# graphite the interlayer shear mode (W ~ 73 at Gamma) crosses the in-plane
# acoustic branches at |q| ~ 0.0065 1/Angstrom, and along c the acoustic and
# shear branches nearly meet at c*/4: 160 steps in-plane and 12 along c pass
# the check (144 in-plane does not; 8 along c does not).
GRID = (160, 160, 12)
GAMMA_RADIUS = (
    0  # the model's box only (block patches at radius 2 read 4 steps)
)
REFERENCE_MESH = (320, 320, 36)  # finer than GRID along every axis
LOW_W_MAX = (
    100.0  # (rad/ps)^2: below the interlayer shear mode (73) and a bit above
)
OMEGA_RANGE = (0.01, 1.75)  # rad/ps
N_OMEGA = 25
# The zone's inradius is 0.0757 1/Angstrom (half of |c*|), so the inner ball
# of the reference is smaller than for Si, and its contour returns to the
# real axis over half the distance (ramp 0.5 in ln s), which needs finer
# radial panels inside each window. The sound velocities change fast within
# ~0.1 rad of the c axis (shear and longitudinal branches along c are much
# softer than in-plane), so the angular rule is a product rule graded
# towards the c axis rather than a Lebedev rule (order 47 is off by 3e-4,
# order 131 matches the product rule's 12 x 24 to 1e-9).
REFERENCE_SETTINGS = ReferenceSettings(
    S1=0.045,
    S2=0.074,
    ramp=0.5,
    panel=0.5,
    nodes=16,
    window_split=4,
    angular="product",
    polar_axis=(0.0, 0.0, 1.0),
    theta_nodes=12,
    phi_points=24,
    outer_grid=192,
)


def load_graphite_calculator() -> phonopy.Phonopy:
    poscar, fc = (
        os.path.join(_DATA_DIR, f) for f in ("POSCAR", "FORCE_CONSTANTS")
    )
    if not (os.path.exists(poscar) and os.path.exists(fc)):
        raise FileNotFoundError(
            f"graphite data not found in {_DATA_DIR}: download POSCAR and FORCE_CONSTANTS from "
            "https://github.com/xinqian-mit/API_Phonons/tree/master/Example_Scripts/APTSymm-SecSound"
        )
    return phonopy.load(
        unitcell_filename=poscar,
        supercell_matrix=[5, 5, 3],
        force_constants_filename=fc,
        log_level=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--low-frequency-only",
        action="store_true",
        help="skip the whole-spectrum comparison (about 12 minutes)",
    )
    parser.add_argument(
        "--eta-check",
        action="store_true",
        help="also check the low-frequency reference by an eta -> 0 extrapolation at W = 1",
    )
    args = parser.parse_args()
    ph = load_graphite_calculator()
    if not args.low_frequency_only:
        global_comparison(
            ph,
            "Graphite (Bernal)",
            _OUTPUT_STEM,
            reference_mesh=REFERENCE_MESH,
            low_W_max=LOW_W_MAX,
            grid=GRID,
            gamma_radius=GAMMA_RADIUS,
            n_W=300,
            n_W_low=100,
        )
    low_frequency_comparison(
        ph,
        np.geomspace(*OMEGA_RANGE, N_OMEGA),
        "Graphite (Bernal)",
        f"{_OUTPUT_STEM}_low_frequency",
        settings=REFERENCE_SETTINGS,
        eta_check=args.eta_check,
        check_every=12,
        grid=GRID,
        gamma_radius=GAMMA_RADIUS,
    )


if __name__ == "__main__":
    main()
