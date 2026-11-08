"""
Example: a ternary crystal, the half-Heusler TiNiSn (F-43m, three atoms per
primitive cell, nine bands), with the same two comparisons as for silicon,
on a Gamma-centred 12^3 grid:

1. Over the whole spectrum (as phonopy_silicon_demo.py): the DOS vs omega,
   Im G and Re G vs W, and Im G at low W, against phonopy's tetrahedron
   method on the same grid and on a 64^3 grid (the reference).
   -> tres_serols_phonopy_tinisn_demo.png / .pdf
2. At low frequency (as phonopy_silicon_low_frequency_demo.py): omega from
   0.01 to 5 rad/ps against the self-checking contour-integral reference
   from the exact dynamical matrix (the article's supplement, on the low-frequency reference).
   -> tres_serols_phonopy_tinisn_low_frequency_demo.png / .pdf

TiNiSn is polar (it has Born effective charges), and the acoustic treatment
at Gamma does not cover the non-analytic (LO-TO) term of polar crystals
(the article, on the acoustic bands at Gamma). The dynamical matrix is therefore built
without it (is_nac=False): TresSerols and both references use the same
analytic dynamical matrix, which is what this validation needs, but the
optical branches lack the physical LO-TO splitting at Gamma.

Data (NOT distributed with TresSerols): validation/tinisn_data/
phonopy_params.yaml.xz from PhononDB (A. Togo, NIMS), "Ab-initio phonon
calculation for TiNiSn / F-43m (216) / materials id 924130",
https://mdr.nims.go.jp/datasets/1c283450-2280-41cc-bc00-8ee8dc747e69
(collection DOI 10.48505/nims.4197), licensed CC BY 4.0: VASP forces in a
2 x 2 x 2 supercell of the conventional cell (96 atoms).

Run from the repository root:  python3 validation/phonopy_tinisn_demo.py [--low-frequency-only] [--eta-check]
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

_DATA_DIR = os.path.join(os.path.dirname(__file__), "tinisn_data")
_DATA_FILE = os.path.join(_DATA_DIR, "phonopy_params.yaml.xz")
_OUTPUT_STEM = "tres_serols_phonopy_tinisn"

GRID = 12
GAMMA_RADIUS = 2
REFERENCE_MESH = 64
LOW_W_MAX = 400.0  # (rad/ps)^2: below the TA bands' first van Hove point
OMEGA_RANGE = (0.01, 5.0)  # rad/ps
N_OMEGA = 61
# The zone's inradius is 0.1476 1/Angstrom (Si: 0.1584), below the default
# outer radius of the reference's inner ball: both radii scaled down. The
# smaller S1 then leaves no room for the acoustic poles up to 5 rad/ps
# (c_min = 193 (rad/ps) Angstrom) inside S1 e^-ramp with the default ramp
# (Si passes by a hair), so the contour returns to the real axis faster.
REFERENCE_SETTINGS = ReferenceSettings(S1=0.09, S2=0.14, ramp=0.75)


def load_tinisn_calculator() -> phonopy.Phonopy:
    if not os.path.exists(_DATA_FILE):
        raise FileNotFoundError(
            f"TiNiSn data not found: download phonopy_params.yaml.xz from "
            "https://mdr.nims.go.jp/datasets/1c283450-2280-41cc-bc00-8ee8dc747e69 "
            f"into {_DATA_DIR}"
        )
    return phonopy.load(_DATA_FILE, is_nac=False, log_level=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--low-frequency-only",
        action="store_true",
        help="skip the whole-spectrum comparison",
    )
    parser.add_argument(
        "--eta-check",
        action="store_true",
        help="also check the low-frequency reference by an eta -> 0 extrapolation at W = 1",
    )
    args = parser.parse_args()
    ph = load_tinisn_calculator()
    if not args.low_frequency_only:
        global_comparison(
            ph,
            "TiNiSn (half-Heusler, PhononDB force constants)",
            _OUTPUT_STEM,
            reference_mesh=REFERENCE_MESH,
            low_W_max=LOW_W_MAX,
            grid=GRID,
            gamma_radius=GAMMA_RADIUS,
        )
    low_frequency_comparison(
        ph,
        np.geomspace(*OMEGA_RANGE, N_OMEGA),
        "TiNiSn (half-Heusler)",
        f"{_OUTPUT_STEM}_low_frequency",
        settings=REFERENCE_SETTINGS,
        eta_check=args.eta_check,
        grid=GRID,
        gamma_radius=GAMMA_RADIUS,
    )


if __name__ == "__main__":
    main()
