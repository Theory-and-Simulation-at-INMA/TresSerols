# MoS2 monolayer (2H, uncorrected)

- Computed by the authors (2013); distributed under the repository's
  licence (Apache-2.0, `LICENSE`). `FORCE_CONSTANTS.fixed` is the original
  calculation's `FORCE_CONSTANTS`, unchanged.
- Cell: 3 atoms (Mo, 2 S), a = 3.18 Å, 31.5 Å along z.
- Force constants: phonopy format, 7×7×1 supercell (147 atoms).

**Not corrected for rotational invariance.** Checked (phonopy, q along
[100] and [110]): the translational sum rule holds (exact zeros at Gamma),
but the flexural ZA branch is imaginary and linear near Gamma,
omega ~ -4 q THz up to q ~ 0.05 (reduced), instead of omega ~ q^2: the
artifact of broken Born-Huang rotational sum rules and Huang invariances
(residual stress), see https://doi.org/10.1080/21663831.2016.1174163.
Kept as the negative case.

`FORCE_CONSTANTS.rotational`: the same constants corrected with hiphive 1.5
(second-order cluster space, 10 Å cutoff, parameters extracted from the
raw constants with 0.05% reconstruction error, then
`enforce_rotational_sum_rules(..., ["Huang", "Born-Huang"])`). Checked:
ZA now omega ~ q^2 and positive (0.0003, 0.0014, 0.0054, 0.0218 THz at
q = 0.0025, 0.005, 0.01, 0.02 along [100]); TA and LA unchanged; every
frequency on an 8×8 grid within 0.13 THz of the raw ones (maximum 13.7
THz; the cutoff truncation alone, 0.011 THz).
