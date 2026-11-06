"""Two survey runs of the same patches (oracle_survey.py) with different
library versions: per set, the errors of each (median, 99th percentile,
maximum per cube and energy, relative to the patch's scales), and the
cubes where the first is better than the second by more than a factor.

    python compare_versions.py workdir_a label_a workdir_b label_b
"""

import os
import sys

import numpy as np
from oracle_io import read_output


def errors(work):
    out = read_output(os.path.join(work, "oracle_out.txt"))
    labels = open(os.path.join(work, "survey_labels.txt")).read().split("\n")
    res = np.load(os.path.join(work, "survey.npy"))  # pid W eN eg er err n
    return out, labels, res


if __name__ == "__main__":
    wa, la, wb, lb = sys.argv[1:5]
    _, labels_a, a = errors(wa)
    _, labels_b, b = errors(wb)
    assert len(a) == len(b) and np.allclose(a[:, :2], b[:, :2])
    names = list(dict.fromkeys(labels_a[: len(a)]))
    lab = np.array(labels_a[: len(a)])
    print(
        f"{'set':20s} {'':8s} {'N 99%':>8s} {'N max':>8s} {'g 99%':>8s} "
        f"{'g max':>8s} {'ReG 99%':>8s} {'ReG max':>8s}"
    )
    for name in names:
        s = lab == name
        for label, r in ((la, a), (lb, b)):
            cols = [
                f"{f(r[s, k]):8.1e}"
                for k in (2, 3, 4)
                for f in (lambda v: np.quantile(v, 0.99), np.max)
            ]
            print(f"{name:20s} {label:8s} " + " ".join(cols))
    print(f"where {la} beats {lb} by more than 3x and by more than 1e-6:")
    worse = []
    for k in range(len(a)):
        for q, qn in ((2, "N"), (3, "g"), (4, "Re G")):
            if b[k, q] > 3 * a[k, q] and b[k, q] - a[k, q] > 1e-6:
                worse.append(
                    (
                        b[k, q] - a[k, q],
                        lab[k],
                        int(a[k, 0]),
                        a[k, 1],
                        qn,
                        a[k, q],
                        b[k, q],
                    )
                )
    for d, name, pid, W, qn, ea, eb in sorted(worse, reverse=True)[:20]:
        print(
            f"  {name:18s} patch {pid:4d} W {W:+.6g} {qn:4s}: "
            f"{la} {ea:.1e}  {lb} {eb:.1e}"
        )
    print(f"  ({len(worse)} cases)")
