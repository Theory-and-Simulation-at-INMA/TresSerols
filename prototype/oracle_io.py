"""Input and output of the C++ oracle (cpp/tests/transverse_oracle.cpp)."""

import os
import subprocess

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXE = os.path.join(ROOT, "build", "cpp", "cpp", "tests", "tres_serols_oracle")
COLUMNS = (
    "id",
    "leaf",
    "axis",
    "volume",
    "range",
    "W",
    "N_lib",
    "g_lib",
    "reg_lib",
    "N",
    "g",
    "reg",
    "err",
    "lines",
    "bad",
)


def write_input(path, patches):
    """patches: (id, depth, c (4, 4, 4), energies) tuples."""
    with open(path, "w") as f:
        f.write(f"{len(patches)}\n")
        for pid, depth, c, W in patches:
            W = np.atleast_1d(np.asarray(W, float))
            f.write(f"{pid} {depth} {len(W)}\n")
            f.write(
                " ".join(
                    repr(float(v)) for v in np.asarray(c, float).reshape(64)
                )
                + "\n"
            )
            f.write(" ".join(repr(float(v)) for v in W) + "\n")


def read_output(path):
    data = np.loadtxt(path, ndmin=2)
    return {name: data[:, k] for k, name in enumerate(COLUMNS)}


def run(patches, workdir, tol=1e-6, max_panels=4000, threads=None):
    os.makedirs(workdir, exist_ok=True)
    inp = os.path.join(workdir, "oracle_in.txt")
    out = os.path.join(workdir, "oracle_out.txt")
    write_input(inp, patches)
    env = dict(os.environ)
    if threads:
        env["OMP_NUM_THREADS"] = str(threads)
    subprocess.run(
        [EXE, inp, out, repr(tol), str(max_panels)], check=True, env=env
    )
    return read_output(out)
