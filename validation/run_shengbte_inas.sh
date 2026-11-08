#!/usr/bin/env bash
# The data of validation/shengbte_inas_isotopes.py: downloads ShengBTE (its
# Fortran2008 branch), builds it, and runs its Test-VASP case (InAs) on a
# 12x12x12 grid, in WORK_DIR (default: $TMPDIR/tres_serols_shengbte_inas;
# never inside this repository). Needs git, CMake >= 3.20, a Fortran 2008
# compiler, MPI with the mpi_f08 module (mpirun), LAPACK and spglib (or
# network access to build it).
#
#   validation/run_shengbte_inas.sh [WORK_DIR]
#   python3 validation/shengbte_inas_isotopes.py WORK_DIR/shengbte WORK_DIR/run
set -euo pipefail

WORK_DIR=${1:-${TMPDIR:-/tmp}/tres_serols_shengbte_inas}
NPROCS=${NPROCS:-4}
mkdir -p "$WORK_DIR"
cd "$WORK_DIR"

if [ ! -d shengbte ]; then
    git clone --branch Fortran2008 https://bitbucket.org/sousaw/shengbte.git shengbte
fi
if [ ! -x shengbte/build/ShengBTE ]; then
    cmake -S shengbte -B shengbte/build -DCMAKE_BUILD_TYPE=Release \
        -DSHENGBTE_FETCH_SPGLIB=ON
    cmake --build shengbte/build -j "$NPROCS"
fi

rm -rf run
cp -r shengbte/Test-VASP run
rm -rf run/Reference
# the 12x12x12 grid (Test-VASP's own)
sed -i 's/ngrid(:)=.*/ngrid(:)=12 12 12/' run/CONTROL
(cd run && OMP_NUM_THREADS=1 mpirun -np "$NPROCS" ../shengbte/build/ShengBTE > run.log)
echo "ShengBTE run in $WORK_DIR/run; now:"
echo "  python3 validation/shengbte_inas_isotopes.py $WORK_DIR/shengbte $WORK_DIR/run"
