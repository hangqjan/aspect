#!/usr/bin/env bash
# Run the entropy-viscosity BDF2 history regression in an isolated directory.
# Usage: run_adjoint_ev_mpi_bdf2_regression.sh <aspect-executable> [mpi-ranks]

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "usage: $0 <aspect-executable> [mpi-ranks]" >&2
  exit 2
fi

executable=$1
mpi_ranks=${2:-2}
source_root=$(cd "$(dirname "$0")/../.." && pwd)
parameter_file="$source_root/benchmarks/adjoint_time_dependent_temperature/adjoint_ev_mpi_bdf2.prm"
run_directory=$(mktemp -d "${TMPDIR:-/tmp}/aspect-adjoint-ev-mpi-bdf2.XXXXXX")
trap 'rm -rf "$run_directory"' EXIT

if [[ ! -x "$executable" ]]; then
  echo "ASPECT executable is not executable: $executable" >&2
  exit 2
fi

if ! (
  cd "$run_directory"
  ASPECT_SOURCE_DIR="$source_root" mpirun -n "$mpi_ranks" "$executable" "$parameter_file" \
    > aspect.log 2>&1
); then
  echo "ASPECT failed; retained log: $run_directory/aspect.log" >&2
  trap - EXIT
  exit 1
fi

if ! grep -Fq 'Adjoint trajectory archive [reverse complete]' "$run_directory/aspect.log"; then
  echo "Missing successful reverse-sweep marker; retained log: $run_directory/aspect.log" >&2
  trap - EXIT
  exit 1
fi

echo "PASS: entropy-viscosity BDF2 MPI regression completed with $mpi_ranks ranks."
