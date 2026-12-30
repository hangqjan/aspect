#!/usr/bin/env bash
# Adapt the frozen EGM08/LLNL r5 timing input to the current aspect_hang
# self-gravity parameter schema. The generated input is retained with every
# run, so the small API adaptation is explicit and reproducible.
set -euo pipefail

readonly TEMPLATE=/scratch/usr/bbkhangq/runs/aspect-radial-viscosity-inversion/egm08-l2-20-refinement5-timing/original.prm
readonly PLUGIN=/scratch/usr/bbkhangq/builds/aspect_hang_refactor_tomography_plugin/libtomography_radial_viscosity.release.so
readonly TOMOGRAPHY_DATA=/home/bbkhangq/softwares/aspect_radial_viscosity_inversion/cookbooks/radial_viscosity_inversion/input_data/

if [[ $# -lt 2 || $# -gt 3 ]]; then
  echo "Usage: $0 OUTPUT_DIRECTORY GENERATED_INPUT.prm [INITIAL_GLOBAL_REFINEMENT]" >&2
  exit 2
fi

readonly OUTPUT_DIRECTORY=$1
readonly GENERATED_INPUT=$2
readonly INITIAL_GLOBAL_REFINEMENT=${3:-5}

[[ "${INITIAL_GLOBAL_REFINEMENT}" =~ ^[0-9]+$ ]]

case "${OUTPUT_DIRECTORY}" in
  /scratch/usr/bbkhangq/runs/*) ;;
  *) echo "Output directory must be below /scratch/usr/bbkhangq/runs/." >&2; exit 2 ;;
esac

test -f "${TEMPLATE}"
test -f "${PLUGIN}"
test -d "${TOMOGRAPHY_DATA}"

# The original r5 input was written from a different source tree. Replace its
# source-relative plugin and LLNL-data paths while retaining its degree-20
# operator, field weights, observations, and GMG settings unchanged.
sed \
  -e "s|^set Additional shared libraries = .*|set Additional shared libraries = ${PLUGIN}|" \
  -e "s|^    set Data directory = .*radial_viscosity_inversion/input_data/|    set Data directory = ${TOMOGRAPHY_DATA}|" \
  -e "s|^set Output directory = /scratch/usr/bbkhangq/runs/aspect-radial-viscosity-inversion/egm08-l2-20-refinement5-timing$|set Output directory = ${OUTPUT_DIRECTORY}|" \
  -e "s|^  set Initial global refinement = 5$|  set Initial global refinement = ${INITIAL_GLOBAL_REFINEMENT}|" \
  "${TEMPLATE}" > "${GENERATED_INPUT}"

test "$(grep '^set Output directory =' "${GENERATED_INPUT}" | tail -n 1)" = "set Output directory = ${OUTPUT_DIRECTORY}"
test "$(grep '^  set Initial global refinement =' "${GENERATED_INPUT}" | tail -n 1)" = "  set Initial global refinement = ${INITIAL_GLOBAL_REFINEMENT}"
