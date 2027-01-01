#!/usr/bin/env bash
# Regenerate every hash-locked requirements file in this directory.
# Run from the repository root:  bash .github/requirements/gen.sh
# Needs uv. Commit the resulting *.txt together with any *.in / pyproject change.
# On every torch bump, re-check torch-cpu-deps.in against the torch wheel's METADATA.
# Existing pins are kept while they still satisfy the inputs; extra arguments go
# to every uv call, e.g.  bash .github/requirements/gen.sh -P numba  to let one
# package move (or -U to re-resolve everything).
set -euo pipefail
EXTRA=("$@")
cd "$(dirname "$0")/../.."
D=.github/requirements
PT=https://download.pytorch.org/whl/cpu

# Tool-only locks resolve universally.
u() { # u <out> <python-version> <uv args...>
  out=$1; py=$2; shift 2
  uv pip compile "$@" --universal --python-version "$py" --generate-hashes \
    --no-header -q -o "$D/$out" ${EXTRA[@]+"${EXTRA[@]}"}
}
# Locks that read pyproject.toml are per-interpreter and pinned to Linux x86_64
# (every CI runner), so each holds exactly what one CI interpreter installs.
p() { # p <out> <python-version> <uv args...>
  out=$1; py=$2; shift 2
  uv pip compile "$@" --python-version "$py" --python-platform x86_64-manylinux_2_28 \
    --generate-hashes --no-header -q -o "$D/$out" ${EXTRA[@]+"${EXTRA[@]}"}
}

u lint.txt          3.11 $D/lint.in
u bandit.txt        3.12 $D/bandit.in
# The build backend is locked too: both builds run `python -m build --no-isolation`.
u build-publish.txt 3.12 $D/build-tools-publish.in $D/project-tools.in
# The torch wheel is locked on its own (hashes of the PyTorch CPU index files,
# --no-deps); its dependencies are in the PyPI locks above via torch-cpu-deps.in.
# Install with: pip install --require-hashes --no-deps --index-url $PT -r torch-cpu.txt
u torch-cpu.txt 3.11 $D/torch-cpu.in --default-index $PT --no-deps

P="pyproject.toml $D/project-tools.in"
# build-check also holds the runtime dependencies: it installs the built wheel with --no-deps.
p build-check.txt     3.11 $P $D/build-tools-check.in
p fuzz.txt            3.11 $P $D/fuzz-tools.in $D/pip.in
# The docs extra needs Python 3.13+ (see pyproject.toml), so 3.11 and 3.12 skip it.
p regression-py311.txt 3.11 $P $D/pip.in -c $D/regression-numpy.in --extra dev
p regression-py312.txt 3.12 $P $D/pip.in -c $D/regression-numpy.in --extra dev
p regression-py313.txt 3.13 $P $D/pip.in -c $D/regression-numpy.in --extra dev --extra docs
p regression-py314.txt 3.14 $P $D/pip.in --extra dev --extra docs
p test-numpy.txt      3.12 $P $D/pip.in --extra dev
p test-torch.txt      3.12 $P $D/pip.in --extra dev --extra pytorch
p test-jax.txt        3.12 $P $D/pip.in --extra dev --extra jax-cpu
p test-parity.txt     3.12 $P $D/pip.in --extra dev --extra pytorch --extra jax-cpu
# Hosted PyBullet job: OpenCV and scikit-learn come from an .in file because the
# vision and ml extras pull torch and its CUDA wheels. 3.11 is the newest CPython
# for which pybullet 3.2.7 publishes a wheel; 3.12 compiles it from source.
p test-simulation.txt 3.11 $P $D/pip.in $D/simulation-tools.in --extra dev --extra simulation --extra urdf
# Self-hosted GPU axes (release gates): same extras the workflow installed before.
p gpu-cupy.txt        3.12 $P $D/pip.in --extra dev --extra cuda
p gpu-jax.txt         3.12 $P $D/pip.in --extra dev --extra jax-cuda
p gpu-optional.txt    3.12 $P $D/pip.in --extra dev --extra vision --extra ml --extra simulation --extra urdf
