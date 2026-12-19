#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
nvcc=${CUDA_BIN_DIR:+$CUDA_BIN_DIR/}nvcc
cuobjdump=${CUDA_BIN_DIR:+$CUDA_BIN_DIR/}cuobjdump
tmp=$(mktemp -d)
trap 'rm -r "$tmp"' EXIT

build_fixture() {
    "$nvcc" --fatbin \
        --generate-code arch=compute_75,code=sm_75 \
        --generate-code "arch=compute_$1,code=compute_$1" \
        "$here/fixture.cu" -o "$2"
}

inspect_fixture() {
    elf_images=$("$cuobjdump" --list-elf "$1")
    ptx_images=$("$cuobjdump" --list-ptx "$1")
}

has_expected_images() {
    local native ptx
    native=$(printf '%s\n' "$elf_images" | sed -nE 's/^.*[.](sm_[0-9]+[a-z]*)[.]cubin[[:space:]]*$/\1/p')
    ptx=$(printf '%s\n' "$ptx_images" | sed -nE 's/^.*[.]((sm|compute)_[0-9]+[a-z]*)[.]ptx[[:space:]]*$/\1/p')
    [[ $native == sm_75 && ( $ptx == sm_90 || $ptx == compute_90 ) ]]
}

"$nvcc" --version
"$cuobjdump" --version
build_fixture 90 "$tmp/mixed.fatbin"
inspect_fixture "$tmp/mixed.fatbin"
printf '\nNative ELF images\n%s\n\nPTX images\n%s\n' "$elf_images" "$ptx_images"
if ! has_expected_images; then
    printf 'Expected exactly one sm_75 native image and one compute_90 PTX image.\n' >&2
    exit 1
fi
(cd "$tmp" && sha256sum mixed.fatbin)

build_fixture 75 "$tmp/control.fatbin"
inspect_fixture "$tmp/control.fatbin"
if has_expected_images; then
    printf 'Control unexpectedly matched the mixed-architecture inventory.\n' >&2
    exit 1
fi
printf '\nControl inventory\n%s\n%s\n' "$elf_images" "$ptx_images"
printf 'PASS: mixed inventory matched and same-target PTX control was rejected.\n'
