#!/usr/bin/env bash
# =============================================================================
# build_shmem.sh
# Build and install the CANN ACLSHMEM (third_party/shmem) runtime library
# used by CATCCOS + ACLSHMEM fused communication-compute operators.
#
# Usage:
#   bash build_shmem.sh                              # Build + install (default)
#   bash build_shmem.sh build [--soc=ascend910_93]   # Build only
#   bash build_shmem.sh install [--install-prefix=D] # Install prebuilt artifacts
#   bash build_shmem.sh all [--no-install] [--clean]
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SHMEM_DIR="${SCRIPT_DIR}/third_party/shmem"
SOC="ascend910_93"
ACTION="all"
INSTALL_ARTIFACTS="true"
CLEAN_BUILD="false"
INSTALL_PREFIX=""
OUTPUT_SUBDIR=""

parse_args() {
    for arg in "$@"; do
        case "${arg}" in
            --soc=*)
                SOC="${arg#*=}"
                ;;
            --install-prefix=*)
                INSTALL_PREFIX="${arg#*=}"
                ;;
            --output-subdir=*)
                OUTPUT_SUBDIR="${arg#*=}"
                ;;
            --no-install)
                INSTALL_ARTIFACTS="false"
                ;;
            --install)
                INSTALL_ARTIFACTS="true"
                ;;
            --clean)
                CLEAN_BUILD="true"
                ;;
            build|install|all)
                ACTION="${arg}"
                ;;
            -h|--help)
                echo "Usage: bash build_shmem.sh [build|install|all] [--soc=ascend910_93|ascend910b|ascend950] [--install-prefix=DIR] [--no-install] [--clean]"
                exit 0
                ;;
            *)
                echo "[ERROR] Unknown argument: ${arg}" >&2
                exit 1
                ;;
        esac
    done
}

build_shmem() {
    if [[ "${SOC}" =~ ^ascend310 ]]; then
        echo "[WARN] SOC=${SOC} does not support ACLSHMEM HCCS P2P, skip build"
        return 0
    fi

    if [[ ! -f "${SHMEM_DIR}/scripts/build.sh" ]]; then
        echo "[ERROR] ACLSHMEM submodule not initialized (missing ${SHMEM_DIR}/scripts/build.sh)" >&2
        echo "        Please run: git submodule update --init -- third_party/shmem" >&2
        exit 1
    fi

    local -a shmem_args=()
    if [[ "${SOC}" =~ ^ascend950 ]]; then
        shmem_args+=(-soc_type Ascend950)
    fi
    if [[ "${CLEAN_BUILD}" == "true" ]]; then
        shmem_args+=(-clean)
    fi

    echo "============================================================"
    echo "[build_shmem] Building ACLSHMEM (SOC=${SOC})"
    echo "  SHMEM_DIR : ${SHMEM_DIR}"
    echo "  ARGS      : ${shmem_args[*]:-<default>}"
    echo "============================================================"

    (
        cd "${SHMEM_DIR}"
        bash scripts/build.sh "${shmem_args[@]}"
    )
    echo "[build_shmem] Build completed: ${SHMEM_DIR}/install/shmem"

    # Stage build outputs under output/shmem[/<subdir>] even when --no-install is used
    # so multi-SoC build-only invocations do not overwrite each other.
    local out_dir="${SCRIPT_DIR}/output/shmem"
    if [[ -n "${OUTPUT_SUBDIR}" ]]; then
        out_dir="${SCRIPT_DIR}/output/shmem/${OUTPUT_SUBDIR}"
    elif [[ -n "${INSTALL_PREFIX}" ]]; then
        out_dir="${SCRIPT_DIR}/output/shmem/${SOC}"
    fi
    if [[ -d "${SHMEM_DIR}/install/shmem" ]]; then
        mkdir -p "${out_dir}"
        cp -rf "${SHMEM_DIR}/install/shmem/." "${out_dir}/"
        echo "[build_shmem] Staged ACLSHMEM build output to ${out_dir}"
    fi
}

install_shmem() {
    if [[ "${INSTALL_ARTIFACTS}" != "true" ]]; then
        echo "[build_shmem] Skip installation (--no-install)"
        return 0
    fi
    if [[ "${SOC}" =~ ^ascend310 ]]; then
        return 0
    fi

    local src_dir="${SHMEM_DIR}/install/shmem"
    if [[ ! -d "${src_dir}" ]]; then
        echo "[ERROR] ACLSHMEM build output not found: ${src_dir}" >&2
        exit 1
    fi

    local out_dir="${SCRIPT_DIR}/output/shmem"
    if [[ -n "${OUTPUT_SUBDIR}" ]]; then
        out_dir="${SCRIPT_DIR}/output/shmem/${OUTPUT_SUBDIR}"
    elif [[ -n "${INSTALL_PREFIX}" ]]; then
        out_dir="${SCRIPT_DIR}/output/shmem/${SOC}"
    fi
    mkdir -p "${out_dir}"
    cp -rf "${src_dir}/." "${out_dir}/"
    echo "[build_shmem] Copied ACLSHMEM artifacts to ${out_dir}"

    local target_prefix="${INSTALL_PREFIX}"
    if [[ -z "${target_prefix}" && -n "${ASCEND_HOME_PATH:-}" ]]; then
        target_prefix="${ASCEND_HOME_PATH}/opp/vendors/custom_xllm_math/shmem"
    fi

    if [[ -n "${target_prefix}" ]]; then
        mkdir -p "${target_prefix}"
        cp -rf "${src_dir}/." "${target_prefix}/"
        echo "[build_shmem] Installed ACLSHMEM runtime to ${target_prefix}"
        echo "[build_shmem] Runtime env: export LD_LIBRARY_PATH=${target_prefix}/lib:\${LD_LIBRARY_PATH}"
    fi
}

main() {
    parse_args "$@"
    case "${ACTION}" in
        build)
            build_shmem
            ;;
        install)
            install_shmem
            ;;
        all)
            build_shmem
            install_shmem
            ;;
    esac
}

main "$@"
