#!/usr/bin/env bash
# Build self-contained xllm_ops wheel (bundling compiled Mega GDN custom OPP + C++ NPU extension).
set -eo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(cd -- "$SCRIPT_DIR/.." && pwd)
SOC=${XLLM_OPS_SOC:-ascend910b}
VENDOR_BASE=${XLLM_OPS_VENDOR_BASE:-custom_xllm_gdn}
VENDOR_NAME="${VENDOR_BASE}_xllm_math"
BUILD_DIR=${XLLM_OPS_BUILD_DIR:-"$REPO_ROOT/build_mega_gdn"}
OPP_INSTALL_DIR=${XLLM_OPS_OPP_INSTALL_DIR:-"$REPO_ROOT/opp_installed"}
DIST_DIR=${XLLM_OPS_DIST_DIR:-"$REPO_ROOT/dist"}

source "${ASCEND_HOME_PATH:-/usr/local/Ascend/ascend-toolkit/latest}/../set_env.sh"

if [[ -z "${XLLM_OPS_OPP_VENDOR_DIR:-}" ]]; then
    echo "[1/3] Building Mega GDN CANN OPP package (soc=$SOC, vendor=$VENDOR_BASE)..."
    pushd "$REPO_ROOT/xllm_ops" >/dev/null
    export CPATH="$REPO_ROOT/third_party/catlass/include:${CPATH:-}"
    bash build.sh --pkg \
        --ops="mega_gdn_decode;mega_gdn_mtp_decode;mega_gdn_prefill_op" \
        --soc="$SOC" \
        --vendor_name="$VENDOR_BASE" \
        --build-dir="$BUILD_DIR" \
        -j"$(nproc)"
    popd >/dev/null

    RUN_PKG=$(ls -t "$BUILD_DIR"/cann-ops-xllm-*.run | head -n 1)
    rm -rf "$OPP_INSTALL_DIR"
    mkdir -p "$OPP_INSTALL_DIR"
    echo "[2/3] Extracting OPP package $RUN_PKG -> $OPP_INSTALL_DIR..."
    bash "$RUN_PKG" --install-path="$OPP_INSTALL_DIR"
    XLLM_OPS_OPP_VENDOR_DIR="$OPP_INSTALL_DIR/vendors/$VENDOR_NAME"
fi

echo "[3/3] Building self-contained wheel from OPP vendor: $XLLM_OPS_OPP_VENDOR_DIR"
rm -rf "$SCRIPT_DIR/build" "$SCRIPT_DIR/xllm_ops.egg-info" "$SCRIPT_DIR/xllm_ops/opp"
mkdir -p "$SCRIPT_DIR/xllm_ops/opp/vendors" "$DIST_DIR"
cp -a "$XLLM_OPS_OPP_VENDOR_DIR" "$SCRIPT_DIR/xllm_ops/opp/vendors/$VENDOR_NAME"

pushd "$SCRIPT_DIR" >/dev/null
XLLM_OPS_VENDOR_NAME="$VENDOR_NAME" \
XLLM_OPS_OPP_VENDOR_DIR="$SCRIPT_DIR/xllm_ops/opp/vendors/$VENDOR_NAME" \
    python3 setup.py bdist_wheel --dist-dir "$DIST_DIR"
popd >/dev/null

rm -rf "$SCRIPT_DIR/xllm_ops/opp" "$SCRIPT_DIR/build" "$SCRIPT_DIR/xllm_ops.egg-info"
ls -lh "$DIST_DIR"/xllm_ops-*.whl
