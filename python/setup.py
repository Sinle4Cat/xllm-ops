import os
import shutil
from pathlib import Path
from setuptools import find_packages, setup
from setuptools.command.build_py import build_py as _build_py
from torch.utils.cpp_extension import BuildExtension
import torch_npu
from torch_npu.utils.cpp_extension import NpuExtension

BASE_DIR = Path(__file__).resolve().parent
PYTORCH_NPU_INSTALL_PATH = Path(torch_npu.__file__).resolve().parent
CANN_HOME = Path(os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest"))
CANN_INC = CANN_HOME / "include"
VENDOR_NAME = os.environ.get("XLLM_OPS_VENDOR_NAME", "custom_xllm_gdn_xllm_math")
OPP_VENDOR_DIR = Path(
    os.environ.get(
        "XLLM_OPS_OPP_VENDOR_DIR",
        str(BASE_DIR / "xllm_ops" / "opp" / "vendors" / VENDOR_NAME),
    )
)
OPP_INC = OPP_VENDOR_DIR / "op_api" / "include"


class BuildPyWithPth(_build_py):
    """Install xllm_ops_opp.pth at site-packages root so CANN discovers OPP before torch_npu."""

    def run(self):
        super().run()
        src = BASE_DIR / "xllm_ops_opp.pth"
        dst = Path(self.build_lib) / "xllm_ops_opp.pth"
        shutil.copy2(src, dst)


def collect_opp_files():
    pkg_root = BASE_DIR / "xllm_ops"
    opp_root = pkg_root / "opp"
    if not opp_root.is_dir():
        return []
    return [str(p.relative_to(pkg_root)) for p in opp_root.rglob("*") if p.is_file()]


ext = NpuExtension(
    name="xllm_ops._gdn_ext",
    sources=[str(BASE_DIR / "csrc" / "xllm_gdn_ext.cpp")],
    extra_compile_args=[
        "-O3",
        f"-I{CANN_INC}",
        f"-I{PYTORCH_NPU_INSTALL_PATH / 'include/third_party/acl/inc'}",
        f"-I{OPP_INC}",
    ],
)

setup(
    name="xllm-ops",
    version="0.1.0",
    description="Self-contained Ascend Mega GDN paged-KV decode/prefill operators",
    packages=find_packages(include=["xllm_ops", "xllm_ops.*"]),
    package_data={"xllm_ops": collect_opp_files()},
    include_package_data=False,
    ext_modules=[ext],
    cmdclass={
        "build_py": BuildPyWithPth,
        "build_ext": BuildExtension.with_options(use_ninja=False),
    },
    zip_safe=False,
)
