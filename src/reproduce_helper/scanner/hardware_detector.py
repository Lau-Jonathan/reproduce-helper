"""Hardware detection: GPU, driver, CUDA toolkit, cxx11abi, GCC."""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass, field


@dataclass
class GPUInfo:
    """Information about a single GPU."""
    name: str = "Unknown"
    compute_capability: str = "0.0"  # e.g. "8.6"
    memory_mib: int = 0


@dataclass
class HardwareReport:
    """Full hardware report for the current machine."""
    gpus: list[GPUInfo] = field(default_factory=list)
    driver_version: str = ""           # e.g. "535.129.03"
    cuda_toolkit_version: str = ""     # nvcc version, e.g. "12.1"
    cuda_runtime_version: str = ""     # torch.version.cuda, e.g. "12.1"
    max_supported_cuda: str = ""       # derived from driver
    cxx11abi: bool | None = None       # True / False / None (unknown)
    gcc_version: str = ""              # e.g. "11.4.0"
    python_version: str = ""           # e.g. "3.10.12"
    torch_version: str = ""            # e.g. "2.1.2"
    has_nvidia_smi: bool = False
    has_nvcc: bool = False
    has_docker: bool = False
    has_uv: bool = False

    @property
    def has_gpu(self) -> bool:
        return len(self.gpus) > 0

    @property
    def min_compute_capability(self) -> str:
        if not self.gpus:
            return "0.0"
        return min(g.compute_capability for g in self.gpus)

    @property
    def total_gpu_memory_mib(self) -> int:
        return sum(g.memory_mib for g in self.gpus)


# ── Driver → Max CUDA mapping ──────────────────────────────────────────────
# Source: https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/index.html


def _parse_driver_version(ver_str: str) -> tuple[int, int]:
    """Parse driver version like '535.129.03' into (major, minor) ints."""
    parts = ver_str.split(".")
    if len(parts) < 2:
        raise ValueError(f"Invalid driver version: {ver_str}")
    return int(parts[0]), int(parts[1])


# Convert thresholds from float to (major, minor) tuples for correct comparison
_DRIVER_CUDA_MAP_PARSED: list[tuple[tuple[int, int], str]] = [
    ((570, 86), "12.8"),
    ((560, 28), "12.6"),
    ((550, 54), "12.4"),
    ((545, 23), "12.3"),
    ((535, 54), "12.2"),
    ((530, 30), "12.1"),
    ((525, 60), "12.0"),
    ((520, 61), "11.8"),
    ((515, 43), "11.7"),
    ((510, 39), "11.6"),
    ((495, 29), "11.5"),
    ((470, 42), "11.4"),
    ((465, 19), "11.3"),
    ((460, 32), "11.2"),
    ((455, 23), "11.1"),
    ((450, 36), "11.0"),
]


def _driver_to_max_cuda(driver_version: str) -> str:
    """Map an NVIDIA driver version string to the maximum supported CUDA version."""
    try:
        drv = _parse_driver_version(driver_version)
    except (ValueError, IndexError):
        return ""
    for threshold, cuda_ver in _DRIVER_CUDA_MAP_PARSED:
        if drv >= threshold:
            return cuda_ver
    return ""


def _run(cmd: list[str], timeout: int = 10) -> str:
    """Run a command and return stdout, or empty string on failure."""
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return ""


def detect_gpus() -> tuple[list[GPUInfo], str]:
    """Detect GPUs and driver version via nvidia-smi.

    Returns (gpu_list, driver_version).
    """
    raw = _run([
        "nvidia-smi",
        "--query-gpu=name,compute_cap,memory.total,driver_version",
        "--format=csv,noheader,nounits",
    ])
    if not raw:
        return [], ""

    gpus: list[GPUInfo] = []
    driver = ""
    for line in raw.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        name, cc, mem_str, drv = parts[0], parts[1], parts[2], parts[3]
        try:
            memory = int(float(mem_str))
        except ValueError:
            memory = 0
        gpus.append(GPUInfo(name=name, compute_capability=cc, memory_mib=memory))
        if not driver:
            driver = drv
    return gpus, driver


def detect_nvcc_version() -> str:
    """Detect CUDA toolkit version from nvcc."""
    raw = _run(["nvcc", "--version"])
    if not raw:
        return ""
    # Example: "Cuda compilation tools, release 12.1, V12.1.105"
    m = re.search(r"release\s+([\d.]+)", raw)
    return m.group(1) if m else ""


def detect_gcc_version() -> str:
    """Detect GCC version."""
    raw = _run(["gcc", "--version"])
    if not raw:
        return ""
    m = re.search(r"(\d+\.\d+\.\d+)", raw)
    return m.group(1) if m else ""


def detect_python_version() -> str:
    """Detect Python version."""
    import sys
    return f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"


def detect_torch_info() -> tuple[str, str, bool | None]:
    """Detect PyTorch version, CUDA runtime version, and cxx11abi.

    Returns (torch_version, cuda_runtime_version, cxx11abi).
    cxx11abi is None if torch is not installed.
    """
    try:
        import torch  # type: ignore[import-not-found]
        torch_ver = torch.__version__
        cuda_ver = torch.version.cuda or ""
        try:
            abi = bool(torch._C._GLIBCXX_USE_CXX11_ABI)
        except AttributeError:
            abi = None
        return torch_ver, cuda_ver, abi
    except ImportError:
        return "", "", None


def detect_hardware() -> HardwareReport:
    """Run full hardware detection and return a HardwareReport."""
    gpus, driver = detect_gpus()
    nvcc_ver = detect_nvcc_version()
    gcc_ver = detect_gcc_version()
    python_ver = detect_python_version()
    torch_ver, cuda_runtime, cxx11abi = detect_torch_info()

    return HardwareReport(
        gpus=gpus,
        driver_version=driver,
        cuda_toolkit_version=nvcc_ver,
        cuda_runtime_version=cuda_runtime,
        max_supported_cuda=_driver_to_max_cuda(driver),
        cxx11abi=cxx11abi,
        gcc_version=gcc_ver,
        python_version=python_ver,
        torch_version=torch_ver,
        has_nvidia_smi=shutil.which("nvidia-smi") is not None,
        has_nvcc=shutil.which("nvcc") is not None,
        has_docker=shutil.which("docker") is not None,
        has_uv=shutil.which("uv") is not None,
    )
