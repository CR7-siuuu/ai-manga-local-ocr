"""Local hardware inventory and advisory model sizes. No model or network access."""

import ctypes as ct
import platform
import subprocess
import sys
from functools import cache
from pathlib import Path
from threading import Lock
from uuid import UUID

_GIB = 1024**3
_SYSTEM32 = 0x00000800  # LOAD_LIBRARY_SEARCH_SYSTEM32
_SOFTWARE = 2  # DXGI_ADAPTER_FLAG_SOFTWARE
_FACTORY1 = UUID("770aae78-f26f-4dba-a829-253c83d1b387").bytes_le
_profile_lock = Lock()


class _MemoryStatusEx(ct.Structure):
    _fields_ = [
        ("dwLength", ct.c_uint32),
        ("dwMemoryLoad", ct.c_uint32),
        ("ullTotalPhys", ct.c_uint64),
        ("remaining", ct.c_uint64 * 6),
    ]


class _AdapterDesc1(ct.Structure):
    # DXGI_ADAPTER_DESC1 uses pointer-sized counts, including on 64-bit Windows.
    _fields_ = [
        ("Description", ct.c_wchar * 128),
        ("VendorId", ct.c_uint32),
        ("DeviceId", ct.c_uint32),
        ("SubSysId", ct.c_uint32),
        ("Revision", ct.c_uint32),
        ("DedicatedVideoMemory", ct.c_size_t),
        ("DedicatedSystemMemory", ct.c_size_t),
        ("SharedSystemMemory", ct.c_size_t),
        ("AdapterLuid", ct.c_uint32 * 2),
        ("Flags", ct.c_uint32),
    ]


def _windows_ram() -> int:
    query = ct.WinDLL("kernel32.dll", winmode=_SYSTEM32).GlobalMemoryStatusEx
    query.argtypes = [ct.POINTER(_MemoryStatusEx)]
    query.restype = ct.c_int
    status = _MemoryStatusEx(dwLength=ct.sizeof(_MemoryStatusEx))
    return status.ullTotalPhys if query(ct.byref(status)) else 0


def _windows_gpu() -> tuple[str | None, int]:
    create = ct.WinDLL("dxgi.dll", winmode=_SYSTEM32).CreateDXGIFactory1
    create.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p)]
    create.restype = ct.c_int32
    # COM method prototypes take the interface as an extra first argument.
    enum = ct.WINFUNCTYPE(ct.c_int32, ct.c_uint32, ct.POINTER(ct.c_void_p))(12, "EnumAdapters1")
    describe = ct.WINFUNCTYPE(ct.c_int32, ct.POINTER(_AdapterDesc1))(10, "GetDesc1")
    release = ct.WINFUNCTYPE(ct.c_uint32)(2, "Release")
    factory = ct.c_void_p()
    if create(_FACTORY1, ct.byref(factory)) != 0 or not factory:
        return None, 0

    best = (None, 0)
    try:
        index = 0
        while True:
            adapter = ct.c_void_p()
            if enum(factory, index, ct.byref(adapter)) != 0 or not adapter:
                break
            try:
                desc = _AdapterDesc1()
                if (
                    describe(adapter, ct.byref(desc)) == 0
                    and not desc.Flags & _SOFTWARE
                    and (best[0] is None or desc.DedicatedVideoMemory > best[1])
                ):
                    best = (desc.Description, desc.DedicatedVideoMemory)
            finally:
                release(adapter)
            index += 1
    finally:
        release(factory)
    return best


def _total_ram() -> int:
    try:
        if sys.platform == "win32":
            return _windows_ram()
        if sys.platform == "darwin":
            return int(subprocess.check_output(["/usr/sbin/sysctl", "-n", "hw.memsize"], timeout=2))
        if sys.platform.startswith("linux"):
            for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except (OSError, AttributeError, ValueError, IndexError, subprocess.SubprocessError):
        pass
    return 0


@cache
def _detect_hardware() -> dict:
    arch = platform.machine().lower()
    gpu, vram = None, 0
    if sys.platform == "win32":
        try:
            gpu, vram = _windows_gpu()
        except (OSError, AttributeError, ValueError, ct.ArgumentError):
            pass  # Older systems, remote desktops or missing DXGI.
    return {
        "platform": sys.platform,
        "arch": arch,
        "ram_gb": _total_ram() / _GIB,
        "gpu_name": gpu,
        "vram_gb": vram / _GIB,
        "unified_memory": sys.platform == "darwin" and arch == "arm64",
    }


def get_hardware_profile() -> dict:
    # Two simultaneous first requests must not both enumerate the adapters.
    with _profile_lock:
        return _detect_hardware().copy()


# The 3B Qwen2.5 tag carries a separate license from its 7B and 14B siblings.
_MODELS = {
    "qwen2.5:3b": ("Qwen2.5 3B", 1.9, "Qwen Research License"),
    "gemma3:4b": ("Gemma 3 4B", 3.3, "Gemma Terms"),
    "qwen2.5:7b": ("Qwen2.5 7B", 4.7, "Apache-2.0"),
    "qwen3:8b": ("Qwen3 8B", 5.2, "Apache-2.0"),
    "qwen2.5:14b": ("Qwen2.5 14B", 9.0, "Apache-2.0"),
    "gemma3:12b": ("Gemma 3 12B", 8.1, "Gemma Terms"),
    "gemma3:27b": ("Gemma 3 27B", 17.0, "Gemma Terms"),
    "qwen3:14b": ("Qwen3 14B", 9.3, "Apache-2.0"),
}
PULLABLE_MODELS: frozenset[str] = frozenset(
    tag for tag, (_, _, license_name) in _MODELS.items() if license_name == "Apache-2.0"
)
_TIERS = {
    "low": (("qwen2.5:3b", "light"), ("gemma3:4b", "quality")),
    "mid": (("qwen2.5:7b", "recommended"), ("qwen3:8b", "quality")),
    "high": (
        ("qwen2.5:14b", "recommended"),
        ("gemma3:12b", "quality"),
        ("qwen2.5:7b", "fast"),
    ),
    "ultra": (
        ("gemma3:27b", "recommended"),
        ("qwen2.5:14b", "fast"),
        ("qwen3:14b", "quality"),
    ),
}


def recommend_llm_models(hardware: dict) -> dict:
    budget = (
        hardware["ram_gb"] * 0.65 if hardware.get("unified_memory") else hardware.get("vram_gb", 0)
    )
    if budget < 5.5:
        tier = "low"
    elif budget < 10.5:
        tier = "mid"
    elif budget < 19.5:
        tier = "high"
    else:
        tier = "ultra"

    models = []
    for tag, badge in _TIERS[tier]:
        name, size, license_name = _MODELS[tag]
        models.append(
            {
                "model": tag,
                "name": name,
                "size_gb": size,
                "license": license_name,
                "terms_notice": license_name != "Apache-2.0",
                "can_pull": license_name == "Apache-2.0",
                "pull_command": f"ollama pull {tag}",
                "url": f"https://ollama.com/library/{tag}",
                "badge": badge,
            }
        )
    return {
        "tier": tier,
        "effective_vram_gb": round(budget, 2),
        "advice": (
            "Prefer Chrome Built-in Translator or Hybrid Gemini. Try a small local model "
            "only if needed."
            if tier == "low"
            else "Leave memory for OCR, other apps and the model's context window."
        ),
        "models": models,
    }
