import ctypes as ct
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import hardware as hw

GIB = 1024**3


@pytest.fixture
def system(monkeypatch):
    hw._detect_hardware.cache_clear()
    fake = SimpleNamespace(platform="win32")
    monkeypatch.setattr(hw, "sys", fake)
    monkeypatch.setattr(hw.platform, "machine", lambda: "AMD64")
    yield fake
    hw._detect_hardware.cache_clear()


def test_windows_dxgi_size_selection_release_and_cache(system, monkeypatch):
    adapters = [
        ("Microsoft Basic Render Driver", 63 * GIB, 2, 0),
        ("Integrated", 512 * 1024**2, 0, 0),
        ("Fastest", 12 * GIB + 1024, 0, 0),
        ("Another GPU", 8 * GIB, 0, 0),
        ("Software with other flags", 32 * GIB, 3, 0),
        ("Broken", 48 * GIB, 0, -1),
    ]
    released = []
    loaded = []

    def create(iid, out):
        assert iid.hex() == "78ae0a776ff2ba4da829253c83d1b387"
        ct.cast(out, ct.POINTER(ct.c_void_p))[0] = 100
        return 0

    def enum(factory, index, out):
        assert factory.value == 100
        if index == len(adapters):
            return 0x887A0002  # DXGI_ERROR_NOT_FOUND
        ct.cast(out, ct.POINTER(ct.c_void_p))[0] = index + 1
        return 0

    def describe(adapter, out):
        name, memory, flags, result = adapters[adapter.value - 1]
        desc = ct.cast(out, ct.POINTER(hw._AdapterDesc1)).contents
        desc.Description = name
        desc.DedicatedVideoMemory = memory
        desc.SharedSystemMemory = 100 * GIB
        desc.Flags = flags
        return result

    def memory_status(out):
        status = ct.cast(out, ct.POINTER(hw._MemoryStatusEx)).contents
        assert status.dwLength == 64
        status.ullTotalPhys = 32 * GIB - 4096
        return 1

    def load(name, winmode):
        loaded.append(name)
        assert winmode == 0x800
        return SimpleNamespace(CreateDXGIFactory1=create, GlobalMemoryStatusEx=memory_status)

    def prototype(*args):
        return lambda index, name: {
            (12, "EnumAdapters1"): enum,
            (10, "GetDesc1"): describe,
            (2, "Release"): lambda obj: released.append(obj.value),
        }[index, name]

    monkeypatch.setattr(ct, "WinDLL", load, raising=False)
    monkeypatch.setattr(ct, "WINFUNCTYPE", prototype, raising=False)
    profile = hw.get_hardware_profile()
    assert profile["ram_gb"] == (32 * GIB - 4096) / GIB
    assert profile["gpu_name"] == "Fastest"
    assert profile["vram_gb"] == (12 * GIB + 1024) / GIB
    assert not profile["unified_memory"]
    profile["gpu_name"] = "edited"
    assert hw.get_hardware_profile()["gpu_name"] == "Fastest"
    assert loaded == ["dxgi.dll", "kernel32.dll"]
    assert released == [1, 2, 3, 4, 5, 6, 100]


def test_dxgi_unavailable_keeps_system_ram(system, monkeypatch):
    def unavailable(*args, **kwargs):
        raise OSError("DXGI unavailable")

    monkeypatch.setattr(ct, "WinDLL", unavailable, raising=False)
    monkeypatch.setattr(hw, "_windows_ram", lambda: 64 * GIB)
    profile = hw.get_hardware_profile()
    assert profile["ram_gb"] == 64
    assert profile["gpu_name"] is None and profile["vram_gb"] == 0
    assert hw.recommend_llm_models(profile)["tier"] == "low"


@pytest.mark.parametrize(
    "arch,ram,budget,tier",
    [
        ("arm64", 8, 5.2, "low"),
        ("arm64", 16, 10.4, "mid"),
        ("arm64", 24, 15.6, "high"),
        ("arm64", 32, 20.8, "ultra"),
        ("x86_64", 32, 0, "low"),
    ],
)
def test_macos_memory(system, monkeypatch, arch, ram, budget, tier):
    system.platform = "darwin"
    monkeypatch.setattr(hw.platform, "machine", lambda: arch)

    def sysctl(cmd, timeout):
        assert cmd == ["/usr/sbin/sysctl", "-n", "hw.memsize"]
        return f"{ram * GIB}\n".encode()

    monkeypatch.setattr(hw.subprocess, "check_output", sysctl)
    profile = hw.get_hardware_profile()
    assert profile["ram_gb"] == ram and profile["vram_gb"] == 0
    assert profile["unified_memory"] is (arch == "arm64")
    rec = hw.recommend_llm_models(profile)
    assert rec["tier"] == tier and rec["effective_vram_gb"] == budget


@pytest.mark.parametrize("meminfo,gb", [("MemTotal:  16777216 kB\nMemFree: 32 kB", 16), ("", 0)])
def test_linux_ram(system, monkeypatch, meminfo, gb):
    system.platform = "linux"

    def read(path, encoding):
        assert path.as_posix() == "/proc/meminfo"
        return meminfo

    monkeypatch.setattr(Path, "read_text", read)
    profile = hw.get_hardware_profile()
    assert profile["ram_gb"] == gb and not profile["unified_memory"]


@pytest.mark.parametrize(
    "vram,tier",
    [
        (0, "low"),
        (5.499, "low"),
        (5.5, "mid"),
        (10.499, "mid"),
        (10.5, "high"),
        (19.499, "high"),
        (19.5, "ultra"),
        (24, "ultra"),
    ],
)
def test_tier_boundaries(vram, tier):
    rec = hw.recommend_llm_models({"ram_gb": 128, "vram_gb": vram, "unified_memory": False})
    assert rec["tier"] == tier
    if tier == "low":
        assert "Chrome Built-in Translator" in rec["advice"] and "Hybrid Gemini" in rec["advice"]


@pytest.mark.parametrize(
    "vram,expected",
    [
        (4, [("qwen2.5:3b", 1.9, "light"), ("gemma3:4b", 3.3, "quality")]),
        (8, [("qwen2.5:7b", 4.7, "recommended"), ("qwen3:8b", 5.2, "quality")]),
        (
            12,
            [
                ("qwen2.5:14b", 9.0, "recommended"),
                ("gemma3:12b", 8.1, "quality"),
                ("qwen2.5:7b", 4.7, "fast"),
            ],
        ),
        (
            24,
            [
                ("gemma3:27b", 17.0, "recommended"),
                ("qwen2.5:14b", 9.0, "fast"),
                ("qwen3:14b", 9.3, "quality"),
            ],
        ),
    ],
)
def test_recommendation_metadata_and_official_links(vram, expected):
    models = hw.recommend_llm_models({"vram_gb": vram})["models"]
    assert [(m["model"], m["size_gb"], m["badge"]) for m in models] == expected
    for item in models:
        tag = item["model"]
        assert item["name"].strip()
        assert item["url"] == f"https://ollama.com/library/{tag}"
        assert item["pull_command"] == f"ollama pull {tag}"
        assert item["can_pull"] is (item["license"] == "Apache-2.0")
        assert item["can_pull"] is (tag in hw.PULLABLE_MODELS)
        if tag.startswith("gemma3:"):
            assert item["license"] == "Gemma Terms" and item["terms_notice"] is True
        elif tag == "qwen2.5:3b":
            assert item["license"] == "Qwen Research License" and item["terms_notice"] is True
        else:
            assert item["license"] == "Apache-2.0" and item["terms_notice"] is False


def test_pullable_models_only_include_apache_tags():
    assert isinstance(hw.PULLABLE_MODELS, frozenset)
    assert hw.PULLABLE_MODELS == {"qwen2.5:7b", "qwen3:8b", "qwen2.5:14b", "qwen3:14b"}
    assert hw.PULLABLE_MODELS == {
        tag for tag, (_, _, license_name) in hw._MODELS.items() if license_name == "Apache-2.0"
    }


def test_live_hardware_profile():
    profile = hw.get_hardware_profile()
    assert profile["platform"] == sys.platform
    assert profile["ram_gb"] > 0 and profile["vram_gb"] >= 0
    # Identify the target machine independently so a DXGI failure cannot skip the assertion.
    smi = shutil.which("nvidia-smi") if sys.platform == "win32" else None
    if smi:
        cards = subprocess.check_output(
            [smi, "--query-gpu=name", "--format=csv,noheader"], text=True, timeout=10
        ).splitlines()
        if cards == ["NVIDIA GeForce RTX 4070 Ti"]:
            assert profile["gpu_name"] == cards[0]
            assert 11.0 <= profile["vram_gb"] < 13.0
            assert hw.recommend_llm_models(profile)["tier"] == "high"
