"""Exercise only the installed ZIP, from an empty working directory and data dir."""

import argparse
import base64
import hashlib
import io
import json
import os
import socket
import subprocess
import sys
import time
import zipfile
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from app import __version__
from app.config import APP_NAME
from app.hardware import get_hardware_profile, recommend_llm_models
from app.model_manager import ModelManager, manifest

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "benchmarks" / "samples"
EXPECTED = {
    "01_moonrise": ("ja", ["明日は晴れるかな", "もちろん", "一緒に行こう"]),
    "03_impact": ("en", ["LOOK OUT!", "BAM"]),
}


def verify_archive(archive: Path) -> None:
    checksum = archive.with_suffix(".zip.sha256").read_text("ascii").strip()
    with archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if checksum != f"{digest}  {archive.name}":
        raise ValueError("ZIP checksum or filename mismatch")
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        if any(name.lower().endswith(".onnx") for name in names):
            raise ValueError("Found bundled ONNX weights")
        for name in ("LICENSE", "THIRD_PARTY_LICENSES.md", "README_FIRST.txt"):
            if f"{APP_NAME}/{name}" not in names:
                raise ValueError(f"Missing {name}")
    print(f"Verified {archive.name}: {digest}, {len(names)} entries, 0 ONNX weights")


def extract(archive: Path, directory: Path) -> Path:
    verify_archive(archive)
    bundle = directory / APP_NAME
    if sys.platform == "darwin":
        subprocess.run(["/usr/bin/ditto", "-x", "-k", str(archive), str(directory)], check=True)
        return bundle / f"{APP_NAME}.app" / "Contents" / "MacOS" / APP_NAME
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(directory)
    return bundle / f"{APP_NAME}.exe"


def request(port: int, path: str = "/health", payload: dict | None = None) -> dict:
    conn = HTTPConnection("127.0.0.1", port, timeout=60 if payload is not None else 5)
    try:
        if payload is None:
            conn.request("GET", path)
        else:
            conn.request("POST", path, json.dumps(payload), {"Content-Type": "application/json"})
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            raise AssertionError(f"HTTP {response.status}: {body[:300]!r}")
        return json.loads(body)
    finally:
        conn.close()


def wait_for_server(process, port: int, full: bool) -> dict:
    deadline = time.monotonic() + (120 if full else 45)
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Server exited early with code {process.returncode}")
        try:
            health = request(port)
        except ConnectionRefusedError:
            time.sleep(0.2)
            continue
        assert health["status"] == "ok" and health["version"] == __version__, health
        assert health["latest_version"] is None and health["update_available"] is False, health
        assert health["device"] in ("directml", "cpu") and "cpu" in health["available_providers"]
        assert health["device"] in health["available_providers"]
        if full and not health["models_ready"]:
            time.sleep(0.25)
            continue
        assert health["models_ready"] is full and health["download_progress"] == float(full), health
        print("GET /health 200", json.dumps(health))
        return health
    raise TimeoutError("Frozen server did not reach the expected state")


def check_discovery(port: int) -> None:
    data = request(port, "/llm/discover")
    hardware = data["hardware"]
    # An omitted DLL or module in the frozen build must not silently select the low tier.
    assert hardware == get_hardware_profile(), hardware
    assert hardware["ram_gb"] > 0 and hardware["vram_gb"] >= 0
    assert isinstance(hardware["unified_memory"], bool)
    rec = data["recommendations"]
    assert rec == recommend_llm_models(hardware)
    assert rec["tier"] in {"low", "mid", "high", "ultra"} and rec["models"]
    if hardware["gpu_name"] == "NVIDIA GeForce RTX 4070 Ti":
        assert 11 <= hardware["vram_gb"] < 13 and rec["tier"] == "high"
    for model in rec["models"]:
        assert model["url"] == f"https://ollama.com/library/{model['model']}"
        assert model["pull_command"] == f"ollama pull {model['model']}"
    assert data["ollama_url"] == "https://ollama.com/download"
    assert data["lmstudio_url"] == "https://lmstudio.ai"
    providers = data["providers"]
    assert [p["kind"] for p in providers] == ["ollama", "lmstudio"]
    assert all(isinstance(p["online"], bool) and isinstance(p["models"], list) for p in providers)
    print(
        "GET /llm/discover 200",
        json.dumps(hardware),
        f"tier={rec['tier']}",
        [model["model"] for model in rec["models"]],
        {p["kind"]: p["online"] for p in providers},
    )


def check_ocr(port: int) -> None:
    for name, (lang, expected) in EXPECTED.items():
        image = (SAMPLES / f"{name}.png").read_bytes()
        result = request(
            port,
            "/ocr",
            {
                "image_base64": base64.b64encode(image).decode("ascii"),
                "source_lang": lang,
                "skip_sfx": False,
                "include_bg_patch": True,
            },
        )
        blocks = result["blocks"]
        actual = [b["text"] for b in blocks]
        assert actual == expected, (name, actual, expected)
        assert all(b["detected_lang"] == lang for b in blocks)
        patches = []
        for block in blocks:
            data = block["bg_patch_base64"]
            if name == "03_impact":
                assert block["bg_type"] == "complex" and data.startswith("data:image/webp;base64,")
                raw = base64.b64decode(data.split(",", 1)[1], validate=True)
                with Image.open(io.BytesIO(raw), formats=["WEBP"]) as patch:
                    patch.load()
                    patches.append((patch.size, len(raw)))
            else:
                assert block["bg_type"] == "solid" and data is None
        print(f"POST /ocr 200 {name}.png {actual} WebP={patches} {result['elapsed_ms']} ms")


def run(executable: Path, directory: Path, port: int, models: Path | None):
    data = directory / "user data"
    stop = directory / "shutdown"
    version = directory / "version.txt"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("OCR_", "PYTHON", "PYI_"))}
    env.pop("VIRTUAL_ENV", None)
    env["PATH"] = (
        os.defpath
        if sys.platform != "win32"
        else os.pathsep.join([str(Path(env["SYSTEMROOT"]) / "System32"), env["SYSTEMROOT"]])
    )
    subprocess.run(
        [executable, "--version", "--version-file", version],
        env=env,
        cwd=directory,
        check=True,
        timeout=30,
    )
    assert version.read_text("utf-8").strip() == __version__
    print(f"Frozen --version-file: {__version__}")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", port))
        port = probe.getsockname()[1]
    cmd = [
        executable,
        "--no-tray",
        "--port",
        str(port),
        "--data-dir",
        data,
        "--shutdown-file",
        stop,
    ]
    if models:
        for asset in manifest("int8").values():
            if not ModelManager._valid(models / asset.name, asset):
                raise ValueError(f"Missing or invalid cached model: {asset.name}")
        env["OCR_MODELS_DIR"] = str(models)
        env["OCR_CHECK_UPDATES"] = "0"
        print(f"OCR_MODELS_DIR={models} (verified INT8 cache)")
    else:
        cmd.append("--skip-model-init")
    print("Launching", subprocess.list2cmdline(cmd), flush=True)
    process = subprocess.Popen(cmd, env=env, cwd=directory)
    try:
        health = wait_for_server(process, port, full=models is not None)
        check_discovery(port)
        if models:
            if sys.platform == "win32":
                assert "directml" in health["available_providers"]
            check_ocr(port)
            print("Auto device after OCR:", request(port)["device"])
        assert not (data / "models").exists()
        defaults = json.loads((data / "config.json").read_text("utf-8"))
        assert defaults == {"port": 18420, "device_mode": "auto", "manga_ocr_precision": "int8"}
    finally:
        if process.poll() is None:
            if sys.platform == "win32":
                stop.touch()
            else:
                process.terminate()  # SIGTERM on macOS
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
                raise RuntimeError("Graceful shutdown timed out") from None
    log = (data / "server.log").read_text("utf-8")
    assert process.returncode == 0 and "Application shutdown complete" in log, log[-2000:]
    assert " ERROR " not in log and "Traceback" not in log, log[-2000:]
    assert "device mode: auto" in log and "Downloading " not in log
    print("Uvicorn shutdown complete, exit code 0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target",
        choices=["win-x64", "macos-arm64", "macos-x64"],
        default="win-x64" if sys.platform == "win32" else "macos-arm64",
    )
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--port", type=int, default=18499, help="pass 0 for a free port")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--skip-model-init", action="store_true", help="offline startup only (default)"
    )
    mode.add_argument(
        "--ocr", action="store_true", help="use local INT8 models and benchmark pages"
    )
    parser.add_argument(
        "--models-dir", type=Path, default=Path(os.getenv("OCR_MODELS_DIR", ROOT / "models"))
    )
    args = parser.parse_args()
    archive = args.archive or ROOT / "dist" / f"{APP_NAME}-{__version__}-{args.target}.zip"
    (ROOT / "build").mkdir(exist_ok=True)
    with TemporaryDirectory(dir=ROOT / "build", prefix="frozen smoke ") as tmp:
        directory = Path(tmp)
        executable = extract(archive.resolve(), directory)
        try:
            run(executable, directory, args.port, args.models_dir.resolve() if args.ocr else None)
        except Exception:
            log = directory / "user data" / "server.log"
            if log.exists():
                print(log.read_text("utf-8")[-4000:], file=sys.stderr)
            raise


if __name__ == "__main__":
    main()
