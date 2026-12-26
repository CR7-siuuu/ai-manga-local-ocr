"""Build a native onedir release. Run with the target architecture's Python."""

import argparse
import hashlib
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory

from generate_icon import generate
from packaging.requirements import Requirement

from app import __version__
from app.config import APP_NAME

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"
DIST = ROOT / "dist"
TARGETS = ("win-x64", "macos-arm64", "macos-x64")
EXCLUDES = (
    "pytest",
    "ruff",
    "httpx2",
    "tkinter",
    "unittest",
    "pydoc",
    "doctest",
    "torch",
    "paddle",
    "ultralytics",
    "sympy",
    "mpmath",
)
QUICK_START = """AI Manga Local OCR {version}

1. ZIP 전체를 풀고 폴더를 그대로 유지하세요. Windows에서는 ai-manga-local-ocr.exe,
   macOS에서는 ai-manga-local-ocr.app을 실행하세요. Python 설치는 필요 없습니다.
2. 첫 실행 시 모델 약 220 MB를 받습니다. 트레이(메뉴 막대)의 점이 초록색이 되면
   확장 프로그램에서 로컬 OCR을 켜세요. 상태 확인 http://127.0.0.1:18420/health
3. 아이콘 메뉴에서 Device Mode를 바꾸거나 로그를 열 수 있습니다. 종료는 Quit입니다.
   Windows 로그인 때 자동으로 실행하려면 Start with Windows를 체크하세요.
4. Windows 트레이에서 Enable browser launch를 선택하면 Chrome에서 OCR과 설치된
   Ollama를 실행할 수 있습니다. 로그인 자동 시작과 별개이며, 해제하면 연결이 삭제됩니다.
   처음 모델 파일을 확인한 후 실제 OCR 요청 때 메모리에 올리고 3분 뒤에 해제합니다.

5. 확장 프로그램 4.0.0의 엔진 → 로컬 번역 체험에서 예문을 시험하세요.
   Ollama 또는 LM Studio의 번역 모델은 별도로 준비해야 합니다.
   빠진 글자는 이미지 위에서 Alt를 누르고 드래그해 다시 읽을 수 있습니다.

앱에는 게시자 서명이 없습니다. 공식 릴리스의 SHA-256과 ZIP 해시가 일치하고
출처를 신뢰할 때만 진행하세요. 악성 코드, 손상 또는 정책 차단 경고가 뜨면 중단하세요.

Extract the entire ZIP. Keep all files together. Run ai-manga-local-ocr.exe on Windows
or ai-manga-local-ocr.app on macOS. No Python installation required.
Allow the first model download (~220 MB). When the tray/menu bar dot turns green,
enable Local OCR in the extension. Use Device Mode to change engines, or Quit to stop.
Select Start with Windows in the tray menu to launch the app when you sign in.
On Windows, choose Enable browser launch to let browser links start OCR and the
installed Ollama app. Uncheck it to remove the link. This is separate from sign-in.
OCR models load on demand and are released after three minutes of inactivity.
In extension 4.0.0, open Engine → Try a local translation. Ollama or LM Studio
translation models are separate downloads. Alt-drag on an image to read missed text.
This app is unsigned. Verify the ZIP against the official SHA-256 before running.
Stop if the OS reports malware, file damage or a policy block.

https://github.com/CR7-siuuu/ai-manga-local-ocr/releases
See LICENSE and THIRD_PARTY_LICENSES.md, including pystray (LGPL-3.0) replacement rights.
"""


def native_target() -> str:
    arch = platform.machine().lower()
    if sys.platform == "win32" and arch in ("amd64", "x86_64") and sys.maxsize > 2**32:
        return "win-x64"
    if sys.platform == "darwin" and arch in ("arm64", "x86_64"):
        return "macos-arm64" if arch == "arm64" else "macos-x64"
    raise SystemExit(f"Unsupported build host: {sys.platform} {arch}")


def windows_output(staging: Path) -> Path:
    # PyInstaller recursively cleans its output before collecting the new files.
    # Detect a running tray executable before that cleanup can damage a live folder.
    executable = DIST / APP_NAME / f"{APP_NAME}.exe"
    try:
        with executable.open("r+b"):  # Open without truncating or writing anything.
            pass
    except FileNotFoundError:
        pass
    except PermissionError:
        print(f"Locked executable: {executable}. Staging the ZIP separately.", flush=True)
        return staging
    return DIST


def freeze(target: str, output: Path) -> None:
    if not importlib.util.find_spec("PyInstaller"):
        raise SystemExit('Install PyInstaller with python -m pip install -e ".[dev,packaging]"')
    command = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--noupx",
        "--onedir",
        "--windowed",
        "--name",
        APP_NAME,
        "--icon",
        str(generate()),
        "--specpath",
        str(BUILD),
        "--workpath",
        str(BUILD / "pyinstaller"),
        "--distpath",
        str(output),
        "--paths",
        str(ROOT),
        "--additional-hooks-dir",
        str(ROOT / "packaging" / "hooks"),
        "--collect-binaries",
        "onnxruntime",
        "--collect-binaries",
        "cv2",
        "--collect-data",
        "py3langid",
        "--hidden-import",
        "onnxruntime.capi.onnxruntime_pybind11_state",
        "--hidden-import",
        "cv2",
        "--hidden-import",
        "PIL.WebPImagePlugin",
        "--hidden-import",
        "pystray",
    ]
    if target == "win-x64":
        # onnxruntime-directml provides the same Python namespace as onnxruntime.
        ort = distribution("onnxruntime-directml")
        dll = ort.locate_file("onnxruntime/capi/DirectML.dll")
        if not dll.is_file():
            raise SystemExit(f"Missing {dll}. Install onnxruntime-directml.")
        command.extend(
            ["--add-binary", f"{dll}:onnxruntime/capi", "--hidden-import", "pystray._win32"]
        )
    else:
        arch = "arm64" if target == "macos-arm64" else "x86_64"
        command.extend(
            [
                "--target-arch",
                arch,
                "--osx-bundle-identifier",
                "io.github.CR7-siuuu.ai-manga-local-ocr",
                "--hidden-import",
                "pystray._darwin",
                "--hidden-import",
                "PyObjCTools.MachSignals",
                "--hidden-import",
                "PyObjCTools.AppHelper",
            ]
        )
    for module in EXCLUDES:
        command.extend(["--exclude-module", module])
    command.append(str(ROOT / "app" / "tray.py"))
    env = os.environ.copy()
    env.setdefault("PYINSTALLER_CONFIG_DIR", str(BUILD / "pyi-cache"))
    subprocess.run(command, check=True, cwd=ROOT, env=env)


def copy_notices(bundle: Path) -> None:
    for name in ("LICENSE", "THIRD_PARTY_LICENSES.md"):
        shutil.copy2(ROOT / name, bundle / name)
    (bundle / "README_FIRST.txt").write_text(
        QUICK_START.format(version=__version__), encoding="utf-8-sig"
    )
    notices = bundle / "licenses"
    notices.mkdir(exist_ok=True)
    python_license = Path(sys.base_prefix) / "LICENSE.txt"
    if python_license.exists():
        shutil.copy2(python_license, notices / "Python.txt")

    # Carry wheel notices (including pystray COPYING + COPYING.LGPL) for runtime
    # dependencies and the PyInstaller bootloader. Ignore optional/test extras.
    pending = [APP_NAME, "pyinstaller"]
    visited = set()
    while pending:
        name = pending.pop()
        dist = distribution(name)
        key = dist.name.lower()
        if key in visited:
            continue
        visited.add(key)
        if key != "pyinstaller":
            for raw in dist.requires or ():
                req = Requirement(raw)
                if not req.marker or req.marker.evaluate({"extra": ""}):
                    pending.append(req.name)
        if key == APP_NAME:
            continue
        for file in dist.files or ():
            if ".." in file.parts:
                continue
            if (
                file.name.lower().startswith(("license", "copying", "thirdpartynotices", "notice"))
                or "licenses" in file.parts
            ):
                dest = notices / key / (Path(*file.parts[1:]) if len(file.parts) > 1 else file)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file.locate(), dest)


def verify_bundle(bundle: Path) -> list[Path]:
    files = sorted(p for p in bundle.rglob("*") if p.is_file() or p.is_symlink())
    for file in files:
        if file.suffix.lower() == ".onnx":
            raise ValueError(f"Model weights must not be bundled: {file}")
    if not any(p.as_posix().endswith("/pystray/__init__.py") for p in files):
        raise ValueError("pystray must remain replaceable as source files")
    for name in ("COPYING", "COPYING.LGPL"):
        if not (bundle / "licenses" / "pystray" / name).is_file():
            raise ValueError(f"Missing pystray {name}")
    return files


def write_archive(bundle: Path, target: str, destination: Path) -> Path:
    files = verify_bundle(bundle)
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / f"{APP_NAME}-{__version__}-{target}.zip"
    if target.startswith("macos-"):
        # Preserve .app symlinks and Mach-O executable permissions.
        subprocess.run(
            ["/usr/bin/ditto", "-c", "-k", "--keepParent", "--norsrc", str(bundle), str(archive)],
            check=True,
        )
    else:
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file in files:
                zf.write(file, file.relative_to(bundle.parent))
    with archive.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    archive.with_suffix(".zip.sha256").write_text(
        f"{digest}  {archive.name}\n", encoding="ascii", newline="\n"
    )
    size = sum(p.lstat().st_size for p in files)
    print(f"Bundle: {size:,} bytes, {len(files)} files, 0 ONNX weights")
    print(f"{archive}: {archive.stat().st_size:,} bytes ({archive.stat().st_size / 1e6:.6f} MB)")
    print(f"SHA-256: {digest}")
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", choices=TARGETS, required=True)
    target = parser.parse_args().target
    if target != native_target():
        parser.error(f"{target} requires a matching OS and architecture (host: {native_target()})")
    BUILD.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=BUILD) as tmp:
        if target == "win-x64":
            output = windows_output(Path(tmp))
            freeze(target, output)
            bundle = output / APP_NAME
            if not (bundle / "_internal/onnxruntime/capi/DirectML.dll").is_file():
                raise SystemExit("Frozen DirectML.dll is missing")
        else:
            freeze(target, Path(tmp))
            bundle = Path(tmp) / "release" / APP_NAME
            bundle.mkdir(parents=True)
            shutil.move(Path(tmp) / f"{APP_NAME}.app", bundle / f"{APP_NAME}.app")
        copy_notices(bundle)
        write_archive(bundle, target, DIST)


if __name__ == "__main__":
    main()
