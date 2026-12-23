# Third-party licenses and notices

The companion is distributed under the [Apache License 2.0](LICENSE). Source installs resolve packages with pip. The release ZIP includes Python, native libraries and a `licenses/` directory with their distribution notices. The app downloads model files separately to a local cache.

## Desktop application and redistribution

**pystray** by Moses Palmér is used under the [GNU Lesser General Public License version 3](https://github.com/moses-palmer/pystray/blob/v0.19.5/COPYING.LGPL) (LGPL-3.0, or later at your option). Both the GNU GPL and LGPL texts accompany the ZIP in `licenses/pystray/COPYING` and `licenses/pystray/COPYING.LGPL`. See the [upstream source](https://github.com/moses-palmer/pystray/tree/v0.19.5).

The PyInstaller `--onedir` build loads pystray as separate Python source files. You may modify or replace this library and reverse engineer the combined work to debug those modifications. Quit the companion, replace the `pystray` directory with a compatible version, then restart. On Windows it is in `_internal/pystray/`. On macOS look in `ai-manga-local-ocr.app/Contents/Resources/pystray/`. Changing an app bundle may invalidate its signature. To relink by rebuilding, install the desired compatible library into the build environment and run the [packaging commands](https://github.com/CR7-siuuu/ai-manga-local-ocr#개발자용-실행과-빌드) on the target OS.

**PyInstaller** is a build-time packaging tool. Its [GPLv2 license with the bootloader exception](https://pyinstaller.org/en/stable/license.html) permits distribution of the frozen application under its own license. The PyInstaller bootloader does not impose the GPL on the companion binary. The bundled components retain their individual terms. See `licenses/pyinstaller/` in the ZIP.

## Model and tokenizer files

Each linked Hugging Face repository declares **Apache-2.0**. The downloader uses the revisions below and checks the exact file length and SHA-256 digest in [app/model_manager.py](app/model_manager.py) before replacing cache entries. It loads ONNX graphs and text data only. It never imports repository code.

| Hugging Face repository | Pinned revision | Files relative to the repository root |
| --- | --- | --- |
| [SWHL/RapidOCR](https://huggingface.co/SWHL/RapidOCR) | [1cfba2e90fc938db55889873735088de210cc173](https://huggingface.co/SWHL/RapidOCR/tree/1cfba2e90fc938db55889873735088de210cc173/PP-OCRv4) | `PP-OCRv4/ch_PP-OCRv4_det_infer.onnx` for detection and `PP-OCRv4/ch_PP-OCRv4_rec_infer.onnx` for simplified Chinese and Latin case checks |
| [ml-resources/RapidOCR](https://huggingface.co/ml-resources/RapidOCR) | [9e3e86b140e395f7cc8fd546e809def4c7a45ff4](https://huggingface.co/ml-resources/RapidOCR/tree/9e3e86b140e395f7cc8fd546e809def4c7a45ff4/onnx) | `onnx/PP-OCRv4/rec/en_PP-OCRv4_rec_mobile.onnx`, `onnx/PP-OCRv4/rec/korean_PP-OCRv4_rec_mobile.onnx` and `onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile.onnx` for traditional Chinese and multilingual script identification |
| [ml-resources/RapidOCR](https://huggingface.co/ml-resources/RapidOCR) | Same revision | `onnx/PP-OCRv4/rec/arabic_PP-OCRv4_rec_mobile.onnx` for Arabic. `onnx/PP-OCRv5/rec/` contains the `latin`, `eslav` and `th` mobile recognition graphs for six Latin languages, Russian and Thai. |
| [dekthedev/PP-OCRv5-mobile-rec-vi-synth-RK3588](https://huggingface.co/dekthedev/PP-OCRv5-mobile-rec-vi-synth-RK3588) | [6bf8e49a3e20eefc3b1f719b49038d22cba57706](https://huggingface.co/dekthedev/PP-OCRv5-mobile-rec-vi-synth-RK3588/tree/6bf8e49a3e20eefc3b1f719b49038d22cba57706) | `ppocrv5_vi_rec.onnx` and `vi_dict.txt` for Vietnamese. Apache-2.0. |
| [onnx-community/manga-ocr-base-ONNX](https://huggingface.co/onnx-community/manga-ocr-base-ONNX) | [f9023406bb2f6b17df67bc4a327c56ecd20611f0](https://huggingface.co/onnx-community/manga-ocr-base-ONNX/tree/f9023406bb2f6b17df67bc4a327c56ecd20611f0/onnx) | Default `onnx/encoder_model_int8.onnx` and `onnx/decoder_model_int8.onnx`. FP32 uses `onnx/encoder_model.onnx` and `onnx/decoder_model.onnx` |
| [kha-white/manga-ocr-base](https://huggingface.co/kha-white/manga-ocr-base) | [aa6573bd10b0d446cbf622e29c3e084914df9741](https://huggingface.co/kha-white/manga-ocr-base/tree/aa6573bd10b0d446cbf622e29c3e084914df9741) | `vocab.txt` and `special_tokens_map.json` for both Japanese precision settings |

[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) and [RapidOCR](https://github.com/RapidAI/RapidOCR) provide the original OCR models and ONNX conversions. The ml-resources repository identifies itself as a mirror of RapidAI/RapidOCR on ModelScope. The RapidOCR CTC alphabets are embedded in the ONNX metadata. The Vietnamese model uses its matching external dictionary. [manga-ocr](https://github.com/kha-white/manga-ocr) by kha-white provides the Japanese model and the reference preprocessing and decoding behavior. The server uses the ONNX Community export.

## Python dependencies

These are the direct dependencies and versions checked in the Windows Python 3.12.2 environment. [pyproject.toml](pyproject.toml) specifies compatible ranges. Package copyrights and complete notices accompany the installed distributions.

| Package | Version checked | License and attribution |
| --- | --- | --- |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime) | `onnxruntime-directml` 1.24.4 on Windows. Other platforms use `onnxruntime` | MIT, Microsoft Corporation. See `onnxruntime/LICENSE` and `onnxruntime/ThirdPartyNotices.txt`. |
| [py3langid](https://pypi.org/project/py3langid/0.4.0/) | 0.4.0 | BSD-3-Clause. The language identification data ships with the package. See `licenses/py3langid/` for the original and fork notices. |
| [FastAPI](https://github.com/fastapi/fastapi) | 0.168.4 | MIT, Sebastián Ramírez |
| [Uvicorn](https://github.com/encode/uvicorn) | 0.58.0 | BSD-3-Clause, Encode OSS Ltd |
| [Pydantic](https://github.com/pydantic/pydantic) | 2.14.4 | MIT, Pydantic Services Inc. and individual contributors |
| [NumPy](https://github.com/numpy/numpy) | 2.5.5 | BSD-3-Clause, NumPy Developers. The wheel includes additional notices for bundled code. |
| [Pillow](https://github.com/python-pillow/Pillow) | 13.0.0 | MIT-CMU, Secret Labs AB, Fredrik Lundh, Jeffrey A. Clark and contributors |
| [OpenCV](https://github.com/opencv/opencv) and [opencv-python-headless](https://github.com/opencv/opencv-python) | 4.14.0.94 | OpenCV Apache-2.0. Python packaging MIT, Olli-Pekka Heinisuo. See `cv2/LICENSE.txt` and `cv2/LICENSE-3RD-PARTY.txt` for the wheel and bundled components, including FFmpeg under LGPL-2.1. |
| [pystray](https://github.com/moses-palmer/pystray) | 0.19.5 | LGPL-3.0-or-later, Moses Palmér. See replacement instructions above. |
| [PyInstaller](https://github.com/pyinstaller/pyinstaller) | 6.22.3 | GPL-2.0 with distribution exception for the bootloader. Build tool. |
| [Starlette](https://github.com/encode/starlette) | 1.11.2 | BSD-3-Clause, Encode OSS Ltd. FastAPI dependency and test client. |
| [httpx2](https://github.com/pydantic/httpx2) | 2.18.1 | BSD-3-Clause, Pydantic Services Inc. and individual contributors. Tests only. |
| [pytest](https://github.com/pytest-dev/pytest) | 9.2.0 | MIT, Holger Krekel and others. Tests only. |
| [Ruff](https://github.com/astral-sh/ruff) | 0.17.8 | MIT, Charles Marsh. Development only. |

The Windows ONNX Runtime wheel includes the DirectML 1.15.4 redistributable library under [Microsoft Software License Terms](https://www.nuget.org/packages/Microsoft.AI.DirectML/1.15.4/License). The build backend is [setuptools](https://github.com/pypa/setuptools) (MIT). Keep the respective distribution notices with any redistributed binaries.

The benchmark drawings and regression text are generated locally. Regression fixtures in `tests/fixtures/languages/` contain rasterized sample phrases. The release ZIP excludes these fixtures, system fonts and OCR model weights.
