# Third-Party Licenses & Notices

This project (`ai-manga-local-ocr`) is licensed under the **Apache License 2.0** and plans to use or download the following open-source libraries and models. Please update versions, exact copyright holders, and model card links as each dependency is integrated.

| Component | Role | License | Upstream |
| :--- | :--- | :--- | :--- |
| **PaddleOCR** | Text detection & multilingual OCR models (ONNX) | Apache-2.0 | https://github.com/PaddlePaddle/PaddleOCR |
| **manga-ocr** | Japanese manga OCR model (ONNX) | Apache-2.0 | https://github.com/kha-white/manga-ocr |
| **ONNX Runtime** | Cross-platform ONNX inference engine (CPU / DirectML / CoreML) | MIT | https://github.com/microsoft/onnxruntime |
| **FastAPI** | Local HTTP API server framework | MIT | https://github.com/fastapi/fastapi |
| **Uvicorn** | ASGI server | BSD-3-Clause | https://github.com/encode/uvicorn |
| **Pillow** | Image loading and preprocessing | MIT-CMU | https://github.com/python-pillow/Pillow |
| **OpenCV (`opencv-python-headless`)** | Image geometry and bounding box post-processing | Apache-2.0 | https://github.com/opencv/opencv |
| **pystray** | System tray icon UI | LGPL-3.0* | https://github.com/moses-palmer/pystray |

> **Note on `pystray` (LGPL-3.0) & ONNX Model Weights:**
> - When integrating a system tray library into a standalone frozen executable, review LGPL-3.0 dynamic linking requirements or consider a permissive alternative (MIT/Apache-2.0/BSD) if distributing closed binaries.
> - Before configuring automatic downloads for any third-party converted ONNX weights (e.g., from Hugging Face), verify the model card license to ensure it matches Apache-2.0 / MIT (and has no `NC` / non-commercial restriction).
