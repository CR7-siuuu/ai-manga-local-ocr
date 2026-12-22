# ai-manga-local-ocr

> **Lightweight local ONNX OCR companion server for [AI Image & Manga Translator](https://chromewebstore.google.com/detail/ai-image-manga-translator/pcphipgeglfflbhmhdgdkfffkoiapoeb)**

[AI Image & Manga Translator](https://chromewebstore.google.com/detail/ai-image-manga-translator/pcphipgeglfflbhmhdgdkfffkoiapoeb) 크롬 확장 프로그램과 연동하여, **API 키나 고사양 GPU 없이도 완전 무료·오프라인으로 이미지 및 만화의 텍스트 위치와 원문을 추출하는 경량 로컬 OCR 서버**입니다.

*(현재 초기 기획 및 리포지토리 세팅 단계입니다. 상세 설계는 [docs/PLAN.md](./docs/PLAN.md)를 참고해 주세요.)*

---

## 주요 특징 (예정)

- **초경량 ONNX 기반 OCR:** PyTorch 없이 `ONNX Runtime`(`DirectML` / `CoreML` / `CPU`)으로 가볍고 빠르게 동작
- **언어별 최적 모델 라우팅 (Apache 2.0):**
  - 텍스트 탐지: `PaddleOCR` (ONNX) + 만화 말풍선 병합 후처리
  - 일본어 인식: `manga-ocr` (ONNX) — 세로쓰기·후리가나·특수 폰트 대응
  - 다국어(영·중·한 등) 인식: `PaddleOCR` (ONNX)
- **확장 프로그램 모듈형 번역 연동:**
  - **무료·노글카 기본 모드:** 로컬 OCR + Chrome 내장 온디바이스 `Translator API`
  - **하이브리드 모드:** 로컬 OCR + Gemini API (텍스트 전용 — 저비용 & 이미지 검열 회피)
  - **고급 로컬 모드:** 로컬 OCR + OpenAI 호환 로컬 LLM (`Ollama` / `LM Studio`)
- **기존 오버레이 100% 호환:** `0~1000` 정규화 좌표(`box_2d`)를 반환해 확장 프로그램의 기존 블러·텍스트 렌더링 로직 그대로 활용

---

## API 명세 요약

기본 주소: `http://127.0.0.1:18420`

| Method | Endpoint | 설명 |
| :--- | :--- | :--- |
| `GET` | `/health` | 서버 실행 상태, 추론 디바이스, 모델 준비 여부 및 지원 언어 확인 |
| `POST` | `/ocr` | Base64 이미지를 받아 정규화 좌표(`box_2d: [ymin, xmin, ymax, xmax]`)와 원문 텍스트 반환 |

자세한 요청/응답 스키마와 단계별 로드맵은 [docs/PLAN.md](./docs/PLAN.md)에 정리되어 있습니다.

---

## 로드맵

- [x] 전체 아키텍처 및 API 명세 기획 ([docs/PLAN.md](./docs/PLAN.md))
- [ ] **Phase 1:** 로컬 경량 OCR `FastAPI` 서버 MVP 구현 (`/health`, `/ocr`)
- [ ] **Phase 2:** 크롬 확장 프로그램 연동 (`optional_host_permissions` + `Chrome Translator API`)
- [ ] **Phase 3:** 하이브리드 번역(Gemini 텍스트 전용) 및 OpenAI 호환 로컬 LLM 연동
- [ ] **Phase 4:** 최초 실행 시 모델 자동 다운로드, 시스템 트레이 UI, GitHub Actions 자동 빌드/릴리즈

---

## 라이선스

본 프로젝트는 **Apache License 2.0**을 따릅니다. 자세한 내용은 [LICENSE](./LICENSE)와 [THIRD_PARTY_LICENSES.md](./THIRD_PARTY_LICENSES.md)를 참고하세요.
