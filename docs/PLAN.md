# AI Image & Manga Translator — 로컬 OCR 모드 기획서

> [!NOTE]
> 본 기획서는 기존 크롬 확장 프로그램([AI Image & Manga Translator](https://chromewebstore.google.com/detail/ai-image-manga-translator/pcphipgeglfflbhmhdgdkfffkoiapoeb))의 **BYOK Gemini API + 블러·텍스트 오버레이 기능은 100% 유지**하면서, API 키나 고사양 GPU 없이도 완전 무료·오프라인으로 사용할 수 있는 **로컬 경량 OCR(Companion) 서버 연동 기능**을 추가하기 위한 설계 문서입니다.

---

## 1. 프로젝트 목표 및 핵심 컨셉

### 한 줄 요약
**"확장 프로그램의 화면 표시(블러 + 텍스트 오버레이)는 그대로 두고, 엔진 계층만 듀얼/모듈화하여 '클라우드 통번역(Gemini)'과 '로컬 경량 OCR + 선택형 번역기'를 모두 지원한다."**

### 해결하려는 사용자 문제
1. **완전 무료·무제한 사용:** API 키 발급이나 무료 티어 한도(RPM/일일 제한)·요금 부담 제거
2. **이미지 검열 차단 완화:** 유혈·액션·노출 컷 등에서 발생하는 클라우드 비전 안전필터 차단 우회
3. **낮은 진입장벽(노글카 지원):** 로컬 서버를 초경량 OCR 전용으로 두고, 기본 번역을 브라우저 내장 온디바이스 `Chrome Translator API`에 맡겨 외장 GPU 없는 PC에서도 동작
4. **기존 유저 무영향:** 기존 Gemini BYOK 방식 및 권한 구조를 유지해 업데이트 시 이탈·비활성화 방지

---

## 2. 전체 아키텍처

```mermaid
flowchart LR
    IMG["웹페이지 이미지"] --> EXT["크롬 확장 프로그램"]

    EXT -->|"기존 모드 (유지)"| GEMINI_V["Gemini Vision API (OCR + 번역)"]
    EXT -->|"신규 로컬 모드 (Background fetch)"| OCR_SRV["로컬 경량 OCR 서버 (127.0.0.1)"]

    OCR_SRV -->|"box_2d + 원문 텍스트"| TR_ROUTER["확프 번역 엔진 선택"]

    TR_ROUTER -->|"기본 (무료/오프라인/노글카)"| CHROME_TR["Chrome 내장 Translator API"]
    TR_ROUTER -->|"하이브리드 (기존 키/저비용)"| GEMINI_T["Gemini API (텍스트 전용)"]
    TR_ROUTER -->|"고급 (로컬 LLM)"| OAI_LOCAL["OpenAI 호환 API (Ollama / LM Studio)"]

    GEMINI_V --> OVERLAY["기존 블러 + 번역 텍스트 오버레이"]
    CHROME_TR --> OVERLAY
    GEMINI_T --> OVERLAY
    OAI_LOCAL --> OVERLAY
```

### 모드별 포지셔닝 비교

| 모드 | OCR 처리 | 번역 처리 | 필요 조건 | 장점 / 타겟 유저 |
| :--- | :--- | :--- | :--- | :--- |
| **기존: Gemini 통번역** | Gemini API | Gemini API | API 키 | 설치 불필요, 최고 문맥 번역 품질 (기존 유저 유지) |
| **신규 ①: 완전 무료 오프라인** | 로컬 OCR 서버 | Chrome 내장 `Translator API` | 로컬 서버 실행 | **API 키 X, 글카 X, 완전 무료·오프라인** (기본 로컬 모드) |
| **신규 ②: 하이브리드 (추천)** | 로컬 OCR 서버 | Gemini API (텍스트 전용) | 로컬 서버 + API 키 | 이미지 미전송으로 **비용 대폭 절감 + 이미지 검열 회피** + 자연스러운 번역 |
| **신규 ③: 로컬 LLM 연동** | 로컬 OCR 서버 | OpenAI 호환 로컬 API | 로컬 서버 + Ollama 등 | 완전 오프라인 + 문맥/구어체 고품질 번역 (GPU 보유 유저) |

---

## 3. 확장 프로그램 ↔ 로컬 서버 API 명세

기존 확장 프로그램의 블러·텍스트 렌더링 로직을 수정하지 않기 위해, 로컬 서버는 **Gemini와 동일한 0~1000 정규화 좌표(`box_2d`)**를 반환합니다.

* **기본 주소:** `http://127.0.0.1:18420` (포트는 설정에서 변경 가능)
* **통신 주체:** 반드시 확장 프로그램의 **Background Service Worker**에서 호출

### 3.1 서버 상태 확인 — `GET /health`
확장 프로그램이 로컬 서버 실행 여부와 준비 상태를 자동 감지(`🟢 연결됨` 표시)하는 데 사용합니다.

```json
// 200 OK
{
  "status": "ok",
  "version": "0.1.0",
  "device": "directml",
  "models_ready": true,
  "supported_langs": ["ja", "en", "zh", "ko"]
}
```

### 3.2 이미지 OCR 요청 — `POST /ocr`
이미지를 받아 말풍선/텍스트 영역 좌표, 원문 텍스트, 그리고 **배경 동화 렌더링용 메타데이터(선택)**를 반환합니다.

```json
// Request
{
  "image_base64": "data:image/webp;base64,...",
  "source_lang": "ja",
  "merge_boxes": true,
  "include_bg_info": true,
  "include_bg_patch": true
}
```

```json
// Response (200 OK)
{
  "blocks": [
    {
      "box_2d": [120, 340, 280, 490],
      "text": "お前、誰だ！？",
      "confidence": 0.96,
      "orientation": "vertical",
      "bg_type": "complex",
      "bg_color": "#2a3b4c",
      "text_color": "#ffffff",
      "bg_patch_base64": "data:image/webp;base64,..."
    }
  ],
  "elapsed_ms": 420
}
```

> [!TIP]
> - `box_2d`는 `[ymin, xmin, ymax, xmax]` 순의 `0~1000` 정규화 정수 좌표로 통일해 기존 Gemini 파서·렌더러와 호환됩니다.
> - `bg_type`이 `"solid"`(단색·컬러 말풍선)인 경우 `bg_patch_base64`는 생략하고 `bg_color` / `text_color`만 반환해 페이로드를 최소화합니다.

---

## 4. 로컬 경량 OCR 서버 설계 (별도 GitHub 리포지토리)

### 4.1 기술 스택 (경량화 & 접근성 최우선)
PyTorch + CUDA를 통째로 묶으면 실행 파일이 2~4GB에 달해 GitHub Releases 단일 파일 제한(2GB)과 유저 다운로드 부담이 생깁니다. **ONNX Runtime** 기반으로 경량화합니다.

* **런타임 / API:** Python 3.12 + `FastAPI` + `uvicorn`
* **추론 엔진:** `onnxruntime` (Windows: `onnxruntime-directml`로 NVIDIA·AMD·Intel GPU 자동 가속 및 CPU 폴백 / macOS: CoreML 또는 CPU)
* **이미지 처리:** `Pillow`, `numpy`, `opencv-python-headless` (경량 비-AI 배경 보간 `cv2.inpaint` 포함)
* **사용자 UI:** 시스템 트레이 아이콘 (`pystray`) — 실행/종료, 포트 표시, 모델 다운로드 상태 알림
* **모델 배포 방식:** 실행 파일 본체(수십~150MB 목표)에는 AI 가중치를 미포함하고, **최초 실행 시 Hugging Face에서 필요한 ONNX 모델만 자동 다운로드**

### 4.2 언어별 OCR 모델 구성 및 라이선스 확정 (**Apache 2.0**)

* **리포지토리:** `ai-manga-local-ocr` (Public)
* **라이선스:** **Apache License 2.0**

| 역할 | 채택 모델 (ONNX) | 라이선스 | 비고 |
| :--- | :--- | :--- | :--- |
| **텍스트 탐지** | `PaddleOCR det` (PP-OCRv4/v5 ONNX) | **Apache 2.0** | 경량·범용. 만화 말풍선용 인접 박스 병합 후처리(`merger.py`) 적용 |
| **텍스트 인식 (일본어)** | `manga-ocr` (ONNX) | **Apache 2.0** | 일본 만화 세로쓰기·후리가나·특수폰트 인식률 최고 |
| **텍스트 인식 (영·중·한 등)** | `PaddleOCR rec` (ONNX) | **Apache 2.0** | `source_lang`이 `ja`가 아닐 때 자동 분기 |

> [!IMPORTANT]
> **라이선스 & 후원(Buy Me a Coffee 등) 체크포인트:**
> - **Apache 2.0 조합은 상업적 이용 및 자발적 후원 링크(Buy Me a Coffee, GitHub Sponsors 등) 부착에 문제가 없습니다.**
> - 의무 사항: 리포지토리와 앱 정보창에 `LICENSE` 및 `THIRD_PARTY_LICENSES.md`를 포함해 사용 라이브러리(`PaddleOCR`, `manga-ocr`, `ONNX Runtime`, `FastAPI` 등)의 저작권·라이선스를 고지하세요.
> - 모델 가중치 확인: Hugging Face 등에서 서드파티가 변환한 ONNX 가중치를 자동 다운로드할 때 `CC-BY-NC`(비상업) 라이선스가 붙어 있지 않은지 모델 카드를 반드시 확인하세요.
> - **헤비유저용 로컬 번역 모델(Ollama/LM Studio):** 약관 동의가 필요한(Gated) 모델은 자동 다운로드하지 않고, 공식 페이지 링크만 안내해 사용자가 직접 받아 연결하도록 분리합니다.

### 4.3 추천 리포지토리 구조 (Companion Server)

```text
ai-manga-local-ocr/
├── app/
│   ├── main.py                  # FastAPI 엔트리포인트 (/health, /ocr)
│   ├── config.py                # 포트, 모델 저장 경로, 디바이스 자동 감지
│   ├── model_manager.py         # 최초 실행 시 Hugging Face ONNX 모델 자동 다운로드
│   ├── ocr/
│   │   ├── detector.py          # PaddleOCR 텍스트 위치 탐지 (ONNX)
│   │   ├── merger.py            # 줄/단어 박스를 말풍선 단위로 병합하는 후처리
│   │   ├── recognizer_ja.py     # manga-ocr (ONNX)
│   │   ├── recognizer_ml.py     # PaddleOCR 다국어 인식 (ONNX)
│   │   └── bg_blender.py        # 테두리 배경 판별 + 경량 비-AI 배경 패치 생성 (OpenCV)
│   └── tray.py                  # 시스템 트레이 아이콘 및 상태 표시
├── docs/
│   └── PLAN.md                  # 전체 기획서 및 API 명세
├── .github/
│   └── workflows/
│       └── release.yml          # 태그 푸시 시 Windows/macOS 실행 파일 자동 빌드 & 릴리즈
├── pyproject.toml
├── LICENSE                      # Apache License 2.0
├── THIRD_PARTY_LICENSES.md      # 오픈소스 모델·라이브러리 저작권 고지
└── README.md                    # 설치 가이드 & SmartScreen 해제 안내 포함
```

---

## 5. 크롬 확장 프로그램 수정 설계

### 5.1 권한 & 네트워크 보안 (기존 유저 보호 핵심)
1. **`optional_host_permissions` 사용:**
   * `manifest.json`의 기존 `host_permissions`에 `localhost`를 직접 추가하면, 업데이트 시 기존 유저에게 *"새 권한 요청"* 경고가 뜨며 확프가 자동 비활성화됩니다.
   * 대신 `optional_host_permissions`에 `["http://127.0.0.1/*", "http://localhost/*"]`를 선언하고, **유저가 설정에서 '로컬 OCR 모드'를 켤 때만 `chrome.permissions.request()`**를 호출합니다.
2. **Background Service Worker 경유:**
   * HTTPS 웹페이지(Content Script)에서 `http://127.0.0.1` 직접 호출 시 Mixed Content / Private Network Access에 차단됩니다.
   * 반드시 `Content Script → chrome.runtime.sendMessage → Background → fetch('http://127.0.0.1:18420/ocr')` 흐름을 사용합니다.

### 5.2 Chrome 내장 `Translator API` 연동 포인트
* **API 접근:** 구형 `window.ai.translator`가 아닌 표준 전역 **`self.Translator`** 사용
* **가용성 체크:** `await Translator.availability({ sourceLanguage, targetLanguage })`로 `available` / `downloadable` / `downloading` / `unavailable` 분기 처리
* **사용자 제스처(User Gesture):** 최초 언어 팩 다운로드가 필요한 경우(`downloadable`), 반드시 유저의 클릭 이벤트 내에서 `Translator.create()`를 호출하고 `monitor`의 `downloadprogress` 이벤트로 진행률을 표시
* **폴백:** 구버전 브라우저나 미지원 언어 쌍에서 `unavailable` 반환 시 안내 메시지 표시 및 다른 번역기(Gemini 텍스트 / 로컬 LLM) 선택 유도

### 5.3 크롬 웹스토어 심사 준수 UX
* 확프 내부에서 `.exe` 실행 파일을 직접 내려받도록 유도하지 않습니다.
* 설정창의 로컬 서버 미연결 상태에서 **[로컬 서버 설치 가이드 (GitHub)]** 버튼을 통해 GitHub Releases 페이지를 새 탭으로 열어 사용자가 직접 설치하도록 안내합니다.

### 5.4 배경 동화 렌더링(Adaptive Background Blend) & 2-레이어 분리
기존 단순 블러(`backdrop-filter: blur`)는 유색·그림 배경에서 원본 검은 글자가 섞여 탁한 회색 얼룩이 생기고 사각형 경계가 튀는 단점이 있습니다. 무거운 AI 인페인팅 없이 **1~5ms 초경량 처리 + 레이어 분리**로 자연스러운 시각 품질을 구현합니다.

#### ① 배경 유형 자동 판별 (박스 외곽 2~4px 색상 분산 측정)
* **`solid` (단색·컬러 말풍선 — 약 80%):**
  * 블러 대신 테두리 대표 배경색(`bg_color`)으로 채우고 가장자리를 투명 페더링(Feather Mask) 처리
  * 배경 밝기(Luminance)에 따라 번역 텍스트 색(`text_color`)을 흑/백 자동 반전
* **`complex` (일러스트·그라데이션·패턴 위 텍스트 — 약 20%):**
  * **방식 A — 테두리 4변 도트/그라데이션 보간 (확프 `<canvas>` 단독, 기존 Gemini 모드에도 적용 가능):** 박스 내부 글자 픽셀을 무시하고 상·하·좌·우 바깥 픽셀만 샘플링해 저해상도 도트 그리드/그라데이션으로 내부를 채운 뒤 약한 블러 + 가장자리 페더링 적용
  * **방식 B — 초경량 비-AI 인페인팅 (로컬 서버 `bg_blender.py`):** OpenCV 내장 `cv2.inpaint(..., cv2.INPAINT_TELEA)`로 글자 픽셀 마스크만 주변 배경으로 메운 뒤(말풍선당 1~5ms, 추가 AI 모델 0MB) 약한 블러/도트 톤을 입혀 `bg_patch_base64`로 반환

#### ② 원본 vs 번역 텍스트 크기 차이 해결 — 2-레이어 분리
* **레이어 1 (지우개 레이어):** 원본 텍스트 좌표(`box_2d`)에만 딱 맞춰 배경 동화 패치를 렌더링해 주변 그림 훼손을 최소화
* **레이어 2 (번역 텍스트 레이어):** 지우개 박스 크기에 묶이지 않고 번역 길이에 맞춰 유연하게 배치하며, 배경과 대비되는 얇은 글자 외곽선(`text-stroke` / 그림자)을 적용해 원본 박스 밖으로 살짝 넘쳐도 자연스럽고 또렷하게 가독성 유지

---

## 6. 단계별 개발 로드맵 (바이브코딩 실행 순서)

### Phase 1: 로컬 OCR 서버 MVP (핵심 동작 검증)
- [x] 새 GitHub 리포지토리(`CR7-siuuu/ai-manga-local-ocr`, Public, Apache 2.0) 생성 및 기획서·라이선스 초기 세팅
- [ ] 기본 `FastAPI` + `uvicorn` 스캐폴딩 (`GET /health`, `POST /ocr`)
- [ ] `PaddleOCR` ONNX 탐지 + `manga-ocr` ONNX 인식 연결
- [ ] 테스트 만화 이미지 1장을 넣어 `box_2d`(0~1000) JSON 출력 및 말풍선 병합 품질 검증
- [ ] `bg_blender.py` 추가 (`bg_type` / `bg_color` / `text_color` 판별 및 `complex` 배경 OpenCV 경량 보간 패치)

### Phase 2: 확장 프로그램 로컬 OCR + Chrome 내장 번역 + 배경 동화 렌더링 연동
- [ ] 확프 번역 레이어를 Provider 구조로 리팩토링 (기존 Gemini 로직 무손실 분리)
- [ ] `optional_host_permissions` 추가 및 로컬 모드 토글 시 동적 권한 요청 구현
- [ ] Background에서 `/health` 연결 상태 감지 및 `/ocr` 호출 연결
- [ ] 추출된 원문 배열을 `self.Translator`로 번역해 오버레이 출력
- [ ] **배경 동화 렌더링 + 지우개/텍스트 2-레이어 분리** 적용 (기존 Gemini 모드에도 4변 도트/그라데이션 보간 옵션 제공)

### Phase 3: 번역 엔진 옵션 확장
- [ ] **하이브리드 모드 추가:** 로컬 OCR 원문 배열을 한 번에 묶어 기존 Gemini API(텍스트 전용)로 문맥 번역
- [ ] **고급 설정 추가:** OpenAI 호환 엔드포인트(`Base URL`, `Model Name`) 입력 시 `Ollama` / `LM Studio`로 텍스트 번역 지원

### Phase 4: 일반 유저 배포 & 자동화
- [ ] 서버 최초 실행 시 ONNX 모델 자동 다운로드 + 진행률 UI/트레이 아이콘 추가
- [ ] `GitHub Actions`로 Windows(`.exe`/`.zip`)·macOS 릴리즈 자동 빌드 파이프라인 구축
- [ ] `README.md`에 1분 설치 가이드 및 Windows SmartScreen 해제 스크린샷 추가
- [ ] 크롬 웹스토어 업데이트 배포 (스토어 설명에 '로컬 무료 오프라인 모드' 및 '배경 동화 렌더링' 반영)

---

## 7. 주요 리스크 및 대응 방안

| 리스크 | 대응 전략 |
| :--- | :--- |
| **Windows SmartScreen 경고** (미서명 `.exe`) | 오픈소스 공개 + GitHub Actions 투명 자동 빌드 + README에 경고 해제 방법 안내 |
| **말풍선 텍스트가 줄 단위로 쪼개짐** | `merger.py`에서 근접 텍스트 박스(세로/가로 방향 고려)를 말풍선 단위로 병합한 뒤 OCR·번역 수행 |
| **유색/복잡 배경에서 블러가 떠 보임** | `bg_blender.py`(OpenCV 경량 보간) + 4변 도트 보간 + 가장자리 페더링 + 지우개/텍스트 2-레이어 분리로 해결 |
| **긴 웹툰 통이미지 OCR 누락/저하** | 확프 또는 서버 측에서 세로로 긴 이미지를 일정 높이(예: 1200~1600px) 단위로 슬라이싱해 처리 후 좌표 합산 |
| **Chrome 내장 번역기 미지원 브라우저** | `Translator.availability()` 체크 후 미지원 시 Gemini 텍스트 모드 또는 로컬 LLM 모드로 안내 |
