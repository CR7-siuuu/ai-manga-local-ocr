# AI Image & Manga Translator — 로컬 OCR 모드 기획서 (확정안)

> [!NOTE]
> 본 기획서는 기존 크롬 확장 프로그램([AI Image & Manga Translator](https://chromewebstore.google.com/detail/ai-image-manga-translator/pcphipgeglfflbhmhdgdkfffkoiapoeb), v3.2.0)의 **BYOK Gemini API + 블러·텍스트 오버레이·편집·캡처 시스템을 100% 무변경 유지**하면서, 완전 무료·오프라인으로 사용할 수 있는 **로컬 경량 OCR(Companion) 서버 연동**과 **배경 동화 렌더링**을 로컬 모드 분기에 격리 추가하기 위한 최종 설계 문서입니다.
>
> **확정된 핵심 설계 원칙:**
> 1. **기존 Gemini 시스템 완전 격리(Zero-Regression):** 로컬 OCR, 배경 동화 렌더링, 2-레이어 분리, 전처리 스킵, 무지연 큐 등 모든 신규 기능은 **로컬 OCR 모드 경로에만 우선 적용**합니다. 기존 Gemini 모드의 파이프라인·블러·렌더링 로직은 건드리지 않으며, 로컬 모드 검증이 끝난 뒤에만 선택적으로 역이식합니다.
> 2. **웹툰 긴 이미지 슬라이싱은 로컬 서버(`slicer.py`) 전담:** 확장 프로그램은 로컬 모드에서 강제 축소(`MAX=1200`)와 대비/샤프닝 전처리를 생략해 원본 해상도 이미지를 전송하고, 슬라이싱·중복 제거·좌표 병합은 로컬 서버가 일괄 처리합니다.
> 3. **언어 선택 정책:** 로컬 모드 UI에서는 원본 언어(`ja` / `en` / `zh-CN` 등) 명시 선택을 기본 유도하되, 서버는 `source_lang: "auto"` 요청도 휴리스틱 자동 분기로 안전하게 처리합니다.

---

## 1. 프로젝트 목표 및 핵심 컨셉

### 한 줄 요약
**"확장 프로그램의 화면 표시(오버레이·편집·캡처)는 그대로 유지·고도화하고, 엔진 계층만 Provider 구조로 모듈화하여 '클라우드 통번역(Gemini)'과 '로컬 경량 OCR + 선택형 번역기'를 모두 지원한다."**

### 해결하려는 사용자 문제
1. **완전 무료·무제한 사용:** API 키 발급이나 무료 티어 한도(RPM/일일 제한)·요금 부담 제거
2. **이미지 검열 차단 완화:** 유혈·액션·노출 컷 등에서 발생하는 클라우드 비전 안전필터 차단 우회 *(현재 `background.js`의 6개 모델 폴백으로도 막히는 케이스 해결)*
3. **낮은 진입장벽(노글카 지원):** 로컬 서버를 초경량 ONNX OCR 전용으로 두고, 기본 번역을 브라우저 내장 온디바이스 `Chrome Translator API`에 맡겨 외장 GPU 없는 PC에서도 동작
4. **시각 품질 개선:** 유색·일러스트 배경에서 기존 단순 블러가 떠 보이는 문제를 경량 배경 동화 렌더링 + 2-레이어 분리로 해결
5. **기존 유저 무영향:** 기존 Gemini BYOK 방식 및 권한 구조를 유지해 업데이트 시 이탈·자동 비활성화 방지

---

## 2. 전체 아키텍처

```mermaid
flowchart LR
    IMG["웹페이지 이미지 / 캡처"] --> PREP["전처리 분기 (모드별 리사이즈·슬라이싱)"]
    PREP --> BG["Background Service Worker (Provider Router)"]

    BG -->|"기존 모드 (유지)"| GEMINI_V["Gemini Vision API (OCR + 번역)"]
    BG -->|"신규 로컬 모드 (127.0.0.1)"| OCR_SRV["로컬 경량 OCR 서버 (FastAPI + ONNX)"]

    OCR_SRV -->|"box_2d + 원문 + 배경 메타데이터"| TR_ROUTER["확장 프로그램 번역 라우터"]

    TR_ROUTER -->|"기본 (무료/오프라인/노글카)"| OFFSCREEN["Offscreen Document (Chrome Translator API)"]
    TR_ROUTER -->|"하이브리드 (추천/저비용/문맥)"| GEMINI_T["Gemini API (텍스트 전용 일괄 번역)"]
    TR_ROUTER -->|"고급 (로컬 LLM)"| OAI_LOCAL["OpenAI 호환 API (Ollama / LM Studio)"]

    GEMINI_V --> ADAPTER["공통 Dialogue 어댑터"]
    OFFSCREEN --> ADAPTER
    GEMINI_T --> ADAPTER
    OAI_LOCAL --> ADAPTER

    ADAPTER --> OVERLAY["2-레이어 배경 동화 오버레이 + 편집·저장"]
```

### 모드별 포지셔닝 비교

| 모드 | OCR 처리 | 번역 처리 | 필요 조건 | 장점 / 타겟 유저 |
| :--- | :--- | :--- | :--- | :--- |
| **기존: Gemini 통번역** | Gemini API | Gemini API | API 키 | 설치 불필요, 최고 문맥 번역 품질 (기존 유저 기본값 유지) |
| **신규 ①: 완전 무료 오프라인** | 로컬 OCR 서버 | Chrome 내장 `Translator API` | 로컬 서버 실행 | **API 키 X, 글카 X, 완전 무료·오프라인·즉각 응답** (기본 로컬 모드) |
| **신규 ②: 하이브리드 (추천)** | 로컬 OCR 서버 | Gemini API (텍스트 전용 일괄) | 로컬 서버 + API 키 | 이미지 미전송으로 **비용 대폭 절감 + 이미지 검열 회피 + 페이지 문맥 유지** |
| **신규 ③: 로컬 LLM 연동** | 로컬 OCR 서버 | OpenAI 호환 로컬 API | 로컬 서버 + Ollama 등 | 완전 오프라인 + 문맥/구어체 고품질 번역 (GPU 보유 유저) |

---

## 3. 확장 프로그램 ↔ 로컬 서버 API 명세

기존 확장 프로그램의 렌더러(`content.js`)와 호환되도록 로컬 서버는 **Gemini와 동일한 `0~1000` 정규화 좌표(`box_2d`)**를 반환하며, 확장 프로그램의 Provider 어댑터에서 내부 공통 스키마(`dialogues[]`)로 변환합니다.

* **기본 주소:** `http://127.0.0.1:18420` (포트는 설정에서 변경 가능, 반드시 루프백 `127.0.0.1` 바인딩)
* **통신 주체:** 반드시 확장 프로그램의 **Background Service Worker**에서 호출
* **로컬 서버 보안 (v2 추가):**
  * FastAPI CORS 허용 Origin을 `chrome-extension://<공식확장ID>`(개발 시 사용자 설정 허용 목록 포함)로 제한
  * 요청 시 커스텀 헤더(`X-MT-Client: ai-manga-translator`) 또는 선택적 로컬 세션 토큰을 검증해, 일반 악성 웹페이지 스크립트가 유저의 `127.0.0.1:18420` 서버를 무단 호출(CSRF/SSRF)하는 것을 차단

### 3.1 서버 상태 확인 — `GET /health`
확장 프로그램이 로컬 서버 실행 여부, 준비 상태, 활성 추론 백엔드를 자동 감지(`🟢 연결됨` 표시)하는 데 사용합니다.

```json
// 200 OK
{
  "status": "ok",
  "version": "0.1.0",
  "device": "cpu",
  "available_providers": ["directml", "cpu"],
  "engines": {
    "detector": "paddleocr-det-v4",
    "ja": "manga-ocr-onnx",
    "multilingual": "paddleocr-rec-v4"
  },
  "models_ready": true,
  "download_progress": 1.0,
  "supported_langs": ["auto", "ja", "en", "zh-CN", "zh-TW", "ko"]
}
```

### 3.2 이미지 OCR 요청 — `POST /ocr`
이미지를 받아 말풍선/텍스트 영역 좌표, 원문 텍스트, 감지된 언어, 그리고 **배경 동화 렌더링용 메타데이터(선택)**를 반환합니다.

```json
// Request
{
  "image_base64": "data:image/webp;base64,...",
  "source_lang": "ja",
  "reading_direction": "auto",
  "merge_boxes": true,
  "skip_sfx": true,
  "include_bg_info": true,
  "include_bg_patch": true
}
```

```json
// Response (200 OK)
{
  "blocks": [
    {
      "id": 0,
      "box_2d": [120, 340, 280, 490],
      "text": "お前、誰だ！？",
      "detected_lang": "ja",
      "confidence": 0.96,
      "orientation": "vertical",
      "reading_order": 0,
      "is_sfx_candidate": false,
      "bg_type": "complex",
      "bg_color": "#2a3b4c",
      "text_color": "#ffffff",
      "bg_patch_base64": "data:image/webp;base64,..."
    }
  ],
  "elapsed_ms": 420
}
```

### 3.3 확장 프로그램 내부 공통 스키마 매핑 (Provider Adapter)
기존 `content.js`의 파서·렌더러와의 하위 호환을 위해 모든 Provider(Gemini Vision / Local OCR + Translator)는 아래 공통 `DialogueItem` 형식으로 정규화해 반환합니다.

| 로컬 서버 필드 (`blocks[]`) | 기존/공통 확프 필드 (`dialogues[]`) | 비고 |
| :--- | :--- | :--- |
| `box_2d` `[ymin, xmin, ymax, xmax]` | `box` `[ymin, xmin, ymax, xmax]` | `0~1000` 정규화 정수 좌표 통일 |
| `text` | `original` | 원문 텍스트 |
| *(번역 라우터 결과)* | `translated` | 번역된 텍스트 |
| `orientation` | `origVertical` (`boolean`) | `"vertical"` → `true` (비율 추정보다 우선) |
| `bg_type` / `bg_color` / `text_color` | `bgMeta` | 세션 캐시 저장 가능 (경량 메타데이터) |
| `bg_patch_base64` | `bgPatch` *(메모리 전용)* | **세션 스토리지 미저장** (10MB 용량 보호) |

> [!TIP]
> - `bg_type`이 `"solid"`(단색·컬러 말풍선)인 경우 `bg_patch_base64`는 생략하고 `bg_color` / `text_color`만 반환해 페이로드를 최소화합니다.
> - 하이브리드/로컬 LLM 모드에서는 `reading_order`(일본 만화는 우→좌·상→하, 웹툰/서양 만화는 좌→우·상→하) 순으로 정렬된 `blocks` 배열을 **페이지 단위로 한 번에 묶어 JSON 번역**을 요청해 문맥 품질을 극대화합니다.

---

## 4. 로컬 경량 OCR 서버 설계 (별도 GitHub 리포지토리)

### 4.1 기술 스택 (경량화 & 접근성 최우선)
PyTorch + CUDA 번들(2~4GB) 대신 **ONNX Runtime** 기반으로 경량화합니다.

* **런타임 / API:** Python 3.12 + `FastAPI` + `uvicorn`
* **추론 엔진:** `onnxruntime` (Windows: `onnxruntime-directml` 옵션 지원 / macOS: CoreML 또는 CPU)
* **DirectML 폴백 정책 (v2 보완):**
  * `onnxruntime-directml`은 GPU·드라이버 조합에 따라 Transformer 자기회귀 디코더(`manga-ocr` ONNX)에서 오히려 CPU보다 느리거나 연산자 오류가 발생할 수 있습니다.
  * 따라서 `config.py`에서 추론 백엔드를 **`auto` / `cpu` / `directml`**로 선택 가능하게 두고, **세션별(Detector vs Recognizer) 독립 폴백**을 지원합니다.
  * `manga-ocr`는 INT8 양자화 ONNX + CPU 실행 성능을 기준선으로 삼아 실측 벤치마크 후 `auto` 기본값을 확정합니다.
* **이미지 처리:** `Pillow`, `numpy`, `opencv-python-headless` (`cv2.inpaint` 경량 비-AI 배경 보간 포함)
* **사용자 UI:** 시스템 트레이 아이콘 (`pystray`) — 실행/종료, 포트·디바이스 표시, 모델 다운로드 상태 알림
* **모델 배포 방식:** 실행 파일 본체(수십~150MB 목표)에는 AI 가중치를 미포함하고, **최초 실행 시 Hugging Face에서 검증된 ONNX 모델만 자동 다운로드**

### 4.2 언어별 OCR 모델 구성 및 라이선스 확정 (**Apache 2.0**)

* **리포지토리:** `CR7-siuuu/ai-manga-local-ocr` (Public)
* **라이선스:** **Apache License 2.0**

| 역할 | 채택 모델 (ONNX) | 라이선스 | 비고 |
| :--- | :--- | :--- | :--- |
| **텍스트 탐지** | `PaddleOCR det` (PP-OCRv4/v5 ONNX) | **Apache 2.0** | 경량·범용. 만화 말풍선 병합 후처리(`merger.py`) 필수 결합 |
| **텍스트 인식 (일본어)** | `manga-ocr` (ONNX / INT8 검토) | **Apache 2.0** | 일본 만화 세로쓰기·후리가나·특수폰트 인식률 최고 |
| **텍스트 인식 (영·중·한 등)** | `PaddleOCR rec` (ONNX) | **Apache 2.0** | `source_lang`이 `ja`가 아닐 때 자동 분기 |

> [!IMPORTANT]
> **라이선스 & 후원 체크포인트:**
> - **Apache 2.0 조합은 상업적 이용 및 자발적 후원 링크(Buy Me a Coffee, GitHub Sponsors 등) 부착에 문제가 없습니다.**
> - 추후 텍스트 탐지기를 교체·추가할 경우에도 **AGPL-3.0 계열(예: Ultralytics YOLO)은 배제**하고 Apache 2.0 / MIT 라이선스 모델만 채택합니다.
> - 리포지토리와 앱 정보창에 `LICENSE` 및 `THIRD_PARTY_LICENSES.md`를 포함하고, 서드파티 변환 ONNX 가중치의 `CC-BY-NC` 부착 여부를 반드시 사전 확인합니다.
> - **로컬 번역 LLM(Ollama/LM Studio):** 약관 동의가 필요한(Gated) 모델은 자동 다운로드하지 않고 공식 안내 링크만 제공합니다.

### 4.3 만화 특화 OCR 파이프라인 보강 (`source_lang: auto` · `merger.py` · `skip_sfx`)
로컬 OCR의 체감 품질은 모델 자체보다 **탐지 박스 병합과 언어 라우팅**에서 크게 갈립니다.

1. **말풍선 병합 (`merger.py`):**
   * `PaddleOCR det`은 만화 세로쓰기와 후리가나(루비)를 줄 단위로 잘게 쪼개는 경향이 있으므로, **방향별 인접 거리 병합(세로쓰기: 가로 인접·세로 겹침 / 가로쓰기: 세로 인접·가로 겹침)**을 적용합니다.
   * 흰색/단색 말풍선 영역(Connected Component) 경계를 보조 제약으로 활용해 서로 다른 말풍선이 합쳐지는 오류를 방지합니다.
   * 병합된 블록에 대해 **읽기 순서(`reading_order`)**를 부여합니다(`ja`·세로쓰기 우세 시 우→좌·상→하, 그 외 좌→우·상→하).
2. **`source_lang: "auto"` 처리 정책 (v2 추가):**
   * 기존 확장 프로그램의 기본 원본 언어가 `'auto'`이므로, 로컬 모드에서 `auto` 요청이 들어왔을 때의 명확한 분기가 필요합니다.
   * **휴리스틱 분기:** 블록의 세로 비율이 높거나(`h/w >= 1.3`) 페이지 내 세로 블록 비중이 높으면 `manga-ocr`를 우선 실행하고, 가로 블록은 `PaddleOCR rec` 실행 후 유니코드 문자셋(히라가나·가타카나 검출 시 `manga-ocr` 재인식, 한글→`ko`, 라틴→`en`, 한자 단독→`zh`)으로 `detected_lang`을 확정합니다.
   * 팝업 UI에서도 로컬 모드 사용 시에는 **원본 언어를 명시 선택(`ja` / `en` / `zh` 등)하도록 권장 안내**해 불필요한 이중 추론을 줄입니다.
3. **효과음 필터링 (`skip_sfx`, v2 추가):**
   * 로컬 OCR은 배경 효과음(SFX)도 함께 검출합니다. `skip_sfx: true`일 때 **1차 휴리스틱**(복잡 배경 + 1~3자 의성어 패턴 + 극단적 크기/회전 + 저신뢰도)으로 `is_sfx_candidate`를 표시해 필터링하고, **하이브리드/로컬 LLM 모드에서는 번역 프롬프트에서 SFX 항목을 최종 제외**합니다.

### 4.4 리포지토리 구조 (Companion Server)

```text
ai-manga-local-ocr/
├── app/
│   ├── main.py                  # FastAPI 엔트리포인트 (/health, /ocr, Origin 보안)
│   ├── config.py                # 포트, 모델 경로, Provider(auto/cpu/directml) 설정
│   ├── model_manager.py         # 최초 실행 시 Hugging Face ONNX 모델 자동 다운로드·검증
│   ├── ocr/
│   │   ├── detector.py          # PaddleOCR 텍스트 위치 탐지 (ONNX)
│   │   ├── merger.py            # 말풍선 병합 + 세로/가로 분류 + 읽기 순서 + SFX 휴리스틱
│   │   ├── recognizer_ja.py     # manga-ocr (ONNX)
│   │   ├── recognizer_ml.py     # PaddleOCR 다국어 인식 (ONNX)
│   │   ├── slicer.py            # 세로 긴 웹툰 이미지 자동 슬라이싱 및 좌표 병합
│   │   └── bg_blender.py        # 테두리 배경 판별 + 경량 비-AI 배경 패치 생성 (OpenCV)
│   └── tray.py                  # 시스템 트레이 아이콘 및 상태 표시
├── benchmarks/
│   ├── generate_samples.py      # 직접 그린 골든 페이지 6장과 정답 생성
│   └── eval_samples.py          # 샘플 5~10장 기준 CPU vs DirectML 속도·정확도 벤치마크
├── packaging/
│   ├── build.py                 # PyInstaller onedir, 라이선스, ZIP과 SHA-256
│   ├── generate_icon.py         # Windows ICO와 macOS ICNS 생성
│   └── smoke_test_frozen.py     # 압축 해제 후 무모델 기동 또는 실제 OCR 검사
├── docs/
│   └── PLAN.md                  # 전체 기획서 및 API 명세
├── .github/
│   └── workflows/
│       └── release.yml          # 태그 푸시 시 Windows/macOS 실행 파일 자동 빌드 & 릴리즈
├── pyproject.toml
├── LICENSE                      # Apache License 2.0
├── THIRD_PARTY_LICENSES.md      # 오픈소스 모델·라이브러리 저작권 고지
└── README.md                    # 1분 설치 가이드 & SmartScreen 해제 안내 포함
```

---

## 5. 크롬 확장 프로그램 수정 설계

### 5.1 권한 & 네트워크 보안 (기존 유저 보호 핵심)
1. **`optional_host_permissions` 유지·활용:**
   * 현재 `manifest.json`에는 이미 `"optional_host_permissions": ["<all_urls>"]`가 선언되어 있습니다. 기존 `host_permissions`는 절대 추가하지 않으며, 로컬 OCR 모드 활성화 시 `chrome.permissions.request({ origins: ["http://127.0.0.1/*", "http://localhost/*"] })`만 동적으로 요청합니다. *(기존 자동 활성화 체크는 `<all_urls>` 기준이므로 충돌하지 않으며, 추후 LAN 내 Ollama 서버 주소도 동일 패턴으로 동적 요청 가능)*
2. **`offscreen` 권한 추가 (v2 추가):**
   * `manifest.json`의 `permissions`에 `"offscreen"`을 추가합니다. `"offscreen"`은 설치/업데이트 경고가 없는 내부 API 권한이므로 **기존 유저 자동 비활성화가 발생하지 않습니다.**
3. **Background Service Worker 경유:**
   * HTTPS 웹페이지(Content Script)에서 `http://127.0.0.1` 직접 호출 시 Mixed Content / Private Network Access에 차단되므로, 모든 로컬 서버 및 번역 API 통신은 `Content Script → Background Service Worker` 흐름을 유지합니다.

### 5.2 Chrome 내장 `Translator API` 연동 설계 (v2 핵심 보완)

> [!WARNING]
> **Service Worker 및 User Gesture 제약 대응:**
> 1. Chrome 내장 `self.Translator`는 **Background Service Worker에서 사용할 수 없고(Window 컨텍스트 전용)**, `http://` 비보안 페이지의 Content Script에서도 사용할 수 없습니다.
> 2. 클릭 후 로컬 서버 `/ocr`(0.5~2초)을 `await`한 뒤에 `Translator.create()`를 부르면 **Transient User Activation(User Gesture)이 만료**되어 언어팩 다운로드 시 `NotAllowedError`가 발생하며, 자동 감지(`auto`)·전체 번역 모드에서는 애초에 클릭 제스처가 없습니다.

이에 따라 **다운로드(준비)**와 **실행(번역)**을 명확히 분리합니다.

1. **언어팩 사전 준비 (Popup UI):**
   * 팝업에서 로컬 OCR + Chrome 내장 번역을 선택하거나 언어 쌍을 바꿀 때 `self.Translator.availability({ sourceLanguage, targetLanguage })` 상태를 표시합니다(`available` / `downloadable` / `downloading` / `unavailable`).
   * `downloadable` 상태라면 팝업의 **[오프라인 번역팩 다운로드]** 버튼 클릭 이벤트 핸들러 안에서 **지연(`await`) 없이 즉시** `Translator.create()`를 호출하고 `monitor`의 `downloadprogress` 진행률을 표시합니다.
2. **실제 번역 실행 (Offscreen Document):**
   * `offscreen.html` + `offscreen.js`를 추가해 Background Service Worker가 `chrome.offscreen.createDocument()`로 필요 시 생성하고, `(sourceLanguage, targetLanguage)` 키별로 `Translator` 인스턴스를 캐싱·재사용합니다.
   * 번역 전 언어팩이 `available`이 아니면 즉시 팝업에서 언어팩 준비를 유도하는 친절한 토스트를 표시합니다.
3. **`sourceLanguage: "auto"` 대응:**
   * `Translator.create()`는 `'auto'`를 허용하지 않으므로, 로컬 서버가 반환한 `detected_lang` 또는 Chrome `LanguageDetector` API 결과를 사용해 실제 언어 코드(`ja`, `en`, `zh` 등)로 변환 후 번역합니다.
4. **폴백:** 구버전 브라우저나 미지원 언어 쌍에서 `unavailable` 반환 시 안내 메시지 표시 및 **하이브리드(Gemini 텍스트) / 로컬 LLM** 전환 유도.

### 5.3 이미지 전송·슬라이싱 & 요청 큐 분리 (로컬 모드 전용 분기)
기존 Gemini 모드의 `content.js` / `background.js` 흐름은 건드리지 않고, 로컬 OCR 모드일 때만 전용 분기를 탑니다.

1. **전처리(대비+40 / 샤프닝) 및 `MAX=1200` 축소 스킵 + 로컬 서버 전담 슬라이싱:**
   * **기존 Gemini 모드:** 현재의 `MAX = 1200` 리사이즈 및 대비·샤프닝 전처리를 그대로 유지합니다.
   * **로컬 OCR 모드:** 대비·샤프닝 전처리를 끄고 `MAX = 1200` 강제 축소도 적용하지 않아 **원본 색감과 세로 긴 웹툰의 원본 해상도를 그대로 보존**합니다 *(단, 메모리·전송량 보호를 위해 가로폭이 비정상적으로 큰 경우에만 상한선 적용, WebP/JPEG 압축 전송)*.
   * 세로로 긴 웹툰 이미지(예: `height > 2000` 또는 `height / width > 2.2`)의 오버랩 슬라이싱(1200~1600px 단위, 겹침 120px)과 중복 박스 병합·좌표 복원은 **로컬 서버 `slicer.py`가 전담**합니다.
2. **로컬 모드 전용 큐(인위적 딜레이 제거):**
   * 기존 Gemini 모드의 `background.js`(`MIN_REQUEST_INTERVAL = 1000ms`) 및 `content.js`(`translateAllImages` 1000ms, `processAutoQueue` 1500ms) 대기는 그대로 유지합니다.
   * **로컬 OCR + Chrome 번역 / 로컬 LLM 모드에서는 이 딜레이를 0ms로 해제**해 연속 페이지 번역 속도를 극대화합니다. (하이브리드 Gemini 텍스트 모드는 Gemini Rate Limit 보호 유지)
3. **로컬 OCR 박스 중복 정제 스킵:**
   * 로컬 OCR이 이미 정밀한 텍스트 경계를 반환하므로, 로컬 모드에서는 기존 `refineBoxes()` / `tightenToText()`를 거치지 않고 서버의 `box_2d`와 배경 메타데이터를 직접 사용합니다.

### 5.4 배경 동화 렌더링(Adaptive Background Blend), 2-레이어 분리 & 캐시·저장 동기화 (로컬 모드 우선 적용)

> [!IMPORTANT]
> **격리 적용 원칙:** 배경 동화 렌더링과 2-레이어 분리는 **1차로 로컬 OCR 모드 렌더 경로에만 적용**합니다. 기존 Gemini 모드의 `createOverlay()` 블러·박스 로직은 그대로 두어 기존 유저의 회귀 버그 가능성을 0으로 유지합니다. *(로컬 모드 안정화 후 선택적으로 Gemini 모드에도 백포트)*

#### ① 로컬 서버 메타데이터 기반 배경 동화 (방식 B 중심)
* **`solid` (단색·컬러 말풍선 — 약 80%):**
  * 로컬 서버가 판별한 테두리 대표 배경색(`bg_color`)으로 채우고 가장자리를 투명 페더링(Feather Mask) 처리
  * 배경 밝기(Luminance)에 따라 서버가 제안한 `text_color`와 대비 외곽선 색을 자동 적용 *(사용자 수동 스타일 우선 옵션 제공)*
* **`complex` (일러스트·그라데이션·패턴 위 텍스트 — 약 20%):**
  * 로컬 서버 `bg_blender.py`가 OpenCV `cv2.inpaint(..., cv2.INPAINT_TELEA)`로 텍스트 마스크만 주변 배경으로 메운 뒤(말풍선당 1~5ms, 추가 AI 모델 0MB) 반환한 `bg_patch_base64`를 가장자리 페더링과 함께 오버레이
* *(추후 선택적 백포트 — 방식 A)* 기존 Gemini 모드에도 배경 동화를 도입할 시점에는 `getBlurBox()`의 `bgColor` 누락 버그를 수정하고, `<img>` DOM 대신 이미 확보한 `dataUrl`(`FETCH_IMAGE_AS_BASE64` / `CAPTURE_IMAGE`)을 오프스크린 캔버스에 그려 4변 도트/그라데이션 보간을 수행함으로써 Cross-Origin 사이트를 지원합니다.

#### ② 2-레이어 분리 & 기존 오버레이 편집기·캡처 합성 동기화
* **레이어 1 (지우개 레이어):** 원본 텍스트 좌표(`box_2d`)에만 고정 배치해 주변 그림 훼손 최소화
* **레이어 2 (번역 텍스트 레이어):** 지우개 박스 크기에 묶이지 않고 번역 길이에 맞춰 유연하게 확장·배치하며 대비 외곽선 적용
* **편집기·저장 기능 동기화 (v2 추가):**
  * 두 레이어는 DOM상 동일 그룹 ID(`data-mt-block-id`)로 연결해, **삭제(`×`) 시 지우개 레이어도 함께 제거**, 휠 투명도 조절은 지우개 레이어에, 드래그·리사이즈·텍스트 편집은 텍스트 레이어(필요 시 지우개 동반/독립 토글)에 자연스럽게 연동합니다.
  * 캡처·로컬 파일 저장/복사를 담당하는 **`buildCompositeCanvas()`**에도 배경 동화 패치(방식 A/B)와 페더링을 동일하게 합성해 화면 표시와 저장 이미지 품질을 일치시킵니다.

#### ③ 캐시 키 확장 및 10MB 세션 스토리지 보호 (v2 추가)
* `getTranslationCacheKey()`에 **`engineType` (`gemini` | `local-chrome` | `local-gemini` | `local-openai`)**을 포함해 모드 전환 시 이전 캐시가 잘못 재사용되는 것을 방지합니다.
* `chrome.storage.session`은 총 10MB 제한이 있으므로, 용량이 큰 **`bg_patch_base64`는 세션 스토리지에 저장하지 않고 메모리(`Map`/`WeakMap`)에만 캐시**합니다.

### 5.5 팝업 UI, 15개 언어 i18n 및 웹스토어 심사 준수 UX
* **엔진 탭 분리:** `popup.html`이 이미 세로로 길기 때문에, 상단/엔진 영역을 **`[클라우드 Gemini] | [로컬 OCR]` 세그먼트 탭**으로 전환해 기존 유저에게 UI 복잡도를 늘리지 않습니다.
* **로컬 모드 상태 패널:** 서버 연결 상태(`🟢 연결됨 (CPU/DirectML)` / `🔴 미실행`), 번역기 선택(Chrome 내장 / Gemini 텍스트 / 로컬 LLM), Chrome 언어팩 상태 및 다운로드 버튼, **[로컬 서버 설치 가이드 (GitHub)]** 버튼을 제공합니다.
* **웹스토어 심사 준수:**
  * 확장 프로그램 기본값은 기존 Gemini 모드로 유지해 심사관이 로컬 서버 없이도 핵심 기능을 테스트할 수 있게 합니다.
  * 확프 내부에서 `.exe` 파일을 직접 다운로드하지 않고, GitHub Releases 안내 페이지를 새 탭으로 엽니다.
* **다국어 유지:** 신규 UI 문자열 및 토스트는 기존 15개 로케일(`_locales/*` + `CAPTURE_I18N`)과 `tests/verify-localization.cjs` 검증을 통과하도록 일괄 반영합니다.

---

## 6. 단계별 개발 로드맵 (확정안)

**기존 Gemini 시스템은 건드리지 않고**, 로컬 서버 MVP 검증 → 확장 프로그램 로컬 모드 격리 연동(배경 동화·2-레이어 포함) → 하이브리드·로컬 LLM 확장 → 배포 순으로 진행합니다.

### Phase 1: 로컬 OCR 서버 MVP & 골든 샘플 벤치마크 (`ai-manga-local-ocr`)
- [x] 새 GitHub 리포지토리(`CR7-siuuu/ai-manga-local-ocr`, Public, Apache 2.0) 생성 및 기획서·라이선스 초기 세팅
- [x] 생성 샘플 6장과 정답 18문구 고정 (흑백 세로쓰기·후리가나, 컬러 말풍선, 복잡 배경 SFX, 긴 웹툰, 영문 코믹, 혼합 언어)
- [x] `FastAPI` + `uvicorn` 스캐폴딩 (`GET /health`, `POST /ocr`, Origin/헤더 보안)
- [x] `PaddleOCR det` ONNX + `merger.py`(말풍선 병합·읽기 순서·SFX 휴리스틱) + `manga-ocr` / `PaddleOCR rec` ONNX 연결 (`auto` 휴리스틱 분기 포함)
- [x] `slicer.py`(긴 웹툰 이미지 서버 전담 슬라이싱·중복 제거·좌표 병합) 구현 및 검증
- [x] 골든 샘플 기준 [CPU·DirectML·auto 벤치마크](../README.md#windows-11-측정-결과) 확정. 세 모드 모두 18/18 일치
- [x] `bg_blender.py` 추가 (`bg_type` / `bg_color` / `text_color` 판별 및 `complex` 배경 OpenCV `INPAINT_TELEA` 패치)

### Phase 2: 확장 프로그램 로컬 모드 격리 연동 *(기존 Gemini 경로 100% 무변경)*
- [x] 서버 측 연동 계약 유지 (`python -m app.main` 헤드리스 기동, 확장 Origin·헤더 검증, `/health`와 `/ocr` 및 WebP 패치 응답)
- [x] 엔진 라우터 분기 추가 (기존 Gemini Vision 요청·렌더링 경로는 그대로 보존, 로컬 모드일 때만 신규 Provider 실행)
- [x] `manifest.json`에 `"offscreen"` 추가 및 로컬 모드 토글 시 `http://127.0.0.1/*`, `http://localhost/*` 동적 권한 요청 구현
- [x] 로컬 모드 전용 이미지 추출(전처리·`MAX=1200` 축소 스킵), 무지연 로컬 큐, 캐시 키 확장 및 `bg_patch_base64` 메모리 전용 캐시 적용
- [x] Background `/health` 상태 감지 + `/ocr` 호출 연결
- [x] **Popup 사전 다운로드 UI(명시 언어 선택 권장 포함) + Offscreen Document 기반 `self.Translator`**(`LanguageDetector`/휴리스틱 폴백) 연동
- [x] **로컬 모드 전용 배경 동화 렌더링(`solid` 단색 페더링 + `complex` `bg_patch_base64`) + 지우개/텍스트 2-레이어 분리** 및 편집기·`buildCompositeCanvas()` 저장/복사 동기화 (`local-ocr-e2e.cjs` 21/21 통과)

### Phase 3: 하이브리드 & 로컬 LLM 번역 엔진 확장 *(체감 품질 완성)*
- [x] 서버 측 입력 데이터 검증 (`reading_order` 순 원문·언어, 효과음 후보와 `skip_sfx` 동작 확인)
- [x] **하이브리드 모드 추가 (우선):** `reading_order` 순으로 정렬된 로컬 OCR 원문 배열을 페이지 단위로 묶어 기존 Gemini API(텍스트 전용)로 문맥 번역 (+ SFX 최종 필터링, `gemini-usage.js` 비용 통계 집계)
- [x] **고급 설정 추가:** OpenAI 호환 엔드포인트(`Base URL`, `Model Name`, 선택적 `API Key`) 입력 시 `Ollama` / `LM Studio` 텍스트 일괄 번역 지원 (`local-phase3-e2e.cjs` 24/24 통과)

### Phase 4A: 서버 배포판 및 빌드 자동화
- [x] 사용자별 `config.json`, 모델 캐시, 순환 로그와 CLI. 우선순위는 CLI → 환경 변수 → 설정 파일 → 기본값
- [x] 최초 실행 시 ONNX 자동 다운로드와 무결성 확인, 트레이 진행률·오류·장치 전환·종료
- [x] PyInstaller `--onedir`과 별도 pystray 소스, 모델 미포함 ZIP, 라이선스, SHA-256 생성
- [x] Windows x64 ZIP을 풀어 무모델 `/health`, 로컬 캐시 기반 일본어·영어 `/ocr`, WebP 패치와 정상 종료 확인
- [x] [GitHub Actions 워크플로](../.github/workflows/release.yml) 작성. Windows x64·macOS arm64 빌드, 오프라인 테스트, 동결 앱 기동 검사와 태그 릴리스
- [x] [1분 설치 가이드](../README.md#1분-설치-가이드), 장치 선택, SHA-256 확인과 SmartScreen·Gatekeeper 단계별 안내
- [ ] GitHub 호스팅 러너에서 두 플랫폼 빌드·검사를 실행하고 실제 Mac에서 메뉴 막대 동작 확인
- [ ] 버전 태그 푸시 및 GitHub Release 게시 확인

### Phase 4B: 확장 프로그램 배포와 추가 안내
- [x] 15개 언어 i18n 반영(`verify-localization.cjs` 15×155키, `browser-smoke.cjs`, `local-ocr-e2e.cjs`, `local-phase3-e2e.cjs` 통과) 및 `v3.3.0` 배포 ZIP(`dist/gemini-image-translator-3.3.0.zip`) 생성·바이트 검증
- [ ] 실제 SmartScreen 안내 화면 스크린샷 추가 (선택)
- [ ] 크롬 웹스토어 `v3.3.0` 심사 제출 및 업데이트 배포

### Phase 5 (선택 / 안정화 이후): 기존 Gemini 모드 역이식 검토
- [ ] 로컬 모드에서 배경 동화·2-레이어가 충분히 검증된 후, 기존 Gemini 모드에도 `dataUrl` 기반 4변 도트/그라데이션 보간(방식 A) + `getBlurBox()` `bgColor` 버그 수정 + 2-레이어 옵션을 선택적으로 적용 검토

---

## 7. 주요 리스크 및 대응 방안

| 리스크 | 대응 전략 |
| :--- | :--- |
| **`self.Translator` 호출 실패 (Service Worker 불가 / User Gesture 만료 / `http://`)** | 언어팩 다운로드는 Popup 클릭 이벤트에서 즉시 수행하고, 실제 번역은 `offscreen` 문서에서 캐싱·실행 |
| **전처리/축소로 인한 배경 패치 색 왜곡 및 웹툰 인식 저하** | 로컬 모드에서는 대비·샤프닝 전처리를 끄고 원본 색감 유지, 세로 긴 이미지는 1200~1600px 오버랩 슬라이싱 적용 |
| **Cross-Origin 사이트에서 `<canvas>` 방식 A 동작 불가** | `<img>` DOM 대신 `FETCH_IMAGE_AS_BASE64`/`CAPTURE_IMAGE`로 확보한 `dataUrl`을 오프스크린 캔버스에 그려 샘플링 |
| **말풍선 쪼개짐·후리가나 오탐·SFX 과다 검출** | `merger.py` 방향별 병합 + 말풍선 영역 클러스터링 + SFX 휴리스틱(하이브리드 시 LLM 최종 필터링) + 골든 샘플 벤치마크 |
| **DirectML에서 `manga-ocr` ONNX 성능 저하/오류** | 세션별 `auto / cpu / directml` 폴백 및 INT8 양자화 CPU 벤치마크 기준선 확보 |
| **세션 스토리지 10MB 초과 (`bg_patch_base64` 누적)** | 패치 이미지는 메모리(`Map`/`WeakMap`)에만 캐시하고 `chrome.storage.session`에는 텍스트·좌표·단색 메타데이터만 저장 |
| **악성 웹페이지의 로컬 서버(`127.0.0.1`) 무단 호출** | 루프백 바인딩 + FastAPI CORS 허용 Origin을 확장 프로그램 ID로 제한 + 커스텀 헤더 검증 |
| **Windows SmartScreen 및 macOS Gatekeeper 경고** | 공개 소스와 Actions 빌드 기록, SHA-256 대조 및 신뢰할 수 있는 파일의 개별 실행 절차 안내 |
| **Chrome 내장 번역기 미지원 브라우저 또는 품질 한계** | `Translator.availability()` 체크 후 미지원/품질 향상 필요 시 하이브리드(Gemini 텍스트) 또는 로컬 LLM으로 안내 |
