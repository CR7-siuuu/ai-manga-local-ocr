# ai-manga-local-ocr

[AI Image & Manga Translator](https://chromewebstore.google.com/detail/ai-image-manga-translator/pcphipgeglfflbhmhdgdkfffkoiapoeb)용 로컬 OCR 서버입니다. PC에서 이미지 속 대사를 읽고 원문, 위치, 읽기 순서와 배경 정보를 확장 프로그램에 돌려줍니다. 모델을 받은 뒤에는 OCR이 오프라인으로 동작합니다. 번역에 필요한 네트워크 연결은 확장 프로그램에서 선택한 번역기에 따라 달라집니다.

0.2.6에서는 0.2.4의 처리 속도와 글자 감지 안정성을 되찾기 위해 0.2.5에서 실험적으로 도입한 원문 글자색 추출 기능을 제거했습니다.

0.2.6부터 시작할 때 GitHub Releases에서 최신 정식 버전 정보를 확인하고 새 버전마다 한 번씩 트레이 알림을 보냅니다. 자동 확인을 끄려면 `config.json`에 `"check_updates": false`를 설정하거나 환경 변수 `OCR_CHECK_UPDATES=0`을 사용하세요. 트레이의 **Check for Updates**로 언제든 직접 확인할 수 있습니다. **Update Available**을 누르면 브라우저에서 공식 릴리스 페이지가 열리며, 앱이 파일을 자동으로 받거나 교체하지 않습니다.

0.2.4에서는 말풍선 테두리를 따라 안쪽 대사와 바깥 글자를 분리합니다. 확장 프로그램 4.0.7과 함께 사용하면 효과음으로 판별한 부분은 원래 그림으로 남기고, 화면을 캡처하는 동안 진행 표시를 숨깁니다. 말풍선 밖의 글자는 주변 색과 인쇄 무늬를 이용해 지웁니다. 원문이 그림을 가렸거나 글씨와 선이 겹치면 잔상이 남을 수 있습니다. 추가 모델을 내려받을 필요는 없습니다.

0.2.3은 위아래로 비스듬히 이어진 말풍선에서 가로로 쓰인 두 대사를 따로 읽고, 각각의 안쪽에 번역문을 배치합니다. 확장 프로그램 4.0.6에서 번역을 취소하거나 탭을 닫으면 해당 요청의 로컬 LLM 연결도 닫습니다. 다른 요청은 계속 처리됩니다.

0.2.2에서는 색 있는 말풍선 안의 글자 획과 배경을 구분하고, 맞붙은 말풍선의 잘록한 부분과 글줄 위치를 함께 살핍니다. 말풍선 밖에 세로로 길게 쓰인 일본어는 글자 사이의 빈 공간을 찾아 짧은 열로 재배열한 뒤 원래 읽기 순서대로 돌려줍니다. 확장 프로그램 4.0.4는 원문 색을 복사하지 않고 배경에 맞춰 검정 또는 흰색으로 표시합니다.

## 1분 설치 가이드

1. [공식 GitHub Releases](https://github.com/CR7-siuuu/ai-manga-local-ocr/releases)에서 운영체제에 맞는 **ZIP**과 같은 이름의 **`.zip.sha256`** 파일을 받으세요. Windows 64비트는 `win-x64`, Apple Silicon Mac은 `macos-arm64`, Intel Mac은 `macos-x64`입니다. 릴리스에 있는 파일만 받을 수 있습니다. `Source code`는 개발자용입니다.
2. 아래 방법으로 [SHA-256을 확인](#다운로드-확인과-첫-실행-경고)한 뒤 **폴더 전체를 압축 해제**하세요. Windows는 `ai-manga-local-ocr.exe`, Mac은 `ai-manga-local-ocr.app`을 두 번 클릭하세요. Windows의 `_internal` 폴더는 실행 파일과 함께 두세요. Python 설치는 필요 없습니다.
3. Windows 작업 표시줄 오른쪽의 **숨겨진 아이콘 표시(∧)** 또는 Mac 상단 메뉴 막대에서 보라색 말풍선을 찾으세요. 별도 창은 열리지 않습니다. 첫 실행에 Hugging Face에서 **약 220MB**를 받습니다. 0.1.1의 기본 모델이 있으면 추가 다운로드는 약 39.5MB입니다.
4. **초록 점과 Ready**가 보이면 확장 프로그램 팝업에서 **로컬 OCR(Local OCR)**을 켜고 요청된 로컬 연결 권한을 허용하세요. 원본 언어와 번역 언어를 확인하세요. 로컬 OCR 메뉴가 있는 버전의 확장 프로그램이 필요합니다.
5. 확장 프로그램 4.0.0의 **엔진 → 로컬 번역 체험**에서 설치한 로컬 LLM과 번역 언어를 선택한 뒤 **예문 번역 후 저장**을 누르세요. OCR만 연결된 상태에서도 모델 설정이 필요합니다. 목록이 비었다면 먼저 Ollama나 LM Studio를 실행하고 **엔진 설정**에서 번역 모델을 준비하세요. OCR 모델과 LLM은 별도로 제공되며, LLM 용량과 사용 조건은 모델마다 다릅니다. 예문은 확장 프로그램에서 만들고 사용자 페이지 이미지를 사용하지 않습니다.

**작은 말풍선 보정**은 확장 프로그램을 켜고 번역할 웹페이지에서 사용할 수 있습니다. 놓친 글자는 `Alt`를 누른 채 드래그해 다시 읽으세요. 합쳐진 대사는 말풍선의 `⋯` 메뉴에서 분할 방향을 정하고 경계선을 지정하세요. 분할 결과를 확인한 뒤 실행 취소할 수 있습니다. 번역이 실패한 이미지만 다시 시도하려면 화면의 재시도 목록을 이용하세요.

| 아이콘 상태 | 할 일 |
| --- | --- |
| 🟠 Downloading / Loading | 진행률이 100%가 된 뒤 모델을 여는 동안에도 잠시 기다리세요. |
| 🟢 Ready | OCR을 사용할 수 있습니다. 메뉴에 실제 사용 중인 장치와 포트가 표시됩니다. |
| 🔴 오류 | **Open Log File**로 원인을 확인하세요. 다운로드 실패 시 인터넷 연결과 저장 공간을 확인한 뒤 **Quit**으로 종료하고 다시 실행하세요. 포트가 이미 사용 중이면 먼저 실행한 서버를 종료하세요. |

Windows에서는 아이콘을 오른쪽 클릭하고, Mac에서는 클릭하면 메뉴가 열립니다. **Open Health Status**에서 [기본 상태 페이지](http://127.0.0.1:18420/health)의 `models_ready`가 `true`인지 확인할 수 있습니다. **Open Models Folder**는 모델 폴더를 열고 **Quit**은 서버를 종료합니다. 업데이트할 때는 먼저 종료하고 새 ZIP을 별도 폴더에 풀어 실행하세요. 기존 모델과 설정은 유지됩니다.

Windows에서 로그인할 때마다 앱을 실행하려면 트레이 메뉴에서 **Start with Windows**를 체크하세요. 현재 계정에만 적용되며 체크를 해제하면 자동 실행이 꺼집니다. 앱을 다른 폴더로 옮겼다면 새 위치에서 다시 체크하세요.

Windows 배포판에서 **Enable browser launch**를 선택하면 Chrome 확장의 로컬 화면에서 꺼진 OCR 또는 설치된 Ollama 앱을 실행할 수 있습니다. 로그인 자동 시작과 따로 선택합니다. 브라우저의 앱 열기 확인 창이 뜨면 직접 요청한 경우에만 여세요. 이 설정은 현재 계정의 `aimanga-local-ocr` 링크를 등록합니다. 다른 웹페이지에서도 링크를 요청할 수 있으며 앱은 두 가지 고정된 실행 요청만 받습니다. 삭제하기 전에 체크를 해제하면 링크가 제거됩니다. 이동한 경우 새 폴더에서 다시 선택하세요. Ollama는 Windows 기본 설치 폴더와 기본 로컬 주소에서 지원합니다.

데스크톱 앱은 시작할 때 모델 파일을 검증합니다. 첫 OCR 요청 때 모델을 메모리에 올리며 마지막 처리 후 3분이 지나면 해제합니다. 대기 중에도 `/health`의 `models_ready`는 번역 가능한 상태를 나타내고, `models_loaded`는 메모리 상주 여부를 나타냅니다. 상태 확인으로 모델이 로드되거나 타이머가 연장되지 않습니다. Ollama의 모델 보관 시간은 Ollama 설정을 따릅니다.

## 로컬 LLM으로 번역하기

확장 프로그램 4.0.0에서는 로컬 OCR을 처음 설정할 때 **로컬 LLM**을 권장합니다. **엔진** 탭에서 Ollama 또는 LM Studio에 설치한 모델을 선택하고 저장하세요. 기존에 저장한 번역기와 모델은 유지됩니다. Chrome 내장 번역과 Gemini 텍스트 번역도 선택할 수 있습니다.

[Ollama](https://ollama.com/download) 또는 [LM Studio](https://lmstudio.ai)의 로컬 서버를 실행한 뒤 [로컬 LLM 검색 결과](http://127.0.0.1:18420/llm/discover)를 열면 기본 포트인 11434와 1234에서 서버와 모델 목록을 자동으로 찾습니다. Windows의 전용 그래픽 메모리와 Apple Silicon의 통합 메모리 용량을 기준으로 모델을 추천합니다. 모델은 자동으로 내려받지 않습니다. 설치 전 공식 모델 페이지에서 이용 약관을 확인하세요.

이 앱의 브리지를 지원하는 확장 프로그램에서는 `OLLAMA_ORIGINS`를 변경하거나 LM Studio의 **Enable CORS**를 켤 필요가 없습니다. 브리지는 브라우저의 `Origin`을 전달하지 않으며 `http://127.0.0.1`과 `http://localhost`만 허용합니다. 리디렉션은 차단합니다.

## 다운로드 확인과 첫 실행 경고

릴리스는 공개된 [GitHub Actions 빌드 절차](.github/workflows/release.yml)를 사용합니다. [실행 기록](https://github.com/CR7-siuuu/ai-manga-local-ocr/actions/workflows/release.yml)에서 해당 태그의 소스와 테스트 결과를 확인할 수 있습니다. 게시자 코드 서명과 Apple 공증은 제공하지 않습니다. SHA-256은 받은 파일이 게시된 파일과 일치하는지 확인하는 수단입니다. **출처를 신뢰하고 해시가 일치할 때만** 아래 절차를 진행하세요.

ZIP과 체크섬을 같은 폴더에 두고 그 폴더에서 터미널을 여세요. 다른 버전을 받았다면 예시의 버전 번호도 바꾸세요.

**Windows PowerShell**에서 결과가 `True`인지 확인합니다.

```powershell
$zip = "ai-manga-local-ocr-0.2.6-win-x64.zip"
$expected = (Get-Content -Raw "$zip.sha256").Split(" ")[0]
(Get-FileHash -Algorithm SHA256 $zip).Hash -eq $expected
```

**macOS 터미널**에서 결과가 `OK`인지 확인합니다.

```sh
shasum -a 256 -c ai-manga-local-ocr-0.2.6-macos-arm64.zip.sha256
```

### 첫 실행 경고

릴리스 파일에 게시자 서명이나 Apple 공증이 없어 운영체제에서 경고할 수 있습니다. 경고가 나타나면 파일 출처와 위의 해시를 확인하세요. 해시 일치만으로 앱의 안전성이 보장되지는 않습니다. 실행이 차단될 때는 보호 기능을 유지한 상태로 [Microsoft 안내](https://learn.microsoft.com/en-ie/windows/apps/package-and-deploy/publish-first-app) 또는 [Apple 안내](https://support.apple.com/ko-kr/guide/mac-help/mh40616/mac)를 확인하세요.

두 운영체제 모두 해시가 다르거나 악성 코드·손상 경고가 나오면 실행을 중단하세요. 조직 정책으로 실행이 제한된 경우 관리자에게 문의하고 시스템 보호 기능은 켜 두세요.

## 장치 선택과 데이터 위치

아이콘 메뉴에서 **Device Mode**를 고르면 설정이 `config.json`에 저장되고 같은 포트에서 서버가 재시작됩니다. 작업이 끝난 후 변경하고 다시 초록 점이 될 때까지 기다리세요.

| 모드 | 추천 상황 | `device_mode` / `OCR_DEVICE` |
| --- | --- | --- |
| Auto (Recommended) | 기본값입니다. Windows에서는 모델에 따라 GPU와 CPU를 나눠 사용합니다. DirectML이 없으면 CPU를 씁니다. | `auto` |
| CPU | Mac 또는 Windows에서 그래픽 드라이버 문제가 있거나 GPU 사용을 피할 때 선택합니다. | `cpu` |
| DirectML | Windows에서 GPU 가속을 직접 비교할 때 선택합니다. 호환되지 않는 세션은 CPU로 전환합니다. | `directml` |

배포판은 아래 폴더에 `config.json`, `models/`, `server.log`를 보관합니다. 로그는 파일당 2MiB에 이르면 교체되며 이전 로그 3개를 보관합니다.

| 환경 | 기본 데이터 폴더 |
| --- | --- |
| Windows | `%LOCALAPPDATA%\ai-manga-local-ocr` (탐색기 주소창에 붙여넣기) |
| macOS | `~/Library/Application Support/ai-manga-local-ocr` (Finder에서 ⇧⌘G) |
| Linux 동결 빌드 | `$XDG_DATA_HOME/ai-manga-local-ocr` 또는 `~/.local/share/ai-manga-local-ocr` |
| 소스 실행 | 저장소 루트. 모델은 기존 `./models/`를 사용합니다. |

직접 수정하려면 앱을 종료하고 UTF-8로 저장한 뒤 다시 시작하세요. 예를 들어 CPU를 고정하려면 이렇게 설정합니다.

```json
{
  "port": 18420,
  "device_mode": "cpu",
  "manga_ocr_precision": "int8"
}
```

시작할 때 우선순위는 **명령행 옵션 → 환경 변수 → config.json → 기본값**입니다. PowerShell에서 현재 세션에만 CPU를 지정하려면 `$env:OCR_DEVICE = "cpu"`를 설정하고 앱을 실행하세요. 다음 실행에도 트레이 선택을 적용하려면 환경 변수나 `--device`로 고정한 값을 해제하세요. 포트를 바꾸면 확장 프로그램의 연결 주소도 일치해야 합니다.

## 개발자용 실행과 빌드

Python 3.12로 저장소 루트에서 실행합니다. 아래는 Windows PowerShell 기준입니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev,packaging]"
python -m app.main
```

Python 3.12 초기 버전의 pip에서 인증서 검증 오류가 발생하면 `.\.venv\Scripts\python.exe -m pip install --use-feature=truststore --upgrade pip`를 실행한 뒤 설치를 다시 시도하세요. 실행 명령으로 `.\.venv\Scripts\manga-local-ocr.exe`도 사용할 수 있습니다.

macOS에서는 `python3.12 -m venv .venv`와 `source .venv/bin/activate` 후 같은 pip 명령을 사용합니다. 패키징이 필요 없으면 `.[dev]`만 설치해도 됩니다.

`python -m app.main`과 `manga-local-ocr`는 항상 터미널 서버로 동작합니다. 종료하려면 `Ctrl+C`를 누릅니다. 트레이는 `python -m app.tray` 또는 `manga-local-ocr-tray`로 실행합니다. 동시에 실행할 때는 포트를 다르게 지정하세요. 첫 실행 시 [고정한 모델과 사전](THIRD_PARTY_LICENSES.md)을 내려받습니다. INT8 구성은 220.1 MB, FP32 구성은 564.3 MB입니다. 매번 크기와 SHA-256을 확인하고 검증한 파일은 오프라인에서 재사용합니다.

```powershell
python -m app.main --help
python -m app.tray --version
python -m app.tray --no-tray --host 127.0.0.1 --port 18499 --device cpu --precision int8 --data-dir ./build/demo --models-dir ./models
```

### 테스트와 배포 ZIP

```powershell
ruff check app tests benchmarks packaging
pytest -m "not e2e" -v
python benchmarks/generate_samples.py
pytest -v
python benchmarks/eval_samples.py
python packaging/build.py --target win-x64
python packaging/smoke_test_frozen.py --target win-x64 --skip-model-init --port 18499
python packaging/smoke_test_frozen.py --target win-x64 --ocr --models-dir ./models --port 0
```

오프라인 테스트는 모델이나 샘플이 필요 없습니다. 전체 테스트는 실제 ONNX를 사용하며 없는 모델은 내려받습니다. 샘플을 생성하려면 아래에 설명한 글꼴이 필요합니다. `--ocr` 검사는 이미 검증된 INT8 모델과 생성된 두 샘플을 사용합니다. `--port 0`은 검사 스크립트에서 빈 포트를 선택합니다.

대상 OS와 같은 아키텍처에서 빌드하세요. Apple Silicon은 위 빌드·검사 명령의 `win-x64`를 `macos-arm64`로, Intel Mac에서 직접 빌드할 때는 `macos-x64`로 바꿉니다. `packaging/generate_icon.py`는 빌드 중 자동으로 실행됩니다. `dist/`에 모델이 없는 ZIP과 `.zip.sha256` 파일이 생성됩니다. macOS에서는 심볼릭 링크와 실행 권한 유지를 위해 `ditto`로 압축하고 검사합니다.

GitHub Actions에서 수동 실행하면 두 플랫폼의 검사된 파일을 아티팩트로 올립니다. `v*` 태그에서는 GitHub Release에 개별 체크섬과 `SHA256SUMS.txt`도 함께 게시합니다. 콘솔이 없는 실행 파일은 `--version --version-file version.txt`로 버전을 확인할 수 있습니다. 자동 검사 중 Windows에서는 `--no-tray --shutdown-file <경로>`로 지정한 파일이 생기면 서버가 정상 종료됩니다.

### PowerShell에서 API 호출하기

기본 포트에 서버를 실행해 둔 상태에서 다른 PowerShell 창을 열고 샘플을 인식할 수 있습니다.

```powershell
Invoke-RestMethod http://127.0.0.1:18420/health
.\.venv\Scripts\python.exe benchmarks/generate_samples.py
$bytes = [IO.File]::ReadAllBytes((Resolve-Path .\benchmarks\samples\01_moonrise.png))
$payload = @{ image_base64 = [Convert]::ToBase64String($bytes); source_lang = "ja" } | ConvertTo-Json
$result = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:18420/ocr -ContentType "application/json" -Body $payload
$result.blocks | Select-Object id, text, detected_lang, box_2d, bg_type
```

## API

| 경로 | 동작 |
| --- | --- |
| `GET /health` | 버전, 공급자, 엔진과 언어 목록을 반환합니다. `latest_version`과 `update_available`은 마지막으로 확인한 결과입니다(확인 전에는 `null`, `false`). 다운로드 중에는 `download_progress`가 0~1로 변하고 세션 초기화가 끝나면 `models_ready`가 참이 됩니다. |
| `POST /ocr` | Base64 문자열 또는 `data:image/...;base64,...` 형식의 `image_base64`를 받습니다. 모델 준비 중인 첫 요청은 초기화가 끝날 때까지 기다립니다. |
| `GET /llm/discover` | 하드웨어 정보, 추천 모델, 로컬 서버 상태와 설치 링크를 반환합니다. 쿼리 매개변수 `base_url`로 추가 서버 한 곳을 지정할 수 있습니다. |
| `POST /llm/models` | JSON의 `base_url`과 선택 항목 `api_key`로 모델 목록을 조회합니다. 응답에 원본 상태 코드 `status`, 모델 ID 목록 `models`와 원본 JSON `body`가 포함됩니다. |
| `POST /llm/chat` | 위 항목과 함께 `payload`에 OpenAI 호환 채팅 요청을 넣습니다. 원본 상태 코드 `status`와 응답 `body`를 반환합니다. |

- 브리지는 로컬 LLM 응답을 최대 16 MiB까지 읽습니다. 주소가 잘못되면 400(`LOCAL_LLM_INVALID_URL`), 연결 실패·리디렉션·응답 크기 초과 시 502(`LOCAL_LLM_OFFLINE`)를 반환합니다. API 키와 프롬프트는 POST 본문에만 넣으세요.
- PNG, JPEG, WebP, GIF, BMP를 지원합니다. Base64 필드는 최대 32 MiB, 디코딩한 이미지는 최대 4천만 픽셀입니다. 잘못된 입력은 422, 모델 준비 실패는 503을 반환합니다. 준비 실패 시 로그를 확인하고 서버를 재시작하세요.
- `source_lang`은 기본 `ja`이며 `auto`와 15개 원문 언어를 지원합니다. 일본어 `ja`, 한국어 `ko`, 영어 `en`, 중국어 간체 `zh-CN` 및 번체 `zh-TW`, 스페인어 `es`, 프랑스어 `fr`, 독일어 `de`, 포르투갈어 `pt`, 이탈리아어 `it`, 러시아어 `ru`, 아랍어 `ar`, 태국어 `th`, 베트남어 `vi`, 튀르키예어 `tr`입니다. 이전 버전의 `zh` 입력도 간체로 처리합니다.
- `auto`는 글자 모양과 인식 신뢰도를 비교하고 라틴 문자로 적힌 문구의 언어를 오프라인으로 판별합니다. 짧은 단어, 고유명사, 한자만 있는 문구는 언어 구분이 어려워 원문 언어를 지정하는 편이 좋습니다. 아랍어를 지정하면 기본 읽기 순서는 오른쪽에서 왼쪽입니다.
- `reading_direction`은 `auto`, `rtl`, `ltr` 중 선택합니다. `merge_boxes`, `skip_sfx`, `include_bg_info`, `include_bg_patch`의 기본값은 모두 `true`입니다. 짧은 대사가 효과음으로 누락되면 `skip_sfx=false`로 후보까지 확인하세요.
- 응답은 `elapsed_ms`와 읽기 순서로 정렬한 `blocks`입니다. 각 `box_2d`는 원본 페이지 기준 0~1000 정수 `[ymin, xmin, ymax, xmax]`입니다. `confidence`는 탐지·인식 점수의 곱입니다. 단색 배경은 색상만, 복잡한 배경은 선택적으로 글자 획을 지운 WebP 패치를 반환합니다. 큰 글자 뒤의 그림 경계는 부드러워질 수 있습니다.
- OCR 요청 예시와 전체 필드는 [설계서](docs/PLAN.md)와 실행 중인 [OpenAPI 문서](http://127.0.0.1:18420/docs)에서 확인할 수 있습니다.

## 환경 변수와 접근 제한

| 변수 | 기본값 | 용도 |
| --- | --- | --- |
| `OCR_HOST` / `OCR_PORT` | `127.0.0.1` / `18420` | 루프백 주소와 포트 |
| `OCR_DEVICE` | `auto` | `cpu`, `directml`, `auto` |
| `OCR_MANGA_PRECISION` | `int8` | 일본어 인코더와 디코더 정밀도. `fp32`도 지원 |
| `OCR_DATA_DIR` | 위의 환경별 기본 폴더 | 설정·로그·기본 모델 경로 기준 |
| `OCR_MODELS_DIR` | 데이터 폴더의 `models/` | 모델 캐시만 별도로 지정 |
| `OCR_CHECK_UPDATES` | `1` | `0`, `false`, `no`로 시작 시 GitHub 업데이트 확인을 끕니다. |
| `OCR_SKIP_MODEL_INIT` | `0` | `1` 또는 `--skip-model-init`은 CI용입니다. 모델 초기화와 자동 업데이트 확인을 건너뜁니다. `/health`에 준비 전 상태를 반환하며 `/ocr`은 503을 반환합니다. |
| `OCR_ALLOWED_EXTENSION_IDS` | `*` | 쉼표로 구분한 추가 확장 ID. 공식 ID는 항상 허용 |
| `OCR_ALLOW_DEV_EXTENSIONS` | `true` | 개발용 와일드카드 허용. `false`이면 명시한 ID와 공식 ID만 허용 |

일반 웹 페이지의 HTTP·HTTPS Origin은 차단합니다. 확장 프로그램은 `chrome-extension://<id>` Origin과 함께 모든 POST 요청에 `X-MT-Client: ai-manga-translator`를 보내야 합니다. Origin이 없는 로컬 호출은 별도 헤더가 필요 없습니다. 공식 확장만 허용하려면 `config.json`에 `"allow_dev_extensions": false`, `"allowed_extension_ids": []`를 지정하세요. 같은 PC에서 실행되는 프로그램은 이 API를 호출할 수 있습니다.

## 추론 방식과 검증

PP-OCRv4로 텍스트를 먼저 찾습니다. 높이가 2000px를 넘거나 세로·가로 비율이 2.2를 넘으면 1400px 단위로 160px씩 겹쳐 탐지합니다. 경계 중복을 제거한 다음 본문과 후리가나, 가로줄을 말풍선으로 묶습니다. 일본어는 manga-ocr로 블록 전체를 읽고 다국어는 PaddleOCR로 각 줄을 읽습니다. 배경 처리는 OpenCV의 Telea 알고리즘을 사용합니다.

Windows에서는 `onnxruntime-directml` 하나가 DirectML과 CPU를 모두 제공합니다. 같은 환경에 `onnxruntime`을 추가 설치하지 마세요. 그 외 플랫폼은 CPU용 `onnxruntime`을 설치합니다. DirectML 세션 생성이나 실행 실패 시 해당 세션만 CPU로 전환하며 로그에 사유가 남습니다. `/health.device`는 DirectML을 쓰는 세션이 하나라도 있으면 `directml`입니다. 세션별 배치는 시작 로그에서 확인합니다.

생성기는 Windows의 Meiryo, Yu Mincho, 맑은 고딕, Microsoft YaHei, Comic Sans MS, Arial, Impact 등을 사용합니다. 글꼴 설치 상태와 대체 글꼴에 따라 글자 모양과 결과가 달라질 수 있습니다. `benchmarks/samples/`에 원본 6장과 정답을, `benchmarks/output/`에 다음 결과를 저장합니다.

- `benchmark.txt`와 `benchmark.json`은 첫 실행과 반복별 시간, 인코더·디코더를 포함한 단계별 시간, 원문 대조, 상자와 언어 검증, 배경색 및 패치 용량, 공급자별 실행 기록을 담습니다.
- 모드별 PNG에서 빨간색은 탐지된 줄, 초록색은 최종 영역과 읽기 순서입니다. 복잡한 배경은 오른쪽에 패치를 적용한 미리보기가 붙습니다.

### Windows 11 측정 결과

Ryzen 7 7800X3D, RTX 4070 Ti, Python 3.12.2, ONNX Runtime DirectML 1.24.4, INT8으로 측정했습니다. 각 모드에서 여섯 장을 한 차례 처리한 뒤 세 차례 더 처리했습니다. 표는 준비 후 각 이미지의 중앙값이며 단위는 ms입니다. Base64 디코딩부터 배경 처리까지 포함하고 세션 초기화와 HTTP 전송은 제외했습니다. 효과음 검증을 위해 `skip_sfx=false`를 사용했습니다.

| 생성 샘플 | CPU | DirectML | auto |
| --- | ---: | ---: | ---: |
| 흑백 세로쓰기·후리가나 | 370.444 | 781.460 | 138.738 |
| 유색 한국어 말풍선 | 211.183 | 112.019 | 101.091 |
| 복잡한 배경·효과음 | 147.193 | 146.958 | 113.723 |
| 800×3600 웹툰 | 603.531 | 325.253 | 262.897 |
| 영문 코믹 | 258.106 | 310.476 | 161.865 |
| 한 페이지의 영어·일본어·중국어 | 331.412 | 470.376 | 170.313 |
| **페이지당 평균** | **320.311** | **357.757** | **158.105** |

세 모드에서 대소문자와 띄어쓰기를 포함한 18개 문구가 모두 일치했고 각 상자가 정답 중심점을 포함했습니다. 이 수치는 생성한 여섯 장에 한정됩니다. 복잡한 두 패치의 블록별 배경 처리 시간은 6.888~12.856ms였습니다.

이 PC에서는 **`auto`를 권장**합니다. 탐지·일본어 인코더·간체·한국어 세션은 DirectML을 사용하고 일본어 디코더·영어·번체 및 가나 판별 세션은 CPU를 사용합니다. DirectML이 없으면 모두 CPU에서 실행합니다. DirectML 강제 모드에서 일본어 모델은 세션 폴백 없이 실행됐고, 프로파일에는 일부 CPU 연산도 기록됐습니다. 특히 여섯 장의 디코더 합계는 DirectML 924.711ms, CPU 77.469ms였습니다. 장치와 드라이버에 따라 결과가 달라집니다.

## 라이선스

[Apache License 2.0](LICENSE) · [사용한 모델, 라이브러리 및 고지](THIRD_PARTY_LICENSES.md)
