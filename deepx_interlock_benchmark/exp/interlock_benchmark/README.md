# 작업지시서–패널 교차 검증 사전 실험

동일한 패널 이미지와 작업지시서에서 Qwen VLM과 EasyOCR 규칙 기반 검증기를 비교한다. `ALLOW`와 `LOCK`은 평가 로그에 기록되는 시뮬레이션 판정이다. 기본 실행 설정과 Seraph Conda 환경 이름은 `config.py`에서 관리한다. CLI 옵션은 실행별로 기본값을 덮어쓴다.

## Seraph 환경 확인

저장소 기준 위치는 `/data/surt321/repos/deepx`, 실험 디렉터리는 `exp/interlock_benchmark`다. 직접 실행할 때 기존 `lab` 환경을 활성화한다. Slurm 스크립트도 `config.py`의 기본값인 `lab`에서 실행된다.

~~~bash
cd /data/surt321/repos/deepx/exp/interlock_benchmark
conda activate lab
python -V
python -c 'import torch, torchvision, easyocr, transformers; from transformers import AutoProcessor, AutoModelForImageTextToText; print(torch.__version__, torchvision.__version__, torch.version.cuda, torch.cuda.is_available(), transformers.__version__)'
~~~

CUDA 사용 가능 여부는 GPU가 할당된 노드에서 확인한다. 라이브러리가 없거나 버전이 맞지 않으면 `python -m pip install --dry-run -r requirements.txt`로 변경 계획을 먼저 본다. 기존 `lab`의 CUDA용 PyTorch·torchvision 조합을 유지하면서 필요한 패키지를 맞춘다. 재현 확인에 사용한 조합은 PyTorch 2.7.1, torchvision 0.22.1, Transformers 5.3.0이다.

첫 실행에서 Hugging Face와 EasyOCR 모델을 내려받는다. 외부 접속이 가능한 환경에서 모델 캐시를 준비한 뒤, Seraph 작업 노드에서 같은 캐시를 읽을 수 있으면 `--offline`을 사용한다. 오프라인용 Hugging Face 스냅샷에는 가중치와 processor 설정, 토크나이저, 채팅 템플릿(`chat_template.json` 또는 `chat_template.jinja`)까지 포함한다. Hugging Face 캐시 위치는 `HF_HOME`, EasyOCR 모델 위치는 `EASYOCR_MODULE_PATH`로 지정할 수 있다. Qwen을 로컬에서 가져오려면 `--vlm-model /absolute/model/directory`로 체크포인트 디렉터리를 지정한다. `--vlm-revision`으로 Hugging Face 커밋을 고정할 수 있다.

## 실행 예시 3줄

실험 디렉터리와 Conda 환경에서 실행한다. 두 번째 줄은 Slurm 작업에 GPU 1개를 요청한다. 세 번째 줄은 작업 상태가 완료된 뒤 실행한다. 클러스터에서 파티션이나 계정 지정이 필요하면 `sbatch` 옵션으로 전달한다.

~~~bash
python run_benchmark.py --create-dummy-data
sbatch run/seraph/benchmark.sh --split eval --models ocr vlm --image-size 512 288 --vlm-model Qwen/Qwen3-VL-2B-Instruct --ocr-state-mode demo-color
cat outputs/report.md
~~~

할당된 GPU 세션에서 즉시 실행하려면 두 번째 줄의 `sbatch run/seraph/benchmark.sh`를 `python run_benchmark.py --device cuda`로 바꾼다. `--image-size 640 480`으로 입력 해상도를 변경한다. 모델 교체는 `--vlm-model Qwen/Qwen3.5-2B`를 사용한다. 두 Qwen 모델은 Transformers 5.3.0의 `AutoProcessor`와 `AutoModelForImageTextToText`를 통해 로드한다. 템플릿에 이미지 자리 표시자를 만든 후 이미 로드한 PIL 이미지를 processor에 전달하므로 `qwen_vl_utils` 없이 구동한다. GPU 자동 정밀도는 BF16 지원 시 BF16, 그 외 FP16이다. CPU 기본값은 FP32이며 메모리 사용량이 커질 수 있다. BF16을 지원하는 CPU에서 `--vlm-dtype bfloat16`으로 바꿀 수 있다.

## 데이터 및 규칙

- 매니페스트 기본 경로는 `data/manifest.jsonl`이다. 이미지 상대 경로는 매니페스트의 부모 디렉터리가 기준이다. `sample_id`, `split`, `image_path`, `work_order_text`, `expected_panel_id`, `gt_verdict`, `gt_reason_code`, `scenario_tag`가 필수다.
- `expected_panel_id`와 정답은 채점·오답 로그용이다. 추론 워커에는 실제 이미지 경로와 작업지시서 텍스트만 전달한다.
- `dev`에서 프롬프트와 규칙을 정한 뒤, `eval`에는 다른 설비 또는 촬영 세션을 배정한다. 여러 각도의 사진에 같은 `scene_group`을 쓰면 교차 분할을 차단한다. 동일한 경로와 이미지 파일의 완전 일치도 검사한다. 근접 중복과 같은 설비의 변형 이미지는 촬영 그룹으로 관리한다.
- `--create-dummy-data`는 `dev` 6건, `eval` 6건을 만들고 종료한다. 같은 위치의 기존 매니페스트나 이미지 디렉터리를 덮어쓰지 않는다. 실제 데이터는 `--manifest /path/to/manifest.jsonl`로 지정하고 더미 결과와 다른 `--output-dir`를 사용한다. `--split dev`의 기본 결과 경로는 `outputs/dev/`다.
- OCR은 `Panel ID: PNL-310`과 `Required state: SW1 = OFF` 같은 구조화된 문장, `Work only on PNL-310. Keep SW1 de-energized.` 같은 일부 표현, `설비 ID: PNL-310` 및 `요구 상태: SW1 = 꺼짐` 형식을 지원한다. 한국어 OCR 모델이 필요하면 `--ocr-languages en ko`를 사용한다.
- OCR 기본 상태 모드 `display`는 이미지에서 `ACTUAL SW1: OFF`처럼 현재 상태로 명시된 표시를 읽는다. 장치에 인쇄된 선택지나 단독 `ON/OFF` 라벨은 상태의 근거로 쓰지 않는다. `demo-color`는 모의 이미지의 고정된 SW1 램프 ROI와 초록=ON, 빨강=OFF 규약을 사용하는 비교군이다. 조도, 라벨, 스위치 배치가 달라진 현장 이미지에는 이 규칙의 보정이 필요하다.
- 검증 가능한 불일치가 명확하면 MISMATCH, 작업지시서 또는 이미지 근거가 불완전하고 명확한 불일치가 없으면 UNCERTAIN이다. 정상 JSON의 MATCH/OK에만 ALLOW를 기록한다. JSON 실패, 타임아웃, 워커 예외는 모두 LOCK이며, 타임아웃 난 워커는 종료하고 후속 샘플에서 새로 시작한다.

## 결과 해석

| 파일 | 내용 |
|---|---|
| `outputs/summary.csv` | 모델별 전체 및 시나리오별 정확도, 오허용·과차단, 실패 건수, 지연·메모리 |
| `outputs/report.md` | 제안서 표 형식의 요약과 측정 조건 |
| `outputs/predictions.jsonl` | 샘플별 판정, 원시 출력, 오류 상태 및 계측 |
| `outputs/errors.jsonl` | verdict 또는 reason_code가 틀렸거나 추론 및 출력 검증에 실패한 건 |
| `outputs/run_info.json` | 매니페스트·프롬프트 해시, Python·패키지 버전, 모델 리비전·장치·정밀도, 워밍업 및 시작 실패 |

치명적 오허용 비율의 분모는 실제 MISMATCH 또는 UNCERTAIN 건수다. 과차단 비율의 분모는 실제 MATCH 건수다. 해당 클래스가 없으면 N/A다. 비정상 출력 및 타임아웃은 3클래스 정확도의 오답으로 집계한다. 정식 `UNCERTAIN`은 다른 두 클래스와 동일하게 채점한다. 워밍업에는 `dev`만 사용하고 지연 집계에서 제외한다. 각 샘플의 지연은 공통 전처리 이후 두 모델의 고유한 입력 준비와 추론을 포함한다. 단계별 시간은 완료한 요청만 집계하며 전체 시간에는 일정 시간 후 타임아웃된 요청을 포함한다. 모델 초기화와 워커 재시작은 별도 범위다. 모델 시작이나 재시작 실패 시 리포트를 생성하고 종료 코드 2를 반환한다.

PC GPU에서 계측하는 값은 해당 PyTorch 모델의 지연과 텐서 메모리다. 입력 크기와 토큰 제한은 엣지 검증 조건의 일부이며, DX-M1의 4 GB 메모리 적합성은 실기에서 별도로 계측해야 한다.
