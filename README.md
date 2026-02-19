# HAI Deepfake Detection Model
Hecto AI Challenge 2025 – Deepfake Detection

본 저장소는 Hecto AI Challenge 2025 하반기 경진대회에 제출된
딥페이크 탐지 AI 모델의 재현 가능한 코드 및 실행 환경을 포함합니다.

본 프로젝트는 실제 이미지와 다양한 합성·생성 기반 딥페이크 이미지를 구분하는 것을 목표로 하며,
대회 규칙에 맞추어 단일 모델 구조, 프레임 단위 추론, 오프라인 실행 환경을 준수합니다.
--------------------------------------------------

## 0. 실행 환경 준비

본 프로젝트는 로컬 파이썬 가상환경과 Docker 환경 모두에서 실행 가능합니다.
운영진 및 검증자는 두 방식 중 하나를 선택하여 실행할 수 있습니다.

--------------------------------------------------

## 가상환경 빌드 (Python)
```bash
# 1. conda 가상환경 생성
conda create -n HAI python=3.12

# 2. 가상환경 활성화
conda activate HAI

# 3. 프로젝트 env 디렉토리로 이동
cd env

# 4. 필수 라이브러리 설치
pip install -r requirements.txt
```
위 과정이 완료되면 파이썬 가상환경에서 학습 및 추론을 실행할 수 있습니다.

--------------------------------------------------

## 도커 이미지 빌드

Docker 기반 재현을 위해 제출용 Dockerfile을 제공합니다.

```bash
# 1. 프로젝트 루트 디렉토리에서 도커 이미지 빌드
cd HAI
docker build -f env/Dockerfile -t hai_submission
```
도커 이미지 빌드는 최초 1회만 수행하면 됩니다.

--------------------------------------------------

## 추론 방법 (Inference)

본 대회 제출 성능은 **추론 코드(inference.py)** 실행으로 재현됩니다.
추론은 추가 학습 없이 단일 체크포인트를 로드하여 수행합니다.

### 1. 파이썬 가상환경 기반 추론

가상환경이 활성화된 상태에서 프로젝트 루트 디렉토리로 이동 후 실행합니다.
```bash
cd HAI
python inference.py {모델_체크포인트_경로}
```
사용 예시
```bash
python
python inference.py models/best/checkpoints/best.pt
```
### 2. Docker 이미지 기반 추론

Docker 이미지를 사용하여 추론을 수행할 수 있습니다.
```bash
bash
sudo bash inference.sh
```
Docker 추론 스크립트는 내부적으로 inference.py를 실행하며,
인터넷 연결 없이 오프라인 환경에서 동작하도록 구성되어 있습니다.

--------------------------------------------------
--------------------------------------------------

## 1. 핵심 요약 (Quick Start – Inference Only)

운영진 검증 기준 요약

- 최종 추론은 단일 모델 체크포인트 1개만 사용
- 추가 학습 없이 inference.py 실행만으로 결과 재현 가능
- 영상 입력은 프레임 단위 이미지 추론 후 후처리 방식
- Docker 환경에서 인터넷 연결 없이 정상 동작

추론 실행 (로컬)

```python
python inference.py models/best/checkpoints/best.pt
```

추론 실행 (Docker)
```bash
sudo bash inference.sh
```
--------------------------------------------------

## 2. 프로젝트 구조 개요
```
HAI/
├── src/                    모델, 데이터, 학습/추론 로직
│   ├── dataset/            GenD 기반 데이터셋 및 로더 (외부 config 제어)
│   ├── encoders/           Perception Encoder (Meta 공개 코드 기반)
│   ├── engines/            학습/검증 엔진
│   ├── losses/             CE, Aux, SupCon, Align Loss 모듈
│   ├── models/             Feature Extractor + Head 복원
│   ├── heads/              분류 head 정의
│   ├── inference_preprocessor/  얼굴 추출 및 전처리 파이프라인
│   ├── utils/              경로, 체크포인트, 로깅 유틸
│   └── config.py           전역 설정 정의
│
├── train_data/             학습 데이터 (재현용)
├── test_data/              평가 데이터
├── runs/                   학습 결과 및 체크포인트
├── env/                    Docker / requirements
├── train.py                학습 엔트리 포인트
├── inference.py            추론 엔트리 포인트
└── README.md
```
--------------------------------------------------

## 3. 데이터 구성 (구조 요약)

본 대회는 공식 학습 데이터가 제공되지 않으므로,
학습 데이터는 참가자가 직접 수집·구성하였습니다.
모든 데이터는 재현을 위해 그대로 보존되어야 합니다.

학습 데이터 구조 (요약)
```
train_data/
├── FF_youtube/
│   ├── DF/
│   ├── F2F/
│   ├── FaceSwap/
│   ├── FaceShifter/
│   ├── NT/
│   └── real/
├── FF_actor/
│   ├── DFD/
│   └── real/
└── DIFF/
    ├── inpaint/
    └── real/
```
데이터 인덱스(config)
```
config/datasets/
├── FF_youtube/{train,val,test}/*.txt
├── FF_actor/{train,val,test}/*.txt
└── DIFF/{train,val,test}/*.txt
```
각 txt 파일은 이미지 경로 목록을 포함하며,
데이터 로딩 및 split은 코드 수정 없이 config 기반으로 제어됩니다.

--------------------------------------------------

## 4. 모델 및 학습 개요

모델 구조

- Backbone: Perception Encoder (PE-Core-G14-448)
- 구조: Feature Extractor + Classification Head
- 출력: Real / Fake (2-class)

훈련 과정에서 auxiliary head 및 다양한 loss를 사용했으나,
최종 추론 시에는 단일 분류 head만 사용합니다.

--------------------------------------------------

## 5. 훈련 재현 방법

공통 사항

- Python 3.12
- PyTorch 2.5 이상
- CUDA 환경 권장
- DDP 기반 멀티 GPU 학습

본 실험은 4-GPU 환경(batch size = 40)을 기준으로 수행되었습니다.
GPU 수가 다른 환경에서도 실행은 가능하나,
학습 안정성 및 성능 재현을 위해 동일한 배치 크기를 권장합니다.

STEP1 훈련

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun train.py --exp step1_G_linear2
```

또는 Docker

```bash
sudo bash step1_train.sh
```

--------------------------------------------------

## 6. STEP2 훈련 (필수 재현 단계)

STEP2 훈련은 선택 사항이 아니라, 본 제출 결과를 재현하기 위한 필수 단계입니다.
STEP1만 수행한 상태의 모델과 STEP2까지 수행한 최종 재현 모델은 성능 차이가 유의미하게 발생할 수 있으므로,
검증 환경에서 제출 성능을 안정적으로 재현하려면 반드시 STEP2 훈련까지 완료해야 합니다.

즉, 운영진/검증자는 아래 순서를 따라 STEP1 → STEP2를 순차적으로 수행해야 하며,
STEP2는 STEP1 훈련 결과의 체크포인트(지정된 epoch) 로드가 필수입니다.


--------------------------------------------------

## 훈련 재현 방법

해당 훈련에서는 real-fake의 비율 때문에 어느 정도의 batch_size가 필요합니다.
가능하면 4개의 GPU로 훈련해서 배치크기를 똑같이 맞춰주세요. (1장당 10, 총 40)

공통 훈련 방식

1. STEP1은 step1_G_linear2 훈련 config로 다른 수정 없이 진행하면 됩니다.

- 도커이미지
```bash
 sudo bash step1_train.sh
```
- 파이썬 가상환경
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun train.py --exp step1_G_linear2
```

2. STEP2 훈련은 STEP1 훈련 결과의 runs/ 디렉토리에서 체크포인트 중 에포크 10인 파일의 경로를 지정해주셔야 합니다.
   (STEP2는 이 체크포인트를 기반으로 이어서 학습합니다. 경로를 제대로 지정하지 않으면 재현이 불가능합니다.)

- 도커이미지
```bash
sudo bash step2_train.sh
```

- 파이썬 가상환경
```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun train.py --exp step2_G_linear2
```

--------------------------------------------------

## STEP2 재현을 위한 필수 수정 사항 (체크포인트 경로 지정)

STEP2 훈련은 STEP1 결과 체크포인트를 반드시 로드해야 합니다.
따라서 STEP1을 수행한 뒤 생성된 runs/ 결과 폴더에서,
운영진/검증 환경에서 생성된 실제 경로를 기준으로 아래 항목을 수정해야 합니다.

수정 파일

- src/experiments/exp_configs.py

수정 대상 항목

- hai_model_ckpt_path
- cfg_save_path

해당 경로는 사용자 환경에 따라 다를 수 있으므로,
실제 생성된 runs/ 디렉토리명을 기준으로 수정해야 합니다.


--------------------------------------------------

## 훈련 결과 예시 디렉토리

STEP1 수행 후 runs/ 아래에 다음과 같은 폴더가 생성됩니다.
(폴더명은 실행 시각/실험명에 따라 달라질 수 있으며, 아래는 예시입니다.)
```
HAI/
    ...
    train_data/
        ...
    test_data/
        ...
    src/
        ...
    runs/
        PE_L_STEP1_case2_linear2_20260117_174407/    # <- 해당 경로를 복사 "runs/PE_L_STEP1_case2_linear2_20260117_174407"
                plots/
                    auc_curve.png
                    loss_curve.png
                checkpoints/
                    epochs_2.pt
                    epochs_4.pt
                    epochs_6.pt
                    epochs_8.pt
                    epochs_10.pt        # <- STEP2에서 로드할 체크포인트 (예: epoch_10)
                    epochs_12.pt
                config.yaml
                epoch_metrics.csv
                meta.json
```
중요:
- STEP2는 STEP1에서 생성된 체크포인트를 로드해야 하므로,
  runs/ 경로 및 checkpoints/ 내 파일이 반드시 존재해야 합니다.
- 어떤 체크포인트를 사용할지는 exp_configs.py 설정에 의해 결정됩니다.
  (본 문서 예시에선 “에포크 10 체크포인트”를 요구하도록 작성되어 있습니다.)


--------------------------------------------------

## src/experiments/exp_configs.py 수정 예시 (step2_G_linear2)

아래는 src/experiments/exp_configs.py 내 step2_G_linear2 설정에서,
STEP1 체크포인트 경로를 지정하는 부분의 수정 예시입니다.

핵심은 다음 2가지를 운영진 환경의 실제 runs/ 폴더명에 맞춰 수정하는 것입니다.

- hai_model_ckpt_path: STEP1 체크포인트 파일 경로
- cfg_save_path: STEP1 run 폴더 경로

**!!주의사항!!**
절대로 hai_model_ckpt_path 상위 디렉토리에 있는 config.yaml파일 위치를 수정하지마세요!


### before
```python
def step2_G_linear2() -> ExperimentConfig:

    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 1
    PRECISION_BF16 = True
    ..
    # ---- model config ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-G14-448",
        head_type="linear2",
        num_classes=2,
        hai_model_name="PE_G_15_inpaint10k_STEP2_inpaint10k_linear2",
        hai_model_ckpt_path=(
            "runs/PE_G_STEP1_linear2_260123_20260125_142446/checkpoints/epoch_10.pt"        # <--- 수정해야할 부분
        ),
    )
    cfg_save_path = Path(
        "/runs/PE_G_STEP1_linear2_260123_20260125_142446/"                                  # <--- 수정해야할 부분
    )
    ...
    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )
```

### after
```python
def step2_G_linear2() -> ExperimentConfig:
    # ---- runtime ----
    SAVE_DIR = Path("./runs")
    SAVE_EVERY_EPOCHS = 1
    PRECISION_BF16 = True
    ..
    # ---- model config ----
    CFG_STEP = HAIModelConfig(
        encoder_name="PE-Core-G14-448",
        head_type="linear2",
        num_classes=2,
        hai_model_name="PE_G_15_inpaint10k_STEP2_inpaint10k_linear2",
        hai_model_ckpt_path=(
            "runs/PE_L_STEP1_case2_linear2_20260117_174407/checkpoints/epoch_16.pt"             ## 수정 후
        ),
    )
    cfg_save_path = Path(
        "/runs/PE_L_STEP1_case2_linear2_20260117_174407/"                                       ## 수정 후
    )
    ...
    return ExperimentConfig(
        SAVE_DIR=SAVE_DIR,
        SAVE_EVERY_EPOCHS=SAVE_EVERY_EPOCHS,
        PRECISION_BF16=PRECISION_BF16,
        BASE_LR=BASE_LR,
        MIN_LR=MIN_LR,
        WEIGHT_DECAY=WEIGHT_DECAY,
        BETAS=BETAS,
        EPOCHS=EPOCHS,
        EPOCHS_PER_CYCLE=EPOCHS_PER_CYCLE,
        WARMUP_EPOCHS=WARMUP_EPOCHS,
        BATCH_SIZE=BATCH_SIZE,
        NUM_WORKER=NUM_WORKER,
        IMAGE_SIZE=IMAGE_SIZE,
        DATALOADER_CFG=DATALOADER_CFG,
        CFG_STEP=CFG_STEP,
        TRAIN_POLICY_STEP=TRAIN_POLICY_STEP,
        LORA_CFG_STEP=LORA_CFG_STEP,
        LOSS_CFG=LOSS_CFG,
    )

```
--------------------------------------------------

## STEP2 실행 직전 최종 점검 체크리스트

STEP2 실행 전에 아래를 반드시 확인하세요.

1) STEP1이 정상적으로 완료되어 runs/ 아래 결과 폴더가 생성되었는가
2) runs/.../checkpoints/ 아래에 STEP2가 요구하는 체크포인트 파일이 존재하는가
   - 예: epoch_10.pt 또는 epoch_16.pt 등 (exp_configs.py에 지정한 파일명과 일치해야 함)
3) src/experiments/exp_configs.py 에서 다음 두 경로가 실제 생성된 runs/ 폴더명을 가리키는가
   - hai_model_ckpt_path
   - cfg_save_path
4) 위 설정이 맞다면 STEP2를 실행한다
   - 도커이미지: 
   ```bash
   sudo bash step2_train.sh
   ```
   - 파이썬 가상환경: 
   ```bash
   CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun train.py --exp step2_G_linear2
   ```

이 과정을 통해 STEP2까지 포함된 최종 재현 모델을 얻을 수 있으며,
제출 성능과의 편차를 최소화할 수 있습니다.

--------------------------------------------------

## 7. 추론 파이프라인 설명

- 영상 입력 후 프레임 단위 샘플링
- 각 프레임을 독립적인 이미지로 추론
- 시간 정보를 직접 입력으로 사용하는 모델 구조는 사용하지 않음
- 프레임별 결과를 집계하여 최종 결과 산출

이는 대회 규칙의 이미지 단위 입력 처리 요건을 준수합니다.

--------------------------------------------------

## 8. 대회 규칙 준수 사항

- 단일 모델 아키텍처 사용
- 단일 체크포인트 기반 추론
- 프레임 단위 이미지 입력
- 외부 API 및 서버 미사용
- 오프라인 환경 추론 가능
- Docker 기반 재현 가능

--------------------------------------------------

## 9. 참고 사항

- train_data, test_data 디렉토리는 재현을 위해 필수입니다.
- 임의 삭제 또는 구조 변경 시 재현이 불가능할 수 있습니다.
- 각 데이터 디렉토리 내부에 별도의 README를 포함하여 주의사항을 명시하였습니다.