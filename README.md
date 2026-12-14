# 제스처 스마트 조명 (IMU 제스처 인식 AI 기반 조명 컨트롤러)

손목에 찬 Arduino Nano 33 BLE Sense Rev2 의 내장 IMU 로 손짓 3가지를 **보드 위에서** 실시간으로 인식해 조명을 제어합니다.

| 제스처 | 동작 | 조명 (보드 내장 RGB LED) |
|---|---|---|
| circle | 손목을 시계 방향으로 한 바퀴 | ON / OFF |
| swipe | 손을 왼쪽에서 오른쪽으로 빠르게 | 색상 순환 (웜 → 쿨 → 빨강 → 초록 → 파랑) |
| lift | 팔을 아래에서 위로 들어올림 | 밝기 +25% (100% 다음은 25%), 자동 밝기 해제 |
| negative | 정지·걷기·타이핑·컵 들기 등 | 변화 없음 |

외부 부품 없이 보드만으로 동작합니다. 조명은 보드의 내장 RGB LED 로 표현하고, 추가 기능은 두 가지입니다.

1. **타 센서 활용 (조도 센서 자동 밝기)**: Sense 보드에 내장된 APDS9960 조도 센서로 주변 밝기를 0.5초마다 재서, 어두울수록 조명을 밝게 합니다(4단계). lift 제스처로 밝기를 직접 바꾸면 수동 모드가 되고, 대시보드의 '자동 밝기' 버튼으로 다시 켭니다.
2. **타 기기 연동 (BLE 웹 대시보드)**: Web Bluetooth 로 인식 결과, 조명 상태, 조도를 실시간 표시하고 로그를 남깁니다. 버튼으로 보드를 원격 제어(ON/OFF, 색, 밝기, 자동 밝기)하고, 보드 실측 10회 집계도 합니다.

(선택) NeoPixel 링과 부저가 있으면 `gesture.ino` 의 `USE_NEOPIXEL`, `USE_BUZZER` 를 1로 바꿔 함께 쓸 수 있습니다. 이때는 카메라 실드를 빼야 합니다(D3·D6 핀이 겹침).

---

## 폴더 구조

```
22150004_김영기_src/
├── README.md                    # 이 파일
├── 1_data_collect/
│   ├── collect/collect.ino      # IMU 데이터 수집 스케치 (25Hz × 128샘플)
│   ├── collect_serial.py        # (참고용) pyserial 수집 스크립트
│   └── collector.html           # (참고용) Web Serial 수집 페이지
├── 2_train/
│   ├── train.ipynb              # 학습 → 평가 → int8 양자화 → model.h/.cc 생성 (Colab)
│   └── data/{circle,swipe,lift,negative}/output_{제스처}_{사람}.txt
├── 3_deploy/
│   └── gesture/
│       ├── gesture.ino          # 실시간 추론 + 내장 RGB LED + 조도 자동 밝기 + BLE
│       ├── model.h              # train.ipynb 가 생성
│       └── model.cc             # train.ipynb 가 생성
└── 4_dashboard/
    └── dashboard.html           # BLE 웹 대시보드
```

아두이노 IDE 는 스케치 파일과 이름이 같은 폴더 안에 있어야 열 수 있습니다. 그래서 `collect/collect.ino`, `gesture/gesture.ino` 처럼 폴더를 한 단계 두었습니다.

---

## 준비물

**하드웨어**
- Arduino Nano 33 BLE Sense Rev2와 USB 케이블 (이것만 있으면 됩니다)
- 손목 밴드나 벨크로(보드를 손목에 고정)
- (선택) WS2812 NeoPixel 링(12구) + 330Ω 저항, 피에조 부저

**(선택) 배선** — 기본 구성에서는 필요 없습니다

| 부품 | 보드 핀 | 비고 |
|---|---|---|
| NeoPixel DIN | D6 | 330Ω 저항을 거쳐 연결 |
| NeoPixel 5V / GND | VUSB(5V) / GND | 보드 뒷면 VUSB 점퍼가 붙어 있어야 5V 출력. 안 되면 3.3V 로도 대부분 동작 |
| 부저 (+) / (−) | D3 / GND | |
| (선택) 버튼 | D2 / GND | 수집할 때 시작 버튼. 내부 풀업 사용 |

**소프트웨어** (아두이노 IDE 2.x)
- 보드: *Arduino Mbed OS Nano Boards* → **Arduino Nano 33 BLE**
- 라이브러리 매니저에서 설치할 것:
  - Arduino_BMI270_BMM150 (1.1.0 이상)
  - ArduinoBLE
  - Arduino_APDS9960 (조도 센서)
  - Adafruit NeoPixel (`USE_NEOPIXEL 1` 일 때만)
- TensorFlow Lite: **수업에서 배포한 Rev2용 Arduino_TensorFlowLite ZIP** (13주차 안내대로 기존 것을 지우고 ZIP 추가)
- PC 수집 스크립트: Python 3 + `pip install pyserial`
- 학습: Google Colab (설치 필요 없음)

---

## 실행 순서

### 1단계 · 데이터 수집

실제로 사용한 방법은 **아두이노 IDE 시리얼 모니터 복사** 방식입니다. (사용 PC에서는 IDE 시리얼 모니터 외의 프로그램이 보드 데이터를 받지 못해 `collect_serial.py`·`collector.html` 은 참고용으로만 남겨 두었습니다.)

1. 보드에 카메라 실드가 끼워져 있으면 D2 핀 충돌을 피하려고 `collect.ino` 의 `USE_BUTTON` 을 0 으로 둡니다(기본값).
2. `1_data_collect/collect/collect.ino` 를 업로드하고 시리얼 모니터(115200)를 엽니다. `# READY` 가 보이면 정상입니다.
3. 입력칸에 `b` 를 넣고 Enter 를 누르면 5번 연속 기록합니다(`r` 은 1번). 빨간 LED 카운트다운 뒤 **초록 LED가 켜지면** 제스처를 1번 하고, 나머지 시간은 끝 자세로 멈춥니다.
4. 출력을 통째로 복사해 `2_train/data/{제스처}/output_{제스처}_{이름}.txt` 끝에 붙여 넣습니다. `#` 안내 줄, 타임스탬프, 실수로 두 번 붙인 시도는 노트북이 자동으로 지웁니다.

**실제 수집량 (중복 제거 후)**: circle 61 · swipe 80 · lift 40 · negative 85 = 266회 (1인)

| 클래스 | 수집 요령 |
|---|---|
| circle | 손목을 시계 방향으로 크게, 약 3초에 한 바퀴 |
| swipe | 손등이 위, 손목을 곧게 편 자세에서 왼쪽→오른쪽으로 곧게 민 뒤 멈춤 |
| lift | 팔을 아래에서 위로 곧게 들어올리고 위에서 멈춤 |
| negative | 정지·컵 들기·머리 긁기·휴대폰 집기 같은 일상 동작 + **팔 내리기·손 되돌리기 같은 복귀 동작** |

복귀 동작을 negative 에 넣지 않으면, 제스처 뒤 팔을 내리는 동작이 swipe 로 잘못 인식됩니다(보드 실측으로 확인).

### 2단계 · 학습과 양자화 (Colab)

1. `2_train/data` 폴더를 `data.zip` 으로 압축합니다.
2. `train.ipynb` 를 Colab 에 올리고 **런타임 → 모두 실행** 을 누릅니다. 업로드 창이 뜨면 `data.zip` 을 선택하세요.
3. 끝나면 `train_outputs.zip` 이 내려받아집니다. 안에 든 `model.h`, `model.cc` 를 `3_deploy/gesture/` 에 넣습니다. 그래프 PNG 파일들은 보고서와 발표에 씁니다.
4. **파일 → 다운로드 → .ipynb** 로 출력이 남은 노트북을 저장해 `2_train/train.ipynb` 에 덮어씁니다. 출력 셀이 없으면 성능 증거로 인정되지 않을 수 있습니다.

노트북 출력에서 발표·보고서에 옮길 값은 다음과 같습니다.
- 데이터 규모 표 → 발표 7번 슬라이드
- `model.summary()` 의 총 파라미터 수 → 9번
- 학습 곡선, 검증·테스트 정확도, 테스트 loss → 10번
- 혼동행렬, 가장 많이 헷갈린 쌍 → 11번
- float32 / int8 크기·정확도 비교 표 → 12번

### 3단계 · 보드 배포

1. `3_deploy/gesture/gesture.ino` 를 열어 업로드합니다. 같은 폴더에 `model.h` 와 `model.cc` 가 있어야 합니다.
2. 시리얼 모니터에 `# READY` 가 나온 뒤 제스처를 하면 `>>> 인식: circle (p=0.95)` 처럼 표시되고 조명이 바뀝니다.
3. 움직일 때마다 `infer=xx ms | circle=0.xx ...` 줄이 찍힙니다. 이 추론 시간을 보고서에 씁니다. `USE_INT8_MODEL` 을 `0` 으로 바꿔 다시 업로드하면 float32 모델의 보드 추론 시간도 잴 수 있습니다(12번 슬라이드).

**인식이 잘 안 될 때 조정할 값** (`gesture.ino` 맨 위 [0] 설정값)

| 증상 | 조정 |
|---|---|
| 제스처를 해도 반응이 없음 | 시리얼 확률을 보고 그 제스처의 `CLASS_THRESHOLD` 값을 낮춥니다(0.6 아래는 비추천). 확률이 계속 낮으면 해당 제스처 데이터를 더 모으세요 |
| 일상 동작에 잘못 반응함 | `CLASS_THRESHOLD`·`MARGIN` 을 높이거나 `REQUIRED_CONSECUTIVE` 를 3으로 올리고, negative 데이터를 더 모읍니다 |
| 한 번 했는데 두 번 인식됨 | `COOLDOWN_SAMPLES` 를 늘립니다(50 = 2초, 기본값) |
| `infer=` 줄이 아예 안 나옴 | 움직임 감지가 안 된 것입니다. `MOTION_THRESHOLD_MG` 를 낮춥니다 |
| 자동 밝기가 잘 안 바뀜 | 시리얼의 `"lux":` 값을 보고 `AMBIENT_DARK`·`AMBIENT_DIM`·`AMBIENT_NORMAL` 기준값을 시연 장소에 맞춥니다 |

**조도 센서 자동 밝기 확인**: 업로드 직후 시리얼에 `# 조도 센서(APDS9960) 준비` 가 나옵니다. 보드 윗면 센서를 손으로 가리면 몇 초 안에 `# 자동 밝기: lux=.. → 100%` 가 찍히고 LED 가 밝아집니다.

### 4단계 · BLE 대시보드

1. 보드가 켜져 있는 상태에서 PC 의 Chrome 이나 Edge 로 `4_dashboard/dashboard.html` 을 엽니다.
   - 파일로 열어서 연결이 안 되면 그 폴더에서 `python -m http.server 8000` 을 실행한 뒤 `http://localhost:8000/dashboard.html` 로 접속합니다.
   - 안드로이드 Chrome 에서도 됩니다. iPhone 은 Safari 가 Web Bluetooth 를 지원하지 않습니다.
2. **보드 연결** 을 누르고 `GestureLight` 를 선택합니다.
3. 제스처를 하면 조명 그림, 마지막 인식 결과, 로그가 바로 바뀝니다. 버튼으로 보드를 원격 제어할 수도 있습니다.
4. **보드 실측** 패널에서 시험할 동작을 고르고 10번 수행합니다. 반응이 없으면 **반응 없음 +1** 을 누르세요. 표가 17번 슬라이드의 성공 횟수가 됩니다. **CSV 저장** 으로 보고서용 기록을 받을 수 있습니다.

---

## 설계 요약

- **입력**: 가속도 x·y·z, 25Hz × 128샘플(약 5초). 수업 Magic Wand 모델과 같은 크기입니다.
- **샘플링**: 수집과 추론 모두 "40ms마다 최신 값 1개"라는 시간 기준을 씁니다. 100Hz 에서 4개 중 1개를 취하는 것과 같은 효과입니다. 추론하는 동안 루프가 잠깐 멈춰도 샘플 간격이 틀어지지 않고, 학습 데이터와 보드 입력의 시간 간격이 일치합니다.
- **전처리(자세 성분 제거 + 정규화)**: 창(128샘플)마다 축별 평균을 빼서 손목 기울기(중력) 영향을 없앤 뒤 -2g~+2g → 0~1 로 바꿉니다. 처음엔 원래 값(-4g~+4g)을 썼는데, 보드에서 circle 이 swipe 로 인식되고 가만히 있어도 swipe 확률이 0.5 정도 나와서 바꿨습니다. 학습과 보드에서 같은 식을 씁니다(`model.h` 의 `GESTURE_REMOVE_MEAN`·상수 공유).
- **모델**: Conv2D(8) → MaxPool → Conv2D(16) → MaxPool → Dense(16) → Dense(4). 각 Conv 뒤에 BatchNorm 을 넣었는데, 입력값이 0.5 근처에 몰려 있어도 학습이 빨리 수렴하게 하기 위해서입니다. 변환할 때 Conv 에 합쳐지므로 보드 연산은 늘지 않습니다.
- **증강**: 시간 이동 ±100샘플(제스처가 막 끝나 창 끝에 있어도 맞히도록), 크기 ×0.8~1.2, 회전 ±10°, 노이즈를 넣고 정지 상태 negative 를 합성합니다. 증강은 학습셋에만 적용합니다.
- **양자화**: 대표 데이터셋 200개로 보정한 int8 전체 정수 양자화입니다. 배치 1로 고정해 변환하기 때문에 모델 연산이 CONV_2D, MAX_POOL_2D, RESHAPE, FULLY_CONNECTED, SOFTMAX 다섯 개뿐입니다. 수업 라이브러리에서도 동작하는 구성입니다.
- **판정**(Magic Wand 의 gesture_predictor 방식):
  1. 최근 5초 안에 움직임이 있을 때만 0.32초마다 추론합니다.
  2. 최고 확률이 0.8 이상이고 같은 결과가 2회 연속 나와야 인정합니다.
  3. 인정한 뒤에는 버퍼를 현재 자세로 채우고 1초 쉬어서 중복 인식을 막습니다.
- **BLE**: 상태는 8바이트 Notify 로 보냅니다(순번, 제스처, 확률, ON/OFF, 색, 밝기, 추론 ms). BLE 기본 패킷 20바이트 안에 확실히 들어가도록 JSON 대신 이진 형식을 썼고, 대시보드가 발표자료의 JSON 모양으로 바꿔 보여줍니다. 명령은 1바이트 Write 입니다(1 ON/OFF, 2 색, 3 밝기).

## 참고 자료
- 지능형 IoT 응용 13~14주차 강의자료 (Magic Wand 예제 분석, 사용자 데이터 학습)
- TensorFlow Lite for Microcontrollers — magic_wand 예제 (Apache License 2.0)
- Arduino_BMI270_BMM150, ArduinoBLE, Adafruit_NeoPixel 라이브러리 예제
- MDN Web Bluetooth API 문서
