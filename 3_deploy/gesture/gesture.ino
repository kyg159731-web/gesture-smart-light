/*
 * ============================================================================
 *  gesture.ino  —  제스처 스마트 조명 프로젝트 · 3단계: 보드 위 실시간 추론
 * ============================================================================
 *  보드 : Arduino Nano 33 BLE Rev2
 *  기능 : 내장 IMU 가속도 → CNN(TFLite Micro, int8) 추론 → 조명 상태 변경
 *         · circle(원 그리기)     → 조명 ON / OFF
 *         · swipe(좌→우 스와이프) → 색상 모드 변경 (웜·쿨·빨강·초록·파랑)
 *         · lift(들어올리기)      → 밝기 +25% (100% 다음은 25%)
 *         · negative(일상 동작)   → 무시
 *  조명 출력 : 보드 내장 RGB LED (외부 부품 없이 동작)
 *             + 선택: NeoPixel 링(12구, D6)·피에조 부저(D3) — 부품이 있으면 USE_NEOPIXEL/USE_BUZZER 를 1로
 *  추가 기능 ① 타 센서 활용 : 내장 APDS9960 조도 센서로 주변 밝기를 재서
 *                             '자동 밝기' (어두울수록 밝게) — Nano 33 BLE Sense 보드에 내장
 *  추가 기능 ② 타 기기 연동 : BLE GATT 로 인식 결과·조명 상태·조도를 Notify,
 *                             웹 대시보드(Web Bluetooth)에서 표시·역방향 제어(Write)
 *
 *  [필요 라이브러리]  (아두이노 IDE 라이브러리 매니저 / 수업 배포 ZIP)
 *   - Arduino_BMI270_BMM150 (1.1.0 이상)
 *   - 수업에서 배포한 Rev2용 Arduino_TensorFlowLite ZIP
 *   - ArduinoBLE
 *   - Arduino_APDS9960 (조도 센서)
 *   - Adafruit NeoPixel (USE_NEOPIXEL 1 일 때만 필요)
 *
 *  [같은 폴더에 있어야 하는 파일]
 *   - model.h / model.cc : 2단계 train.ipynb 가 만들어 준 파일
 *
 *  [참고 출처]
 *   - 지능형 IoT 응용 13~14주차 강의자료 (Magic Wand 예제 구조: 가속도계 핸들러 →
 *     TFLite 인터프리터 → 제스처 예측기 → 출력 핸들러)
 *   - TensorFlow Lite for Microcontrollers magic_wand 예제 (Apache 2.0)
 *   - ArduinoBLE 예제 LED / BatteryMonitor, Adafruit_NeoPixel 예제 simple
 *   - Arduino_APDS9960 예제 ColorSensor
 * ============================================================================
 */

#include <Arduino_BMI270_BMM150.h>
#include <ArduinoBLE.h>
#include <Arduino_APDS9960.h>

// ----- 선택 부품 스위치 -----
// NeoPixel 링·부저가 없으면 0 (기본). 있으면 1로 바꾸고 D6·D3 에 연결한다.
// (카메라 실드를 끼운 상태에서는 D3·D6 이 카메라 핀과 겹치므로 실드를 빼고 쓸 것)
#define USE_NEOPIXEL 0
#define USE_BUZZER   0
#if USE_NEOPIXEL
#include <Adafruit_NeoPixel.h>
#endif

// ----- TensorFlow Lite Micro -----
// 수업용 Rev2 ZIP(Arduino_TensorFlowLite)은 <TensorFlowLite.h> 를 쓴다.
// 라이브러리 매니저의 Chirale_TensorFlowLite 를 쓴다면 아래 줄을
// #include <Chirale_TensorFlowLite.h> 로 바꾼다.
#include <TensorFlowLite.h>
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"
// 구버전(수업 ZIP)은 인터프리터에 ErrorReporter 를 넘겨야 하고, 신버전은 이 헤더가 없다.
// 헤더가 있는지로 버전을 구분해 두 버전 모두에서 컴파일되게 한다.
#if __has_include("tensorflow/lite/micro/micro_error_reporter.h")
#include "tensorflow/lite/micro/micro_error_reporter.h"
#define TFLM_USE_ERROR_REPORTER 1
#endif

#include "model.h"   // train.ipynb 가 생성: 모델 배열, 라벨, 정규화 상수

// ============================================================================
// [0] 설정값 — 시연하며 조정할 값은 모두 여기에 모았다
// ============================================================================
// 1 = int8 양자화 모델(기본), 0 = float32 모델. 바꿔서 업로드하면 보드 추론 시간 비교 가능
#define USE_INT8_MODEL 1
// 1 = 추론할 때마다 4개 클래스 확률을 시리얼에 출력 (임계값 조정·보고서용)
#define DEBUG_PRINT_EVERY_INFERENCE 1

// 판정 임계값: 최고 확률이 이 값 이상일 때만 인정 → 애매한 동작은 무시해 오작동 방지
// 제스처마다 따로 둔다 (순서: circle, swipe, lift, negative). 잘 안 되는 제스처만 0.1씩 낮춰 본다.
// (평균 제거 모델 전에는 swipe 확률이 0.55~0.75 로 낮아 0.6 까지 낮췄었다. 평균 제거 모델은
//  모두 0.8 로 보드 흐름을 시뮬레이션했을 때 테스트 제스처 33/37 인식, 정지 상태 오작동 0/226)
const float CLASS_THRESHOLD[4] = {0.80f, 0.80f, 0.80f, 1.00f};
// 1등 확률이 2등보다 이만큼은 커야 인정 (애매하게 둘 사이에서 갈리는 경우 무시)
const float MARGIN = 0.20f;
// 같은 결과가 몇 번 연속 나와야 인정할지. 2회 = 약 0.3초 동안 일관된 판단
const int   REQUIRED_CONSECUTIVE = 2;
// 몇 샘플마다 추론할지. 8샘플 = 0.32초. 너무 잦으면 CPU·BLE 응답이 느려지고, 너무 드물면 반응이 늦다
const int   INFER_STRIDE         = 8;
// 인식 후 쉬는 샘플 수. 50샘플 = 2초. 한 동작이 여러 번 인식되는 것을 막고,
// 이 2초 안에 한 '복귀 동작'(팔 내리기, 손 되돌리기)은 끝날 때 버퍼에서 지워 무시한다.
// (처음엔 25 = 1초였는데, 보드 실측에서 lift 뒤 팔을 내리는 동작이 swipe 로 인식되어 늘렸다)
const int   COOLDOWN_SAMPLES     = 50;
// 동작 감지 임계값(mg). 가속도 크기가 중력(1000mg)에서 이만큼 벗어나거나,
// 직전 샘플과의 변화량 합이 이만큼 크면 '움직임 있음'으로 본다.
// 가만히 있을 때는 추론을 건너뛰어 전력·오인식을 줄인다.
const float MOTION_THRESHOLD_MG  = 250.0f;

// 25Hz 샘플링: 40ms 마다 가장 최근 가속도 1개 저장 (collect.ino 와 동일한 방식)
const unsigned long SAMPLE_PERIOD_US = 40000;

// 하드웨어 핀
const int NEOPIXEL_PIN   = 6;    // NeoPixel 데이터선 (330Ω 저항 거쳐 연결)
const int NEOPIXEL_COUNT = 12;   // 링의 LED 개수
const int BUZZER_PIN     = 3;    // 피에조 부저 (+) → D3, (-) → GND

// 자동 밝기(조도 센서): 몇 ms 마다 잴지, 조도(clear 채널) 기준값
// 값이 작을수록 어둡다. 기준값은 시연 장소에서 시리얼의 'lux=' 출력을 보고 조정한다.
const unsigned long AMBIENT_PERIOD_MS = 500;
const int AMBIENT_DARK   = 40;    // 이보다 어두우면 100%
const int AMBIENT_DIM    = 150;   // 이보다 어두우면 75%
const int AMBIENT_NORMAL = 600;   // 이보다 어두우면 50%, 그 이상(밝은 방)이면 25%

// TFLite Micro 가 모델 계산에 쓰는 작업 메모리. float 모델의 가장 큰 중간값
// (128×3×8 float = 12KB)을 넉넉히 담도록 40KB. int8 모델은 훨씬 적게 쓴다.
constexpr int kTensorArenaSize = 40 * 1024;
alignas(16) static uint8_t tensor_arena[kTensorArenaSize];

// ============================================================================
// [1] 전역 객체·상태
// ============================================================================
#if USE_NEOPIXEL
Adafruit_NeoPixel strip(NEOPIXEL_COUNT, NEOPIXEL_PIN, NEO_GRB + NEO_KHZ800);
#endif

namespace {
#ifdef TFLM_USE_ERROR_REPORTER
tflite::MicroErrorReporter micro_error_reporter;
#endif
const tflite::Model*      tfl_model   = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor*             input       = nullptr;
TfLiteTensor*             output      = nullptr;
}

// 링버퍼: 최근 128개 가속도(mg). head 는 다음에 쓸 위치
float ringBuf[kSeqLength][kNumAxes];
int   head = 0;
int   samplesStored = 0;          // 버퍼가 다 찼는지 확인용 (최대 kSeqLength)
int   samplesSinceInfer = 0;
int   samplesSinceMotion = 1000;  // 마지막 움직임 이후 지난 샘플 수
int   cooldown = 0;
float latest[3] = {0, 0, 1000};   // IMU 에서 읽은 가장 최근 값(mg)
float prevSample[3] = {0, 0, 1000};
unsigned long nextSampleUs = 0;

int   lastLabel = -1;             // 직전 추론 결과 (연속 일치 확인용)
int   streak = 0;
unsigned long lastInferUs = 0;    // 마지막 추론 시간(µs)

// 조명 상태
bool  lightOn  = false;
int   colorIdx = 0;               // 0 웜화이트, 1 쿨화이트, 2 빨강, 3 초록, 4 파랑
int   levelIdx = 1;               // 밝기 단계 0~3 → 25/50/75/100%
const uint8_t COLORS[][3] = {{255, 147, 41}, {201, 226, 255}, {255, 0, 0}, {0, 255, 0}, {0, 0, 255}};
const char*   COLOR_NAMES[] = {"WARM", "COOL", "RED", "GREEN", "BLUE"};
const int     NUM_COLORS = 5;
const int     LEVELS[] = {25, 50, 75, 100};

// 자동 밝기 상태
bool  ambientOk  = false;         // 조도 센서가 있는지 (Sense 보드가 아니면 false)
bool  autoLevel  = true;          // true = 조도 센서로 밝기 자동 결정, lift 제스처를 하면 수동으로 전환
int   ambient    = 0;             // 최근 조도(clear 채널, 평균)
unsigned long nextAmbientMs = 0;

// 라벨 번호 (model.cc 의 kGestureLabels 순서와 같다: circle, swipe, lift, negative)
const int LABEL_CIRCLE = 0, LABEL_SWIPE = 1, LABEL_LIFT = 2, LABEL_NEGATIVE = 3;
const uint8_t SOURCE_REMOTE = 255;   // BLE 패킷에서 '대시보드 버튼으로 바뀜'을 뜻하는 값

// ============================================================================
// [2] BLE GATT 정의
//  서비스 1개, 특성 2개
//   - status (Read/Notify, 11바이트): 이벤트마다 전송
//       [0] 순번  [1] 제스처 번호(255=원격 제어·상태 동기화)  [2] 확률×100  [3] 조명 ON(1)/OFF(0)
//       [4] 색상 번호  [5] 밝기(%)  [6..7] 추론 시간(ms, little-endian)
//       [8] 자동 밝기(1)/수동(0)  [9..10] 조도(clear, little-endian, 센서 없으면 0xFFFF)
//     → JSON 문자열 대신 바이트로 보낸 이유: BLE 기본 패킷(20바이트)에 확실히 들어가
//       기기·브라우저에 상관없이 잘리지 않는다. 대시보드가 JSON 으로 바꿔 표시한다.
//   - command (Write, 1바이트): 대시보드 버튼 → 1 ON/OFF, 2 색상, 3 밝기, 4 자동 밝기 켜기/끄기
// ============================================================================
BLEService        lightService("19b10010-e8f2-537e-4f6c-d104768a1214");
BLECharacteristic statusChar ("19b10011-e8f2-537e-4f6c-d104768a1214", BLERead | BLENotify, 11);
BLEByteCharacteristic commandChar("19b10012-e8f2-537e-4f6c-d104768a1214", BLEWrite | BLEWriteWithoutResponse);
uint8_t blePacketSeq = 0;

// ============================================================================
// [3] 부저: 멈추지 않는(non-blocking) 효과음 재생기
//  delay() 로 음을 끊으면 그동안 IMU 샘플을 놓친다. 그래서 음 목록을 두고
//  loop() 가 돌 때마다 "다음 음 차례인가"만 확인해 재생한다.
// ============================================================================
struct Note { int freq; int ms; };
const Note SND_ON[]   = {{523, 90}, {784, 140}};             // 도-솔 (켜짐)
const Note SND_OFF[]  = {{784, 90}, {523, 140}};             // 솔-도 (꺼짐)
const Note SND_SWIPE[] = {{1047, 80}};                        // 짧은 1음
const Note SND_LIFT[] = {{523, 60}, {659, 60}, {784, 60}, {1047, 100}};  // 상승음
const Note SND_BOOT[] = {{659, 80}, {988, 120}};
const Note* melody = nullptr;
int melodyLen = 0, melodyPos = 0;
unsigned long nextNoteMs = 0;

void playSound(const Note* notes, int len) {
  melody = notes; melodyLen = len; melodyPos = 0; nextNoteMs = millis();
}
void updateSound() {
#if USE_BUZZER
  if (!melody || millis() < nextNoteMs) return;
  if (melodyPos >= melodyLen) { noTone(BUZZER_PIN); melody = nullptr; return; }
  tone(BUZZER_PIN, melody[melodyPos].freq, melody[melodyPos].ms);
  nextNoteMs = millis() + melody[melodyPos].ms + 20;   // 음 사이 20ms 쉼
  melodyPos++;
#else
  melody = nullptr;                             // 부저가 없으면 재생하지 않음
#endif
}
#define PLAY(arr) playSound(arr, sizeof(arr) / sizeof(arr[0]))

// ============================================================================
// [4] 조명 출력 (내장 RGB LED + 선택 NeoPixel) + BLE 상태 전송
// ============================================================================
void showLight() {
  // 밝기는 색상 값에 비율을 곱해서 적용한다 (setBrightness 를 반복 호출하면 색이 손상될 수 있어서)
  int pct = lightOn ? LEVELS[levelIdx] : 0;
  int r = COLORS[colorIdx][0] * pct / 100;
  int g = COLORS[colorIdx][1] * pct / 100;
  int b = COLORS[colorIdx][2] * pct / 100;
  // 내장 RGB LED: LOW 일 때 켜지는(active-low) 구조라 255 - 값 으로 PWM 출력
  analogWrite(LEDR, 255 - r);
  analogWrite(LEDG, 255 - g);
  analogWrite(LEDB, 255 - b);
#if USE_NEOPIXEL
  uint32_t c = strip.Color(r, g, b);
  for (int i = 0; i < NEOPIXEL_COUNT; i++) strip.setPixelColor(i, c);
  strip.show();
#endif
}

void sendStatus(uint8_t gesture, float prob) {
  uint16_t ms = (uint16_t)(lastInferUs / 1000);
  uint16_t amb = ambientOk ? (uint16_t)ambient : 0xFFFF;
  uint8_t pkt[11] = {blePacketSeq++, gesture, (uint8_t)(prob * 100 + 0.5f),
                    (uint8_t)lightOn, (uint8_t)colorIdx, (uint8_t)LEVELS[levelIdx],
                    (uint8_t)(ms & 0xFF), (uint8_t)(ms >> 8),
                    (uint8_t)(autoLevel && ambientOk), (uint8_t)(amb & 0xFF), (uint8_t)(amb >> 8)};
  statusChar.writeValue(pkt, sizeof(pkt));   // 연결된 대시보드가 있으면 Notify 로 전달됨
}

// 시리얼에도 발표자료의 JSON 형식으로 남긴다 (보고서 캡처용)
void printStatusJson(const char* g, float p) {
  Serial.print("{\"g\":\""); Serial.print(g);
  Serial.print("\",\"p\":"); Serial.print(p, 2);
  Serial.print(",\"light\":\""); Serial.print(lightOn ? "ON" : "OFF");
  Serial.print("\",\"color\":"); Serial.print(colorIdx);
  Serial.print(",\"lv\":"); Serial.print(LEVELS[levelIdx]);
  Serial.print(",\"auto\":"); Serial.print((autoLevel && ambientOk) ? "true" : "false");
  Serial.print(",\"lux\":"); Serial.print(ambientOk ? ambient : -1);
  Serial.println("}");
}

// ============================================================================
// [5] 출력 핸들러: 판정된 제스처 → 조명 상태 변경 → NeoPixel·부저·BLE
//  (Magic Wand 의 output_handler 에 해당)
// ============================================================================
void applyGesture(int label, float prob, uint8_t source) {
  if (label == LABEL_CIRCLE) {
    lightOn = !lightOn;                         // 원: 켜기/끄기 토글
    if (lightOn) PLAY(SND_ON); else PLAY(SND_OFF);
  } else if (label == LABEL_SWIPE) {
    colorIdx = (colorIdx + 1) % NUM_COLORS;     // 스와이프: 다음 색
    lightOn = true;                             // 꺼져 있으면 켜서 바뀐 색을 바로 보여줌
    PLAY(SND_SWIPE);
  } else if (label == LABEL_LIFT) {
    levelIdx = (levelIdx + 1) % 4;              // 들어올리기: 25→50→75→100→25 %
    autoLevel = false;                          // 직접 밝기를 바꾸면 자동 밝기는 꺼진다
    lightOn = true;
    PLAY(SND_LIFT);
  } else {
    return;                                     // negative 는 아무것도 하지 않음
  }
  showLight();
  sendStatus(source, prob);
  printStatusJson(source == SOURCE_REMOTE ? "REMOTE" : kGestureLabels[label], prob);
}

// ============================================================================
// [5-2] 추가 기능 ①: 조도 센서 자동 밝기
//  APDS9960 의 clear(전체 밝기) 값을 0.5초마다 읽어 이동평균을 내고,
//  어두울수록 조명 밝기 단계를 올린다. 단계가 바뀔 때만 조명·BLE 를 갱신한다.
// ============================================================================
int levelFromAmbient(int a) {
  if (a < AMBIENT_DARK)   return 3;   // 100%
  if (a < AMBIENT_DIM)    return 2;   // 75%
  if (a < AMBIENT_NORMAL) return 1;   // 50%
  return 0;                           // 25%
}

void updateAmbient() {
  if (!ambientOk || millis() < nextAmbientMs) return;
  nextAmbientMs = millis() + AMBIENT_PERIOD_MS;
  if (!APDS.colorAvailable()) return;
  int r, g, b, c;
  APDS.readColor(r, g, b, c);
  // 이동평균(새 값 30%): 손 그림자 같은 순간 변화로 밝기가 깜빡이지 않게
  ambient = (ambient == 0) ? c : (ambient * 7 + c * 3) / 10;

  static int lastSent = -1;
  bool changed = false;
  if (autoLevel) {
    int lv = levelFromAmbient(ambient);
    if (lv != levelIdx) {
      levelIdx = lv; changed = true;
      showLight();
      Serial.print("# 자동 밝기: lux="); Serial.print(ambient);
      Serial.print(" → "); Serial.print(LEVELS[levelIdx]); Serial.println("%");
    }
  }
  // 대시보드 조도 표시용: 값이 10% 이상 바뀌었거나 밝기 단계가 바뀌면 상태를 보낸다
  if (changed || lastSent < 0 || abs(ambient - lastSent) > max(5, lastSent / 10)) {
    lastSent = ambient;
    sendStatus(SOURCE_REMOTE, 0);   // 확률 0 = 상태 동기화 (대시보드 로그에는 안 남음)
  }
}

// ============================================================================
// [6] 모델 준비 (TFLite Micro)
// ============================================================================
void setupModel() {
#if USE_INT8_MODEL
  tfl_model = tflite::GetModel(g_model_int8);
  Serial.print("# model: int8, size = "); Serial.print(g_model_int8_len);
#else
  tfl_model = tflite::GetModel(g_model_float);
  Serial.print("# model: float32, size = "); Serial.print(g_model_float_len);
#endif
  Serial.println(" bytes");

  // 모델에 들어 있는 연산만 등록한다 (전체 등록보다 플래시를 훨씬 적게 씀).
  // train.ipynb 의 "int8 모델 연산" 출력과 같아야 한다.
  static tflite::MicroMutableOpResolver<5> resolver;
  resolver.AddConv2D();
  resolver.AddMaxPool2D();
  resolver.AddReshape();          // Flatten 이 RESHAPE 로 변환됨
  resolver.AddFullyConnected();
  resolver.AddSoftmax();

#ifdef TFLM_USE_ERROR_REPORTER
  static tflite::MicroInterpreter static_interpreter(
      tfl_model, resolver, tensor_arena, kTensorArenaSize, &micro_error_reporter);
#else
  static tflite::MicroInterpreter static_interpreter(
      tfl_model, resolver, tensor_arena, kTensorArenaSize);
#endif
  interpreter = &static_interpreter;

  // 텐서 메모리 배정. 실패하면 arena 가 작거나 연산이 빠진 것이므로 멈춰서 바로 알 수 있게 한다
  if (interpreter->AllocateTensors() != kTfLiteOk) {
    Serial.println("# ERROR: AllocateTensors 실패 (kTensorArenaSize 를 늘리거나 연산 등록 확인)");
    while (1) {}
  }
  input  = interpreter->input(0);
  output = interpreter->output(0);
  Serial.print("# tensor arena = "); Serial.print(kTensorArenaSize / 1024); Serial.println(" KB");
}

// ============================================================================
// [7] 가속도계 핸들러: 25Hz 샘플링 + 동작 감지
// ============================================================================
// 새 샘플을 저장했으면 true
bool sampleImu() {
  float x, y, z;
  // 100Hz 로 들어오는 값을 계속 읽어 '가장 최근 값'만 유지
  if (IMU.accelerationAvailable()) {
    IMU.readAcceleration(x, y, z);                       // 단위 g
    latest[0] = x * 1000.0f; latest[1] = y * 1000.0f; latest[2] = z * 1000.0f;  // → mg
  }
  // 40ms 가 지났을 때만 링버퍼에 1개 저장 → 25Hz (학습 데이터와 같은 간격)
  if ((long)(micros() - nextSampleUs) < 0) return false;
  nextSampleUs += SAMPLE_PERIOD_US;
  // 추론 등으로 많이 밀렸으면 따라잡으려 몰아서 저장하지 않고 기준 시각을 다시 잡는다
  if ((long)(micros() - nextSampleUs) > (long)SAMPLE_PERIOD_US) nextSampleUs = micros() + SAMPLE_PERIOD_US;

  for (int k = 0; k < 3; k++) ringBuf[head][k] = latest[k];
  head = (head + 1) % kSeqLength;
  if (samplesStored < kSeqLength) samplesStored++;

  // ----- 동작 감지 -----
  // 가만히 있으면 가속도 크기 ≈ 1000mg(중력). 여기서 크게 벗어나거나(흔들림),
  // 직전 샘플과 차이가 크면(방향 전환) 움직이는 중으로 본다.
  float mag  = sqrtf(latest[0] * latest[0] + latest[1] * latest[1] + latest[2] * latest[2]);
  float diff = fabsf(latest[0] - prevSample[0]) + fabsf(latest[1] - prevSample[1]) + fabsf(latest[2] - prevSample[2]);
  for (int k = 0; k < 3; k++) prevSample[k] = latest[k];
  if (fabsf(mag - 1000.0f) > MOTION_THRESHOLD_MG || diff > MOTION_THRESHOLD_MG) samplesSinceMotion = 0;
  else if (samplesSinceMotion < 1000) samplesSinceMotion++;

  if (cooldown > 0) {
    cooldown--;
    if (cooldown == 0) {
      // 쉬는 시간이 끝나는 순간, 그동안 쌓인 움직임(팔 내리기·손 되돌리기 같은 '복귀 동작')을
      // 버퍼에서 지운다. 이걸 남겨 두면 복귀 동작이 swipe 로 잘못 인식된다 (보드 실측에서 확인).
      for (int i = 0; i < kSeqLength; i++)
        for (int k = 0; k < 3; k++) ringBuf[i][k] = latest[k];
      samplesSinceMotion = 1000;                // 새 움직임이 생길 때까지 추론하지 않음
      lastLabel = -1; streak = 0;
    }
  }
  samplesSinceInfer++;
  return true;
}

// ============================================================================
// [8] 추론: 링버퍼 → 정규화 → 모델 입력 → Invoke → 확률
// ============================================================================
// 확률 배열을 채우고 최고 확률 라벨 번호를 돌려준다
int runInference(float probs[kNumGestures]) {
  // 자세(중력) 성분 제거: 창 안 128샘플의 축별 평균을 구해 뺀다 (학습 노트북 REMOVE_MEAN 과 동일).
  // 손목이 어느 방향으로 기울어져 있든 '움직임 모양'만 보고 판단하게 해서
  // 자세가 비슷한 circle·swipe 를 덜 헷갈리고, 가만히 있을 때 오인식도 줄인다.
  // (model.h 에 GESTURE_REMOVE_MEAN 이 없는 예전 모델이면 평균 0 = 빼지 않음)
  float mean[3] = {0, 0, 0};
#ifdef GESTURE_REMOVE_MEAN
  for (int i = 0; i < kSeqLength; i++)
    for (int k = 0; k < kNumAxes; k++) mean[k] += ringBuf[i][k];
  for (int k = 0; k < kNumAxes; k++) mean[k] /= kSeqLength;
#endif

  for (int i = 0; i < kSeqLength; i++) {
    int r = (head + i) % kSeqLength;            // 가장 오래된 샘플부터 순서대로
    for (int k = 0; k < kNumAxes; k++) {
      // 정규화: 학습 때와 같은 식으로 맞춰야 정확도가 유지된다.
      //   (mg - 평균 - kNormMinMg) / kNormRangeMg → 0~1  (상수는 model.h 에서 가져온다)
      float v = (ringBuf[r][k] - mean[k] - kNormMinMg) / kNormRangeMg;
      v = v < 0 ? 0 : (v > 1 ? 1 : v);          // 학습 때 clip 과 동일
      int idx = i * kNumAxes + k;
      if (input->type == kTfLiteInt8) {
        // int8 모델: 실수 → 정수 양자화 (q = v / scale + zero_point)
        int32_t q = (int32_t)roundf(v / input->params.scale) + input->params.zero_point;
        input->data.int8[idx] = (int8_t)(q < -128 ? -128 : (q > 127 ? 127 : q));
      } else {
        input->data.f[idx] = v;
      }
    }
  }

  unsigned long t0 = micros();
  if (interpreter->Invoke() != kTfLiteOk) {
    Serial.println("# Invoke 실패");
    return -1;
  }
  lastInferUs = micros() - t0;                  // 보드 추론 시간 (발표 12·13번 슬라이드)

  int best = 0;
  for (int c = 0; c < kNumGestures; c++) {
    // int8 출력은 다시 실수 확률로 되돌린다 (p = (q - zero_point) × scale)
    probs[c] = (output->type == kTfLiteInt8)
                 ? (output->data.int8[c] - output->params.zero_point) * output->params.scale
                 : output->data.f[c];
    if (probs[c] > probs[best]) best = c;
  }
  return best;
}

// ============================================================================
// [9] 제스처 예측기: 임계값 + 연속 일치로 최종 판정
//  (Magic Wand 의 gesture_predictor 에 해당)
// ============================================================================
void predictAndAct() {
  float probs[kNumGestures];
  int label = runInference(probs);
  if (label < 0) return;

#if DEBUG_PRINT_EVERY_INFERENCE
  Serial.print("infer="); Serial.print(lastInferUs / 1000.0f, 1); Serial.print("ms |");
  for (int c = 0; c < kNumGestures; c++) {
    Serial.print(' '); Serial.print(kGestureLabels[c]); Serial.print('=');
    Serial.print(probs[c], 2);
  }
  Serial.println();
#endif

  // 2등 확률 (1등과의 차이 확인용)
  float second = 0;
  for (int c = 0; c < kNumGestures; c++)
    if (c != label && probs[c] > second) second = probs[c];

  // 확률이 제스처별 임계값보다 낮거나, 2등과 차이가 작거나, negative 이면 연속 기록을 끊는다
  if (label == LABEL_NEGATIVE || probs[label] < CLASS_THRESHOLD[label] ||
      probs[label] - second < MARGIN) {
    lastLabel = -1; streak = 0;
    return;
  }
  streak = (label == lastLabel) ? streak + 1 : 1;
  lastLabel = label;
  if (streak < REQUIRED_CONSECUTIVE) return;    // 아직 1회만 → 다음 추론에서 한 번 더 확인

  // ===== 제스처 확정 =====
  Serial.print(">>> 인식: "); Serial.print(kGestureLabels[label]);
  Serial.print(" (p="); Serial.print(probs[label], 2); Serial.println(")");
  applyGesture(label, probs[label], (uint8_t)label);

  // 같은 동작이 버퍼(5초)에 남아 있어 다시 인식되는 것을 막기 위해
  // 버퍼 전체를 '지금 자세로 가만히 있는 상태'로 채운다.
  // 학습 때 시간 이동 증강의 가장자리 채우기와 같은 모양이라 모델 입력으로도 자연스럽다.
  for (int i = 0; i < kSeqLength; i++)
    for (int k = 0; k < 3; k++) ringBuf[i][k] = latest[k];
  cooldown = COOLDOWN_SAMPLES;
  lastLabel = -1; streak = 0;
}

// ============================================================================
// [10] BLE: 대시보드 → 보드 역방향 제어
// ============================================================================
void handleBle() {
  BLE.poll();   // BLE 이벤트 처리 (연결·쓰기). loop 마다 짧게 호출
  if (commandChar.written()) {
    uint8_t cmd = commandChar.value();
    // 대시보드 버튼은 제스처와 같은 동작을 실행한다 (1=원, 2=스와이프, 3=들어올리기)
    if (cmd >= 1 && cmd <= 3) {
      Serial.print("# BLE 명령: "); Serial.println(cmd);
      applyGesture(cmd - 1, 1.0f, SOURCE_REMOTE);
    } else if (cmd == 4) {
      // 4 = 자동 밝기 켜기/끄기
      autoLevel = !autoLevel;
      Serial.print("# BLE 명령: 자동 밝기 "); Serial.println(autoLevel ? "ON" : "OFF");
      if (autoLevel && ambientOk) { levelIdx = levelFromAmbient(ambient); showLight(); }
      sendStatus(SOURCE_REMOTE, 1.0f);
      printStatusJson("REMOTE", 1.0f);
    }
  }
}

void onConnect(BLEDevice central) {
  Serial.print("# BLE 연결: "); Serial.println(central.address());
  sendStatus(SOURCE_REMOTE, 0);   // 연결 직후 현재 상태를 한 번 보내 대시보드를 맞춘다
}
void onDisconnect(BLEDevice central) {
  Serial.println("# BLE 연결 끊김 → 다시 광고");
}

// ============================================================================
// setup / loop
// ============================================================================
void setup() {
  Serial.begin(115200);
  // Rev2 는 USB 시리얼이 늦게 잡히는 경우가 있어 최대 3초만 기다린다 (PC 없이도 동작해야 하므로 무한 대기 X)
  unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 3000) {}
  delay(1000);

  pinMode(LED_BUILTIN, OUTPUT);
  pinMode(LEDR, OUTPUT); pinMode(LEDG, OUTPUT); pinMode(LEDB, OUTPUT);
  analogWrite(LEDR, 255); analogWrite(LEDG, 255); analogWrite(LEDB, 255);   // 내장 RGB LED 끄기
#if USE_NEOPIXEL
  strip.begin();
  strip.clear(); strip.show();
#endif

  // ----- IMU 초기화 -----
  // 실패하면 인식 자체가 불가능하므로 내장 LED 를 빨갛게 켜고 멈춘다
  if (!IMU.begin()) {
    Serial.println("# ERROR: IMU 초기화 실패");
    analogWrite(LEDR, 200);
    while (1) {}
  }

  // ----- 조도 센서 초기화 (추가 기능 ①) -----
  // Sense 보드가 아니라 센서가 없으면 자동 밝기만 끄고 나머지는 계속 동작
  ambientOk = APDS.begin();
  if (ambientOk) Serial.println("# 조도 센서(APDS9960) 준비 — 자동 밝기 ON (lift 하면 수동)");
  else           Serial.println("# WARNING: 조도 센서 없음 → 자동 밝기 기능 꺼짐");

  setupModel();

  // ----- BLE 초기화 -----
  // BLE 가 실패해도 제스처 조명 기능은 돌아가야 하므로 멈추지 않고 경고만 출력
  if (BLE.begin()) {
    BLE.setLocalName("GestureLight");
    BLE.setDeviceName("GestureLight");
    BLE.setAdvertisedService(lightService);
    lightService.addCharacteristic(statusChar);
    lightService.addCharacteristic(commandChar);
    BLE.addService(lightService);
    BLE.setEventHandler(BLEConnected, onConnect);
    BLE.setEventHandler(BLEDisconnected, onDisconnect);
    sendStatus(SOURCE_REMOTE, 0);
    BLE.advertise();
    Serial.println("# BLE 광고 시작: GestureLight");
  } else {
    Serial.println("# WARNING: BLE 시작 실패 (조명 기능은 계속 동작)");
  }

  showLight();
  PLAY(SND_BOOT);
  nextSampleUs = micros();
  Serial.println("# READY — 제스처를 해 보세요 (원: ON/OFF, 스와이프: 색, 들어올리기: 밝기)");
}

void loop() {
  updateSound();
  handleBle();
  updateAmbient();

  if (!sampleImu()) return;                    // 새 25Hz 샘플이 없으면 끝

  // 추론 조건: 버퍼가 다 찼고, 쿨다운이 끝났고, 8샘플마다,
  // 그리고 버퍼(최근 5초) 안에 움직임이 있었을 때만
  if (samplesStored < kSeqLength || cooldown > 0) return;
  if (samplesSinceInfer < INFER_STRIDE) return;
  samplesSinceInfer = 0;
  if (samplesSinceMotion >= kSeqLength) { lastLabel = -1; streak = 0; return; }

  digitalWrite(LED_BUILTIN, HIGH);             // 추론 중 표시 (내장 LED 깜빡임)
  predictAndAct();
  digitalWrite(LED_BUILTIN, LOW);
}
