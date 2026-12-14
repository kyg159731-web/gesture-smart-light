/*
 * ============================================================================
 *  collect.ino  —  제스처 스마트 조명 프로젝트 · 1단계: IMU 데이터 수집
 * ============================================================================
 *  보드   : Arduino Nano 33 BLE Rev2 (내장 IMU: BMI270 가속도/자이로 + BMM150)
 *  라이브러리 : Arduino_BMI270_BMM150 (라이브러리 매니저에서 설치, 1.1.0 이상)
 *
 *  [무엇을 하는가]
 *   - 'r' 명령(시리얼) 또는 D2 버튼을 누르면 카운트다운 후 ('b' 는 5회 연속)
 *     가속도 x, y, z 를 25Hz로 128샘플(약 5.12초) 기록해 시리얼로 출력한다.
 *   - 출력 형식은 수업 Magic Wand 데이터셋과 같다.
 *        -,-,-            ← 한 번의 시도(제스처 1회)가 시작된다는 구분자
 *        x,y,z            ← 단위 mg(1g = 1000), 128줄
 *   - '#'로 시작하는 줄은 안내 메시지로, PC 저장 스크립트(collect_serial.py)와
 *     학습 노트북이 모두 무시한다. 그래서 시리얼 모니터 내용을 그대로 복사해
 *     txt로 저장해도 학습에 쓸 수 있다.
 *
 *  [왜 25Hz × 128샘플인가]
 *   - 수업 Magic Wand 모델(입력 128×3)과 같은 입력 크기라 모델 구조를
 *     그대로 검증할 수 있고, 5초면 원·스와이프·들어올리기 한 번이 충분히 들어간다.
 *   - BMI270 가속도계는 라이브러리 기본 설정에서 약 100Hz로 값을 낸다.
 *     강의자료(13주차)는 4개 중 1개를 취해 25Hz로 맞추는데, 여기서는 같은 효과를
 *     "40ms마다 가장 최근 값 1개"라는 시간 기준으로 구현했다.
 *     → 추론 스케치(gesture.ino)는 추론하는 동안 루프가 잠깐 멈추는데, 개수 기준이면
 *       그때 샘플 간격이 틀어진다. 수집과 추론이 똑같이 시간 기준을 써야
 *       학습 데이터와 보드 입력의 시간 간격이 일치한다.
 *
 *  [참고 출처]
 *   - 지능형 IoT 응용 13~14주차 강의자료 (Magic Wand 예제, 데이터셋 형식)
 *   - Arduino_BMI270_BMM150 예제 SimpleAccelerometer
 *   - TensorFlow Lite Micro magic_wand 예제의 accelerometer_handler (25Hz 다운샘플링 아이디어)
 * ============================================================================
 */

#include <Arduino_BMI270_BMM150.h>

// ===== [0] 설정값 =====
// 한 번의 시도에서 저장할 샘플 수. 모델 입력 길이(128)와 반드시 같아야 한다.
const int   SAMPLES_PER_GESTURE = 128;
// 샘플 간격(마이크로초). 1초 / 25Hz = 40ms. 100Hz 원본에서 4개 중 1개를 취하는 것과 같다.
const unsigned long SAMPLE_PERIOD_US = 40000;
// 시작 전 카운트다운(초). 손을 제자리에 두고 준비할 시간을 준다.
const int   COUNTDOWN_SEC       = 3;
// (선택) 외부 버튼 사용 여부. 기본 0(끔).
//  TinyML 키트 실드에 카메라가 꽂혀 있으면 D2 가 카메라 데이터선이라 LOW 로 읽힐 수 있고,
//  그러면 '버튼을 누른 채'로 착각해 보드가 멈춘다. 버튼을 실제로 달았을 때만 1 로 바꾼다.
#define USE_BUTTON 0
// (선택) 외부 버튼 핀. 버튼 한쪽은 D2, 다른 쪽은 GND에 연결한다.
//  Nano 33 BLE에는 리셋 버튼밖에 없어서, 손목에 차고 혼자 수집할 때 편하도록 추가.
const int   BUTTON_PIN          = 2;
// (선택) 피에조 부저 핀. 3단계와 같은 D3. 없으면 소리만 안 난다.
const int   BUZZER_PIN          = 3;

// 내장 RGB LED는 Active-LOW (LOW = 켜짐). 상태 표시용
//  - 파란색: 대기 / 빨간색: 카운트다운 / 초록색: 기록 중
void setRGB(bool r, bool g, bool b) {
  digitalWrite(LEDR, r ? LOW : HIGH);
  digitalWrite(LEDG, g ? LOW : HIGH);
  digitalWrite(LEDB, b ? LOW : HIGH);
}

void setup() {
  Serial.begin(115200);
  // Rev2 보드는 USB 시리얼 연결이 늦게 잡히는 경우가 있어
  // (강의자료 13주차 안내) 최대 3초만 기다리고 진행한다.
  unsigned long t0 = millis();
  while (!Serial && millis() - t0 < 3000) {}
  delay(1000);

  pinMode(LEDR, OUTPUT);
  pinMode(LEDG, OUTPUT);
  pinMode(LEDB, OUTPUT);
#if USE_BUTTON
  pinMode(BUTTON_PIN, INPUT_PULLUP);   // 버튼을 안 눌렀을 때 HIGH, 누르면 LOW
#endif
  setRGB(false, false, false);

  // ===== [1] IMU 초기화 =====
  // 가속도 센서를 시작한다. 실패하면 이후 수집이 의미 없으므로
  // 빨간 LED를 켜고 무한 대기하여 문제를 바로 알 수 있게 한다.
  if (!IMU.begin()) {
    Serial.println("# ERROR: IMU 초기화 실패");
    setRGB(true, false, false);
    while (1) {}
  }

  Serial.print("# IMU accel sample rate (Hz) = ");
  Serial.println(IMU.accelerationSampleRate());
  Serial.println("# READY  ('r' = 1회, 'b' = 5회 연속 기록)");
  setRGB(false, false, true);
}

// 짧은 효과음. 부저가 없으면 아무 일도 일어나지 않는다.
void beep(int freq, int ms) {
  tone(BUZZER_PIN, freq, ms);
  delay(ms);
  noTone(BUZZER_PIN);
}

// ===== [2] 시작 신호 확인 =====
// 반환값: 이번에 기록할 횟수 (0 = 신호 없음)
//  - 'r' : 1회 기록
//  - 'b' : 5회 연속 기록 (시리얼 모니터로 수집할 때 편하도록. 5회면 약 700줄이라
//          시리얼 모니터의 '출력 복사' 버튼으로 한 번에 복사해 txt에 붙여 넣기 좋다)
//  - D2 버튼 : 1회 기록
const int BATCH_COUNT = 5;
int startRequested() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == 'r' || c == 'R') return 1;
    if (c == 'b' || c == 'B') return BATCH_COUNT;
  }
#if USE_BUTTON
  if (digitalRead(BUTTON_PIN) == LOW) {
    delay(30);                                   // 버튼 채터링(떨림) 제거
    if (digitalRead(BUTTON_PIN) == LOW) {
      while (digitalRead(BUTTON_PIN) == LOW) {}  // 손을 뗄 때까지 대기
      return 1;
    }
  }
#endif
  return 0;
}

// ===== [3] 한 번의 시도(128샘플) 기록 =====
void recordOneGesture() {
  // (3-1) 카운트다운: 빨간 LED + 짧은 삑 소리
  setRGB(true, false, false);
  for (int s = COUNTDOWN_SEC; s > 0; s--) {
    Serial.print("# ");
    Serial.println(s);
    beep(880, 80);
    delay(920);
  }

  // (3-2) 기록 전에 IMU 안에 쌓여 있던 오래된 값을 버린다.
  //       버리지 않으면 카운트다운 동안의 값이 첫 샘플로 섞인다.
  //       버린 뒤 새 값 1개가 올 때까지 기다려 x, y, z 를 최신 값으로 채운다.
  float x = 0, y = 0, z = 0;
  while (IMU.accelerationAvailable()) IMU.readAcceleration(x, y, z);
  while (!IMU.accelerationAvailable()) {}
  IMU.readAcceleration(x, y, z);

  Serial.println("# GO");
  beep(1760, 120);                    // 높은 음 = 지금 제스처 시작
  setRGB(false, true, false);
  Serial.println("-,-,-");            // 데이터셋 시작 구분자 (Magic Wand 형식)

  int saved = 0;                       // 저장한 샘플 수
  unsigned long tStart = millis();
  unsigned long nextUs = micros();     // 다음 샘플을 저장할 시각

  while (saved < SAMPLES_PER_GESTURE) {
    // 100Hz로 들어오는 값은 계속 읽어서 '가장 최근 값'만 들고 있는다.
    if (IMU.accelerationAvailable()) IMU.readAcceleration(x, y, z);   // 단위: g

    // 40ms가 지났을 때만 1개 저장 → 정확히 25Hz
    if ((long)(micros() - nextUs) < 0) continue;
    nextUs += SAMPLE_PERIOD_US;

    // g → mg 로 변환해 소수 1자리까지 출력.
    // mg 단위는 수업 Magic Wand 데이터셋과 같은 스케일이라 비교가 쉽다.
    Serial.print(x * 1000.0f, 1); Serial.print(',');
    Serial.print(y * 1000.0f, 1); Serial.print(',');
    Serial.println(z * 1000.0f, 1);
    saved++;
  }

  // (3-3) 실제 샘플링 속도 확인용 정보. 25Hz에 가까워야 정상(약 5120ms).
  unsigned long dt = millis() - tStart;
  Serial.print("# DONE  ");
  Serial.print(saved);
  Serial.print(" samples in ");
  Serial.print(dt);
  Serial.println(" ms");

  beep(660, 80); delay(60); beep(660, 80);   // 두 번 삑 = 끝
  setRGB(false, false, true);                // 다시 대기(파랑)
}

void loop() {
  int n = startRequested();
  for (int i = 0; i < n; i++) {
    if (n > 1) {                       // 연속 기록일 때 몇 번째인지 안내
      Serial.print("# ATTEMPT "); Serial.print(i + 1); Serial.print("/"); Serial.println(n);
    }
    recordOneGesture();
    if (i < n - 1) delay(1500);        // 다음 시도 전, 손을 제자리로 돌릴 시간
  }
}
