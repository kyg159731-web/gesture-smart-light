// model.h — train.ipynb 가 자동 생성. 직접 고치지 말고 노트북을 다시 실행할 것.
// 학습: 2026-12-07 09:14, test 정확도 float 87.0% / int8 87.0%
#ifndef GESTURE_MODEL_H_
#define GESTURE_MODEL_H_

constexpr int   kNumGestures = 4;   // 출력 클래스 수
constexpr int   kSeqLength   = 128;  // 입력 샘플 수 (25Hz)
constexpr int   kNumAxes     = 3;    // 가속도 x, y, z
// 정규화: (mg - 창 평균 - kNormMinMg) / kNormRangeMg  → 0~1  (학습과 동일)
#define GESTURE_REMOVE_MEAN 1   // 창마다 축별 평균을 먼저 뺀다
constexpr float kNormMinMg   = -2000.0f;
constexpr float kNormRangeMg = 4000.0f;

extern const char* const kGestureLabels[kNumGestures];
extern const unsigned char g_model_int8[];
extern const int g_model_int8_len;
extern const unsigned char g_model_float[];
extern const int g_model_float_len;

#endif  // GESTURE_MODEL_H_
