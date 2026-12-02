#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif
#define MODEL_STEPS 4u
#define MODEL_WINDOW 60u
#define MODEL_CHANNELS 2u
#define MODEL_FLOATS (MODEL_STEPS * MODEL_WINDOW * MODEL_CHANNELS)
#define MODEL_LOGITS (MODEL_STEPS * 2u)

int prediction_model_init(uint32_t arena_bytes);
uint32_t prediction_model_arena_used(void);
int prediction_model_prepare(const float *history, const double *step_time, const float *side);
int prediction_model_invoke(float *logits);

#ifdef __cplusplus
}
#endif
