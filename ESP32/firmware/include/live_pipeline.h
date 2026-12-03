#pragma once
#include "prediction.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Transport adapter supplies finite, ordered 50 Hz unnormalized samples in SI units,
 * gyro xyz then acceleration xyz, right (1) before left (0) on time ties.
 * Single consumer owns this context. No USB, RTOS, allocation or model dependency.
 * Reset only at an explicit stream boundary, never at packet boundaries. */
typedef struct {
    prediction_sample_t raw[128];
    double z1, previous[2], last_time;
    uint32_t count, latest, used, pending[64], pending_count;
} live_leg_t;

#define LIVE_CHANNELS 2u /* gyro_z, acc_x; six-channel transport stays unchanged. */
#ifndef LIVE_STEPS
#define LIVE_STEPS 4u
#endif
#ifndef LIVE_WINDOW
#define LIVE_WINDOW 60u
#endif
#ifndef LIVE_CUTOFF_HZ
#define LIVE_CUTOFF_HZ 5.0
#endif
#ifndef LIVE_RIGHT_FIRST
#define LIVE_RIGHT_FIRST 1
#endif
#define LIVE_SEGMENT_FLOATS (LIVE_WINDOW * LIVE_CHANNELS)
#define LIVE_FLOATS (LIVE_STEPS * LIVE_SEGMENT_FLOATS)

typedef struct {
    live_leg_t legs[2];
    float history[LIVE_FLOATS];
    float history_side[LIVE_STEPS];
    double history_step_time[LIVE_STEPS];
    double mean[LIVE_CHANNELS], std[LIVE_CHANNELS], last_start_time;
    int normalization_ready;
    uint32_t segments;
    double last_time;
    uint32_t last_side;
    int has_sample;
} live_pipeline_t;

typedef struct {
    uint32_t side, start, ordinal;
    double start_time, ready_time;
    float side_code;
    double step_time;
    int history_ready;
} live_segment_t;

void live_reset(live_pipeline_t *state);
/* Set fixed dataset statistics after reset and before the first sample. */
int live_set_normalization(live_pipeline_t *state, const double *mean, const double *std);
/* Returns -1 on invalid ordering/cadence, 0 without output, 1 with a completed
 * segment. On 1, history contains normalized, unfiltered LIVE_WINDOW x 2 segments, with
 * side and start-to-start gaps in separate arrays. Reset requires statistics. */
int live_push(live_pipeline_t *state, uint32_t side, const prediction_sample_t *sample,
              live_segment_t *event);
/* Two-channel adapter: model-normalized unfiltered gyro_z, acc_x. Does NOT
 * normalize again. Identical segmentation/history assembly to live_push. */
int live_push_normalized2(live_pipeline_t *state, uint32_t side, double time, const float values[2],
                          live_segment_t *event);
/* Split entry points for timing: detect/buffer one sample, then assemble exactly
 * once if detect returns 1, before accepting the next sample. live_push combines
 * the same operations for existing adapters. Single-owner contract still applies. */
int live_detect(live_pipeline_t *state, uint32_t side, const prediction_sample_t *sample);
int live_assemble(live_pipeline_t *state, uint32_t side, live_segment_t *event);

#ifdef __cplusplus
}
#endif
