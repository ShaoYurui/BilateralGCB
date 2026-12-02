#include "live_pipeline.h"
#include <math.h>
#include <string.h>

void live_reset(live_pipeline_t *s) {
    memset(s, 0, sizeof(*s));
}

int live_set_normalization(live_pipeline_t *s, const double *mean, const double *std) {
    if (s->has_sample)
        return -1;
    for (unsigned c = 0; c < LIVE_CHANNELS; ++c)
        if (!isfinite(mean[c]) || !isfinite(std[c]) || std[c] <= 0)
            return -1;
    memcpy(s->mean, mean, sizeof(s->mean));
    memcpy(s->std, std, sizeof(s->std));
    s->normalization_ready = 1;
    return 0;
}

static int detect_normalized(live_pipeline_t *s, uint32_t side, const prediction_sample_t *sample) {
    if (!s->normalization_ready || side > 1 || !isfinite(sample->time))
        return -1;
    for (unsigned c = 0; c < 6; ++c)
        if (!isfinite(sample->channels[c]))
            return -1;
    if (s->has_sample && (sample->time < s->last_time ||
                          (sample->time == s->last_time &&
                           (LIVE_RIGHT_FIRST ? side >= s->last_side : side <= s->last_side))))
        return -1;
    live_leg_t *l = &s->legs[side];
    if (l->count && fabs(sample->time - l->last_time - .02) >= 1e-7)
        return -1;
    /* scipy.signal.butter(1, LIVE_CUTOFF_HZ, fs=50), DF-II transposed, float64 state.
     * Initial conditions are lfilter_zi * first sample (constant steady state). */
    const double k = tan(3.14159265358979323846 * LIVE_CUTOFF_HZ / 50.0);
    const double b0 = k / (1 + k), a1 = (k - 1) / (k + 1);
    const double x = sample->channels[2];
    if (!l->count)
        l->z1 = (1 - b0) * x;
    const double y = b0 * x + l->z1;
    l->z1 = b0 * x - a1 * y;
    const uint32_t n = l->count;
    l->raw[n % 128] = *sample;
    if (n >= 2) {
        const uint32_t i = n - 1;
        if (l->previous[0] > l->previous[1] && l->previous[1] < y && l->previous[1] < -.5)
            l->latest = i;
        if (l->previous[1] < -.05 && y >= -.05 && l->latest && i - l->latest <= 25 &&
            (!l->used || l->latest - l->used >= 25)) {
            if (l->pending_count >= 64)
                return -1;
            l->pending[l->pending_count++] = l->latest;
            l->used = l->latest;
        }
    }
    l->previous[0] = l->previous[1];
    l->previous[1] = y;
    l->count++;
    l->last_time = sample->time;
    s->last_time = sample->time;
    s->last_side = side;
    s->has_sample = 1;
    return l->pending_count && n >= l->pending[0] + LIVE_WINDOW - 1;
}

int live_detect(live_pipeline_t *s, uint32_t side, const prediction_sample_t *sample) {
    if (!s->normalization_ready)
        return -1;
    for (unsigned c = 0; c < 6; ++c)
        if (!isfinite(sample->channels[c]))
            return -1;
    prediction_sample_t normalized = *sample;
    normalized.channels[2] = (float)(((double)sample->channels[2] - s->mean[0]) / s->std[0]);
    normalized.channels[3] = (float)(((double)sample->channels[3] - s->mean[1]) / s->std[1]);
    return detect_normalized(s, side, &normalized);
}

int live_assemble(live_pipeline_t *s, uint32_t side, live_segment_t *event) {
    if (side > 1 || !s->has_sample || side != s->last_side)
        return -1;
    live_leg_t *l = &s->legs[side];
    if (!l->pending_count || l->count - 1 < l->pending[0] + LIVE_WINDOW - 1)
        return -1;
    const uint32_t start = l->pending[0];
    memmove(l->pending, l->pending + 1, --l->pending_count * sizeof(uint32_t));
    memmove(s->history, s->history + LIVE_SEGMENT_FLOATS,
            (LIVE_STEPS - 1) * LIVE_SEGMENT_FLOATS * sizeof(float));
    for (uint32_t j = 0; j < LIVE_WINDOW; ++j) {
        s->history[(LIVE_STEPS - 1) * LIVE_SEGMENT_FLOATS + j * 2] =
            l->raw[(start + j) % 128].channels[2];
        s->history[(LIVE_STEPS - 1) * LIVE_SEGMENT_FLOATS + j * 2 + 1] =
            l->raw[(start + j) % 128].channels[3];
    }
    event->side = side;
    event->start = start;
    event->ordinal = s->segments++;
    event->start_time = l->raw[start % 128].time;
    event->ready_time = l->last_time;
    event->side_code = side == 0 ? -1.0f : 1.0f;
    event->step_time =
        s->segments == 1 ? (double)LIVE_WINDOW / 50 : event->start_time - s->last_start_time;
    s->last_start_time = event->start_time;
    memmove(s->history_side, s->history_side + 1, (LIVE_STEPS - 1) * sizeof(float));
    memmove(s->history_step_time, s->history_step_time + 1, (LIVE_STEPS - 1) * sizeof(double));
    s->history_side[LIVE_STEPS - 1] = event->side_code;
    s->history_step_time[LIVE_STEPS - 1] = event->step_time;
    event->history_ready = s->segments >= LIVE_STEPS;
    return 1;
}

int live_push(live_pipeline_t *s, uint32_t side, const prediction_sample_t *sample,
              live_segment_t *event) {
    const int result = live_detect(s, side, sample);
    return result == 1 ? live_assemble(s, side, event) : result;
}

int live_push_normalized2(live_pipeline_t *s, uint32_t side, double time, const float values[2],
                          live_segment_t *event) {
    prediction_sample_t sample = {.time = time};
    sample.channels[2] = values[0];
    sample.channels[3] = values[1];
    int result = detect_normalized(s, side, &sample);
    return result == 1 ? live_assemble(s, side, event) : result;
}
