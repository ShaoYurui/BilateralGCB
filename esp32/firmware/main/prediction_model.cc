#include "prediction_model.h"
#include <cmath>
#include <cstring>
#include "esp_heap_caps.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "model_data.h"
#include "model_contract.h"
#include "resolver.h"

static tflite::MicroInterpreter *model;

static bool tensor_shape(TfLiteTensor *t, const int *shape, int dimensions, unsigned bytes) {
    if (t->type != kTfLiteFloat32 || t->bytes != bytes || t->dims->size != dimensions)
        return false;
    for (int i = 0; i < dimensions; ++i)
        if (t->dims->data[i] != shape[i])
            return false;
    return true;
}

int prediction_model_init(uint32_t arena_bytes) {
    if (model)
        return 0;
    static StreamingResolver resolver;
    auto *arena = static_cast<uint8_t *>(
        heap_caps_aligned_alloc(16, arena_bytes, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    const auto *flat = tflite::GetModel(fog_model_data);
    if (!arena || flat->version() != TFLITE_SCHEMA_VERSION || !RegisterStreamingOps(resolver))
        return -1;
    static tflite::MicroInterpreter instance(flat, resolver, arena, arena_bytes);
    if (instance.AllocateTensors() != kTfLiteOk || instance.inputs_size() != 3 ||
        instance.outputs_size() != 1)
        return -1;
    const int x[] = {1, MODEL_STEPS, MODEL_WINDOW, MODEL_CHANNELS}, meta[] = {1, MODEL_STEPS},
              y[] = {1, MODEL_STEPS, 2};
    if (!tensor_shape(instance.input(MODEL_X_INPUT), x, 4, MODEL_FLOATS * 4) ||
        !tensor_shape(instance.input(MODEL_TIME_INPUT), meta, 2, MODEL_STEPS * 4) ||
        !tensor_shape(instance.input(MODEL_SIDE_INPUT), meta, 2, MODEL_STEPS * 4) ||
        !tensor_shape(instance.output(0), y, 3, MODEL_LOGITS * 4))
        return -1;
    model = &instance;
    return 0;
}

uint32_t prediction_model_arena_used(void) {
    return model ? model->arena_used_bytes() : 0;
}

int prediction_model_prepare(const float *history, const double *step_time,
                                  const float *side) {
    if (!model || model->Reset() != kTfLiteOk)
        return -1;
    for (unsigned i = 0; i < MODEL_FLOATS; ++i)
        if (!std::isfinite(history[i]))
            return -1;
    memcpy(model->input(MODEL_X_INPUT)->data.f, history, MODEL_FLOATS * sizeof(float));
    for (unsigned i = 0; i < MODEL_STEPS; ++i) {
        if (!std::isfinite(step_time[i]) || step_time[i] < 0 || (side[i] != -1 && side[i] != 1))
            return -1;
        const float gap = (float)step_time[i];
        if (!std::isfinite(gap))
            return -1;
        model->input(MODEL_TIME_INPUT)->data.f[i] = gap;
    }
    memcpy(model->input(MODEL_SIDE_INPUT)->data.f, side, MODEL_STEPS * sizeof(float));
    return 0;
}

int prediction_model_invoke(float *logits) {
    if (!model || model->Invoke() != kTfLiteOk)
        return -1;
    memcpy(logits, model->output(0)->data.f, MODEL_LOGITS * sizeof(float));
    for (unsigned i = 0; i < MODEL_LOGITS; ++i)
        if (!std::isfinite(logits[i]))
            return -1;
    return 0;
}
