#include <atomic>
#include <cstdio>
#include <cstring>
#include "driver/usb_serial_jtag.h"
#include "esp_crc.h"
#include "esp_heap_caps.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"
#include "xtensa_perfmon_access.h"
#include "xtensa/xt_perf_consts.h"
#include "model_data.h"
#include "model_identity.h"
#include "prediction_model.h"
#include "live_pipeline.h"
#include "stage_metrics.h"
#include "preprocessing_params.h"

// FGL3 header: magic, command, sequence, payload length, CRC32.
// INFO=1, START=2, DATA=3 (one/two <I d 6f> records), END=4.
// DATA has no acknowledgement. Segment events use command 0x100 and an ordinal.
// All responses: header command|0x80000000, status uint32, UTF-8 JSON.
constexpr uint32_t MAGIC = 0x334c4746, ARENA = 1024 * 1024, CAPACITY = 128;
static_assert(LIVE_STEPS == MODEL_STEPS && LIVE_WINDOW == MODEL_WINDOW,
              "Recurrent preprocessing shape mismatch");
struct Packet {
    uint32_t cmd, seq, size, error;
    int64_t arrival;
    uint8_t data[72];
};
static QueueHandle_t queue;
static std::atomic<uint32_t> dropped{0}, peak{0};
static live_pipeline_t pipeline;
static bool model_ready;
static TaskHandle_t main_task;
static char message[3072];
static uint8_t response[3080];

static bool read_exact(void *dst, size_t size) {
    auto *p = static_cast<uint8_t *>(dst);
    const int64_t deadline = esp_timer_get_time() + 5000000;
    while (size && esp_timer_get_time() < deadline) {
        int n = usb_serial_jtag_read_bytes(p, size, pdMS_TO_TICKS(50));
        if (n > 0) {
            p += n;
            size -= n;
        }
    }
    return size == 0;
}
static bool write_exact(const void *src, size_t size) {
    auto *p = static_cast<const uint8_t *>(src);
    const int64_t deadline = esp_timer_get_time() + 5000000;
    while (size && esp_timer_get_time() < deadline) {
        int n = usb_serial_jtag_write_bytes(p, size, pdMS_TO_TICKS(50));
        if (n > 0) {
            p += n;
            size -= n;
        }
    }
    return size == 0;
}
static void reply(uint32_t cmd, uint32_t seq, uint32_t status, const char *json = "{}") {
    const uint32_t size = strlen(json) + 4;
    memcpy(response, &status, 4);
    memcpy(response + 4, json, size - 4);
    uint32_t header[] = {MAGIC, cmd | 0x80000000u, seq, size, esp_crc32_le(0, response, size)};
    if (!write_exact(header, 20) || !write_exact(response, size))
        dropped++;
}
static void memory(char *out, size_t size) {
    multi_heap_info_t h{}, p{};
    heap_caps_get_info(&h, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    heap_caps_get_info(&p, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    snprintf(
        out, size,
        "{\"internal_allocated\":%u,\"internal_free\":%u,\"internal_min_free\":%u,"
        "\"psram_allocated\":%u,\"psram_free\":%u,\"psram_min_free\":%u,\"worker_stack_peak\":%u,"
        "\"pipeline_bytes\":%u,\"queue_storage_bytes\":%u,"
        "\"internal_heap_total\":%u,\"psram_heap_total\":%u,"
        "\"internal_heap_peak_used\":%u,\"psram_peak_used\":%u,"
        "\"main_stack_peak\":%u,\"main_stack_capacity\":%u}",
        (unsigned)h.total_allocated_bytes, (unsigned)h.total_free_bytes,
        (unsigned)h.minimum_free_bytes, (unsigned)p.total_allocated_bytes,
        (unsigned)p.total_free_bytes, (unsigned)p.minimum_free_bytes,
        16384u - (unsigned)uxTaskGetStackHighWaterMark(nullptr), (unsigned)sizeof(pipeline),
        (unsigned)(CAPACITY * sizeof(Packet)),
        (unsigned)(h.total_allocated_bytes + h.total_free_bytes),
        (unsigned)(p.total_allocated_bytes + p.total_free_bytes),
        (unsigned)(h.total_allocated_bytes + h.total_free_bytes - h.minimum_free_bytes),
        (unsigned)(p.total_allocated_bytes + p.total_free_bytes - p.minimum_free_bytes),
        CONFIG_ESP_MAIN_TASK_STACK_SIZE - (unsigned)uxTaskGetStackHighWaterMark(main_task),
        CONFIG_ESP_MAIN_TASK_STACK_SIZE);
}
struct Measure {
    int64_t start;
    void begin() {
        xtensa_perfmon_reset(0);
        start = esp_timer_get_time();
        xtensa_perfmon_start();
    }
    void end(uint32_t &us, uint32_t &instructions) {
        xtensa_perfmon_stop();
        us = esp_timer_get_time() - start;
        instructions = xtensa_perfmon_value(0);
        if (!instructions || xtensa_perfmon_overflow(0) != ESP_OK)
            dropped++;
    }
};

static void worker(void *) {
    // KRNLCNT=0 counts CINTLEVEL <= TRACELEVEL; 1 would select only higher
    // interrupt levels and silently return zero for normal task execution.
    ESP_ERROR_CHECK(xtensa_perfmon_init(0, XTPERF_CNT_INSN, XTPERF_MASK_INSN_ALL, 0, 15));
    xtensa_perfmon_start();
    for (unsigned i = 0; i < 1000; ++i)
        __asm__ __volatile__("nop");
    xtensa_perfmon_stop();
    const unsigned counter_selftest = xtensa_perfmon_value(0);
    heap_caps_monitor_local_minimum_free_size_start();
    char before[768], after[768];
    memory(before, sizeof(before));
    model_ready = prediction_model_init(ARENA) == 0;
    memory(after, sizeof(after));
    bool active = false;
    uint32_t expected = 0, samples = 0, predictions = 0, max_filter = 0;
    uint64_t filter_us = 0, filter_insn = 0, invoke_total = 0, invoke_insn = 0, assembly_total = 0,
             assembly_insn = 0;
    StageMetrics preprocessing, window_assembly, input_prepare, prediction;
    Packet packet;
    while (xQueueReceive(queue, &packet, portMAX_DELAY) == pdTRUE) {
        if (packet.error || !model_ready) {
            active = false;
            reply(packet.cmd, packet.seq, 1);
            continue;
        }
        if (packet.cmd == 1 && packet.size == 0) {
            snprintf(
                message, sizeof(message),
                "{\"protocol\":3,\"pipeline\":\"live_prediction_%s\","
                "\"patient\":\"%s\",\"model_sha256\":\"%s\",\"sample_rate\":50,\"cutoff_hz\":5,"
                "\"filter_order\":1,\"tie_order\":\"right_first\",\"inference_enabled\":true,"
                "\"steps\":4,\"window\":60,\"model_family\":\"%s\",\"measurement_version\":2,"
                "\"features\":[\"gyro_z\",\"acc_x\"],\"minimum_cycle_ms\":500,"
                "\"normalization_mean\":[%.17g,%.17g],\"normalization_std\":[%.17g,%.17g],"
                "\"model_bytes\":%u,\"arena_used_bytes\":%u,"
                "\"arena_capacity_bytes\":%u,\"cpu_mhz\":%u,\"queue_capacity\":%u,\"instruction_"
                "counter_selftest\":%u,"
                "\"before_model\":%s,\"after_allocate\":%s}",
                MODEL_FAMILY, MODEL_PATIENT, MODEL_SHA256, MODEL_FAMILY, preprocessing_mean[0],
                preprocessing_mean[1], preprocessing_std[0], preprocessing_std[1],
                (unsigned)fog_model_size, (unsigned)prediction_model_arena_used(),
                (unsigned)ARENA, CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ, (unsigned)CAPACITY,
                counter_selftest, before, after);
            reply(1, packet.seq, 0, message);
        } else if (packet.cmd == 2 && packet.size == 0 && !active) {
            live_reset(&pipeline);
            dropped = 0;
            peak = 0;
            samples = predictions = max_filter = 0;
            if (live_set_normalization(&pipeline, preprocessing_mean, preprocessing_std)) {
                reply(2, packet.seq, 3);
                continue;
            }
            filter_us = filter_insn = invoke_total = invoke_insn = assembly_total = assembly_insn =
                0;
            preprocessing = {};
            window_assembly = {};
            input_prepare = {};
            prediction = {};
            expected = packet.seq + 1;
            active = true;
            reply(2, packet.seq, 0);
        } else if (!active || packet.seq != expected++ || dropped) {
            active = false;
            reply(packet.cmd, packet.seq, 2);
        } else if (packet.cmd == 3 && (packet.size == 36 || packet.size == 72)) {
            for (uint32_t offset = 0; offset < packet.size; offset += 36) {
                uint32_t side;
                prediction_sample_t sample;
                live_segment_t event{};
                memcpy(&side, packet.data + offset, 4);
                memcpy(&sample, packet.data + offset + 4, 32);
                uint32_t us, insn;
                Measure m;
                m.begin();
                int result = live_detect(&pipeline, side, &sample);
                m.end(us, insn);
                filter_us += us;
                filter_insn += insn;
                if (us > max_filter)
                    max_filter = us;
                if (result < 0) {
                    active = false;
                    reply(3, packet.seq, 3);
                    break;
                }
                samples++;
                preprocessing.add(us, insn);
                if (!result)
                    continue;
                uint32_t window_us, window_insn;
                m.begin();
                const int assembled = live_assemble(&pipeline, side, &event);
                m.end(window_us, window_insn);
                if (assembled != 1) {
                    active = false;
                    reply(3, packet.seq, 3);
                    break;
                }
                window_assembly.add(window_us, window_insn);
                uint32_t assembly = 0, assembly_i = 0, invoke = 0, invoke_i = 0, crc = 0;
                float logits[MODEL_LOGITS]{};
                crc = esp_crc32_le(0, reinterpret_cast<uint8_t *>(pipeline.history),
                                   sizeof(pipeline.history));
                float time_input[MODEL_STEPS];
                for (unsigned i = 0; i < MODEL_STEPS; ++i)
                    time_input[i] = (float)pipeline.history_step_time[i];
                crc =
                    esp_crc32_le(crc, reinterpret_cast<uint8_t *>(time_input), sizeof(time_input));
                crc = esp_crc32_le(crc, reinterpret_cast<uint8_t *>(pipeline.history_side),
                                   sizeof(pipeline.history_side));
                if (event.history_ready) {
                    m.begin();
                    const int reset = prediction_model_prepare(
                        pipeline.history, pipeline.history_step_time, pipeline.history_side);
                    m.end(assembly, assembly_i);
                    if (reset) {
                        active = false;
                        reply(3, packet.seq, 4);
                        break;
                    }
                    m.begin();
                    const int status = prediction_model_invoke(logits);
                    m.end(invoke, invoke_i);
                    if (status) {
                        active = false;
                        reply(3, packet.seq, 4);
                        break;
                    }
                    predictions++;
                    assembly_total += assembly;
                    assembly_insn += assembly_i;
                    invoke_total += invoke;
                    invoke_insn += invoke_i;
                    input_prepare.add(assembly, assembly_i);
                    prediction.add(invoke, invoke_i);
                }
                char ram[768];
                memory(ram, sizeof(ram));
                snprintf(
                    message, sizeof(message),
                    "{\"side\":%u,\"start\":%u,\"ordinal\":%u,"
                    "\"start_time\":%.9f,\"ready_time\":%.9f,\"side_code\":%.1f,\"step_time\":%.9f,"
                    "\"history_ready\":%s,\"input_crc32\":%u,"
                    "\"filter_segment_us\":%u,\"filter_segment_instructions\":%u,"
                    "\"window_assembly_us\":%u,\"window_assembly_instructions\":%u,"
                    "\"assembly_us\":%u,\"assembly_instructions\":%u,\"invoke_us\":%u,\"invoke_"
                    "instructions\":%u,"
                    "\"arrival_to_result_us\":%lld,\"memory\":%s,"
                    "\"logits\":[%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g]}",
                    (unsigned)event.side, (unsigned)event.start, (unsigned)event.ordinal,
                    event.start_time, event.ready_time, event.side_code, event.step_time,
                    event.history_ready ? "true" : "false", (unsigned)crc, (unsigned)us,
                    (unsigned)insn, (unsigned)window_us, (unsigned)window_insn, (unsigned)assembly,
                    (unsigned)assembly_i, (unsigned)invoke, (unsigned)invoke_i,
                    (long long)(esp_timer_get_time() - packet.arrival), ram, logits[0], logits[1],
                    logits[2], logits[3], logits[4], logits[5], logits[6], logits[7]);
                reply(0x100, event.ordinal, 0, message);
            }
        } else if (packet.cmd == 4 && packet.size == 0) {
            active = false;
            char ram[768];
            memory(ram, sizeof(ram));
            char pre_stats[384], window_stats[384], prepare_stats[384], predict_stats[384];
            preprocessing.json(pre_stats, sizeof(pre_stats));
            window_assembly.json(window_stats, sizeof(window_stats));
            input_prepare.json(prepare_stats, sizeof(prepare_stats));
            prediction.json(predict_stats, sizeof(predict_stats));
            snprintf(message, sizeof(message),
                     "{\"samples\":%u,\"segments\":%u,\"predictions\":%u,"
                     "\"filter_segment_us\":%llu,\"filter_segment_instructions\":%llu,\"filter_"
                     "segment_max_us\":%u,"
                     "\"assembly_us\":%llu,\"assembly_instructions\":%llu,\"invoke_us\":%llu,"
                     "\"invoke_instructions\":%llu,"
                     "\"total_compute_us\":%llu,\"total_instructions\":%llu,\"queue_peak\":%u,"
                     "\"errors\":%u,\"memory\":%s,"
                     "\"measurement_version\":2,\"stage_stats\":{\"preprocessing\":%s,\"window_"
                     "assembly\":%s,"
                     "\"input_prepare\":%s,\"prediction\":%s}}",
                     (unsigned)samples, (unsigned)pipeline.segments, (unsigned)predictions,
                     (unsigned long long)filter_us, (unsigned long long)filter_insn,
                     (unsigned)max_filter, (unsigned long long)assembly_total,
                     (unsigned long long)assembly_insn, (unsigned long long)invoke_total,
                     (unsigned long long)invoke_insn,
                     (unsigned long long)(filter_us + window_assembly.time.total + assembly_total +
                                          invoke_total),
                     (unsigned long long)(filter_insn + window_assembly.instructions.total +
                                          assembly_insn + invoke_insn),
                     (unsigned)peak.load(), (unsigned)dropped.load(), ram, pre_stats, window_stats,
                     prepare_stats, predict_stats);
            reply(4, packet.seq, 0, message);
        } else {
            active = false;
            reply(packet.cmd, packet.seq, 3);
        }
    }
}

extern "C" void app_main() {
    main_task = xTaskGetCurrentTaskHandle();
    usb_serial_jtag_driver_config_t config = {.tx_buffer_size = 8192, .rx_buffer_size = 16384};
    ESP_ERROR_CHECK(usb_serial_jtag_driver_install(&config));
    queue = xQueueCreate(CAPACITY, sizeof(Packet));
    configASSERT(queue);
    configASSERT(xTaskCreatePinnedToCore(worker, "prediction", 16384, nullptr, 5, nullptr, 1) ==
                 pdPASS);
    const uint8_t magic[] = {'F', 'G', 'L', '3'};
    uint32_t matched = 0;
    for (;;) {
        uint8_t byte;
        if (usb_serial_jtag_read_bytes(&byte, 1, pdMS_TO_TICKS(50)) != 1)
            continue;
        matched = byte == magic[matched] ? matched + 1 : (byte == magic[0] ? 1 : 0);
        if (matched != 4)
            continue;
        matched = 0;
        uint32_t h[4];
        if (!read_exact(h, 16)) {
            dropped++;
            continue;
        }
        Packet p{};
        p.cmd = h[0];
        p.seq = h[1];
        p.size = h[2];
        p.arrival = esp_timer_get_time();
        if (p.size > 72) {
            dropped++;
            continue;
        }
        if (!read_exact(p.data, p.size)) {
            dropped++;
            continue;
        }
        p.error = esp_crc32_le(0, p.data, p.size) != h[3];
        if (xQueueSend(queue, &p, 0) != pdTRUE)
            dropped++;
        const uint32_t depth = uxQueueMessagesWaiting(queue);
        if (depth > peak)
            peak = depth;
    }
}
