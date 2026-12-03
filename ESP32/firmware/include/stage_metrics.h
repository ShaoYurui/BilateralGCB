#pragma once
#include <cstdint>
#include <cstdio>

// Welford moments include every observation, without per-sample USB telemetry.
// M2 (sum of squared deviations) lets Python pool episodes before computing std.
struct Moments {
    double mean = 0, m2 = 0;
    uint32_t maximum = 0;
    uint64_t total = 0;
    void add(uint32_t value, uint32_t count) {
        total += value;
        if (value > maximum)
            maximum = value;
        const double delta = value - mean;
        mean += delta / count;
        m2 += delta * (value - mean);
    }
};

struct StageMetrics {
    uint32_t count = 0;
    Moments time, instructions;
    void add(uint32_t us, uint32_t insn) {
        ++count;
        time.add(us, count);
        instructions.add(insn, count);
    }
    void json(char *out, size_t capacity) const {
        snprintf(out, capacity,
                 "{\"count\":%u,\"time_us\":{\"mean\":%.17g,\"m2\":%.17g,\"max\":%u},"
                 "\"instructions\":{\"mean\":%.17g,\"m2\":%.17g,\"max\":%u}}",
                 (unsigned)count, time.mean, time.m2, (unsigned)time.maximum, instructions.mean,
                 instructions.m2, (unsigned)instructions.maximum);
    }
};
