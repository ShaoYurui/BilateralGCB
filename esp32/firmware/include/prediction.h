#pragma once
#include <stdint.h>

/* The replay transport always carries gyro xyz and acceleration xyz, in SI units.
 * Segmentation selects gyro_z and acc_x; labels never cross the USB boundary. */
typedef struct {
    double time;
    float channels[6];
} prediction_sample_t;
