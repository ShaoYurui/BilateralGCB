# Preprocessing, GCB segmentation, USB transport and the model adapter; the model itself
# (model_data.cc and its headers) is generated per patient by ESP32/package.py.
if(CMAKE_BUILD_EARLY_EXPANSION)
    idf_component_register(REQUIRES esp_timer esp-tflite-micro esp-dsp
        esp_driver_usb_serial_jtag esp_psram perfmon)
    return()
endif()

if(NOT DEFINED MODEL_DATA_DIR)
    message(FATAL_ERROR "Pass -DMODEL_DATA_DIR=<folder written by ESP32/package.py>; see ESP32/README.md")
endif()

idf_component_register(
    SRCS "main.cc" "live_pipeline.c" "prediction_model.cc"
        "${MODEL_DATA_DIR}/model_data.cc"
    INCLUDE_DIRS "../include" "${MODEL_DATA_DIR}"
    REQUIRES esp_timer esp-tflite-micro esp-dsp esp_driver_usb_serial_jtag
        esp_psram perfmon)

target_compile_definitions(${COMPONENT_LIB} PRIVATE
    LIVE_STEPS=4 LIVE_WINDOW=60 LIVE_CUTOFF_HZ=5.0 LIVE_RIGHT_FIRST=1)
