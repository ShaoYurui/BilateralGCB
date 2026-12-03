# ESP-IDF project for the ESP32-S3-DevKitC-1 N8R8; ESP-IDF comes from the activated environment (IDF_PATH).
cmake_minimum_required(VERSION 3.16)
set(IDF_TARGET "esp32s3")
include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(fog_prediction)
