"""Deployment of the bilateral CNN + liquid neural network (LNN) model on an ESP32-S3.

convert.py: PyTorch -> Keras -> TensorFlow Lite (TFLite).
package.py: the TFLite model as C sources for the firmware.
firmware/:  the firmware source code, an ESP-IDF project.

The firmware and the conversion were developed mainly by Wenyi Liu and Ethan Chan.
See README.md in this folder and 4_esp32_deployment.ipynb.
"""
