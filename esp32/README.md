# ESP32-S3 deployment

The final bilateral model with the Liquid Neural Network (LNN) is deployed on an ESP32-S3-DevKitC-1 board. The model trained in PyTorch is converted to Keras and then to TensorFlow Lite (TFLite), compiled into the firmware, and executed with TensorFlow Lite Micro (TFLM). TFLM offers limited support for recurrent loops, so the model is unrolled over the K segments. For testing, recorded patient inertial measurement unit (IMU) data are streamed from a desktop to the board over Universal Serial Bus (USB), with the board performing gait-cycle-based (GCB) segmentation as well as inference.

```text
results/models/bilateral_010.pt          PyTorch model, saved by 3_bilateral_model.ipynb
   |  convert.py
   v
results/esp32/010/model.tflite           TFLite model binary (43,028 bytes)
   |  package.py
   v
results/esp32/010/model_data.cc          C byte array
   |  ESP-IDF build
   v
results/esp32/build/fog_prediction.bin   firmware image
```

| | |
|---|---|
| `convert.py` | PyTorch → Keras → TFLite, with the layer names of the deployed model, so the file has the same size (43,028 bytes, the 42 KB of flash in the paper) |
| `package.py` | Writes the TFLite model binary as a C byte array, with the headers the firmware needs |
| `firmware/` | The firmware, a project of Espressif's Internet of Things Development Framework (ESP-IDF) |
| `requirements.txt` | The Python packages of notebook 4 |

The firmware and the conversion were developed mainly by Wenyi Liu and Ethan Chan.

## 1. Convert the model

Notebook 4 needs TensorFlow. Install it in a separate environment, so that the environment of notebooks 1–3 stays unchanged:

```bash
conda create -n bilateralgcb-esp python=3.12
```

```bash
conda activate bilateralgcb-esp
```

```bash
pip install -r esp32/requirements.txt
```

```bash
python -m ipykernel install --user --name bilateralgcb-esp
```

Run `3_bilateral_model.ipynb` first, then `4_esp32_deployment.ipynb` with the `bilateralgcb-esp` kernel. Its `PATIENT` (009, 010 or 011) chooses the patient-specific model, and the C sources are written to `results/esp32/<patient>/`.

## 2. Build and flash the firmware

Connect an ESP32-S3-DevKitC-1 N8R8 board through its port marked USB, and install ESP-IDF v5.5 by following Espressif's [get-started guide](https://docs.espressif.com/projects/esp-idf/en/v5.5/esp32s3/get-started/). In a terminal with no conda environment active, from the repository folder (replace `~/esp/esp-idf` with the ESP-IDF folder):

```bash
. ~/esp/esp-idf/export.sh
```

```bash
idf.py -C esp32/firmware -B results/esp32/build -DMODEL_DATA_DIR=$PWD/results/esp32/010 build
```

```bash
idf.py -C esp32/firmware -B results/esp32/build -p PORT flash
```

`MODEL_DATA_DIR` is the absolute path of the folder written by notebook 4, and `PORT` is the board's serial port (for example `/dev/cu.usbmodem1101` on macOS, `/dev/ttyACM0` on Linux or `COM4` on Windows).

## Firmware

| | |
|---|---|
| `main/main.cc` | Receives the streamed IMU data of both ankles over USB, and replies with the model output after every new segment |
| `main/live_pipeline.c` | Data processing and GCB segmentation, sample by sample, as in `1_GCB_segmentation.ipynb`; keeps the last K = 4 segments with their sides s and time differences Δt |
| `main/prediction_model.cc` | Runs the model with TFLM |
| `include/stage_metrics.h` | Statistics of the segmentation and inference times, measured with the ESP32-S3 timer |
| `sdkconfig.defaults`, `partitions.csv` | The board configuration and the flash layout |
