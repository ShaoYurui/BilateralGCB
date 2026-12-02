# Predicting Freezing of Gait Using Temporal Dependencies in Bilateral Gait Cycles

Code for the paper *Predicting Freezing of Gait Using Temporal Dependencies in Bilateral Gait Cycles* (Y. Shao et al.), which extends our International Conference of the IEEE Engineering in Medicine and Biology Society (EMBC) 2026 paper *Learning Temporal Dependencies of Gait Cycles for Freezing of Gait Prediction*.

Freezing of Gait (FoG) is a common and debilitating symptom of Parkinson's disease (PD) that significantly increases the risk of falls. With gait-cycle-based (GCB) segmentation, each gait cycle is segmented from the inertial measurement unit (IMU) data from the left ankle (unilateral) or both ankles (bilateral) before using neural networks to capture the temporal dependencies across gait cycles. Patient-specific prediction models with convolutional and recurrent layers are trained on training episodes and evaluated on held-out episodes.

## Contents

| | |
|---|---|
| `dataset/` | How to download and prepare the BHXC dataset |
| `1_GCB_segmentation.ipynb` | GCB segmentation: gait-cycle onsets, GCB segments and the bilateral input sequence |
| `2_unilateral_model.ipynb` | Final unilateral model (Experiment 2), CNN+RNN (4, 4), K = 2: a convolutional neural network (CNN) encoder and two Recurrent Neural Network (RNN) layers with 4 hidden units each, on K = 2 segments from the left ankle |
| `3_bilateral_model.ipynb` | Final bilateral model (Experiment 3), CNN+LNN (8), K = 4: the CNN encoder and a Liquid Neural Network (LNN) with 8 hidden units, on K = 4 segments of both ankles in alternating order |
| `4_esp32_deployment.ipynb` | Converts the bilateral model to Keras and then to TensorFlow Lite (TFLite), and writes it as a C byte array for the firmware |
| `Utils/` | Dataset loading, episode selection, labeling and GCB segmentation |
| `NN/` | Models, input sequences, training and evaluation |
| `esp32/` | Conversion code and firmware for the ESP32-S3-DevKitC-1 board |

Only long-horizon episodes are considered, which consist of at least 10 s of non-FoG preceding the FoG. For each patient, 20% of the FoG episodes are randomly held out for testing, and the model is trained on the remaining episodes. The experiment is repeated with 10 different random seeds.

## Results

Paper values, mean ± standard error (SE) over the 10 repetitions:

| Model | Parameters | Macro F1 (%) | Episode-level sensitivity (%) | Lead time (s) |
|---|---|---|---|---|
| Unilateral, CNN+RNN (4, 4), K = 2 | 4.5 k | 74.6 ± 0.9 | 83.5 ± 1.6 | 2.98 ± 0.12 |
| Bilateral, CNN+LNN (8), K = 4 | 12.0 k | 80.1 ± 1.1 | 92.7 ± 2.3 | 3.17 ± 0.12 |

The proposed system with the bilateral model was deployed on an ESP32-S3-DevKitC-1 board, achieving an inference time of 45.6 ms while occupying 42 KB of flash memory.

## Getting started

1. Install the packages (Python 3.10–3.12): `pip install -r requirements.txt`
2. Download and prepare the dataset: see `dataset/README.md`.
3. Run the notebooks in order, from the repository folder.
4. For the ESP32-S3 deployment, see `esp32/README.md`.

Training uses fixed seeds, but the exact numbers can still differ slightly with the hardware and the PyTorch version.

## Citation

If you use this code, please cite the EMBC paper:

```
Y. Shao et al., "Learning Temporal Dependencies of Gait Cycles for Freezing of Gait Prediction,"
in Proc. IEEE Eng. Med. Biol. Soc. Conf. (EMBC), 2026.
```

The dataset: W. Zhang et al., "Multimodal data for the detection of freezing of gait in Parkinson's disease," *Scientific Data*, vol. 9, art. 606, 2022, https://doi.org/10.1038/s41597-022-01713-8.
