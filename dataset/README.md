# Dataset

The BHXC dataset is a publicly available multi-modal freezing of gait (FoG) dataset collected at Xuanwu Hospital in Beijing, China [1, 2]. It is not included in this repository.

## 1. Download

Download the filtered data of the dataset from Mendeley Data [2] and copy its `Filtered Data` folder here:

```
dataset/Filtered Data/<patient>/task_<i>.txt
```

Each `task_<i>.txt` is one recording at 500 Hz. Columns 32–37 are the left ankle's inertial measurement unit (IMU) channels (acc x/y/z, gyro x/y/z), columns 39–44 the right ankle's, and column 60 the FoG label.

## 2. Prepare

Run `prepare_dataset.ipynb`. All recordings are resampled at 50 Hz, and the IMU channels and FoG label of each worn ankle sensor are written to one comma-separated values (CSV) file, which the other notebooks read:

```
dataset/Dataset_BJ/<patient>/<patient>_trial_<i>/<patient>_trial_<i>_<left|right>.csv
```

with the columns `time, acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z, label`.

## References

[1] W. Zhang, Z. Yang, H. Li, et al., "Multimodal data for the detection of freezing of gait in Parkinson's disease," *Scientific Data*, vol. 9, art. 606, 2022. https://doi.org/10.1038/s41597-022-01713-8

[2] H. Li, "Multimodal Dataset of Freezing of Gait in Parkinson's Disease," Mendeley Data, V3, 2021. https://doi.org/10.17632/r8gmbtv7w2.3
