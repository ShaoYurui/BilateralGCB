from pathlib import Path
from Utils.database import Database, Trial, Patient
import numpy as np
import pandas as pd

def resample_df(df, sample_rate, time_col='time', label_col='fog_label', t_start=None, t_end=None):
    ''' Resample df onto a strictly uniform time grid at sample_rate, from
    t_start to t_end (default: df's own first and last timestamps). Files given
    the same t_start/t_end share one grid, so row k is the same moment in each.

    Continuous sensor columns are linearly interpolated against the true
    timestamps (they drift/jitter around the nominal rate). The label column
    is categorical, so it's carried over from the nearest original sample
    instead of interpolated -- a linear blend between e.g. label 0 and 2
    would be meaningless.
    '''
    df = df.sort_values(time_col).reset_index(drop=True)
    t0 = df[time_col].iloc[0] if t_start is None else t_start
    t1 = df[time_col].iloc[-1] if t_end is None else t_end
    n_samples = round((t1 - t0) * sample_rate) + 1
    new_time = t0 + np.arange(n_samples) / sample_rate

    feature_cols = [c for c in df.columns if c not in (time_col, label_col)]
    resampled = pd.DataFrame({time_col: new_time})
    for col in feature_cols:
        resampled[col] = np.interp(new_time, df[time_col], df[col])

    # Nearest-neighbor (not interpolated) for the categorical label
    resampled = pd.merge_asof(resampled, df[[time_col, label_col]],
                              on=time_col, direction='nearest')

    return resampled[df.columns.tolist()]

def trim_recording(df, trim_start_sec, trim_end_sec, time_col='time', label_col='fog_label', normal_label=0):
    ''' A raw file without its first trim_start_sec seconds, and without its last trim_end_sec seconds
    when those are all normal walking (raw label normal_label). '''
    t = df[time_col]
    df = df[t >= t.min() + trim_start_sec]
    if trim_end_sec > 0 and len(df):
        tail = df[time_col] > df[time_col].max() - trim_end_sec
        if (df.loc[tail, label_col] == normal_label).all():
            df = df[~tail]
    return df.reset_index(drop=True)

def get_bj_database(f_col=None, trim_start_sec=0, trim_end_sec=0, data_dir="Dataset/Dataset_BJ/"):
    all_cols = ['time',
                'acc_x', 'acc_y', 'acc_z',
                'gyro_x', 'gyro_y', 'gyro_z',
                'fog_label']
    feature_cols = [ 'acc_x', 'gyro_z'] if f_col==None else f_col
    label_col = 'fog_label'
    sample_rate = 50
    exclude_patients = ['004', '012']   # 004 and 012: right sensor only, no left
    mydb = Database(name="BJ", sample_rate=sample_rate,
                    feature_cols=feature_cols, label_col=label_col) 
    
    return get_database(data_dir, all_cols, feature_cols, label_col, exclude_patients, sample_rate, mydb,
                        trim_start_sec, trim_end_sec)

def get_database(dir_str, all_cols, feature_cols, label_col, exclude_patients, sample_rate, mydb:Database,
                 trim_start_sec=0, trim_end_sec=0):
    ''' trim_start_sec / trim_end_sec: each file loses its first trim_start_sec seconds, and its last
    trim_end_sec seconds when those are all normal walking (trim_recording), before the sides are put on
    one grid, e.g. 5 / 5. The default 0 / 0 loads the files whole. A file left with fewer than 2 samples
    is skipped. '''
    dir_path = Path(dir_str)
    if not dir_path.is_dir() or not any(p.is_dir() for p in dir_path.iterdir()):
        raise FileNotFoundError(
            f"Dataset not found at '{dir_path}'. Download the BHXC dataset and run "
            "Dataset/prepare_dataset.ipynb first: see Dataset/README.md for the steps.")

    # Layout: {root}/{patient_name}/{patient_name}_trial_{idx}/{patient_name}_trial_{idx}_{left,right}.csv
    patient_folder_paths = [p for p in dir_path.iterdir() if p.is_dir()]
    patient_folder_paths.sort()

    for patient_folder_path in patient_folder_paths:
        patient_name = patient_folder_path.name

        # Exclude outlier patients
        if patient_name in exclude_patients: continue

        cur_patient = Patient(patient_name)
        mydb.add_patient(cur_patient)

        trial_folder_paths = [p for p in patient_folder_path.iterdir() if p.is_dir()]
        trial_folder_paths.sort()

        for trial_folder_path in trial_folder_paths:
            trial_name = trial_folder_path.name

            cur_trial = Trial(name=trial_name, sample_rate=sample_rate,
                            feature_cols=feature_cols, label_col=label_col)
            cur_patient.add_trial(cur_trial)

            # Get all sensor-location csv files under trial folder
            trial_csv_paths = [f for f in trial_folder_path.iterdir() if f.suffix == '.csv']
            trial_csv_paths.sort()

            raw_dfs = {}
            for trial_csv_path in trial_csv_paths:
                if trial_csv_path.stem.endswith('_left'): sensor_loc = 'left'
                elif trial_csv_path.stem.endswith('_right'): sensor_loc = 'right'
                else: continue

                tmp_df = pd.read_csv(trial_csv_path)
                tmp_df = tmp_df.loc[:, ~tmp_df.columns.str.contains('^Unnamed')]
                tmp_df.columns = all_cols
                tmp_df = trim_recording(tmp_df, trim_start_sec, trim_end_sec, label_col=label_col)
                if len(tmp_df) < 2:
                    continue
                raw_dfs[sensor_loc] = tmp_df

            # The sides share a clock but can start and end at different times (ACT up to
            # 4.6 s, STAR's ends up to 28 s). Resample every side onto one grid over the
            # time all of them recorded, so row k is the same moment on each side.
            t_start = max(df['time'].min() for df in raw_dfs.values()) if raw_dfs else None
            t_end = min(df['time'].max() for df in raw_dfs.values()) if raw_dfs else None
            if raw_dfs and t_end <= t_start:
                raise ValueError(f"{trial_name}: the sensor locations' recordings don't overlap")

            for sensor_loc, tmp_df in raw_dfs.items():
                tmp_df = resample_df(tmp_df, sample_rate, t_start=t_start, t_end=t_end)
                # Heel-strike shocks (the ±4 g accelerometer often saturates) make the IMU ring for
                # 1-3 samples. In gyro_z every such spike is artifact (~0.5% of samples change).
                # acc_x is the shank's long, gravity axis in all three datasets: the impact itself
                # pushes it further along gravity and is real gait, so only the rebound the other way
                # is removed (~1%).
                # tmp_df['gyro_z'] = despike(tmp_df['gyro_z'].values, min_dev_std=1.2)
                # tmp_df['acc_x'] = despike(tmp_df['acc_x'].values, min_dev_std=1.5,
                #                           keep_sign=np.sign(tmp_df['acc_x'].median()))

                if sensor_loc == 'right':
                    oppo_cols = ['acc_y','gyro_y','acc_z','gyro_z',]
                    if 'mag_y' in feature_cols and 'mag_z'in feature_cols: oppo_cols + oppo_cols + ['mag_y','mag_z']
                    tmp_df[oppo_cols] = -tmp_df[oppo_cols] 
                
                cur_trial.add_df(sensor_loc, tmp_df)

    return mydb