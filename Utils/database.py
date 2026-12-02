from dataclasses import dataclass
import pandas as pd
import numpy as np
import random

SIDE_CODES = {'left': -1.0, 'right': 1.0}

def side_code(sensor_locs):
    """ The side value of a segment cut from sensor_locs: the location's own code
    (left -1.0, right +1.0). """
    codes = []
    for loc in sensor_locs:
        if loc not in SIDE_CODES:
            raise KeyError(f"No SIDE_CODES entry for sensor location {loc!r}; known: {sorted(SIDE_CODES)}")
        codes.append(SIDE_CODES[loc])
    return float(np.mean(codes))

@dataclass
class SegmentedEpisode:
    """ One episode cut into segments, in time order: what the sequence models
    read. Sensor values and per-segment metadata are kept apart; the CNN only
    ever sees x, and each model input is a named field rather than a column.

      x           (n, window_size, n_sensor_ch) float32: the sensor channels.
      y           (n,) int64: each segment's last-row label.
      start_time  (n,) float64: seconds; each segment's first-row timestamp.
      side        (n,) float32: SIDE_CODES of the ankle each segment comes from.
      window_duration: seconds one segment spans; the first segment's
                  step_time, since it has no predecessor.
      fog_onset:  seconds; timestamp of the episode's first FoG row (earliest
                  side), NaN for a FoG-free episode. With end_time it gives each
                  segment's time to FoG, for event-level scoring.

    step_time is derived from start_time, so a sequence built from any subset
    of segments (e.g. with some dropped) gets its true gaps by construction. """
    x: np.ndarray
    y: np.ndarray
    start_time: np.ndarray
    side: np.ndarray
    window_duration: float
    name: str = ''
    fog_onset: float = float('nan')

    def __len__(self):
        return len(self.y)

    @property
    def end_time(self):
        """ (n,) seconds: each segment's last-row timestamp, where its label is
        taken and a prediction for it can first be made. """
        window_size = self.x.shape[1]
        return self.start_time + self.window_duration * (window_size - 1) / window_size

    @property
    def n_sensor_channels(self):
        return self.x.shape[-1]

    @property
    def step_time(self):
        """ (n,) seconds from the previous segment's start to each segment's. """
        gaps = np.empty(len(self.start_time), dtype=np.float64)
        if len(gaps):
            gaps[0] = self.window_duration
            gaps[1:] = np.diff(self.start_time)
        return gaps

class Trial:
    def __init__(self, name, sample_rate, feature_cols, label_col):
        self.name = name
        self.sample_rate = sample_rate
        self.feature_cols = feature_cols
        self.label_col = label_col
        self.dfs = {}
        self.episodes: list[Episode] = []

    def add_df(self, sensor_loc, df:pd.DataFrame):
        self.dfs[sensor_loc] = df

    def split_on_fog_transitions(self,  min_normal_sec, min_fog_sec, fog_label=2, keep_normal_episodes=False):
        ''' Split into sub-DataFrames, each holding one non-FoG run followed
        by the FoG run that immediately follows it (i.e. one FoG episode). The
        run after the trial's last FoG, or a whole FoG-free trial, has no FoG:
        it's kept only with keep_normal_episodes (see Episode.is_valid). '''

        self.episodes: list[Episode] = []
        dic_loc_episodes= {}
        for sensor_loc in self.dfs.keys():
            dic_loc_episodes[sensor_loc] = []
            non_idx = np.where(self.dfs[sensor_loc][self.label_col] != fog_label)[0]
            df = self.dfs[sensor_loc]
            if non_idx.size == 0:
                dic_loc_episodes[sensor_loc] = [df.copy()]
            else:
                # Ignore leading 2s
                # # leading 2s (before first non-2)
                # if non_idx[0] > 0:
                #     sub_trials_dfs.append(self.df.iloc[0:non_idx[0]].reset_index(drop=True))

                # split non-2 indices into contiguous runs
                runs = np.split(non_idx, np.where(np.diff(non_idx)!=1)[0] + 1)
                for i, run in enumerate(runs):
                    start = run[0]
                    next_start = runs[i+1][0] if i+1 < len(runs) else len(df)
                    dic_loc_episodes[sensor_loc].append(df.iloc[start:next_start].reset_index(drop=True))

        # Where the sides' labels end a sample apart, only some sides get a FoG-free run
        # after the last FoG (ACT files end on one label-0 sample). It has no partner on
        # the other side, so drop it.
        n_paired = min((len(eps) for eps in dic_loc_episodes.values()), default=0)
        for eps in dic_loc_episodes.values():
            if all((ep[self.label_col] != fog_label).all() for ep in eps[n_paired:]):
                del eps[n_paired:]

        episode_counts = {loc: len(eps) for loc, eps in dic_loc_episodes.items()}
        assert len(set(episode_counts.values())) <= 1, \
            f"{self.name} sensor locations disagree on episode count: {episode_counts}"
        episode_num = next(iter(episode_counts.values()), 0)

        # Append episode if it is valid
        for i in range(episode_num):
            dict_loc_df = {}
            for sensor_loc in self.dfs.keys():
                dict_loc_df[sensor_loc] = dic_loc_episodes[sensor_loc][i]
            tmp = Episode(name=self.name+f"_Episode_{i}",
                          dfs = dict_loc_df,
                          sample_rate=self.sample_rate,
                          feature_cols=self.feature_cols,
                          label_col=self.label_col 
            )
            if tmp.is_valid(min_normal_sec, min_fog_sec, keep_normal_episodes): self.episodes.append(tmp)

class Episode:
    def __init__(self, name, dfs, sample_rate, feature_cols, label_col):
        self.name = name
        self.sample_rate = sample_rate
        self.feature_cols = feature_cols
        self.label_col = label_col
        self.dfs = dfs

    def get_normal_and_fog_duration(self):
        import itertools
        nf_duration = {}
        for sensor_loc in self.dfs:
            prev_label, prev_duration = None, 0
            for label, group in itertools.groupby(self.dfs[sensor_loc][self.label_col].values):
                duration = sum(1 for _ in group) / self.sample_rate
                if label == 2:
                    normal_duration = prev_duration if prev_label == 0 else 0
                    nf_duration[sensor_loc] = (normal_duration, duration)
                prev_label, prev_duration = label, duration
        return nf_duration


    @property
    def has_fog(self):
        return any((df[self.label_col] == 2).any() for df in self.dfs.values())

    def is_valid(self, min_normal_sec, min_fog_sec, keep_normal_episodes=False):
        ''' A FoG episode needs >= min_normal_sec of normal gait right before
        >= min_fog_sec of FoG. An episode with no FoG on any side is entirely
        normal walking: valid only with keep_normal_episodes, and only if every
        side is all normal (label 0) for >= min_normal_sec. '''
        nf_duration = self.get_normal_and_fog_duration()
        if not nf_duration:
            return keep_normal_episodes and all(
                (df[self.label_col] == 0).all() and len(df) / self.sample_rate >= min_normal_sec
                for df in self.dfs.values())

        for sensor_loc in nf_duration.keys():
            n,f = nf_duration[sensor_loc]
            if n<min_normal_sec or f<min_fog_sec: return False
        return True

    def get_filtered_dfs(self, cutoff):
        ''' First-order Butterworth low-pass of every feature column, run forward
        only, so each output sample uses only the samples up to it. The filter
        starts in steady state at the first sample, which is also available at
        that time. It lags the signal by ~1.5 samples at low frequencies. '''
        from scipy.signal import butter, lfilter, lfilter_zi

        filtered_dfs = {}
        nyquist = 0.5 * self.sample_rate
        if cutoff > nyquist-1:
            print(f"cutoff {cutoff} need to be smaller than nyquist {nyquist}")
            return
        b, a = butter(N=1, Wn=cutoff / nyquist, btype='low')
        zi = lfilter_zi(b, a)

        # Filter for each df from each sensor location
        for sensor_loc in self.dfs.keys():
            filtered_df = self.dfs[sensor_loc].copy()
            try:
                for col in self.feature_cols:
                    x = filtered_df[col].values
                    filtered_df[col] = lfilter(b, a, x, zi=zi * x[0])[0]
            except Exception:
                print(self.name)
            filtered_dfs[sensor_loc] = filtered_df

        return filtered_dfs

    def get_gyro_zero_crossing_indices(self, sensor_loc, window_size:int):
        ''' Gait-cycle onsets (rows) of sensor_loc. The gyro_z data are filtered by a causal first-order
        Butterworth low-pass filter with a cutoff frequency of 5 Hz, and each gait-cycle onset is identified as
        the local minimum preceding a positive zero crossing in the filtered data. Real time: at sample t, only
        samples t-2, t-1 and t are used. '''
        ref_col = "gyro_z"
        assert ref_col in self.feature_cols, f"GCB requires gyro_z, which is not in feature_cols {self.feature_cols}"

        gyro_z = self.get_filtered_dfs(cutoff=5)[sensor_loc][ref_col].values

        zero_crossing_indices = []
        last_minima_i = 0
        crossing_val = -0.05      # the positive zero crossing is taken at -0.05 instead of 0, for a more stable detection
        minima_threshold = -0.5   # a local minimum must be below -0.5

        for t in range(2, len(gyro_z)-window_size):
            # sample t-1 is a local minimum
            if gyro_z[t-2] > gyro_z[t-1] < gyro_z[t] and gyro_z[t-1] < minima_threshold:
                last_minima_i = t-1
            # positive zero crossing between t-1 and t, within 0.5 s of the last local minimum
            if gyro_z[t-1] < crossing_val <= gyro_z[t] \
                and (t-1)-last_minima_i <= self.sample_rate//2 \
                and last_minima_i not in zero_crossing_indices \
                and last_minima_i != 0:
                # gait-cycle onsets are at least 25 samples (0.5 s) apart
                if len(zero_crossing_indices)==0 or \
                    last_minima_i-zero_crossing_indices[-1] >= 25:
                    zero_crossing_indices.append(last_minima_i)
        return zero_crossing_indices
    
    def cut_segments(self, sensor_loc, starts, window_size:int):
        ''' Slice rows [i, i+window_size) of sensor_loc's df at every start row i.

        Returns:
            tuple (list, list):
                segments (list): DataFrames, each window_size rows long.
                labels (list): each segment's last-row label.
        '''
        df = self.dfs[sensor_loc]
        segments = [df.iloc[i: i+window_size].copy() for i in starts]
        labels = [seg[self.label_col].values[-1] for seg in segments]
        return segments, labels

    def get_segments_labels(self, window_size:int):
        ''' Gait-cycle-based (GCB) segmentation: cut each sensor location into
        window_size-long segments, one starting at every detected gait-cycle
        onset (get_gyro_zero_crossing_indices). With two ankles, each side is
        cut at its own onsets.

        Stores, per sensor location, the segments, their labels (each its last
        row's) and the rows they were cut at (seg_starts).

        Returns:
            tuple (dict, dict): {sensor_loc: [segment DataFrames]} and
                {sensor_loc: [labels]}.
        '''
        self.window_size = window_size
        sensor_locs = sorted(self.dfs.keys())
        starts = {loc: self.get_gyro_zero_crossing_indices(loc, window_size) for loc in sensor_locs}
        self.seg_starts, self.segments, self.labels = starts, {}, {}
        for sensor_loc in sensor_locs:
            self.segments[sensor_loc], self.labels[sensor_loc] = \
                self.cut_segments(sensor_loc, starts[sensor_loc], window_size)
        return self.segments, self.labels

    def segment(self, window_size:int):
        ''' Cut and join this episode: get_segments_labels() then
        combine_segments(). Returns a SegmentedEpisode. '''
        self.get_segments_labels(window_size=window_size)
        return self.combine_segments()

    def combine_segments(self):
        ''' Join the per-side segments get_segments_labels() cut into the one
        sequence the CNN+RNN reads:

          unilateral (1 side): that side's segments, in time order.
          bilateral: every segment from both sides, ordered by start time, so
            the sequence alternates between the ankles. Left and right can
            start on the same timestamp; the sort is stable, so a tie puts the
            right ankle first.

        Each output segment also records its start time (the gaps between
        segments, SegmentedEpisode.step_time, are derived from it) and its side
        (SIDE_CODES: left -1.0, right +1.0), the model's cue for which leg the
        segment comes from.

        Returns:
            SegmentedEpisode. Each label is the segment's last sample's label.
        '''
        sensor_locs = sorted(self.segments.keys())
        pooled = [
            (seg['time'].iloc[0], seg[self.feature_cols].values, side_code([loc]), label)
            for loc in reversed(sensor_locs)
            for seg, label in zip(self.segments[loc], self.labels[loc])
        ]
        pooled.sort(key=lambda item: item[0])
        xs = [values for _, values, _, _ in pooled]
        fog_times = [df['time'].values[df[self.label_col].values == 2] for df in self.dfs.values()]
        fog_onset = min((float(t[0]) for t in fog_times if len(t)), default=float('nan'))
        return SegmentedEpisode(
            x=np.asarray(xs, dtype=np.float32).reshape(len(xs), self.window_size, len(self.feature_cols)),
            y=np.asarray([label for *_, label in pooled], dtype=np.int64),
            start_time=np.asarray([t for t, *_ in pooled], dtype=np.float64),
            side=np.asarray([side for _, _, side, _ in pooled], dtype=np.float32),
            window_duration=self.window_size / self.sample_rate,
            name=self.name, fog_onset=fog_onset)

class Patient:
    def __init__(self, name):
        self.name = name
        self.trials : list[Trial] = []
    
    def add_trial(self, trial:Trial):
        self.trials.append(trial)

    def get_episodes(self):
        all_episodes = []
        for trial in self.trials:
            all_episodes = all_episodes + trial.episodes
        self.episodes: list[Episode] = []
        self.episodes =  all_episodes

    def split_episode_indices(self, test_ratio, valid_ratio=0.0):
        ''' (train, valid, test) episode indices. Episode 0 is always train.

        Test: max(1, int(n * test_ratio)) of the other episodes, drawn first with the
        global random -- the same draw as without valid, so a seed gives the same test
        episodes either way. Valid (valid_ratio > 0): max(1, int(n * valid_ratio)) of the
        remaining episodes other than 0, drawn next. '''
        self.get_episodes()
        n = len(self.episodes)
        n_test = max(1, int(n * test_ratio))
        n_valid = max(1, int(n * valid_ratio)) if valid_ratio > 0 else 0
        assert n >= 1 + n_test + n_valid, \
            f"patient {self.name}: {n} episodes can't give 1 train + {n_test} test + {n_valid} valid"
        test_idx = random.sample(range(1, n), n_test)
        rest = [i for i in range(1, n) if i not in test_idx]
        valid_idx = random.sample(rest, n_valid) if n_valid else []
        train_idx = [i for i in range(n) if i not in test_idx and i not in valid_idx]
        return train_idx, valid_idx, test_idx

    def segmented(self, indices, window_size):
        ''' GCB-segment the episodes at indices; episodes with no segments are left out. '''
        episodes = [self.episodes[i].segment(window_size) for i in indices]
        return [episode for episode in episodes if len(episode)]

    def get_spec_train_test(self, window_size:int, test_ratio):
        ''' Split this patient's episodes, then GCB-segment each one.

        Episode 0 is always train; max(1, int(n * test_ratio)) of the others
        are drawn with the global random. Episodes that yield no segments are
        left out.

        Returns:
            tuple (list, list): train and test SegmentedEpisodes.
        '''
        train_idx, _, test_idx = self.split_episode_indices(test_ratio)
        return self.segmented(train_idx, window_size), self.segmented(test_idx, window_size)

class Database:
    def __init__(self, name, sample_rate, feature_cols, label_col):
        self.name = name
        self.sample_rate = sample_rate
        self.feature_cols = feature_cols
        self.label_col = label_col
        self.input_channels = len(feature_cols)
        self.patients: list[Patient] = []
    
    def add_patient(self, patient:Patient):
        self.patients.append(patient)

    def get_patient(self, name):
        for patient in self.patients:
            if patient.name == name:
                return patient 
        raise ValueError(f"Unrecognized name {name} in {[p.name for p in self.patients]}")
        

    def split_filter_fog_episodes(self, min_normal_sec=10, min_fog_sec=3, keep_normal_episodes=False):
        ''' keep_normal_episodes also keeps episodes that are entirely normal
        walking (a FoG-free trial, or the run after a trial's last FoG) if at
        least min_normal_sec long. Their segments are all label 0. '''
        for patient in self.patients:
            for trial in patient.trials:
                trial.split_on_fog_transitions(min_normal_sec, min_fog_sec,
                                               keep_normal_episodes=keep_normal_episodes)

    def keep_unilateral_trials(self):
        ''' Make every trial single-sided instead of dropping bilateral ones: a
        trial with more than one sensor location is reduced to just its first
        location (alphabetically, e.g. 'left' before 'right') rather than
        being discarded. This keeps every patient in the unilateral
        comparison, including ones that happen to have bilateral data, so a
        bilateral patient's own trials can be compared against a
        same-patient pseudo-unilateral version of themselves.

        Safe to call either before or after split_filter_fog_episodes(): both
        trial.dfs and any already-built trial.episodes[i].dfs are trimmed the
        same way, since episodes are split off a separate copy of the data and
        don't pick up a later change to trial.dfs on their own. '''
        for patient in self.patients:
            for trial in patient.trials:
                trial.dfs = self._keep_first_sensor_loc(trial.dfs)
                for episode in trial.episodes:
                    episode.dfs = self._keep_first_sensor_loc(episode.dfs)

    def keep_bilateral_trials(self):
        ''' Drop every trial that doesn't have exactly two sensor locations,
        keeping only trials with both sides recorded. '''
        self._filter_trials_by_sidedness(n_sides=2)

    def _keep_first_sensor_loc(self, dfs):
        ''' dfs, trimmed to just its alphabetically-first sensor location (e.g.
        'left' before 'right') if it has more than one. Shared by
        Database.keep_unilateral_trials for both a trial's own dfs and any of its
        already-split episodes' dfs. '''
        if len(dfs) <= 1:
            return dfs
        first_loc = sorted(dfs.keys())[0]
        return {first_loc: dfs[first_loc]}


    def _filter_trials_by_sidedness(self, n_sides):
        for patient in self.patients:
            patient.trials = [
                trial for trial in patient.trials
                if len(trial.dfs) == n_sides
            ]

    def relabel_fog_to_2(self):
        for patient in self.patients:
            for trial in patient.trials:
                for sen_loc in trial.dfs.keys():
                    df = trial.dfs[sen_loc]
                    label_col = self.label_col
                    # Change all FoGClass values from 1 to 2
                    df.loc[df[label_col] == 1, label_col] = 2

    def generate_pre_fog_label(self, preFoG_duration):
        for patient in self.patients:
            for trial in patient.trials:
                for episode in trial.episodes:
                    for sen_loc in episode.dfs.keys():
                        df = episode.dfs[sen_loc]
                        label_col = self.label_col
                        # Find the indices where FoGClass changes from 0 to 2 (start of FoG episode)
                        fog_starts = df.index[(df[label_col].shift(1) == 0) & (df[label_col] == 2)].tolist()
                        # Iterate through each FoG start index
                        for start_idx in fog_starts:
                            # Calculate the start index for the pre_len rows before the FoG episode
                            pre_fog_start = max(0, start_idx - int(preFoG_duration * self.sample_rate))
                            # Label the pre_len rows before the FoG episode as 1, but only if the original value is 0
                            df.loc[pre_fog_start:start_idx-1, label_col] = df.loc[pre_fog_start:start_idx-1, label_col].apply(lambda x: 1 if x == 0 else x)

    def generate_exclude_label(self, exclude_duration):
        if exclude_duration ==0: return 
        for patient in self.patients:
            for trial in patient.trials:
                for episode in trial.episodes:
                    for sen_loc in episode.dfs.keys():
                        df = episode.dfs[sen_loc]
                        label_col = self.label_col
                        # Find the indices where FoGClass changes from 0 to 1 (start of PreFoG episode)
                        fog_starts = df.index[(df[label_col].shift(1) == 0) & (df[label_col] == 1)].tolist()
                        # Iterate through each FoG start index
                        for start_idx in fog_starts:
                            # Calculate the start index for the pre_len rows before the FoG episode
                            pre_fog_start = max(0, start_idx - int(exclude_duration * self.sample_rate))
                            # Label the pre_len rows before the FoG episode as -1, but only if the original value is 0
                            df.loc[pre_fog_start:start_idx-1, label_col] = df.loc[pre_fog_start:start_idx-1, label_col].apply(lambda x: -1 if x == 0 else x)

    def filter_patients(self, min_episode_no = 4):
        ''' Drop patients with fewer than min_episode_no FoG episodes. Entirely
        normal episodes don't count, so keeping them never changes which
        patients are in. '''
        for patient in self.patients:
            patient.get_episodes()
        self.patients = [p for p in self.patients if sum(ep.has_fog for ep in p.episodes) >= min_episode_no]

    def compute_global_stats(self):
        """Compute and store global min/max/mean/std and maxabs across dataset."""
        agg = {col: [] for col in self.feature_cols}
        for patient in self.patients:
            for trial in patient.trials:
                for df in trial.dfs.values():
                    for col in self.feature_cols:
                        agg[col].append(df[col].values)
        stats = {}
        for col in self.feature_cols:
            assert len(agg[col]) != 0, f"len(agg[col]) == 0 for col{col}"
            all_vals = np.concatenate(agg[col])
            mn = float(np.nanmin(all_vals))
            mx = float(np.nanmax(all_vals))
            mean = float(np.nanmean(all_vals))
            std = float(np.nanstd(all_vals)) if float(np.nanstd(all_vals)) != 0 else 1.0
            maxabs = max(abs(mn), abs(mx))
            lower_qt_1 = float(np.percentile(all_vals, 1))
            higher_qt_99 = float(np.percentile(all_vals, 99))
            lower_qt_5 = float(np.percentile(all_vals, 5))
            higher_qt_95 = float(np.percentile(all_vals, 95))
            lower_qt_15 = float(np.percentile(all_vals, 15))
            higher_qt_85 = float(np.percentile(all_vals, 85))
            lower_qt_25 = float(np.percentile(all_vals, 25))
            higher_qt_75 = float(np.percentile(all_vals, 75))
            if maxabs == 0: maxabs = 1.0
            stats[col] = {'min': mn, 'max': mx, 'mean': mean, 'std': std, 'maxabs': maxabs, 
                          'lower_qt_1':lower_qt_1, 'higher_qt_99':higher_qt_99,
                          'lower_qt_5':lower_qt_5, 'higher_qt_95':higher_qt_95, 
                          'lower_qt_15':lower_qt_15, 'higher_qt_85':higher_qt_85, 
                          'lower_qt_25':lower_qt_25, 'higher_qt_75':higher_qt_75, 
                          }
        self.global_stats = stats
        return stats

    def normalize_features(self, per_patient=False):
        ''' z-score every feature column, by default with one mean/std for the whole database.
        per_patient=True uses each patient's own mean/std over all of their recordings
        (label-free), so a given change in gait is the same size in every patient: needed when
        one patient's model learns from the others' data (population pretraining). Also moves
        the GCB detector's fixed thresholds to each patient's own gyro scale. '''
        if per_patient:
            for patient in self.patients:
                if not patient.trials:  # e.g. no bilateral trial left after keep_bilateral_trials
                    continue
                for col in self.feature_cols:
                    values = np.concatenate([df[col].values for trial in patient.trials for df in trial.dfs.values()])
                    mean, std = np.nanmean(values), np.nanstd(values)
                    std = std if std != 0 else 1.0
                    for trial in patient.trials:
                        for df in trial.dfs.values():
                            df[col] = (df[col] - mean) / std
            return
        self.compute_global_stats()
        # apply global normalization to every trial
        for patient in self.patients:
            for trial in patient.trials:
                for df in trial.dfs.values():
                    for col in self.feature_cols:
                        s = self.global_stats[col]
                        mean, std = s['mean'], s['std']
                        df[col] = (df[col] - mean) / std
