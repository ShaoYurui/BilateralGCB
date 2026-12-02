import random
import torch
import numpy as np

def reset_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def get_device():
    ''' Single source of truth for "which device do we train/run on" --
    CUDA if it's available, CPU otherwise. train.py moves a model here once
    (in train_and_test_sequntial) and everywhere else that needs a device
    (run_rnn_epoch, get_rnn_preds, models.py's RNN init_hidden, ...) reads it
    back off the model's own parameters instead of re-deciding it, so a model
    can never end up straddling two devices. '''
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def infer_input_channels(train_episodes, test_episodes=None):
    ''' Sensor-channel count of this patient's SegmentedEpisodes, read off the
    data. test_episodes is only a fallback for an empty train split. '''
    for episodes in (train_episodes, test_episodes or []):
        for episode in episodes:
            if len(episode):
                return episode.n_sensor_channels
    raise ValueError("No segments to infer input_channels from -- train and test splits are both empty")
