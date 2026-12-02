import dataclasses
from dataclasses import dataclass
import numpy as np
import torch

@dataclass
class SequenceSet:
    x: np.ndarray
    step_time: np.ndarray
    side: np.ndarray
    y: np.ndarray
    episode: np.ndarray
    time_to_fog: np.ndarray

    def __len__(self):
        return len(self.y)

    def __getitem__(self, index):
        ''' The sequences at index (an index array, boolean mask or slice). '''
        return SequenceSet(*(getattr(self, name)[index] for name in self.field_names()))

    @staticmethod
    def field_names():
        return tuple(field.name for field in dataclasses.fields(SequenceSet))

    @property
    def last_label(self):
        return self.y[:, -1]

    def replace(self, **fields):
        return dataclasses.replace(self, **fields)

    def tensors(self):
        ''' The fields as torch tensors, keyed by name (shares memory). '''
        return {name: torch.from_numpy(np.ascontiguousarray(getattr(self, name))) for name in self.field_names()}

    @staticmethod
    def empty():
        return SequenceSet(x=np.empty((0, 0, 0, 0), dtype=np.float32),
                           step_time=np.empty((0, 0), dtype=np.float32),
                           side=np.empty((0, 0), dtype=np.float32),
                           y=np.empty((0, 0), dtype=np.int64),
                           episode=np.empty(0, dtype=np.int64),
                           time_to_fog=np.empty(0, dtype=np.float32))

    @staticmethod
    def concat(sets):
        sets = [s for s in sets if len(s)]
        if not sets:
            return SequenceSet.empty()
        return SequenceSet(*(np.concatenate([getattr(s, name) for s in sets])
                             for name in SequenceSet.field_names()))

def gather(episode, index_rows, episode_id=0):
    ''' Sequences made of a SegmentedEpisode's segments at index_rows: (n, seq_len)
    segment indices, increasing along each row. Each step_time is the gap to the
    previous segment in the same row; a row's first step keeps its gap to its
    predecessor in the episode (the window duration for the episode's first).
    episode_id is stored as every sequence's episode. '''
    idx = np.asarray(index_rows, dtype=np.int64)
    gaps = np.empty(idx.shape, dtype=np.float64)
    gaps[:, 0] = episode.step_time[idx[:, 0]]
    gaps[:, 1:] = np.diff(episode.start_time[idx], axis=1)
    return SequenceSet(x=episode.x[idx], step_time=gaps.astype(np.float32),
                       side=episode.side[idx], y=episode.y[idx],
                       episode=np.full(len(idx), episode_id, dtype=np.int64),
                       time_to_fog=(episode.fog_onset - episode.end_time[idx[:, -1]]).astype(np.float32))

def same_side_step_time(episode):
    ''' (n,) seconds from the previous segment of the same side to each segment's start: under GCB, the time since
    that leg's previous gait cycle. A side's first segment in the episode gets the window duration, as step_time's
    first segment does. With one side it equals step_time. '''
    gaps = np.full(len(episode), episode.window_duration, dtype=np.float64)
    for code in np.unique(episode.side):
        pos = np.flatnonzero(episode.side == code)
        gaps[pos[1:]] = np.diff(episode.start_time[pos])
    return gaps

def make_fixed_length_sequences(episodes, seq_len, first_end=0, same_side_gaps=False):
    ''' Every run of seq_len consecutive segments within each episode; episodes
    shorter than seq_len give none.

    first_end: skip sequences that end before segment index first_end of their
    episode. Every seq_len already skips the ends before seq_len - 1, so a test set
    built with first_end = (largest seq_len compared) - 1 scores every seq_len on
    the same moments; otherwise a longer seq_len drops each episode's first
    segments (the gait re-initiation after the previous FoG) from its test set.

    same_side_gaps: each step's step_time is the gap to the previous segment of the
    same side in the episode (same_side_step_time), instead of the gap to the previous
    segment of either side. For models that follow each leg separately (SideSplitCnnRnn). '''
    sets = []
    for i, episode in enumerate(episodes):
        starts = np.arange(max(0, first_end - seq_len + 1), len(episode) - seq_len + 1)
        if len(starts):
            idx = starts[:, None] + np.arange(seq_len)
            seqs = gather(episode, idx, episode_id=i)
            if same_side_gaps:
                seqs = seqs.replace(step_time=same_side_step_time(episode)[idx].astype(np.float32))
            sets.append(seqs)
    return SequenceSet.concat(sets)

def discard_sequences_with_any(seqs, discard_label):
    ''' Drop every sequence with discard_label at any step. '''
    return seqs[~(seqs.y == discard_label).any(axis=1)]

def discard_sequences_with_last(seqs, discard_label):
    ''' Drop every sequence whose last label is discard_label. '''
    return seqs[seqs.last_label != discard_label]

class SequenceDataset(torch.utils.data.Dataset):
    ''' A SequenceSet as a torch Dataset. Items, and the DataLoader's batches,
    are dicts keyed by SequenceSet's field names. transform: applied to each item
    as it is drawn (e.g. GaitAugment), so every epoch sees new variants. '''

    def __init__(self, seqs, transform=None):
        self.tensors = seqs.tensors()
        self.transform = transform

    def __len__(self):
        return len(self.tensors['y'])

    def __getitem__(self, index):
        item = {name: tensor[index] for name, tensor in self.tensors.items()}
        return self.transform(item) if self.transform is not None else item

class ClassBalancedSampler(torch.utils.data.Sampler):
    ''' Class-balanced sampling, redrawn every epoch (Kang et al., ICLR 2020).

    Each pass yields n_total indices split evenly across the last-label classes,
    with the same quotas as balance_sequences_by_last_label_to_count: a class with
    more than its quota gets a fresh draw without replacement, and a class with
    fewer gives every sequence once plus fresh random duplicates. Every epoch thus
    has the same size and balance, but the majority class rotates through all of
    its sequences instead of staying one fixed subset. Draws from torch's global
    RNG unless a generator is given, so it follows reset_seed().

    class_ratio: {label: weight} to split n_total unevenly instead, e.g.
    {0: 2, 1: 1} for 2 normal per pre-FoG. Quotas are n_total * weight / sum of
    the present classes' weights, rounded so they still sum to n_total; every
    class present in labels needs a weight.

    groups, group_ratio: sample from several sources at fixed shares, e.g. this
    patient and other patients. groups gives each sequence's source (same length as
    labels); group_ratio {group: weight} splits n_total across the sources (equal
    if None), and class_ratio then applies within each source. Each (source, class)
    cell is drawn as a class is above. '''

    def __init__(self, labels, n_total, generator=None, class_ratio=None, groups=None, group_ratio=None):
        labels = np.asarray(labels)
        if groups is None:
            if group_ratio is not None:
                raise ValueError('group_ratio needs groups')
            groups = np.zeros(len(labels), dtype=int)
            group_ratio = {0: 1}
        groups = np.asarray(groups)
        if len(groups) != len(labels):
            raise ValueError(f'groups has {len(groups)} entries for {len(labels)} labels')
        present = list(dict.fromkeys(groups.tolist()))
        if group_ratio is None:
            group_ratio = dict.fromkeys(present, 1)
        missing = [g for g in present if g not in group_ratio]
        if missing:
            raise ValueError(f'group_ratio has no weight for group(s) {missing}')
        group_total = sum(group_ratio[g] for g in present)

        self.class_idx, weights = [], []
        for g in (g for g in group_ratio if g in present):
            in_group = groups == g
            classes = np.unique(labels[in_group])
            if class_ratio is None:
                class_w = np.ones(len(classes))
            else:
                missing = [cls for cls in classes if cls not in class_ratio]
                if missing:
                    raise ValueError(f'class_ratio has no weight for label(s) {missing}')
                class_w = np.array([class_ratio[cls] for cls in classes], dtype=float)
            for cls, w in zip(classes, class_w):
                self.class_idx.append(torch.from_numpy(np.flatnonzero(in_group & (labels == cls))))
                weights.append(group_ratio[g] / group_total * w / class_w.sum())
        shares = n_total * np.array(weights, dtype=float)
        quotas = np.floor(shares + 1e-9).astype(int)
        # largest remainder: hand the leftover sequences to the biggest fractional parts
        # (ties to the earlier cell, so equal classes give the remainder to the first)
        quotas[np.argsort(quotas - shares, kind='stable')[:n_total - quotas.sum()]] += 1
        self.quotas = quotas.tolist()
        self.generator = generator

    def __len__(self):
        return sum(self.quotas)

    def __iter__(self):
        g = self.generator
        picks = []
        for idx, n in zip(self.class_idx, self.quotas):
            if len(idx) >= n:
                picks.append(idx[torch.randperm(len(idx), generator=g)[:n]])
            else:
                picks.append(torch.cat([idx, idx[torch.randint(len(idx), (n - len(idx),), generator=g)]]))
        if not picks:
            return iter([])
        order = torch.cat(picks)
        return iter(order[torch.randperm(len(order), generator=g)].tolist())

def sequence_loader(seqs, batch_size, shuffle, generator=None, balanced_total=None, class_ratio=None,
                    groups=None, group_ratio=None, transform=None):
    ''' DataLoader over seqs with dict batches. The last batch is dropped only
    when it would hold a single sequence, which BatchNorm can't train on.

    balanced_total: for training on an unbalanced seqs. Each epoch draws a new
    class-balanced set of balanced_total sequences (ClassBalancedSampler) instead
    of iterating seqs as they are; shuffle is then implied.

    class_ratio: with balanced_total, the per-epoch class mix as {label: weight},
    e.g. {0: 2, 1: 1} for 2:1 normal:pre-FoG. Default: equal.

    groups, group_ratio: with balanced_total, the per-epoch mix of sources, e.g.
    groups 0 for this patient's sequences and 1 for other patients', with
    group_ratio {0: 0.6, 1: 0.4}. class_ratio applies within each source.

    transform: applied to every item as it is drawn (training augmentation, e.g.
    GaitAugment); leave it None for valid/test loaders. '''
    dataset = SequenceDataset(seqs, transform)
    if balanced_total is None:
        if class_ratio is not None or groups is not None or group_ratio is not None:
            raise ValueError('class_ratio, groups and group_ratio need balanced_total')
        return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, generator=generator,
                                           drop_last=(len(dataset) % batch_size == 1))
    sampler = ClassBalancedSampler(seqs.last_label, balanced_total, generator=generator, class_ratio=class_ratio,
                                   groups=groups, group_ratio=group_ratio)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, sampler=sampler,
                                       drop_last=(len(sampler) % batch_size == 1))

def batch_to(batch, device):
    return {name: tensor.to(device) for name, tensor in batch.items()}

def predict(model, batch):
    ''' model's per-step logits for a dict batch (or SequenceSet.tensors()). '''
    return model(batch['x'], batch['step_time'], batch['side'])
