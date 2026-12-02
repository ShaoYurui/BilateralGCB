import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm.notebook import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_auc_score
from torch.optim.lr_scheduler import ExponentialLR
from NN.helper import get_device
torch.set_num_threads(int(os.environ.get('TBME_TORCH_THREADS', 2)))
from NN.sequences import batch_to, predict

def build_optimizer(model, learning_rate, weight_decay):
    ''' Adam with weight decay on every parameter. (The research code also excluded the parameters of
    LTC cells from decay; none of the models here has LTC cells, so the second group stays empty.) '''
    optimizer = optim.Adam([
        {'params': list(model.parameters()), 'weight_decay': weight_decay},
        {'params': [], 'weight_decay': 0.0},
    ], lr=learning_rate)
    return optimizer

def freeze_module(module):
    ''' Freezes a submodule in place -- e.g. freeze_module(model.cnn) after
    the encoder is pretrained, so a later train_and_test_sequntial
    call only updates the RNN head. requires_grad=False alone stops gradient
    descent (build_optimizer's Adam skips any param whose .grad is None), but
    isn't enough on its own: the outer model's own .train()/.eval() calls (see
    run_rnn_epoch) recurse into every submodule regardless of requires_grad, which
    would still let BatchNorm's running stats drift and Dropout keep masking on
    every "training" epoch. Overriding .train() as a no-op locks this module in
    eval() permanently, even when the parent model is in train mode. '''
    for p in module.parameters():
        p.requires_grad = False
    module.eval()
    module.train = lambda mode=True: module
    return module

class WeightEma:
    ''' Exponential moving average of a model's floating-point state (parameters and
    BatchNorm statistics), updated after every optimizer step. swap() exchanges the
    model's weights with the average, so calling it twice restores them. '''
    def __init__(self, model, decay):
        self.model, self.decay = model, decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self):
        for k, v in self.model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].mul_(self.decay).add_(v.detach(), alpha=1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    @torch.no_grad()
    def swap(self):
        current = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        self.model.load_state_dict(self.shadow)
        self.shadow = current

def train_and_test_sequntial(model, train_batches, test_batches, epoch ,learning_rate,
                             weight_decay=1e-2, verbose=False, freeze_at=None, patience=None,
                             select_metric='f1_macro', threshold=None, average_last=0, lr_gamma=0.95,
                             ema_decay=None, label_smoothing=0.0, buffer_scoring='excluded', test_last=None):
    ''' freeze_at: train model.cnn together with the rest for the first freeze_at
    epochs, then freeze it (freeze_module) for the remaining ones. 0 freezes it
    before the first epoch, freeze_at >= epoch never does. None leaves model.cnn as
    the caller set it (e.g. frozen by freeze_module beforehand); with a number the
    CNN must still be trainable when passed in.

    patience: early stopping, with a validation set passed as test_batches. Training
    stops once select_metric has gone that many evaluations without beating its best;
    best_record() picks the best one from the returned metrics.

    threshold: decision threshold for the test_batches passes (None: argmax). Each test
    record also keeps 'y_raw' (raw last labels) and 'y_prob' (P(pre-FoG)), e.g. for
    best_threshold().

    lr_gamma: the learning rate is multiplied by this after every evaluated epoch
    (ExponentialLR; 1.0 keeps it constant).

    average_last: stochastic weight averaging -- also score ONE model whose weights are
    the mean of the model's weights after each of its last average_last epochs. After
    training they are loaded into the model, and one more record pair (epoch = `epoch`)
    holds that averaged model's test scores; its train record repeats the last epoch's.

    ema_decay: keep an exponential moving average of the weights, updated after every
    optimizer step (WeightEma). Every test pass then scores the averaged model, and
    it is loaded into the model when training ends. Still one model per epoch.

    label_smoothing: CrossEntropyLoss label smoothing on the training passes only.

    buffer_scoring: how buffer (-1) endpoints of test_batches count in the test metrics:
    'excluded' (default, dropped), 'latched' (normal until the model's first alarm in each
    buffer run, pre-FoG after it) or 'unconstrained' (any prediction correct); see
    score_buffer. Training batches never contain buffer endpoints.

    test_last: run the test pass only in the last test_last epochs (None: every epoch; 0: never), to save time when
    only the last epochs are scored (the notebooks' last_epoch_window). The other epochs still train, step the lr
    schedule and keep a train record; their test record has NaN metrics (same keys) and no predictions. A skipped pass
    still draws the one random number a test DataLoader's iterator takes from torch's global RNG, so training, and the
    test records that are kept, are identical to a run that tests every epoch. '''
    if freeze_at is not None and freeze_at > 0 and not any(p.requires_grad for p in model.cnn.parameters()):
        raise ValueError("model.cnn is already frozen; drop the freeze_module call when passing freeze_at")
    # Single point where the model commits to a device -- GPU if one's
    # available, otherwise CPU. Everything downstream (run_rnn_epoch's batch
    # transfers, models.py's RNN init_hidden) reads the device back off the
    # model's own parameters rather than deciding it again, so training never
    # ends up split across two devices.
    model.to(get_device())

    validate_every_n = max(1, epoch//100)

    # Training setup
    optimizer = build_optimizer(model, learning_rate, weight_decay)
    # scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5)
    scheduler = ExponentialLR(optimizer, gamma=lr_gamma)
    ema = None
    if ema_decay is not None:
        ema = WeightEma(model, ema_decay)
        optimizer.register_step_post_hook(lambda *_: ema.update())
    train_metrics, test_metrics = [],[]
    best_score, since_best = -np.inf, 0
    swa_state, swa_n = None, 0
    epoch_pbar = range(epoch)
    if verbose:
        epoch_pbar = tqdm(epoch_pbar, desc=f'Training Sequential', leave=False)

    for i in epoch_pbar:
        if freeze_at is not None and i == freeze_at:
            freeze_module(model.cnn)
        epoch_train_loss, train_mat, _, _ = run_rnn_epoch(
            model, train_batches, isTraining=True, optimizer=optimizer, label_smoothing=label_smoothing)
        if average_last and i >= epoch - average_last:
            # running mean of the weights (and BatchNorm statistics) over the last epochs
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            if swa_n == 0:
                swa_state = state
            else:
                for k, v in state.items():
                    if v.is_floating_point():
                        swa_state[k] += (v - swa_state[k]) / (swa_n + 1)
                    else:
                        swa_state[k] = v
            swa_n += 1
        if test_last is not None and i < epoch - test_last:
            # No test pass: keep the RNG stream of one (DataLoader.__iter__ draws its base seed) and the lr schedule.
            if isinstance(test_batches, torch.utils.data.DataLoader):
                torch.empty((), dtype=torch.int64).random_(generator=test_batches.generator)
            scheduler.step()
            train_metrics.append({'epoch': i, 'metrics': train_mat})
            test_metrics.append({'epoch': i, 'metrics': {k: np.nan for k in train_mat},
                                 'y_true': None, 'y_pred': None, 'y_raw': None, 'y_prob': None})
        elif i%validate_every_n==0 or i==epoch-1:
            details = {}
            if ema is not None:
                ema.swap()
            epoch_test_loss, test_mat, test_labels, test_preds = run_rnn_epoch(
                model, test_batches, isTraining=False, threshold=threshold, details=details,
                buffer_scoring=buffer_scoring)
            if ema is not None:
                ema.swap()
            scheduler.step()
            train_metrics.append({
                'epoch': i,
                'metrics': train_mat
            })
            test_metrics.append({
                'epoch': i,
                'metrics': test_mat,
                # Per-sample labels/preds, kept outside 'metrics' so
                # save_performance_metrics (which only reads 'epoch'/'metrics')
                # is unaffected. Lets callers pool predictions across groups
                # (e.g. patients) before scoring -- see get_rnn_preds.
                # y_true / y_pred are the pair the metrics were scored on (after
                # buffer_scoring; shorter under 'excluded'); y_raw / y_prob cover the
                # whole pass in time order.
                'y_true': test_labels,
                'y_pred': test_preds,
                'y_raw': details['labels_raw'],
                'y_prob': details['probs'],
            })
            if verbose:
                epoch_pbar.set_postfix({
                    'train_loss': f'{epoch_train_loss:.4f}',
                    'test_loss': f'{epoch_test_loss:.4f}'
                })
            if patience is not None:
                score = test_mat[select_metric]
                if score > best_score:  # NaN never counts as better
                    best_score, since_best = score, 0
                else:
                    since_best += 1
                    if since_best >= patience:
                        break

    if ema is not None:
        ema.swap()   # the model keeps the averaged weights
    if average_last and swa_n:
        model.load_state_dict(swa_state)
        details = {}
        _, test_mat, test_labels, test_preds = run_rnn_epoch(
            model, test_batches, isTraining=False, threshold=threshold, details=details,
            buffer_scoring=buffer_scoring)
        train_metrics.append({'epoch': epoch, 'metrics': dict(train_metrics[-1]['metrics'])})
        test_metrics.append({'epoch': epoch, 'metrics': test_mat, 'y_true': test_labels, 'y_pred': test_preds,
                             'y_raw': details['labels_raw'], 'y_prob': details['probs']})

    return train_metrics, test_metrics

def run_rnn_epoch(model, batches, isTraining, optimizer=None, threshold=None, details=None, label_smoothing=0.0,
                  buffer_scoring='excluded'):
    ''' One pass over batches. threshold: on eval passes, predict pre-FoG when
    P(pre-FoG) > threshold instead of argmax (None). details: a dict to fill with the
    pass's raw last labels (buffer -1 kept, time order), P(pre-FoG) and predictions, all
    over the whole pass.
    label_smoothing: passed to the loss (training passes).
    buffer_scoring: how buffer (-1) endpoints count in the metrics (score_buffer). The
    returned labels / preds are the scored pair, so under 'excluded' they are shorter than
    details' full-pass labels_raw / probs. AUC and event metrics never depend on it. '''
    if isTraining and optimizer is None:
        raise ValueError("optimizer required when training=True")
    model.train() if isTraining else model.eval()
    device = next(model.parameters()).device
    total_loss = torch.zeros((), device=device)
    total_size = 0
    all_labels, all_preds, all_probs = [], [], []
    all_episodes, all_time_to_fog, all_gaps = [], [], []

    # enable/disable grad based on mode
    with torch.set_grad_enabled(isTraining):
        for batch in batches:
            batch = batch_to(batch, device)
            batch_seqs_labels = batch['y']
            if isTraining:
                optimizer.zero_grad()
            # Checked on the raw labels: compute_rnn_loss rewrites -1 targets to the
            # prediction, so they'd never show up in its returned targets.
            assert not isTraining or not (batch_seqs_labels[:, -1] == -1).any(), \
                "Training batches contains -1 as last label"
            batch_logits = predict(model, batch)
            loss, preds, targets  = compute_rnn_loss(batch_logits, batch_seqs_labels, label_smoothing)
            if isTraining:
                loss.backward()
                optimizer.step()

            # Kept as GPU tensors and only pulled to host once, after the loop
            # (see below) -- a per-batch .cpu()/.item() here would force a
            # CUDA sync on every batch, which is the main reason tiny,
            # sequential per-timestep RNN work like this can run slower on
            # GPU than CPU: it turns async kernel-launch pipelining into one
            # blocking round-trip per batch.
            all_preds.append(preds)
            all_labels.append(targets)
            all_probs.append(torch.softmax(batch_logits[-1].detach(), dim=1)[:, 1])
            if not isTraining:
                all_episodes.append(batch['episode'])
                all_time_to_fog.append(batch['time_to_fog'])
                all_gaps.append(batch['step_time'][:, -1])
            cur_batch_size = batch_seqs_labels.size(0)
            total_loss += loss.detach() * cur_batch_size
            total_size += cur_batch_size

    avg_loss = (total_loss.item() / total_size if total_size > 0 else float('nan'))
    all_labels = torch.cat(all_labels).cpu().tolist() if all_labels else []
    all_preds = torch.cat(all_preds).cpu().tolist() if all_preds else []
    all_probs = torch.cat(all_probs).cpu().numpy() if all_probs else np.array([])
    if threshold is not None and not isTraining:
        all_preds = (all_probs > threshold).astype(int).tolist()
    if details is not None:
        details.update(labels_raw=list(all_labels), probs=all_probs, preds=list(all_preds))
    # Threshold-free, on the 0/1 targets only (before resolve_buffer_targets turns
    # buffer targets into the model's own predictions).
    auc = last_step_auc(all_labels, all_probs)
    # Event-level scores need the raw labels in time order: eval passes only (training
    # batches are resampled and shuffled), and before resolve_buffer_targets.
    if all_episodes:
        events = event_metrics(all_labels, all_preds, torch.cat(all_episodes).cpu().numpy(),
                               torch.cat(all_time_to_fog).cpu().numpy(), torch.cat(all_gaps).cpu().numpy())
    else:
        events = dict.fromkeys(EVENT_KEYS, np.nan)
    all_labels, all_preds = score_buffer(all_labels, all_preds, buffer_scoring)
    performance_mat = compute_performance_mat(all_labels, all_preds)
    performance_mat['loss'] = avg_loss
    performance_mat['auc'] = auc
    performance_mat.update(events)
    return avg_loss, performance_mat, all_labels, all_preds

def last_step_auc(labels, probs):
    ''' ROC AUC of P(pre-FoG) over the sequences whose last label is 0 or 1
    (buffer -1 left out); NaN unless both classes are present. '''
    labels, probs = np.asarray(labels), np.asarray(probs)
    keep = (labels == 0) | (labels == 1)
    if len(np.unique(labels[keep])) < 2:
        return np.nan
    return roc_auc_score(labels[keep], probs[keep])

def compute_rnn_loss(batch_logits, batch_seqs_labels, label_smoothing=0.0):
    # batch_logits:         [seq][batch][output_channels]
    # batch_seqs_labels:    [batch][seq]
    batch_last_outputs = batch_logits[-1] # pred at the last step
    batch_last_labels = batch_seqs_labels[:,-1] # label at the last step
    preds = torch.argmax(batch_last_outputs, dim=1)

    # -1 is the exclusion buffer just before pre-FoG onset. For the loss (only
    # ever reported on eval -- training batches never contain -1) its target is
    # just the prediction, so CrossEntropyLoss never sees an out-of-range -1.
    # The returned targets keep the raw -1: turning them into real 0/1 targets
    # needs the whole buffer run in order, which one batch doesn't have -- the
    # callers do that once per pass with resolve_buffer_targets.
    loss_labels = torch.where(batch_last_labels == -1, preds, batch_last_labels)

    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    loss = criterion(batch_last_outputs, loss_labels)

    targets = batch_last_labels
    # Left on whatever device the model is running on -- callers (run_rnn_epoch,
    # get_rnn_preds) batch these up across a whole epoch/pass and only transfer
    # to host once, instead of forcing a GPU sync on every single batch.
    return loss, preds.detach(), targets.detach()

def resolve_buffer_targets(labels, preds, buffer_label=-1):
    ''' Turn each run of buffer (-1) targets into a 0...0 1...1 step that
    follows the model's own onset. Within a run, the step is placed at the
    first predicted 1 (the first 0->1 transition, or the run's first element
    if the prediction already starts at 1); if the run is predicted all-0 it
    becomes all-0. So a single clean switch into pre-FoG anywhere inside the
    buffer is fully correct, but a prediction that flickers 0101... after its
    first 1 gets every later 0 counted as a miss -- unlike mapping every -1
    to its prediction, which forgave any pattern at all.

    labels/preds must be in chronological order, so that each buffer run
    arrives as one contiguous block (test DataLoader shuffle=False, and the
    test balancing called with keep_order=True). Runs are found purely by
    adjacency, so two episodes' buffer runs with nothing kept between them
    would be treated as one run.

    Args:
        labels: per-sequence last labels, possibly containing buffer_label.
        preds: per-sequence predicted labels (0/1), same length.
        buffer_label: target value marking the buffer region.

    Returns:
        list: labels with every buffer_label replaced by 0 or 1.
    '''
    labels = np.asarray(labels).copy()
    preds = np.asarray(preds)
    is_buf = labels == buffer_label
    if not is_buf.any():
        return labels.tolist()

    # Start/end indices of each contiguous buffer run.
    edges = np.diff(np.concatenate([[0], is_buf.astype(np.int8), [0]]))
    for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        ones = np.flatnonzero(preds[start:end] == 1)
        onset = start + ones[0] if len(ones) else end
        labels[start:onset] = 0
        labels[onset:end] = 1
    return labels.tolist()

BUFFER_SCORING = ('excluded', 'latched', 'unconstrained')

def score_buffer(labels, preds, rule='excluded', buffer_label=-1):
    ''' The (targets, predictions) a pass is scored on, by how buffer endpoints count:

    excluded:      dropped, so only true normal / pre-FoG endpoints are scored (the default,
                   the draft's protocol)
    latched:       resolve_buffer_targets -- each buffer run counts as normal until the
                   model's first alarm and as pre-FoG from then on
    unconstrained: every buffer prediction counts as correct (target = prediction)

    labels / preds in time order (latched needs each buffer run contiguous). Returns two
    lists of equal length, shorter than the input under excluded. '''
    labels, preds = np.asarray(labels), np.asarray(preds)
    if rule == 'latched':
        return resolve_buffer_targets(labels, preds, buffer_label), preds.tolist()
    if rule == 'unconstrained':
        return np.where(labels == buffer_label, preds, labels).tolist(), preds.tolist()
    if rule == 'excluded':
        keep = labels != buffer_label
        return labels[keep].tolist(), preds[keep].tolist()
    raise ValueError(f'buffer_scoring must be one of {BUFFER_SCORING}, got {rule!r}')

COUNT_KEYS = ('precision', 'bal_sens', 'bal_spec', 'bal_precision', 'bal_f1_prefog', 'bal_f1_macro')

def metrics_from_counts(tn, fp, fn, tp):
    ''' Binary scores of one confusion matrix (label 1 = pre-FoG, the positive class), on the natural class mix
    and balanced. NaN where a ratio is 0 / 0.

    Natural: accuracy, sens, spec, precision (TP / (TP + FP)), f1_prefog, f1_normal and f1_macro (their mean,
    ignoring a NaN class, as sklearn's macro F1 over the labels present).

    Balanced (bal_*): the scores the same predictions would get if the smaller class were oversampled to the size
    of the larger one, so normal and pre-FoG endpoints count equally. Oversampling scales TP and FN (or TN and FP)
    together, so sensitivity and specificity are unchanged; precision and F1 follow from them:
    precision = s / (s + 1 - p), pre-FoG F1 = 2s / (2s + (1 - p) + (1 - s)), normal F1 = 2p / (2p + (1 - s) + (1 - p)),
    macro F1 = their mean, for sensitivity s and specificity p. Computed from the counts, so the test set is never
    actually resampled. '''
    def ratio(a, b):
        return a / b if b > 0 else np.nan
    sens, spec = ratio(tp, tp + fn), ratio(tn, tn + fp)
    f1_prefog, f1_normal = ratio(2 * tp, 2 * tp + fp + fn), ratio(2 * tn, 2 * tn + fn + fp)
    both = [v for v in (f1_normal, f1_prefog) if not np.isnan(v)]
    bal_f1_prefog = ratio(2 * sens, 2 * sens + (1 - spec) + (1 - sens))
    bal_f1_normal = ratio(2 * spec, 2 * spec + (1 - sens) + (1 - spec))
    return {
        'accuracy':      ratio(tp + tn, tp + tn + fp + fn),
        'sens':          sens,
        'spec':          spec,
        'precision':     ratio(tp, tp + fp),
        'f1_prefog':     f1_prefog,
        'f1_normal':     f1_normal,
        'f1_macro':      float(np.mean(both)) if both else np.nan,
        'bal_sens':      sens,
        'bal_spec':      spec,
        'bal_precision': ratio(sens, sens + (1 - spec)),
        'bal_f1_prefog': bal_f1_prefog,
        'bal_f1_macro':  (bal_f1_prefog + bal_f1_normal) / 2,
    }

def compute_performance_mat(labels, preds):
    no_pred = len(preds)
    if not no_pred:
        return {k: np.nan for k in ('accuracy', 'f1_macro', 'f1_weighted', 'f1_prefog', 'sens', 'spec', 'tp', 'tn', 'fp', 'fn')
                + COUNT_KEYS}

    # Binary problem (label 1 = positive/pre-FoG, label 0 = negative/normal):
    # sklearn's own flat 2x2-confusion-matrix convention (tn, fp, fn, tp =
    # cm.ravel()) gives one real number each -- not the old per-class-array
    # approach, where summing tp/tn (or fp/fn) across both classes collapsed
    # to the same total for any binary problem regardless of class balance.
    tn, fp, fn, tp = confusion_matrix(y_true=labels, y_pred=preds, labels=[0, 1]).ravel()

    with np.errstate(invalid='ignore'):
        sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    return {
        'accuracy':    accuracy_score(labels, preds),
        'f1_macro':    f1_score(labels, preds, average='macro',    zero_division=np.nan),
        'f1_weighted': f1_score(labels, preds, average='weighted', zero_division=np.nan),
        # F1 of pre-FoG (label 1) alone; NaN when label 1 is neither a target nor a prediction
        'f1_prefog':   f1_score(labels, preds, labels=[1], average='macro', zero_division=np.nan),
        'sens':        sens,
        'spec':        spec,
        'tp':          int(tp),
        'tn':          int(tn),
        'fp':          int(fp),
        'fn':          int(fn),
        # precision and the balanced (bal_*) scores, from the same counts (metrics_from_counts)
        **{k: v for k, v in metrics_from_counts(tn, fp, fn, tp).items() if k in COUNT_KEYS},
    }

EVENT_KEYS = ('event_sens', 'horizon', 'fa_per_min', 'normal_fpr',
              'n_events', 'n_detected', 'n_false_alarms', 'normal_min')

def event_metrics(labels, preds, episode, time_to_fog, gap):
    ''' Event-level scores of one pass over a test set in episode and time order
    (sequence_loader(..., shuffle=False) keeps it). labels are the raw last labels,
    buffer -1 included; gap is each sequence's last step_time.

    Warning region: sequences ending in the buffer (-1) or pre-FoG (1). Each FoG
    episode with at least one such sequence is an event, detected when at least one
    of them is predicted pre-FoG. horizon: seconds from the earliest of those
    predictions (its last segment's last row) to FoG onset, mean over detected events.

    False alarms are counted on normal (0) sequences: each run of consecutive
    pre-FoG predictions within an episode is one alarm. fa_per_min divides them by
    the normal time scored (the summed gaps of the normal sequences); normal_fpr is
    the fraction of normal sequences predicted pre-FoG. '''
    labels, preds, episode = np.asarray(labels), np.asarray(preds), np.asarray(episode)
    time_to_fog, gap = np.asarray(time_to_fog, dtype=float), np.asarray(gap, dtype=float)
    warning = (labels == -1) | (labels == 1)
    events = np.unique(episode[warning])
    horizons = [time_to_fog[warning & (episode == ep) & (preds == 1)].max() for ep in events
                if (warning & (episode == ep) & (preds == 1)).any()]
    normal = labels == 0
    alarm = normal & (preds == 1)
    continues = np.r_[False, alarm[:-1] & (episode[1:] == episode[:-1])]
    n_false_alarms = int((alarm & ~continues).sum())
    normal_min = gap[normal].sum() / 60
    return {
        'event_sens':     len(horizons) / len(events) if len(events) else np.nan,
        'horizon':        float(np.mean(horizons)) if horizons else np.nan,
        'fa_per_min':     n_false_alarms / normal_min if normal_min > 0 else np.nan,
        'normal_fpr':     alarm.sum() / normal.sum() if normal.any() else np.nan,
        'n_events':       len(events),
        'n_detected':     len(horizons),
        'n_false_alarms': n_false_alarms,
        'normal_min':     normal_min,
    }
