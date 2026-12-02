import torch
import torch.nn as nn

try:  # Only SearchableCfc needs ncps; everything else here works without it.
    from ncps.torch import CfCCell as NcpsCfcCell
except ImportError:
    NcpsCfcCell = None

class SearchableCnn(nn.Module):
    """1D-CNN encoder whose depth/filters/kernel/pool come from layer_cfgs — hand-picked or trial-built."""
    name = 'Cnn1D'

    def __init__(self, in_channels, segment_size, layer_cfgs, dropout=0.2, pool_bins=1):
        ''' pool_bins: the final average pooling splits the window into this many equal
        time bins and keeps each bin's mean (latent = filters x pool_bins, bin-major per
        filter). 1 is global average pooling. On a cycle-aligned (GCB) window the bins are
        gait phases, so the latent keeps where in the cycle a pattern occurs. '''
        super().__init__()

        required_keys = {"filters", "pool_size", "kernel_size"}
        assert required_keys.issubset(layer_cfgs[0]), f"Missing keys: {required_keys - layer_cfgs[0].keys()}"

        self.in_channels = in_channels
        # Per-stage shape bookkeeping (kernel/stride/padding/lengths before and
        # after each conv and pool), kept around so SearchableDecoder can retrace
        # this exact downsampling path in reverse without duplicating the logic
        # below and risking the two drifting out of sync.
        self.trace = self._build_trace(in_channels, segment_size, layer_cfgs)

        blocks = []
        for stage in self.trace:
            blocks += [
                nn.Conv1d(stage["channels_in"], stage["channels_out"], kernel_size=stage["kernel"],
                          stride=stage["stride"], padding=stage["padding"]),
                nn.BatchNorm1d(stage["channels_out"]),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            if stage["pooled"]:
                blocks.append(nn.MaxPool1d(kernel_size=stage["pool_size"]))
        self.conv = nn.Sequential(*blocks)
        assert 1 <= pool_bins <= self.trace[-1]["length_after_pool"], "more pool bins than time steps left"
        self.pool_bins = pool_bins
        self.pool = nn.AdaptiveAvgPool1d(pool_bins)
        self.output_size = self.trace[-1]["channels_out"] * pool_bins

    @staticmethod
    def _build_trace(in_channels, segment_size, layer_cfgs):
        trace = []
        channels, length = in_channels, segment_size
        for cfg in layer_cfgs:
            k = min(cfg["kernel_size"], length)
            if k % 2 == 0:
                k = max(1, k - 1)  # keep odd so padding=k//2 centers the window

            # A long kernel at stride=1 recomputes almost the same window at every
            # output position -- mostly redundant compute. Stride the conv by ~half
            # its kernel width so it downsamples itself instead of paying full
            # resolution and then throwing most of it away in pooling.
            stride = max(1, k // 2)
            padding = k // 2
            length_in = length
            length_after_conv = (length_in + 2 * padding - k) // stride + 1

            # Pooling on top of an already-strided conv would compound two
            # downsampling steps on the same axis, so only pool when the conv
            # didn't already do it (stride == 1, i.e. small kernels).
            p = cfg["pool_size"]
            pooled = stride == 1 and p > 1 and length_after_conv >= p
            length_after_pool = length_after_conv // p if pooled else length_after_conv

            trace.append({
                "channels_in": channels, "channels_out": cfg["filters"],
                "kernel": k, "stride": stride, "padding": padding,
                "length_in": length_in, "length_after_conv": length_after_conv,
                "pooled": pooled, "pool_size": p, "length_after_pool": length_after_pool,
            })
            channels, length = cfg["filters"], length_after_pool
        return trace

    def forward(self, x):
        # x: (batch, segment_size, in_channels)
        x = self.conv(x.transpose(1, 2))
        latent = self.pool(x).flatten(1)
        return latent

class SearchableRnn(nn.Module):
    name = 'Rnn'

    def __init__(self, input_size, layer_cfgs, output_size, dropout=0.3):
        super().__init__()

        required_keys = {"hidden_size"}
        assert required_keys.issubset(layer_cfgs[0]), f"Missing keys: {required_keys - layer_cfgs[0].keys()}"

        self.input_size = input_size
        self.cells = nn.ModuleList()
        h_size = input_size
        for cfg in layer_cfgs:
            self.cells.append(nn.RNNCell(h_size, cfg['hidden_size']))
            h_size = cfg['hidden_size']
        # Applied between stacked cells (like nn.RNN's inter-layer dropout) and
        # again on the final hidden state before the classifier head, since a
        # bare RNNCell stack otherwise has no regularization at all.
        self.inter_dropout = nn.Dropout(dropout)
        self.head_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(h_size, output_size)

    def init_hidden(self, batch_size):
        # See SearchableLstm.init_hidden -- must match this module's own device.
        device = next(self.parameters()).device
        return [
            torch.zeros(batch_size, cell.hidden_size, device=device)
            for cell in self.cells
        ]

    def forward(self, x, h, elapsed_time=None):
        # elapsed_time: accepted and ignored, see SearchableLstm.forward.
        new_h = []
        inp = x
        for i, (cell, h_i) in enumerate(zip(self.cells, h)):
            h_i = cell(inp, h_i)
            new_h.append(h_i)
            inp = self.inter_dropout(h_i) if i < len(self.cells) - 1 else h_i
        out = self.head_dropout(inp)
        logit = self.fc(out)
        return logit, new_h

class SearchableCfc(nn.Module):
    """Stack of the published ncps.torch.CfCCell (Hasani et al., Closed-form continuous-time neural networks,
    Nature Machine Intelligence 2022), unmodified, behind the same layer_cfgs/init_hidden/forward contract as
    SearchableRnn. It is the liquid neural network (LNN) of the paper. A CfC cell is the closed-form approximation of the LTC ODE: no solver steps, and the gap
    between segments enters through a learned time gate, sigmoid(time_a(x) * dt + time_b(x)), with dt =
    elapsed_time in raw seconds.

    Defaults are those of the ncps.torch.CfC layer: mode 'default' (gated), a backbone of backbone_layers
    Linear(input + hidden -> backbone_units) + LeCun tanh layers in front of the cell's heads (128 units, 1
    layer), xavier init. backbone_layers=0 drops the backbone, so the heads read [input, hidden] directly. A
    layer cfg may override mode / backbone_units / backbone_layers / backbone_activation / backbone_dropout.

    time_input=False drops CnnRnn's time column, so time reaches the cell only through its time gate; by
    default it reads the column as well. """
    name = 'Cfc'

    def __init__(self, input_size, layer_cfgs, output_size, dropout=0, mode='default', backbone_units=0,
                 backbone_layers=0, backbone_activation='lecun_tanh', backbone_dropout=0.0, time_input=True):
        super().__init__()
        if NcpsCfcCell is None:
            raise ImportError("SearchableCfc needs the ncps package: pip install ncps")

        required_keys = {"hidden_size"}
        assert required_keys.issubset(layer_cfgs[0]), f"Missing keys: {required_keys - layer_cfgs[0].keys()}"

        self.input_size = input_size
        self.time_input = time_input
        self.cells = nn.ModuleList()
        h_size = input_size if time_input else input_size - 1
        for cfg in layer_cfgs:
            self.cells.append(NcpsCfcCell(h_size, cfg['hidden_size'],
                                          mode=cfg.get('mode', mode),
                                          backbone_activation=cfg.get('backbone_activation', backbone_activation),
                                          backbone_units=cfg.get('backbone_units', backbone_units),
                                          backbone_layers=cfg.get('backbone_layers', backbone_layers),
                                          backbone_dropout=cfg.get('backbone_dropout', backbone_dropout)))
            h_size = cfg['hidden_size']
        self.inter_dropout = nn.Dropout(dropout)
        self.head_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(h_size, output_size)

    def init_hidden(self, batch_size):
        # See SearchableLstm.init_hidden -- must match this module's own device.
        device = next(self.parameters()).device
        return [
            torch.zeros(batch_size, cell.hidden_size, device=device)
            for cell in self.cells
        ]

    def forward(self, x, h, elapsed_time=None):
        # elapsed_time: raw seconds since the previous segment's start, (batch, 1) from CnnRnn; it scales the
        # cell's time gate. Omitted -> 1.0, as in the ncps CfC layer without timespans.
        if elapsed_time is None:
            elapsed_time = 1.0
        if not self.time_input:
            x = torch.cat([x[:, :-2], x[:, -1:]], dim=-1)  # drop time from [latent, time, side]
        new_h = []
        inp = x
        for i, (cell, h_i) in enumerate(zip(self.cells, h)):
            out, h_i = cell(inp, h_i, elapsed_time)
            new_h.append(h_i)
            inp = self.inter_dropout(out) if i < len(self.cells) - 1 else out
        out = self.head_dropout(inp)
        logit = self.fc(out)
        return logit, new_h

class DummyRnn(nn.Module):
    """No-op stand-in for SearchableRnn/SearchableCfc: no
    recurrence and no hidden state carried between timesteps -- just an MLP
    (built from the same layer_cfgs format, i.e. a list of {"hidden_size": ...}
    dicts) that maps each timestep's latent vector straight to output logits,
    independently of every other timestep. CnnRnn still calls it once per
    timestep and still only trains on the LAST timestep's logits (see
    compute_rnn_loss), so this collapses the whole sequence into "classify the
    last segment's CNN latent with an MLP, ignoring every earlier segment" --
    useful as an ablation baseline to check whether the other RNNs' temporal
    integration across segments is actually earning its keep. Same
    init_hidden/forward contract as the other Searchable* RNNs, so it drops
    into the same CnnRnn/NAS call sites unchanged."""
    name = 'DummyRnn'

    def __init__(self, input_size, layer_cfgs, output_size, dropout=0.3):
        super().__init__()

        required_keys = {"hidden_size"}
        assert required_keys.issubset(layer_cfgs[0]), f"Missing keys: {required_keys - layer_cfgs[0].keys()}"

        self.input_size = input_size
        blocks = []
        h_size = input_size
        for cfg in layer_cfgs:
            blocks += [nn.Linear(h_size, cfg['hidden_size']), nn.ReLU(), nn.Dropout(dropout)]
            h_size = cfg['hidden_size']
        self.mlp = nn.Sequential(*blocks)
        self.fc = nn.Linear(h_size, output_size)

    def init_hidden(self, batch_size):
        # No recurrent state to track -- returned and passed back through
        # forward() untouched, purely to satisfy CnnRnn's (logit, h) contract.
        return None

    def forward(self, x, h, elapsed_time=None):
        # h/elapsed_time: accepted and ignored -- a plain per-timestep MLP has no
        # hidden state and no time step (time can still be an input feature).
        out = self.mlp(x)
        logit = self.fc(out)
        return logit, h

class CnnRnn(nn.Module):
    """CNN per segment -> recurrent model across segments.

    Called as model(x, step_time, side), the fields of an NN.sequences batch:
      x          (batch, seq_len, window_size, n_sensor_ch): sensor windows, the
                 CNN's only input
      step_time  (batch, seq_len): seconds since the previous segment's start
      side       (batch, seq_len): SIDE_CODES of the side that started each segment
    Returns per-step logits; training and scoring read the last.

    Each step's recurrent input is [latent, (step_time - time_mean) / time_std,
    side]: the batch-normed CNN latent, the time feature, and side. Every
    rnn_model takes this same width (SearchableCfc with time_input=False drops
    the time column and uses time only as elapsed_time). time_mean/time_std default to 0/1
    (seconds as they are); pass statistics fitted on training gaps to
    standardize. They are fixed buffers, not batch statistics, so a short gap
    stays short whatever else is in the batch.

    Separately, every rnn_model gets the raw step_time as elapsed_time:
    SearchableCfc's time gate reads it, SearchableRnn ignores it.

    side is not batch-normed: SIDE_CODES is already a zero-centered unit-scale
    indicator, normalizing would make "left" depend on the batch's left/right mix,
    and where side is constant (unilateral) BatchNorm would turn it into
    noise instead of a bias the RNN can absorb.

    rnn_model must take rnn_input_size(cnn_model) inputs per step.

    latent_noise (default 0): std of Gaussian noise added to the batch-normed latent while
    training. A patient has only a few dozen unique pre-FoG training sequences, and an LSTM
    without it learns to tell them apart by their earlier segments, so it overfits more the
    longer seq_len is (see CLAUDE.md, "Learning across segments").
    """
    def __init__(self, cnn_model, rnn_model, time_mean=0.0, time_std=1.0, latent_noise=0.0):
        super().__init__()
        expected = self.rnn_input_size(cnn_model)
        if rnn_model.input_size != expected:
            raise ValueError(
                f"{type(rnn_model).__name__} takes {rnn_model.input_size} inputs per step, but CnnRnn feeds it "
                f"{expected} (latent {cnn_model.output_size} + time + side): build it with "
                f"CnnRnn.rnn_input_size(cnn_model)")
        self.cnn = cnn_model
        self.latent_bn = nn.BatchNorm1d(cnn_model.output_size)
        mean = torch.tensor(float(time_mean), dtype=torch.float32)
        std = torch.tensor(float(time_std), dtype=torch.float32)
        if not bool(torch.isfinite(mean) & torch.isfinite(std) & (std > 0)):
            raise ValueError("time_mean must be finite and time_std finite and positive in float32")
        self.register_buffer('dt_mean', mean)
        self.register_buffer('dt_std', std)
        self.rnn = rnn_model
        self.latent_noise = latent_noise
        self.name = self.cnn.name + self.rnn.name

    @staticmethod
    def rnn_input_size(cnn_model):
        ''' Per-step input width CnnRnn feeds its rnn_model: CNN latent, time, side. '''
        return cnn_model.output_size + 2

    def forward(self, x, step_time, side):
        return self.run_rnn(*self.encode(x, step_time, side))

    def encode(self, x, step_time, side):
        ''' Everything before the recurrent model: (rnn_in (batch, seq_len,
        rnn_input_size), elapsed_time (batch, seq_len)). Split from run_rnn so
        diagnostics can take gradients with respect to the RNN inputs. '''
        batch, seq_len, window_size, n_ch = x.shape
        if n_ch != self.cnn.in_channels:
            raise ValueError(f"x has {n_ch} channels; the CNN takes {self.cnn.in_channels} sensor channels")
        for name, value in (('step_time', step_time), ('side', side)):
            if tuple(value.shape) != (batch, seq_len):
                raise ValueError(f"{name} must be (batch, seq_len) = {(batch, seq_len)}, got {tuple(value.shape)}")
        step_time, side = step_time.to(torch.float32), side.to(torch.float32)

        latent = self.latent_bn(self.cnn(x.reshape(batch * seq_len, window_size, n_ch).to(torch.float32)))
        if self.training and self.latent_noise > 0:
            latent = latent + self.latent_noise * torch.randn_like(latent)

        features = [latent.view(batch, seq_len, -1),
                    ((step_time - self.dt_mean) / self.dt_std).unsqueeze(-1),
                    side.unsqueeze(-1)]

        # elapsed_time stays raw seconds, floored at 1 ms purely as a numerical
        # safety net (real gaps are at least one sample period).
        return torch.cat(features, dim=-1), step_time.clamp(min=1e-3)

    def run_rnn(self, rnn_in, elapsed_time):
        ''' Per-step logits from encode()'s outputs. '''
        h = self.rnn.init_hidden(batch_size=rnn_in.shape[0])
        logits = []
        for t in range(rnn_in.shape[1]):
            logit, h = self.rnn(rnn_in[:, t, :], h, elapsed_time=elapsed_time[:, t].unsqueeze(-1))
            logits.append(logit)
        return logits
