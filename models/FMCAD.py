import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba
from layers.FMamba import FrdMamba


class ChannelWiseTemporalFF(nn.Module):
    def __init__(self, d_model: int,d_ff: int, dropout: float, kernel_size: int = 3):
        super().__init__()
        k = int(max(1, kernel_size))
        if k % 2 == 0:
            k += 1
        pad = (k - 1) // 2
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=k, padding=pad, groups=d_model, bias=True)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=k, padding=pad, groups=d_model, bias=True)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, L, D)
        x = x.transpose(1, 2)  # (B, D, L)
        x = self.conv1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.conv2(x)
        x = self.drop2(x)
        x = x.transpose(1, 2)  # (B, L, D)
        return x

class RMSNorm(nn.Module):
    def __init__(self, d_model, eps=1e-5):
        super(RMSNorm, self).__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight
        return output

class TrendBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float,
        fm_lp_use_prior: bool | None = None,
        fm_lp_cutoff_ratio: float | None = None,
        fm_lp_transition_ratio: float | None = None,
        fm_lp_power: float | None = None,
        fm_tau_cutoff: float | None = None,
    ):
        super().__init__()
        # Resolve FMamba frequency prior hyperparameters
        lp_use_prior = True if fm_lp_use_prior is None else bool(fm_lp_use_prior)
        cutoff_ratio = 0.12 if fm_lp_cutoff_ratio is None else float(fm_lp_cutoff_ratio)
        if fm_tau_cutoff is not None and fm_tau_cutoff and fm_tau_cutoff > 0:
            # Map period (in samples) to normalized cutoff (relative to Nyquist)
            cutoff_ratio = max(0.0, min(1.0, 2.0 / float(fm_tau_cutoff)))
        transition_ratio = 0.05 if fm_lp_transition_ratio is None else float(fm_lp_transition_ratio)
        lp_power = 1.5 if fm_lp_power is None else float(fm_lp_power)

        self.mamba = FrdMamba(
            d_model,
            d_state=16,
            d_conv=4,
            use_freq_path=True,
            lp_use_prior=lp_use_prior,
            lp_cutoff_ratio=cutoff_ratio,
            lp_transition_ratio=transition_ratio,
            lp_power=lp_power,
        )
        self.norm1 = nn.LayerNorm(d_model)
        # Replace channel-mixing Linear FFN with channel-independent temporal convs
        self.ff = ChannelWiseTemporalFF(d_model=d_model,d_ff=d_ff, dropout=dropout, kernel_size=1)
        self.norm2 = nn.LayerNorm(d_model)
        # Kept for compatibility if needed later
        self._revin_eps = 1e-5

    def forward(self, x):  # x: (B, L, D)
        # Process in centered space
        y = self.mamba(x)
        x = self.norm1(x + y)
        y = self.ff(x)
        x_out = self.norm2(x + y)
        return x_out

class ResidualBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float,
        # Spatial (channel-axis) patch Mamba options
        patch_size: int = 16,
        patch_stride: int | None = None,
        spatial_bidirectional: bool = True,
        spatial_dim: int = 64,
        spatial_init_weight: float = 0.1,
    ):
        super().__init__()
        # Time-path Mamba (original)
        self.mamba = Mamba(d_model, d_state=8, d_conv=2)
        self.norm1 = nn.LayerNorm(d_model)
        # Replace channel-mixing Linear FFN with channel-independent temporal convs
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model), nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(d_model)

        # Spatial path across channels with patching along time (Scheme B bottleneck)
        self.patch_size = int(patch_size)
        self.patch_stride = int(patch_stride) if patch_stride is not None else max(1, self.patch_size // 2)
        self.spatial_dim = int(spatial_dim)
        # Encode patch time window P -> feature dim d_sp; Decode back d_sp -> P
        self.patch_enc = nn.Linear(self.patch_size, self.spatial_dim)
        self.patch_dec = nn.Linear(self.spatial_dim, self.patch_size)
        # Mamba over channel-axis (sequence len = D, feature dim = d_sp)
        self.mamba_spatial = Mamba(self.spatial_dim, d_state=8, d_conv=2)
        self.spatial_bidirectional = bool(spatial_bidirectional)
        # Fusion weight (learnable, small init)
        self.spatial_alpha = nn.Parameter(torch.tensor(float(spatial_init_weight)))

    @torch.no_grad()
    def _make_window(self, L: int, device, dtype):
        try:
            return torch.hann_window(L, periodic=False, device=device, dtype=dtype)
        except Exception:
            return torch.ones(L, device=device, dtype=dtype)

    def _spatial_path(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, D)
        B, L, D = x.shape
        P = self.patch_size
        S = self.patch_stride
        x_t = x.transpose(1, 2)  # (B, D, L)

        # Compute number of patches, ensure at least 1
        if L >= P:
            N = 1 + (L - P) // S
        else:
            N = 1

        # Optional window to reduce seams
        w = self._make_window(P if L >= P else L, x.device, x.dtype)

        patches = []
        valids = []
        for n in range(N):
            start = n * S if L >= P else 0
            end = min(start + P, L)
            seg = x_t[:, :, start:end]  # (B, D, len)
            # apply window on valid region
            if end - start > 0:
                seg = seg * w[: end - start].view(1, 1, -1)
            # right pad to P if needed
            if end - start < P:
                pad = P - (end - start)
                seg = F.pad(seg, (0, pad))
            patches.append(seg)      # (B, D, P)
            valids.append(end - start)

        # Stack patches -> (B, N, D, P)
        patches = torch.stack(patches, dim=1)
        # Encode time-window to feature dim: apply per-channel linear P->d_sp
        h = self.patch_enc(patches)  # (B, N, D, d_sp)

        # Merge batch and patch for Mamba over channels (seq len = D, feat = d_sp)
        BN = B * h.size(1)
        h_bn = h.reshape(BN, D, self.spatial_dim)

        out_fw = self.mamba_spatial(h_bn)
        if self.spatial_bidirectional:
            out_bw = torch.flip(self.mamba_spatial(torch.flip(h_bn, dims=[1])), dims=[1])
            h_sp = (out_fw + out_bw) * 0.5
        else:
            h_sp = out_fw

        # Decode feature back to patch time window P
        dec = self.patch_dec(h_sp)  # (BN, D, P)
        dec = dec.reshape(B, -1, D, P)  # (B, N, D, P)

        # Overlap-add reconstruction to (B, D, L)
        y_accum = torch.zeros(B, D, L, device=x.device, dtype=x.dtype)
        counts = torch.zeros(B, D, L, device=x.device, dtype=x.dtype)
        for n in range(N):
            start = n * S if L >= P else 0
            valid = valids[n]
            if valid <= 0:
                continue
            y_accum[:, :, start:start + valid] += dec[:, n, :, :valid]
            counts[:, :, start:start + valid] += 1.0
        counts = counts.clamp_min(1.0)
        y_time = (y_accum / counts).transpose(1, 2)  # (B, L, D)
        return y_time

    def forward(self, x):  # x: (B, L, D)
        # Time-path
        y_time = self.mamba(x)
        # Spatial-path across channels on time patches
        y_spatial = self._spatial_path(x)
        y = y_time + self.spatial_alpha * y_spatial
        # Residual + FFN path as before
        x = self.norm1(x + y)
        y = self.ff(x)
        x = self.norm2(x + y)
        return x


class DWConv1dProj(nn.Module):
    """
    Channel-independent temporal projection using depthwise Conv1d.
    - Applies depthwise Conv1d (groups=in_channels) with kernel_size>1 along time.
    - Follows with pointwise 1x1 Conv1d to reach desired out_channels.
    - If `strict_separable=True`, uses grouped 1x1 with `groups=in_channels` when
      divisibility allows (out_channels % in_channels == 0), ensuring no cross-channel
      mixing between original input channels. Otherwise falls back to standard 1x1.
    Accepts/returns tensors in shape (B, L, C) to match existing code.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, bias: bool = True,
                 strict_separable: bool = False):
        super().__init__()
        padding = (kernel_size - 1) // 2
        # Depthwise temporal conv keeps channel independence
        dw = nn.Conv1d(in_channels, in_channels, kernel_size=kernel_size, padding=padding, groups=in_channels, bias=bias)
        if in_channels == out_channels:
            # No channel dimension change; remain strictly channel-wise
            self.proj = nn.Sequential(dw)
        else:
            # Pointwise conv to adjust channel dimension
            if strict_separable:
                groups = None
                if out_channels % in_channels == 0:
                    groups = in_channels
                elif in_channels % out_channels == 0:
                    groups = out_channels
                if groups is not None and groups > 1:
                    pw = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias, groups=groups)
                else:
                    pw = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias)
            else:
                # Standard 1x1 may mix channels
                pw = nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=bias)
            self.proj = nn.Sequential(dw, pw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, L, C)
        x = x.transpose(1, 2)  # (B, C, L)
        x = self.proj(x)
        x = x.transpose(1, 2)  # (B, L, C)
        return x


class Core(nn.Module):
    """
    FMCAD: Mamba-based trend decomposition + spatial reconstruction.
    Returns: stable, recon, trend
    """
    def __init__(self, c_in: int, d_model: int, d_ff: int, e_layers: int, dropout: float,
                 strict_separable: bool = False,
                 fm_lp_use_prior: bool | None = None,
                 fm_lp_cutoff_ratio: float | None = None,
                 fm_lp_transition_ratio: float | None = None,
                 fm_lp_power: float | None = None,
                 fm_tau_cutoff: float | None = None):
        super().__init__()
        # Depthwise temporal conv based projection (channel-independent DWConv + pointwise)
        self.in_proj = DWConv1dProj(c_in, d_model, kernel_size=3, strict_separable=strict_separable)
        self.trend_blocks = nn.ModuleList([
            TrendBlock(
                d_model,
                d_ff,
                dropout,
                fm_lp_use_prior=fm_lp_use_prior,
                fm_lp_cutoff_ratio=fm_lp_cutoff_ratio,
                fm_lp_transition_ratio=fm_lp_transition_ratio,
                fm_lp_power=fm_lp_power,
                fm_tau_cutoff=fm_tau_cutoff,
            )
            for _ in range(max(1, e_layers))
        ])
        # Depthwise temporal conv based projection back to input channels
        self.trend_out = DWConv1dProj(d_model, c_in, kernel_size=3, strict_separable=strict_separable)

        self.data_emb = DWConv1dProj(c_in, d_model, kernel_size=1, strict_separable=strict_separable)
        self.trend_emb = DWConv1dProj(c_in, d_model, kernel_size=1, strict_separable=strict_separable)
        self.spatial_blocks = nn.ModuleList([ResidualBlock(d_model, d_ff, dropout) for _ in range(max(1, e_layers))])
        self.res_out = DWConv1dProj(d_model, c_in, kernel_size=3, strict_separable=strict_separable)

    def forward(self, x):  # x: (B, L, C)
        # Trend via Mamba blocks
        mu = x.mean(dim=1, keepdim=True)
        x_center = x - mu
        h = self.in_proj(x_center)
        for blk in self.trend_blocks:
            h = blk(h)
        h = self.trend_out(h)
        trend = h + mu
        # Spatial module on residual
        res = self.data_emb(x) - self.trend_emb(trend)
        for blk in self.spatial_blocks:
            res = blk(res)
        stable = self.res_out(res)
        recon = trend + stable
        return stable, recon, trend


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = getattr(configs, 'seq_len', 100)
        d_model = getattr(configs, 'd_model', 128)
        d_ff = getattr(configs, 'd_ff', d_model)
        e_layers = getattr(configs, 'e_layers', 1)
        enc_in = getattr(configs, 'enc_in', getattr(configs, 'c_out', 1))
        dropout = getattr(configs, 'dropout', 0.1)

        strict_sep = getattr(configs, 'strict_separable', False)
        # If strict separable is requested, recommend/require d_model % enc_in == 0 for clean grouping
        if strict_sep:
            try:
                if (d_model % enc_in != 0) and (enc_in % d_model != 0):
                    # Soft warning: grouped 1x1 will be used only where shapes permit
                    print(f"[FMCAD] Warning: strict_separable=True but d_model ({d_model}) and enc_in ({enc_in}) "
                          f"are not multiples. Grouped 1x1 applies only where divisible; elsewhere standard 1x1 is used.")
            except Exception:
                pass

        self.core = Core(
            c_in=enc_in,
            d_model=d_model,
            d_ff=d_ff,
            e_layers=e_layers,
            dropout=dropout,
            strict_separable=strict_sep,
            fm_lp_use_prior=bool(getattr(configs, 'fm_lp_use_prior', 1)),
            fm_lp_cutoff_ratio=float(getattr(configs, 'fm_lp_cutoff_ratio', 0.12)),
            fm_lp_transition_ratio=float(getattr(configs, 'fm_lp_transition_ratio', 0.05)),
            fm_lp_power=float(getattr(configs, 'fm_lp_power', 1.5)),
            fm_tau_cutoff=(getattr(configs, 'fm_tau_cutoff', None)),
        )

    def anomaly_components(self, x_enc):
        """
        Returns stable, recon, trend components on the same scale as x_enc.
        """

        stable, recon, trend = self.core(x_enc)

        return stable, recon, trend

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None, mask=None):
        if self.task_name == 'anomaly_detection':
            return self.anomaly_components(x_enc)
        raise NotImplementedError('FMCAD supports anomaly_detection only')
