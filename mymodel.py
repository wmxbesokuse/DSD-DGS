import torch
from torch import nn

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        reduced_channels = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc1 = nn.Conv2d(channels, reduced_channels, kernel_size=1, bias=True)
        self.act = nn.ELU()
        self.fc2 = nn.Conv2d(reduced_channels, channels, kernel_size=1, bias=True)
        self.gate = nn.Sigmoid()

    def forward(self, x):
        g = self.pool(x)
        g = self.fc1(g)
        g = self.act(g)
        g = self.fc2(g)
        g = self.gate(g)
        return g

class AxisAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        if kernel_size % 2 == 0:
            kernel_size += 1
        self.conv = nn.Conv2d(1, 1, (1, kernel_size), padding=(0, kernel_size // 2), bias=False)
        self.gate = nn.Sigmoid()

    def forward(self, x):
        g = x.mean(dim=1, keepdim=True)
        g = self.conv(g)
        g = self.gate(g)
        return g


class DualGate(nn.Module):
    def __init__(self, channels, reduction=4, kernel_size=7):
        super().__init__()
        self.channel_gate = ChannelAttention(channels, reduction=reduction)
        self.temporal_gate = AxisAttention(kernel_size=kernel_size)

    def forward(self, x):
        g_c = self.channel_gate(x)
        g_t = self.temporal_gate(x)
        return x * g_c * g_t


class SpectralTransform(nn.Module):
    def __init__(self, sample_rate=256.0, freq_res=0.25, freq_low=8.0, freq_high=64.0):
        super().__init__()
        self.sample_rate = sample_rate
        self.freq_res = freq_res
        self.freq_low = freq_low
        self.freq_high = freq_high
        self.n_fft = int(round(sample_rate / freq_res))
        self.fft_start = int(freq_low / freq_res)
        self.fft_end = int(freq_high / freq_res)
        self.freq_bins = self.fft_end - self.fft_start

    def forward(self, x):
        _, _, time_points = x.shape
        x_fft = torch.fft.rfft(x, n=self.n_fft, dim=-1)
        real = x_fft.real / time_points
        imag = x_fft.imag / time_points
        end = min(self.fft_end, real.shape[-1])
        start = min(self.fft_start, end)
        real = real[..., start:end]
        imag = imag[..., start:end]
        x = torch.cat([real, imag], dim=1)
        return x

class SpatialMixing(nn.Module):
    def __init__(self, nch, out_channels, freq_bins, dropout=0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(1, out_channels, kernel_size=(nch, 1), stride=(1, 1), bias=False),
            nn.LayerNorm(freq_bins),
            nn.GELU(),
            nn.Dropout(dropout),
        )
    def forward(self, x):
        return self.block(x)

class BandFusion(nn.Module):
    def __init__(self, channels, freq_bins, dropout=0.25):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=(1, 1), bias=False),
            nn.LayerNorm(freq_bins),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.block(x)


class FreqRefinementBlock(nn.Module):
    def __init__(self, channels, freq_bins, kernel_sizes, dropout=0.25):
        super().__init__()
        self.kernel_sizes = []
        self.blocks = nn.ModuleList()
        for k in kernel_sizes:
            k = min(k, freq_bins)
            if k % 2 == 0:
                k -= 1
            k = max(1, k)
            self.kernel_sizes.append(k)
            pad = k // 2
            self.blocks.append(
                nn.Sequential(
                    nn.Conv2d(channels, channels, kernel_size=(1, k), padding=(0, pad), bias=False),
                    nn.LayerNorm(freq_bins),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
            )

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


class TimeBranch(nn.Module):
    def __init__(self, num_channels=8, T=256, feature_dim=128):
        super().__init__()
        self.F1 = 64
        self.kernelength1 = 128
        self.D = 1
        self.F2 = self.F1 * self.D
        self.kernelength2 = 16
        self.p = 0.5
        self.pool1_stride = 4
        self.pool2_stride = 8
        self.feature_in = self.F2 * (T // (self.pool1_stride * self.pool2_stride))
        self.output_dim = self.feature_in
        self.activation = nn.ELU()
        self.dropout = nn.Dropout2d(self.p)

        k1 = max(3, self.kernelength1 // 2)
        k2 = self.kernelength1
        k3 = min(self.kernelength1 * 2, T)
        self.ms_kernels = [k1, k2, k3]
        branch_channels = self.F1 // len(self.ms_kernels)
        self.ms_convs = nn.ModuleList()
        for i, k in enumerate(self.ms_kernels):
            out_channels = branch_channels
            if i == len(self.ms_kernels) - 1:
                out_channels = self.F1 - branch_channels * (len(self.ms_kernels) - 1)
            self.ms_convs.append(nn.Conv2d(1, out_channels, (1, k), padding="same", bias=False))
        self.ms_bn = nn.BatchNorm2d(self.F1)
        self.ms_mix = nn.Conv2d(self.F1, self.F1, (1, 1), bias=False)

        self.depthwise_conv = nn.Conv2d(self.F1, self.F1 * self.D, (num_channels, 1), groups=self.F1, bias=False)
        self.bn1_2 = nn.BatchNorm2d(self.D * self.F1)
        self.pool1 = nn.AvgPool2d(kernel_size=(1, self.pool1_stride), stride=(1, self.pool1_stride))

        self.depthwise_conv2 = nn.Conv2d(
            self.F1 * self.D,
            self.F1 * self.D,
            (1, self.kernelength2),
            groups=self.F1 * self.D,
            bias=False,
            padding="same",
        )
        self.pointwise_conv2 = nn.Conv2d(self.F1 * self.D, self.F2, (1, 1), bias=False)
        self.bn2 = nn.BatchNorm2d(self.F2)
        self.gate = DualGate(self.F2, reduction=4, kernel_size=7)
        self.pool2 = nn.AvgPool2d(kernel_size=(1, self.pool2_stride), stride=(1, self.pool2_stride))

    def forward(self, x):
        x = x.unsqueeze(1)
        x = torch.cat([conv(x) for conv in self.ms_convs], dim=1)
        x = self.ms_bn(x)
        x = self.ms_mix(x)
        x = self.depthwise_conv(x)
        x = self.bn1_2(x)
        x = self.activation(x)
        x = self.pool1(x)
        x = self.dropout(x)

        residual = x
        x = self.depthwise_conv2(x)
        x = self.pointwise_conv2(x)
        x = self.bn2(x)
        # x = self.gate(x)
        x = x + residual
        x = self.activation(x)
        x = self.pool2(x)
        x = self.dropout(x)

        x = self.gate(x)
        x = x.reshape(x.size(0), -1)
        return x

class FrequencyBranch(nn.Module):
    def __init__(
        self,
        num_channels=8,
        sample_rate=256.0,
        freq_res=0.25,
        freq_low=8.0,
        freq_high=64.0,
        feature_dim=128,
    ):
        super().__init__()
        self.transform = SpectralTransform(
            sample_rate=sample_rate,
            freq_res=freq_res,
            freq_low=freq_low,
            freq_high=freq_high,
        )
        self.freq_bins = self.transform.freq_bins

        self.nch = 2 * num_channels
        self.F = 2 * self.nch
        self.K = 15
        self.spatial_filter = SpatialMixing(self.nch, self.F, self.freq_bins, dropout=0.25)
        self.band_fuse = BandFusion(self.F, self.freq_bins, dropout=0.25)
        self.freq_refine = FreqRefinementBlock(self.F, self.freq_bins, kernel_sizes= [15,15], dropout=0.25)
        self.gate = DualGate(self.F, reduction=4, kernel_size=7)
        self.output_dim = self.F * self.freq_bins

    def forward(self, x):
        x = self.transform(x)
        x = x.unsqueeze(1)
        x = self.spatial_filter(x)
        x = self.band_fuse(x)
        x = self.freq_refine(x)
        x = self.gate(x)
        x = x.reshape(x.size(0), -1)
        return x

class TimeFreqNet(nn.Module):
    def __init__(
        self,
        num_channels=8,
        T=256,
        num_classes=12,
        time_feature_dim=128,
        freq_feature_dim=128,
        sample_rate=256.0,
        freq_res=0.25,
        freq_low=8.0,
        freq_high=64.0,
    ):
        super().__init__()
        self.time_branch = TimeBranch(
            num_channels=num_channels,
            T=T,
            feature_dim=time_feature_dim,
        )
        self.freq_branch = FrequencyBranch(
            num_channels=num_channels,
            sample_rate=sample_rate,
            freq_res=freq_res,
            freq_low=freq_low,
            freq_high=freq_high,
            feature_dim=freq_feature_dim,
        )
        fuse_dim = self.time_branch.output_dim + self.freq_branch.output_dim
        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(fuse_dim, num_classes*6, bias=False),
            nn.LayerNorm(num_classes*6),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(num_classes*6, num_classes),
        )

    def forward(self, x):
        t_feat = self.time_branch(x)
        f_feat = self.freq_branch(x)
        feat = torch.cat([t_feat, f_feat], dim=1)
        out = self.classifier(feat)
        return out

#85.33