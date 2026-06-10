"""SGM-Net modules."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

from ultralytics.nn.modules.block import PSABlock
from ultralytics.nn.modules.conv import Conv, autopad

__all__ = (
    "DropPath",
    "GSConv",
    "GSBottleneck",
    "VoVGSCSP",
    "FDConv",
    "SFMChannelMixer",
    "SFMBlock",
    "SFMKernelBlock",
    "SFM",
    "AGP",
    "GAMSA",
)


class DropPath(nn.Module):
    """Drop paths per sample."""

    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class GSConv(nn.Module):
    """GSConv used by the Slim-Neck."""

    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        c_ = c2 // 2
        self.cv1 = Conv(c1, c_, k, s, p, g, d, act)
        self.cv2 = Conv(c_, c_, 5, 1, p, c_, d, act)

    def forward(self, x):
        x1 = self.cv1(x)
        x2 = torch.cat((x1, self.cv2(x1)), 1)
        b, n, h, w = x2.size()
        y = x2.reshape(b * n // 2, 2, h * w).permute(1, 0, 2).reshape(2, -1, n // 2, h, w)
        return torch.cat((y[0], y[1]), 1)


class GSBottleneck(nn.Module):
    """GS bottleneck used inside VoVGSCSP."""

    def __init__(self, c1, c2, k=3, s=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.conv_lighting = nn.Sequential(GSConv(c1, c_, 1, 1), GSConv(c_, c2, 3, 1))
        self.shortcut = Conv(c1, c2, 1, 1, act=False)

    def forward(self, x):
        return self.conv_lighting(x) + self.shortcut(x)


class VoVGSCSP(nn.Module):
    """VoV-GSCSP block used by the Slim-Neck."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.gsb = nn.Sequential(*(GSBottleneck(c_, c_, e=1.0) for _ in range(n)))
        self.res = Conv(c_, c_, 3, 1, act=False)
        self.cv3 = Conv(2 * c_, c2, 1)

    def forward(self, x):
        return self.cv3(torch.cat((self.cv2(x), self.gsb(self.cv1(x))), dim=1))


class StarReLU(nn.Module):
    """Squared ReLU activation used by the frequency dynamic convolution."""

    def __init__(self, scale_value=1.0, bias_value=0.0, scale_learnable=True, bias_learnable=True, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.relu = nn.ReLU(inplace=inplace)
        self.scale = nn.Parameter(scale_value * torch.ones(1), requires_grad=scale_learnable)
        self.bias = nn.Parameter(bias_value * torch.ones(1), requires_grad=bias_learnable)

    def forward(self, x):
        return self.scale * self.relu(x) ** 2 + self.bias


class KernelSpatialModulationGlobal(nn.Module):
    """Global kernel modulation used by FDConv."""

    def __init__(
        self,
        in_planes,
        out_planes,
        kernel_size,
        groups=1,
        reduction=0.0625,
        kernel_num=4,
        min_channel=16,
        temp=1.0,
        kernel_temp=None,
        att_multi=2.0,
        ksm_only_kernel_att=False,
        stride=1,
        spatial_freq_decompose=False,
        act_type="sigmoid",
    ):
        super().__init__()
        attention_channel = max(int(in_planes * reduction), min_channel)
        self.act_type = act_type
        self.kernel_size = kernel_size
        self.kernel_num = kernel_num
        self.temperature = temp
        self.kernel_temp = kernel_temp
        self.ksm_only_kernel_att = ksm_only_kernel_att
        self.att_multi = att_multi
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(in_planes, attention_channel, 1, bias=False)
        self.bn = nn.BatchNorm2d(attention_channel)
        self.relu = StarReLU()
        self.spatial_freq_decompose = spatial_freq_decompose

        if ksm_only_kernel_att:
            self.func_channel = self.skip
        else:
            channel_out = in_planes * 2 if spatial_freq_decompose and kernel_size > 1 else in_planes
            self.channel_fc = nn.Conv2d(attention_channel, channel_out, 1, bias=True)
            self.func_channel = self.get_channel_attention

        if (in_planes == groups and in_planes == out_planes) or self.ksm_only_kernel_att:
            self.func_filter = self.skip
        else:
            filter_out = out_planes * 2 if spatial_freq_decompose else out_planes
            self.filter_fc = nn.Conv2d(attention_channel, filter_out, 1, stride=stride, bias=True)
            self.func_filter = self.get_filter_attention

        if kernel_size == 1 or self.ksm_only_kernel_att:
            self.func_spatial = self.skip
        else:
            self.spatial_fc = nn.Conv2d(attention_channel, kernel_size * kernel_size, 1, bias=True)
            self.func_spatial = self.get_spatial_attention

        if kernel_num == 1:
            self.func_kernel = self.skip
        else:
            self.kernel_fc = nn.Conv2d(attention_channel, kernel_num, 1, bias=True)
            self.func_kernel = self.get_kernel_attention

        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

        for name in ("spatial_fc", "filter_fc", "kernel_fc", "channel_fc"):
            layer = getattr(self, name, None)
            if isinstance(layer, nn.Conv2d):
                nn.init.normal_(layer.weight, std=1e-6)
                if layer.bias is not None:
                    nn.init.constant_(layer.bias, 0)

    @staticmethod
    def skip(_):
        return 1.0

    def get_channel_attention(self, x):
        x = self.channel_fc(x).view(x.size(0), 1, 1, -1, x.size(-2), x.size(-1)) / self.temperature
        if self.act_type == "sigmoid":
            return torch.sigmoid(x) * self.att_multi
        if self.act_type == "tanh":
            return 1 + torch.tanh(x)
        raise NotImplementedError

    def get_filter_attention(self, x):
        x = self.filter_fc(x).view(x.size(0), 1, -1, 1, x.size(-2), x.size(-1)) / self.temperature
        if self.act_type == "sigmoid":
            return torch.sigmoid(x) * self.att_multi
        if self.act_type == "tanh":
            return 1 + torch.tanh(x)
        raise NotImplementedError

    def get_spatial_attention(self, x):
        x = self.spatial_fc(x).view(x.size(0), 1, 1, 1, self.kernel_size, self.kernel_size)
        if self.act_type == "sigmoid":
            return torch.sigmoid(x / self.temperature) * self.att_multi
        if self.act_type == "tanh":
            return 1 + torch.tanh(x / self.temperature)
        raise NotImplementedError

    def get_kernel_attention(self, x):
        x = self.kernel_fc(x).view(x.size(0), -1, 1, 1, 1, 1)
        if self.act_type == "softmax":
            return F.softmax(x / self.kernel_temp, dim=1)
        if self.act_type == "sigmoid":
            return torch.sigmoid(x / self.kernel_temp) * 2 / x.size(1)
        if self.act_type == "tanh":
            return (1 + torch.tanh(x / self.kernel_temp)) / x.size(1)
        raise NotImplementedError

    def forward(self, x):
        avg_x = self.relu(self.bn(self.fc(x)))
        return self.func_channel(avg_x), self.func_filter(avg_x), self.func_spatial(avg_x), self.func_kernel(avg_x)


class KernelSpatialModulationLocal(nn.Module):
    """Local kernel modulation used by FDConv."""

    def __init__(self, channel=None, kernel_num=1, out_n=1, k_size=3, use_global=False):
        super().__init__()
        self.kn = kernel_num
        self.out_n = out_n
        self.channel = channel
        if channel is not None:
            k_size = round((math.log2(channel) / 2) + 0.5) // 2 * 2 + 1
        self.conv = nn.Conv1d(1, kernel_num * out_n, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        nn.init.constant_(self.conv.weight, 1e-6)
        self.use_global = use_global
        if self.use_global:
            self.complex_weight = nn.Parameter(torch.randn(1, self.channel // 2 + 1, 2, dtype=torch.float32) * 1e-6)
        self.norm = nn.LayerNorm(self.channel)

    def forward(self, x, x_std=None):
        del x_std
        x = x.squeeze(-1).transpose(-1, -2)
        if self.use_global:
            x_rfft = torch.fft.rfft(x.float(), dim=-1)
            x_real = x_rfft.real * self.complex_weight[..., 0][None]
            x_imag = x_rfft.imag * self.complex_weight[..., 1][None]
            x = x + torch.fft.irfft(torch.view_as_complex(torch.stack([x_real, x_imag], dim=-1)), dim=-1)
        x = self.norm(x)
        att_logit = self.conv(x).reshape(x.size(0), self.kn, self.out_n, x.shape[-1])
        return att_logit.permute(0, 1, 3, 2)


def get_fft2freq(d1, d2, use_rfft=False):
    """Return sorted frequency coordinates for 2D FFT grids."""
    freq_h = torch.fft.fftfreq(d1)
    freq_w = torch.fft.rfftfreq(d2) if use_rfft else torch.fft.fftfreq(d2)
    freq_hw = torch.stack(torch.meshgrid(freq_h, freq_w, indexing="ij"), dim=-1)
    dist = torch.norm(freq_hw, dim=-1)
    _, indices = torch.sort(dist.reshape(-1))
    if use_rfft:
        d2 = d2 // 2 + 1
    sorted_coords = torch.stack([indices // d2, indices % d2], dim=-1)
    return sorted_coords.permute(1, 0), freq_hw


class FrequencyBandModulation(nn.Module):
    """Frequency-band modulation branch used by FDConv."""

    def __init__(
        self,
        in_channels,
        k_list=(2, 4, 8),
        lowfreq_att=False,
        fs_feat="feat",
        act="sigmoid",
        spatial="conv",
        spatial_group=1,
        spatial_kernel=3,
        init="zero",
        **kwargs,
    ):
        super().__init__()
        del kwargs
        self.k_list = tuple(k_list)
        self.fs_feat = fs_feat
        self.in_channels = in_channels
        if spatial_group > 64:
            spatial_group = in_channels
        self.spatial_group = spatial_group
        self.lowfreq_att = lowfreq_att
        self.freq_weight_conv_list = nn.ModuleList()
        if spatial != "conv":
            raise NotImplementedError
        n = len(self.k_list) + int(lowfreq_att)
        for _ in range(n):
            layer = nn.Conv2d(
                in_channels=in_channels,
                out_channels=self.spatial_group,
                stride=1,
                kernel_size=spatial_kernel,
                groups=self.spatial_group,
                padding=spatial_kernel // 2,
                bias=True,
            )
            if init == "zero":
                nn.init.normal_(layer.weight, std=1e-6)
                nn.init.constant_(layer.bias, 0)
            self.freq_weight_conv_list.append(layer)
        self.act = act

    def sp_act(self, freq_weight):
        if self.act == "sigmoid":
            return freq_weight.sigmoid() * 2
        if self.act == "tanh":
            return 1 + freq_weight.tanh()
        if self.act == "softmax":
            return freq_weight.softmax(dim=1) * freq_weight.shape[1]
        raise NotImplementedError

    def forward(self, x, att_feat=None):
        if att_feat is None:
            att_feat = x
        x_dtype = x.dtype
        x = x.float()
        pre_x = x.clone()
        b, _, h, w = x.shape
        x_fft = torch.fft.rfft2(x, norm="ortho")
        x_list = []
        for idx, freq in enumerate(self.k_list):
            mask = torch.zeros_like(x_fft[:, 0:1, :, :], device=x.device)
            _, freq_indices = get_fft2freq(d1=h, d2=w, use_rfft=True)
            freq_indices = freq_indices.max(dim=-1, keepdims=False)[0].to(x.device)
            mask[:, :, freq_indices < 0.5 / freq] = 1.0
            low_part = torch.fft.irfft2(x_fft * mask, s=(h, w), dim=(-2, -1), norm="ortho").real
            high_part = pre_x - low_part
            pre_x = low_part
            freq_weight = self.sp_act(self.freq_weight_conv_list[idx](att_feat))
            tmp = freq_weight.reshape(b, self.spatial_group, -1, h, w) * high_part.reshape(
                b, self.spatial_group, -1, h, w
            )
            x_list.append(tmp.reshape(b, -1, h, w))
        if self.lowfreq_att:
            freq_weight = self.sp_act(self.freq_weight_conv_list[len(x_list)](att_feat))
            tmp = freq_weight.reshape(b, self.spatial_group, -1, h, w) * pre_x.reshape(
                b, self.spatial_group, -1, h, w
            )
            x_list.append(tmp.reshape(b, -1, h, w))
        else:
            x_list.append(pre_x)
        return sum(x_list).to(x_dtype)


class FDConv(nn.Conv2d):
    """Frequency dynamic convolution used by the SFM-Unit."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        reduction=0.0625,
        kernel_num=16,
        use_fdconv_if_c_gt=16,
        use_fdconv_if_k_in=(1, 3),
        use_fbm_if_k_in=(3,),
        kernel_temp=1.0,
        temp=None,
        att_multi=2.0,
        param_ratio=1,
        param_reduction=1.0,
        ksm_only_kernel_att=False,
        att_grid=1,
        use_ksm_local=True,
        ksm_local_act="sigmoid",
        ksm_global_act="sigmoid",
        spatial_freq_decompose=False,
        convert_param=True,
        linear_mode=False,
        fbm_cfg=None,
        **kwargs,
    ):
        padding = autopad(kernel_size, None)
        super().__init__(in_channels, out_channels, kernel_size, padding=padding, **kwargs)
        self.use_fdconv_if_c_gt = use_fdconv_if_c_gt
        self.use_fdconv_if_k_in = tuple(use_fdconv_if_k_in)
        self.kernel_num = kernel_num
        self.param_ratio = param_ratio
        self.param_reduction = param_reduction
        self.use_ksm_local = use_ksm_local
        self.att_multi = att_multi
        self.spatial_freq_decompose = spatial_freq_decompose
        self.use_fbm_if_k_in = tuple(use_fbm_if_k_in)
        self.ksm_local_act = ksm_local_act
        self.ksm_global_act = ksm_global_act
        if self.kernel_num is None:
            self.kernel_num = self.out_channels // 2
            kernel_temp = math.sqrt(self.kernel_num * self.param_ratio)
        if temp is None:
            temp = kernel_temp
        self.alpha = min(self.out_channels, self.in_channels) // 2 * self.kernel_num * self.param_ratio / param_reduction
        if min(self.in_channels, self.out_channels) <= self.use_fdconv_if_c_gt or self.kernel_size[0] not in self.use_fdconv_if_k_in:
            return
        self.KSM_Global = KernelSpatialModulationGlobal(
            self.in_channels,
            self.out_channels,
            self.kernel_size[0],
            groups=self.groups,
            temp=temp,
            kernel_temp=kernel_temp,
            reduction=reduction,
            kernel_num=self.kernel_num * self.param_ratio,
            att_multi=att_multi,
            ksm_only_kernel_att=ksm_only_kernel_att,
            act_type=self.ksm_global_act,
            stride=self.stride,
            spatial_freq_decompose=spatial_freq_decompose,
        )
        if self.kernel_size[0] in self.use_fbm_if_k_in:
            self.FBM = FrequencyBandModulation(self.in_channels, **(fbm_cfg or {}))
        if self.use_ksm_local:
            self.KSM_Local = KernelSpatialModulationLocal(
                channel=self.in_channels, kernel_num=1, out_n=int(self.out_channels * self.kernel_size[0] * self.kernel_size[1])
            )
        self.linear_mode = linear_mode
        self.convert2dftweight(convert_param)

    def convert2dftweight(self, convert_param):
        d1, d2, k1, k2 = self.out_channels, self.in_channels, self.kernel_size[0], self.kernel_size[1]
        freq_indices, _ = get_fft2freq(d1 * k1, d2 * k2, use_rfft=True)
        weight = self.weight.permute(0, 2, 1, 3).reshape(d1 * k1, d2 * k2)
        weight_rfft = torch.fft.rfft2(weight, dim=(0, 1))
        if self.param_reduction < 1:
            generator = torch.Generator().manual_seed(freq_indices.size(1))
            freq_indices = freq_indices[:, torch.randperm(freq_indices.size(1), generator=generator)]
            freq_indices = freq_indices[:, : int(freq_indices.size(1) * self.param_reduction)]
            weight_rfft = torch.stack([weight_rfft.real, weight_rfft.imag], dim=-1)
            weight_rfft = weight_rfft[freq_indices[0, :], freq_indices[1, :]]
            weight_rfft = weight_rfft.reshape(-1, 2)[None,].repeat(self.param_ratio, 1, 1) / (
                min(self.out_channels, self.in_channels) // 2
            )
        else:
            weight_rfft = torch.stack([weight_rfft.real, weight_rfft.imag], dim=-1)[None,].repeat(
                self.param_ratio, 1, 1, 1
            ) / (min(self.out_channels, self.in_channels) // 2)

        if convert_param:
            self.dft_weight = nn.Parameter(weight_rfft, requires_grad=True)
            del self.weight
        elif self.linear_mode:
            self.weight = nn.Parameter(self.weight.squeeze(), requires_grad=True)
        self.indices = [freq_indices.reshape(2, self.kernel_num, -1) for _ in range(self.param_ratio)]

    def get_FDW(self):
        d1, d2, k1, k2 = self.out_channels, self.in_channels, self.kernel_size[0], self.kernel_size[1]
        weight = self.weight.reshape(d1, d2, k1, k2).permute(0, 2, 1, 3).reshape(d1 * k1, d2 * k2)
        weight_rfft = torch.fft.rfft2(weight, dim=(0, 1))
        return torch.stack([weight_rfft.real, weight_rfft.imag], dim=-1)[None,].repeat(
            self.param_ratio, 1, 1, 1
        ) / (min(self.out_channels, self.in_channels) // 2)

    def forward(self, x):
        x_dtype = x.dtype
        if min(self.in_channels, self.out_channels) <= self.use_fdconv_if_c_gt or self.kernel_size[0] not in self.use_fdconv_if_k_in:
            return super().forward(x)
        global_x = F.adaptive_avg_pool2d(x, 1)
        channel_attention, filter_attention, spatial_attention, kernel_attention = self.KSM_Global(global_x)
        if self.use_ksm_local:
            hr_att_logit = self.KSM_Local(global_x)
            hr_att_logit = hr_att_logit.reshape(
                x.size(0), 1, self.in_channels, self.out_channels, self.kernel_size[0], self.kernel_size[1]
            ).permute(0, 1, 3, 2, 4, 5)
            if self.ksm_local_act == "sigmoid":
                hr_att = hr_att_logit.sigmoid() * self.att_multi
            elif self.ksm_local_act == "tanh":
                hr_att = 1 + hr_att_logit.tanh()
            else:
                raise NotImplementedError
        else:
            hr_att = 1

        b, in_planes, height, width = x.shape
        dft_map = torch.zeros(
            (b, self.out_channels * self.kernel_size[0], self.in_channels * self.kernel_size[1] // 2 + 1, 2),
            device=x.device,
        )
        kernel_attention = kernel_attention.reshape(b, self.param_ratio, self.kernel_num, -1)
        dft_weight = self.dft_weight if hasattr(self, "dft_weight") else self.get_FDW()
        for i in range(self.param_ratio):
            indices = self.indices[i].to(x.device)
            if self.param_reduction < 1:
                w = dft_weight[i].reshape(self.kernel_num, -1, 2)[None]
            else:
                w = dft_weight[i][indices[0, :, :], indices[1, :, :]][None] * self.alpha
            dft_map[:, indices[0, :, :], indices[1, :, :]] += torch.stack(
                [w[..., 0] * kernel_attention[:, i], w[..., 1] * kernel_attention[:, i]], dim=-1
            )

        adaptive_weights = torch.fft.irfft2(torch.view_as_complex(dft_map), dim=(1, 2)).reshape(
            b, 1, self.out_channels, self.kernel_size[0], self.in_channels, self.kernel_size[1]
        )
        adaptive_weights = adaptive_weights.permute(0, 1, 2, 4, 3, 5)
        if hasattr(self, "FBM"):
            x = self.FBM(x)

        if self.out_channels * self.in_channels * self.kernel_size[0] * self.kernel_size[1] < (
            in_planes + self.out_channels
        ) * height * width:
            aggregate_weight = spatial_attention * channel_attention * filter_attention * adaptive_weights * hr_att
            aggregate_weight = torch.sum(aggregate_weight, dim=1)
            aggregate_weight = aggregate_weight.view(-1, self.in_channels // self.groups, self.kernel_size[0], self.kernel_size[1])
            x = x.reshape(1, -1, height, width)
            output = F.conv2d(
                x.to(aggregate_weight.dtype),
                weight=aggregate_weight,
                bias=None,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.groups * b,
            ).to(x_dtype)
            output = output.view(b, self.out_channels, output.size(-2), output.size(-1))
        else:
            aggregate_weight = spatial_attention * adaptive_weights * hr_att
            aggregate_weight = torch.sum(aggregate_weight, dim=1)
            if not isinstance(channel_attention, float):
                x = x * channel_attention.view(b, -1, 1, 1)
            aggregate_weight = aggregate_weight.view(-1, self.in_channels // self.groups, self.kernel_size[0], self.kernel_size[1])
            x = x.reshape(1, -1, height, width)
            output = F.conv2d(
                x.to(aggregate_weight.dtype),
                weight=aggregate_weight,
                bias=None,
                stride=self.stride,
                padding=self.padding,
                dilation=self.dilation,
                groups=self.groups * b,
            ).to(x_dtype)
            output = output.view(b, self.out_channels, output.size(-2), output.size(-1))
            if not isinstance(filter_attention, float):
                output = output * filter_attention.view(b, -1, 1, 1)
        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1, 1)
        return output.to(x_dtype)


class SFMChannelMixer(nn.Module):
    """Channel-partitioned spatial-frequency mixing used by SFM."""

    def __init__(self, dim, n_div=4, forward="split_cat"):
        super().__init__()
        self.dim_conv3 = dim // n_div
        self.dim_untouched = dim - self.dim_conv3
        self.partial_conv3 = FDConv(self.dim_conv3, self.dim_conv3, 3, 1)
        if forward == "slicing":
            self.forward = self.forward_slicing
        elif forward == "split_cat":
            self.forward = self.forward_split_cat
        else:
            raise NotImplementedError(f"Unsupported SFM forward mode: {forward}")

    def forward_slicing(self, x):
        x = x.clone()
        x[:, : self.dim_conv3, :, :] = self.partial_conv3(x[:, : self.dim_conv3, :, :])
        return x

    def forward_split_cat(self, x):
        x1, x2 = torch.split(x, [self.dim_conv3, self.dim_untouched], dim=1)
        return torch.cat((self.partial_conv3(x1), x2), 1)


class SFMBlock(nn.Module):
    """Spatial-Frequency Modulation residual block."""

    def __init__(
        self,
        inc,
        dim,
        n_div=4,
        mlp_ratio=2,
        drop_path=0.1,
        layer_scale_init_value=0.0,
        pconv_fw_type="split_cat",
    ):
        super().__init__()
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(Conv(dim, mlp_hidden_dim, 1), nn.Conv2d(mlp_hidden_dim, dim, 1, bias=False))
        self.spatial_mixing = SFMChannelMixer(dim, n_div, pconv_fw_type)
        self.adjust_channel = Conv(inc, dim, 1) if inc != dim else None
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        if layer_scale_init_value > 0:
            self.layer_scale = nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
        else:
            self.layer_scale = None

    def forward(self, x):
        if self.adjust_channel is not None:
            x = self.adjust_channel(x)
        shortcut = x
        x = self.spatial_mixing(x)
        x = self.mlp(x)
        layer_scale = getattr(self, "layer_scale", None)
        if layer_scale is not None:
            x = layer_scale.unsqueeze(-1).unsqueeze(-1) * x
        return shortcut + self.drop_path(x)


class SFMKernelBlock(nn.Module):
    """Kernel-level SFM container."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5, k=3):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(SFMBlock(c_, c_) for _ in range(n)))

    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class SFM(nn.Module):
    """Spatial-Frequency Modulation unit used by SGM-Net."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            SFMKernelBlock(self.c, self.c, 2, shortcut, g) if c3k else SFMBlock(self.c, self.c) for _ in range(n)
        )

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class _AnisotropicPositionEncoding(nn.Module):
    """Internal anisotropic position encoding used by GAMSA."""

    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.alpha = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.beta = nn.Parameter(torch.ones(num_heads, 1, 1))
        decay_base = torch.exp(torch.linspace(-3.0, -1.0, num_heads))
        self.register_buffer("decay_base", decay_base.view(num_heads, 1, 1))
        inv_freq = 1.0 / (10000 ** torch.linspace(0, 1, self.head_dim // 2))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, h, w, device):
        grid_h = torch.arange(h, device=device)
        grid_w = torch.arange(w, device=device)
        grid = torch.meshgrid([grid_h, grid_w], indexing="ij")
        grid = torch.stack(grid, dim=-1).reshape(h * w, 2)
        d = grid[:, None, :] - grid[None, :, :]
        d_manhattan = self.alpha * d[..., 0].abs() + self.beta * d[..., 1].abs()
        mask = -d_manhattan * self.decay_base
        t = torch.arange(h * w, device=device).type_as(self.inv_freq)
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.sin(), emb.cos(), mask


class GAMSA(nn.Module):
    """Gated anisotropic multi-scale self-attention."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.position = _AnisotropicPositionEncoding(dim, heads)
        self.qkv = nn.Linear(dim, dim * 3)
        self.gating = nn.Sequential(nn.Linear(dim, dim // 4), nn.SiLU(), nn.Linear(dim // 4, heads))
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        b, h, w, c = x.shape
        sin, cos, mask = self.position(h, w, x.device)
        gate = self.gating(x.mean(dim=(1, 2))).view(b, self.heads, 1, 1).sigmoid()
        x_flat = x.reshape(b, h * w, c)
        qkv = self.qkv(x_flat).reshape(b, h * w, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q_rope = torch.cat((-q[..., self.head_dim // 2 :], q[..., : self.head_dim // 2]), dim=-1)
        k_rope = torch.cat((-k[..., self.head_dim // 2 :], k[..., : self.head_dim // 2]), dim=-1)
        q = q * cos.unsqueeze(0).unsqueeze(0) + q_rope * sin.unsqueeze(0).unsqueeze(0)
        k = k * cos.unsqueeze(0).unsqueeze(0) + k_rope * sin.unsqueeze(0).unsqueeze(0)
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim**-0.5)
        attn = torch.softmax(attn + (mask.unsqueeze(0) * gate), dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, h, w, c)
        return self.proj(out)


class AGP(nn.Module):
    """Anisotropic Geometric Perception unit used by SGM-Net."""

    def __init__(self, c1, c2, n=1, e=0.5, num_heads=4):
        super().__init__()
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)
        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))
        self.gamsa = GAMSA(self.c, num_heads)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b_in = b.permute(0, 2, 3, 1).contiguous()
        gamsa_out = self.gamsa(b_in).permute(0, 3, 1, 2)
        b = b + (gamsa_out * self.gamma)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))
