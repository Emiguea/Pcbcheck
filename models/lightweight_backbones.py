import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import math


def autopad(k, p=None):
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p


class ConvBNReLU(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.ReLU6(inplace=True) if act else nn.Identity()
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class ConvBNHswish(nn.Module):
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p), groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.Hardswish(inplace=True) if act else nn.Identity()
    
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.inplace = inplace
    
    def forward(self, x):
        return F.relu6(x + 3, inplace=self.inplace) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super().__init__()
        self.inplace = inplace
    
    def forward(self, x):
        return x * F.relu6(x + 3, inplace=self.inplace) / 6


class SqueezeExcite(nn.Module):
    def __init__(self, input_c, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_c, input_c // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(input_c // reduction, input_c, bias=False),
            h_sigmoid()
        )
    
    def forward(self, x):
        batch_size, channels, height, width = x.size()
        
        y = F.adaptive_avg_pool2d(x, (1, 1)).view(batch_size, channels)
        y = self.fc(y).view(batch_size, channels, 1, 1)
        
        return x * y.expand_as(x)


class InvertedResidual(nn.Module):
    def __init__(self, c1, c2, k, s, expand_ratio, se=False, nl='RE'):
        super().__init__()
        
        hidden_dim = int(c1 * expand_ratio)
        self.use_res_connect = s == 1 and c1 == c2
        
        if nl == 'RE':
            nlin_layer = nn.ReLU
        elif nl == 'HS':
            nlin_layer = nn.Hardswish
        else:
            nlin_layer = nn.ReLU
        
        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(c1, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nlin_layer(inplace=True),
            ])
        
        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, k, s, autopad(k), groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nlin_layer(inplace=True),
        ])
        
        if se:
            layers.append(SqueezeExcite(hidden_dim))
        
        layers.extend([
            nn.Conv2d(hidden_dim, c2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2),
        ])
        
        self.conv = nn.Sequential(*layers)
    
    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)


class MobileNetV3Backbone(nn.Module):
    def __init__(
        self,
        width_mult: float = 1.0,
        depth_mult: float = 1.0,
        small: bool = False,
        return_layers: Tuple[int, ...] = (4, 7, 13, 16)
    ):
        super().__init__()
        
        self.width_mult = width_mult
        self.depth_mult = depth_mult
        self.small = small
        self.return_layers = return_layers
        
        if small:
            self.cfg = [
                [16, 16, 3, 2, True, 'RE', 1],
                [16, 24, 3, 2, False, 'RE', 4.5],
                [24, 24, 3, 1, False, 'RE', 3.67],
                [24, 40, 5, 2, True, 'HS', 4],
                [40, 40, 5, 1, True, 'HS', 6],
                [40, 40, 5, 1, True, 'HS', 6],
                [40, 48, 5, 1, True, 'HS', 3],
                [48, 48, 5, 1, True, 'HS', 3],
                [48, 96, 5, 2, True, 'HS', 6],
                [96, 96, 5, 1, True, 'HS', 6],
                [96, 96, 5, 1, True, 'HS', 6],
            ]
        else:
            self.cfg = [
                [16, 16, 3, 1, False, 'RE', 1],
                [16, 24, 3, 2, False, 'RE', 4],
                [24, 24, 3, 1, False, 'RE', 3],
                [24, 40, 5, 2, True, 'RE', 3],
                [40, 40, 5, 1, True, 'RE', 3],
                [40, 40, 5, 1, True, 'RE', 3],
                [40, 80, 3, 2, False, 'HS', 6],
                [80, 80, 3, 1, False, 'HS', 2.5],
                [80, 80, 3, 1, False, 'HS', 2.3],
                [80, 80, 3, 1, False, 'HS', 2.3],
                [80, 112, 3, 1, True, 'HS', 6],
                [112, 112, 3, 1, True, 'HS', 6],
                [112, 160, 5, 2, True, 'HS', 6],
                [160, 160, 5, 1, True, 'HS', 6],
                [160, 160, 5, 1, True, 'HS', 6],
            ]
        
        self._build_layers()
    
    def _make_divisible(self, v, divisor=8, min_value=None):
        if min_value is None:
            min_value = divisor
        new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
        if new_v < 0.9 * v:
            new_v += divisor
        return new_v
    
    def _build_layers(self):
        width_mult = self.width_mult
        
        layers = []
        
        if self.small:
            first_conv = ConvBNHswish(3, self._make_divisible(16 * width_mult), 3, 2)
        else:
            first_conv = ConvBNHswish(3, self._make_divisible(16 * width_mult), 3, 2)
        
        layers.append(first_conv)
        
        for i, (input_c, output_c, k, s, se, nl, t) in enumerate(self.cfg):
            input_c = self._make_divisible(input_c * width_mult)
            output_c = self._make_divisible(output_c * width_mult)
            
            block = InvertedResidual(input_c, output_c, k, s, t, se, nl)
            layers.append(block)
        
        last_c = self.cfg[-1][1]
        last_c = self._make_divisible(last_c * width_mult * 6)
        
        last_conv = ConvBNHswish(
            self._make_divisible(self.cfg[-1][1] * width_mult),
            last_c,
            1
        )
        layers.append(last_conv)
        
        self.layers = nn.ModuleList(layers)
    
    def forward(self, x):
        outputs = []
        
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in self.return_layers:
                outputs.append(x)
        
        while len(outputs) < 4:
            outputs.append(x)
        
        return outputs


class ChannelShuffle(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups
    
    def forward(self, x):
        batch_size, num_channels, height, width = x.size()
        
        channels_per_group = num_channels // self.groups
        
        x = x.view(batch_size, self.groups, channels_per_group, height, width)
        
        x = x.transpose(1, 2).contiguous()
        
        x = x.view(batch_size, -1, height, width)
        
        return x


class ShuffleNetV2Block(nn.Module):
    def __init__(self, c1, c2, c_mid, stride, use_se=False):
        super().__init__()
        
        self.stride = stride
        self.use_se = use_se
        
        if stride == 1:
            c2 = c2 - c1
        
        self.branch1 = nn.Sequential(
            nn.Conv2d(c1, c1, 3, stride, 1, groups=c1, bias=False),
            nn.BatchNorm2d(c1),
            nn.Conv2d(c1, c2 // 2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2 // 2),
            nn.ReLU(inplace=True),
        )
        
        self.branch2 = nn.Sequential(
            nn.Conv2d(c1, c2 // 2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2 // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2 // 2, c2 // 2, 3, stride, 1, groups=c2 // 2, bias=False),
            nn.BatchNorm2d(c2 // 2),
            nn.Conv2d(c2 // 2, c2 // 2, 1, 1, 0, bias=False),
            nn.BatchNorm2d(c2 // 2),
            nn.ReLU(inplace=True),
        )
        
        self.channel_shuffle = ChannelShuffle(2)
    
    def forward(self, x):
        if self.stride == 1:
            x1, x2 = x.chunk(2, dim=1)
            out = torch.cat((x1, self.branch2(x2)), dim=1)
        else:
            out = torch.cat((self.branch1(x), self.branch2(x)), dim=1)
        
        out = self.channel_shuffle(out)
        
        return out


class ShuffleNetV2Backbone(nn.Module):
    def __init__(
        self,
        width_mult: float = 1.0,
        model_size: str = '1.5x',
        return_layers: Tuple[int, ...] = (2, 5, 12, 15)
    ):
        super().__init__()
        
        self.width_mult = width_mult
        self.model_size = model_size
        self.return_layers = return_layers
        
        self.stage_repeats = [4, 8, 4]
        
        if model_size == '0.5x':
            self.stage_out_channels = [-1, 24, 48, 96, 192, 1024]
        elif model_size == '1.0x':
            self.stage_out_channels = [-1, 24, 116, 232, 464, 1024]
        elif model_size == '1.5x':
            self.stage_out_channels = [-1, 24, 176, 352, 704, 1024]
        elif model_size == '2.0x':
            self.stage_out_channels = [-1, 24, 244, 488, 976, 2048]
        else:
            self.stage_out_channels = [-1, 24, 116, 232, 464, 1024]
        
        self._build_layers()
    
    def _build_layers(self):
        layers = []
        
        layers.append(ConvBNReLU(3, 24, 3, 2))
        
        in_channels = 24
        
        for idx, num_repeats in enumerate(self.stage_repeats):
            output_channels = self.stage_out_channels[idx + 2]
            
            layers.append(ShuffleNetV2Block(in_channels, output_channels, output_channels // 2, stride=2))
            
            for _ in range(num_repeats - 1):
                layers.append(ShuffleNetV2Block(output_channels, output_channels, output_channels // 2, stride=1))
            
            in_channels = output_channels
        
        layers.append(ConvBNReLU(in_channels, self.stage_out_channels[-1], 1, 1))
        
        self.layers = nn.ModuleList(layers)
    
    def forward(self, x):
        outputs = []
        
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i in self.return_layers:
                outputs.append(x)
        
        while len(outputs) < 4:
            outputs.append(x)
        
        return outputs


@dataclass
class LightweightBackboneConfig:
    name: str
    width_mult: float = 1.0
    depth_mult: float = 1.0
    approx_params: float = 0.0
    approx_flops: float = 0.0
    description: str = ''


LIGHTWEIGHT_BACKBONES: Dict[str, LightweightBackboneConfig] = {
    'mobilenetv3_small': LightweightBackboneConfig(
        name='MobileNetV3-Small',
        width_mult=1.0,
        approx_params=1.5,
        approx_flops=0.06,
        description='Small MobileNetV3 for edge devices'
    ),
    'mobilenetv3_large': LightweightBackboneConfig(
        name='MobileNetV3-Large',
        width_mult=1.0,
        approx_params=3.9,
        approx_flops=0.22,
        description='Large MobileNetV3 for better accuracy'
    ),
    'mobilenetv3_small_0.75': LightweightBackboneConfig(
        name='MobileNetV3-Small-0.75x',
        width_mult=0.75,
        approx_params=1.0,
        approx_flops=0.03,
        description='Small MobileNetV3 with 0.75x width'
    ),
    'shufflenetv2_0.5x': LightweightBackboneConfig(
        name='ShuffleNetV2-0.5x',
        width_mult=0.5,
        approx_params=1.4,
        approx_flops=0.04,
        description='ShuffleNetV2 with 0.5x channels'
    ),
    'shufflenetv2_1.0x': LightweightBackboneConfig(
        name='ShuffleNetV2-1.0x',
        width_mult=1.0,
        approx_params=2.3,
        approx_flops=0.15,
        description='ShuffleNetV2 with 1.0x channels'
    ),
    'shufflenetv2_1.5x': LightweightBackboneConfig(
        name='ShuffleNetV2-1.5x',
        width_mult=1.5,
        approx_params=3.5,
        approx_flops=0.30,
        description='ShuffleNetV2 with 1.5x channels'
    ),
    'shufflenetv2_2.0x': LightweightBackboneConfig(
        name='ShuffleNetV2-2.0x',
        width_mult=2.0,
        approx_params=5.1,
        approx_flops=0.58,
        description='ShuffleNetV2 with 2.0x channels'
    ),
}


def get_backbone_comparison() -> Dict:
    return {
        'original_yolov5s': {
            'params_m': 7.2,
            'flops_g': 16.5,
            'speed': 'Baseline',
            'accuracy': 'Baseline'
        },
        'mobilenetv3_small': {
            'params_m': 1.5,
            'flops_g': 0.06,
            'speed': '~5x faster',
            'accuracy': '-3-5% mAP'
        },
        'mobilenetv3_large': {
            'params_m': 3.9,
            'flops_g': 0.22,
            'speed': '~3x faster',
            'accuracy': '-1-3% mAP'
        },
        'shufflenetv2_1.0x': {
            'params_m': 2.3,
            'flops_g': 0.15,
            'speed': '~3-4x faster',
            'accuracy': '-2-4% mAP'
        },
    }


def print_lightweight_backbone_guide():
    print("=" * 80)
    print("Lightweight Backbones for YOLOv5")
    print("=" * 80)
    print()
    print("Available Backbones:")
    print()
    print("1. MobileNetV3:")
    print("   - Architecture: Inverted residuals, squeeze-excitation, hardswish")
    print("   - Variants: Small, Large (with width multipliers 0.75x, 1.0x)")
    print("   - Best for: Mobile devices, general edge deployment")
    print()
    print("2. ShuffleNetV2:")
    print("   - Architecture: Channel shuffle, pointwise group convolutions")
    print("   - Variants: 0.5x, 1.0x, 1.5x, 2.0x")
    print("   - Best for: CPU inference, high-speed requirements")
    print()
    print("Comparison (vs YOLOv5s):")
    print("-" * 80)
    print(f"{'Backbone':<25} {'Params(M)':<10} {'FLOPs(G)':<10} {'Speed':<15} {'Accuracy Loss'}")
    print("-" * 80)
    print(f"{'YOLOv5s (Original)':<25} {'7.2':<10} {'16.5':<10} {'Baseline':<15} {'Baseline'}")
    print(f"{'MobileNetV3-Small':<25} {'1.5':<10} {'0.06':<10} {'~5x faster':<15} {'-3-5% mAP'}")
    print(f"{'MobileNetV3-Large':<25} {'3.9':<10} {'0.22':<10} {'~3x faster':<15} {'-1-3% mAP'}")
    print(f"{'ShuffleNetV2-0.5x':<25} {'1.4':<10} {'0.04':<10} {'~5-6x faster':<15} {'-4-6% mAP'}")
    print(f"{'ShuffleNetV2-1.0x':<25} {'2.3':<10} {'0.15':<10} {'~3-4x faster':<15} {'-2-4% mAP'}")
    print("=" * 80)
    print()
    print("Recommendations:")
    print("  - High accuracy, moderate speed: MobileNetV3-Large")
    print("  - High speed, moderate accuracy: MobileNetV3-Small or ShuffleNetV2-1.0x")
    print("  - Maximum speed: ShuffleNetV2-0.5x")
    print("  - CPU optimization: ShuffleNetV2 (channel shuffle is CPU-friendly)")
    print("=" * 80)
