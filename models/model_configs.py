import torch
import torch.nn as nn
import math
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass


@dataclass
class YOLOv5Config:
    name: str
    depth_multiple: float
    width_multiple: float
    description: str


YOLOv5_MODEL_CONFIGS: Dict[str, YOLOv5Config] = {
    'n': YOLOv5Config(
        name='yolov5n',
        depth_multiple=0.33,
        width_multiple=0.25,
        description='Nano version - smallest, fastest'
    ),
    's': YOLOv5Config(
        name='yolov5s',
        depth_multiple=0.33,
        width_multiple=0.50,
        description='Small version - balance of speed and accuracy'
    ),
    'm': YOLOv5Config(
        name='yolov5m',
        depth_multiple=0.67,
        width_multiple=0.75,
        description='Medium version - good accuracy'
    ),
    'l': YOLOv5Config(
        name='yolov5l',
        depth_multiple=1.0,
        width_multiple=1.0,
        description='Large version - high accuracy'
    ),
    'x': YOLOv5Config(
        name='yolov5x',
        depth_multiple=1.33,
        width_multiple=1.25,
        description='XL version - highest accuracy'
    ),
}


DEFAULT_ANCHORS = [
    [10, 13, 16, 30, 33, 23],
    [30, 61, 62, 45, 59, 119],
    [116, 90, 156, 198, 373, 326]
]


def get_yolov5_base_config(
    nc: int = 3,
    anchors: Optional[List[List[int]]] = None,
    model_size: str = 's'
) -> Dict:
    if anchors is None:
        anchors = DEFAULT_ANCHORS
    
    config = YOLOv5_MODEL_CONFIGS.get(model_size, YOLOv5_MODEL_CONFIGS['s'])
    
    return {
        'nc': nc,
        'depth_multiple': config.depth_multiple,
        'width_multiple': config.width_multiple,
        'anchors': anchors,
    }


def get_yolov5_backbone(
    width_multiple: float,
    depth_multiple: float,
    use_focus: bool = False
) -> List:
    from models.common import Conv, C3, SPPF, Focus
    
    backbone = []
    
    if use_focus:
        backbone.append([-1, 1, Focus, [64, 3]])
    else:
        backbone.append([-1, 1, Conv, [64, 6, 2, 2]])
    
    backbone.append([-1, 1, Conv, [128, 3, 2]])
    backbone.append([-1, 3, C3, [128]])
    backbone.append([-1, 1, Conv, [256, 3, 2]])
    backbone.append([-1, 6, C3, [256]])
    backbone.append([-1, 1, Conv, [512, 3, 2]])
    backbone.append([-1, 9, C3, [512]])
    backbone.append([-1, 1, Conv, [1024, 3, 2]])
    backbone.append([-1, 3, C3, [1024]])
    backbone.append([-1, 1, SPPF, [1024, 5]])
    
    return backbone


def get_yolov5_head(
    width_multiple: float,
    depth_multiple: float,
    nc: int = 3,
    anchors: Optional[List[List[int]]] = None
) -> List:
    from models.common import Conv, C3, Detect, Concat
    import torch.nn as nn
    
    if anchors is None:
        anchors = DEFAULT_ANCHORS
    
    head = [
        [-1, 1, Conv, [512, 1, 1]],
        [-1, 1, nn.Upsample, [None, 2, 'nearest']],
        [[-1, 6], 1, Concat, [1]],
        [-1, 3, C3, [512, False]],
        
        [-1, 1, Conv, [256, 1, 1]],
        [-1, 1, nn.Upsample, [None, 2, 'nearest']],
        [[-1, 4], 1, Concat, [1]],
        [-1, 3, C3, [256, False]],
        
        [-1, 1, Conv, [256, 3, 2]],
        [[-1, 14], 1, Concat, [1]],
        [-1, 3, C3, [512, False]],
        
        [-1, 1, Conv, [512, 3, 2]],
        [[-1, 10], 1, Concat, [1]],
        [-1, 3, C3, [1024, False]],
        
        [[17, 20, 23], 1, Detect, [nc, anchors]],
    ]
    
    return head


def get_yolov5_config(
    model_size: str = 's',
    nc: int = 3,
    anchors: Optional[List[List[int]]] = None,
    use_focus: bool = False
) -> Dict:
    base_config = get_yolov5_base_config(nc, anchors, model_size)
    config = YOLOv5_MODEL_CONFIGS.get(model_size, YOLOv5_MODEL_CONFIGS['s'])
    
    base_config['backbone'] = get_yolov5_backbone(
        config.width_multiple,
        config.depth_multiple,
        use_focus
    )
    
    base_config['head'] = get_yolov5_head(
        config.width_multiple,
        config.depth_multiple,
        nc,
        anchors
    )
    
    return base_config


def get_model_size_info(
    model: nn.Module,
    input_size: Tuple[int, int] = (640, 640)
) -> Dict:
    import torch
    import numpy as np
    
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    try:
        from thop import profile
        dummy_input = torch.randn(1, 3, input_size[0], input_size[1])
        
        device = next(model.parameters()).device
        dummy_input = dummy_input.to(device)
        
        flops, params = profile(model, inputs=(dummy_input,), verbose=False)
        flops_mac = flops / 1e6
        flops_gflops = flops / 1e9
    except ImportError:
        flops_mac = 0
        flops_gflops = 0
    
    model_size_mb = total_params * 4 / 1024 / 1024
    
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'model_size_mb': model_size_mb,
        'flops_mac': flops_mac,
        'flops_gflops': flops_gflops,
        'input_size': input_size
    }


def print_model_comparison(
    model_sizes: List[str] = ['n', 's', 'm', 'l', 'x']
):
    print("=" * 80)
    print("YOLOv5 Model Size Comparison")
    print("=" * 80)
    print(f"{'Model':<10} {'Depth Mul':<12} {'Width Mul':<12} {'Params(M)':<12} {'Size(MB)':<12}")
    print("-" * 80)
    
    for size in model_sizes:
        if size not in YOLOv5_MODEL_CONFIGS:
            continue
        
        config = YOLOv5_MODEL_CONFIGS[size]
        
        approx_params = {
            'n': 1.9,
            's': 7.2,
            'm': 21.2,
            'l': 46.5,
            'x': 86.7
        }.get(size, 0)
        
        approx_size = approx_params * 4
        
        print(f"{'yolov5' + size:<10} "
              f"{config.depth_multiple:<12.2f} "
              f"{config.width_multiple:<12.2f} "
              f"{approx_params:<12.1f} "
              f"{approx_size:<12.1f}")
    
    print("=" * 80)
    print("\nRecommendations:")
    print("  - yolov5n: Best for edge devices (mobile, Raspberry Pi)")
    print("  - yolov5s: Good balance for most applications")
    print("  - yolov5m: Better accuracy, still fast on GPU")
    print("  - yolov5l/x: Highest accuracy, best for server deployment")


def create_lightweight_backbone_config(
    backbone_type: str = 'mobilenetv3',
    width_multiple: float = 1.0
) -> Dict:
    configs = {
        'mobilenetv3': {
            'name': 'MobileNetV3',
            'description': 'Lightweight backbone with inverted residuals and linear bottlenecks',
            'approx_params': 3.0,
            'approx_flops': 0.3
        },
        'mobilenetv3_small': {
            'name': 'MobileNetV3-Small',
            'description': 'Small version of MobileNetV3',
            'approx_params': 1.5,
            'approx_flops': 0.1
        },
        'shufflenetv2': {
            'name': 'ShuffleNetV2',
            'description': 'Lightweight backbone with channel shuffle',
            'approx_params': 2.0,
            'approx_flops': 0.2
        },
        'shufflenetv2_x0.5': {
            'name': 'ShuffleNetV2-x0.5',
            'description': '0.5x width ShuffleNetV2',
            'approx_params': 1.0,
            'approx_flops': 0.1
        },
    }
    
    return configs.get(backbone_type, configs['mobilenetv3'])


def get_acceleration_techniques() -> Dict:
    return {
        'knowledge_distillation': {
            'description': 'Train small student model using large teacher model predictions',
            'expected_speedup': '1.5-3x',
            'expected_accuracy_loss': '1-3% mAP'
        },
        'model_pruning': {
            'description': 'Remove unimportant channels/filters from trained model',
            'expected_speedup': '1.5-4x',
            'expected_accuracy_loss': '0.5-5% mAP'
        },
        'quantization': {
            'description': 'Convert FP32 model to INT8',
            'expected_speedup': '2-4x',
            'expected_accuracy_loss': '0.1-2% mAP'
        },
        'tensorrt': {
            'description': 'NVIDIA TensorRT optimization',
            'expected_speedup': '2-5x',
            'expected_accuracy_loss': '0-1% mAP'
        },
        'openvino': {
            'description': 'Intel OpenVINO optimization',
            'expected_speedup': '1.5-3x',
            'expected_accuracy_loss': '0-1% mAP'
        },
    }
