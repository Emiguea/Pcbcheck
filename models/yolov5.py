import torch
import torch.nn as nn
import math
from copy import deepcopy
from models.common import Conv, C3, SPPF, Detect, Concat, Focus, SPP, DWConv

MODULE_WHITELIST = {
    'Conv': Conv,
    'C3': C3,
    'SPP': SPP,
    'SPPF': SPPF,
    'Focus': Focus,
    'Concat': Concat,
    'Detect': Detect,
    'DWConv': DWConv,
    'Upsample': nn.Upsample,
    'BatchNorm2d': nn.BatchNorm2d,
}


def safe_eval_module(module_name):
    if module_name in MODULE_WHITELIST:
        return MODULE_WHITELIST[module_name]
    
    if '.' in module_name:
        parts = module_name.split('.')
        if len(parts) == 2 and parts[0] == 'nn':
            if hasattr(nn, parts[1]):
                return getattr(nn, parts[1])
    
    raise ValueError(f"Module '{module_name}' is not in the whitelist. "
                     f"Allowed modules: {list(MODULE_WHITELIST.keys())}")


def safe_eval_arg(arg_str):
    if not isinstance(arg_str, str):
        return arg_str
    
    if arg_str == 'None':
        return None
    if arg_str == 'True':
        return True
    if arg_str == 'False':
        return False
    if arg_str == 'nearest':
        return 'nearest'
    if arg_str == 'bilinear':
        return 'bilinear'
    
    try:
        return int(arg_str)
    except ValueError:
        pass
    
    try:
        return float(arg_str)
    except ValueError:
        pass
    
    raise ValueError(f"Cannot safely evaluate argument: '{arg_str}'. "
                     f"Use literal values or allowed strings: None, True, False, 'nearest', 'bilinear'")


class YOLOv5(nn.Module):
    def __init__(self, cfg='yolov5s', ch=3, nc=None, anchors=None):
        super().__init__()
        
        if isinstance(cfg, dict):
            self.yaml = cfg
        else:
            import yaml
            self.yaml_file = cfg
            with open(cfg) as f:
                self.yaml = yaml.safe_load(f)
        
        if nc and nc != self.yaml['nc']:
            self.yaml['nc'] = nc
        
        if anchors:
            self.yaml['anchors'] = round(anchors)
        
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=[ch])
        self.names = [str(i) for i in range(self.yaml['nc'])]
        self.inplace = self.yaml.get('inplace', True)
        
        m = self.model[-1]
        if isinstance(m, Detect):
            s = 256
            m.inplace = self.inplace
            m.stride = torch.tensor([s / x.shape[-2] for x in self.forward(torch.zeros(1, ch, s, s))])
            m.anchors /= m.stride.view(-1, 1, 1)
            self.stride = m.stride
            self._initialize_biases()
        
        self._initialize_weights()
    
    def forward(self, x):
        y = []
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        return x
    
    def _initialize_biases(self, cf=None):
        m = self.model[-1]
        for mi, s in zip(m.m, m.stride):
            b = mi.bias.view(m.na, -1)
            b.data[:, 4] += math.log(8 / (640 / s) ** 2)
            b.data[:, 5:] += math.log(0.6 / (m.nc - 0.999999)) if cf is None else torch.log(cf / cf.sum())
            mi.bias = torch.nn.Parameter(b.view(-1), requires_grad=True)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


def parse_model(d, ch):
    anchors, nc, gd, gw = d['anchors'], d['nc'], d['depth_multiple'], d['width_multiple']
    na = (len(anchors[0]) // 2) if isinstance(anchors, list) else anchors
    no = na * (nc + 5)
    
    layers, save, c2 = [], [], ch[-1]
    
    for i, (f, n, m, args) in enumerate(d['backbone'] + d['head']):
        if isinstance(m, str):
            m = safe_eval_module(m)
        
        for j, a in enumerate(args):
            if isinstance(a, str):
                args[j] = safe_eval_arg(a)
        
        n = max(round(n * gd), 1) if n > 1 else n
        if m in [Conv, C3, SPPF, SPP, Focus, DWConv]:
            c1, c2 = ch[f], args[0]
            if c2 != no:
                c2 = make_divisible(c2 * gw, 8)
            
            args = [c1, c2, *args[1:]]
            if m is C3:
                args.insert(2, n)
                n = 1
        elif m is nn.BatchNorm2d:
            args = [ch[f]]
        elif m is Concat:
            c2 = sum(ch[x] for x in f)
        elif m is Detect:
            args.append([ch[x] for x in f])
            if isinstance(args[1], int):
                args[1] = [list(range(args[1] * 2))] * len(f)
        elif m is nn.Upsample:
            c2 = ch[f]
        else:
            c2 = ch[f]
        
        m_ = nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)
        t = str(m)[8:-2].replace('__main__.', '')
        np = sum(x.numel() for x in m_.parameters())
        m_.i, m_.f, m_.type, m_.np = i, f, t, np
        
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)
    
    return nn.Sequential(*layers), sorted(save)


def make_divisible(x, divisor):
    return math.ceil(x / divisor) * divisor


def create_yolov5s(ch=3, nc=3, anchors=None):
    cfg = {
        'nc': nc,
        'depth_multiple': 0.33,
        'width_multiple': 0.50,
        'anchors': [[10, 13, 16, 30, 33, 23],
                    [30, 61, 62, 45, 59, 119],
                    [116, 90, 156, 198, 373, 326]],
        'backbone': [
            [-1, 1, Conv, [64, 6, 2, 2]],
            [-1, 1, Conv, [128, 3, 2]],
            [-1, 3, C3, [128]],
            [-1, 1, Conv, [256, 3, 2]],
            [-1, 6, C3, [256]],
            [-1, 1, Conv, [512, 3, 2]],
            [-1, 9, C3, [512]],
            [-1, 1, Conv, [1024, 3, 2]],
            [-1, 3, C3, [1024]],
            [-1, 1, SPPF, [1024, 5]],
        ],
        'head': [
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
    }
    
    if anchors is not None:
        cfg['anchors'] = anchors
    
    return YOLOv5(cfg, ch=ch)
