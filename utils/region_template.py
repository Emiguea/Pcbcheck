import numpy as np
import cv2
import json
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Tuple, Optional, Union
from pathlib import Path
from enum import IntEnum


class PCBRegionType(IntEnum):
    POWER = 0
    SIGNAL = 1
    PAD = 2
    SILKSCREEN = 3
    UNKNOWN = 4


REGION_NAMES = {
    PCBRegionType.POWER: '电源区',
    PCBRegionType.SIGNAL: '信号区',
    PCBRegionType.PAD: '焊盘区',
    PCBRegionType.SILKSCREEN: '丝印区',
    PCBRegionType.UNKNOWN: '未知区域'
}


REGION_COLORS = {
    PCBRegionType.POWER: (255, 0, 0),
    PCBRegionType.SIGNAL: (0, 255, 0),
    PCBRegionType.PAD: (0, 0, 255),
    PCBRegionType.SILKSCREEN: (255, 255, 0),
    PCBRegionType.UNKNOWN: (128, 128, 128)
}


@dataclass
class PCBRegion:
    region_type: PCBRegionType
    region_name: str
    points: List[Tuple[int, int]]
    confidence_threshold: float = 0.5
    severity_weight: float = 1.0
    description: str = ''
    priority: int = 0
    mask: Optional[np.ndarray] = None
    
    def to_dict(self) -> Dict:
        return {
            'region_type': int(self.region_type),
            'region_name': self.region_name,
            'points': self.points,
            'confidence_threshold': self.confidence_threshold,
            'severity_weight': self.severity_weight,
            'description': self.description,
            'priority': self.priority
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'PCBRegion':
        return cls(
            region_type=PCBRegionType(data['region_type']),
            region_name=data['region_name'],
            points=data['points'],
            confidence_threshold=data.get('confidence_threshold', 0.5),
            severity_weight=data.get('severity_weight', 1.0),
            description=data.get('description', ''),
            priority=data.get('priority', 0)
        )


@dataclass
class PCBTemplate:
    name: str
    description: str
    image_size: Tuple[int, int]
    regions: List[PCBRegion] = field(default_factory=list)
    template_image: Optional[np.ndarray] = None
    keypoints: Optional[List] = None
    descriptors: Optional[np.ndarray] = None
    
    def to_dict(self) -> Dict:
        return {
            'name': self.name,
            'description': self.description,
            'image_size': self.image_size,
            'regions': [r.to_dict() for r in self.regions]
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> 'PCBTemplate':
        regions = [PCBRegion.from_dict(r) for r in data.get('regions', [])]
        return cls(
            name=data['name'],
            description=data.get('description', ''),
            image_size=tuple(data['image_size']),
            regions=regions
        )


def create_default_regions(
    image_size: Tuple[int, int],
    power_threshold: float = 0.5,
    signal_threshold: float = 0.3,
    pad_threshold: float = 0.4,
    silkscreen_threshold: float = 0.25,
    use_overlap_design: bool = False
) -> List[PCBRegion]:
    h, w = image_size
    
    regions = []
    
    if use_overlap_design:
        regions.append(PCBRegion(
            region_type=PCBRegionType.PAD,
            region_name=REGION_NAMES[PCBRegionType.PAD],
            points=[(w * 3 // 4, 0), (w, 0), (w, h), (w * 3 // 4, h)],
            confidence_threshold=pad_threshold,
            severity_weight=1.8,
            priority=4,
            description='焊盘区域 - 焊接区域，缺陷容忍度最低，优先级最高'
        ))
        
        regions.append(PCBRegion(
            region_type=PCBRegionType.POWER,
            region_name=REGION_NAMES[PCBRegionType.POWER],
            points=[(0, 0), (w // 4, 0), (w // 4, h), (0, h)],
            confidence_threshold=power_threshold,
            severity_weight=1.5,
            priority=3,
            description='电源区域 - 高电压/大电流区域，缺陷容忍度低'
        ))
        
        regions.append(PCBRegion(
            region_type=PCBRegionType.SIGNAL,
            region_name=REGION_NAMES[PCBRegionType.SIGNAL],
            points=[(w // 4, 0), (w * 3 // 4, 0), (w * 3 // 4, h), (w // 4, h)],
            confidence_threshold=signal_threshold,
            severity_weight=1.2,
            priority=2,
            description='信号区域 - 信号传输区域'
        ))
        
        regions.append(PCBRegion(
            region_type=PCBRegionType.SILKSCREEN,
            region_name=REGION_NAMES[PCBRegionType.SILKSCREEN],
            points=[(w // 6, h // 6), (w * 5 // 6, h // 6), (w * 5 // 6, h * 5 // 6), (w // 6, h * 5 // 6)],
            confidence_threshold=silkscreen_threshold,
            severity_weight=0.8,
            priority=1,
            description='丝印区域 - 文字标识区域，缺陷容忍度高，优先级最低'
        ))
    else:
        regions.append(PCBRegion(
            region_type=PCBRegionType.POWER,
            region_name=REGION_NAMES[PCBRegionType.POWER],
            points=[(0, 0), (w // 3, 0), (w // 3, h // 2), (0, h // 2)],
            confidence_threshold=power_threshold,
            severity_weight=1.5,
            priority=3,
            description='电源区域 - 左上区域，高电压/大电流区域'
        ))
        
        regions.append(PCBRegion(
            region_type=PCBRegionType.SIGNAL,
            region_name=REGION_NAMES[PCBRegionType.SIGNAL],
            points=[(w // 3, 0), (w * 2 // 3, 0), (w * 2 // 3, h), (w // 3, h)],
            confidence_threshold=signal_threshold,
            severity_weight=1.2,
            priority=2,
            description='信号区域 - 中间区域，信号传输区域'
        ))
        
        regions.append(PCBRegion(
            region_type=PCBRegionType.PAD,
            region_name=REGION_NAMES[PCBRegionType.PAD],
            points=[(w * 2 // 3, 0), (w, 0), (w, h // 2), (w * 2 // 3, h // 2)],
            confidence_threshold=pad_threshold,
            severity_weight=1.8,
            priority=4,
            description='焊盘区域 - 右上区域，焊接区域'
        ))
        
        regions.append(PCBRegion(
            region_type=PCBRegionType.SILKSCREEN,
            region_name=REGION_NAMES[PCBRegionType.SILKSCREEN],
            points=[(0, h // 2), (w, h // 2), (w, h), (0, h)],
            confidence_threshold=silkscreen_threshold,
            severity_weight=0.8,
            priority=1,
            description='丝印区域 - 下半区域，文字标识区域'
        ))
    
    return regions


def save_template(template: PCBTemplate, file_path: str):
    template_dict = template.to_dict()
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(template_dict, f, ensure_ascii=False, indent=2)
    print(f'Template saved to {file_path}')


def load_template(file_path: str) -> PCBTemplate:
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return PCBTemplate.from_dict(data)


def create_region_masks(template: PCBTemplate, image_size: Tuple[int, int] = None) -> List[PCBRegion]:
    if image_size is None:
        image_size = template.image_size
    
    h, w = image_size
    
    for region in template.regions:
        mask = np.zeros((h, w), dtype=np.uint8)
        
        points = np.array(region.points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(mask, [points], 255)
        
        region.mask = mask
    
    return template.regions


def get_region_for_point(
    point: Tuple[int, int],
    template: PCBTemplate,
    with_masks: bool = True,
    use_priority: bool = True
) -> Tuple[PCBRegionType, PCBRegion]:
    x, y = point
    
    regions_to_check = template.regions
    if use_priority:
        regions_to_check = sorted(template.regions, key=lambda r: r.priority, reverse=True)
    
    for region in regions_to_check:
        if region.mask is not None and with_masks:
            if 0 <= y < region.mask.shape[0] and 0 <= x < region.mask.shape[1]:
                if region.mask[y, x] > 0:
                    return region.region_type, region
        else:
            points = region.points
            if len(points) >= 3:
                if point_in_polygon(point, points):
                    return region.region_type, region
    
    return PCBRegionType.UNKNOWN, PCBRegion(
        region_type=PCBRegionType.UNKNOWN,
        region_name=REGION_NAMES[PCBRegionType.UNKNOWN],
        points=[],
        confidence_threshold=0.5,
        severity_weight=1.0,
        priority=0,
        description='未知区域'
    )


def get_all_regions_for_point(
    point: Tuple[int, int],
    template: PCBTemplate,
    with_masks: bool = True
) -> List[Tuple[PCBRegionType, PCBRegion]]:
    x, y = point
    matched_regions = []
    
    for region in template.regions:
        if region.mask is not None and with_masks:
            if 0 <= y < region.mask.shape[0] and 0 <= x < region.mask.shape[1]:
                if region.mask[y, x] > 0:
                    matched_regions.append((region.region_type, region))
        else:
            points = region.points
            if len(points) >= 3:
                if point_in_polygon(point, points):
                    matched_regions.append((region.region_type, region))
    
    matched_regions.sort(key=lambda r: r[1].priority, reverse=True)
    
    return matched_regions


def point_in_polygon(point: Tuple[int, int], polygon: List[Tuple[int, int]]) -> bool:
    x, y = point
    n = len(polygon)
    inside = False
    
    p1x, p1y = polygon[0]
    for i in range(n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xints = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xints:
                        inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside


def draw_regions_on_image(
    image: np.ndarray,
    regions: List[PCBRegion],
    draw_mask: bool = True,
    draw_labels: bool = True,
    alpha: float = 0.3
) -> np.ndarray:
    result = image.copy()
    
    for region in regions:
        color = REGION_COLORS[region.region_type]
        
        if region.mask is not None and draw_mask:
            colored_mask = np.zeros_like(result)
            colored_mask[region.mask > 0] = color
            cv2.addWeighted(result, 1.0, colored_mask, alpha, 0, result)
        
        if len(region.points) >= 2:
            points = np.array(region.points, dtype=np.int32)
            cv2.polylines(result, [points], True, color, 2)
        
        if draw_labels and len(region.points) >= 3:
            centroid = np.mean(region.points, axis=0).astype(np.int32)
            label = f"{region.region_name}\n(th={region.confidence_threshold:.2f})"
            
            lines = label.split('\n')
            for i, line in enumerate(lines):
                cv2.putText(
                    result,
                    line,
                    (centroid[0] - 50, centroid[1] - 10 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2
                )
    
    return result
