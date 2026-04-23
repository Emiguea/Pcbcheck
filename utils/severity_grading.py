import numpy as np
import cv2
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
from enum import IntEnum


class SeverityLevel(IntEnum):
    CRITICAL = 4
    HIGH = 3
    MEDIUM = 2
    LOW = 1
    INSIGNIFICANT = 0


SEVERITY_NAMES = {
    SeverityLevel.CRITICAL: '极严重',
    SeverityLevel.HIGH: '严重',
    SeverityLevel.MEDIUM: '中等',
    SeverityLevel.LOW: '轻微',
    SeverityLevel.INSIGNIFICANT: '可忽略'
}


SEVERITY_COLORS = {
    SeverityLevel.CRITICAL: (0, 0, 255),
    SeverityLevel.HIGH: (0, 100, 255),
    SeverityLevel.MEDIUM: (0, 165, 255),
    SeverityLevel.LOW: (0, 255, 255),
    SeverityLevel.INSIGNIFICANT: (0, 255, 0)
}


@dataclass
class DefectSeverity:
    category: int
    category_name: str
    bbox: List[int]
    score: float
    severity_level: SeverityLevel
    severity_name: str
    severity_score: float
    contributing_factors: Dict[str, float] = field(default_factory=dict)


class DefectSeverityGrader:
    def __init__(self, class_names: List[str], config: Optional[Dict] = None):
        self.class_names = class_names
        self.config = config or self._get_default_config()
    
    @staticmethod
    def _get_default_config() -> Dict:
        return {
            'category_weights': {
                '短路': 3.5,
                '断路': 3.2,
                '焊点缺失': 2.8,
            },
            'size_weights': {
                'tiny': 0.5,
                'small': 1.0,
                'medium': 1.5,
                'large': 2.0,
                'huge': 2.5
            },
            'size_thresholds': {
                'tiny': 100,
                'small': 400,
                'medium': 900,
                'large': 1600,
            },
            'confidence_weight': 1.2,
            'density_weight': 0.8,
            'severity_thresholds': {
                'critical': 8.0,
                'high': 6.0,
                'medium': 4.0,
                'low': 2.0,
            },
            'max_density_radius': 100,
        }
    
    def _get_category_weight(self, category_name: str) -> float:
        return self.config['category_weights'].get(category_name, 1.0)
    
    def _get_size_factor(self, area: float, img_area: float) -> Tuple[float, str]:
        thresholds = self.config['size_thresholds']
        size_weights = self.config['size_weights']
        
        normalized_area = area / img_area * 10000
        
        if normalized_area < thresholds['tiny']:
            return size_weights['tiny'], 'tiny'
        elif normalized_area < thresholds['small']:
            return size_weights['small'], 'small'
        elif normalized_area < thresholds['medium']:
            return size_weights['medium'], 'medium'
        elif normalized_area < thresholds['large']:
            return size_weights['large'], 'large'
        else:
            return size_weights['huge'], 'huge'
    
    def _get_confidence_factor(self, score: float) -> float:
        return 1.0 + (score - 0.5) * self.config['confidence_weight']
    
    def _calculate_neighbor_density(
        self, 
        current_bbox: List[int], 
        all_detections: List[Dict],
        img_shape: Tuple[int, int]
    ) -> float:
        if len(all_detections) <= 1:
            return 0.0
        
        x1, y1, x2, y2 = current_bbox
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        
        nearby_count = 0
        radius = self.config['max_density_radius']
        
        for det in all_detections:
            bx1, by1, bx2, by2 = det['bbox']
            bcx, bcy = (bx1 + bx2) / 2, (by1 + by2) / 2
            
            distance = np.sqrt((cx - bcx) ** 2 + (cy - bcy) ** 2)
            if distance < radius and distance > 0:
                nearby_count += 1
        
        max_possible = min(len(all_detections) - 1, 10)
        density_score = nearby_count / max(max_possible, 1)
        
        return density_score * self.config['density_weight']
    
    def grade_single_defect(
        self, 
        detection: Dict, 
        all_detections: List[Dict],
        img_shape: Tuple[int, int]
    ) -> DefectSeverity:
        category_id = detection['category']
        category_name = self.class_names[category_id] if category_id < len(self.class_names) else f'Class_{category_id}'
        
        bbox = detection['bbox']
        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height = y2 - y1
        area = width * height
        
        img_area = img_shape[0] * img_shape[1]
        
        factors = {}
        
        category_weight = self._get_category_weight(category_name)
        factors['category'] = category_weight
        
        size_factor, size_label = self._get_size_factor(area, img_area)
        factors['size'] = size_factor
        
        confidence_factor = self._get_confidence_factor(detection['score'])
        factors['confidence'] = confidence_factor
        
        density_factor = self._calculate_neighbor_density(bbox, all_detections, img_shape)
        factors['density'] = density_factor
        
        severity_score = category_weight * size_factor * confidence_factor + density_factor
        
        thresholds = self.config['severity_thresholds']
        if severity_score >= thresholds['critical']:
            severity_level = SeverityLevel.CRITICAL
        elif severity_score >= thresholds['high']:
            severity_level = SeverityLevel.HIGH
        elif severity_score >= thresholds['medium']:
            severity_level = SeverityLevel.MEDIUM
        elif severity_score >= thresholds['low']:
            severity_level = SeverityLevel.LOW
        else:
            severity_level = SeverityLevel.INSIGNIFICANT
        
        return DefectSeverity(
            category=category_id,
            category_name=category_name,
            bbox=bbox,
            score=detection['score'],
            severity_level=severity_level,
            severity_name=SEVERITY_NAMES[severity_level],
            severity_score=severity_score,
            contributing_factors=factors
        )
    
    def grade_all_defects(
        self, 
        detections: List[Dict],
        img_shape: Tuple[int, int]
    ) -> List[DefectSeverity]:
        graded = []
        for det in detections:
            severity = self.grade_single_defect(det, detections, img_shape)
            graded.append(severity)
        return graded
    
    def get_overall_risk(self, graded_defects: List[DefectSeverity]) -> Dict:
        if not graded_defects:
            return {
                'overall_severity': '无缺陷',
                'overall_score': 0.0,
                'defect_count': 0,
                'severity_distribution': {name: 0 for name in SEVERITY_NAMES.values()}
            }
        
        severity_counts = {level: 0 for level in SeverityLevel}
        total_score = 0.0
        
        for defect in graded_defects:
            severity_counts[defect.severity_level] += 1
            total_score += defect.severity_score
        
        avg_score = total_score / len(graded_defects)
        
        if severity_counts[SeverityLevel.CRITICAL] > 0:
            overall = '极严重风险'
        elif severity_counts[SeverityLevel.HIGH] > 0:
            overall = '严重风险'
        elif severity_counts[SeverityLevel.MEDIUM] > 0:
            overall = '中等风险'
        elif severity_counts[SeverityLevel.LOW] > 0:
            overall = '轻微风险'
        else:
            overall = '可忽略风险'
        
        distribution = {}
        for level, count in severity_counts.items():
            distribution[SEVERITY_NAMES[level]] = count
        
        return {
            'overall_severity': overall,
            'overall_score': avg_score,
            'defect_count': len(graded_defects),
            'severity_distribution': distribution
        }


def draw_severity_annotations(
    img: np.ndarray,
    graded_defects: List[DefectSeverity],
    draw_box: bool = True,
    draw_label: bool = True,
    draw_score: bool = True
) -> np.ndarray:
    result = img.copy()
    
    for defect in graded_defects:
        color = SEVERITY_COLORS[defect.severity_level]
        x1, y1, x2, y2 = defect.bbox
        
        if draw_box:
            thickness = max(1, int(defect.severity_level + 1))
            cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)
        
        if draw_label or draw_score:
            label_parts = []
            if draw_label:
                label_parts.append(f"{defect.category_name}")
            if draw_score:
                label_parts.append(f"{defect.severity_name} ({defect.severity_score:.1f})")
            
            label = ' - '.join(label_parts)
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
            
            cv2.rectangle(result, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
            cv2.putText(result, label, (x1, y1 - 5), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
    
    return result
