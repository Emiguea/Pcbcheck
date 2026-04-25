import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from pathlib import Path
import json

from utils.region_template import (
    PCBRegion,
    PCBTemplate,
    PCBRegionType,
    REGION_NAMES,
    REGION_COLORS,
    create_default_regions,
    create_region_masks,
    get_region_for_point,
    get_all_regions_for_point,
    draw_regions_on_image,
    load_template,
    save_template
)
from utils.image_registration import (
    ImageRegistrator,
    RegistrationResult,
    align_by_template
)


def bbox_overlap_with_mask(
    bbox: List[int],
    mask: np.ndarray
) -> Tuple[float, int]:
    x1, y1, x2, y2 = bbox
    
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(mask.shape[1] - 1, x2)
    y2 = min(mask.shape[0] - 1, y2)
    
    if x1 >= x2 or y1 >= y2:
        return 0.0, 0
    
    bbox_mask = mask[y1:y2+1, x1:x2+1]
    area_in_region = int(np.sum(bbox_mask > 0))
    bbox_area = (x2 - x1 + 1) * (y2 - y1 + 1)
    
    overlap_ratio = area_in_region / bbox_area if bbox_area > 0 else 0.0
    
    return overlap_ratio, area_in_region


def find_best_region_for_bbox(
    bbox: List[int],
    template: PCBTemplate,
    with_masks: bool = True,
    min_overlap_ratio: float = 0.1,
    use_priority: bool = True
) -> Tuple[PCBRegionType, PCBRegion, float]:
    best_region = None
    best_overlap = 0.0
    
    regions_to_check = template.regions
    if use_priority:
        regions_to_check = sorted(template.regions, key=lambda r: r.priority, reverse=True)
    
    for region in regions_to_check:
        if region.mask is not None and with_masks:
            overlap_ratio, area_in_region = bbox_overlap_with_mask(bbox, region.mask)
            
            if overlap_ratio > min_overlap_ratio:
                if use_priority:
                    return region.region_type, region, overlap_ratio
                
                if overlap_ratio > best_overlap:
                    best_overlap = overlap_ratio
                    best_region = region
        else:
            cx = (bbox[0] + bbox[2]) // 2
            cy = (bbox[1] + bbox[3]) // 2
            points = region.points
            if len(points) >= 3:
                from utils.region_template import point_in_polygon
                if point_in_polygon((cx, cy), points):
                    if use_priority:
                        return region.region_type, region, 1.0
                    
                    if best_region is None:
                        best_overlap = 1.0
                        best_region = region
    
    if best_region is not None:
        return best_region.region_type, best_region, best_overlap
    
    return PCBRegionType.UNKNOWN, PCBRegion(
        region_type=PCBRegionType.UNKNOWN,
        region_name=REGION_NAMES[PCBRegionType.UNKNOWN],
        points=[],
        confidence_threshold=0.5,
        severity_weight=1.0,
        priority=0
    ), 0.0


@dataclass
class RegionAwareDetection:
    detection: Dict
    region_type: PCBRegionType
    region_name: str
    adjusted_confidence: float
    region_threshold: float
    is_filtered: bool
    original_score: float
    overlap_ratio: float = 0.0
    all_matched_regions: List[Tuple[PCBRegionType, str]] = None


class RegionAwareDetector:
    def __init__(
        self,
        template: Optional[PCBTemplate] = None,
        template_image: Optional[np.ndarray] = None,
        use_registration: bool = True,
        registration_method: str = 'homography',
        default_confidence_threshold: float = 0.25
    ):
        self.template = template
        self.template_image = template_image
        self.use_registration = use_registration
        self.registration_method = registration_method
        self.default_confidence_threshold = default_confidence_threshold
        
        self.registrator = None
        self.region_masks_initialized = False
        
        if self.use_registration and self.template_image is not None:
            self._init_registrator()
        
        if self.template is not None:
            self._init_region_masks()
    
    def _init_registrator(self):
        self.registrator = ImageRegistrator(
            feature_detector='ORB',
            max_features=5000,
            match_threshold=0.75,
            ransac_threshold=5.0,
            min_match_count=10
        )
        if self.template_image is not None:
            self.registrator.set_template(self.template_image)
    
    def _init_region_masks(self):
        if self.template is not None and self.template_image is not None:
            create_region_masks(self.template, self.template_image.shape[:2])
            self.region_masks_initialized = True
    
    def set_template(
        self,
        template: PCBTemplate,
        template_image: Optional[np.ndarray] = None
    ):
        self.template = template
        if template_image is not None:
            self.template_image = template_image
        
        if self.use_registration and self.template_image is not None:
            if self.registrator is None:
                self._init_registrator()
            else:
                self.registrator.set_template(self.template_image)
        
        if self.template is not None and self.template_image is not None:
            self._init_region_masks()
    
    def load_template_from_file(
        self,
        template_file: str,
        template_image_file: Optional[str] = None
    ):
        self.template = load_template(template_file)
        
        if template_image_file is not None:
            self.template_image = cv2.imread(template_image_file)
            if self.template_image is None:
                raise ValueError(f'Could not read template image: {template_image_file}')
        
        if self.use_registration and self.template_image is not None:
            self._init_registrator()
        
        if self.template is not None and self.template_image is not None:
            self._init_region_masks()
        
        return self.template
    
    def align_image(
        self,
        image: np.ndarray,
        fallback_to_resize: bool = True
    ) -> Tuple[np.ndarray, float, Optional[RegistrationResult]]:
        if self.template_image is None:
            return image.copy(), 0.0, None
        
        if not self.use_registration or self.registrator is None:
            h, w = self.template_image.shape[:2]
            aligned = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
            return aligned, 1.0, None
        
        result = self.registrator.align_image(image, self.template_image, method=self.registration_method)
        
        if result.success:
            return result.aligned_image, result.confidence, result
        else:
            if fallback_to_resize:
                h, w = self.template_image.shape[:2]
                aligned = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
                return aligned, 0.0, result
            else:
                return image.copy(), 0.0, result
    
    def get_region_for_detection(
        self,
        detection: Dict,
        image_shape: Tuple[int, int],
        use_bbox_overlap: bool = True,
        min_overlap_ratio: float = 0.1,
        use_priority: bool = True,
        return_all_matched: bool = False
    ):
        bbox = detection['bbox']
        x1, y1, x2, y2 = bbox
        
        if self.template is None:
            unknown_region = PCBRegion(
                region_type=PCBRegionType.UNKNOWN,
                region_name=REGION_NAMES[PCBRegionType.UNKNOWN],
                points=[],
                confidence_threshold=self.default_confidence_threshold,
                severity_weight=1.0,
                priority=0
            )
            if return_all_matched:
                return PCBRegionType.UNKNOWN, unknown_region, 0.0, []
            return PCBRegionType.UNKNOWN, unknown_region
        
        all_matched = []
        
        if use_bbox_overlap and self.region_masks_initialized:
            region_type, region, overlap_ratio = find_best_region_for_bbox(
                bbox,
                self.template,
                with_masks=True,
                min_overlap_ratio=min_overlap_ratio,
                use_priority=use_priority
            )
            
            if return_all_matched:
                matched = get_all_regions_for_point(
                    ((x1 + x2) // 2, (y1 + y2) // 2),
                    self.template,
                    with_masks=True
                )
                all_matched = [(rt, r.region_name) for rt, r in matched]
        else:
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            
            region_type, region = get_region_for_point(
                (cx, cy),
                self.template,
                with_masks=self.region_masks_initialized,
                use_priority=use_priority
            )
            overlap_ratio = 1.0
            
            if return_all_matched:
                matched = get_all_regions_for_point(
                    (cx, cy),
                    self.template,
                    with_masks=self.region_masks_initialized
                )
                all_matched = [(rt, r.region_name) for rt, r in matched]
        
        if return_all_matched:
            return region_type, region, overlap_ratio, all_matched
        
        return region_type, region
    
    def adjust_detection_by_region(
        self,
        detection: Dict,
        image_shape: Tuple[int, int],
        global_threshold: Optional[float] = None,
        use_bbox_overlap: bool = True,
        min_overlap_ratio: float = 0.1,
        use_priority: bool = True
    ) -> RegionAwareDetection:
        result = self.get_region_for_detection(
            detection,
            image_shape,
            use_bbox_overlap=use_bbox_overlap,
            min_overlap_ratio=min_overlap_ratio,
            use_priority=use_priority,
            return_all_matched=True
        )
        region_type, region, overlap_ratio, all_matched = result
        
        original_score = detection['score']
        region_threshold = region.confidence_threshold
        
        if global_threshold is not None:
            region_threshold = min(region_threshold, global_threshold)
        
        is_filtered = original_score < region_threshold
        
        return RegionAwareDetection(
            detection=detection,
            region_type=region_type,
            region_name=region.region_name,
            adjusted_confidence=original_score,
            region_threshold=region_threshold,
            is_filtered=is_filtered,
            original_score=original_score,
            overlap_ratio=overlap_ratio,
            all_matched_regions=all_matched
        )
    
    def filter_detections_by_region(
        self,
        detections: List[Dict],
        image_shape: Tuple[int, int],
        global_threshold: Optional[float] = None,
        return_filtered: bool = False
    ) -> Tuple[List[RegionAwareDetection], List[RegionAwareDetection]]:
        kept = []
        filtered = []
        
        for det in detections:
            region_aware = self.adjust_detection_by_region(det, image_shape, global_threshold)
            
            if region_aware.is_filtered:
                filtered.append(region_aware)
            else:
                kept.append(region_aware)
        
        if return_filtered:
            return kept, filtered
        return kept, []
    
    def process_detections(
        self,
        detections: List[Dict],
        original_image: np.ndarray,
        aligned_image: Optional[np.ndarray] = None,
        global_threshold: Optional[float] = None
    ) -> Dict:
        if aligned_image is None:
            if self.template_image is not None:
                aligned_image, reg_confidence, reg_result = self.align_image(original_image)
            else:
                aligned_image = original_image.copy()
                reg_confidence = 0.0
                reg_result = None
        else:
            reg_confidence = 1.0
            reg_result = None
        
        image_shape = aligned_image.shape[:2]
        
        kept, filtered = self.filter_detections_by_region(
            detections,
            image_shape,
            global_threshold,
            return_filtered=True
        )
        
        region_stats = self._calculate_region_stats(kept + filtered)
        
        return {
            'aligned_image': aligned_image,
            'registration_confidence': reg_confidence,
            'registration_result': reg_result,
            'kept_detections': kept,
            'filtered_detections': filtered,
            'region_statistics': region_stats,
            'total_kept': len(kept),
            'total_filtered': len(filtered)
        }
    
    def _calculate_region_stats(
        self,
        detections: List[RegionAwareDetection]
    ) -> Dict:
        stats = {name: {'count': 0, 'avg_score': 0.0, 'scores': []} for name in REGION_NAMES.values()}
        
        for det in detections:
            region_name = det.region_name
            stats[region_name]['count'] += 1
            stats[region_name]['scores'].append(det.original_score)
        
        for name in stats:
            if stats[name]['count'] > 0:
                stats[name]['avg_score'] = sum(stats[name]['scores']) / stats[name]['count']
            del stats[name]['scores']
        
        return stats
    
    def visualize_regions(
        self,
        image: np.ndarray,
        draw_mask: bool = True,
        draw_labels: bool = True,
        alpha: float = 0.3
    ) -> np.ndarray:
        if self.template is None:
            return image.copy()
        
        return draw_regions_on_image(image, self.template.regions, draw_mask, draw_labels, alpha)
    
    def visualize_detections(
        self,
        image: np.ndarray,
        detections: List[RegionAwareDetection],
        show_filtered: bool = False,
        draw_regions: bool = True
    ) -> np.ndarray:
        result = image.copy()
        
        if draw_regions and self.template is not None:
            result = self.visualize_regions(result, draw_mask=False, draw_labels=True, alpha=0.2)
        
        for det in detections:
            if det.is_filtered and not show_filtered:
                continue
            
            bbox = det.detection['bbox']
            x1, y1, x2, y2 = bbox
            
            color = REGION_COLORS[det.region_type]
            
            if det.is_filtered:
                color = (128, 128, 128)
            
            cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
            
            label = f"{det.region_name}: {det.original_score:.2f}"
            if det.is_filtered:
                label += f" (FILTERED, th={det.region_threshold:.2f})"
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
            
            cv2.rectangle(result, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
            cv2.putText(result, label, (x1, y1 - 5), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)
        
        return result


def create_default_region_aware_detector(
    image_size: Tuple[int, int] = (640, 640),
    power_threshold: float = 0.5,
    signal_threshold: float = 0.3,
    pad_threshold: float = 0.4,
    silkscreen_threshold: float = 0.25
) -> RegionAwareDetector:
    regions = create_default_regions(
        image_size,
        power_threshold,
        signal_threshold,
        pad_threshold,
        silkscreen_threshold
    )
    
    template = PCBTemplate(
        name='Default_PCB_Template',
        description='Auto-generated default PCB template with 4 regions',
        image_size=image_size,
        regions=regions
    )
    
    return RegionAwareDetector(
        template=template,
        use_registration=False
    )


def region_aware_detections_to_dict(
    detections: List[RegionAwareDetection]
) -> List[Dict]:
    result = []
    for det in detections:
        det_dict = {
            'detection': det.detection,
            'region_type': int(det.region_type),
            'region_name': det.region_name,
            'adjusted_confidence': det.adjusted_confidence,
            'region_threshold': det.region_threshold,
            'is_filtered': det.is_filtered,
            'original_score': det.original_score,
            'overlap_ratio': det.overlap_ratio
        }
        
        if det.all_matched_regions is not None:
            det_dict['all_matched_regions'] = [
                {'region_type': int(rt), 'region_name': rn}
                for rt, rn in det.all_matched_regions
            ]
        
        result.append(det_dict)
    return result
