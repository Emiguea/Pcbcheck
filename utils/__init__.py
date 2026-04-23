from .kmeans_anchors import generate_anchors, kmeans, avg_iou
from .severity_grading import (
    DefectSeverityGrader,
    DefectSeverity,
    SeverityLevel,
    SEVERITY_NAMES,
    SEVERITY_COLORS,
    draw_severity_annotations
)
from .density_heatmap import (
    DefectDensityHeatmap,
    DensityResult,
    overlay_heatmap,
    draw_hotspots,
    create_density_legend,
    add_legend_to_image
)
from .nms import (
    nms_cpu,
    nms_torch,
    nms_fast,
    non_max_suppression_standalone,
    xywh2xyxy as nms_xywh2xyxy
)
from .region_template import (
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
    save_template,
    point_in_polygon
)
from .image_registration import (
    ImageRegistrator,
    RegistrationResult,
    align_by_template,
    simple_align_by_resize
)
from .region_aware_detector import (
    RegionAwareDetection,
    RegionAwareDetector,
    create_default_region_aware_detector,
    region_aware_detections_to_dict,
    bbox_overlap_with_mask,
    find_best_region_for_bbox
)

__all__ = [
    'generate_anchors', 'kmeans', 'avg_iou',
    'DefectSeverityGrader', 'DefectSeverity', 'SeverityLevel',
    'SEVERITY_NAMES', 'SEVERITY_COLORS', 'draw_severity_annotations',
    'DefectDensityHeatmap', 'DensityResult',
    'overlay_heatmap', 'draw_hotspots', 'create_density_legend', 'add_legend_to_image',
    'nms_cpu', 'nms_torch', 'nms_fast', 'non_max_suppression_standalone', 'nms_xywh2xyxy',
    'PCBRegion', 'PCBTemplate', 'PCBRegionType',
    'REGION_NAMES', 'REGION_COLORS',
    'create_default_regions', 'create_region_masks', 'get_region_for_point',
    'get_all_regions_for_point', 'point_in_polygon',
    'draw_regions_on_image', 'load_template', 'save_template',
    'ImageRegistrator', 'RegistrationResult', 'align_by_template', 'simple_align_by_resize',
    'RegionAwareDetection', 'RegionAwareDetector',
    'create_default_region_aware_detector', 'region_aware_detections_to_dict',
    'bbox_overlap_with_mask', 'find_best_region_for_bbox'
]
