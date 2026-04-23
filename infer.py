import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
import time

from models.yolov5 import create_yolov5s
from utils.severity_grading import (
    DefectSeverityGrader,
    DefectSeverity,
    SeverityLevel,
    SEVERITY_NAMES,
    SEVERITY_COLORS,
    draw_severity_annotations
)
from utils.density_heatmap import (
    DefectDensityHeatmap,
    DensityResult,
    overlay_heatmap,
    draw_hotspots,
    add_legend_to_image
)
from utils.nms import non_max_suppression_standalone
from utils.region_aware_detector import (
    RegionAwareDetector,
    create_default_region_aware_detector,
    region_aware_detections_to_dict
)
from utils.region_template import (
    PCBRegionType,
    REGION_NAMES,
    REGION_COLORS
)


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def letterbox(img, new_shape=(640, 640), color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True):
    shape = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)
    
    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    if not scaleup:
        r = min(r, 1.0)
    
    ratio = r, r
    new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    if auto:
        dw, dh = np.mod(dw, 32), np.mod(dh, 32)
    elif scaleFill:
        dw, dh = 0.0, 0.0
        new_unpad = (new_shape[1], new_shape[0])
        ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]
    
    dw /= 2
    dh /= 2
    
    if shape[::-1] != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    
    return img, ratio, (dw, dh)


def scale_coords(img1_shape, coords, img0_shape, ratio_pad=None):
    if ratio_pad is None:
        gain = min(img1_shape[0] / img0_shape[0], img1_shape[1] / img0_shape[1])
        pad = (img1_shape[1] - img0_shape[1] * gain) / 2, (img1_shape[0] - img0_shape[0] * gain) / 2
    else:
        gain = ratio_pad[0][0]
        pad = ratio_pad[1]
    
    coords[:, [0, 2]] -= pad[0]
    coords[:, [1, 3]] -= pad[1]
    coords[:, :4] /= gain
    clip_coords(coords, img0_shape)
    return coords


def clip_coords(boxes, shape):
    if isinstance(boxes, torch.Tensor):
        boxes[:, 0].clamp_(0, shape[1])
        boxes[:, 1].clamp_(0, shape[0])
        boxes[:, 2].clamp_(0, shape[1])
        boxes[:, 3].clamp_(0, shape[0])
    else:
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, shape[1])
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, shape[0])


def draw_detections(img, detections, class_names, colors=None):
    if colors is None:
        colors = [(0, 255, 0), (0, 0, 255), (255, 0, 0), (255, 255, 0), (0, 255, 255)]
    
    img_copy = img.copy()
    
    for det in detections:
        x1, y1, x2, y2 = map(int, det['bbox'])
        class_id = det['category']
        score = det['score']
        class_name = class_names[class_id] if class_id < len(class_names) else f'Class_{class_id}'
        
        color = colors[class_id % len(colors)]
        
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), color, 2)
        
        label = f'{class_name}: {score:.2f}'
        label_size, base_line = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        
        cv2.rectangle(img_copy, (x1, y1 - label_size[1] - 10), (x1 + label_size[0], y1), color, -1)
        cv2.putText(img_copy, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
    
    return img_copy


def draw_region_aware_detections(img, detections, show_filtered=True):
    result = img.copy()
    
    for det in detections:
        bbox = det.detection['bbox']
        x1, y1, x2, y2 = bbox
        
        color = REGION_COLORS.get(det.region_type, (128, 128, 128))
        
        if det.is_filtered:
            if not show_filtered:
                continue
            color = (128, 128, 128)
            thickness = 1
        else:
            thickness = 2
        
        cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)
        
        label = f"{det.region_name}: {det.original_score:.2f}"
        if det.is_filtered:
            label += f" (FILTERED, th={det.region_threshold:.2f})"
        
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        label_thickness = 1
        
        (tw, th), _ = cv2.getTextSize(label, font, font_scale, label_thickness)
        
        cv2.rectangle(result, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
        cv2.putText(result, label, (x1, y1 - 5), font, font_scale, (0, 0, 0), label_thickness, cv2.LINE_AA)
    
    return result


def defect_severity_to_dict(severity: DefectSeverity) -> dict:
    return {
        'category': severity.category,
        'category_name': severity.category_name,
        'bbox': severity.bbox,
        'score': severity.score,
        'severity_level': int(severity.severity_level),
        'severity_name': severity.severity_name,
        'severity_score': severity.severity_score,
        'contributing_factors': severity.contributing_factors
    }


def detect_single_image(model, img_path, device, img_size=640, conf_thres=0.25, iou_thres=0.45, class_names=None,
                         severity_grader=None, heatmap_generator=None, heatmap_config=None,
                         region_detector=None, use_region_aware=True):
    img0 = cv2.imread(img_path)
    if img0 is None:
        raise ValueError(f'Could not read image: {img_path}')
    
    aligned_image = img0.copy()
    registration_confidence = 0.0
    
    if use_region_aware and region_detector is not None:
        if region_detector.template_image is not None:
            aligned_image, registration_confidence, _ = region_detector.align_image(img0)
    
    img, ratio, pad = letterbox(aligned_image, img_size, auto=False)
    
    img = img.transpose((2, 0, 1))[::-1]
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(device).float() / 255.0
    img = img.unsqueeze(0)
    
    model.eval()
    with torch.no_grad():
        pred = model(img)
        pred = pred[0]
        pred = non_max_suppression_standalone(pred, conf_thres, iou_thres)
    
    detections = []
    for i, det in enumerate(pred):
        if len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], aligned_image.shape, (ratio, pad)).round()
            
            for *xyxy, conf, cls in reversed(det):
                x1, y1, x2, y2 = xyxy
                detections.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'score': float(conf),
                    'category': int(cls)
                })
    
    result = {
        'image_path': str(img_path),
        'image_name': Path(img_path).name,
        'detections': detections,
        'defect_count': len(detections),
        'registration_confidence': registration_confidence
    }
    
    if detections:
        result['defect_categories'] = list(set(d['category'] for d in detections))
    
    region_aware_result = None
    if use_region_aware and region_detector is not None and detections:
        try:
            region_aware_result = region_detector.process_detections(
                detections,
                img0,
                aligned_image,
                global_threshold=conf_thres
            )
            result['region_aware'] = {
                'kept_detections': region_aware_detections_to_dict(region_aware_result['kept_detections']),
                'filtered_detections': region_aware_detections_to_dict(region_aware_result['filtered_detections']),
                'region_statistics': region_aware_result['region_statistics'],
                'total_kept': region_aware_result['total_kept'],
                'total_filtered': region_aware_result['total_filtered']
            }
            detections = [rd.detection for rd in region_aware_result['kept_detections']]
            result['detections'] = detections
            result['defect_count'] = len(detections)
        except Exception as e:
            print(f'Warning: Region aware processing failed - {e}')
            import traceback
            traceback.print_exc()
    
    graded_defects = None
    overall_risk = None
    if severity_grader and detections:
        try:
            graded_defects = severity_grader.grade_all_defects(detections, aligned_image.shape[:2])
            result['graded_defects'] = [defect_severity_to_dict(d) for d in graded_defects]
            
            overall_risk = severity_grader.get_overall_risk(graded_defects)
            result['overall_risk'] = overall_risk
        except Exception as e:
            print(f'Warning: Severity grading failed - {e}')
    
    density_result = None
    if heatmap_generator and detections:
        try:
            threshold_ratio = heatmap_config.get('threshold_ratio', 0.7) if heatmap_config else 0.7
            density_result = heatmap_generator.generate(detections, aligned_image.shape[:2], threshold_ratio=threshold_ratio)
            
            result['density_info'] = {
                'max_density': density_result.max_density,
                'min_density': density_result.min_density,
                'avg_density': density_result.avg_density,
                'hotspot_count': len(density_result.hotspots),
                'hotspots': density_result.hotspots
            }
        except Exception as e:
            print(f'Warning: Density heatmap generation failed - {e}')
    
    return result, aligned_image, graded_defects, density_result, overall_risk, region_aware_result


def detect_images(model, source, device, img_size=640, conf_thres=0.25, iou_thres=0.45, class_names=None,
                  output_dir=None, severity_grader=None, heatmap_generator=None, heatmap_config=None,
                  region_detector=None, use_region_aware=True,
                  save_severity_images=False, save_heatmap_images=False, add_heatmap_legend=True,
                  save_region_images=False, show_filtered=True):
    source_path = Path(source)
    
    if source_path.is_file():
        images = [source]
    elif source_path.is_dir():
        images = list(source_path.glob('*.jpg')) + list(source_path.glob('*.png')) + list(source_path.glob('*.jpeg'))
    else:
        raise ValueError(f'Source path does not exist: {source}')
    
    if not images:
        print(f'No images found in {source}')
        return []
    
    all_results = []
    
    pbar = tqdm(images, desc='Detecting')
    for img_path in pbar:
        try:
            result, img0, graded_defects, density_result, overall_risk, region_aware_result = detect_single_image(
                model=model,
                img_path=str(img_path),
                device=device,
                img_size=img_size,
                conf_thres=conf_thres,
                iou_thres=iou_thres,
                class_names=class_names,
                severity_grader=severity_grader,
                heatmap_generator=heatmap_generator,
                heatmap_config=heatmap_config,
                region_detector=region_detector,
                use_region_aware=use_region_aware
            )
            
            all_results.append(result)
            
            if output_dir:
                output_path_base = Path(output_dir) / Path(img_path).stem
                
                if result['detections']:
                    standard_output = output_path_base.with_suffix('.jpg')
                    img_with_detections = draw_detections(img0, result['detections'], class_names)
                    cv2.imwrite(str(standard_output), img_with_detections)
                
                if save_region_images and region_aware_result is not None:
                    region_output = output_path_base.parent / f"{output_path_base.stem}_region.jpg"
                    
                    all_region_detections = region_aware_result['kept_detections'] + region_aware_result['filtered_detections']
                    img_with_regions = draw_region_aware_detections(img0, all_region_detections, show_filtered=show_filtered)
                    
                    if region_detector is not None and region_detector.template is not None:
                        img_with_regions = region_detector.visualize_regions(img_with_regions, draw_mask=True, draw_labels=True, alpha=0.2)
                    
                    cv2.imwrite(str(region_output), img_with_regions)
                
                if save_severity_images and graded_defects:
                    severity_output = output_path_base.parent / f"{output_path_base.stem}_severity.jpg"
                    img_with_severity = draw_severity_annotations(img0, graded_defects)
                    cv2.imwrite(str(severity_output), img_with_severity)
                
                if save_heatmap_images and density_result:
                    heatmap_output = output_path_base.parent / f"{output_path_base.stem}_heatmap.jpg"
                    
                    alpha = heatmap_config.get('alpha', 0.6) if heatmap_config else 0.6
                    img_overlayed = overlay_heatmap(img0, density_result.heatmap, alpha=alpha)
                    
                    if heatmap_config and heatmap_config.get('draw_hotspots', True):
                        img_overlayed = draw_hotspots(img_overlayed, density_result.hotspots)
                    
                    if add_heatmap_legend:
                        img_overlayed = add_legend_to_image(img_overlayed, labels=['高', '中', '低'])
                    
                    cv2.imwrite(str(heatmap_output), img_overlayed)
            
            postfix = {'defects': result['defect_count']}
            if overall_risk:
                postfix['risk'] = overall_risk['overall_severity']
            if region_aware_result:
                postfix['kept'] = region_aware_result['total_kept']
                postfix['filtered'] = region_aware_result['total_filtered']
            pbar.set_postfix(postfix)
        
        except Exception as e:
            print(f'Error processing {img_path}: {e}')
            import traceback
            traceback.print_exc()
            continue
    
    return all_results


def save_results_json(results, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f'Results saved to {output_path}')


def print_summary(results, class_names, include_severity=True, include_region=True):
    total_images = len(results)
    total_defects = sum(r['defect_count'] for r in results)
    defective_images = sum(1 for r in results if r['defect_count'] > 0)
    
    print('\n' + '=' * 70)
    print('检测结果摘要')
    print('=' * 70)
    print(f'总检测图片数: {total_images}')
    print(f'有缺陷图片数: {defective_images}')
    print(f'无缺陷图片数: {total_images - defective_images}')
    print(f'检测到的总缺陷数: {total_defects}')
    
    category_counts = {}
    for result in results:
        for det in result['detections']:
            cat = det['category']
            category_counts[cat] = category_counts.get(cat, 0) + 1
    
    print('\n各缺陷类型统计:')
    for cat, count in sorted(category_counts.items()):
        cat_name = class_names[cat] if cat < len(class_names) else f'Class_{cat}'
        print(f'  {cat_name}: {count}个')
    
    if include_region:
        total_kept = sum(r.get('region_aware', {}).get('total_kept', 0) for r in results if 'region_aware' in r)
        total_filtered = sum(r.get('region_aware', {}).get('total_filtered', 0) for r in results if 'region_aware' in r)
        
        if total_kept + total_filtered > 0:
            print(f'\n区域感知过滤统计:')
            print(f'  保留的缺陷数: {total_kept}')
            print(f'  过滤的缺陷数: {total_filtered}')
            
            region_stats = {}
            for result in results:
                if 'region_aware' in result:
                    stats = result['region_aware'].get('region_statistics', {})
                    for region_name, data in stats.items():
                        if region_name not in region_stats:
                            region_stats[region_name] = {'count': 0, 'total_score': 0.0}
                        region_stats[region_name]['count'] += data.get('count', 0)
                        region_stats[region_name]['total_score'] += data.get('avg_score', 0) * data.get('count', 0)
            
            if region_stats:
                print('\n各区域检测统计:')
                for region_name, data in sorted(region_stats.items()):
                    if data['count'] > 0:
                        avg_score = data['total_score'] / data['count']
                        print(f'  {region_name}: {data["count"]}个, 平均置信度: {avg_score:.3f}')
    
    if include_severity:
        severity_distribution = {name: 0 for name in SEVERITY_NAMES.values()}
        risk_distribution = {}
        
        for result in results:
            if 'overall_risk' in result:
                risk = result['overall_risk']['overall_severity']
                risk_distribution[risk] = risk_distribution.get(risk, 0) + 1
                
                dist = result['overall_risk'].get('severity_distribution', {})
                for name, count in dist.items():
                    severity_distribution[name] = severity_distribution.get(name, 0) + count
        
        print('\n风险等级分布:')
        for risk, count in sorted(risk_distribution.items(), key=lambda x: x[1], reverse=True):
            print(f'  {risk}: {count}张图片')
        
        if total_defects > 0:
            print('\n缺陷严重程度分布:')
            for name, count in severity_distribution.items():
                if count > 0:
                    print(f'  {name}: {count}个')
    
    if total_images > 0:
        defect_rate = defective_images / total_images * 100
        print(f'\n缺陷图片率: {defect_rate:.2f}%')
    
    print('=' * 70)


def main():
    parser = argparse.ArgumentParser(description='PCB Defect Detection Inference')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to config file')
    parser.add_argument('--weights', type=str, required=True, help='Path to model weights')
    parser.add_argument('--source', type=str, required=True, help='Source image or directory')
    parser.add_argument('--img_size', type=int, default=640, help='Image size')
    parser.add_argument('--conf_thres', type=float, default=0.25, help='Confidence threshold')
    parser.add_argument('--iou_thres', type=float, default=0.45, help='IOU threshold for NMS')
    parser.add_argument('--device', type=str, default='', help='CUDA device, e.g. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--output_dir', type=str, default='./runs/detect', help='Output directory')
    parser.add_argument('--save_json', action='store_true', help='Save results as JSON')
    parser.add_argument('--save_images', action='store_true', help='Save images with detections')
    
    parser.add_argument('--no_severity', action='store_true', help='Disable severity grading')
    parser.add_argument('--severity_output', action='store_true', help='Save severity annotated images')
    
    parser.add_argument('--no_heatmap', action='store_true', help='Disable density heatmap')
    parser.add_argument('--heatmap_output', action='store_true', help='Save heatmap images')
    parser.add_argument('--grid_size', type=int, default=None, help='Heatmap grid size')
    parser.add_argument('--heatmap_alpha', type=float, default=None, help='Heatmap overlay alpha')
    parser.add_argument('--no_legend', action='store_true', help='Do not add legend to heatmap')
    
    parser.add_argument('--no_region_aware', action='store_true', help='Disable region aware detection')
    parser.add_argument('--region_output', action='store_true', help='Save region aware detection images')
    parser.add_argument('--template_file', type=str, default='', help='Path to PCB template JSON file')
    parser.add_argument('--template_image', type=str, default='', help='Path to PCB template image')
    parser.add_argument('--no_registration', action='store_true', help='Disable image registration')
    parser.add_argument('--show_filtered', action='store_true', help='Show filtered detections in output')
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    class_names = config['names']
    
    if args.device:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print('Loading model...')
    model = create_yolov5s(ch=3, nc=config['nc'])
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device)
    model.eval()
    
    print(f'Class names: {class_names}')
    
    severity_grader = None
    if not args.no_severity:
        severity_config = config.get('severity_grading', {})
        if severity_config.get('enabled', True):
            print('Initializing severity grading...')
            severity_grader = DefectSeverityGrader(class_names, severity_config)
            print('  Severity grading enabled')
        else:
            print('  Severity grading disabled in config')
    
    heatmap_generator = None
    heatmap_config = None
    if not args.no_heatmap:
        heatmap_config = config.get('density_heatmap', {})
        if heatmap_config.get('enabled', True):
            print('Initializing density heatmap generator...')
            grid_size = args.grid_size if args.grid_size is not None else heatmap_config.get('grid_size', 20)
            sigma = heatmap_config.get('sigma', 50.0)
            alpha = args.heatmap_alpha if args.heatmap_alpha is not None else heatmap_config.get('alpha', 0.6)
            
            heatmap_generator = DefectDensityHeatmap(grid_size=grid_size, sigma=sigma, alpha=alpha)
            print(f'  Heatmap enabled (grid_size={grid_size}, alpha={alpha})')
        else:
            print('  Heatmap disabled in config')
    
    region_detector = None
    use_region_aware = not args.no_region_aware
    if use_region_aware:
        region_config = config.get('region_aware_detection', {})
        if region_config.get('enabled', True):
            print('Initializing region aware detection...')
            
            use_registration = not args.no_registration and region_config.get('use_registration', True)
            registration_method = region_config.get('registration_method', 'homography')
            default_threshold = region_config.get('default_region_threshold', 0.25)
            
            region_thresholds = region_config.get('region_thresholds', {
                'power': 0.5, 'signal': 0.3, 'pad': 0.4, 'silkscreen': 0.25
            })
            
            template_file = args.template_file if args.template_file else region_config.get('template_file', '')
            template_image_file = args.template_image if args.template_image else region_config.get('template_image', '')
            
            use_default_regions = region_config.get('use_default_regions', True)
            
            template_image = None
            if template_image_file and os.path.exists(template_image_file):
                template_image = cv2.imread(template_image_file)
                print(f'  Loaded template image: {template_image_file}')
            
            if template_file and os.path.exists(template_file):
                from utils.region_template import load_template
                template = load_template(template_file)
                print(f'  Loaded template: {template_file}')
                region_detector = RegionAwareDetector(
                    template=template,
                    template_image=template_image,
                    use_registration=use_registration,
                    registration_method=registration_method,
                    default_confidence_threshold=default_threshold
                )
            elif use_default_regions:
                print('  Using default regions (power, signal, pad, silkscreen)')
                img_size = (args.img_size, args.img_size)
                region_detector = create_default_region_aware_detector(
                    image_size=img_size,
                    power_threshold=region_thresholds.get('power', 0.5),
                    signal_threshold=region_thresholds.get('signal', 0.3),
                    pad_threshold=region_thresholds.get('pad', 0.4),
                    silkscreen_threshold=region_thresholds.get('silkscreen', 0.25)
                )
            else:
                print('  Warning: No template specified, region aware detection disabled')
                use_region_aware = False
            
            if region_detector is not None:
                print(f'  Region aware detection enabled (registration={use_registration})')
        else:
            print('  Region aware detection disabled in config')
            use_region_aware = False
    
    output_img_dir = None
    if args.save_images or args.severity_output or args.heatmap_output or args.region_output:
        output_img_dir = output_dir / 'images'
        output_img_dir.mkdir(parents=True, exist_ok=True)
    
    print('\nStarting detection...')
    results = detect_images(
        model=model,
        source=args.source,
        device=device,
        img_size=args.img_size,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        class_names=class_names,
        output_dir=output_img_dir,
        severity_grader=severity_grader,
        heatmap_generator=heatmap_generator,
        heatmap_config=heatmap_config,
        region_detector=region_detector,
        use_region_aware=use_region_aware,
        save_severity_images=args.severity_output,
        save_heatmap_images=args.heatmap_output,
        add_heatmap_legend=not args.no_legend,
        save_region_images=args.region_output,
        show_filtered=args.show_filtered
    )
    
    if args.save_json:
        json_path = output_dir / 'results.json'
        save_results_json(results, json_path)
    
    print_summary(
        results, 
        class_names, 
        include_severity=(severity_grader is not None),
        include_region=use_region_aware
    )
    
    print('\n检测完成！')
    if args.save_images or args.severity_output or args.heatmap_output or args.region_output:
        print(f'输出目录: {output_img_dir}')
    if args.save_json:
        print(f'JSON结果: {json_path}')


if __name__ == '__main__':
    main()
