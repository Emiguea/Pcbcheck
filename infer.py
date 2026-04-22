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


def non_max_suppression(prediction, conf_thres=0.25, iou_thres=0.45, classes=None, agnostic=False, multi_label=False,
                        labels=(), max_det=300):
    nc = prediction.shape[2] - 5
    xc = prediction[..., 4] > conf_thres
    
    min_wh, max_wh = 2, 4096
    max_nms = 30000
    time_limit = 10.0
    redundant = True
    multi_label &= nc > 1
    
    t = time.time()
    output = [torch.zeros((0, 6), device=prediction.device)] * prediction.shape[0]
    for xi, x in enumerate(prediction):
        x = x[xc[xi]]
        
        if labels and len(labels[xi]):
            l = labels[xi]
            v = torch.zeros((len(l), nc + 5), device=x.device)
            v[:, :4] = l[:, 1:5]
            v[:, 4] = 1.0
            v[range(len(l)), l[:, 0].long() + 5] = 1.0
            x = torch.cat((x, v), 0)
        
        if not x.shape[0]:
            continue
        
        x[:, 5:] *= x[:, 4:5]
        
        box = xywh2xyxy(x[:, :4])
        
        if multi_label:
            i, j = (x[:, 5:] > conf_thres).nonzero(as_tuple=False).T
            x = torch.cat((box[i], x[i, j + 5, None], j[:, None].float()), 1)
        else:
            conf, j = x[:, 5:].max(1, keepdim=True)
            x = torch.cat((box, conf, j.float()), 1)[conf.view(-1) > conf_thres]
        
        if classes is not None:
            x = x[(x[:, 5:6] == torch.tensor(classes, device=x.device)).any(1)]
        
        n = x.shape[0]
        if not n:
            continue
        elif n > max_nms:
            x = x[x[:, 4].argsort(descending=True)[:max_nms]]
        
        c = x[:, 5:6] * (0 if agnostic else max_wh)
        boxes, scores = x[:, :4] + c, x[:, 4]
        
        i = torch.ops.torchvision.nms(boxes, scores, iou_thres)
        if i.shape[0] > max_det:
            i = i[:max_det]
        
        output[xi] = x[i]
        
        if (time.time() - t) > time_limit:
            print(f'WARNING: NMS time limit {time_limit}s exceeded')
            break
    
    return output


def xywh2xyxy(x):
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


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


def defect_severity_to_dict(severity: DefectSeverity) -> Dict:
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
                         severity_grader=None, heatmap_generator=None, heatmap_config=None):
    img0 = cv2.imread(img_path)
    if img0 is None:
        raise ValueError(f'Could not read image: {img_path}')
    
    img, ratio, pad = letterbox(img0, img_size, auto=False)
    
    img = img.transpose((2, 0, 1))[::-1]
    img = np.ascontiguousarray(img)
    img = torch.from_numpy(img).to(device).float() / 255.0
    img = img.unsqueeze(0)
    
    model.eval()
    with torch.no_grad():
        pred = model(img)
        pred = pred[0]
        pred = non_max_suppression(pred, conf_thres, iou_thres)
    
    detections = []
    for i, det in enumerate(pred):
        if len(det):
            det[:, :4] = scale_coords(img.shape[2:], det[:, :4], img0.shape, (ratio, pad)).round()
            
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
        'defect_count': len(detections)
    }
    
    if detections:
        result['defect_categories'] = list(set(d['category'] for d in detections))
    
    graded_defects = None
    overall_risk = None
    if severity_grader and detections:
        try:
            graded_defects = severity_grader.grade_all_defects(detections, img0.shape[:2])
            result['graded_defects'] = [defect_severity_to_dict(d) for d in graded_defects]
            
            overall_risk = severity_grader.get_overall_risk(graded_defects)
            result['overall_risk'] = overall_risk
        except Exception as e:
            print(f'Warning: Severity grading failed - {e}')
    
    density_result = None
    if heatmap_generator and detections:
        try:
            threshold_ratio = heatmap_config.get('threshold_ratio', 0.7) if heatmap_config else 0.7
            density_result = heatmap_generator.generate(detections, img0.shape[:2], threshold_ratio=threshold_ratio)
            
            result['density_info'] = {
                'max_density': density_result.max_density,
                'min_density': density_result.min_density,
                'avg_density': density_result.avg_density,
                'hotspot_count': len(density_result.hotspots),
                'hotspots': density_result.hotspots
            }
        except Exception as e:
            print(f'Warning: Density heatmap generation failed - {e}')
    
    return result, img0, graded_defects, density_result, overall_risk


def detect_images(model, source, device, img_size=640, conf_thres=0.25, iou_thres=0.45, class_names=None,
                  output_dir=None, severity_grader=None, heatmap_generator=None, heatmap_config=None,
                  save_severity_images=False, save_heatmap_images=False, add_heatmap_legend=True):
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
            result, img0, graded_defects, density_result, overall_risk = detect_single_image(
                model=model,
                img_path=str(img_path),
                device=device,
                img_size=img_size,
                conf_thres=conf_thres,
                iou_thres=iou_thres,
                class_names=class_names,
                severity_grader=severity_grader,
                heatmap_generator=heatmap_generator,
                heatmap_config=heatmap_config
            )
            
            all_results.append(result)
            
            if output_dir:
                output_path_base = Path(output_dir) / Path(img_path).stem
                
                if result['detections']:
                    standard_output = output_path_base.with_suffix('.jpg')
                    img_with_detections = draw_detections(img0, result['detections'], class_names)
                    cv2.imwrite(str(standard_output), img_with_detections)
                
                if save_severity_images and graded_defects:
                    severity_output = output_path_base.parent / f"{output_path_base.stem}_severity.jpg"
                    img_with_severity = draw_severity_annotations(img0, graded_defects)
                    cv2.imwrite(str(severity_output), img_with_severity)
                
                if save_heatmap_images and density_result:
                    heatmap_output = output_path_base.parent / f"{output_path_base.stem}_heatmap.jpg"
                    
                    img_overlayed = overlay_heatmap(img0, density_result.heatmap, alpha=heatmap_config.get('alpha', 0.6) if heatmap_config else 0.6)
                    
                    if heatmap_config and heatmap_config.get('draw_hotspots', True):
                        img_overlayed = draw_hotspots(img_overlayed, density_result.hotspots)
                    
                    if add_heatmap_legend:
                        img_overlayed = add_legend_to_image(img_overlayed, labels=['高', '中', '低'])
                    
                    cv2.imwrite(str(heatmap_output), img_overlayed)
            
            postfix = {'defects': result['defect_count']}
            if overall_risk:
                postfix['risk'] = overall_risk['overall_severity']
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


def print_summary(results, class_names, include_severity=True):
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
    
    output_img_dir = None
    if args.save_images or args.severity_output or args.heatmap_output:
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
        output_dir=output_img_dir if args.save_images else None,
        severity_grader=severity_grader,
        heatmap_generator=heatmap_generator,
        heatmap_config=heatmap_config,
        save_severity_images=args.severity_output,
        save_heatmap_images=args.heatmap_output,
        add_heatmap_legend=not args.no_legend
    )
    
    if args.save_json:
        json_path = output_dir / 'results.json'
        save_results_json(results, json_path)
    
    print_summary(results, class_names, include_severity=(severity_grader is not None))
    
    print('\n检测完成！')
    if args.save_images or args.severity_output or args.heatmap_output:
        print(f'输出目录: {output_img_dir}')
    if args.save_json:
        print(f'JSON结果: {json_path}')


if __name__ == '__main__':
    main()
