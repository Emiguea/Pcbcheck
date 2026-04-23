import numpy as np
import torch


def nms_cpu(boxes, scores, iou_thres):
    if boxes.shape[0] == 0:
        return np.array([], dtype=np.int64)
    
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        
        inds = np.where(ovr <= iou_thres)[0]
        order = order[inds + 1]
    
    return np.array(keep, dtype=np.int64)


def nms_torch(boxes, scores, iou_thres):
    if boxes.shape[0] == 0:
        return torch.empty(0, dtype=torch.long, device=boxes.device)
    
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort(descending=True)
    
    keep = []
    while order.numel() > 0:
        i = order[0]
        keep.append(i.item())
        
        if order.numel() == 1:
            break
        
        xx1 = torch.max(x1[i], x1[order[1:]])
        yy1 = torch.max(y1[i], y1[order[1:]])
        xx2 = torch.min(x2[i], x2[order[1:]])
        yy2 = torch.min(y2[i], y2[order[1:]])
        
        w = torch.clamp(xx2 - xx1 + 1, min=0)
        h = torch.clamp(yy2 - yy1 + 1, min=0)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        
        inds = (ovr <= iou_thres).nonzero().squeeze(1)
        order = order[inds + 1]
    
    return torch.tensor(keep, dtype=torch.long, device=boxes.device)


def nms_fast(boxes, scores, iou_thres):
    if isinstance(boxes, torch.Tensor):
        device = boxes.device
        boxes_np = boxes.cpu().numpy()
        scores_np = scores.cpu().numpy()
        keep_np = nms_cpu(boxes_np, scores_np, iou_thres)
        return torch.tensor(keep_np, dtype=torch.long, device=device)
    else:
        return nms_cpu(boxes, scores, iou_thres)


def non_max_suppression_standalone(
    prediction,
    conf_thres=0.25,
    iou_thres=0.45,
    classes=None,
    agnostic=False,
    multi_label=False,
    labels=(),
    max_det=300
):
    device = prediction.device
    nc = prediction.shape[2] - 5
    xc = prediction[..., 4] > conf_thres
    
    min_wh, max_wh = 2, 4096
    max_nms = 30000
    multi_label &= nc > 1
    
    output = [torch.zeros((0, 6), device=device)] * prediction.shape[0]
    
    for xi, x in enumerate(prediction):
        x = x[xc[xi]]
        
        if labels and len(labels[xi]):
            l = labels[xi]
            v = torch.zeros((len(l), nc + 5), device=device)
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
            x = x[(x[:, 5:6] == torch.tensor(classes, device=device)).any(1)]
        
        n = x.shape[0]
        if not n:
            continue
        elif n > max_nms:
            x = x[x[:, 4].argsort(descending=True)[:max_nms]]
        
        c = x[:, 5:6] * (0 if agnostic else max_wh)
        boxes, scores = x[:, :4] + c, x[:, 4]
        
        i = nms_fast(boxes, scores, iou_thres)
        if len(i) > max_det:
            i = i[:max_det]
        
        output[xi] = x[i]
    
    return output


def xywh2xyxy(x):
    y = x.clone() if isinstance(x, torch.Tensor) else np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y
