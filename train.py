import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm
import numpy as np
import time

from data.dataset import PCBDefectDataset, collate_fn
from models.yolov5 import create_yolov5s
from models.loss import ComputeLoss
from utils.kmeans_anchors import generate_anchors
from utils.nms import non_max_suppression_standalone


def load_config(config_path):
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def train_one_epoch(model, optimizer, dataloader, compute_loss, device, epoch, epochs):
    model.train()
    total_loss = 0
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f'Epoch {epoch + 1}/{epochs}')
    
    for i, (imgs, targets, paths, _) in pbar:
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device)
        
        optimizer.zero_grad()
        
        pred = model(imgs)
        loss, loss_items = compute_loss(pred, targets)
        
        loss.backward()
        optimizer.step()
        
        total_loss += loss_items[3].item()
        
        pbar.set_postfix({'loss': f'{loss_items[3].item():.4f}',
                          'box': f'{loss_items[0].item():.4f}',
                          'obj': f'{loss_items[1].item():.4f}',
                          'cls': f'{loss_items[2].item():.4f}'})
    
    return total_loss / len(dataloader)


@torch.no_grad()
def validate(model, dataloader, compute_loss, device, conf_thres=0.001, iou_thres=0.6):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc='Validating')
    
    for i, (imgs, targets, paths, shapes) in pbar:
        imgs = imgs.to(device, non_blocking=True)
        targets = targets.to(device)
        
        pred = model(imgs)
        
        if isinstance(pred, tuple):
            inference_pred, train_pred = pred[0], pred[1]
        else:
            inference_pred, train_pred = None, pred
        
        loss, loss_items = compute_loss(train_pred, targets)
        
        total_loss += loss_items[3].item()
        
        if inference_pred is not None:
            pred_nms = non_max_suppression_standalone(inference_pred, conf_thres, iou_thres)
            
            for j, p in enumerate(pred_nms):
                if p is not None and len(p):
                    for det in p:
                        all_preds.append({
                            'image_id': j,
                            'bbox': det[:4].cpu().numpy(),
                            'score': det[4].cpu().numpy(),
                            'category': int(det[5].cpu().numpy())
                        })
            
            for j in range(len(imgs)):
                img_targets = targets[targets[:, 0] == j]
                if len(img_targets):
                    for t in img_targets:
                        all_targets.append({
                            'image_id': j,
                            'bbox': t[2:].cpu().numpy(),
                            'category': int(t[1].cpu().numpy())
                        })
        
        pbar.set_postfix({'val_loss': f'{loss_items[3].item():.4f}'})
    
    return total_loss / len(dataloader), all_preds, all_targets


def main():
    parser = argparse.ArgumentParser(description='PCB Defect Detection Training')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to config file')
    parser.add_argument('--data', type=str, default='./datasets', help='Path to dataset directory')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--img_size', type=int, default=640, help='Image size')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--device', type=str, default='', help='CUDA device, e.g. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--weights', type=str, default='', help='Initial weights path')
    parser.add_argument('--kmeans_anchors', action='store_true', help='Use K-means to generate anchors')
    parser.add_argument('--output_dir', type=str, default='./runs/train', help='Output directory')
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    if args.device:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    anchors = None
    if args.kmeans_anchors:
        print('Generating anchors using K-means...')
        train_data_dir = Path(args.data) / 'train'
        anchors = generate_anchors(train_data_dir, k=9, img_size=args.img_size)
        print(f'Generated anchors: {anchors.tolist()}')
    
    print('Creating model...')
    model = create_yolov5s(ch=3, nc=config['nc'], anchors=anchors)
    model.to(device)
    
    if args.weights and os.path.exists(args.weights):
        print(f'Loading weights from {args.weights}...')
        model.load_state_dict(torch.load(args.weights, map_location=device))
    
    hyp = {
        'lr0': args.lr,
        'lrf': config['lrf'],
        'momentum': config['momentum'],
        'weight_decay': config['weight_decay'],
        'box': config['box'],
        'cls': config['cls'],
        'cls_pw': config['cls_pw'],
        'obj': config['obj'],
        'obj_pw': config['obj_pw'],
        'iou_t': config['iou_t'],
        'anchor_t': config['anchor_t'],
        'fl_gamma': config['fl_gamma'],
        'hsv_h': config['hsv_h'],
        'hsv_s': config['hsv_s'],
        'hsv_v': config['hsv_v'],
        'degrees': config['degrees'],
        'translate': config['translate'],
        'scale': config['scale'],
        'shear': config['shear'],
        'perspective': config['perspective'],
        'flipud': config['flipud'],
        'fliplr': config['fliplr'],
        'mosaic': config['mosaic'],
        'mixup': config['mixup'],
        'copy_paste': config['copy_paste'],
    }
    model.hyp = hyp
    
    print('Loading dataset...')
    train_dataset = PCBDefectDataset(
        data_dir=Path(args.data) / 'train',
        img_size=args.img_size,
        augment=True,
        hyp=hyp
    )
    
    val_dataset = PCBDefectDataset(
        data_dir=Path(args.data) / 'val',
        img_size=args.img_size,
        augment=False,
        hyp=hyp
    )
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    compute_loss = ComputeLoss(model)
    
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=hyp['lr0'],
        momentum=hyp['momentum'],
        weight_decay=hyp['weight_decay'],
        nesterov=True
    )
    
    lf = lambda x: (1 - x / args.epochs) * (1.0 - hyp['lrf']) + hyp['lrf']
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
    
    best_val_loss = float('inf')
    
    print('Starting training...')
    for epoch in range(args.epochs):
        train_loss = train_one_epoch(model, optimizer, train_dataloader, compute_loss, device, epoch, args.epochs)
        scheduler.step()
        
        val_loss, preds, targets = validate(model, val_dataloader, compute_loss, device)
        
        print(f'\nEpoch {epoch + 1}/{args.epochs}')
        print(f'Train Loss: {train_loss:.4f}')
        print(f'Val Loss: {val_loss:.4f}')
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_dir / 'best.pt')
            print(f'Saved best model with val_loss: {best_val_loss:.4f}')
        
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), output_dir / f'epoch_{epoch + 1}.pt')
    
    torch.save(model.state_dict(), output_dir / 'last.pt')
    print(f'Training completed. Best val_loss: {best_val_loss:.4f}')


if __name__ == '__main__':
    main()
