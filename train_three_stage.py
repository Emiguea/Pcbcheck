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


def train_one_epoch(model, optimizer, dataloader, compute_loss, device, epoch, epochs, stage_name="Train"):
    model.train()
    total_loss = 0
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f'{stage_name} Epoch {epoch + 1}/{epochs}')
    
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
def validate(model, dataloader, compute_loss, device, conf_thres=0.001, iou_thres=0.6, stage_name="Validating"):
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=stage_name)
    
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


def load_imagenet_pretrained(model, device):
    print("Loading ImageNet pretrained weights...")
    
    try:
        from torchvision.models import resnet50, ResNet50_Weights
        weights = ResNet50_Weights.DEFAULT
        resnet = resnet50(weights=weights)
        
        resnet_state_dict = resnet.state_dict()
        model_state_dict = model.state_dict()
        
        matched_count = 0
        for name, param in model_state_dict.items():
            if 'conv' in name and 'weight' in name:
                resnet_name = name.replace('model.', '')
                if resnet_name in resnet_state_dict:
                    if param.shape == resnet_state_dict[resnet_name].shape:
                        model_state_dict[name] = resnet_state_dict[resnet_name]
                        matched_count += 1
        
        model.load_state_dict(model_state_dict, strict=False)
        print(f"Successfully loaded {matched_count} ImageNet pretrained layers")
        return model
        
    except Exception as e:
        print(f"Failed to load ImageNet pretrained weights: {e}")
        print("Using random initialization instead")
        return model


def create_dataloader(data_dir, img_size, batch_size, augment, hyp, shuffle=True):
    dataset = PCBDefectDataset(
        data_dir=data_dir,
        img_size=img_size,
        augment=augment,
        hyp=hyp
    )
    
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    return dataloader


def train_stage(model, train_dataloader, val_dataloader, compute_loss, optimizer, scheduler, 
                device, epochs, output_dir, stage_name, save_best=True):
    print(f"\n{'='*60}")
    print(f"Starting {stage_name} stage")
    print(f"{'='*60}\n")
    
    best_val_loss = float('inf')
    stage_output_dir = output_dir / stage_name.lower().replace(' ', '_')
    stage_output_dir.mkdir(parents=True, exist_ok=True)
    
    for epoch in range(epochs):
        train_loss = train_one_epoch(
            model, optimizer, train_dataloader, compute_loss, 
            device, epoch, epochs, stage_name
        )
        scheduler.step()
        
        if val_dataloader is not None:
            val_loss, preds, targets = validate(
                model, val_dataloader, compute_loss, device,
                stage_name=f"{stage_name} Validation"
            )
            
            print(f'\n{stage_name} Epoch {epoch + 1}/{epochs}')
            print(f'Train Loss: {train_loss:.4f}')
            print(f'Val Loss: {val_loss:.4f}')
            
            if save_best and val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), stage_output_dir / 'best.pt')
                print(f'Saved best model with val_loss: {best_val_loss:.4f}')
        else:
            print(f'\n{stage_name} Epoch {epoch + 1}/{epochs}')
            print(f'Train Loss: {train_loss:.4f}')
        
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), stage_output_dir / f'epoch_{epoch + 1}.pt')
    
    torch.save(model.state_dict(), stage_output_dir / 'last.pt')
    print(f'{stage_name} stage completed.')
    
    return model


def main():
    parser = argparse.ArgumentParser(description='Three-stage PCB Defect Detection Training')
    parser.add_argument('--config', type=str, default='configs/config.yaml', help='Path to config file')
    parser.add_argument('--real_data', type=str, default='./datasets', help='Path to real dataset directory')
    parser.add_argument('--synthetic_data', type=str, default='./datasets/synthetic', help='Path to synthetic dataset directory')
    parser.add_argument('--generate_synthetic', action='store_true', help='Generate synthetic dataset before training')
    parser.add_argument('--num_synthetic', type=int, default=2000, help='Number of synthetic images to generate')
    
    parser.add_argument('--stage1_epochs', type=int, default=10, help='Epochs for ImageNet pretraining adaptation')
    parser.add_argument('--stage2_epochs', type=int, default=30, help='Epochs for synthetic data pretraining')
    parser.add_argument('--stage3_epochs', type=int, default=50, help='Epochs for real data fine-tuning')
    
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--img_size', type=int, default=640, help='Image size')
    parser.add_argument('--lr', type=float, default=0.01, help='Learning rate')
    parser.add_argument('--device', type=str, default='', help='CUDA device, e.g. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--weights', type=str, default='', help='Initial weights path')
    parser.add_argument('--kmeans_anchors', action='store_true', help='Use K-means to generate anchors')
    parser.add_argument('--output_dir', type=str, default='./runs/three_stage', help='Output directory')
    
    parser.add_argument('--skip_stage1', action='store_true', help='Skip ImageNet pretraining stage')
    parser.add_argument('--skip_stage2', action='store_true', help='Skip synthetic data pretraining stage')
    parser.add_argument('--resume_from', type=str, default='', help='Resume training from specific stage weights')
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    if args.device:
        os.environ['CUDA_VISIBLE_DEVICES'] = args.device
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Using device: {device}')
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    if args.generate_synthetic:
        print(f"\nGenerating synthetic dataset with {args.num_synthetic} images...")
        from utils.synthetic_defects import SyntheticDefectGenerator
        generator = SyntheticDefectGenerator(img_size=args.img_size)
        generator.generate_dataset(args.synthetic_data, args.num_synthetic)
    
    anchors = None
    if args.kmeans_anchors:
        print('Generating anchors using K-means...')
        train_data_dir = Path(args.real_data) / 'train'
        anchors = generate_anchors(train_data_dir, k=9, img_size=args.img_size)
        print(f'Generated anchors: {anchors.tolist()}')
    
    print('Creating model...')
    model = create_yolov5s(ch=3, nc=config['nc'], anchors=anchors)
    model.to(device)
    
    if args.weights and os.path.exists(args.weights):
        print(f'Loading weights from {args.weights}...')
        model.load_state_dict(torch.load(args.weights, map_location=device))
    
    if args.resume_from and os.path.exists(args.resume_from):
        print(f'Resuming from checkpoint: {args.resume_from}...')
        model.load_state_dict(torch.load(args.resume_from, map_location=device))
    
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
    
    print('Loading datasets...')
    real_train_dir = Path(args.real_data) / 'train'
    real_val_dir = Path(args.real_data) / 'val'
    synthetic_train_dir = Path(args.synthetic_data) / 'train' if Path(args.synthetic_data).exists() else None
    
    if not real_train_dir.exists():
        print(f"Warning: Real training data not found at {real_train_dir}")
    
    if not real_val_dir.exists():
        print(f"Warning: Real validation data not found at {real_val_dir}")
    
    real_train_dataloader = None
    if real_train_dir.exists():
        real_train_dataloader = create_dataloader(
            data_dir=real_train_dir,
            img_size=args.img_size,
            batch_size=args.batch_size,
            augment=True,
            hyp=hyp
        )
    
    real_val_dataloader = None
    if real_val_dir.exists():
        real_val_dataloader = create_dataloader(
            data_dir=real_val_dir,
            img_size=args.img_size,
            batch_size=args.batch_size,
            augment=False,
            hyp=hyp,
            shuffle=False
        )
    
    synthetic_dataloader = None
    if synthetic_train_dir and synthetic_train_dir.exists():
        synthetic_dataloader = create_dataloader(
            data_dir=synthetic_train_dir,
            img_size=args.img_size,
            batch_size=args.batch_size,
            augment=True,
            hyp=hyp
        )
    else:
        print(f"Warning: Synthetic data not found at {synthetic_train_dir}")
    
    compute_loss = ComputeLoss(model)
    
    if not args.skip_stage1:
        print("\n" + "="*60)
        print("Stage 1: ImageNet Pretraining Adaptation")
        print("="*60)
        
        model = load_imagenet_pretrained(model, device)
        
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=hyp['lr0'] * 0.1,
            momentum=hyp['momentum'],
            weight_decay=hyp['weight_decay'],
            nesterov=True
        )
        
        lf = lambda x: (1 - x / args.stage1_epochs) * (1.0 - hyp['lrf']) + hyp['lrf']
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
        
        if real_train_dataloader is not None:
            model = train_stage(
                model=model,
                train_dataloader=real_train_dataloader,
                val_dataloader=real_val_dataloader,
                compute_loss=compute_loss,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                epochs=args.stage1_epochs,
                output_dir=output_dir,
                stage_name="Stage1_ImageNet_Adaptation",
                save_best=True
            )
        else:
            print("Skipping Stage 1: No real training data available")
    
    if not args.skip_stage2 and synthetic_dataloader is not None:
        print("\n" + "="*60)
        print("Stage 2: Synthetic Data Pretraining")
        print("="*60)
        
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=hyp['lr0'] * 0.5,
            momentum=hyp['momentum'],
            weight_decay=hyp['weight_decay'],
            nesterov=True
        )
        
        lf = lambda x: (1 - x / args.stage2_epochs) * (1.0 - hyp['lrf']) + hyp['lrf']
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
        
        model = train_stage(
            model=model,
            train_dataloader=synthetic_dataloader,
            val_dataloader=real_val_dataloader,
            compute_loss=compute_loss,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            epochs=args.stage2_epochs,
            output_dir=output_dir,
            stage_name="Stage2_Synthetic_Pretraining",
            save_best=True
        )
    elif args.skip_stage2:
        print("Skipping Stage 2: User requested to skip")
    else:
        print("Skipping Stage 2: No synthetic data available")
    
    print("\n" + "="*60)
    print("Stage 3: Real Data Fine-tuning")
    print("="*60)
    
    if real_train_dataloader is not None:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=hyp['lr0'],
            momentum=hyp['momentum'],
            weight_decay=hyp['weight_decay'],
            nesterov=True
        )
        
        lf = lambda x: (1 - x / args.stage3_epochs) * (1.0 - hyp['lrf']) + hyp['lrf']
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)
        
        model = train_stage(
            model=model,
            train_dataloader=real_train_dataloader,
            val_dataloader=real_val_dataloader,
            compute_loss=compute_loss,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            epochs=args.stage3_epochs,
            output_dir=output_dir,
            stage_name="Stage3_Real_Finetuning",
            save_best=True
        )
        
        torch.save(model.state_dict(), output_dir / 'final_model.pt')
        print(f"\n{'='*60}")
        print("Three-stage training completed!")
        print(f"Final model saved to: {output_dir / 'final_model.pt'}")
        print(f"{'='*60}")
    else:
        print("Skipping Stage 3: No real training data available")


if __name__ == '__main__':
    main()
