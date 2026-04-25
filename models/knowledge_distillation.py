import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from tqdm import tqdm
import math


@dataclass
class DistillationConfig:
    temperature: float = 4.0
    distillation_weight: float = 0.7
    classification_weight: float = 0.5
    localization_weight: float = 0.3
    objectness_weight: float = 0.2
    feature_distillation_weight: float = 0.0
    distillation_type: str = 'soft'
    hard_label_weight: float = 0.3


@dataclass
class DistillationLoss:
    total_loss: float
    hard_loss: float
    soft_loss: float
    classification_loss: float
    localization_loss: float
    objectness_loss: float
    feature_loss: float
    
    def to_dict(self) -> Dict:
        return {
            'total_loss': self.total_loss.item() if isinstance(self.total_loss, torch.Tensor) else self.total_loss,
            'hard_loss': self.hard_loss.item() if isinstance(self.hard_loss, torch.Tensor) else self.hard_loss,
            'soft_loss': self.soft_loss.item() if isinstance(self.soft_loss, torch.Tensor) else self.soft_loss,
            'classification_loss': self.classification_loss.item() if isinstance(self.classification_loss, torch.Tensor) else self.classification_loss,
            'localization_loss': self.localization_loss.item() if isinstance(self.localization_loss, torch.Tensor) else self.localization_loss,
            'objectness_loss': self.objectness_loss.item() if isinstance(self.objectness_loss, torch.Tensor) else self.objectness_loss,
            'feature_loss': self.feature_loss.item() if isinstance(self.feature_loss, torch.Tensor) else self.feature_loss,
        }


class KnowledgeDistillationLoss(nn.Module):
    def __init__(self, config: DistillationConfig = None):
        super().__init__()
        self.config = config or DistillationConfig()
    
    def forward(
        self,
        student_preds: List[torch.Tensor],
        teacher_preds: List[torch.Tensor],
        hard_loss: torch.Tensor,
        targets: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, DistillationLoss]:
        device = student_preds[0].device
        
        soft_loss = torch.tensor(0.0, device=device)
        cls_loss = torch.tensor(0.0, device=device)
        loc_loss = torch.tensor(0.0, device=device)
        obj_loss = torch.tensor(0.0, device=device)
        
        num_scales = len(student_preds)
        
        for i in range(num_scales):
            s_pred = student_preds[i]
            t_pred = teacher_preds[i]
            
            if s_pred.shape != t_pred.shape:
                t_pred = F.interpolate(
                    t_pred.permute(0, 3, 1, 2) if t_pred.dim() == 4 else t_pred,
                    size=s_pred.shape[2:4] if s_pred.dim() == 4 else s_pred.shape[2:4],
                    mode='bilinear',
                    align_corners=False
                ).permute(0, 2, 3, 1) if s_pred.dim() == 4 else t_pred
            
            cls, loc, obj = self._compute_scale_distillation(
                s_pred, t_pred, self.config.temperature
            )
            
            cls_loss += cls
            loc_loss += loc
            obj_loss += obj
        
        cls_loss = cls_loss / num_scales if num_scales > 0 else cls_loss
        loc_loss = loc_loss / num_scales if num_scales > 0 else loc_loss
        obj_loss = obj_loss / num_scales if num_scales > 0 else obj_loss
        
        soft_loss = (
            self.config.classification_weight * cls_loss +
            self.config.localization_weight * loc_loss +
            self.config.objectness_weight * obj_loss
        )
        
        total_loss = (
            self.config.distillation_weight * soft_loss +
            self.config.hard_label_weight * hard_loss
        )
        
        dist_loss = DistillationLoss(
            total_loss=total_loss,
            hard_loss=hard_loss,
            soft_loss=soft_loss,
            classification_loss=cls_loss,
            localization_loss=loc_loss,
            objectness_loss=obj_loss,
            feature_loss=torch.tensor(0.0, device=device)
        )
        
        return total_loss, dist_loss
    
    def _compute_scale_distillation(
        self,
        s_pred: torch.Tensor,
        t_pred: torch.Tensor,
        temperature: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        device = s_pred.device
        batch_size = s_pred.shape[0]
        
        if s_pred.dim() == 4:
            s_pred = s_pred.view(batch_size, -1, s_pred.shape[-1])
            t_pred = t_pred.view(batch_size, -1, t_pred.shape[-1])
        
        s_obj = s_pred[..., 4]
        t_obj = t_pred[..., 4]
        
        s_cls = s_pred[..., 5:]
        t_cls = t_pred[..., 5:]
        
        s_loc = s_pred[..., :4]
        t_loc = t_pred[..., :4]
        
        s_cls_logits = s_cls / temperature
        t_cls_logits = t_cls / temperature
        
        s_cls_probs = F.softmax(s_cls_logits, dim=-1)
        t_cls_probs = F.softmax(t_cls_logits, dim=-1)
        
        s_cls_log_probs = F.log_softmax(s_cls_logits, dim=-1)
        
        t_obj_probs = torch.sigmoid(t_obj)
        
        cls_loss = F.kl_div(
            s_cls_log_probs,
            t_cls_probs,
            reduction='batchmean'
        ) * (temperature ** 2)
        
        obj_loss = F.binary_cross_entropy_with_logits(
            s_obj,
            t_obj_probs
        )
        
        loc_loss = F.smooth_l1_loss(
            s_loc,
            t_loc,
            beta=0.1
        )
        
        return cls_loss, loc_loss, obj_loss


class YOLOTeacherWrapper:
    def __init__(self, teacher_model: nn.Module):
        self.model = teacher_model
        self.model.eval()
    
    def __call__(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        with torch.no_grad():
            output = self.model(x)
            
            if isinstance(output, tuple):
                inference_output, train_output = output
                return self._extract_preds(train_output), self._extract_preds(inference_output)
            else:
                return self._extract_preds(output), self._extract_preds(output)
    
    def _extract_preds(self, output: Any) -> List[torch.Tensor]:
        if isinstance(output, list):
            return output
        elif isinstance(output, torch.Tensor):
            return [output]
        elif hasattr(output, '__iter__'):
            return list(output)
        return [output]


class FeatureDistillationLoss(nn.Module):
    def __init__(
        self,
        feature_weight: float = 0.1,
        reduction: str = 'batchmean'
    ):
        super().__init__()
        self.feature_weight = feature_weight
        self.reduction = reduction
    
    def forward(
        self,
        student_features: List[torch.Tensor],
        teacher_features: List[torch.Tensor],
        layer_weights: Optional[List[float]] = None
    ) -> torch.Tensor:
        device = student_features[0].device
        total_loss = torch.tensor(0.0, device=device)
        
        if layer_weights is None:
            layer_weights = [1.0] * len(student_features)
        
        num_layers = min(len(student_features), len(teacher_features))
        
        for i in range(num_layers):
            s_feat = student_features[i]
            t_feat = teacher_features[i]
            weight = layer_weights[i]
            
            if s_feat.shape != t_feat.shape:
                s_feat = self._align_features(s_feat, t_feat.shape)
            
            layer_loss = F.mse_loss(s_feat, t_feat, reduction='mean')
            total_loss = total_loss + weight * layer_loss
        
        return self.feature_weight * total_loss
    
    def _align_features(
        self,
        feature: torch.Tensor,
        target_shape: Tuple
    ) -> torch.Tensor:
        if feature.shape[1] != target_shape[1]:
            feature = nn.AdaptiveAvgPool2d((feature.shape[2], feature.shape[3]))(
                feature.unsqueeze(0)
            ).squeeze(0)
        
        if feature.shape[2:] != target_shape[2:]:
            feature = F.interpolate(
                feature,
                size=target_shape[2:],
                mode='bilinear',
                align_corners=False
            )
        
        return feature


def create_distillation_optimizer(
    student_model: nn.Module,
    lr: float = 0.001,
    weight_decay: float = 0.0005,
    momentum: float = 0.937
) -> torch.optim.Optimizer:
    optimizer = torch.optim.SGD(
        student_model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
        nesterov=True
    )
    
    return optimizer


def create_distillation_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 3,
    lr_final: float = 0.0001
) -> torch.optim.lr_scheduler._LRScheduler:
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return (epoch + 1) / warmup_epochs
        else:
            return (
                (1 + math.cos((epoch - warmup_epochs) * math.pi / (total_epochs - warmup_epochs))) / 2
            ) * (1 - lr_final / 0.01) + lr_final / 0.01
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    return scheduler


@dataclass
class DistillationTrainingStats:
    epoch: int
    train_loss: DistillationLoss
    val_loss: Optional[DistillationLoss] = None
    learning_rate: float = 0.0
    metrics: Dict = field(default_factory=dict)


class KnowledgeDistillationTrainer:
    def __init__(
        self,
        student_model: nn.Module,
        teacher_model: nn.Module,
        config: Optional[DistillationConfig] = None,
        device: Optional[str] = None
    ):
        self.student = student_model
        self.teacher = YOLOTeacherWrapper(teacher_model)
        self.config = config or DistillationConfig()
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.student.to(self.device)
        self.teacher.model.to(self.device)
        
        self.criterion = KnowledgeDistillationLoss(self.config)
        
        self.optimizer = None
        self.scheduler = None
        self.best_val_loss = float('inf')
        self.training_history = []
    
    def setup_optimizer(
        self,
        lr: float = 0.001,
        weight_decay: float = 0.0005,
        momentum: float = 0.937
    ):
        self.optimizer = create_distillation_optimizer(
            self.student, lr, weight_decay, momentum
        )
    
    def setup_scheduler(
        self,
        total_epochs: int,
        warmup_epochs: int = 3,
        lr_final: float = 0.0001
    ):
        if self.optimizer is None:
            raise ValueError("Optimizer must be set up before scheduler")
        
        self.scheduler = create_distillation_scheduler(
            self.optimizer, total_epochs, warmup_epochs, lr_final
        )
    
    def train_epoch(
        self,
        train_loader,
        original_criterion: Callable,
        epoch: int
    ) -> DistillationLoss:
        self.student.train()
        
        total_loss = torch.tensor(0.0, device=self.device)
        total_hard = torch.tensor(0.0, device=self.device)
        total_soft = torch.tensor(0.0, device=self.device)
        total_cls = torch.tensor(0.0, device=self.device)
        total_loc = torch.tensor(0.0, device=self.device)
        total_obj = torch.tensor(0.0, device=self.device)
        
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f'Distillation Train Epoch {epoch}')
        
        for batch in pbar:
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                imgs = batch[0].to(self.device)
                targets = batch[1].to(self.device)
            else:
                imgs = batch.to(self.device)
                targets = None
            
            if self.optimizer is not None:
                self.optimizer.zero_grad()
            
            teacher_train_preds, teacher_infer_preds = self.teacher(imgs)
            
            self.student.train()
            student_output = self.student(imgs)
            
            if isinstance(student_output, tuple):
                student_infer_preds, student_train_preds = student_output
            else:
                student_train_preds = student_output
                student_infer_preds = student_output
            
            hard_loss, loss_items = original_criterion(
                student_train_preds if isinstance(student_train_preds, torch.Tensor) 
                else student_train_preds, 
                targets
            )
            
            distill_loss, loss_dict = self.criterion(
                [student_train_preds] if isinstance(student_train_preds, torch.Tensor) else student_train_preds,
                teacher_train_preds,
                hard_loss,
                targets
            )
            
            distill_loss.backward()
            
            if self.optimizer is not None:
                self.optimizer.step()
            
            total_loss = total_loss + distill_loss.detach()
            total_hard = total_hard + loss_dict.hard_loss.detach()
            total_soft = total_soft + loss_dict.soft_loss.detach()
            total_cls = total_cls + loss_dict.classification_loss.detach()
            total_loc = total_loc + loss_dict.localization_loss.detach()
            total_obj = total_obj + loss_dict.objectness_loss.detach()
            
            num_batches += 1
            
            pbar.set_postfix({
                'total': f"{distill_loss.item():.4f}",
                'hard': f"{loss_dict.hard_loss.item():.4f}",
                'soft': f"{loss_dict.soft_loss.item():.4f}"
            })
        
        avg_loss = DistillationLoss(
            total_loss=total_loss / num_batches,
            hard_loss=total_hard / num_batches,
            soft_loss=total_soft / num_batches,
            classification_loss=total_cls / num_batches,
            localization_loss=total_loc / num_batches,
            objectness_loss=total_obj / num_batches,
            feature_loss=torch.tensor(0.0, device=self.device)
        )
        
        return avg_loss
    
    def validate(
        self,
        val_loader,
        original_criterion: Callable,
        epoch: int
    ) -> DistillationLoss:
        self.student.eval()
        
        total_loss = torch.tensor(0.0, device=self.device)
        total_hard = torch.tensor(0.0, device=self.device)
        total_soft = torch.tensor(0.0, device=self.device)
        total_cls = torch.tensor(0.0, device=self.device)
        total_loc = torch.tensor(0.0, device=self.device)
        total_obj = torch.tensor(0.0, device=self.device)
        
        num_batches = 0
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Distillation Val Epoch {epoch}')
            
            for batch in pbar:
                if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    imgs = batch[0].to(self.device)
                    targets = batch[1].to(self.device)
                else:
                    imgs = batch.to(self.device)
                    targets = None
                
                teacher_train_preds, teacher_infer_preds = self.teacher(imgs)
                
                student_output = self.student(imgs)
                
                if isinstance(student_output, tuple):
                    student_infer_preds, student_train_preds = student_output
                else:
                    student_train_preds = student_output
                    student_infer_preds = student_output
                
                hard_loss, loss_items = original_criterion(
                    student_train_preds if isinstance(student_train_preds, torch.Tensor)
                    else student_train_preds,
                    targets
                )
                
                distill_loss, loss_dict = self.criterion(
                    [student_train_preds] if isinstance(student_train_preds, torch.Tensor) else student_train_preds,
                    teacher_train_preds,
                    hard_loss,
                    targets
                )
                
                total_loss = total_loss + distill_loss.detach()
                total_hard = total_hard + loss_dict.hard_loss.detach()
                total_soft = total_soft + loss_dict.soft_loss.detach()
                total_cls = total_cls + loss_dict.classification_loss.detach()
                total_loc = total_loc + loss_dict.localization_loss.detach()
                total_obj = total_obj + loss_dict.objectness_loss.detach()
                
                num_batches += 1
        
        avg_loss = DistillationLoss(
            total_loss=total_loss / num_batches,
            hard_loss=total_hard / num_batches,
            soft_loss=total_soft / num_batches,
            classification_loss=total_cls / num_batches,
            localization_loss=total_loc / num_batches,
            objectness_loss=total_obj / num_batches,
            feature_loss=torch.tensor(0.0, device=self.device)
        )
        
        return avg_loss
    
    def save_checkpoint(
        self,
        path: str,
        epoch: int,
        best: bool = False
    ):
        checkpoint = {
            'epoch': epoch,
            'student_model_state_dict': self.student.state_dict(),
            'teacher_model_state_dict': self.teacher.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'config': self.config.__dict__,
            'best_val_loss': self.best_val_loss,
            'training_history': self.training_history
        }
        
        if best:
            path = path.replace('.pt', '_best.pt')
        
        torch.save(checkpoint, path)
        print(f"Checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        
        self.student.load_state_dict(checkpoint['student_model_state_dict'])
        
        if 'config' in checkpoint:
            self.config = DistillationConfig(**checkpoint['config'])
        
        if self.optimizer and 'optimizer_state_dict' in checkpoint and checkpoint['optimizer_state_dict']:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if 'best_val_loss' in checkpoint:
            self.best_val_loss = checkpoint['best_val_loss']
        
        if 'training_history' in checkpoint:
            self.training_history = checkpoint['training_history']
        
        print(f"Checkpoint loaded from {path}")
        return checkpoint.get('epoch', 0)


def print_distillation_comparison():
    print("=" * 80)
    print("Knowledge Distillation for YOLOv5")
    print("=" * 80)
    print()
    print("Concept:")
    print("  - Teacher Model: Large, accurate model (e.g., YOLOv5m/l)")
    print("  - Student Model: Small, fast model (e.g., YOLOv5n/s)")
    print("  - Student learns from both:")
    print("    1. Hard labels (ground truth)")
    print("    2. Soft labels (teacher's predictions)")
    print()
    print("Loss Components:")
    print("  - Classification Distillation: KL divergence between class probabilities")
    print("  - Localization Distillation: Smooth L1 loss for bounding boxes")
    print("  - Objectness Distillation: BCE loss for object confidence")
    print("  - Hard Loss: Original YOLOv5 loss (box, cls, obj)")
    print()
    print("Recommended Setup:")
    print("  - Teacher: YOLOv5m or YOLOv5l (fully trained)")
    print("  - Student: YOLOv5n or YOLOv5s")
    print("  - Temperature: 3-5")
    print("  - Distillation Weight: 0.5-0.8")
    print("  - Hard Label Weight: 0.2-0.5")
    print()
    print("Expected Results:")
    print("  - Speedup: 1.5-3x compared to teacher")
    print("  - Accuracy Loss: 1-3% mAP (compared to teacher)")
    print("  - Better than training student from scratch")
    print("=" * 80)
