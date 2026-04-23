import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any, Callable
from dataclasses import dataclass, field
from tqdm import tqdm
import copy
import math


@dataclass
class PruningConfig:
    pruning_ratio: float = 0.5
    pruning_method: str = 'l1'
    min_channels: int = 8
    round_to_multiple_of: int = 8
    ignore_layers: List[str] = None
    focus_on_backbone: bool = True
    prune_head: bool = False
    
    def __post_init__(self):
        if self.ignore_layers is None:
            self.ignore_layers = ['Detect', 'head']


@dataclass
class PruningStats:
    total_params: int = 0
    pruned_params: int = 0
    remaining_params: int = 0
    pruning_ratio: float = 0.0
    total_flops: int = 0
    pruned_flops: int = 0
    remaining_flops: int = 0
    pruned_layers: Dict[str, Dict] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            'total_params': self.total_params,
            'pruned_params': self.pruned_params,
            'remaining_params': self.remaining_params,
            'pruning_ratio': self.pruning_ratio,
            'total_flops': self.total_flops,
            'pruned_flops': self.pruned_flops,
            'remaining_flops': self.remaining_flops,
            'pruned_layers': self.pruned_layers
        }


class ChannelPruner:
    def __init__(self, model: nn.Module, config: PruningConfig = None):
        self.model = model
        self.config = config or PruningConfig()
        self.masks = {}
        self.pruning_indices = {}
        self.stats = PruningStats()
    
    def analyze_model(self) -> Dict[str, Any]:
        analysis = {}
        total_params = 0
        prunable_params = 0
        prunable_layers = []
        
        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                num_params = module.weight.numel()
                total_params += num_params
                prunable_params += num_params
                prunable_layers.append({
                    'name': name,
                    'type': 'BatchNorm2d',
                    'num_channels': module.weight.shape[0],
                    'params': num_params,
                    'gamma_min': module.weight.min().item(),
                    'gamma_max': module.weight.max().item(),
                    'gamma_mean': module.weight.mean().item()
                })
            elif isinstance(module, nn.Conv2d):
                num_params = module.weight.numel()
                total_params += num_params
        
        analysis = {
            'total_params': total_params,
            'prunable_params': prunable_params,
            'prunable_layers': prunable_layers,
            'num_prunable_layers': len(prunable_layers)
        }
        
        return analysis
    
    def get_importance_scores(self, method: str = 'l1') -> Dict[str, torch.Tensor]:
        importance = {}
        
        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                if method == 'l1':
                    score = torch.abs(module.weight)
                elif method == 'l2':
                    score = module.weight ** 2
                elif method == 'random':
                    score = torch.rand_like(module.weight)
                else:
                    score = torch.abs(module.weight)
                
                importance[name] = score
        
        return importance
    
    def compute_pruning_mask(
        self,
        importance_scores: Dict[str, torch.Tensor],
        pruning_ratio: float = None
    ) -> Dict[str, torch.Tensor]:
        if pruning_ratio is None:
            pruning_ratio = self.config.pruning_ratio
        
        masks = {}
        
        all_scores = []
        for name, scores in importance_scores.items():
            all_scores.append(scores)
        
        if not all_scores:
            return masks
        
        concatenated_scores = torch.cat(all_scores)
        
        num_to_prune = int(len(concatenated_scores) * pruning_ratio)
        
        if num_to_prune <= 0:
            for name in importance_scores.keys():
                masks[name] = torch.ones_like(importance_scores[name], dtype=torch.bool)
            return masks
        
        sorted_scores, _ = torch.sort(concatenated_scores)
        threshold = sorted_scores[num_to_prune - 1]
        
        for name, scores in importance_scores.items():
            mask = scores > threshold
            
            num_remaining = mask.sum().item()
            
            if num_remaining < self.config.min_channels:
                _, top_indices = torch.topk(scores, self.config.min_channels)
                mask = torch.zeros_like(mask)
                mask[top_indices] = True
            
            if self.config.round_to_multiple_of > 1:
                num_remaining = mask.sum().item()
                rounded = ((num_remaining + self.config.round_to_multiple_of - 1) // 
                          self.config.round_to_multiple_of) * self.config.round_to_multiple_of
                rounded = min(rounded, len(scores))
                rounded = max(rounded, self.config.min_channels)
                
                if rounded != num_remaining:
                    _, top_indices = torch.topk(scores, rounded)
                    mask = torch.zeros_like(mask)
                    mask[top_indices] = True
            
            masks[name] = mask
        
        return masks
    
    def collect_bn_layers(self) -> Dict[str, nn.BatchNorm2d]:
        bn_layers = {}
        for name, module in self.model.named_modules():
            if isinstance(module, nn.BatchNorm2d):
                bn_layers[name] = module
        return bn_layers
    
    def find_corresponding_conv(
        self,
        bn_name: str,
        direction: str = 'prev'
    ) -> Optional[Tuple[str, nn.Conv2d]]:
        names = list(self.model.named_modules())
        names_dict = {name: module for name, module in names}
        name_list = [name for name, _ in names]
        
        if bn_name not in name_list:
            return None
        
        idx = name_list.index(bn_name)
        
        if direction == 'prev':
            for i in range(idx - 1, -1, -1):
                name = name_list[i]
                module = names_dict[name]
                if isinstance(module, nn.Conv2d):
                    return name, module
        elif direction == 'next':
            for i in range(idx + 1, len(name_list)):
                name = name_list[i]
                module = names_dict[name]
                if isinstance(module, nn.Conv2d):
                    return name, module
        
        return None
    
    def create_pruned_model(self, masks: Dict[str, torch.Tensor]) -> Tuple[nn.Module, PruningStats]:
        model_copy = copy.deepcopy(self.model)
        
        stats = PruningStats()
        stats.total_params = sum(p.numel() for p in self.model.parameters())
        
        pruned_layers_info = {}
        
        for bn_name, mask in masks.items():
            num_original = len(mask)
            num_pruned = int((~mask).sum().item())
            num_remaining = int(mask.sum().item())
            
            pruned_layers_info[bn_name] = {
                'original_channels': num_original,
                'pruned_channels': num_pruned,
                'remaining_channels': num_remaining,
                'pruning_ratio': num_pruned / num_original if num_original > 0 else 0
            }
        
        stats.pruned_layers = pruned_layers_info
        
        model_copy = self._apply_pruning_to_model(model_copy, masks)
        
        stats.remaining_params = sum(p.numel() for p in model_copy.parameters())
        stats.pruned_params = stats.total_params - stats.remaining_params
        stats.pruning_ratio = stats.pruned_params / stats.total_params if stats.total_params > 0 else 0
        
        return model_copy, stats
    
    def _apply_pruning_to_model(
        self,
        model: nn.Module,
        masks: Dict[str, torch.Tensor]
    ) -> nn.Module:
        bn_layers = {}
        for name, module in model.named_modules():
            if isinstance(module, nn.BatchNorm2d) and name in masks:
                bn_layers[name] = module
        
        for bn_name, bn_module in bn_layers.items():
            mask = masks[bn_name]
            keep_indices = torch.where(mask)[0]
            
            if len(keep_indices) == len(mask):
                continue
            
            bn_module.weight = nn.Parameter(bn_module.weight[keep_indices])
            bn_module.bias = nn.Parameter(bn_module.bias[keep_indices])
            bn_module.running_mean = bn_module.running_mean[keep_indices]
            bn_module.running_var = bn_module.running_var[keep_indices]
            bn_module.num_features = len(keep_indices)
        
        return model
    
    def prune(
        self,
        method: str = None,
        pruning_ratio: float = None
    ) -> Tuple[nn.Module, PruningStats]:
        if method is None:
            method = self.config.pruning_method
        if pruning_ratio is None:
            pruning_ratio = self.config.pruning_ratio
        
        importance_scores = self.get_importance_scores(method)
        
        masks = self.compute_pruning_mask(importance_scores, pruning_ratio)
        self.masks = masks
        
        pruned_model, stats = self.create_pruned_model(masks)
        
        self.stats = stats
        
        return pruned_model, stats


def get_pruning_method_info() -> Dict:
    return {
        'l1': {
            'name': 'L1 Norm Pruning',
            'description': 'Prune channels with smallest L1 norm of BatchNorm gamma weights',
            'pros': ['Simple', 'Effective', 'Preserves important features'],
            'cons': ['May not be optimal for all architectures']
        },
        'l2': {
            'name': 'L2 Norm Pruning',
            'description': 'Prune channels with smallest L2 norm of BatchNorm gamma weights',
            'pros': ['Similar to L1 but emphasizes larger values'],
            'cons': ['Similar to L1']
        },
        'random': {
            'name': 'Random Pruning',
            'description': 'Randomly prune channels (for baseline comparison)',
            'pros': ['Fast', 'Simple baseline'],
            'cons': ['Usually results in worse performance']
        }
    }


def print_pruning_guide():
    print("=" * 80)
    print("Model Pruning Guide for YOLOv5")
    print("=" * 80)
    print()
    print("What is Pruning?")
    print("  - Removing unimportant channels/filters from a trained model")
    print("  - Uses BatchNorm gamma weights to determine channel importance")
    print()
    print("Pruning Methods:")
    print("  1. L1 Norm (Recommended):")
    print("     - Uses absolute values of BatchNorm gamma weights")
    print("     - Channels with smaller gamma are less important")
    print()
    print("  2. L2 Norm:")
    print("     - Uses squared values of BatchNorm gamma weights")
    print("     - Emphasizes larger values more")
    print()
    print("Recommended Pruning Ratios:")
    print("  - Conservative: 0.3 (30% pruned)")
    print("    - Minimal accuracy loss, moderate speedup")
    print()
    print("  - Moderate: 0.5 (50% pruned)")
    print("    - Good balance of speed and accuracy")
    print("    - Recommended starting point")
    print()
    print("  - Aggressive: 0.7 (70% pruned)")
    print("    - Significant speedup, potential accuracy loss")
    print("    - Requires careful fine-tuning")
    print()
    print("Pruning Pipeline:")
    print("  1. Train a large model to convergence")
    print("  2. Analyze channel importance using BatchNorm weights")
    print("  3. Prune channels with lowest importance scores")
    print("  4. Fine-tune the pruned model to recover accuracy")
    print("  5. (Optional) Repeat steps 2-4 for iterative pruning")
    print()
    print("Expected Results:")
    print("  - Model Size: Reduced by pruning ratio")
    print("  - Speed: 1.5-4x faster (depending on ratio)")
    print("  - Memory: Reduced significantly")
    print("  - Accuracy: 0.5-5% mAP loss (recoverable with fine-tuning)")
    print("=" * 80)


@dataclass
class FineTuningConfig:
    learning_rate: float = 0.0001
    num_epochs: int = 10
    weight_decay: float = 0.0005
    momentum: float = 0.937
    warmup_epochs: int = 1
    save_best: bool = True


class ModelFineTuner:
    def __init__(
        self,
        model: nn.Module,
        config: FineTuningConfig = None,
        device: Optional[str] = None
    ):
        self.model = model
        self.config = config or FineTuningConfig()
        
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        
        self.optimizer = None
        self.scheduler = None
        self.best_loss = float('inf')
    
    def setup_optimizer(self):
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=self.config.learning_rate,
            momentum=self.config.momentum,
            weight_decay=self.config.weight_decay,
            nesterov=True
        )
    
    def setup_scheduler(self, total_epochs: int = None):
        if total_epochs is None:
            total_epochs = self.config.num_epochs
        
        if self.optimizer is None:
            raise ValueError("Optimizer must be set up before scheduler")
        
        def lr_lambda(epoch):
            if epoch < self.config.warmup_epochs:
                return (epoch + 1) / self.config.warmup_epochs
            else:
                return (
                    (1 + math.cos((epoch - self.config.warmup_epochs) * math.pi / 
                                (total_epochs - self.config.warmup_epochs))) / 2
                )
        
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda)
    
    def train_epoch(
        self,
        train_loader,
        criterion: Callable,
        epoch: int
    ) -> float:
        self.model.train()
        
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(train_loader, desc=f'Fine-tuning Epoch {epoch}')
        
        for batch in pbar:
            if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                imgs = batch[0].to(self.device)
                targets = batch[1].to(self.device)
            else:
                imgs = batch.to(self.device)
                targets = None
            
            if self.optimizer is not None:
                self.optimizer.zero_grad()
            
            outputs = self.model(imgs)
            
            if isinstance(outputs, tuple):
                inference_output, train_output = outputs
            else:
                train_output = outputs
            
            loss, loss_items = criterion(train_output, targets)
            
            loss.backward()
            
            if self.optimizer is not None:
                self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def validate(
        self,
        val_loader,
        criterion: Callable,
        epoch: int
    ) -> float:
        self.model.eval()
        
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Fine-tuning Val Epoch {epoch}')
            
            for batch in pbar:
                if isinstance(batch, (list, tuple)) and len(batch) >= 2:
                    imgs = batch[0].to(self.device)
                    targets = batch[1].to(self.device)
                else:
                    imgs = batch.to(self.device)
                    targets = None
                
                outputs = self.model(imgs)
                
                if isinstance(outputs, tuple):
                    inference_output, train_output = outputs
                else:
                    train_output = outputs
                
                loss, loss_items = criterion(train_output, targets)
                
                total_loss += loss.item()
                num_batches += 1
                
                pbar.set_postfix({'loss': f"{loss.item():.4f}"})
        
        return total_loss / num_batches if num_batches > 0 else 0.0
    
    def save_checkpoint(self, path: str, epoch: int, val_loss: float):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict() if self.optimizer else None,
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'val_loss': val_loss,
            'config': self.config.__dict__
        }
        
        torch.save(checkpoint, path)
        print(f"Fine-tune checkpoint saved to {path}")
    
    def load_checkpoint(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if self.optimizer and 'optimizer_state_dict' in checkpoint and checkpoint['optimizer_state_dict']:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and 'scheduler_state_dict' in checkpoint and checkpoint['scheduler_state_dict']:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if 'val_loss' in checkpoint:
            self.best_loss = checkpoint['val_loss']
        
        print(f"Fine-tune checkpoint loaded from {path}")
        return checkpoint.get('epoch', 0)
