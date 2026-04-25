import os
import cv2
import numpy as np
import random
from pathlib import Path
from typing import List, Tuple, Dict


class SyntheticDefectGenerator:
    def __init__(self, img_size: int = 640, seed: int = 42):
        self.img_size = img_size
        self.seed = seed
        
        self.rng = random.Random(seed)
        self.np_rng = np.random.RandomState(seed)
        
        self.defect_types = [0, 1, 2]  # 0: 短路, 1: 断路, 2: 焊点缺失
        self.defect_names = {0: '短路', 1: '断路', 2: '焊点缺失'}
        
        self.pcb_color = (20, 40, 80)  # 深绿色PCB背景
        self.trace_color = (180, 180, 180)  # 银色走线
        self.solder_color = (100, 100, 100)  # 灰色焊点
        self.short_circuit_color = (0, 0, 255)  # 红色短路（用于可视化）
        self.open_circuit_color = (255, 0, 0)  # 蓝色断路（用于可视化）

    def generate_pcb_background(self) -> np.ndarray:
        img = np.full((self.img_size, self.img_size, 3), self.pcb_color, dtype=np.uint8)
        
        num_traces = self.rng.randint(20, 50)
        for _ in range(num_traces):
            trace_width = self.rng.randint(2, 8)
            is_horizontal = self.rng.choice([True, False])
            
            if is_horizontal:
                y = self.rng.randint(0, self.img_size)
                x1 = self.rng.randint(0, self.img_size // 2)
                x2 = self.rng.randint(x1 + 50, self.img_size)
                cv2.line(img, (x1, y), (x2, y), self.trace_color, trace_width)
            else:
                x = self.rng.randint(0, self.img_size)
                y1 = self.rng.randint(0, self.img_size // 2)
                y2 = self.rng.randint(y1 + 50, self.img_size)
                cv2.line(img, (x, y1), (x, y2), self.trace_color, trace_width)
        
        num_pads = self.rng.randint(10, 30)
        for _ in range(num_pads):
            x = self.rng.randint(50, self.img_size - 50)
            y = self.rng.randint(50, self.img_size - 50)
            pad_size = self.rng.randint(10, 30)
            
            cv2.rectangle(img, (x - pad_size // 2, y - pad_size // 2),
                         (x + pad_size // 2, y + pad_size // 2), self.solder_color, -1)
        
        return img

    def add_short_circuit(self, img: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        h, w = img.shape[:2]
        
        x1 = self.rng.randint(50, w - 50)
        y1 = self.rng.randint(50, h - 50)
        
        angle = self.rng.uniform(0, 2 * np.pi)
        length = self.rng.randint(20, 100)
        x2 = int(x1 + length * np.cos(angle))
        y2 = int(y1 + length * np.sin(angle))
        
        x2 = max(0, min(w - 1, x2))
        y2 = max(0, min(h - 1, y2))
        
        line_width = self.rng.randint(2, 6)
        
        cv2.line(img, (x1, y1), (x2, y2), self.trace_color, line_width)
        
        x_min = min(x1, x2)
        x_max = max(x1, x2)
        y_min = min(y1, y2)
        y_max = max(y1, y2)
        
        padding = 5
        bbox = (x_min - padding, y_min - padding, x_max + padding, y_max + padding)
        
        return img, bbox

    def add_open_circuit(self, img: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        h, w = img.shape[:2]
        
        x = self.rng.randint(50, w - 50)
        y = self.rng.randint(50, h - 50)
        is_horizontal = self.rng.choice([True, False])
        
        if is_horizontal:
            trace_length = self.rng.randint(30, 100)
            gap = self.rng.randint(5, 20)
            cv2.line(img, (x - trace_length // 2, y), (x - gap // 2, y), self.trace_color, self.rng.randint(3, 8))
            cv2.line(img, (x + gap // 2, y), (x + trace_length // 2, y), self.trace_color, self.rng.randint(3, 8))
            
            bbox = (x - trace_length // 2 - 5, y - 10, x + trace_length // 2 + 5, y + 10)
        else:
            trace_length = self.rng.randint(30, 100)
            gap = self.rng.randint(5, 20)
            cv2.line(img, (x, y - trace_length // 2), (x, y - gap // 2), self.trace_color, self.rng.randint(3, 8))
            cv2.line(img, (x, y + gap // 2), (x, y + trace_length // 2), self.trace_color, self.rng.randint(3, 8))
            
            bbox = (x - 10, y - trace_length // 2 - 5, x + 10, y + trace_length // 2 + 5)
        
        return img, bbox

    def add_missing_solder(self, img: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        h, w = img.shape[:2]
        
        x = self.rng.randint(50, w - 50)
        y = self.rng.randint(50, h - 50)
        pad_size = self.rng.randint(15, 30)
        
        x1 = self.rng.randint(max(0, x - 100), x - 20)
        x2 = self.rng.randint(x + 20, min(w - 1, x + 100))
        cv2.line(img, (x1, y), (x2, y), self.trace_color, self.rng.randint(2, 5))
        
        bbox = (x - pad_size // 2, y - pad_size // 2, x + pad_size // 2, y + pad_size // 2)
        
        return img, bbox

    def generate_defect_image(self, num_defects: int = None) -> Tuple[np.ndarray, List[Dict]]:
        if num_defects is None:
            num_defects = self.rng.randint(1, 5)
        
        img = self.generate_pcb_background()
        defects = []
        
        for _ in range(num_defects):
            defect_type = self.rng.choice(self.defect_types)
            
            if defect_type == 0:  # 短路
                img, bbox = self.add_short_circuit(img)
            elif defect_type == 1:  # 断路
                img, bbox = self.add_open_circuit(img)
            else:  # 焊点缺失
                img, bbox = self.add_missing_solder(img)
            
            defects.append({
                'type': defect_type,
                'bbox': bbox
            })
        
        return img, defects

    def generate_dataset(self, output_dir: str, num_images: int = 1000) -> None:
        output_path = Path(output_dir)
        images_dir = output_path / 'images'
        labels_dir = output_path / 'labels'
        
        images_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Generating {num_images} synthetic images...")
        
        for i in range(num_images):
            img, defects = self.generate_defect_image()
            
            img_name = f"synthetic_{i:06d}.jpg"
            cv2.imwrite(str(images_dir / img_name), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            
            label_name = f"synthetic_{i:06d}.txt"
            with open(labels_dir / label_name, 'w') as f:
                for defect in defects:
                    x1, y1, x2, y2 = defect['bbox']
                    
                    x_center = (x1 + x2) / 2 / self.img_size
                    y_center = (y1 + y2) / 2 / self.img_size
                    width = (x2 - x1) / self.img_size
                    height = (y2 - y1) / self.img_size
                    
                    f.write(f"{defect['type']} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
            
            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1}/{num_images} images")
        
        print(f"Dataset generated successfully at {output_dir}")

    def visualize_defects(self, img: np.ndarray, defects: List[Dict]) -> np.ndarray:
        vis_img = img.copy()
        
        for defect in defects:
            x1, y1, x2, y2 = defect['bbox']
            defect_type = defect['type']
            
            if defect_type == 0:
                color = (0, 0, 255)  # 红色 - 短路
                label = "Short"
            elif defect_type == 1:
                color = (255, 0, 0)  # 蓝色 - 断路
                label = "Open"
            else:
                color = (0, 255, 0)  # 绿色 - 焊点缺失
                label = "Missing Solder"
            
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
            
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(vis_img, (x1, y1 - label_size[1] - 10), 
                         (x1 + label_size[0], y1), color, -1)
            cv2.putText(vis_img, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return vis_img


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Generate synthetic PCB defect dataset')
    parser.add_argument('--output_dir', type=str, default='./datasets/synthetic', 
                        help='Output directory for synthetic dataset')
    parser.add_argument('--num_images', type=int, default=1000, 
                        help='Number of synthetic images to generate')
    parser.add_argument('--img_size', type=int, default=640, 
                        help='Image size for synthetic images')
    parser.add_argument('--visualize', action='store_true', 
                        help='Visualize some generated images')
    
    args = parser.parse_args()
    
    generator = SyntheticDefectGenerator(img_size=args.img_size)
    generator.generate_dataset(args.output_dir, args.num_images)
    
    if args.visualize:
        import matplotlib.pyplot as plt
        
        print("\nVisualizing sample images...")
        num_samples = 5
        fig, axes = plt.subplots(1, num_samples, figsize=(20, 4))
        
        for i in range(num_samples):
            img, defects = generator.generate_defect_image()
            vis_img = generator.visualize_defects(img, defects)
            
            axes[i].imshow(vis_img)
            axes[i].set_title(f"Sample {i+1}: {len(defects)} defects")
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.savefig(Path(args.output_dir) / 'samples.png')
        print(f"Sample visualization saved to {Path(args.output_dir) / 'samples.png'}")
