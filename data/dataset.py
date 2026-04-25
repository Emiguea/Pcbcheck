import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import glob

class PCBDefectDataset(Dataset):
    def __init__(self, data_dir, img_size=640, augment=True, hyp=None, seed=42):
        self.img_size = img_size
        self.augment = augment
        self.hyp = hyp if hyp is not None else {}
        self.seed = seed
        
        self.np_rng = np.random.RandomState(seed)
        
        self.img_files = []
        self.label_files = []
        
        img_dir = Path(data_dir) / 'images'
        label_dir = Path(data_dir) / 'labels'
        
        for img_path in glob.glob(str(img_dir / '*.jpg')) + glob.glob(str(img_dir / '*.png')):
            self.img_files.append(img_path)
            label_path = label_dir / (Path(img_path).stem + '.txt')
            self.label_files.append(str(label_path))
        
        self.n = len(self.img_files)
        print(f'Loaded {self.n} images from {data_dir}')
    
    def __len__(self):
        return self.n
    
    def __getitem__(self, index):
        index = index % self.n
        
        img_path = self.img_files[index]
        label_path = self.label_files[index]
        
        img = cv2.imread(img_path)
        if img is None:
            raise ValueError(f'Could not read image: {img_path}')
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        labels = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.read().strip().splitlines():
                    if line:
                        parts = list(map(float, line.split()))
                        if len(parts) == 5:
                            labels.append(parts)
        
        labels = np.array(labels) if labels else np.zeros((0, 5))
        
        if self.augment:
            img, labels = self.augment_image(img, labels)
        
        img, ratio, pad = self.letterbox(img, self.img_size)
        
        img = img.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB
        img = np.ascontiguousarray(img)
        img = torch.from_numpy(img).float() / 255.0
        
        if len(labels):
            labels[:, 1:5] = self.xywhn2xyxy(labels[:, 1:5], img.shape[1], img.shape[2])
            labels[:, 1:5] = self.xyxy2xywhn(labels[:, 1:5], img.shape[1], img.shape[2])
        
        labels_out = torch.zeros((len(labels), 6))
        if len(labels):
            labels_out[:, 1:] = torch.from_numpy(labels)
        
        return img, labels_out, img_path, (ratio, pad)
    
    def letterbox(self, img, new_shape=640, color=(114, 114, 114), auto=True, scaleFill=False, scaleup=True):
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
    
    def augment_image(self, img, labels):
        hyp = self.hyp
        
        if self.np_rng.random() < hyp.get('fliplr', 0.5):
            img = np.fliplr(img)
            if len(labels):
                labels[:, 1] = 1 - labels[:, 1]
        
        if self.np_rng.random() < hyp.get('flipud', 0.0):
            img = np.flipud(img)
            if len(labels):
                labels[:, 2] = 1 - labels[:, 2]
        
        hsv_h = hyp.get('hsv_h', 0.015)
        hsv_s = hyp.get('hsv_s', 0.7)
        hsv_v = hyp.get('hsv_v', 0.4)
        
        if hsv_h or hsv_s or hsv_v:
            r = self.np_rng.uniform(-1, 1, 3) * [hsv_h, hsv_s, hsv_v] + 1
            hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_RGB2HSV))
            dtype = img.dtype
            
            x = np.arange(0, 256, dtype=r.dtype)
            lut_hue = ((x * r[0]) % 180).astype(dtype)
            lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
            lut_val = np.clip(x * r[2], 0, 255).astype(dtype)
            
            img_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
            img = cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)
        
        return img, labels
    
    @staticmethod
    def xywhn2xyxy(x, w=640, h=640, padw=0, padh=0):
        y = np.copy(x)
        y[:, 0] = w * (x[:, 0] - x[:, 2] / 2) + padw
        y[:, 1] = h * (x[:, 1] - x[:, 3] / 2) + padh
        y[:, 2] = w * (x[:, 0] + x[:, 2] / 2) + padw
        y[:, 3] = h * (x[:, 1] + x[:, 3] / 2) + padh
        return y
    
    @staticmethod
    def xyxy2xywhn(x, w=640, h=640, clip=False):
        if clip:
            x[:, 0] = x[:, 0].clip(0, w)
            x[:, 1] = x[:, 1].clip(0, h)
            x[:, 2] = x[:, 2].clip(0, w)
            x[:, 3] = x[:, 3].clip(0, h)
        y = np.copy(x)
        y[:, 0] = ((x[:, 0] + x[:, 2]) / 2) / w
        y[:, 1] = ((x[:, 1] + x[:, 3]) / 2) / h
        y[:, 2] = (x[:, 2] - x[:, 0]) / w
        y[:, 3] = (x[:, 3] - x[:, 1]) / h
        return y


def collate_fn(batch):
    img, label, path, shapes = zip(*batch)
    for i, l in enumerate(label):
        l[:, 0] = i
    return torch.stack(img, 0), torch.cat(label, 0), path, shapes
