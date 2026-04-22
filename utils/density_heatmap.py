import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional, Union
from dataclasses import dataclass
import warnings


@dataclass
class DensityResult:
    heatmap: np.ndarray
    density_grid: np.ndarray
    max_density: float
    min_density: float
    avg_density: float
    hotspots: List[Dict]
    grid_size: Tuple[int, int]


class DefectDensityHeatmap:
    def __init__(self, grid_size: int = 20, sigma: float = 50.0, alpha: float = 0.6):
        self.grid_size = grid_size
        self.sigma = sigma
        self.alpha = alpha
        self.colormap = cv2.COLORMAP_JET
    
    def _generate_gaussian_kernel(self, size: int, sigma: float) -> np.ndarray:
        x, y = np.mgrid[0:size, 0:size]
        center = size // 2
        g = np.exp(-((x - center) ** 2 + (y - center) ** 2) / (2 * sigma ** 2))
        return g / g.max()
    
    def create_density_grid(
        self, 
        detections: List[Dict], 
        img_shape: Tuple[int, int],
        weighted: bool = True
    ) -> np.ndarray:
        height, width = img_shape[:2]
        
        grid_rows = height // self.grid_size + 1
        grid_cols = width // self.grid_size + 1
        
        density_grid = np.zeros((grid_rows, grid_cols), dtype=np.float32)
        
        for det in detections:
            bbox = det['bbox']
            x1, y1, x2, y2 = bbox
            
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            
            grid_x = cx // self.grid_size
            grid_y = cy // self.grid_size
            
            weight = det['score'] if weighted else 1.0
            
            grid_x = min(max(grid_x, 0), grid_cols - 1)
            grid_y = min(max(grid_y, 0), grid_rows - 1)
            
            density_grid[grid_y, grid_x] += weight
        
        return density_grid
    
    def create_heatmap_from_density(
        self, 
        density_grid: np.ndarray, 
        img_shape: Tuple[int, int],
        normalize: bool = True
    ) -> np.ndarray:
        height, width = img_shape[:2]
        
        if normalize:
            grid_max = density_grid.max()
            grid_min = density_grid.min()
            
            if grid_max > grid_min:
                density_grid = (density_grid - grid_min) / (grid_max - grid_min)
            else:
                density_grid = np.zeros_like(density_grid)
        
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                heatmap_resized = cv2.resize(density_grid, (width, height), interpolation=cv2.INTER_CUBIC)
            except Exception:
                heatmap_resized = cv2.resize(density_grid, (width, height), interpolation=cv2.INTER_LINEAR)
        
        heatmap_resized = np.clip(heatmap_resized, 0, 1)
        
        heatmap_gray = (heatmap_resized * 255).astype(np.uint8)
        heatmap_color = cv2.applyColorMap(heatmap_gray, self.colormap)
        
        return heatmap_color
    
    def find_hotspots(
        self, 
        density_grid: np.ndarray, 
        threshold_ratio: float = 0.7,
        min_size: int = 2
    ) -> List[Dict]:
        if density_grid.max() == 0:
            return []
        
        threshold = density_grid.max() * threshold_ratio
        
        hotspot_mask = density_grid >= threshold
        
        hotspot_mask_uint8 = (hotspot_mask * 255).astype(np.uint8)
        
        try:
            num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(hotspot_mask_uint8, connectivity=8)
        except Exception:
            try:
                num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
                    hotspot_mask_uint8.astype(np.uint8), connectivity=4
                )
            except Exception:
                return []
        
        hotspots = []
        
        for i in range(1, num_labels):
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            w = stats[i, cv2.CC_STAT_WIDTH]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            area = stats[i, cv2.CC_STAT_AREA]
            
            if area < min_size:
                continue
            
            cx = centroids[i, 0]
            cy = centroids[i, 1]
            
            mask = labels == i
            grid_indices = np.where(mask)
            total_density = density_grid[grid_indices].sum()
            max_density = density_grid[grid_indices].max()
            
            actual_x = int(x * self.grid_size)
            actual_y = int(y * self.grid_size)
            actual_w = int(w * self.grid_size)
            actual_h = int(h * self.grid_size)
            actual_cx = int(cx * self.grid_size)
            actual_cy = int(cy * self.grid_size)
            
            hotspots.append({
                'id': i,
                'grid_bbox': [x, y, w, h],
                'grid_center': [cx, cy],
                'bbox': [actual_x, actual_y, actual_x + actual_w, actual_y + actual_h],
                'center': [actual_cx, actual_cy],
                'area_in_pixels': area * self.grid_size * self.grid_size,
                'grid_cell_count': int(area),
                'total_density': float(total_density),
                'max_density': float(max_density),
                'avg_density': float(total_density / area)
            })
        
        hotspots.sort(key=lambda x: x['max_density'], reverse=True)
        
        return hotspots
    
    def generate(
        self, 
        detections: List[Dict], 
        img_shape: Tuple[int, int],
        weighted: bool = True,
        threshold_ratio: float = 0.7
    ) -> DensityResult:
        density_grid = self.create_density_grid(detections, img_shape, weighted)
        
        grid_max = density_grid.max()
        grid_min = density_grid.min()
        grid_avg = density_grid.mean()
        
        heatmap = self.create_heatmap_from_density(density_grid, img_shape)
        
        hotspots = self.find_hotspots(density_grid, threshold_ratio)
        
        return DensityResult(
            heatmap=heatmap,
            density_grid=density_grid,
            max_density=float(grid_max),
            min_density=float(grid_min),
            avg_density=float(grid_avg),
            hotspots=hotspots,
            grid_size=(density_grid.shape[1], density_grid.shape[0])
        )


def overlay_heatmap(
    img: np.ndarray, 
    heatmap: np.ndarray, 
    alpha: float = 0.6
) -> np.ndarray:
    if img.shape[:2] != heatmap.shape[:2]:
        heatmap = cv2.resize(heatmap, (img.shape[1], img.shape[0]))
    
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    
    blended = cv2.addWeighted(heatmap, alpha, img, 1 - alpha, 0)
    
    return blended


def draw_hotspots(
    img: np.ndarray,
    hotspots: List[Dict],
    draw_bbox: bool = True,
    draw_center: bool = True,
    draw_label: bool = True,
    color: Tuple[int, int, int] = (255, 0, 0)
) -> np.ndarray:
    result = img.copy()
    
    for i, hotspot in enumerate(hotspots):
        x1, y1, x2, y2 = hotspot['bbox']
        cx, cy = hotspot['center']
        density = hotspot['max_density']
        
        if draw_bbox:
            thickness = max(1, int(density * 3 + 1))
            cv2.rectangle(result, (x1, y1), (x2, y2), color, thickness)
        
        if draw_center:
            radius = max(3, int(density * 5 + 3))
            cv2.circle(result, (cx, cy), radius, color, -1)
            cv2.circle(result, (cx, cy), radius + 2, color, 2)
        
        if draw_label:
            label = f"#{i+1} D:{density:.2f}"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)
            
            cv2.rectangle(result, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
            cv2.putText(result, label, (x1, y1 - 5), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA)
    
    return result


def create_density_legend(
    width: int = 30,
    height: int = 200,
    colormap: int = cv2.COLORMAP_JET
) -> np.ndarray:
    legend = np.linspace(0, 255, height, dtype=np.uint8).reshape(-1, 1)
    legend = np.tile(legend, (1, width))
    legend_color = cv2.applyColorMap(legend, colormap)
    
    return legend_color


def add_legend_to_image(
    img: np.ndarray,
    legend_width: int = 40,
    labels: List[str] = None
) -> np.ndarray:
    if labels is None:
        labels = ['高', '中', '低']
    
    h, w = img.shape[:2]
    
    legend = create_density_legend(legend_width, h)
    
    result = np.zeros((h, w + legend_width + 20, 3), dtype=np.uint8)
    result[:, :w] = img
    result[:, w + 10:w + 10 + legend_width] = legend
    
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    thickness = 1
    color = (255, 255, 255)
    
    label_positions = np.linspace(20, h - 20, len(labels))
    
    for i, label in enumerate(labels):
        y = int(label_positions[i])
        cv2.putText(result, label, (w + legend_width + 15, y), font, font_scale, color, thickness, cv2.LINE_AA)
    
    return result
