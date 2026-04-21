import numpy as np
from pathlib import Path
import glob


def load_dataset_labels(data_dir):
    labels = []
    label_dir = Path(data_dir) / 'labels'
    
    for label_path in glob.glob(str(label_dir / '*.txt')):
        with open(label_path, 'r') as f:
            for line in f.read().strip().splitlines():
                if line:
                    parts = list(map(float, line.split()))
                    if len(parts) == 5:
                        labels.append([parts[3], parts[4]])
    
    return np.array(labels)


def iou(box, clusters):
    x = np.minimum(clusters[:, 0], box[0])
    y = np.minimum(clusters[:, 1], box[1])
    
    intersection = x * y
    box_area = box[0] * box[1]
    cluster_area = clusters[:, 0] * clusters[:, 1]
    
    iou_ = intersection / (box_area + cluster_area - intersection)
    
    return iou_


def avg_iou(boxes, clusters):
    return np.mean([np.max(iou(boxes[i], clusters)) for i in range(boxes.shape[0])])


def kmeans(boxes, k, dist=np.median):
    rows = boxes.shape[0]
    
    distances = np.empty((rows, k))
    last_clusters = np.zeros((rows,))
    
    np.random.seed()
    
    clusters = boxes[np.random.choice(rows, k, replace=False)]
    
    while True:
        for row in range(rows):
            distances[row] = 1 - iou(boxes[row], clusters)
        
        nearest_clusters = np.argmin(distances, axis=1)
        
        if (last_clusters == nearest_clusters).all():
            break
        
        for cluster in range(k):
            clusters[cluster] = dist(boxes[nearest_clusters == cluster], axis=0)
        
        last_clusters = nearest_clusters
    
    return clusters


def generate_anchors(data_dir, k=9, img_size=640):
    print(f'Loading labels from {data_dir}...')
    labels = load_dataset_labels(data_dir)
    
    if len(labels) == 0:
        print('No labels found! Using default anchors.')
        default_anchors = np.array([
            [10, 13], [16, 30], [33, 23],
            [30, 61], [62, 45], [59, 119],
            [116, 90], [156, 198], [373, 326]
        ])
        return default_anchors
    
    print(f'Found {len(labels)} labels')
    
    labels = labels * img_size
    
    print('Running K-means clustering...')
    anchors = kmeans(labels, k)
    
    areas = anchors[:, 0] * anchors[:, 1]
    sorted_indices = np.argsort(areas)
    anchors = anchors[sorted_indices]
    
    anchors = anchors.astype(np.int32)
    
    avg_iou_score = avg_iou(labels, anchors)
    print(f'Average IOU: {avg_iou_score:.4f}')
    print(f'Generated anchors: {anchors.tolist()}')
    
    return anchors


def get_anchor_groups(anchors, img_size=640):
    stride = [8, 16, 32]
    num_anchors_per_level = 3
    
    anchor_groups = []
    for i, s in enumerate(stride):
        start_idx = i * num_anchors_per_level
        end_idx = start_idx + num_anchors_per_level
        level_anchors = anchors[start_idx:end_idx]
        anchor_groups.append(level_anchors)
    
    return anchor_groups
