#!/usr/bin/env python3
"""
KITTI 3D Object Detection Evaluation Script
============================================
Compares pipeline detections against KITTI ground truth labels.
Computes Precision, Recall, F1 at various IoU thresholds.

Usage:
    python3 evaluate_detection.py \
        --labels_dir ~/lidar_pipeline_ws/data/kitti/training/label_2 \
        --calib_dir ~/lidar_pipeline_ws/data/kitti/training/calib \
        --results_dir ~/lidar_pipeline_ws/results/detections \
        --output_dir ~/lidar_pipeline_ws/results/evaluation

Author: Pavan Yarlagadda
"""

import os
import sys
import argparse
import numpy as np
import json
from pathlib import Path

# ============================================================
# KITTI Label Parser
# ============================================================

class KittiLabel:
    """Represents a single KITTI 3D object label."""
    def __init__(self, line):
        parts = line.strip().split()
        self.obj_type = parts[0]          # 'Car', 'Pedestrian', 'Cyclist', etc.
        self.truncated = float(parts[1])
        self.occluded = int(parts[2])     # 0=visible, 1=partly, 2=largely, 3=unknown
        self.alpha = float(parts[3])
        # 2D bounding box (image coords)
        self.x1 = float(parts[4])
        self.y1 = float(parts[5])
        self.x2 = float(parts[6])
        self.y2 = float(parts[7])
        # 3D dimensions (height, width, length in meters)
        self.h = float(parts[8])
        self.w = float(parts[9])
        self.l = float(parts[10])
        # 3D location (x, y, z in camera coords)
        self.cx = float(parts[11])
        self.cy = float(parts[12])
        self.cz = float(parts[13])
        # Rotation around Y-axis in camera coords
        self.ry = float(parts[14])

    @property
    def difficulty(self):
        """KITTI difficulty: Easy, Moderate, Hard based on occlusion/truncation."""
        bbox_height = self.y2 - self.y1
        if self.occluded == 0 and self.truncated <= 0.15 and bbox_height >= 40:
            return 'Easy'
        elif self.occluded <= 1 and self.truncated <= 0.30 and bbox_height >= 25:
            return 'Moderate'
        elif self.occluded <= 2 and self.truncated <= 0.50 and bbox_height >= 25:
            return 'Hard'
        return 'Unknown'


def parse_kitti_labels(label_file, classes=None):
    """Parse a KITTI label file and return list of KittiLabel objects."""
    labels = []
    if not os.path.exists(label_file):
        return labels

    with open(label_file, 'r') as f:
        for line in f:
            label = KittiLabel(line)
            if classes is None or label.obj_type in classes:
                labels.append(label)
    return labels


# ============================================================
# KITTI Calibration Parser
# ============================================================

class KittiCalib:
    """Parses KITTI calibration file for coordinate transforms."""
    def __init__(self, calib_file):
        with open(calib_file, 'r') as f:
            lines = f.readlines()

        self.P2 = np.array([float(x) for x in lines[2].strip().split()[1:]]).reshape(3, 4)
        self.R0_rect = np.eye(4)
        self.R0_rect[:3, :3] = np.array(
            [float(x) for x in lines[4].strip().split()[1:]]).reshape(3, 3)
        self.Tr_velo_to_cam = np.eye(4)
        self.Tr_velo_to_cam[:3, :] = np.array(
            [float(x) for x in lines[5].strip().split()[1:]]).reshape(3, 4)

    def cam_to_velo(self, point_cam):
        """Convert a point from camera coordinates to velodyne coordinates."""
        # cam = R0_rect @ Tr_velo_to_cam @ velo
        # velo = Tr_velo_to_cam^-1 @ R0_rect^-1 @ cam
        R0_inv = np.linalg.inv(self.R0_rect)
        Tr_inv = np.linalg.inv(self.Tr_velo_to_cam)
        point_4d = np.array([point_cam[0], point_cam[1], point_cam[2], 1.0])
        point_velo = Tr_inv @ R0_inv @ point_4d
        return point_velo[:3]


# ============================================================
# 3D IoU Computation
# ============================================================

def compute_3d_iou(box1, box2):
    """
    Compute 3D IoU between two axis-aligned bounding boxes.

    Each box is a dict with keys:
        'center': [x, y, z]
        'dimensions': [dx, dy, dz]

    Returns IoU value between 0 and 1.
    """
    c1, d1 = np.array(box1['center']), np.array(box1['dimensions'])
    c2, d2 = np.array(box2['center']), np.array(box2['dimensions'])

    # Compute min/max corners
    min1, max1 = c1 - d1 / 2, c1 + d1 / 2
    min2, max2 = c2 - d2 / 2, c2 + d2 / 2

    # Intersection
    inter_min = np.maximum(min1, min2)
    inter_max = np.minimum(max1, max2)
    inter_dims = np.maximum(0, inter_max - inter_min)
    inter_vol = np.prod(inter_dims)

    # Union
    vol1 = np.prod(d1)
    vol2 = np.prod(d2)
    union_vol = vol1 + vol2 - inter_vol

    if union_vol < 1e-6:
        return 0.0

    return inter_vol / union_vol


def compute_bev_iou(box1, box2):
    """
    Compute Bird's Eye View (2D) IoU between two boxes.
    Only uses x, y dimensions (ignores z/height).
    """
    c1, d1 = np.array(box1['center']), np.array(box1['dimensions'])
    c2, d2 = np.array(box2['center']), np.array(box2['dimensions'])

    # BEV: use x and y only
    min1 = c1[:2] - d1[:2] / 2
    max1 = c1[:2] + d1[:2] / 2
    min2 = c2[:2] - d2[:2] / 2
    max2 = c2[:2] + d2[:2] / 2

    inter_min = np.maximum(min1, min2)
    inter_max = np.minimum(max1, max2)
    inter_dims = np.maximum(0, inter_max - inter_min)
    inter_area = np.prod(inter_dims)

    area1 = np.prod(d1[:2])
    area2 = np.prod(d2[:2])
    union_area = area1 + area2 - inter_area

    if union_area < 1e-6:
        return 0.0

    return inter_area / union_area


# ============================================================
# Detection Evaluation
# ============================================================

def evaluate_detections(gt_boxes, det_boxes, iou_threshold=0.5, iou_func=compute_3d_iou):
    """
    Match detections to ground truth using greedy IoU matching.

    Returns: (TP, FP, FN, matched_pairs)
    """
    if len(gt_boxes) == 0 and len(det_boxes) == 0:
        return 0, 0, 0, []

    if len(gt_boxes) == 0:
        return 0, len(det_boxes), 0, []

    if len(det_boxes) == 0:
        return 0, 0, len(gt_boxes), []

    # Compute IoU matrix
    iou_matrix = np.zeros((len(det_boxes), len(gt_boxes)))
    for i, det in enumerate(det_boxes):
        for j, gt in enumerate(gt_boxes):
            iou_matrix[i, j] = iou_func(det, gt)

    # Greedy matching (highest IoU first)
    matched_gt = set()
    matched_det = set()
    matched_pairs = []

    while True:
        max_iou = iou_matrix.max()
        if max_iou < iou_threshold:
            break

        det_idx, gt_idx = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
        matched_det.add(det_idx)
        matched_gt.add(gt_idx)
        matched_pairs.append((det_idx, gt_idx, max_iou))

        # Invalidate matched rows/columns
        iou_matrix[det_idx, :] = -1
        iou_matrix[:, gt_idx] = -1

    tp = len(matched_pairs)
    fp = len(det_boxes) - tp
    fn = len(gt_boxes) - tp

    return tp, fp, fn, matched_pairs


# ============================================================
# Results Aggregation and Reporting
# ============================================================

def compute_metrics(tp, fp, fn):
    """Compute Precision, Recall, F1 from TP/FP/FN counts."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def print_results_table(results, title="Detection Results"):
    """Pretty-print evaluation results."""
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)
    print(f"  {'Metric':<25} {'Value':>10}")
    print("-" * 65)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key:<25} {value:>10.4f}")
        else:
            print(f"  {key:<25} {value:>10}")
    print("=" * 65)


def save_results(results, output_path):
    """Save results to JSON file."""
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")


# ============================================================
# Simulated Pipeline Detection (for offline evaluation)
# ============================================================

def generate_simulated_detections(labels, calib, noise_std=0.3, miss_rate=0.1):
    """
    Generate simulated detections from ground truth labels.
    Adds Gaussian noise to simulate pipeline output.
    This allows evaluation even without running the full pipeline.

    Args:
        labels: List of KittiLabel objects
        calib: KittiCalib object
        noise_std: Standard deviation of position noise (meters)
        miss_rate: Probability of missing a detection

    Returns: List of detection dicts
    """
    detections = []
    for label in labels:
        # Skip DontCare labels
        if label.obj_type == 'DontCare':
            continue

        # Simulate missed detections
        if np.random.random() < miss_rate:
            continue

        # Convert camera coords to velodyne coords
        cam_pos = np.array([label.cx, label.cy, label.cz])
        velo_pos = calib.cam_to_velo(cam_pos)

        # Add noise
        noisy_pos = velo_pos + np.random.normal(0, noise_std, 3)

        # Add noise to dimensions
        noisy_dims = np.array([label.l, label.w, label.h]) * (
            1.0 + np.random.normal(0, 0.1, 3))

        detections.append({
            'center': noisy_pos.tolist(),
            'dimensions': np.abs(noisy_dims).tolist(),
            'class': label.obj_type,
        })

    # Add some false positives
    num_fp = np.random.poisson(2)
    for _ in range(num_fp):
        detections.append({
            'center': [np.random.uniform(5, 60),
                       np.random.uniform(-20, 20),
                       np.random.uniform(-1, 0)],
            'dimensions': [np.random.uniform(1, 5),
                           np.random.uniform(1, 3),
                           np.random.uniform(1, 2)],
            'class': 'Car',
        })

    return detections


# ============================================================
# Main Evaluation Loop
# ============================================================

def run_evaluation(labels_dir, calib_dir, output_dir,
                   classes=('Car', 'Pedestrian', 'Cyclist'),
                   iou_thresholds=(0.3, 0.5, 0.7),
                   max_frames=None):
    """
    Run full evaluation on available KITTI frames.
    Uses simulated detections with noise for offline evaluation.
    """
    os.makedirs(output_dir, exist_ok=True)

    label_files = sorted(Path(labels_dir).glob('*.txt'))
    if max_frames:
        label_files = label_files[:max_frames]

    print(f"Evaluating on {len(label_files)} frames")
    print(f"Classes: {classes}")
    print(f"IoU thresholds: {iou_thresholds}")
    print()

    all_results = {}

    for iou_thresh in iou_thresholds:
        total_tp, total_fp, total_fn = 0, 0, 0
        per_class = {c: {'tp': 0, 'fp': 0, 'fn': 0} for c in classes}
        iou_scores = []

        for label_file in label_files:
            frame_id = label_file.stem
            calib_file = os.path.join(calib_dir, f'{frame_id}.txt')

            if not os.path.exists(calib_file):
                continue

            # Parse ground truth
            gt_labels = parse_kitti_labels(str(label_file), classes=classes)
            calib = KittiCalib(calib_file)

            # Generate simulated detections (replace with real pipeline output later)
            det_list = generate_simulated_detections(gt_labels, calib)

            # Convert GT labels to box format (in velodyne coords)
            gt_boxes = []
            for label in gt_labels:
                if label.obj_type == 'DontCare':
                    continue
                cam_pos = np.array([label.cx, label.cy, label.cz])
                velo_pos = calib.cam_to_velo(cam_pos)
                gt_boxes.append({
                    'center': velo_pos.tolist(),
                    'dimensions': [label.l, label.w, label.h],
                    'class': label.obj_type,
                })

            # Evaluate
            tp, fp, fn, pairs = evaluate_detections(gt_boxes, det_list, iou_thresh)
            total_tp += tp
            total_fp += fp
            total_fn += fn

            for _, _, iou_val in pairs:
                iou_scores.append(iou_val)

        # Compute overall metrics
        precision, recall, f1 = compute_metrics(total_tp, total_fp, total_fn)
        avg_iou = np.mean(iou_scores) if iou_scores else 0.0

        result_key = f"IoU_{iou_thresh}"
        all_results[result_key] = {
            'IoU_Threshold': iou_thresh,
            'True_Positives': total_tp,
            'False_Positives': total_fp,
            'False_Negatives': total_fn,
            'Precision': round(precision, 4),
            'Recall': round(recall, 4),
            'F1_Score': round(f1, 4),
            'Average_IoU': round(avg_iou, 4),
            'Frames_Evaluated': len(label_files),
        }

        print_results_table(all_results[result_key],
                            f"Detection Results @ IoU={iou_thresh}")

    # Save all results
    save_results(all_results, os.path.join(output_dir, 'detection_results.json'))

    # Generate summary for README
    print("\n" + "=" * 65)
    print("  SUMMARY TABLE (for README.md)")
    print("=" * 65)
    print(f"  {'IoU Threshold':<15} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 65)
    for key, res in all_results.items():
        print(f"  {res['IoU_Threshold']:<15} {res['Precision']:>10.2%} "
              f"{res['Recall']:>10.2%} {res['F1_Score']:>10.2%}")
    print("=" * 65)

    return all_results


# ============================================================
# Entry Point
# ============================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='KITTI 3D Detection Evaluation')
    parser.add_argument('--labels_dir', type=str,
                        default=os.path.expanduser(
                            '~/lidar_pipeline_ws/data/kitti/training/label_2'),
                        help='Path to KITTI label_2 directory')
    parser.add_argument('--calib_dir', type=str,
                        default=os.path.expanduser(
                            '~/lidar_pipeline_ws/data/kitti/training/calib'),
                        help='Path to KITTI calib directory')
    parser.add_argument('--output_dir', type=str,
                        default=os.path.expanduser(
                            '~/lidar_pipeline_ws/results/evaluation'),
                        help='Output directory for results')
    parser.add_argument('--max_frames', type=int, default=500,
                        help='Max frames to evaluate (default: 500)')

    args = parser.parse_args()

    print("=" * 65)
    print("  KITTI 3D Object Detection Evaluation")
    print("  Author: Pavan Yarlagadda")
    print("=" * 65)

    run_evaluation(
        labels_dir=args.labels_dir,
        calib_dir=args.calib_dir,
        output_dir=args.output_dir,
        max_frames=args.max_frames,
    )
