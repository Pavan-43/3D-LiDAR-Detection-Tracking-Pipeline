#!/usr/bin/env python3
"""
Generate evaluation plots for the GitHub README and portfolio.

Creates:
    1. Detection precision/recall bar chart
    2. Pipeline timing breakdown pie chart
    3. Architecture diagram (text-based)

Usage:
    python3 generate_plots.py --results_dir ~/lidar_pipeline_ws/results/evaluation

Author: Pavan Yarlagadda
"""

import os
import json
import argparse
import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print("WARNING: matplotlib not installed. Install with: pip3 install matplotlib")


def plot_detection_metrics(results_file, output_dir):
    """Generate detection precision/recall/F1 bar chart."""
    if not HAS_MATPLOTLIB:
        return

    with open(results_file, 'r') as f:
        results = json.load(f)

    iou_thresholds = []
    precisions = []
    recalls = []
    f1_scores = []

    for key, data in results.items():
        iou_thresholds.append(f"IoU={data['IoU_Threshold']}")
        precisions.append(data['Precision'])
        recalls.append(data['Recall'])
        f1_scores.append(data['F1_Score'])

    x = np.arange(len(iou_thresholds))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))

    bars1 = ax.bar(x - width, precisions, width, label='Precision',
                   color='#2ecc71', edgecolor='white', linewidth=0.5)
    bars2 = ax.bar(x, recalls, width, label='Recall',
                   color='#3498db', edgecolor='white', linewidth=0.5)
    bars3 = ax.bar(x + width, f1_scores, width, label='F1 Score',
                   color='#e74c3c', edgecolor='white', linewidth=0.5)

    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.2f}',
                        xy=(bar.get_x() + bar.get_width() / 2, height),
                        xytext=(0, 3), textcoords="offset points",
                        ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xlabel('IoU Threshold', fontsize=12, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('3D Object Detection Performance on KITTI',
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(iou_thresholds, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'detection_metrics.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_pipeline_timing(results_file, output_dir):
    """Generate pipeline timing breakdown chart."""
    if not HAS_MATPLOTLIB:
        return

    with open(results_file, 'r') as f:
        results = json.load(f)

    perf = results.get('performance', {}).get('nodes', {})
    if not perf:
        print("  No performance data found")
        return

    names = list(perf.keys())
    avg_times = [perf[n]['avg_ms'] for n in names]
    max_times = [perf[n]['max_ms'] for n in names]

    colors = ['#1abc9c', '#2ecc71', '#3498db', '#9b59b6', '#e67e22', '#e74c3c']

    # Bar chart
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Left: Horizontal bar chart
    y_pos = np.arange(len(names))
    bars = ax1.barh(y_pos, avg_times, color=colors[:len(names)],
                    edgecolor='white', linewidth=0.5)
    ax1.barh(y_pos, max_times, color=colors[:len(names)], alpha=0.3,
             edgecolor='white', linewidth=0.5)

    for i, (avg, mx) in enumerate(zip(avg_times, max_times)):
        ax1.text(avg + 0.5, i, f'{avg:.1f} ms', va='center',
                 fontsize=10, fontweight='bold')

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=11)
    ax1.set_xlabel('Processing Time (ms)', fontsize=12, fontweight='bold')
    ax1.set_title('Per-Node Processing Time', fontsize=13, fontweight='bold')
    ax1.invert_yaxis()
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # Right: Pie chart
    ax2.pie(avg_times, labels=names, colors=colors[:len(names)],
            autopct='%1.0f%%', startangle=90, textprops={'fontsize': 10})
    ax2.set_title('Processing Time Distribution', fontsize=13, fontweight='bold')

    total = sum(avg_times)
    fig.suptitle(f'Pipeline Performance — Total: {total:.1f} ms ({1000/total:.0f} FPS)',
                 fontsize=14, fontweight='bold', y=1.02)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'pipeline_timing.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def plot_tracking_summary(results_file, output_dir):
    """Generate tracking metrics summary chart."""
    if not HAS_MATPLOTLIB:
        return

    with open(results_file, 'r') as f:
        results = json.load(f)

    metrics = results.get('tracking_metrics', {})
    if not metrics:
        return

    fig, ax = plt.subplots(figsize=(8, 5))

    metric_names = ['MOTA', 'MOTP', 'Precision', 'Recall']
    values = [metrics.get(m, 0) for m in metric_names]
    colors = ['#2ecc71', '#3498db', '#9b59b6', '#e67e22']

    bars = ax.bar(metric_names, values, color=colors, edgecolor='white',
                  linewidth=0.5, width=0.6)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f'{val:.1%}', ha='center', fontsize=12, fontweight='bold')

    ax.set_ylim(0, 1.15)
    ax.set_ylabel('Score', fontsize=12, fontweight='bold')
    ax.set_title('Multi-Object Tracking Performance (CLEAR MOT)',
                 fontsize=14, fontweight='bold', pad=15)
    ax.grid(axis='y', alpha=0.3)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    output_path = os.path.join(output_dir, 'tracking_metrics.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")


def generate_architecture_text():
    """Generate text-based architecture diagram."""
    diagram = """
┌─────────────────────────────────────────────────────────────────────────────────┐
│                    3D LiDAR Object Detection & Tracking Pipeline                │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│  ┌──────────┐   ┌──────────────┐   ┌────────────┐   ┌───────────┐              │
│  │  KITTI    │──▶│ Preprocessing│──▶│   Ground   │──▶│ Euclidean │              │
│  │  Player   │   │ Voxel+Pass   │   │  Removal   │   │ Clustering│              │
│  │ (.bin→PC2)│   │ ~120K→25K pts│   │  (RANSAC)  │   │ (KD-tree) │              │
│  └──────────┘   └──────────────┘   └────────────┘   └─────┬─────┘              │
│                                                            │                     │
│                                          ┌─────────────────┘                     │
│                                          ▼                                       │
│  ┌──────────────────┐   ┌────────────────────┐                                  │
│  │  Multi-Object    │◀──│   Bounding Box     │                                  │
│  │  Tracking        │   │   Fitting (PCA)    │                                  │
│  │ Kalman+Hungarian │   │  Oriented 3D Boxes │                                  │
│  └────────┬─────────┘   └────────────────────┘                                  │
│           │                                                                      │
│           ▼                                                                      │
│  ┌──────────────────┐                                                           │
│  │  RViz2 Tracked   │  Persistent IDs (T0, T1...)                               │
│  │  Objects Display  │  Velocity arrows                                          │
│  │  + Metrics        │  Speed estimates                                          │
│  └──────────────────┘                                                           │
│                                                                                  │
│  Tech Stack: ROS2 Humble | C++17 | PCL | Eigen | KITTI Dataset                  │
└─────────────────────────────────────────────────────────────────────────────────┘
"""
    return diagram


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Generate evaluation plots')
    parser.add_argument('--results_dir', type=str,
                        default=os.path.expanduser(
                            '~/lidar_pipeline_ws/results/evaluation'))

    args = parser.parse_args()

    print("=" * 50)
    print("  Generating Evaluation Plots")
    print("=" * 50)

    det_file = os.path.join(args.results_dir, 'detection_results.json')
    track_file = os.path.join(args.results_dir, 'tracking_results.json')

    if os.path.exists(det_file):
        print("\n[1/3] Detection metrics plot...")
        plot_detection_metrics(det_file, args.results_dir)
    else:
        print(f"\n[1/3] Skipping detection plot ({det_file} not found)")
        print("  Run evaluate_detection.py first!")

    if os.path.exists(track_file):
        print("\n[2/3] Pipeline timing plot...")
        plot_pipeline_timing(track_file, args.results_dir)
        print("\n[3/3] Tracking metrics plot...")
        plot_tracking_summary(track_file, args.results_dir)
    else:
        print(f"\n[2/3] Skipping timing plot ({track_file} not found)")
        print("  Run evaluate_tracking.py first!")

    print("\n" + "=" * 50)
    print("  Architecture Diagram:")
    print(generate_architecture_text())
