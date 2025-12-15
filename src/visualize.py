"""
Visualization and Analysis Tools
Creates plots and reports from test results
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import seaborn as sns
import pandas as pd
import numpy as np


# Set style
sns.set_style("whitegrid")
sns.set_palette("husl")


def load_summary(filepath: str) -> Dict:
    """Load summary JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)


def load_gpu_metrics(filepath: str) -> pd.DataFrame:
    """Load GPU metrics JSON and convert to DataFrame"""
    with open(filepath, 'r') as f:
        data = json.load(f)
    return pd.DataFrame(data)


def plot_power_consumption_timeline(df: pd.DataFrame, output_path: str, title: str):
    """Plot power consumption over time with phase markers"""
    fig, ax = plt.subplots(figsize=(14, 6))

    # Normalize timestamps to start at 0
    df['time'] = df['timestamp'] - df['timestamp'].min()

    # Get phase boundaries
    phase_changes = df[df['phase'] != df['phase'].shift()].copy()

    # Plot power consumption
    ax.plot(df['time'], df['power_draw'], linewidth=1.5, label='Power Draw', color='#2ecc71')
    ax.axhline(y=df['power_limit'].iloc[0], color='red', linestyle='--',
               linewidth=1, label='Power Limit', alpha=0.7)

    # Add phase background colors
    phases = df['phase'].unique()
    colors = plt.cm.Set3(np.linspace(0, 1, len(phases)))
    phase_colors = dict(zip(phases, colors))

    for i in range(len(phase_changes) - 1):
        phase = phase_changes.iloc[i]['phase']
        start = phase_changes.iloc[i]['time']
        end = phase_changes.iloc[i + 1]['time']
        ax.axvspan(start, end, alpha=0.2, color=phase_colors[phase], label=f'{phase}' if i == 0 or phase != phase_changes.iloc[i-1]['phase'] else '')

    # Handle last phase
    if len(phase_changes) > 0:
        last_phase = phase_changes.iloc[-1]['phase']
        last_start = phase_changes.iloc[-1]['time']
        ax.axvspan(last_start, df['time'].max(), alpha=0.2, color=phase_colors[last_phase])

    ax.set_xlabel('Time (seconds)', fontsize=12)
    ax.set_ylabel('Power Draw (Watts)', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {output_path}")


def plot_phase_comparison(summary: Dict, output_path: str):
    """Plot comparison of different phases"""
    stats = summary['gpu_phase_statistics']

    phases = list(stats.keys())
    if not phases:
        print("  No phase data available")
        return

    # Prepare data
    phase_names = []
    mean_power = []
    max_power = []
    energy = []
    duration = []

    for phase in phases:
        if phase == 'idle':
            continue
        phase_names.append(phase)
        mean_power.append(stats[phase]['power']['mean'])
        max_power.append(stats[phase]['power']['max'])
        energy.append(stats[phase]['power']['total_energy_joules'])
        duration.append(stats[phase]['duration_seconds'])

    if not phase_names:
        print("  No non-idle phase data available")
        return

    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Mean Power Draw
    axes[0, 0].bar(phase_names, mean_power, color='#3498db')
    axes[0, 0].set_ylabel('Mean Power (W)', fontsize=11)
    axes[0, 0].set_title('Mean Power Draw by Phase', fontsize=12, fontweight='bold')
    axes[0, 0].tick_params(axis='x', rotation=45)
    axes[0, 0].grid(True, alpha=0.3, axis='y')

    # 2. Max Power Draw
    axes[0, 1].bar(phase_names, max_power, color='#e74c3c')
    axes[0, 1].set_ylabel('Max Power (W)', fontsize=11)
    axes[0, 1].set_title('Peak Power Draw by Phase', fontsize=12, fontweight='bold')
    axes[0, 1].tick_params(axis='x', rotation=45)
    axes[0, 1].grid(True, alpha=0.3, axis='y')

    # 3. Total Energy
    axes[1, 0].bar(phase_names, energy, color='#2ecc71')
    axes[1, 0].set_ylabel('Total Energy (J)', fontsize=11)
    axes[1, 0].set_title('Total Energy Consumption by Phase', fontsize=12, fontweight='bold')
    axes[1, 0].tick_params(axis='x', rotation=45)
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # 4. Duration
    axes[1, 1].bar(phase_names, duration, color='#9b59b6')
    axes[1, 1].set_ylabel('Duration (s)', fontsize=11)
    axes[1, 1].set_title('Phase Duration', fontsize=12, fontweight='bold')
    axes[1, 1].tick_params(axis='x', rotation=45)
    axes[1, 1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {output_path}")


def plot_inference_metrics(summary: Dict, output_path: str):
    """Plot inference performance metrics"""
    results = summary['inference_results']

    if not results:
        print("  No inference results available")
        return

    runs = [r['run'] for r in results]
    tokens_per_sec = [r['tokens_per_second'] for r in results]
    ttft = [r['time_to_first_token'] for r in results]
    gen_time = [r['total_generation_time'] for r in results]
    memory = [r['peak_memory_mb'] for r in results]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Tokens per second
    axes[0, 0].plot(runs, tokens_per_sec, marker='o', linewidth=2, markersize=8, color='#3498db')
    axes[0, 0].set_xlabel('Run', fontsize=11)
    axes[0, 0].set_ylabel('Tokens/Second', fontsize=11)
    axes[0, 0].set_title('Generation Throughput', fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)

    # 2. Time to first token
    axes[0, 1].plot(runs, ttft, marker='s', linewidth=2, markersize=8, color='#e74c3c')
    axes[0, 1].set_xlabel('Run', fontsize=11)
    axes[0, 1].set_ylabel('Time (s)', fontsize=11)
    axes[0, 1].set_title('Time to First Token (Prefill)', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)

    # 3. Total generation time
    axes[1, 0].plot(runs, gen_time, marker='^', linewidth=2, markersize=8, color='#2ecc71')
    axes[1, 0].set_xlabel('Run', fontsize=11)
    axes[1, 0].set_ylabel('Time (s)', fontsize=11)
    axes[1, 0].set_title('Total Generation Time', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Peak memory usage
    axes[1, 1].plot(runs, memory, marker='d', linewidth=2, markersize=8, color='#9b59b6')
    axes[1, 1].set_xlabel('Run', fontsize=11)
    axes[1, 1].set_ylabel('Memory (MB)', fontsize=11)
    axes[1, 1].set_title('Peak GPU Memory Usage', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {output_path}")


def create_report(results_dir: Path, output_dir: Path):
    """Create comprehensive report with visualizations"""
    print(f"\nGenerating visualizations for results in: {results_dir}")

    # Find all summary files
    summary_files = list(results_dir.glob("*_summary.json"))

    if not summary_files:
        print("No summary files found!")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    for summary_file in summary_files:
        print(f"\nProcessing: {summary_file.name}")

        # Load summary
        summary = load_summary(str(summary_file))

        # Create base name for plots
        base_name = summary_file.stem.replace('_summary', '')

        # Load GPU metrics if available
        gpu_metrics_file = results_dir / f"{base_name}_gpu_metrics.json"
        if gpu_metrics_file.exists():
            df = load_gpu_metrics(str(gpu_metrics_file))

            # Plot power consumption timeline
            title = f"{summary['model']} ({summary['model_size']})"
            if summary['quantization']:
                title += f" - {summary['quantization_bits']}-bit"
            else:
                title += " - FP16"

            plot_power_consumption_timeline(
                df,
                str(output_dir / f"{base_name}_power_timeline.png"),
                title
            )

        # Plot phase comparison
        plot_phase_comparison(
            summary,
            str(output_dir / f"{base_name}_phase_comparison.png")
        )

        # Plot inference metrics
        plot_inference_metrics(
            summary,
            str(output_dir / f"{base_name}_inference_metrics.png")
        )

    print(f"\nAll visualizations saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Visualize LLM GPU Power Testing Results"
    )

    parser.add_argument(
        'results_dir',
        type=str,
        help='Directory containing test results'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default=None,
        help='Output directory for visualizations (default: results_dir/plots)'
    )

    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"ERROR: Results directory not found: {results_dir}")
        return

    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "plots"

    create_report(results_dir, output_dir)


if __name__ == "__main__":
    main()
