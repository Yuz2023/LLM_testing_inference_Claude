"""
Enhanced Visualization Tools - Prefill vs Decoding Analysis
Specialized visualizations for analyzing power differences between prefill and decoding stages
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib
matplotlib.use('Agg')
import seaborn as sns
import pandas as pd
import numpy as np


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


def plot_prefill_decode_power_comparison(df: pd.DataFrame, output_path: str, title: str):
    """
    Enhanced power timeline with clear prefill vs decoding visualization
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 12))

    # Normalize timestamps
    df['time'] = df['timestamp'] - df['timestamp'].min()

    # Define colors for different phases
    phase_colors = {
        'idle': '#95a5a6',
        'model_loading': '#3498db',
        'tokenization': '#9b59b6',
        'prefill': '#e74c3c',
        'decoding': '#2ecc71',
        'generation': '#f39c12'  # fallback for old runs
    }

    # Get phase boundaries
    phase_changes = df[df['phase'] != df['phase'].shift()].copy()

    # PLOT 1: Power Consumption with Phase Highlighting
    for i in range(len(phase_changes) - 1):
        phase = phase_changes.iloc[i]['phase']
        start = phase_changes.iloc[i]['time']
        end = phase_changes.iloc[i + 1]['time']

        # Get phase data
        phase_data = df[(df['time'] >= start) & (df['time'] < end)]

        if not phase_data.empty:
            color = phase_colors.get(phase, '#95a5a6')
            alpha = 0.8 if phase in ['prefill', 'decoding'] else 0.3

            # Background shading
            ax1.axvspan(start, end, alpha=0.15, color=color)

            # Power line
            if phase in ['prefill', 'decoding']:
                ax1.plot(phase_data['time'], phase_data['power_draw'],
                        linewidth=2.5, color=color, label=phase.upper(), alpha=alpha)
            else:
                ax1.plot(phase_data['time'], phase_data['power_draw'],
                        linewidth=1.5, color=color, alpha=0.5)

    # Handle last phase
    if len(phase_changes) > 0:
        last_phase = phase_changes.iloc[-1]['phase']
        last_start = phase_changes.iloc[-1]['time']
        last_data = df[df['time'] >= last_start]

        if not last_data.empty:
            color = phase_colors.get(last_phase, '#95a5a6')
            ax1.axvspan(last_start, df['time'].max(), alpha=0.15, color=color)
            ax1.plot(last_data['time'], last_data['power_draw'],
                    linewidth=1.5, color=color, alpha=0.5)

    ax1.axhline(y=df['power_limit'].iloc[0], color='red', linestyle='--',
               linewidth=1.5, label='Power Limit', alpha=0.7)

    ax1.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Power Draw (Watts)', fontsize=12, fontweight='bold')
    ax1.set_title(f'{title}\nGPU Power Consumption: Prefill vs Decoding Stages',
                 fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax1.grid(True, alpha=0.3)

    # PLOT 2: GPU Utilization
    for i in range(len(phase_changes) - 1):
        phase = phase_changes.iloc[i]['phase']
        start = phase_changes.iloc[i]['time']
        end = phase_changes.iloc[i + 1]['time']

        phase_data = df[(df['time'] >= start) & (df['time'] < end)]

        if not phase_data.empty and phase in ['prefill', 'decoding']:
            color = phase_colors.get(phase, '#95a5a6')
            ax2.fill_between(phase_data['time'], phase_data['gpu_utilization'],
                           alpha=0.4, color=color, label=f'{phase.upper()} GPU Util')
            ax2.plot(phase_data['time'], phase_data['gpu_utilization'],
                    linewidth=2, color=color)

    ax2.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('GPU Utilization (%)', fontsize=12, fontweight='bold')
    ax2.set_title('GPU Utilization: Prefill vs Decoding', fontsize=13, fontweight='bold')
    ax2.set_ylim([0, 105])
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)

    # PLOT 3: Memory Utilization
    ax3.plot(df['time'], df['memory_used'], linewidth=2, color='#9b59b6',
            label='Memory Used')
    ax3.fill_between(df['time'], df['memory_used'], alpha=0.3, color='#9b59b6')

    # Mark prefill and decoding regions
    for i in range(len(phase_changes) - 1):
        phase = phase_changes.iloc[i]['phase']
        start = phase_changes.iloc[i]['time']
        end = phase_changes.iloc[i + 1]['time']

        if phase in ['prefill', 'decoding']:
            color = phase_colors.get(phase, '#95a5a6')
            ax3.axvspan(start, end, alpha=0.1, color=color)

    ax3.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Memory Used (MB)', fontsize=12, fontweight='bold')
    ax3.set_title('GPU Memory Usage', fontsize=13, fontweight='bold')
    ax3.legend(loc='upper left', fontsize=10)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {output_path}")


def plot_prefill_decode_comparison_bars(summary: Dict, output_path: str):
    """
    Create bar charts comparing prefill vs decoding metrics
    """
    stats = summary.get('gpu_phase_statistics', {})

    # Check if we have the detailed phases
    if 'prefill' not in stats and 'decoding' not in stats:
        # Try old format
        if 'generation' in stats:
            print("  Using legacy generation phase (not separated into prefill/decoding)")
            return plot_legacy_phase_comparison(stats, output_path)
        else:
            print("  No prefill/decoding data available")
            return

    prefill_stats = stats.get('prefill', {})
    decoding_stats = stats.get('decoding', {})

    if not prefill_stats or not decoding_stats:
        print("  Incomplete prefill/decoding data")
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Prefill vs Decoding: Detailed Comparison', fontsize=16, fontweight='bold')

    phases = ['Prefill', 'Decoding']
    colors = ['#e74c3c', '#2ecc71']

    # 1. Mean Power Draw
    mean_powers = [prefill_stats['power']['mean'], decoding_stats['power']['mean']]
    bars = axes[0, 0].bar(phases, mean_powers, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[0, 0].set_ylabel('Mean Power (W)', fontsize=11, fontweight='bold')
    axes[0, 0].set_title('Mean Power Draw', fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    # Add value labels
    for bar, val in zip(bars, mean_powers):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{val:.1f}W', ha='center', fontweight='bold')

    # 2. Peak Power Draw
    peak_powers = [prefill_stats['power']['max'], decoding_stats['power']['max']]
    bars = axes[0, 1].bar(phases, peak_powers, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[0, 1].set_ylabel('Peak Power (W)', fontsize=11, fontweight='bold')
    axes[0, 1].set_title('Peak Power Draw', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, peak_powers):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{val:.1f}W', ha='center', fontweight='bold')

    # 3. Total Energy
    energies = [prefill_stats['power']['total_energy_joules'], decoding_stats['power']['total_energy_joules']]
    bars = axes[0, 2].bar(phases, energies, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[0, 2].set_ylabel('Total Energy (J)', fontsize=11, fontweight='bold')
    axes[0, 2].set_title('Total Energy Consumption', fontsize=12, fontweight='bold')
    axes[0, 2].grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, energies):
        axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                       f'{val:.1f}J', ha='center', fontweight='bold')

    # 4. GPU Utilization
    gpu_utils = [prefill_stats['gpu_utilization']['mean'], decoding_stats['gpu_utilization']['mean']]
    bars = axes[1, 0].bar(phases, gpu_utils, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[1, 0].set_ylabel('GPU Utilization (%)', fontsize=11, fontweight='bold')
    axes[1, 0].set_title('Mean GPU Utilization', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylim([0, 105])
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, gpu_utils):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                       f'{val:.1f}%', ha='center', fontweight='bold')

    # 5. Duration
    durations = [prefill_stats['duration_seconds'], decoding_stats['duration_seconds']]
    bars = axes[1, 1].bar(phases, durations, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[1, 1].set_ylabel('Duration (s)', fontsize=11, fontweight='bold')
    axes[1, 1].set_title('Phase Duration', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, durations):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                       f'{val:.3f}s', ha='center', fontweight='bold')

    # 6. Power Efficiency (Energy per second)
    power_eff = [
        energies[0] / durations[0] if durations[0] > 0 else 0,
        energies[1] / durations[1] if durations[1] > 0 else 0
    ]
    bars = axes[1, 2].bar(phases, power_eff, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[1, 2].set_ylabel('Energy/Time (J/s = W)', fontsize=11, fontweight='bold')
    axes[1, 2].set_title('Average Power (Energy Rate)', fontsize=12, fontweight='bold')
    axes[1, 2].grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, power_eff):
        axes[1, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                       f'{val:.1f}W', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {output_path}")

    # Print comparison statistics
    print("\n  === PREFILL vs DECODING COMPARISON ===")
    print(f"  Prefill  - Mean Power: {mean_powers[0]:.1f}W, Duration: {durations[0]:.3f}s, Energy: {energies[0]:.1f}J")
    print(f"  Decoding - Mean Power: {mean_powers[1]:.1f}W, Duration: {durations[1]:.3f}s, Energy: {energies[1]:.1f}J")
    print(f"  Power Ratio (Prefill/Decoding): {mean_powers[0]/mean_powers[1]:.2f}x")
    print(f"  Duration Ratio (Decoding/Prefill): {durations[1]/durations[0]:.2f}x")
    print(f"  Energy Ratio (Decoding/Prefill): {energies[1]/energies[0]:.2f}x")


def plot_legacy_phase_comparison(stats: Dict, output_path: str):
    """Fallback for old format without prefill/decoding separation"""
    print("  Creating legacy phase comparison plot")
    # Implement basic comparison for backward compatibility
    pass


def create_enhanced_report(results_dir: Path, output_dir: Path):
    """Create enhanced report with prefill-decoding analysis"""
    print(f"\nGenerating ENHANCED visualizations for: {results_dir}")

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

        # Create base name
        base_name = summary_file.stem.replace('_summary', '')

        # Load GPU metrics if available
        gpu_metrics_file = results_dir / f"{base_name}_gpu_metrics.json"
        if gpu_metrics_file.exists():
            df = load_gpu_metrics(str(gpu_metrics_file))

            # Create title
            title = f"{summary['model']} ({summary['model_size']})"
            if summary.get('quantization'):
                title += f" - {summary['quantization_bits']}-bit"
            else:
                title += " - FP16"

            # Enhanced power timeline
            plot_prefill_decode_power_comparison(
                df,
                str(output_dir / f"{base_name}_prefill_decode_timeline.png"),
                title
            )

        # Prefill vs decoding comparison
        plot_prefill_decode_comparison_bars(
            summary,
            str(output_dir / f"{base_name}_prefill_decode_comparison.png")
        )

    print(f"\nAll enhanced visualizations saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Enhanced Visualization - Prefill vs Decoding Analysis"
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
        help='Output directory (default: results_dir/plots_enhanced)'
    )

    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"ERROR: Results directory not found: {results_dir}")
        return

    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "plots_enhanced"

    create_enhanced_report(results_dir, output_dir)


if __name__ == "__main__":
    main()
