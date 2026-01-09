"""
Enhanced Visualization Tools - Prefill vs Decoding Analysis
Specialized visualizations for analyzing power differences between prefill and decoding stages

Adds:
- Paper-ready CSV export (per model/run + combined)
- Optional recursive scan for multi-run aggregation
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

sns.set_style("whitegrid")
sns.set_palette("husl")


# -----------------------------
# Loading helpers
# -----------------------------
def load_summary(filepath: str) -> Dict[str, Any]:
    """Load summary JSON file"""
    with open(filepath, 'r') as f:
        return json.load(f)


def load_gpu_metrics(filepath: str) -> pd.DataFrame:
    """Load GPU metrics JSON and convert to DataFrame"""
    with open(filepath, 'r') as f:
        data = json.load(f)
    return pd.DataFrame(data)


# -----------------------------
# Plotting
# -----------------------------
def plot_prefill_decode_power_comparison(df: pd.DataFrame, output_path: str, title: str):
    """
    Enhanced power timeline with clear prefill vs decoding visualization
    """
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 12))

    # Normalize timestamps
    df = df.copy()
    df['time'] = df['timestamp'] - df['timestamp'].min()

    phase_colors = {
        'idle': '#95a5a6',
        'model_loading': '#3498db',
        'tokenization': '#9b59b6',
        'prefill': '#e74c3c',
        'decoding': '#2ecc71',
        'generation': '#f39c12',  # fallback for old runs
        'inference': '#8e44ad',
    }

    # Get phase boundaries
    phase_changes = df[df['phase'] != df['phase'].shift()].copy()

    # PLOT 1: Power Consumption with Phase Highlighting
    for i in range(len(phase_changes) - 1):
        phase = str(phase_changes.iloc[i]['phase'])
        start = float(phase_changes.iloc[i]['time'])
        end = float(phase_changes.iloc[i + 1]['time'])

        phase_data = df[(df['time'] >= start) & (df['time'] < end)]
        if phase_data.empty:
            continue

        color = phase_colors.get(phase, '#95a5a6')
        alpha = 0.8 if phase in ['prefill', 'decoding'] else 0.3

        ax1.axvspan(start, end, alpha=0.15, color=color)

        if phase in ['prefill', 'decoding']:
            ax1.plot(
                phase_data['time'], phase_data['power_draw'],
                linewidth=2.5, color=color, label=phase.upper(), alpha=alpha
            )
        else:
            ax1.plot(
                phase_data['time'], phase_data['power_draw'],
                linewidth=1.5, color=color, alpha=0.5
            )

    # Handle last phase
    if len(phase_changes) > 0:
        last_phase = str(phase_changes.iloc[-1]['phase'])
        last_start = float(phase_changes.iloc[-1]['time'])
        last_data = df[df['time'] >= last_start]
        if not last_data.empty:
            color = phase_colors.get(last_phase, '#95a5a6')
            ax1.axvspan(last_start, df['time'].max(), alpha=0.15, color=color)
            ax1.plot(last_data['time'], last_data['power_draw'], linewidth=1.5, color=color, alpha=0.5)

    # Power limit line (if present)
    if 'power_limit' in df.columns and len(df) > 0 and pd.notna(df['power_limit'].iloc[0]):
        ax1.axhline(
            y=float(df['power_limit'].iloc[0]),
            color='red', linestyle='--', linewidth=1.5, label='Power Limit', alpha=0.7
        )

    ax1.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Power Draw (Watts)', fontsize=12, fontweight='bold')
    ax1.set_title(f'{title}\nGPU Power Consumption: Prefill vs Decoding Stages', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10, framealpha=0.9)
    ax1.grid(True, alpha=0.3)

    # PLOT 2: GPU Utilization (prefill/decoding only)
    for i in range(len(phase_changes) - 1):
        phase = str(phase_changes.iloc[i]['phase'])
        start = float(phase_changes.iloc[i]['time'])
        end = float(phase_changes.iloc[i + 1]['time'])
        phase_data = df[(df['time'] >= start) & (df['time'] < end)]

        if phase_data.empty or phase not in ['prefill', 'decoding']:
            continue

        color = phase_colors.get(phase, '#95a5a6')
        ax2.fill_between(
            phase_data['time'], phase_data['gpu_utilization'],
            alpha=0.4, color=color, label=f'{phase.upper()} GPU Util'
        )
        ax2.plot(phase_data['time'], phase_data['gpu_utilization'], linewidth=2, color=color)

    ax2.set_xlabel('Time (seconds)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('GPU Utilization (%)', fontsize=12, fontweight='bold')
    ax2.set_title('GPU Utilization: Prefill vs Decoding', fontsize=13, fontweight='bold')
    ax2.set_ylim([0, 105])
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)

    # PLOT 3: Memory Used (full timeline) + mark prefill/decoding
    ax3.plot(df['time'], df['memory_used'], linewidth=2, color='#9b59b6', label='Memory Used')
    ax3.fill_between(df['time'], df['memory_used'], alpha=0.3, color='#9b59b6')

    for i in range(len(phase_changes) - 1):
        phase = str(phase_changes.iloc[i]['phase'])
        start = float(phase_changes.iloc[i]['time'])
        end = float(phase_changes.iloc[i + 1]['time'])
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


def plot_prefill_decode_comparison_bars(summary: Dict[str, Any], output_path: str):
    """
    Create bar charts comparing prefill vs decoding metrics
    """
    stats = summary.get('gpu_phase_statistics', {})

    if 'prefill' not in stats or 'decoding' not in stats:
        if 'generation' in stats:
            print("  Using legacy generation phase (not separated into prefill/decoding) - skipping bars")
        else:
            print("  No prefill/decoding data available - skipping bars")
        return

    prefill_stats = stats.get('prefill', {})
    decoding_stats = stats.get('decoding', {})
    if not prefill_stats or not decoding_stats:
        print("  Incomplete prefill/decoding data - skipping bars")
        return

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle('Prefill vs Decoding: Detailed Comparison', fontsize=16, fontweight='bold')

    phases = ['Prefill', 'Decoding']
    colors = ['#e74c3c', '#2ecc71']

    mean_powers = [prefill_stats['power']['mean'], decoding_stats['power']['mean']]
    peak_powers = [prefill_stats['power']['max'], decoding_stats['power']['max']]
    energies = [prefill_stats['power']['total_energy_joules'], decoding_stats['power']['total_energy_joules']]
    durations = [prefill_stats['duration_seconds'], decoding_stats['duration_seconds']]
    gpu_utils = [prefill_stats['gpu_utilization']['mean'], decoding_stats['gpu_utilization']['mean']]
    temps = [prefill_stats['temperature']['mean'], decoding_stats['temperature']['mean']]

    # 1. Mean Power
    bars = axes[0, 0].bar(phases, mean_powers, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[0, 0].set_ylabel('Mean Power (W)', fontsize=11, fontweight='bold')
    axes[0, 0].set_title('Mean Power Draw', fontsize=12, fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, mean_powers):
        axes[0, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}W', ha='center', fontweight='bold')

    # 2. Peak Power
    bars = axes[0, 1].bar(phases, peak_powers, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[0, 1].set_ylabel('Peak Power (W)', fontsize=11, fontweight='bold')
    axes[0, 1].set_title('Peak Power Draw', fontsize=12, fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, peak_powers):
        axes[0, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}W', ha='center', fontweight='bold')

    # 3. Energy
    bars = axes[0, 2].bar(phases, energies, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[0, 2].set_ylabel('Total Energy (J)', fontsize=11, fontweight='bold')
    axes[0, 2].set_title('Total Energy Consumption', fontsize=12, fontweight='bold')
    axes[0, 2].grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, energies):
        axes[0, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, f'{val:.1f}J', ha='center', fontweight='bold')

    # 4. GPU Util mean
    bars = axes[1, 0].bar(phases, gpu_utils, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[1, 0].set_ylabel('Mean GPU Util (%)', fontsize=11, fontweight='bold')
    axes[1, 0].set_title('GPU Utilization', fontsize=12, fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, gpu_utils):
        axes[1, 0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}%', ha='center', fontweight='bold')

    # 5. Duration
    bars = axes[1, 1].bar(phases, durations, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[1, 1].set_ylabel('Duration (s)', fontsize=11, fontweight='bold')
    axes[1, 1].set_title('Phase Duration', fontsize=12, fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, durations):
        axes[1, 1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, f'{val:.3f}s', ha='center', fontweight='bold')

    # 6. Temperature mean
    bars = axes[1, 2].bar(phases, temps, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[1, 2].set_ylabel('Mean Temp (°C)', fontsize=11, fontweight='bold')
    axes[1, 2].set_title('Temperature', fontsize=12, fontweight='bold')
    axes[1, 2].grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars, temps):
        axes[1, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2, f'{val:.1f}°C', ha='center', fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")

    # Console quick stats
    print("\n  === PREFILL vs DECODING COMPARISON ===")
    print(f"  Prefill  - Mean Power: {mean_powers[0]:.1f}W, Duration: {durations[0]:.3f}s, Energy: {energies[0]:.1f}J")
    print(f"  Decoding - Mean Power: {mean_powers[1]:.1f}W, Duration: {durations[1]:.3f}s, Energy: {energies[1]:.1f}J")


# -----------------------------
# CSV Export (paper-ready)
# -----------------------------
def _get_safe(d: Dict[str, Any], path: List[str], default=None):
    cur: Any = d
    for k in path:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def build_paper_rows(summary: Dict[str, Any], base_name: str, run_dir: Path) -> List[Dict[str, Any]]:
    """
    Build paper-ready rows for CSV.
    Produces one row per phase for: model_loading, prefill, decoding (and any present).
    Also attaches run/batch metadata when available.
    """
    rows: List[Dict[str, Any]] = []

    stats = summary.get("gpu_phase_statistics", {}) or {}
    batch_results = summary.get("batch_results", {}) or {}
    config = summary.get("configuration", {}) or {}

    # Helpful metadata
    test_type = summary.get("test_type")
    backend = summary.get("backend")
    model = summary.get("model")
    model_size = summary.get("model_size")
    quant = summary.get("quantization")
    quant_bits = summary.get("quantization_bits")

    # For batch inference runs, batch_results is like {"8": {...}, "16": {...}}
    # We’ll create rows for each batch size, and repeat phase stats for that run (phase stats are run-level).
    # If no batch_results exists, we still output one set of rows with batch_size=None.
    batch_sizes = sorted([int(k) for k in batch_results.keys()]) if batch_results else [None]

    # pick which phases to emit (only those present)
    phases_present = list(stats.keys())
    preferred_order = ["model_loading", "prefill", "decoding", "idle", "inference", "generation"]
    phases = [p for p in preferred_order if p in phases_present] + [p for p in phases_present if p not in preferred_order]

    for bs in batch_sizes:
        bs_key = str(bs) if bs is not None else None
        bs_info = batch_results.get(bs_key, {}) if bs_key else {}

        for phase in phases:
            ph = stats.get(phase, {}) or {}

            row = {
                "run_dir": str(run_dir),
                "run_name": run_dir.name,
                "artifact_base": base_name,
                "test_type": test_type,
                "backend": backend,
                "model": model,
                "model_size": model_size,
                "quantization": quant,
                "quantization_bits": quant_bits,
                "batch_size": bs,
                "num_prompts_per_batch": config.get("num_prompts_per_batch"),
                "prompt_length_target": config.get("prompt_length_target"),
                "generation_length": config.get("generation_length"),
                "gpu_sampling_interval": config.get("gpu_sampling_interval"),
                "phase": phase,

                "duration_s": _get_safe(ph, ["duration_seconds"]),
                "samples": _get_safe(ph, ["samples"]),
                "power_mean_W": _get_safe(ph, ["power", "mean"]),
                "power_min_W": _get_safe(ph, ["power", "min"]),
                "power_max_W": _get_safe(ph, ["power", "max"]),
                "energy_J": _get_safe(ph, ["power", "total_energy_joules"]),
                "gpu_util_mean_pct": _get_safe(ph, ["gpu_utilization", "mean"]),
                "mem_util_mean_pct": _get_safe(ph, ["memory_utilization", "mean"]),
                "temp_mean_C": _get_safe(ph, ["temperature", "mean"]),
            }

            # Batch-specific performance (only meaningful for prefill/decoding, but we include on all rows for easy filtering)
            row.update({
                "batch_prefill_time_s": bs_info.get("batch_prefill_time"),
                "batch_decode_time_s": bs_info.get("batch_decode_time"),
                "tokens_per_second": bs_info.get("tokens_per_second"),
                "prefill_power_avg_W": bs_info.get("prefill_power_avg"),
                "decode_power_avg_W": bs_info.get("decode_power_avg"),
            })

            rows.append(row)

    return rows


def export_paper_csv(rows: List[Dict[str, Any]], output_csv: Path) -> None:
    if not rows:
        print("  No rows to export (paper CSV)")
        return

    df = pd.DataFrame(rows)

    # Stable column ordering (paper-friendly)
    preferred_cols = [
        "run_name", "artifact_base", "model", "model_size", "backend", "test_type",
        "quantization", "quantization_bits",
        "batch_size", "num_prompts_per_batch", "prompt_length_target", "generation_length", "gpu_sampling_interval",
        "phase",
        "duration_s", "samples",
        "power_mean_W", "power_min_W", "power_max_W", "energy_J",
        "gpu_util_mean_pct", "mem_util_mean_pct", "temp_mean_C",
        "batch_prefill_time_s", "batch_decode_time_s", "tokens_per_second",
        "prefill_power_avg_W", "decode_power_avg_W",
        "run_dir",
    ]
    cols = [c for c in preferred_cols if c in df.columns] + [c for c in df.columns if c not in preferred_cols]
    df = df[cols]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"  Saved: {output_csv}")


# -----------------------------
# Orchestration
# -----------------------------
def find_summary_files(results_dir: Path, recursive: bool) -> List[Path]:
    if recursive:
        return sorted(results_dir.rglob("*_summary.json"))
    return sorted(results_dir.glob("*_summary.json"))


def create_enhanced_report(results_dir: Path, output_dir: Path, *, recursive: bool = False, export_csv: bool = True):
    """Create enhanced report with prefill-decoding analysis + optional CSV export"""
    print(f"\nGenerating ENHANCED visualizations for: {results_dir}")
    summary_files = find_summary_files(results_dir, recursive=recursive)
    if not summary_files:
        print("No summary files found!")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, Any]] = []

    for summary_file in summary_files:
        run_dir = summary_file.parent
        print(f"\nProcessing: {summary_file}")

        summary = load_summary(str(summary_file))
        base_name = summary_file.stem.replace('_summary', '')

        # Determine title
        title = f"{summary.get('model', base_name)}"
        if summary.get('model_size'):
            title += f" ({summary['model_size']})"
        if summary.get('quantization'):
            qb = summary.get('quantization_bits')
            title += f" - {qb}-bit" if qb else f" - {summary.get('quantization')}"
        else:
            title += " - FP16"

        # Timeline plot from gpu metrics if present
        gpu_metrics_file = run_dir / f"{base_name}_gpu_metrics.json"
        if gpu_metrics_file.exists():
            df = load_gpu_metrics(str(gpu_metrics_file))
            plot_prefill_decode_power_comparison(
                df,
                str(output_dir / f"{base_name}_prefill_decode_timeline.png"),
                title
            )
        else:
            print("  GPU metrics file not found, skipping timeline plot")

        # Prefill vs decoding bars from summary
        plot_prefill_decode_comparison_bars(
            summary,
            str(output_dir / f"{base_name}_prefill_decode_comparison.png")
        )

        # CSV export rows
        if export_csv:
            rows = build_paper_rows(summary, base_name=base_name, run_dir=run_dir)
            all_rows.extend(rows)

            per_csv = output_dir / f"{base_name}_paper_table.csv"
            export_paper_csv(rows, per_csv)

    if export_csv and all_rows:
        export_paper_csv(all_rows, output_dir / "paper_table_all.csv")

    print(f"\nAll enhanced outputs saved to: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Enhanced Visualization - Prefill vs Decoding Analysis")

    parser.add_argument('results_dir', type=str, help='Directory containing test results (run dir or parent results dir)')
    parser.add_argument('--output-dir', type=str, default=None, help='Output directory (default: results_dir/plots_enhanced)')

    parser.add_argument(
        '--recursive',
        action='store_true',
        help='Recursively search for *_summary.json under results_dir (useful when results_dir is ../results)'
    )
    parser.add_argument(
        '--no-csv',
        action='store_true',
        help='Disable paper-ready CSV export'
    )

    args = parser.parse_args()
    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        print(f"ERROR: Results directory not found: {results_dir}")
        return

    output_dir = Path(args.output_dir) if args.output_dir else results_dir / "plots_enhanced"
    create_enhanced_report(results_dir, output_dir, recursive=args.recursive, export_csv=(not args.no_csv))


if __name__ == "__main__":
    main()
