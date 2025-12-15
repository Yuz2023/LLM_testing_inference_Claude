"""
Token-Aligned Power Analysis
Synchronizes power measurements with token generation for accurate per-token analysis
"""

import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
from dataclasses import dataclass
import json


@dataclass
class TokenBin:
    """Power statistics for a bin of tokens"""
    bin_id: int
    token_start: int
    token_end: int
    tokens_in_bin: int
    time_start: float
    time_end: float
    duration: float

    # Power statistics
    mean_power: float
    min_power: float
    max_power: float
    std_power: float

    # Utilization statistics
    mean_gpu_util: float
    mean_memory_util: float

    # Throughput
    tokens_per_second: float
    energy_per_token: float  # Joules per token


class TokenPowerAnalyzer:
    """
    Analyzes power consumption aligned with token generation
    Handles the mismatch between fast token generation and slower power sampling
    """

    def __init__(self, bin_size: int = 10):
        """
        Initialize analyzer

        Args:
            bin_size: Number of tokens per bin for averaging (10, 50, 100 recommended)
        """
        self.bin_size = bin_size

    def align_power_to_tokens(
        self,
        token_timestamps: List[Dict],
        gpu_metrics: List[Dict],
        phase_filter: str = "decoding"
    ) -> List[TokenBin]:
        """
        Align GPU power measurements to token generation timeline

        Args:
            token_timestamps: List of {'token': int, 'timestamp': float, 'phase': str}
            gpu_metrics: List of GPU metric dicts from GPUMonitor
            phase_filter: Only analyze this phase (typically "decoding")

        Returns:
            List of TokenBin objects with aligned power statistics
        """
        if not token_timestamps or not gpu_metrics:
            return []

        # Convert to DataFrames for easier manipulation
        tokens_df = pd.DataFrame(token_timestamps)
        metrics_df = pd.DataFrame(gpu_metrics)

        # Filter to specific phase
        if phase_filter:
            tokens_df = tokens_df[tokens_df['phase'] == phase_filter]
            metrics_df = metrics_df[metrics_df['phase'] == phase_filter]

        if tokens_df.empty or metrics_df.empty:
            return []

        # Sort by timestamp
        tokens_df = tokens_df.sort_values('timestamp').reset_index(drop=True)
        metrics_df = metrics_df.sort_values('timestamp').reset_index(drop=True)

        # Create token bins
        num_tokens = len(tokens_df)
        num_bins = (num_tokens + self.bin_size - 1) // self.bin_size

        bins = []

        for bin_id in range(num_bins):
            token_start_idx = bin_id * self.bin_size
            token_end_idx = min((bin_id + 1) * self.bin_size, num_tokens)

            # Get tokens in this bin
            bin_tokens = tokens_df.iloc[token_start_idx:token_end_idx]

            if bin_tokens.empty:
                continue

            time_start = bin_tokens['timestamp'].iloc[0]
            time_end = bin_tokens['timestamp'].iloc[-1]
            duration = time_end - time_start

            if duration <= 0:
                duration = 0.001  # Avoid division by zero

            # Find power samples within this time window
            # Use a slightly wider window to ensure coverage
            window_margin = 0.05  # 50ms margin
            power_samples = metrics_df[
                (metrics_df['timestamp'] >= time_start - window_margin) &
                (metrics_df['timestamp'] <= time_end + window_margin)
            ]

            if power_samples.empty:
                # No power samples in this window, use nearest samples
                # Find closest sample before and after
                before = metrics_df[metrics_df['timestamp'] <= time_start]
                after = metrics_df[metrics_df['timestamp'] >= time_end]

                if not before.empty and not after.empty:
                    power_samples = pd.concat([before.iloc[-1:], after.iloc[:1]])
                elif not before.empty:
                    power_samples = before.iloc[-1:]
                elif not after.empty:
                    power_samples = after.iloc[:1]
                else:
                    continue

            # Calculate statistics
            mean_power = power_samples['power_draw'].mean()
            min_power = power_samples['power_draw'].min()
            max_power = power_samples['power_draw'].max()
            std_power = power_samples['power_draw'].std() if len(power_samples) > 1 else 0.0

            mean_gpu_util = power_samples['gpu_utilization'].mean()
            mean_memory_util = power_samples['memory_utilization'].mean()

            # Calculate throughput and energy per token
            tokens_in_bin = len(bin_tokens)
            tokens_per_second = tokens_in_bin / duration if duration > 0 else 0

            # Energy = Power × Time
            energy_joules = mean_power * duration
            energy_per_token = energy_joules / tokens_in_bin if tokens_in_bin > 0 else 0

            bin_obj = TokenBin(
                bin_id=bin_id,
                token_start=token_start_idx,
                token_end=token_end_idx - 1,
                tokens_in_bin=tokens_in_bin,
                time_start=time_start,
                time_end=time_end,
                duration=duration,
                mean_power=mean_power,
                min_power=min_power,
                max_power=max_power,
                std_power=std_power,
                mean_gpu_util=mean_gpu_util,
                mean_memory_util=mean_memory_util,
                tokens_per_second=tokens_per_second,
                energy_per_token=energy_per_token
            )

            bins.append(bin_obj)

        return bins

    def get_statistics(self, bins: List[TokenBin]) -> Dict:
        """
        Calculate overall statistics from token bins

        Args:
            bins: List of TokenBin objects

        Returns:
            Dictionary of statistics
        """
        if not bins:
            return {}

        # Extract metrics
        mean_powers = [b.mean_power for b in bins]
        tokens_per_second = [b.tokens_per_second for b in bins]
        energy_per_token = [b.energy_per_token for b in bins]
        gpu_utils = [b.mean_gpu_util for b in bins]

        total_tokens = sum(b.tokens_in_bin for b in bins)
        total_time = sum(b.duration for b in bins)
        total_energy = sum(b.mean_power * b.duration for b in bins)

        return {
            'num_bins': len(bins),
            'bin_size': self.bin_size,
            'total_tokens': total_tokens,
            'total_time': total_time,
            'total_energy': total_energy,
            'power': {
                'mean': np.mean(mean_powers),
                'std': np.std(mean_powers),
                'min': np.min(mean_powers),
                'max': np.max(mean_powers),
                'median': np.median(mean_powers)
            },
            'throughput': {
                'mean_tokens_per_second': np.mean(tokens_per_second),
                'std_tokens_per_second': np.std(tokens_per_second),
                'overall_tokens_per_second': total_tokens / total_time if total_time > 0 else 0
            },
            'energy_per_token': {
                'mean': np.mean(energy_per_token),
                'std': np.std(energy_per_token),
                'min': np.min(energy_per_token),
                'max': np.max(energy_per_token),
                'median': np.median(energy_per_token)
            },
            'gpu_utilization': {
                'mean': np.mean(gpu_utils),
                'std': np.std(gpu_utils)
            }
        }

    def save_bins(self, bins: List[TokenBin], filepath: str):
        """Save token bins to JSON file"""
        bins_dict = [
            {
                'bin_id': b.bin_id,
                'token_start': b.token_start,
                'token_end': b.token_end,
                'tokens_in_bin': b.tokens_in_bin,
                'time_start': b.time_start,
                'time_end': b.time_end,
                'duration': b.duration,
                'mean_power': b.mean_power,
                'min_power': b.min_power,
                'max_power': b.max_power,
                'std_power': b.std_power,
                'mean_gpu_util': b.mean_gpu_util,
                'mean_memory_util': b.mean_memory_util,
                'tokens_per_second': b.tokens_per_second,
                'energy_per_token': b.energy_per_token
            }
            for b in bins
        ]

        with open(filepath, 'w') as f:
            json.dump(bins_dict, f, indent=2)

    def print_summary(self, bins: List[TokenBin], stats: Dict):
        """Print formatted summary of token-aligned power analysis"""
        print("\n" + "="*80)
        print("TOKEN-ALIGNED POWER ANALYSIS")
        print("="*80)

        print(f"\nConfiguration:")
        print(f"  Bin size: {self.bin_size} tokens")
        print(f"  Number of bins: {stats['num_bins']}")
        print(f"  Total tokens: {stats['total_tokens']}")
        print(f"  Total time: {stats['total_time']:.3f}s")

        print(f"\nPower Consumption (per {self.bin_size}-token bin):")
        print(f"  Mean:   {stats['power']['mean']:.1f} ± {stats['power']['std']:.1f} W")
        print(f"  Median: {stats['power']['median']:.1f} W")
        print(f"  Range:  {stats['power']['min']:.1f} - {stats['power']['max']:.1f} W")

        print(f"\nThroughput:")
        print(f"  Mean:    {stats['throughput']['mean_tokens_per_second']:.1f} ± {stats['throughput']['std_tokens_per_second']:.1f} tok/s")
        print(f"  Overall: {stats['throughput']['overall_tokens_per_second']:.1f} tok/s")

        print(f"\nEnergy Efficiency:")
        print(f"  Mean:   {stats['energy_per_token']['mean']:.4f} ± {stats['energy_per_token']['std']:.4f} J/token")
        print(f"  Median: {stats['energy_per_token']['median']:.4f} J/token")
        print(f"  Range:  {stats['energy_per_token']['min']:.4f} - {stats['energy_per_token']['max']:.4f} J/token")
        print(f"  Total:  {stats['total_energy']:.2f} J for {stats['total_tokens']} tokens")

        print(f"\nGPU Utilization:")
        print(f"  Mean: {stats['gpu_utilization']['mean']:.1f} ± {stats['gpu_utilization']['std']:.1f} %")

        print("\n" + "="*80)

        # Show first few bins as example
        if bins:
            print("\nFirst 5 bins (example):")
            print(f"{'Bin':>4} | {'Tokens':>12} | {'Duration':>10} | {'Power':>10} | {'Tok/s':>8} | {'J/tok':>8}")
            print("-" * 80)
            for b in bins[:5]:
                print(f"{b.bin_id:>4} | {b.token_start:>5}-{b.token_end:>5} | "
                      f"{b.duration:>8.3f}s | {b.mean_power:>8.1f}W | "
                      f"{b.tokens_per_second:>7.1f} | {b.energy_per_token:>7.4f}")

        print("="*80)


if __name__ == "__main__":
    # Test the analyzer

    # Simulate token timestamps (100 tokens over 1 second)
    token_timestamps = [
        {'token': i, 'timestamp': 10.0 + i * 0.01, 'phase': 'decoding'}
        for i in range(100)
    ]

    # Simulate GPU metrics (sampled every 50ms)
    gpu_metrics = [
        {
            'timestamp': 10.0 + i * 0.05,
            'power_draw': 200 + np.random.randn() * 10,
            'gpu_utilization': 50 + np.random.randn() * 5,
            'memory_utilization': 80 + np.random.randn() * 2,
            'phase': 'decoding'
        }
        for i in range(25)
    ]

    # Analyze with 10-token bins
    analyzer = TokenPowerAnalyzer(bin_size=10)
    bins = analyzer.align_power_to_tokens(token_timestamps, gpu_metrics, phase_filter='decoding')
    stats = analyzer.get_statistics(bins)
    analyzer.print_summary(bins, stats)
