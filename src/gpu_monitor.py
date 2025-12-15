"""
GPU Power Monitoring Utility
Monitors GPU power consumption, utilization, memory usage, and temperature
"""

import time
import threading
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from datetime import datetime
import pynvml
import json


@dataclass
class GPUMetrics:
    """Data class for GPU metrics at a single point in time"""
    timestamp: float
    power_draw: float  # Watts
    power_limit: float  # Watts
    gpu_utilization: float  # Percentage
    memory_used: float  # MB
    memory_total: float  # MB
    memory_utilization: float  # Percentage
    temperature: float  # Celsius
    clock_speed: float  # MHz
    phase: str  # Current execution phase


class GPUMonitor:
    """
    Monitors GPU metrics in a separate thread at specified intervals
    """

    def __init__(self, gpu_id: int = 0, sample_interval: float = 0.1):
        """
        Initialize GPU monitor

        Args:
            gpu_id: GPU device ID to monitor
            sample_interval: Sampling interval in seconds
        """
        self.gpu_id = gpu_id
        self.sample_interval = sample_interval
        self.monitoring = False
        self.monitor_thread: Optional[threading.Thread] = None
        self.metrics: List[GPUMetrics] = []
        self.current_phase = "idle"
        self.lock = threading.Lock()

        # Initialize NVML
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)

    def __del__(self):
        """Cleanup NVML on deletion"""
        try:
            pynvml.nvmlShutdown()
        except:
            pass

    def get_current_metrics(self) -> GPUMetrics:
        """Get current GPU metrics"""
        try:
            power_draw = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0  # Convert to Watts
            power_limit = pynvml.nvmlDeviceGetPowerManagementLimit(self.handle) / 1000.0

            utilization = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            gpu_util = utilization.gpu

            memory_info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            memory_used = memory_info.used / (1024 ** 2)  # Convert to MB
            memory_total = memory_info.total / (1024 ** 2)
            memory_util = (memory_info.used / memory_info.total) * 100

            temperature = pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)

            clock_speed = pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM)

            return GPUMetrics(
                timestamp=time.time(),
                power_draw=power_draw,
                power_limit=power_limit,
                gpu_utilization=gpu_util,
                memory_used=memory_used,
                memory_total=memory_total,
                memory_utilization=memory_util,
                temperature=temperature,
                clock_speed=clock_speed,
                phase=self.current_phase
            )
        except Exception as e:
            print(f"Error reading GPU metrics: {e}")
            return None

    def _monitoring_loop(self):
        """Internal monitoring loop running in separate thread"""
        while self.monitoring:
            metrics = self.get_current_metrics()
            if metrics:
                with self.lock:
                    self.metrics.append(metrics)
            time.sleep(self.sample_interval)

    def start_monitoring(self):
        """Start monitoring GPU metrics"""
        if self.monitoring:
            print("Monitoring already started")
            return

        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self.monitor_thread.start()
        print(f"GPU monitoring started (sampling every {self.sample_interval}s)")

    def stop_monitoring(self):
        """Stop monitoring GPU metrics"""
        if not self.monitoring:
            print("Monitoring not running")
            return

        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)
        print("GPU monitoring stopped")

    def set_phase(self, phase: str):
        """Set current execution phase"""
        with self.lock:
            self.current_phase = phase
            print(f"Phase changed to: {phase}")

    def get_metrics(self) -> List[GPUMetrics]:
        """Get collected metrics"""
        with self.lock:
            return self.metrics.copy()

    def clear_metrics(self):
        """Clear collected metrics"""
        with self.lock:
            self.metrics.clear()

    def save_metrics(self, filepath: str):
        """Save metrics to JSON file"""
        with self.lock:
            metrics_dict = [asdict(m) for m in self.metrics]

        with open(filepath, 'w') as f:
            json.dump(metrics_dict, f, indent=2)
        print(f"Metrics saved to {filepath}")

    def get_phase_statistics(self) -> Dict[str, Dict]:
        """Calculate statistics for each phase"""
        with self.lock:
            metrics = self.metrics.copy()

        if not metrics:
            return {}

        phases = {}
        for m in metrics:
            if m.phase not in phases:
                phases[m.phase] = []
            phases[m.phase].append(m)

        statistics = {}
        for phase, phase_metrics in phases.items():
            power_draws = [m.power_draw for m in phase_metrics]
            gpu_utils = [m.gpu_utilization for m in phase_metrics]
            mem_utils = [m.memory_utilization for m in phase_metrics]
            temps = [m.temperature for m in phase_metrics]

            statistics[phase] = {
                'duration_seconds': phase_metrics[-1].timestamp - phase_metrics[0].timestamp,
                'samples': len(phase_metrics),
                'power': {
                    'mean': sum(power_draws) / len(power_draws),
                    'min': min(power_draws),
                    'max': max(power_draws),
                    'total_energy_joules': sum(power_draws) * self.sample_interval
                },
                'gpu_utilization': {
                    'mean': sum(gpu_utils) / len(gpu_utils),
                    'min': min(gpu_utils),
                    'max': max(gpu_utils)
                },
                'memory_utilization': {
                    'mean': sum(mem_utils) / len(mem_utils),
                    'min': min(mem_utils),
                    'max': max(mem_utils)
                },
                'temperature': {
                    'mean': sum(temps) / len(temps),
                    'min': min(temps),
                    'max': max(temps)
                }
            }

        return statistics

    def print_summary(self):
        """Print summary statistics"""
        stats = self.get_phase_statistics()

        print("\n" + "="*80)
        print("GPU POWER CONSUMPTION SUMMARY")
        print("="*80)

        for phase, data in stats.items():
            print(f"\nPhase: {phase.upper()}")
            print(f"  Duration: {data['duration_seconds']:.2f}s ({data['samples']} samples)")
            print(f"  Power Draw:")
            print(f"    Mean: {data['power']['mean']:.2f}W")
            print(f"    Min:  {data['power']['min']:.2f}W")
            print(f"    Max:  {data['power']['max']:.2f}W")
            print(f"    Total Energy: {data['power']['total_energy_joules']:.2f}J")
            print(f"  GPU Utilization:")
            print(f"    Mean: {data['gpu_utilization']['mean']:.1f}%")
            print(f"    Min:  {data['gpu_utilization']['min']:.1f}%")
            print(f"    Max:  {data['gpu_utilization']['max']:.1f}%")
            print(f"  Memory Utilization:")
            print(f"    Mean: {data['memory_utilization']['mean']:.1f}%")
            print(f"  Temperature:")
            print(f"    Mean: {data['temperature']['mean']:.1f}°C")
            print(f"    Max:  {data['temperature']['max']:.1f}°C")

        print("\n" + "="*80)


if __name__ == "__main__":
    # Test the monitor
    monitor = GPUMonitor(gpu_id=0, sample_interval=0.1)

    monitor.start_monitoring()

    monitor.set_phase("test_phase_1")
    time.sleep(2)

    monitor.set_phase("test_phase_2")
    time.sleep(2)

    monitor.stop_monitoring()

    monitor.print_summary()
    monitor.save_metrics("test_metrics.json")
