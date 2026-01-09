"""
GPU Power Monitoring Utility
Monitors GPU power consumption, utilization, memory usage, and temperature.

Improvements over the original:
- Tracks explicit phase change events to compute accurate phase durations.
- Optionally takes an immediate sample when phase changes to avoid missing short phases.
- Computes energy via timestamp deltas (sum(power * dt)) to handle sampling jitter.
- Can return expected phases even if no samples exist for them.
- Robust summary printing when samples are missing.
"""

import time
import threading
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, asdict
import json

import pynvml


@dataclass
class GPUMetrics:
    """GPU metrics at a single point in time."""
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


@dataclass
class PhaseEvent:
    """A phase change marker."""
    timestamp: float
    phase: str


class GPUMonitor:
    """
    Monitors GPU metrics in a separate thread at specified intervals.

    Notes for LLM profiling:
    - If you can truly detect TTFT (streaming), call set_phase("prefill") at start,
      set_phase("decoding") when first tokens arrive, and set_phase("idle") at end.
    - If you cannot separate phases (blocking generate), use a single phase like
      set_phase("inference") for the whole run to avoid misleading splits.
    """

    def __init__(
        self,
        gpu_id: int = 0,
        sample_interval: float = 0.1,
        *,
        verbose: bool = True,
        expected_phases: Optional[List[str]] = None,
        sample_on_phase_change: bool = True,
    ):
        """
        Args:
            gpu_id: GPU device ID to monitor
            sample_interval: Sampling interval in seconds
            verbose: Print status messages (start/stop/phase changes)
            expected_phases: Phases to always include in get_phase_statistics()
                             even if they have 0 samples. If None, uses defaults.
            sample_on_phase_change: If True, capture an immediate metric sample on
                                    set_phase() to better align phase boundaries.
        """
        if sample_interval <= 0:
            raise ValueError("sample_interval must be > 0")

        self.gpu_id = gpu_id
        self.sample_interval = sample_interval
        self.verbose = verbose
        self.sample_on_phase_change = sample_on_phase_change

        # Monitoring state
        self.monitoring = False
        self.monitor_thread: Optional[threading.Thread] = None

        # Data
        self.metrics: List[GPUMetrics] = []
        self.phase_events: List[PhaseEvent] = []

        self.current_phase = "idle"
        self.lock = threading.Lock()

        self.monitor_start_ts: Optional[float] = None
        self.monitor_end_ts: Optional[float] = None

        self.expected_phases = expected_phases or [
            "idle",
            "model_loading",
            "prefill",
            "decoding",
            "inference",
        ]

        # Initialize NVML
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(gpu_id)

    def __del__(self):
        """Cleanup NVML on deletion."""
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass

    def _log(self, msg: str) -> None:
        if self.verbose:
            print(msg)

    def get_current_metrics(self) -> Optional[GPUMetrics]:
        """Get current GPU metrics (single snapshot)."""
        try:
            # Capture phase without holding the lock during NVML calls
            with self.lock:
                phase = self.current_phase

            power_draw = pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0
            power_limit = pynvml.nvmlDeviceGetPowerManagementLimit(self.handle) / 1000.0

            utilization = pynvml.nvmlDeviceGetUtilizationRates(self.handle)
            gpu_util = float(utilization.gpu)

            memory_info = pynvml.nvmlDeviceGetMemoryInfo(self.handle)
            memory_used = memory_info.used / (1024 ** 2)
            memory_total = memory_info.total / (1024 ** 2)
            memory_util = (memory_info.used / memory_info.total) * 100.0 if memory_info.total else 0.0

            temperature = float(
                pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU)
            )

            # Clock queries can fail on some setups; keep resilient.
            try:
                clock_speed = float(pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM))
            except Exception:
                clock_speed = float("nan")

            return GPUMetrics(
                timestamp=time.time(),
                power_draw=float(power_draw),
                power_limit=float(power_limit),
                gpu_utilization=float(gpu_util),
                memory_used=float(memory_used),
                memory_total=float(memory_total),
                memory_utilization=float(memory_util),
                temperature=float(temperature),
                clock_speed=float(clock_speed),
                phase=phase,
            )
        except Exception as e:
            self._log(f"Error reading GPU metrics: {e}")
            return None

    def _append_metrics(self, m: GPUMetrics) -> None:
        with self.lock:
            self.metrics.append(m)

    def _monitoring_loop(self) -> None:
        """Internal monitoring loop running in separate thread."""
        while self.monitoring:
            m = self.get_current_metrics()
            if m is not None:
                self._append_metrics(m)
            time.sleep(self.sample_interval)

    def start_monitoring(self, *, clear: bool = False) -> None:
        """Start monitoring GPU metrics."""
        if self.monitoring:
            self._log("Monitoring already started")
            return

        if clear:
            self.clear_metrics(clear_phase_events=True)

        self.monitor_start_ts = time.time()
        self.monitor_end_ts = None

        # Record initial phase event at start
        with self.lock:
            self.phase_events.append(PhaseEvent(timestamp=self.monitor_start_ts, phase=self.current_phase))

        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self.monitor_thread.start()
        self._log(f"GPU monitoring started (sampling every {self.sample_interval}s)")

        # Optional immediate sample right after start
        if self.sample_on_phase_change:
            m = self.get_current_metrics()
            if m is not None:
                self._append_metrics(m)

    def stop_monitoring(self) -> None:
        """Stop monitoring GPU metrics."""
        if not self.monitoring:
            self._log("Monitoring not running")
            return

        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)

        self.monitor_end_ts = time.time()
        self._log("GPU monitoring stopped")

        # Optional final sample at stop to better close out energy integration
        if self.sample_on_phase_change:
            m = self.get_current_metrics()
            if m is not None:
                self._append_metrics(m)

    def set_phase(self, phase: str) -> None:
        """Set current execution phase (and record event)."""
        now = time.time()
        with self.lock:
            if phase == self.current_phase:
                return
            self.current_phase = phase
            self.phase_events.append(PhaseEvent(timestamp=now, phase=phase))

        self._log(f"Phase changed to: {phase}")

        # Optional immediate sample to align phase boundary with a datapoint
        if self.monitoring and self.sample_on_phase_change:
            m = self.get_current_metrics()
            if m is not None:
                self._append_metrics(m)

    def get_metrics(self) -> List[GPUMetrics]:
        """Get collected metrics."""
        with self.lock:
            return list(self.metrics)

    def get_phase_events(self) -> List[PhaseEvent]:
        """Get the phase change timeline."""
        with self.lock:
            return list(self.phase_events)

    def clear_metrics(self, *, clear_phase_events: bool = False) -> None:
        """Clear collected metrics (and optionally phase events)."""
        with self.lock:
            self.metrics.clear()
            if clear_phase_events:
                self.phase_events.clear()

    def save_metrics(self, filepath: str) -> None:
        """Save metrics to JSON file (list of per-sample dicts, backward compatible)."""
        with self.lock:
            metrics_dict = [asdict(m) for m in self.metrics]

        with open(filepath, "w") as f:
            json.dump(metrics_dict, f, indent=2)
        self._log(f"Metrics saved to {filepath}")

    def save_session(self, filepath: str) -> None:
        """Save metrics + phase events to a JSON file (richer format)."""
        with self.lock:
            payload = {
                "monitor_start_ts": self.monitor_start_ts,
                "monitor_end_ts": self.monitor_end_ts,
                "metrics": [asdict(m) for m in self.metrics],
                "phase_events": [asdict(e) for e in self.phase_events],
            }
        with open(filepath, "w") as f:
            json.dump(payload, f, indent=2)
        self._log(f"Session saved to {filepath}")

    def _compute_phase_durations(self, start_ts: float, end_ts: float) -> Dict[str, float]:
        """
        Compute wall-clock durations per phase from phase_events.
        This works even if some phases have 0 metric samples.
        """
        with self.lock:
            events = list(self.phase_events)

        # Keep only events within the monitoring window (plus the last event before start)
        events_sorted = sorted(events, key=lambda e: e.timestamp)
        trimmed: List[PhaseEvent] = []

        # Find last event at/before start_ts to seed the initial phase
        seed = None
        for e in events_sorted:
            if e.timestamp <= start_ts:
                seed = e
            else:
                break
        if seed is None:
            seed = PhaseEvent(timestamp=start_ts, phase=self.current_phase)

        trimmed.append(PhaseEvent(timestamp=start_ts, phase=seed.phase))

        # Add events inside (start_ts, end_ts]
        for e in events_sorted:
            if start_ts < e.timestamp <= end_ts:
                trimmed.append(e)

        durations: Dict[str, float] = {}
        for i in range(len(trimmed)):
            t0 = trimmed[i].timestamp
            t1 = trimmed[i + 1].timestamp if i + 1 < len(trimmed) else end_ts
            dt = max(0.0, t1 - t0)
            ph = trimmed[i].phase
            durations[ph] = durations.get(ph, 0.0) + dt

        return durations

    def get_phase_statistics(self, expected_phases: Optional[List[str]] = None) -> Dict[str, Dict[str, Any]]:
        """
        Calculate statistics for each phase.

        Returns dict:
          stats[phase] = {
            'duration_seconds': float,
            'samples': int,
            'power': {'mean': float|None, 'min': float|None, 'max': float|None, 'total_energy_joules': float|None},
            'gpu_utilization': {...},
            'memory_utilization': {...},
            'temperature': {...}
          }

        If a phase has 0 samples, means/min/max/energy will be None (duration may still be > 0 if phase_events exist).
        """
        with self.lock:
            metrics = list(self.metrics)

        if self.monitor_start_ts is not None:
            start_ts = self.monitor_start_ts
        else:
            start_ts = metrics[0].timestamp if metrics else time.time()

        end_ts = self.monitor_end_ts or (metrics[-1].timestamp if metrics else time.time())

        # Phase durations from events (more accurate than sample-based)
        durations_by_phase = self._compute_phase_durations(start_ts, end_ts)

        # Integrate energy & compute time-weighted means using metric-to-metric dt
        energy_j: Dict[str, float] = {}
        dt_sum: Dict[str, float] = {}

        wsum_power: Dict[str, float] = {}
        wsum_gpu: Dict[str, float] = {}
        wsum_mem: Dict[str, float] = {}
        wsum_temp: Dict[str, float] = {}

        # Sample lists for min/max
        samples_by_phase: Dict[str, List[GPUMetrics]] = {}
        for m in metrics:
            samples_by_phase.setdefault(m.phase, []).append(m)

        for i, m in enumerate(metrics):
            t0 = m.timestamp
            t1 = metrics[i + 1].timestamp if i + 1 < len(metrics) else end_ts
            dt = max(0.0, t1 - t0)
            if dt == 0.0:
                continue

            ph = m.phase
            energy_j[ph] = energy_j.get(ph, 0.0) + (m.power_draw * dt)
            dt_sum[ph] = dt_sum.get(ph, 0.0) + dt

            wsum_power[ph] = wsum_power.get(ph, 0.0) + (m.power_draw * dt)
            wsum_gpu[ph] = wsum_gpu.get(ph, 0.0) + (m.gpu_utilization * dt)
            wsum_mem[ph] = wsum_mem.get(ph, 0.0) + (m.memory_utilization * dt)
            wsum_temp[ph] = wsum_temp.get(ph, 0.0) + (m.temperature * dt)

        phases = set(samples_by_phase.keys()) | set(durations_by_phase.keys())
        for ph in (expected_phases or self.expected_phases):
            phases.add(ph)

        # Build statistics
        statistics: Dict[str, Dict[str, Any]] = {}
        for ph in sorted(phases):
            phase_samples = samples_by_phase.get(ph, [])
            n = len(phase_samples)

            duration = float(durations_by_phase.get(ph, 0.0))

            if n > 0:
                power_vals = [x.power_draw for x in phase_samples]
                gpu_vals = [x.gpu_utilization for x in phase_samples]
                mem_vals = [x.memory_utilization for x in phase_samples]
                temp_vals = [x.temperature for x in phase_samples]

                # Time-weighted means if we have dt coverage; else fallback to simple mean.
                dt_cov = dt_sum.get(ph, 0.0)
                if dt_cov > 0:
                    power_mean = wsum_power[ph] / dt_cov
                    gpu_mean = wsum_gpu[ph] / dt_cov
                    mem_mean = wsum_mem[ph] / dt_cov
                    temp_mean = wsum_temp[ph] / dt_cov
                    total_energy = energy_j.get(ph, 0.0)
                else:
                    power_mean = sum(power_vals) / n
                    gpu_mean = sum(gpu_vals) / n
                    mem_mean = sum(mem_vals) / n
                    temp_mean = sum(temp_vals) / n
                    total_energy = None
            else:
                power_vals = []
                gpu_vals = []
                mem_vals = []
                temp_vals = []
                power_mean = None
                gpu_mean = None
                mem_mean = None
                temp_mean = None
                total_energy = None

            statistics[ph] = {
                "duration_seconds": duration,
                "samples": n,
                "power": {
                    "mean": power_mean,
                    "min": min(power_vals) if power_vals else None,
                    "max": max(power_vals) if power_vals else None,
                    "total_energy_joules": total_energy,
                },
                "gpu_utilization": {
                    "mean": gpu_mean,
                    "min": min(gpu_vals) if gpu_vals else None,
                    "max": max(gpu_vals) if gpu_vals else None,
                },
                "memory_utilization": {
                    "mean": mem_mean,
                    "min": min(mem_vals) if mem_vals else None,
                    "max": max(mem_vals) if mem_vals else None,
                },
                "temperature": {
                    "mean": temp_mean,
                    "min": min(temp_vals) if temp_vals else None,
                    "max": max(temp_vals) if temp_vals else None,
                },
            }

        return statistics

    def print_summary(
        self,
        *,
        expected_phases: Optional[List[str]] = None,
        include_empty: bool = False,
    ) -> None:
        """Print summary statistics."""
        stats = self.get_phase_statistics(expected_phases=expected_phases)

        def fmt(x: Optional[float], spec: str) -> str:
            if x is None:
                return "n/a"
            try:
                return format(x, spec)
            except Exception:
                return "n/a"

        print("\n" + "=" * 80)
        print("GPU POWER CONSUMPTION SUMMARY")
        print("=" * 80)

        any_printed = False
        for phase, data in stats.items():
            duration = data["duration_seconds"]
            samples = data["samples"]

            if not include_empty and (duration <= 0.0 and samples == 0):
                continue

            any_printed = True
            p = data["power"]
            g = data["gpu_utilization"]
            m = data["memory_utilization"]
            t = data["temperature"]

            print(f"\nPhase: {phase.upper()}")
            print(f"  Duration: {duration:.2f}s ({samples} samples)")
            print("  Power Draw:")
            print(f"    Mean: {fmt(p['mean'], '.2f')}W")
            print(f"    Min:  {fmt(p['min'], '.2f')}W")
            print(f"    Max:  {fmt(p['max'], '.2f')}W")
            print(f"    Total Energy: {fmt(p['total_energy_joules'], '.2f')}J")
            print("  GPU Utilization:")
            print(f"    Mean: {fmt(g['mean'], '.1f')}%")
            print(f"    Min:  {fmt(g['min'], '.1f')}%")
            print(f"    Max:  {fmt(g['max'], '.1f')}%")
            print("  Memory Utilization:")
            print(f"    Mean: {fmt(m['mean'], '.1f')}%")
            print(f"    Min:  {fmt(m['min'], '.1f')}%")
            print(f"    Max:  {fmt(m['max'], '.1f')}%")
            print("  Temperature:")
            print(f"    Mean: {fmt(t['mean'], '.1f')}°C")
            print(f"    Min:  {fmt(t['min'], '.1f')}°C")
            print(f"    Max:  {fmt(t['max'], '.1f')}°C")

        if not any_printed:
            print("\n(no samples collected)")

        print("\n" + "=" * 80)


if __name__ == "__main__":
    # Test the monitor
    monitor = GPUMonitor(gpu_id=0, sample_interval=0.1, verbose=True)

    monitor.start_monitoring(clear=True)

    monitor.set_phase("test_phase_1")
    time.sleep(2)

    monitor.set_phase("test_phase_2")
    time.sleep(2)

    monitor.set_phase("idle")
    monitor.stop_monitoring()

    monitor.print_summary(include_empty=True)
    monitor.save_metrics("test_metrics.json")
    monitor.save_session("test_session.json")
