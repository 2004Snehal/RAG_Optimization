"""Utility: simple timer helpers for latency measurements."""

import time
from typing import Optional
from datetime import datetime
from contextlib import contextmanager

class Timer:
    """Simple timer class for measuring execution time."""
    
    def __init__(self, name: str = "Timer"):
        """
        Initialize the timer.
        
        Args:
            name (str): Name of the timer for identification
        """
        self.name = name
        self.start_time: Optional[datetime] = None
        self.end_time: Optional[datetime] = None
        self.elapsed: float = 0.0
        self._start_perf: Optional[float] = None
    
    def start(self):
        """Start the timer."""
        self.start_time = datetime.now()
        self._start_perf = time.perf_counter()
        self.end_time = None
        self.elapsed = 0.0
    
    def stop(self):
        """Stop the timer and calculate elapsed time."""
        if self._start_perf is None:
            raise RuntimeError("Timer not started")
        
        self.end_time = datetime.now()
        self.elapsed = time.perf_counter() - self._start_perf
    
    def reset(self):
        """Reset the timer."""
        self.start_time = None
        self.end_time = None
        self.elapsed = 0.0
        self._start_perf = None
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()
    
    def __str__(self):
        """String representation of the timer."""
        if self.elapsed > 0:
            return f"{self.name}: {self.elapsed:.3f}s"
        elif self._start_perf is not None:
            current_elapsed = time.perf_counter() - self._start_perf
            return f"{self.name}: {current_elapsed:.3f}s (running)"
        else:
            return f"{self.name}: not started"
    
    def get_elapsed_ms(self) -> float:
        """Get elapsed time in milliseconds."""
        return self.elapsed * 1000.0
    
    def get_elapsed_formatted(self) -> str:
        """Get formatted elapsed time string."""
        if self.elapsed < 1.0:
            return f"{self.elapsed * 1000:.1f}ms"
        elif self.elapsed < 60.0:
            return f"{self.elapsed:.2f}s"
        else:
            minutes = int(self.elapsed // 60)
            seconds = self.elapsed % 60
            return f"{minutes}m {seconds:.1f}s"

class MultiTimer:
    """Timer for measuring multiple operations."""
    
    def __init__(self):
        """Initialize the multi-timer."""
        self.timers = {}
        self.total_time = 0.0
    
    def start_timer(self, name: str):
        """
        Start a named timer.
        
        Args:
            name (str): Name of the timer
        """
        if name in self.timers:
            self.timers[name].start()
        else:
            self.timers[name] = Timer(name)
            self.timers[name].start()
    
    def stop_timer(self, name: str) -> float:
        """
        Stop a named timer and return elapsed time.
        
        Args:
            name (str): Name of the timer
            
        Returns:
            float: Elapsed time in seconds
        """
        if name not in self.timers:
            raise ValueError(f"Timer '{name}' not found")
        
        self.timers[name].stop()
        self.total_time += self.timers[name].elapsed
        return self.timers[name].elapsed
    
    @contextmanager
    def time_operation(self, name: str):
        """
        Context manager for timing an operation.
        
        Args:
            name (str): Name of the operation
        """
        self.start_timer(name)
        try:
            yield
        finally:
            self.stop_timer(name)
    
    def get_timer(self, name: str) -> Optional[Timer]:
        """
        Get a timer by name.
        
        Args:
            name (str): Name of the timer
            
        Returns:
            Optional[Timer]: Timer instance or None
        """
        return self.timers.get(name)
    
    def get_all_times(self) -> dict:
        """
        Get all timer results.
        
        Returns:
            dict: Dictionary of timer names and elapsed times
        """
        return {name: timer.elapsed for name, timer in self.timers.items()}
    
    def get_summary(self) -> str:
        """
        Get a summary of all timers.
        
        Returns:
            str: Formatted summary
        """
        if not self.timers:
            return "No timers recorded"
        
        lines = [f"Total time: {self.total_time:.3f}s"]
        lines.append("Individual timers:")
        
        for name, timer in self.timers.items():
            percentage = (timer.elapsed / self.total_time * 100) if self.total_time > 0 else 0
            lines.append(f"  {name}: {timer.elapsed:.3f}s ({percentage:.1f}%)")
        
        return "\n".join(lines)
    
    def reset(self):
        """Reset all timers."""
        self.timers.clear()
        self.total_time = 0.0

@contextmanager
def time_it(name: str = "Operation"):
    """
    Simple context manager for timing operations.
    
    Args:
        name (str): Name of the operation
        
    Yields:
        Timer: Timer instance
    """
    timer = Timer(name)
    timer.start()
    try:
        yield timer
    finally:
        timer.stop()
        print(f"{timer}")

def measure_latency(func, *args, **kwargs):
    """
    Measure the latency of a function call.
    
    Args:
        func: Function to measure
        *args: Function arguments
        **kwargs: Function keyword arguments
        
    Returns:
        tuple: (result, elapsed_time_seconds)
    """
    start_time = time.perf_counter()
    try:
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start_time
        return result, elapsed
    except Exception as e:
        elapsed = time.perf_counter() - start_time
        raise RuntimeError(f"Function failed after {elapsed:.3f}s: {str(e)}")

def benchmark_function(func, iterations: int = 100, warmup: int = 10):
    """
    Benchmark a function over multiple iterations.
    
    Args:
        func: Function to benchmark
        iterations (int): Number of iterations
        warmup (int): Number of warmup iterations
        
    Returns:
        dict: Benchmark results
    """
    # Warmup
    for _ in range(warmup):
        try:
            func()
        except:
            pass
    
    # Actual benchmark
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        try:
            func()
            elapsed = time.perf_counter() - start
            times.append(elapsed)
        except Exception as e:
            elapsed = time.perf_counter() - start
            times.append(elapsed)
            print(f"Benchmark iteration failed: {e}")
    
    if not times:
        return {
            'error': 'All iterations failed',
            'iterations': 0
        }
    
    # Calculate statistics
    total_time = sum(times)
    avg_time = total_time / len(times)
    min_time = min(times)
    max_time = max(times)
    
    # Calculate percentiles
    sorted_times = sorted(times)
    p50 = sorted_times[len(sorted_times) // 2]
    p90 = sorted_times[int(len(sorted_times) * 0.9)]
    p95 = sorted_times[int(len(sorted_times) * 0.95)]
    p99 = sorted_times[int(len(sorted_times) * 0.99)]
    
    return {
        'iterations': len(times),
        'total_time': total_time,
        'avg_time': avg_time,
        'min_time': min_time,
        'max_time': max_time,
        'p50': p50,
        'p90': p90,
        'p95': p95,
        'p99': p99,
        'throughput': len(times) / total_time if total_time > 0 else 0
    }

if __name__ == "__main__":
    # Example usage
    print("Testing timer utilities...")
    
    # Test basic timer
    with time_it("Basic operation"):
        time.sleep(0.1)
    
    # Test multi-timer
    multi_timer = MultiTimer()
    
    with multi_timer.time_operation("operation_1"):
        time.sleep(0.05)
    
    with multi_timer.time_operation("operation_2"):
        time.sleep(0.03)
    
    print("\nMulti-timer summary:")
    print(multi_timer.get_summary())
    
    # Test benchmark
    def test_function():
        return sum(range(1000))
    
    print("\nBenchmarking test function...")
    results = benchmark_function(test_function, iterations=50, warmup=5)
    
    print(f"Benchmark results:")
    print(f"  Average time: {results['avg_time']:.6f}s")
    print(f"  Min/Max: {results['min_time']:.6f}s / {results['max_time']:.6f}s")
    print(f"  P50/P90/P95: {results['p50']:.6f}s / {results['p90']:.6f}s / {results['p95']:.6f}s")
    print(f"  Throughput: {results['throughput']:.0f} ops/sec")
