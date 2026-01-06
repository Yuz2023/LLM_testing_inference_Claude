"""
Progress tracking and logging utilities
Provides real-time feedback during LLM testing
"""

import sys
import logging
from tqdm import tqdm
from typing import Optional, Callable
import time


class ProgressTracker:
    """
    Unified progress tracking for LLM inference testing
    """

    def __init__(self, verbose: bool = True):
        """
        Initialize progress tracker

        Args:
            verbose: Enable verbose output
        """
        self.verbose = verbose
        self.current_bar: Optional[tqdm] = None

    def start_task(self, description: str, total: Optional[int] = None, unit: str = "it"):
        """
        Start a new progress task

        Args:
            description: Task description
            total: Total items (None for indefinite)
            unit: Unit name (e.g., "tokens", "steps", "MB")
        """
        if self.current_bar is not None:
            self.current_bar.close()

        if total is not None:
            self.current_bar = tqdm(
                total=total,
                desc=description,
                unit=unit,
                ncols=100,
                disable=not self.verbose,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]'
            )
        else:
            self.current_bar = tqdm(
                desc=description,
                unit=unit,
                ncols=100,
                disable=not self.verbose,
                bar_format='{desc}: {n_fmt} {unit} [{elapsed}]'
            )

    def update(self, n: int = 1):
        """Update progress by n steps"""
        if self.current_bar is not None:
            self.current_bar.update(n)

    def set_postfix(self, **kwargs):
        """Set postfix information (e.g., speed, memory)"""
        if self.current_bar is not None:
            self.current_bar.set_postfix(**kwargs)

    def finish_task(self):
        """Finish current task"""
        if self.current_bar is not None:
            self.current_bar.close()
            self.current_bar = None

    def print_status(self, message: str, level: str = "info"):
        """
        Print status message

        Args:
            message: Message to print
            level: Message level (info, success, warning, error)
        """
        if not self.verbose:
            return

        colors = {
            'info': '\033[94m',      # Blue
            'success': '\033[92m',   # Green
            'warning': '\033[93m',   # Yellow
            'error': '\033[91m',     # Red
            'reset': '\033[0m'       # Reset
        }

        symbols = {
            'info': 'ℹ',
            'success': '✓',
            'warning': '⚠',
            'error': '✗'
        }

        color = colors.get(level, colors['info'])
        symbol = symbols.get(level, 'ℹ')
        reset = colors['reset']

        # Clear current line if progress bar exists
        if self.current_bar is not None:
            self.current_bar.clear()

        print(f"{color}{symbol} {message}{reset}")

        # Refresh progress bar
        if self.current_bar is not None:
            self.current_bar.refresh()


def setup_logging(log_file: Optional[str] = None, level: int = logging.INFO):
    """
    Setup logging configuration

    Args:
        log_file: Path to log file (None for console only)
        level: Logging level
    """
    # Create formatters
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    simple_formatter = logging.Formatter(
        '%(levelname)s: %(message)s'
    )

    # Get root logger
    logger = logging.getLogger()
    logger.setLevel(level)

    # Remove existing handlers
    logger.handlers = []

    # Console handler with simple format
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(simple_formatter)
    logger.addHandler(console_handler)

    # File handler with detailed format
    if log_file:
        file_handler = logging.FileHandler(log_file, mode='a')
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(detailed_formatter)
        logger.addHandler(file_handler)

    return logger


class TokenGenerationProgressCallback:
    """
    Callback for tracking token generation progress in real-time
    """

    def __init__(self, max_tokens: int, tracker: ProgressTracker):
        """
        Initialize callback

        Args:
            max_tokens: Maximum tokens to generate
            tracker: Progress tracker instance
        """
        self.max_tokens = max_tokens
        self.tracker = tracker
        self.start_time = None
        self.token_count = 0

    def start(self):
        """Start token generation tracking"""
        self.start_time = time.time()
        self.token_count = 0
        self.tracker.start_task(
            "Generating tokens",
            total=self.max_tokens,
            unit="tok"
        )

    def on_token_generated(self):
        """Called when a token is generated"""
        self.token_count += 1
        elapsed = time.time() - self.start_time

        if elapsed > 0:
            tokens_per_sec = self.token_count / elapsed
            self.tracker.set_postfix(tok_per_sec=f"{tokens_per_sec:.1f}")

        self.tracker.update(1)

    def finish(self):
        """Finish token generation tracking"""
        self.tracker.finish_task()


def format_bytes(bytes_value: float) -> str:
    """
    Format bytes to human-readable string

    Args:
        bytes_value: Value in bytes

    Returns:
        Formatted string (e.g., "1.5 GB")
    """
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if bytes_value < 1024.0:
            return f"{bytes_value:.2f} {unit}"
        bytes_value /= 1024.0
    return f"{bytes_value:.2f} PB"


def format_time(seconds: float) -> str:
    """
    Format seconds to human-readable string

    Args:
        seconds: Time in seconds

    Returns:
        Formatted string (e.g., "1m 23s")
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.0f}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


class ErrorHandler:
    """
    Enhanced error handling with helpful messages
    """

    @staticmethod
    def handle_cuda_error(error: Exception, tracker: ProgressTracker):
        """Handle CUDA-related errors"""
        tracker.print_status("CUDA Error Detected", "error")

        error_msg = str(error).lower()

        if "out of memory" in error_msg:
            tracker.print_status(
                "GPU ran out of memory. Try these solutions:",
                "warning"
            )
            print("  1. Use quantization: --quantize --quant-bits 4")
            print("  2. Reduce batch size or generation length")
            print("  3. Use a smaller model")
            print("  4. Clear GPU memory: nvidia-smi --gpu-reset")

        elif "no cuda" in error_msg or "cuda unavailable" in error_msg:
            tracker.print_status(
                "CUDA not available. Check:",
                "warning"
            )
            print("  1. NVIDIA drivers installed (nvidia-smi)")
            print("  2. PyTorch installed with CUDA support")
            print("  3. GPU is visible to system")

        else:
            tracker.print_status(
                f"CUDA error: {error}",
                "error"
            )

    @staticmethod
    def handle_model_error(error: Exception, model_name: str, tracker: ProgressTracker):
        """Handle model loading errors"""
        tracker.print_status(f"Error loading model: {model_name}", "error")

        error_msg = str(error).lower()

        if "404" in error_msg or "not found" in error_msg:
            tracker.print_status(
                "Model not found on HuggingFace Hub. Check:",
                "warning"
            )
            print(f"  1. Model name is correct: {model_name}")
            print("  2. You have internet connection")
            print("  3. Model exists on https://huggingface.co/")

        elif "authentication" in error_msg or "401" in error_msg or "403" in error_msg:
            tracker.print_status(
                "Authentication required. Try:",
                "warning"
            )
            print("  1. Login: huggingface-cli login")
            print("  2. Accept model terms on HuggingFace website")
            print("  3. Check if model requires special access")

        elif "out of memory" in error_msg:
            tracker.print_status(
                "Not enough memory to load model. Try:",
                "warning"
            )
            print("  1. Use quantization: --quantize --quant-bits 8")
            print("  2. Use 4-bit quantization for larger models")
            print("  3. Close other applications")
            print("  4. Use a smaller model")

        else:
            tracker.print_status(
                f"Model loading error: {error}",
                "error"
            )

    @staticmethod
    def handle_document_error(error: Exception, doc_path: str, tracker: ProgressTracker):
        """Handle document processing errors"""
        tracker.print_status(f"Error processing document: {doc_path}", "error")

        error_msg = str(error).lower()

        if "no such file" in error_msg or "not found" in error_msg:
            tracker.print_status(
                "Document file not found. Check:",
                "warning"
            )
            print(f"  1. Path is correct: {doc_path}")
            print("  2. File exists in the specified location")
            print("  3. Try using absolute path")

        elif "unsupported file type" in error_msg:
            tracker.print_status(
                "Unsupported file format. Supported formats:",
                "warning"
            )
            print("  - PDF (.pdf)")
            print("  - Text (.txt)")
            print("  - Markdown (.md)")
            print("  - JSON (.json)")
            print("\n  See examples/ directory for sample documents")

        elif "pypdf2" in error_msg:
            tracker.print_status(
                "PyPDF2 not installed (required for PDF processing):",
                "warning"
            )
            print("  Install with: pip install PyPDF2")

        else:
            tracker.print_status(
                f"Document error: {error}",
                "error"
            )


if __name__ == "__main__":
    # Test progress tracking
    tracker = ProgressTracker()

    tracker.print_status("Starting test...", "info")

    # Test file download simulation
    tracker.start_task("Downloading model", total=100, unit="MB")
    for i in range(100):
        time.sleep(0.01)
        tracker.update(1)
    tracker.finish_task()

    tracker.print_status("Download complete!", "success")

    # Test token generation
    tracker.start_task("Generating tokens", total=50, unit="tok")
    for i in range(50):
        time.sleep(0.02)
        tracker.set_postfix(tok_per_sec=f"{(i+1)/((i+1)*0.02):.1f}")
        tracker.update(1)
    tracker.finish_task()

    tracker.print_status("Generation complete!", "success")

    # Test error handling
    ErrorHandler.handle_cuda_error(
        Exception("CUDA out of memory"),
        tracker
    )
