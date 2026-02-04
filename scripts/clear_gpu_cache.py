"""Clear GPU cache for CUDA or MPS devices.

This script detects the available GPU backend (CUDA for NVIDIA or MPS for Apple Silicon)
and clears all GPU memory cache. It can also identify and kill processes using the GPU.

Usage:
    python scripts/clear_gpu_cache.py [--kill]
    
Options:
    --kill    Kill all processes using the GPU (use with caution!)
"""
import sys
import gc
import subprocess
import os
import signal
import argparse


def format_memory(bytes_val):
    """Format bytes to human-readable format."""
    for unit in ["B", "KB", "MB", "GB"]:
        if bytes_val < 1024.0:
            return f"{bytes_val:.2f} {unit}"
        bytes_val /= 1024.0
    return f"{bytes_val:.2f} TB"


def get_cuda_processes():
    """Get list of processes using CUDA GPUs."""
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )

        if result.returncode != 0:
            return []

        processes = []
        for line in result.stdout.strip().split("\n"):
            if line:
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    processes.append(
                        {
                            "pid": int(parts[0]),
                            "name": parts[1],
                            "memory_mb": float(parts[2]),
                        }
                    )
        return processes
    except (subprocess.TimeoutExpired, FileNotFoundError, ValueError):
        return []


def kill_cuda_processes(processes):
    """Kill processes using CUDA GPUs."""
    killed = []
    for proc in processes:
        try:
            print(f"   🔪 Killing PID {proc['pid']} ({proc['name']}) - {proc['memory_mb']:.0f} MB")
            os.kill(proc["pid"], signal.SIGTERM)
            killed.append(proc["pid"])
        except (ProcessLookupError, PermissionError) as e:
            print(f"   ⚠️  Could not kill PID {proc['pid']}: {e}")
    return killed


def clear_cuda_cache(kill_processes=False):
    """Clear CUDA GPU cache."""
    import torch

    if not torch.cuda.is_available():
        print("❌ CUDA is not available on this system")
        return False

    device_count = torch.cuda.device_count()
    print(f"🔍 Found {device_count} CUDA device(s)")

    processes = get_cuda_processes()
    if processes:
        print(f"\n⚠️  Found {len(processes)} process(es) using GPU:")
        for proc in processes:
            print(f"   • PID {proc['pid']}: {proc['name']} - {proc['memory_mb']:.0f} MB")

        if kill_processes:
            print(f"\n🔪 Killing GPU processes...")
            killed = kill_cuda_processes(processes)
            print(f"   ✅ Killed {len(killed)} process(es)")
            import time

            time.sleep(1)
        else:
            print(f"\n💡 Run with --kill flag to terminate these processes")

    for i in range(device_count):
        device_name = torch.cuda.get_device_name(i)
        print(f"\n📱 Device {i}: {device_name}")

        allocated_before = torch.cuda.memory_allocated(i)
        reserved_before = torch.cuda.memory_reserved(i)
        print(f"   Before - Allocated: {format_memory(allocated_before)}")
        print(f"   Before - Reserved:  {format_memory(reserved_before)}")

        torch.cuda.empty_cache()
        torch.cuda.synchronize(i)

        allocated_after = torch.cuda.memory_allocated(i)
        reserved_after = torch.cuda.memory_reserved(i)
        print(f"   After  - Allocated: {format_memory(allocated_after)}")
        print(f"   After  - Reserved:  {format_memory(reserved_after)}")
        print(f"   ✅ Freed: {format_memory(reserved_before - reserved_after)}")

    return True


def get_mps_processes():
    """Get list of Python processes that might be using MPS."""
    try:
        result = subprocess.run(["ps", "aux"], capture_output=True, text=True, timeout=5)

        if result.returncode != 0:
            return []

        processes = []
        current_pid = os.getpid()

        for line in result.stdout.split("\n"):
            if "python" in line.lower() and str(current_pid) not in line:
                parts = line.split()
                if len(parts) >= 11:
                    try:
                        pid = int(parts[1])
                        mem_percent = float(parts[3])
                        cmd = " ".join(parts[10:])
                        if mem_percent > 1.0:
                            processes.append(
                                {
                                    "pid": pid,
                                    "name": cmd[:60],
                                    "mem_percent": mem_percent,
                                }
                            )
                    except (ValueError, IndexError):
                        continue

        return processes
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return []


def kill_mps_processes(processes):
    """Kill Python processes that might be using MPS."""
    killed = []
    for proc in processes:
        try:
            print(f"   🔪 Killing PID {proc['pid']} - {proc['mem_percent']:.1f}% mem")
            print(f"      {proc['name']}")
            os.kill(proc["pid"], signal.SIGTERM)
            killed.append(proc["pid"])
        except (ProcessLookupError, PermissionError) as e:
            print(f"   ⚠️  Could not kill PID {proc['pid']}: {e}")
    return killed


def clear_mps_cache(kill_processes=False):
    """Clear MPS (Apple Silicon) GPU cache."""
    import torch

    if not torch.backends.mps.is_available():
        print("❌ MPS is not available on this system")
        return False

    print("🔍 Found MPS device (Apple Silicon)")
    print(f"📱 Device: Apple Metal Performance Shaders")

    processes = get_mps_processes()
    if processes:
        print(f"\n⚠️  Found {len(processes)} Python process(es) using significant memory:")
        for proc in processes:
            print(f"   • PID {proc['pid']}: {proc['mem_percent']:.1f}% mem")
            print(f"     {proc['name']}")

        if kill_processes:
            print(f"\n🔪 Killing Python processes...")
            killed = kill_mps_processes(processes)
            print(f"   ✅ Killed {len(killed)} process(es)")
            import time

            time.sleep(1)
        else:
            print(f"\n💡 Run with --kill flag to terminate these processes")

    print("\n   Clearing MPS cache...")

    # Clear cache
    torch.mps.empty_cache()
    torch.mps.synchronize()

    print("   ✅ MPS cache cleared")
    return True


def main():
    """Main function to detect GPU and clear cache."""
    parser = argparse.ArgumentParser(description="Clear GPU cache for CUDA or MPS devices")
    parser.add_argument(
        "--kill",
        action="store_true",
        help="Kill all processes using the GPU (use with caution!)",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("🧹 GPU Cache Cleaner")
    if args.kill:
        print("⚠️  KILL MODE: Will terminate GPU processes")
    print("=" * 80)

    try:
        import torch
    except ImportError:
        print("❌ PyTorch is not installed. Please install it first:")
        print("   pip install torch")
        sys.exit(1)

    print("\n🗑️  Running Python garbage collection...")
    gc.collect()
    print("   ✅ Garbage collection complete")

    print("\n" + "-" * 80)
    print("Checking for CUDA devices...")
    print("-" * 80)
    cuda_cleared = clear_cuda_cache(kill_processes=args.kill)

    if not cuda_cleared:
        print("\n" + "-" * 80)
        print("Checking for MPS devices...")
        print("-" * 80)
        mps_cleared = clear_mps_cache(kill_processes=args.kill)

        if not mps_cleared:
            print("\n❌ No GPU devices found (neither CUDA nor MPS)")
            print("   Running on CPU only")
            sys.exit(1)

    print("\n" + "=" * 80)
    print("✨ GPU cache clearing complete!")
    print("=" * 80)


if __name__ == "__main__":
    main()
