import subprocess


def pick_gpu(min_free_mib=8000):
    """Return index of the visible GPU with most free memory (shared server)."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]).decode
    best = max((int(f), int(i)) for i, f in (l.split(",") for l in out.strip.splitlines))
    if best[0] < min_free_mib:
        raise RuntimeError(f"no GPU with >= {min_free_mib} MiB free (best {best})")
    return best[1], best[0]
