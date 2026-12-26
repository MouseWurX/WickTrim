"""How much of this computer is ours. On a rented machine the system names every core and all the memory of the whole computer, while the rent covers a few: 128
threads on 8 cores wait for each other most of the time."""
import os
import re


def _number(path, at=0):
    try:
        with open(path, encoding="ascii") as f:
            return float(f.read().split()[at])   # "max" where there is no limit
    except (OSError, ValueError, IndexError):
        return None


def cores(root="/sys/fs/cgroup"):
    """threads worth starting"""
    try:
        n = len(os.sched_getaffinity(0))
    except AttributeError:   # not Linux
        n = os.cpu_count() or 4
    for quota, period in (((f"{root}/cpu.max", 0), (f"{root}/cpu.max", 1)), ((f"{root}/cpu/cpu.cfs_quota_us", 0), (f"{root}/cpu/cpu.cfs_period_us", 0))):
        q, p = _number(*quota), _number(*period)
        if q and p and q > 0:
            n = min(n, max(1, round(q / p)))
    return n


def memory(root="/sys/fs/cgroup"):
    """bytes, or None if the system doesn't say"""
    try:
        n = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None
    return int(min([n, _limit(root) or n]))


def _limit(root):
    return _number(f"{root}/memory.max") or _number(f"{root}/memory/memory.limit_in_bytes")


def free(root="/sys/fs/cgroup", info="/proc/meminfo"):
    """bytes that a new program can have, or None if the system doesn't say. Files that the system keeps in memory don't count as used"""
    try:
        with open(info, encoding="utf-8") as f:
            n = int(re.search(r"MemAvailable:\s+(\d+) kB", f.read())[1]) * 1024
    except (OSError, TypeError):
        return None
    for stat in (f"{root}/memory.stat", f"{root}/memory/memory.stat"):
        try:
            with open(stat, encoding="utf-8") as f:
                used = re.search(r"^(?:anon|total_rss) (\d+)", f.read(), re.M)
        except OSError:
            continue
        if used and _limit(root):
            return int(max(0, min(n, _limit(root) - int(used[1]))))
    return n


if __name__ == "__main__":
    print(cores(), (memory() or 0) // 10**9)
