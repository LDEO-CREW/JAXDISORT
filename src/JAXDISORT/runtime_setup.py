"""CPU-core pinning of retrieval processes; call `setup()` before JAX is imported.

XLA sizes its CPU thread pool to the cores a process sees. Where the batch system does not confine a task to its cores
(every task sees the whole node), each task pins itself to ``PIN_CORES`` cores (default ``SLURM_CPUS_PER_TASK``; unset:
no pinning). Tasks sharing a node take disjoint core ranges: each claims the lowest free slot in a registry kept per job
and node under ``CORE_SLOT_DIR`` (default ``~/.jaxdisort_core_slots``), reclaims slots whose owner has died, and frees
its own at exit.
"""
import os


def setup():
    n = os.environ.get("PIN_CORES") or os.environ.get("SLURM_CPUS_PER_TASK")
    if not n:
        return
    n = int(n)
    allowed = sorted(os.sched_getaffinity(0))
    n_slots = max(1, len(allowed) // n)
    slot = _claim_slot(n_slots) if n_slots > 1 else 0
    pick = [allowed[(slot * n + i) % len(allowed)] for i in range(min(n, len(allowed)))]
    os.sched_setaffinity(0, pick)
    print(f"[runtime] pinned to {len(pick)} cores (slot {slot} of {n_slots}, cores {pick[0]}..{pick[-1]})", flush=True)


def _claim_slot(n_slots):
    """The lowest free slot in [0, n_slots) of this job on this node; 0 if the registry is unusable or full."""
    import atexit
    import socket
    job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ.get("SLURM_JOB_ID") or "x"
    registry = os.path.join(os.environ.get("CORE_SLOT_DIR", os.path.expanduser("~/.jaxdisort_core_slots")),
                            f"{job}_{socket.gethostname()}")
    try:
        os.makedirs(registry, exist_ok=True)
    except OSError:
        return 0
    for slot in range(n_slots):
        path = os.path.join(registry, str(slot))
        if not _take(path) and _owner_dead(path):           # Reclaim a dead owner's slot
            try:
                os.remove(path)
            except FileNotFoundError:
                pass
            _take(path)
        if _owner(path) == os.getpid():
            atexit.register(_release, path)
            return slot
    return 0


def _take(path):
    """Creates ``path`` holding this process's id, if it does not exist."""
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except OSError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.fsync(fd)                                     # The id must be readable before a racer looks at it
    os.close(fd)
    return True


def _owner(path):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return None


def _owner_dead(path):
    """Whether ``path`` holds the id of a process that no longer exists. An empty file is a slot being taken, so it
    counts as held."""
    owner = _owner(path)
    if owner is None:
        return False
    try:
        os.kill(owner, 0)
    except ProcessLookupError:
        return True
    except OSError:                                  # PermissionError: alive, another user's
        return False
    return False


def _release(path):
    if _owner(path) == os.getpid():
        os.remove(path)
