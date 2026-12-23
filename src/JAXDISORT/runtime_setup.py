"""CPU-core pinning of retrieval processes (Linux only); call `setup()` before JAX is imported.

XLA sizes its CPU thread pool to the cores a process sees. Where the batch system does not confine a task to its cores
(every task sees the whole node), each task pins itself to ``PIN_CORES`` cores (default ``SLURM_CPUS_PER_TASK``; unset:
no pinning) that no other task on the node holds: a lock per core on a file in ``CORE_SLOT_DIR`` (default
``~/.jaxdisort_core_slots``; all the node's tasks must see it), which the kernel releases when the process ends, however
it ends.
"""
import os
import socket

_LOCKS = []                                          # Open for the life of the process


def setup():
    n = int(os.environ.get("PIN_CORES") or os.environ.get("SLURM_CPUS_PER_TASK") or 0)
    if not n:
        return
    import fcntl                                     # Windows has none
    folder = os.environ.get("CORE_SLOT_DIR", os.path.expanduser("~/.jaxdisort_core_slots"))
    cores = []
    for core in sorted(os.sched_getaffinity(0)):
        os.makedirs(folder, exist_ok=True)
        lock = open(os.path.join(folder, f"{socket.gethostname()}_{core}"), "w")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:                      # Another task's core
            continue
        _LOCKS.append(lock)
        cores.append(core)
        if len(cores) == n:
            break
    if cores:
        os.sched_setaffinity(0, cores)
        print(f"[runtime] pinned to cores {cores}", flush=True)
