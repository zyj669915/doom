"""Diagnostic adapter for the existing Numba advance, with no pruning."""
import numpy as np


def wake_nonquiescent(active, flags, size, drive, v, g, refractory):
    """At an input boundary, add skipped cells that cannot remain at rest."""
    pending = np.flatnonzero(
        (flags == 0) & ((drive != 0) | (v != -52) | (g != 0) | (refractory != 0))
    )
    end = int(size[0]) + len(pending)
    active[int(size[0]):end] = pending
    flags[pending] = 1
    size[0] = end


def advance_with_wakeup(kernel, ptr, post, weight, v, g, refractory, drive,
                        queue, queue_count, cursor, steps, dt, counts,
                        active, active_flag, nactive):
    wake_nonquiescent(active, active_flag, nactive, drive, v, g, refractory)
    return kernel(ptr, post, weight, v, g, refractory, drive, queue, queue_count,
                  cursor, steps, dt, counts, active, active_flag, nactive)
