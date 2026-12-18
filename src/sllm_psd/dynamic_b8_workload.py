"""Policy-independent workloads for the dynamic B8 follow-up."""
import math
import random

H, O = "protected", "ordinary"
TARGETS = (8, 16, 32, 64, 32, 16, 8)


def refill_class(remaining_high, elapsed, plateau):
    """Call after removing one completion from the 128 outstanding requests."""
    if type(remaining_high) is not int or not 0 <= remaining_high <= 127:
        raise ValueError("Invalid remaining protected count")
    if not (0 <= elapsed < math.inf and 0 < plateau < math.inf):
        raise ValueError("Invalid phase clock")
    target = TARGETS[min(int(elapsed / plateau), len(TARGETS) - 1)]
    return H if remaining_high < target else O


def arrival_trace(sources, phases, seed):
    """Piecewise Poisson arrivals. Each phase specifies seconds, req/s, H probability.

    Freeze the returned specs before running any policy. Repeated sources retain
    their source IDs. A probability limit does not cap realized class occupancy.
    """
    if not sources or len({s["id"] for s in sources}) != len(sources) or not phases:
        raise ValueError("Need distinct source IDs and nonempty phases")
    clock, labels, order = (random.Random(f"{seed}/{k}") for k in range(3))
    specs, pool = [], []
    start = 0.
    for seconds, rate, share in phases:
        if not (0 < seconds < math.inf and 0 < rate < math.inf and 0 <= share <= .5):
            raise ValueError("Invalid workload phase")
        end = start + seconds
        t = start
        while True:
            t += clock.expovariate(rate)
            if t >= end:
                break
            if not pool:
                pool = list(sources)
                order.shuffle(pool)
            s = pool.pop()
            group = H if labels.random() < share else O
            specs.append(dict(id=f"{group}-{len(specs)+1:07d}", group=group,
                              source_id=s["id"], input_tokens=s["input_tokens"],
                              cap=s["cap"], arrival=t))
        start = end
    return specs
