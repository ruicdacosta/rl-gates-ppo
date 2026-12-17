"""Reliability-gated, bounded noise curriculum; no held-out test seeds."""


def scaled_ranges(ranges,multiplier):
    # Delay stays disabled in this phase; changing its discrete duration is a
    # different experiment from gradually increasing the continuous noise.
    return {key:(list(value) if key=='observation_delay_ms' else value*multiplier)
            for key,value in ranges.items()}


def perfect(nominal,randomized):
    return meets_target(nominal,randomized,1.)


def meets_target(nominal,randomized,floor):
    return all(report['eval_success_rate']>=floor and report['eval_lap_s'] is not None
               for report in (nominal,randomized))


def next_level(level,levels):
    return next((value for value in levels if value>level+1e-8),None)


def can_promote(nominal,randomized,confirmation,elapsed,minimum,floor=1.):
    return (elapsed>=minimum and meets_target(nominal,randomized,floor) and
            confirmation is not None and confirmation['eval_success_rate']>=floor
            and confirmation['eval_lap_s'] is not None)
