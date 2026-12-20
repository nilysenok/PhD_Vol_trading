"""Measure elapsed wall time once, even when several jobs overlap."""

from collections import Counter
from datetime import datetime, timezone

UTC = timezone.utc
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)


def utc_now():
    return datetime.now(UTC).isoformat()


def micros(iso):
    value = datetime.fromisoformat(iso.replace('Z', '+00:00'))
    if value.tzinfo is None:
        raise ValueError('time zone missing')
    delta = value - EPOCH
    return (86400 * delta.days + delta.seconds) * 1_000_000 + delta.microseconds


def sec(us):
    return us / 1_000_000


def partition(left, right, intervals):
    """Split [left, right) into mutually exclusive sets of active phases."""
    if right < left:
        raise ValueError('negative span')
    changes = {left: Counter(), right: Counter()}
    for phase, start, end in intervals:
        if not phase or '+' in phase or phase == 'unknown':
            raise ValueError('invalid phase')
        if not left <= start <= end <= right:
            raise ValueError('interval outside span')
        changes.setdefault(start, Counter())[phase] += 1
        changes.setdefault(end, Counter())[phase] -= 1
    active, by_set = Counter(), Counter()
    previous = left
    parallel = 0
    for at in sorted(changes):
        dt = at - previous
        if dt:
            key = '+'.join(sorted(+active)) or 'unknown'
            by_set[key] += dt
            if sum(active.values()) > 1:
                parallel += dt
        active.update(changes[at])
        previous = at
    if sum(by_set.values()) != right - left or any(active.values()):
        raise ValueError('unbalanced intervals')
    return dict(by_set), parallel


def union(bounds):
    """Length of the union of possibly nested half-open intervals."""
    if not bounds:
        return 0
    parts, _ = partition(min(a for a, _ in bounds), max(b for _, b in bounds),
                         [('in', a, b) for a, b in bounds])
    return parts.get('in', 0)
