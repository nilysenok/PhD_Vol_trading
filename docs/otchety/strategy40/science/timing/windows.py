"""Elapsed time from the first card commit through the registration commit."""

import csv
import io
from statistics import median

from clockwork import micros, partition, sec, union


def table(rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def bounds(mark):
    return micros(mark['start_utc']), micros(mark['end_utc'])


def concurrent(marks):
    spans = [(m['key'], *bounds(m)) for m in marks if m['closed']]
    first, last = min(a for _, a, b in spans), max(b for _, a, b in spans)
    totals, parallel = partition(first, last, spans)
    return dict(first_to_last_s=sec(last - first),
                covered_s=sec(last - first - totals.get('unknown', 0)),
                parallel_s=sec(parallel), gap_s=sec(totals.get('unknown', 0)))


def batches(marks):
    for strategy in ('S2', 'S3', 'S5', 'S6'):
        closed = [m for m in marks if m['key'].startswith(strategy) and m['closed']]
        if len(closed) > 10:
            for i in range(0, len(closed), 10):
                yield closed[i:i+10]
        yield closed


def metrics(group):
    spans = [bounds(m) for m in group]
    widths = [b - a for a, b in spans]
    slowest = max(widths)
    return dict(first=group[0]['key'], last=group[-1]['key'], rounds=len(group),
                first_to_last_s=sec(max(b for _, b in spans) - min(a for a, _ in spans)),
                union_s=sec(union(spans)), min_s=sec(min(widths)), median_s=sec(median(widths)),
                max_s=sec(slowest), longest=group[widths.index(slowest)]['key'])
