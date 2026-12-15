"""Physical suffix deletion of frozen pointwise inputs, no raw source access."""
import struct
from model import KEY, MENUS, METHODS
from io16 import issue_inputs, key


def compare_repeated(output, masks):
    seen = {}
    count = 0
    for r, m in zip(output, masks):
        if r['date'][:4] != '2015':
            continue
        k = tuple(r[x] for x in KEY[1:])
        values = {c: v for c, v in r.items() if c != 'branch'}
        flags = {c: v for c, v in m.items() if c != 'branch'}
        if k in seen:
            if seen[k] != (values, flags):
                raise ValueError('shared 2015 quarters differ')
            count += 1
        else:
            seen[k] = (values, flags)
    return count


def physical(forecasts, mus, codes, output):
    groups = {}
    for r in forecasts:
        groups.setdefault((r['branch'], r['block']), []).append(r['date'])
    audit = []
    for (branch, block), days in groups.items():
        probes = sorted({min(days), max(days), min(days)[:7] + '-01'})
        for cut in probes:
            ids = [i for i, r in enumerate(forecasts)
                   if r['branch'] == branch and r['block'] == block and r['date'] <= cut]
            # Materially new lists without suffix; target labels never supplied.
            pred, _ = issue_inputs([dict(forecasts[i]) for i in ids],
                                   [dict(mus[i]) for i in ids], [dict(codes[i]) for i in ids])
            if pred != [output[i] for i in ids]:
                raise ValueError('suffix deletion changed forecasts')
            audit.append(dict(branch=branch, block=block, cut=cut, rows=len(ids), exact=1))
    return audit
