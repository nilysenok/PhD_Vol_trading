"""Audit fitted parameters of K554 on every distinct training prefix."""
import sys
import pandas as pd
from . import timing551 as t


def unpack(cut, h, ticker, result):
    na, ns, values = result
    row = dict(cut=str(cut.date()), h=h, ticker=ticker, n_a=na, n_s=ns)
    if values is None:
        return row
    c, (moments, mu, beta), center, med_g, med_f, alpha = values
    row.update(center=center, med_g=med_g, med_f=med_f)
    mean, std = zip(*moments)
    for name, vec in [('c', c), ('mean', mean), ('std', std), ('mu', mu), ('beta', beta[:, 0])]:
        row.update({name+str(i): x for i, x in enumerate(vec)})
    for k, params in zip(t.K, alpha):
        if params is not None:
            row.update({name+str(k): x for name, x in zip(('a', 'lo', 'hi'), params)})
    return row


def compute():
    fits = {}
    for end, start, stop in [('2016-12-31','2015Q1','2016Q1'),
                             ('2018-12-31','2015Q1','2018Q1'),
                             ('2025-12-31','2017Q2','2025Q4'),
                             ('2026-02-03','2017Q2','2026Q1')]:
        data = t.prepare(end)
        for period in pd.period_range(start, stop, freq='Q'):
            cut = period.start_time
            rows = [unpack(cut, h, ticker, t.estimate(g, cut))
                    for (h, ticker), g in t.mem.mature(data, cut).groupby(['h','ticker'])]
            if len(rows) != 51 or (cut in fits and fits[cut] != rows):
                raise ValueError(f'Prefix mismatch {cut} {end}')
            fits[cut] = rows
    if len(fits) != 45:
        raise ValueError('Missing quarterly fit')
    table = pd.DataFrame([row for cut in sorted(fits) for row in fits[cut]])
    cols = ['cut','h','ticker','n_a','n_s','c0','c1','c2','center','med_g','med_f']
    cols += [name+str(i) for name in ('mean','std','mu','beta') for i in range(5)]
    cols += [name+str(k) for k in t.K for name in ('a','lo','hi')]
    return table[cols]


if __name__ == '__main__':
    data = compute()
    path = t.ROOT/'deep_551/COEF.csv'
    text = data.to_csv(index=False)
    if '--check' in sys.argv:
        if path.read_text() != text:
            raise ValueError('Coefficients')
    else:
        with path.open('x') as out:
            out.write(text)
    print(len(data), 'fits across four input prefixes')
