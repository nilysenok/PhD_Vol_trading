"""KKT audit export. No new scores or actions."""
import argparse
import numpy as np
import pandas as pd
from . import krug552_554 as r


def parameter(cut, h, ticker, rows):
    na, ns, params = r.estimate(rows, cut)
    row = dict(cut=str(cut.date()), h=h, ticker=ticker, n_a=na, n_s=ns)
    if params is not None:
        _, _, _, f, edges, y = r.mem.stages(rows, cut)
        x = r.features(r.design(f, edges)[2], params[3])
        b = params[4]
        grad = r.order.derivatives(x, y/f[:, 0], b)[0]
        pg = r.order.residual(b, grad)
        if not (np.isfinite(pg) and pg <= 1.e-9):
            raise ArithmeticError('KKT')
        row.update({f'b{i}': v for i, v in enumerate(b)})
        row['pg'] = pg
    return row


def compute(early):
    fits = {}
    prefixes = [('2016-12-31','2015Q1','2016Q1'), ('2018-12-31','2015Q1','2018Q1')]
    if not early:
        prefixes += [('2025-12-31','2017Q2','2025Q4'), ('2026-02-03','2017Q2','2026Q1')]
    for end, start, stop in prefixes:
        data = r.prepare(end)
        for period in pd.period_range(start, stop, freq='Q'):
            cut = period.start_time
            rows = [parameter(cut, h, ticker, g)
                    for (h, ticker), g in r.mem.mature(data, cut).groupby(['h','ticker'])]
            if len(rows) != 51 or (cut in fits and fits[cut] != rows):
                raise ValueError(f'Prefix mismatch {cut} {end}')
            fits[cut] = rows
    if len(fits) != (13 if early else 45):
        raise ValueError('Missing quarterly fit')
    table = pd.DataFrame([row for cut in sorted(fits) for row in fits[cut]])
    return table[['cut','h','ticker','n_a','n_s',*[f'b{i}' for i in range(8)],'pg']]


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--all-cuts', action='store_true')
    cli.add_argument('--check', action='store_true')
    args = cli.parse_args()
    folder = 'deep_552' if args.all_cuts else 'early_552'
    data = compute(not args.all_cuts)
    if args.all_cuts and data.iloc[:663].to_csv(index=False) != (r.ROOT/'early_552/COEF.csv').read_text():
        raise ValueError('Historical estimates changed')
    r.day.save(r.ROOT/folder/'COEF.csv', data.to_csv(index=False), args.check)
    print(len(data), 'models, maximum projected residual', data.pg.max())
