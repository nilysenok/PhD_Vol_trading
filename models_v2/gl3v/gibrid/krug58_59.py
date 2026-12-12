"""К61–62. Доказуемые нижние оценки QLIKE при группировке весов."""
import argparse

import numpy as np
import pandas as pd

from .krug1 import CELI
from .krug37 import inputs
from .krug54_core import minimum_loss
from .krug57 import BASE, saved_pool
from .svod_reestrov import POP_COLS, OTK_COLS, novye_otkrytiya


def minorants(r):
    t = np.median(r, axis=1, keepdims=True)
    yield 'A', 2/t - r/(t*t) + np.log(r) - 1
    yield 'G', (1 - 1/t)*np.log(r/t) + 1/t + np.log(t) - 1
    yield 'H', (1 - t)/r + np.log(t)


def bounds(p, forecasts, n):
    if n == 58:
        group = p.date
    elif n == 59:
        group = pd.MultiIndex.from_arrays([p.ticker, p.date.dt.to_period('M')])
    else:
        raise ValueError(n)
    ids, groups = pd.factorize(group)
    counts = p.groupby('ticker').ticker.transform('size').to_numpy()
    if p.ticker.nunique() != 17 or min(ids) < 0:
        raise ValueError('Неполная разметка')
    weights = 1/(17*counts)
    y = p.rv.to_numpy()
    floor = minimum_loss(y, forecasts.min(axis=1), forecasts.max(axis=1))
    by_group = np.bincount(ids, weights=weights*floor)
    for name, matrix in minorants(forecasts / y[:, None]):
        sums = pd.DataFrame(weights[:, None]*matrix).groupby(ids).sum().to_numpy()
        total = np.maximum(by_group, sums.min(axis=1)).sum()
        if not np.isfinite(total):
            raise ValueError('Неконечная граница')
        yield name, total, len(groups)


def results(n):
    rows = []
    for period in ('full', 'T2019'):
        for h in (1, 5, 22):
            p = inputs(period, h).reset_index(drop=True)
            forecasts, _ = saved_pool(p, period, h)
            for name, value, count in bounds(p, forecasts, n):
                target = CELI[period, h]
                rows.append(dict(period=period, h=h, pravilo=f'LB{n}_{name}', m17=value,
                                 target=target, gap=value-target, blocked=value-target > 1e-10,
                                 n=len(p), diagnostic_only=True, groups=count))
    scores = pd.DataFrame(rows)
    pop = scores.rename(columns={'h': 'gorizont'}).assign(
        nomer=range(1, len(scores)+1), krug=n, kartochka=f'K{n+3}',
        pometka='нижняя граница групповых смесей, только диагностика')
    openings = novye_otkrytiya(pop.assign(vid='диагностическая нижняя граница'),
                               pd.DataFrame(columns=POP_COLS), pd.DataFrame(columns=OTK_COLS))
    return {'REZ': scores, f'POPYTKI_k{n}': pop[POP_COLS], f'OTKRYTIYA_k{n}': openings}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('n', choices=(58, 59), type=int)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    doc = BASE / f'krug_{args.n}'
    doc.mkdir(exist_ok=True)
    if not args.check and (doc/'REZ.csv').exists():
        raise FileExistsError('Для повторной проверки используйте --check')
    for name, df in results(args.n).items():
        path = doc / f'{name}.csv'
        if args.check:
            pd.testing.assert_frame_equal(df, pd.read_csv(path), check_dtype=False, atol=1e-12, rtol=1e-10)
        else:
            df.to_csv(path, index=False)
    print(args.n, 'проверены 18 границ')


if __name__ == '__main__':
    main()
