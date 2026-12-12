"""К60. Проверка нижней границы прошлых правил без построения прогноза."""
import argparse

import numpy as np
import pandas as pd

from . import puti
from .krug1 import CELI
from .krug37 import inputs
from .krug54_core import DATA, vertices, maximum_addition, minimum_loss
from .svod_reestrov import POP_COLS, OTK_COLS, novye_otkrytiya

BASE = puti.REPO / 'docs/plany/gibrid'
DOC = BASE / 'krug_57'
KEY = ['ticker', 'date']


def aligned(p, frame):
    out = p[KEY].merge(frame, on=KEY, how='left', validate='one_to_one')
    if not out[KEY].equals(p[KEY]):
        raise ValueError('Нарушен порядок ключей')
    return out


def saved_pool(p, period, h):
    forecasts, floors = [], []
    for n in (*range(36, 54), 55, 56):
        names = pd.read_csv(BASE / f'krug_{n}/REZ.csv').pravilo.unique()
        for name in names:
            path = DATA / f'krug_{n}/{name}_{period}_h{h}.parquet'
            extra = ['risk_floor_' + name.split('_')[1]] if n >= 55 else []
            raw = pd.read_parquet(path, columns=KEY + ['tp', 'rv', name] + extra)
            row = aligned(p, raw)
            if len(raw) != len(p) or not row.tp.eq(p.tp).all() or not row.rv.eq(p.rv).all():
                raise ValueError(f'Ключи или цели не совпали на {path}')
            forecasts.append(row[name].to_numpy())
            if extra:
                floors.append(row[extra[0]].fillna(0).to_numpy())
    if len(forecasts) != 58 or len(floors) != 6:
        raise ValueError('Изменился состав вариантов')
    pool = np.column_stack(forecasts)
    if not (np.isfinite(pool) & (pool > 0)).all():
        raise ValueError('Нет полного набора прогнозов')
    return pool, floors


def bounds(p, period, h):
    pool, floors = saved_pool(p, period, h)
    lo, hi = pool.min(axis=1), pool.max(axis=1)
    yield 'P58', lo, hi
    addition, _ = maximum_addition(p, period, h)
    for short in (i for i in (1, 5, 22) if i <= h):
        values = aligned(p, vertices(period, short)).drop(columns=KEY).to_numpy()
        if not (np.isfinite(values) & (values > 0)).all():
            raise ValueError('Неполная история коротких компонент')
        lo = np.minimum(lo, values.min(axis=1))
        hi = np.maximum(hi, values.max(axis=1) + addition)
    yield 'PLUS', lo, hi
    risk = np.maximum.reduce(floors)
    if not (np.isfinite(risk) & (risk >= 0)).all():
        raise ValueError('Не определена оценка риска')
    yield 'FLOOR', lo, np.maximum(hi, risk + addition)


def results():
    scores, papers = [], []
    for period in ('full', 'T2019'):
        for h in (1, 5, 22):
            p = inputs(period, h).reset_index(drop=True)
            previous = np.inf
            for kind, low, high in bounds(p, period, h):
                name = 'LB57_' + kind
                loss = minimum_loss(p.rv.to_numpy(), low, high)
                if not (loss <= previous + 1e-12).all():
                    raise ValueError('Нарушена вложенность')
                previous = loss
                by = pd.Series(loss).groupby(p.ticker).agg(['mean', 'size'])
                if len(by) != 17:
                    raise ValueError('Неверный охват')
                for ticker, mean, count in by.itertuples():
                    papers.append((period, h, name, ticker, mean, count))
                value, target = by['mean'].mean(), CELI[period, h]
                scores.append((period, h, name, value, target, value - target,
                               value - target > 1e-10, len(p), True))
    scores = pd.DataFrame(scores, columns='period h pravilo m17 target gap blocked n diagnostic_only'.split())
    papers = pd.DataFrame(papers, columns='period h pravilo ticker lower_bound n'.split())
    pop = scores.rename(columns={'h': 'gorizont'}).assign(
        nomer=range(1, len(scores)+1), krug=57, kartochka='K60',
        pometka='нижняя граница смесей опубликованных правил, только диагностика')
    openings = novye_otkrytiya(pop.assign(vid='диагностическая нижняя граница'),
                               pd.DataFrame(columns=POP_COLS), pd.DataFrame(columns=OTK_COLS))
    return dict(REZ=scores, PO_BUMAGAM=papers, POPYTKI_k57=pop[POP_COLS], OTKRYTIYA_k57=openings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    check = parser.parse_args().check
    DOC.mkdir(exist_ok=True)
    if not check and (DOC / 'REZ.csv').exists():
        raise FileExistsError('Для повторной проверки используйте --check')
    for name, df in results().items():
        path = DOC / f'{name}.csv'
        if check:
            pd.testing.assert_frame_equal(df, pd.read_csv(path), check_dtype=False, atol=1e-12, rtol=1e-10)
        else:
            df.to_csv(path, index=False)
    print('К60. Проверены 18 границ и 306 оценок по бумагам')


if __name__ == '__main__':
    main()
