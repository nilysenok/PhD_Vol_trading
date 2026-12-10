"""Read-only independent check of round 21 from exported rows."""
from pathlib import Path
from math import floor, sqrt, erfc
import numpy as np
import pandas as pd

base = Path('data/regen/gl3v_gibrid')
forecast_end = pd.Timestamp('2026-02-03')
target_end = pd.Timestamp('2026-02-27')
max_date = max_tp = pd.Timestamp.min
checks = 0
max_diff = 0.0


def equal(left, right):
    global checks, max_diff
    np.testing.assert_allclose(left, right, atol=1e-12, rtol=1e-10)
    diff = np.abs(np.asarray(left) - np.asarray(right))
    max_diff = max(max_diff, float(np.max(diff)))
    checks += int(diff.size)


def dates(frame):
    global max_date, max_tp
    max_date = max(max_date, frame.date.max())
    max_tp = max(max_tp, frame.tp.max())
    assert frame.date.max() <= forecast_end and frame.tp.max() <= target_end


def holm(values):
    order = np.argsort(values)
    corrected = np.empty(len(values))
    adjusted = 0.0
    for rank, i in enumerate(order):
        adjusted = max(adjusted, min(1.0, values[i] * (len(values)-rank)))
        corrected[i] = adjusted
    return corrected


def dm_stats(frame, h):
    count = frame.groupby('ticker').ticker.transform('size')
    daily = (frame.delta / count / 17).groupby(frame.date).sum().to_numpy()
    centered = daily - daily.mean()
    lag = max(h-1, floor(4 * (len(daily)/100)**(2/9)))
    variance = np.sum(centered**2)
    for k in range(1, lag+1):
        variance += 2 * (1-k/(lag+1)) * np.sum(centered[k:]*centered[:-k])
    z = daily.sum() / sqrt(variance)
    return [daily.sum(), z, erfc(abs(z)/sqrt(2))]


def audit(model):
    d = Path('docs/plany/gibrid/paket') / model
    years = pd.read_csv(d / 'PO_GODAM.csv')
    papers = pd.read_csv(d / 'PO_BUMAGAM.csv')
    horizons = pd.read_csv(d / 'PERIOD_2026.csv')
    dm = pd.read_csv(d / 'POPARNO.csv')
    tabl38 = pd.read_csv(d / 'TABL_3_8.csv')
    tabl37 = pd.read_csv(d / 'TABL_3_7.csv')
    equal(dm.p2.to_numpy()[dm.p2.notna()], tabl37['p двуст. (обычный)'].dropna())
    horizon_columns = [c for c in tabl37 if c.lower().startswith(('горизонт','h'))]
    if horizon_columns:
        equal(dm.h, tabl37[horizon_columns[0]])
    else:
        print(model, 'TABL_3_7.csv: missing horizon label')

    scores = {}
    for h in (1, 5, 22):
        periods = {
            'full': base / 'krug_21' / f'{model}_full_h{h}.parquet',
            'T2019': base / 'krug_21' / f'{model}_T2019_h{h}.parquet',
            'full2026': base / 'paket' / model / f'UREZ_{model}_h{h}.parquet',
        }
        sigma = pd.read_parquet(base / 'paket' / model / f'SIGMA_{model}_h{h}.parquet')
        dates(sigma)
        equal(np.square(sigma.sigma), sigma.f)
        for period, path in periods.items():
            r = pd.read_parquet(path)
            dates(r)
            ratio = r.rv / r.f
            r['q'] = ratio - 1 - np.log(ratio)
            equal(r.q, r.loss)
            equal(r.ticker.nunique(), 17)
            per_paper = r.groupby('ticker').q.mean()
            qlike = per_paper.mean()
            error = r.f - r.rv
            rmse, mae = sqrt(np.mean(error**2))*1e4, np.mean(abs(error))*1e4
            scores[period,h] = qlike
            y = years.query('period == @period and h == @h').set_index('god').m17_gibrid
            equal(qlike, y['итого'])
            for year, rows in r.groupby(r.date.dt.year):
                equal(rows.groupby('ticker').q.mean().mean(), y[str(year)])
            s = papers.query("period == @period and h == @h and vid == 'bumaga'").set_index('bumaga').qlike_gibrid
            equal(per_paper, s.loc[per_paper.index])
            tab = 'TABL_3_5.csv' if period == 'T2019' else 'TABL_3_6.csv'
            label = dict(full='2017–2025', T2019='тест 2019', full2026='2017–03.02.2026')[period]
            t = pd.read_csv(d / tab).query("period == @label and model == 'Гибрид'").iloc[0]
            names = [f'{m} h={h}' for m in ('QLIKE','RMSE ×10⁴','MAE ×10⁴','n')]
            equal([qlike,rmse,mae,len(r)], t[names].to_numpy(dtype=float))
            if period != 'T2019':
                for metric, value in [('QLIKE',qlike),('RMSE ×10⁴',rmse),('MAE ×10⁴',mae)]:
                    name = f'{metric} Гибрид'
                    t = tabl38.query("period == @label and stroka == @name")
                    equal(value, t[f'h = {h} день'].iloc[0])
            pool, section = {'T2019':('polnyj','t2019'),'full':('polnyj','2017_2025'),'full2026':('urezannyj','2017_2026')}[period]
            t = horizons.query("h == @h and pul == @pool and srez == @section and ryad == 'gibrid'").iloc[0]
            equal([qlike,len(r)], [t.m17,t.n_strok])

            panels = ('full','Y2026') if period == 'full2026' else (period,)
            for component, label in [('harj','HAR-J'),('xgb','XGBoost'),('lgbm','LightGBM')]:
                columns = ['f_lgbm_z42','f_lgbm_z43','f_lgbm_z44'] if component == 'lgbm' and h == 5 else [f'f_{component}']
                s = pd.concat([pd.read_parquet(base/'panel_r7'/f'PANEL_R7_{p}_h{h}.parquet', columns=['ticker','date',*columns]) for p in panels])
                x = r.merge(s,on=['ticker','date'],validate='one_to_one')
                equal(len(x), len(r))
                ratio = x.rv.to_numpy()[:,None]/x[columns].to_numpy()
                x['delta'] = (ratio-1-np.log(ratio)).mean(axis=1)-x.q
                options = (period,'full_bez2022') if period == 'full' else (period,)
                for per in options:
                    part = x[x.date.dt.year != 2022] if per == 'full_bez2022' else x
                    t = dm.query('period == @per and h == @h and protiv == @label').iloc[0]
                    equal(dm_stats(part,h),[t.raznost,t.dm,t.p2])

    z = pd.read_csv('docs/plany/gibrid/krug_21/ZNACH.csv').query("pravilo == @model and baza == 'HAR-J'")
    equal(holm(z.p2.to_numpy()),z.p2_holm9)
    z = z.query("period == 'full'")
    equal(holm(z.p2.to_numpy()),z.p2_holm3)
    print(model, {p:[float(round(scores[p,h],9)) for h in (1,5,22)] for p in periods})


for name in ('G21','G21r','S21r'):
    audit(name)
print(f'{checks} checks; max absolute difference {max_diff:.3g}; max dates forecast {max_date:%Y-%m-%d}, target {max_tp:%Y-%m-%d}')
