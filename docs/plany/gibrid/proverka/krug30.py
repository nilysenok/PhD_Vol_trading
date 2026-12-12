"""Independent K33 audit: rolling tables and strict as-of joins."""
from pathlib import Path
import math
import numpy as np
import pandas as pd

GRID = np.array([0., .1, .25, .5])
LAYERS = [('b22',22,10,False), ('r22',22,170,True), ('b252',252,126,False)]


def past_table(rows, table):
    left = rows[['date']].assign(row=np.arange(len(rows))).sort_values('date')
    right = table.rename_axis('available').reset_index().sort_values('available')
    merged = pd.merge_asof(left, right, left_on='date', right_on='available',
                           direction='backward', allow_exact_matches=False)
    return merged.sort_values('row').reset_index(drop=True)


def reference(rows):
    p = rows.sort_values(['ticker','date']).reset_index(drop=True).copy()
    for layer, window, minimum, pooled in LAYERS:
        aux = p.f.copy()
        for _, g in [(None,p)] if pooled else p.groupby('ticker',sort=False):
            tab = g.groupby('tp').rv.agg(['sum','count']).sort_index().rolling(window,min_periods=1).sum()
            known = past_table(g,tab)
            valid = known['count'].ge(minimum).to_numpy()
            aux.loc[g.index[valid]] = (known['sum']/known['count']).to_numpy()[valid]
        p['R_'+layer] = aux
        control = aux.groupby(p.ticker).shift(250).fillna(p.f)
        for suffix, r in [('',aux), ('_k',control)]:
            candidates = p.f.to_numpy()[:,None]+np.outer(r-p.f,GRID)
            v = p.rv.to_numpy()[:,None]/candidates
            losses = pd.DataFrame(v-1-np.log(v),columns=list('abcd'))
            losses['tp'] = p.tp
            tab = losses.groupby('tp')[list('abcd')].sum().sort_index()
            tab['n'] = losses.groupby('tp').size()
            known = past_table(p,tab.rolling(63,min_periods=1).sum())
            costs = known[list('abcd')].to_numpy()
            costs[np.isnan(costs)] = 0
            selected = costs.argmin(axis=1)
            selected[known.n.fillna(0).to_numpy()<170] = 0
            alpha = GRID[selected]
            p['a_'+layer+suffix] = alpha
            p['G30_'+layer+suffix] = p.f+alpha*(r-p.f)
    return p


def qlike(p,col):
    v = p.rv / p[col]
    return (v-1-np.log(v)).groupby(p.ticker).mean().mean()


def pvalue(p,col,h):
    v = p.rv/p.f_harj
    w = p.rv/p[col]
    d = (v-1-np.log(v))-(w-1-np.log(w))
    series = (d/(17*p.groupby('ticker').rv.transform('size'))).groupby(p.date).sum().to_numpy()
    n = len(series)
    lag = max(h-1,int(4*(n/100)**(2/9)))
    centered = series-series.mean()
    cov = [np.dot(centered[k:],centered[:n-k])/n for k in range(lag+1)]
    var = cov[0]+2*sum((1-k/(lag+1))*cov[k] for k in range(1,lag+1))
    return math.erfc(abs(series.mean()/math.sqrt(var/n))/math.sqrt(2))


def holm(values):
    values = np.asarray(values)
    order = np.argsort(values)
    out = values.copy()
    out[order] = np.minimum(1,np.maximum.accumulate(values[order]*np.arange(len(values),0,-1)))
    return out


def audit():
    data = Path('data/regen/gl3v_gibrid/krug_30')
    doc = Path('docs/plany/gibrid/krug_30')
    rez = pd.read_csv(doc/'REZ.csv').set_index(['h','period','pravilo'])
    znach = pd.read_csv(doc/'ZNACH.csv').set_index(['h','period','pravilo'])
    frames, checked, maximum = {}, 0, 0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            saved = pd.read_parquet(data/f'PRED_{period}_h{h}.parquet')
            assert saved.date.max()<=pd.Timestamp('2026-02-03')
            assert saved.tp.max()<=pd.Timestamp('2026-02-03')
            own = reference(saved[['ticker','date','tp','f','rv','f_harj']])
            cols = [c for c in own if c.startswith(('R_','a_','G30_'))]
            for col in cols:
                np.testing.assert_allclose(own[col],saved[col],rtol=1e-10,atol=1e-12)
                maximum = max(maximum,float(np.abs(own[col]-saved[col]).max()))
                checked += len(own)
            own['G28'] = own.f
            frames[h,period] = own
        frames[h,'full_bez2022'] = frames[h,'full'].loc[lambda p:p.date.dt.year.ne(2022)]
    pvals = {}
    scores = {}
    names = ['G28']+[f'G30_{a}{s}' for a,_,_,_ in LAYERS for s in ('','_k')]
    for (h,period),p in frames.items():
        for name in names:
            score = qlike(p,name)
            value = pvalue(p,name,h)
            scores[h,period,name] = score
            pvals[h,period,name] = value
            np.testing.assert_allclose(score,rez.loc[(h,period,name),'m17'],rtol=1e-10,atol=1e-12)
            np.testing.assert_allclose(value,znach.loc[(h,period,name),'p2'],rtol=1e-10,atol=1e-12)
            checked += 2
    for name in names:
        full = [(h,'full',name) for h in (1,5,22)]
        nine = [(h,p,name) for p in ('full','T2019','full_bez2022') for h in (1,5,22)]
        for keys,col in [(full,'p2_holm3'),(nine,'p2_holm9')]:
            np.testing.assert_allclose(holm([pvals[k] for k in keys]),[znach.loc[k,col] for k in keys],rtol=1e-10,atol=1e-12)
            checked += len(keys)
    decisions = pd.read_csv(doc/'RESHENIE.csv').fillna('')
    accepted = []
    for record in decisions.itertuples():
        name = record.pravilo
        active = [h for h in (1,5,22) if np.any(np.abs(frames[h,'full'][name]/frames[h,'full'].f-1)>1e-12)]
        def delta(h,p,control=False):
            return scores[h,p,name+('_k' if control else '')]-scores[h,p,'G28']
        ok = bool(active and all(delta(h,'full')<0 and delta(h,'T2019')<=1e-12 and delta(h,'full',True)>=0 for h in active))
        assert ok == record.accepted
        if ok: accepted.append((sum(-delta(h,'full') for h in active),name))
    winner = max(accepted)[1] if accepted else 'G28'
    assert decisions.winner.eq(winner).all()
    print(f'{checked} comparisons; maximum forecast difference {maximum:.3g}; winner {winner}')
    print('Independent QLIKE, DM-NW, Holm3/9, selection: PASS')


if __name__ == '__main__':
    audit()
