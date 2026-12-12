"""Independent K34 audit: rolling tables and strict as-of joins."""
from pathlib import Path
import math
import numpy as np
import pandas as pd

GRID = np.array([0., .1, .25, .5])
LAYERS = [('ob',),('ind',),('sum',)]


def past_table(rows, table):
    left = rows[['date']].assign(row=np.arange(len(rows))).sort_values('date')
    right = table.rename_axis('available').reset_index().sort_values('available')
    merged = pd.merge_asof(left, right, left_on='date', right_on='available',
                           direction='backward', allow_exact_matches=False)
    return merged.sort_values('row').reset_index(drop=True)


def ewma(values):
    decay = 2**(-1/22)
    numerator = denominator = 0.
    out = []
    for i,value in enumerate(values):
        numerator = numerator*decay+value
        denominator = denominator*decay+1
        out.append(numerator/denominator if i>=21 else 0.)
    return np.asarray(out)


def reference(rows):
    p = rows.sort_values(['ticker','date']).reset_index(drop=True).copy()
    u = p.assign(u=np.log(p.rv/p.f))
    median = u.groupby('tp').u.median()
    covered = u.groupby('tp').ticker.nunique().ge(12)
    median = median.loc[covered].sort_index()
    c = pd.DataFrame({'value':ewma(median.to_numpy())},index=median.index)
    market = past_table(p,c).value.fillna(0).to_numpy()
    individual = np.zeros(len(p))
    for _,g in u.groupby('ticker',sort=False):
        valid = g.loc[g.tp.isin(median.index)].sort_values('tp')
        residual = valid.u.to_numpy()-median.reindex(valid.tp).to_numpy()
        count = np.minimum(np.arange(1,len(valid)+1),170)
        table = pd.DataFrame({'value':ewma(residual)*count/(count+170)},index=pd.Index(valid.tp,name='tp'))
        individual[g.index] = past_table(g,table).value.fillna(0).to_numpy()
    for layer,signal in [('ob',market),('ind',individual),('sum',market+individual)]:
        p['s_'+layer] = signal
        control = pd.Series(signal).groupby(p.ticker).shift(250).fillna(0).to_numpy()
        for suffix,s in [('',signal),('_k',control)]:
            b = p.f.to_numpy()*np.exp(s)
            history = pd.DataFrame({'tp':p.tp,'ratio':p.rv/b}).groupby('tp').ratio.agg(['sum','count']).sort_index().rolling(252,min_periods=1).sum()
            known = past_table(p,history)
            k = ((known['sum']+170)/(known['count']+170)).where(known['count'].ge(170),1).to_numpy()
            p['k_'+layer+suffix] = k
            p['G31_'+layer+suffix] = b*k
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
    data = Path('data/regen/gl3v_gibrid/krug_31')
    doc = Path('docs/plany/gibrid/krug_31')
    rez = pd.read_csv(doc/'REZ.csv').set_index(['h','period','pravilo'])
    znach = pd.read_csv(doc/'ZNACH.csv').set_index(['h','period','pravilo'])
    frames, checked, maximum = {}, 0, 0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            saved = pd.read_parquet(data/f'PRED_{period}_h{h}.parquet')
            assert saved.date.max()<=pd.Timestamp('2026-02-03')
            assert saved.tp.max()<=pd.Timestamp('2026-02-03')
            own = reference(saved[['ticker','date','tp','f','rv','f_harj']])
            cols = [c for c in own if c.startswith(('s_','k_','G31_'))]
            for col in cols:
                np.testing.assert_allclose(own[col],saved[col],rtol=1e-10,atol=1e-12)
                maximum = max(maximum,float(np.abs(own[col]-saved[col]).max()))
                checked += len(own)
            own['G28'] = own.f
            frames[h,period] = own
        frames[h,'full_bez2022'] = frames[h,'full'].loc[lambda p:p.date.dt.year.ne(2022)]
    pvals = {}
    scores = {}
    names = ['G28']+[f'G31_{a}{s}' for (a,) in LAYERS for s in ('','_k')]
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
