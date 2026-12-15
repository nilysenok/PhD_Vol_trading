"""К593. Transfer of signal innovations from a separate out-of-time archive."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from . import orth590 as kernel,krug588_590 as raw
from .krug588_590 import K,KEY,FEATURES,prepare,ROOT,signal,day,runner,guard

SPEC = sys.modules[__name__]
MAIN = dict(zip(K,'IGD'))
COLUMNS = 'cut h k ticker nx last_s mask ready g0 g1 g2 g3 n last_tp dates I G D'.split()
EXTRA = (*raw.EXTRA,'PROJ.csv','CONTROLS.csv')
cross_section = True


def preflight():
    raw.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_orth590.py'],check=True)


def inputs(q,p,k):
    t = p[f'd{k}']
    x = np.log(raw.relative(p[k],t))
    active = q.B.notna()&x.abs().gt(1.e-12)
    z = q.loc[active,KEY+['total_up','early5','early22']].copy()
    z['x'] = x[active]
    z['w2'] = np.log(z.early5/z.early22)
    z['w3'] = np.log(t[active]/z.early22)
    if not np.isfinite(z[['x','total_up','w2','w3']]).all(axis=None):
        raise ValueError('active inputs')
    return z


def design(g):
    return np.column_stack((np.ones(len(g)),g[['total_up','w2','w3']].to_numpy(float)))


def histories(q,z,names):
    f = q.merge(z[KEY+['tp','y','drop_train']],on=KEY,how='left',validate='one_to_one')
    a = {}
    for ticker in names:
        g = f[f.ticker.eq(ticker)].sort_values('date')
        x = g.x.to_numpy(float)
        hist = (g.date.to_numpy('datetime64[D]'),design(g),x)
        labels = kernel.archive(*hist,g.tp.to_numpy('datetime64[D]'),g.y.to_numpy(float),
                            g.drop_train.eq(True).to_numpy(bool),g.early5.to_numpy(),g.early22.to_numpy())
        if np.any(labels[0][1:]<=labels[0][:-1]):
            raise ValueError('nonmonotone labels')
        a[ticker] = hist,labels
    return a


@lru_cache(maxsize=4)
def archive_stop(end):
    return {'2016-12-31':'2016-01-01','2018-12-31':'2018-01-01',
            '2019-12-31':'2019-10-01','2025-12-31':'2025-10-01',
            '2026-02-03':'2026-01-01'}[end]


@lru_cache(maxsize=4)
def build(end):
    stop = archive_stop(end)
    x,z,_ = prepare(end)
    names = sorted(x.ticker.unique())
    want = x.loc[x.B.notna()&x.date.ge('2015-01-01')&x.date.lt(stop),KEY+FEATURES]
    chunks = {(h,k):[] for h in (1,5,22) for k in K}
    for block,q in want.groupby(want.date.dt.to_period('Q')):
        fit = raw.trained(end,block.start_time)
        for h in (1,5,22):
            p,_ = raw.adjust(q,h,fit)
            for k in K:
                chunks[h,k].append(inputs(q,p,k))
    return {(h,k):histories(pd.concat(parts),z[z.h.eq(h)&z.tp.lt(stop)],names)
            for (h,k),parts in chunks.items()}


@lru_cache(maxsize=100)
def trained(end,cut):
    if cut>pd.Timestamp(archive_stop(end)):
        raise ValueError('incomplete request prefix')
    early = end[:4] in ('2016','2018')
    book = {(h,k):kernel.panel(hist,np.datetime64(cut,'D'),MAIN[k],early)
            for (h,k),hist in build(end).items()}
    return (*raw.trained(end,cut),book)


def adjust(q,h,model,extra=False):
    out,info = raw.adjust(q,h,model[:2],extra)
    columns = {}
    for k in K:
        t = out[f'd{k}']
        z = inputs(q,out,k)
        masks = {s:np.zeros(len(q),bool) for s in ('active','ready','flips','clips')}
        mult = {s:np.ones(len(q)) for s in (['I','G','D','X','R','W','WE'] if extra else ['I','G','D'])}
        for ticker,g in z.groupby('ticker'):
            ix = q.index.get_indexer(g.index)
            st = model[2][h,k][ticker]
            actions,flip,clip = kernel.actions(design(g),g.x.to_numpy(),st,MAIN[k],extra)
            for m,vals in actions.items():
                mult[m][ix] = vals
            for key,vals in zip(masks,[True,st['ready'],flip,clip]):
                masks[key][ix] = vals
        for data in (mult,masks):
            columns.update({f'{s}{k}':v for s,v in data.items()})
        m = mult[MAIN[k]]
        columns[f'm{k}'] = m
        out[k] = (m*t).where(m!=1,t)
    if extra:
        for record in info:
            k = record['k']
            sel = q.ticker.eq(record['ticker'])&q.B.notna()&q[signal.OK[k]].eq(1.)
            if record['available']:
                if sel.sum()!=record['available']:
                    raise ValueError('availability')
                for suffix,col in [('', 'v0'),('_t',f'd{k}'),('_v',f'u{k}')]:
                    d = np.log(out.loc[sel,k]/out.loc[sel,col])
                    record['changed'+suffix] = int(d.abs().gt(1.e-12).sum())
    return out.join(pd.DataFrame(columns,index=q.index),validate='one_to_one'),info


def table(n,all_cuts,check):
    ranges = [('2016-12-31','2015Q1','2016Q1'),('2018-12-31','2015Q1','2018Q1')]
    if all_cuts:
        ranges += [('2025-12-31','2017Q2','2025Q4'),('2026-02-03','2017Q2','2026Q1')]
    seen = {}
    for end,start,stop in ranges:
        for period in pd.period_range(start,stop,freq='Q'):
            c = str(period.start_time.date())
            rows = [dict(cut=c,h=h,k=k,ticker=t,**{v:s[v] for v in COLUMNS[4:]})
                    for (h,k),section in trained(end,period.start_time)[2].items()
                    for t,s in section.items()]
            if len(rows)!=153 or any(r['last_s']>=c or r['last_tp']>=c for r in rows):
                raise ValueError('chronology')
            if seen.setdefault(period,rows)!=rows:
                raise ValueError('prefix')
    v = pd.DataFrame([r for rows in seen.values() for r in rows],columns=COLUMNS)
    if all_cuts and v.iloc[:1989].to_csv(index=False)!=(ROOT/f'early_{n}/PROJ.csv').read_text():
        raise ValueError('early projections changed')
    day.save(ROOT/f'{"deep" if all_cuts else "early"}_{n}/PROJ.csv',v.to_csv(index=False),check)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(588,check or all_cuts,590)
    preflight()
    if all_cuts:
        raw.locked(590,['DECISION.md'])
        dst = ROOT/'deep_590/COEF.csv'
        dst.parent.mkdir(exist_ok=True)
        day.save(dst,runner.coefficients(True,590,trained).to_csv(index=False),check)
        signal.export_bits(signal.audit.ENDS[2:],dst.parent,check)
    else:
        signal.prefixes()
        runner.early(check,590,trained,prepare,SPEC)
        raw.controls(590,check,SPEC)
        signal.export_bits(signal.audit.ENDS[:2],ROOT/'early_590',check)
    table(590,all_cuts,check)
