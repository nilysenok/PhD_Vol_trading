"""К592. Delayed calibration of a propagated relative signal."""
from functools import lru_cache
from math import fsum
import subprocess
import sys
import numpy as np
import pandas as pd
from . import krug588_590 as raw
from .krug588_590 import prepare,FEATURES,KEY,K,ROOT,runner,day,signal,guard

SPEC = sys.modules[__name__]
EXTRA = (*raw.EXTRA,'CROSS.csv','BAND.csv')
cross_section = True
MAIN = dict(zip(K,'IGD'))
COLUMNS = 'cut h k ticker side n sl su others other_dates dates aI bI aG bG aD bD'.split()


def preflight():
    raw.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_band589.py'],check=True)


def side(r):
    if not (np.isfinite(r)&(r>0)).all():
        raise ValueError('bad source ratio')
    v = np.log(r)
    return np.where(abs(v)>1.e-12,np.sign(v),0).astype(int)


def limit(r,a,b):
    if not (np.isfinite(a)&np.isfinite(b)&(a>0)&(a<=b)).all():
        raise ValueError('interval')
    s = side(r)
    return np.where(s>0,np.minimum(r,np.maximum(1.,a)),
                    np.where(s<0,np.maximum(r,np.minimum(1.,b)),1.))


@lru_cache(maxsize=180)
def archived(end,block):
    # Produce ratios without reading any target of the queries.
    x = prepare(end)[0]
    q = x.loc[x.date.ge(block.start_time)&x.date.le(block.end_time)&x.B.notna(),KEY+FEATURES]
    train = raw.trained(end,block.start_time)
    outs = []
    for h in (1,5,22):
        f,_ = raw.adjust(q,h,train)
        g = q[KEY].assign(h=h)
        for k in K:
            g[k] = raw.relative(f[k],f[f'd{k}'])
        outs.append(g)
    return pd.concat(outs,ignore_index=True)


def matured(z,cut,lookup):
    if (z.tp<=z.date).any():
        raise ValueError('reversed time')
    good = z.date.ge('2015-01-01')&z.tp.lt(cut)&~z.drop_train&z.B.notna()
    rows = z.loc[good,KEY+['h','y','tp','early5','early22']].copy()
    if rows.duplicated(['h','ticker','tp']).any():
        raise ValueError('duplicate label')
    if rows.empty:
        return rows.assign(lo=0.,hi=0.,**{f's{k}':0 for k in K})
    if not (rows.y.ge(0)&np.isfinite(rows.y)&rows.early5.gt(0)&rows.early22.gt(0)).all():
        raise ValueError('support')
    ratios = pd.concat([lookup(block) for block in rows.date.dt.to_period('Q').unique()])
    q = rows.merge(ratios,on=KEY+['h'],how='left',validate='one_to_one')
    q['lo'] = q.y/np.maximum(q.early5,q.early22)
    q['hi'] = q.y/np.minimum(q.early5,q.early22)
    for k in K:
        q[f's{k}'] = side(q[k])
    return q


def estimate(part,names):
    seen = {}
    for ticker,g in part.groupby('ticker'):
        n = len(g)
        sl,su = fsum(g.lo),fsum(g.hi)
        seen[ticker] = (n,sl,su,(22+sl)/(22+n),(22+su)/(22+n),set(g.tp))
    days = part.groupby('tp')[['lo','hi']].agg(lambda v:fsum(v)/len(v))
    dates = len(days)
    ad,bd = [(22+fsum(days[v]))/(22+dates) for v in ('lo','hi')]
    for ticker in names:
        n,sl,su,ai,bi,_ = seen.get(ticker,(0,0.,0.,1.,1.,set()))
        donors = [v for j,v in seen.items() if j!=ticker]
        m = len(donors)
        others = len(set().union(*(v[5] for v in donors)))
        ag,bg = [(tot+22*(fsum(v[i] for v in donors)/m if m else 1.))/(22+n)
                 for tot,i in [(sl,3),(su,4)]]
        yield ticker,n,sl,su,m,others,dates,ai,bi,ag,bg,ad,bd


def build(z,cut,lookup,names):
    q = matured(z,cut,lookup)
    out = []
    for h in (1,5,22):
        group = q[q.h.eq(h)]
        for k in K:
            for d in (-1,1):
                g = group[group[f's{k}'].eq(d)]
                for t,*stats in estimate(g,names):
                    out.append([str(cut.date()),h,k,t,d,*stats])
    p = pd.DataFrame(out,columns=COLUMNS)
    if len(p)!=306 or p.duplicated(['h','k','ticker','side']).any():
        raise ValueError('coverage')
    return p.set_index(['h','k','ticker','side'])


@lru_cache(maxsize=96)
def trained(end,cut):
    x,z,_ = prepare(end)
    band = build(z,cut,lambda q:archived(end,q),sorted(x.ticker.unique()))
    return (*raw.trained(end,cut),band)


def adjust(q,h,model,extra=False):
    out,info = raw.adjust(q,h,model[:2],extra)
    book = model[2]
    for k in K:
        t = out[f'd{k}']
        p = out[k].copy()
        r = raw.relative(p,t)
        ix = pd.MultiIndex.from_arrays([q.ticker,np.where(side(r)<0,-1,1)])
        table = book.loc[(h,k)].reindex(ix)
        for method in 'IGD':
            v = limit(r.to_numpy(),table['a'+method].to_numpy(),table['b'+method].to_numpy())
            out[f'{method}{k}'] = v
        m = out[f'{MAIN[k]}{k}']
        out[f'm{k}'] = m
        out[k] = (m*t).where(m.ne(1),t).where(m.ne(r),p)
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
    return out,info

def table(n,all_cuts,check):
    ranges = [('2016-12-31','2015Q1','2016Q1'),('2018-12-31','2015Q1','2018Q1')]
    if all_cuts:
        ranges += [('2025-12-31','2017Q2','2025Q4'),('2026-02-03','2017Q2','2026Q1')]
    seen = {}
    for end,start,stop in ranges:
        for period in pd.period_range(start,stop,freq='Q'):
            frame = trained(end,period.start_time)[2].reset_index()[COLUMNS]
            pd.testing.assert_frame_equal(seen.setdefault(period,frame),frame,check_exact=True)
    v = pd.concat(list(seen.values()),ignore_index=True)
    if all_cuts and v.iloc[:3978].to_csv(index=False)!=(ROOT/f'early_{n}/BAND.csv').read_text():
        raise ValueError('early bands changed')
    day.save(ROOT/f'{"deep" if all_cuts else "early"}_{n}/BAND.csv',v.to_csv(index=False),check)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(588,check or all_cuts,589)
    preflight()
    if all_cuts:
        raw.locked(589,['DECISION.md'])
        dst = ROOT/'deep_589/COEF.csv'
        dst.parent.mkdir(exist_ok=True)
        day.save(dst,runner.coefficients(True,589,trained).to_csv(index=False),check)
        signal.export_bits(signal.audit.ENDS[2:],dst.parent,check)
    else:
        signal.prefixes()
        runner.early(check,589,trained,prepare,SPEC)
        raw.controls(589,check,SPEC)
        signal.export_bits(signal.audit.ENDS[:2],ROOT/'early_589',check)
    table(589,all_cuts,check)
