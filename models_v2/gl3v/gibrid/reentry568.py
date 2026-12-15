"""K571. Historical trajectory labels and direct queries from last completed state."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from . import route568 as api, krug564_566 as runner
from .krug564_566 import ROOT, KEY, day, mass, mem, order, START, K
from .round_batch import guard

EXTRA = ('unbounded.csv','COEF.csv','calibration.csv')
FEATURES = ['B',*mem.mix.edge.COMMON[:3],'state']


def preflight():
    runner.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','tests/gl3v_gibrid/test_route568.py'],check=True)


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    raw = mass.audit.matrix(end)
    pd.testing.assert_frame_equal(x[KEY+['rv']],raw[KEY+['rv']],check_exact=True)
    refs = pd.read_csv(mass.audit.OUT/'sources.csv').set_index(['end','ticker'])
    for t,g in raw.groupby('ticker'):
        if mass.audit.digest(g)!=refs.loc[(end,t),'source_sha']:
            raise ValueError('A558 changed')
    x = x.assign(state=api.states(raw))
    z = z.merge(x[KEY+['state']],on=KEY,how='left',validate='many_to_one')
    z = z.merge(api.labels(raw),on=[*KEY,'h','tp'],how='left',validate='one_to_one')
    if z[['state','route','exit_step']].isna().any(axis=None):
        raise ValueError('axis alignment')
    return x,z,None


def fit(data,cut,panel=api.panel):
    if cut<=START:
        raise ValueError('training cut')
    stat,result = day.fit(data,cut),{}
    for h,frame in mem.mature(data,cut).groupby('h'):
        params = panel(frame[frame.date>=START].groupby('ticker'),h)
        for t,block in frame.groupby('ticker'):
            p,width,_ = order.controls(block,h,stat[h].loc[t,22])
            result[h,t] = p,width,params.get(t,(0,None,np.zeros((4,3),int),None))
    return stat,result


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def adjust(q,h,model,extra=False):
    stat,result = model
    out = mem.frame(q)
    for k in K:
        out[f'u{k}'] = np.nan
    rows = []
    for t,g in q.groupby('ticker'):
        d,(n,level,counts,tab) = mem.fallback(g,h,t,stat,result,(0,None,np.zeros((4,3),int),None))
        out.loc[g.index] = np.repeat(d[:,None],len(out.columns),axis=1)
        ix = g.index[g.B.notna()&g.date.ge(START)] if level is not None else g.index[:0]
        if len(ix):
            f = g.loc[ix,'B']*level
            out.loc[ix,out.columns[1:]] = np.repeat(f.to_numpy()[:,None],len(out.columns)-1,axis=1)
        active = ix[g.loc[ix,'state'].ge(0)] if tab is not None else ix[:0]
        for k in K:
            if len(active):
                mult = tab[k][g.loc[active,'state'].to_numpy(int),6:]
                out.loc[active,[k,f'd{k}',f'u{k}']] = f.loc[active].to_numpy()[:,None]*mult
            if extra:
                v = out.loc[g.index]
                def loss(col):
                    r = g.y/v[col]
                    return (r-np.log(r)-1.).mean()
                def changed(col):
                    return int((abs(np.log(v[k]/v[col]))>1.e-12).sum())
                rows.append(dict(h=h,ticker=t,k=k,n=n,eligible=counts.sum(),available=len(active),
                                 changed=changed('v0'),changed_v=changed(f'u{k}'),
                                 changed_t=changed(f'd{k}'),better_t=int(loss(k)<loss(f'd{k}'))))
    if not (out[q.B.notna()].gt(0)&np.isfinite(out[q.B.notna()])).all(axis=None):
        raise ValueError('missing forecast')
    return out,rows


def calibration(g,h,k,model):
    entries = []
    for t,x in g[(g.state>=0)&(g.route>=0)].groupby('ticker'):
        tab = model[1].get((h,t),(None,None,(None,None,None,None)))[2][-1]
        if tab is not None:
            prob = tab[k][x.state.to_numpy(int),:6]
            entries.append(np.column_stack([np.eye(3)[x.route.to_numpy(int)],prob]))
    table = np.concatenate(entries) if entries else np.empty((0,9))
    n = len(table)
    def score(i):
        return np.mean(np.square(table[:,:3]-table[:,i:i+3]).sum(axis=1)) if n else np.nan
    probs = table[:,3:].mean(axis=0) if n else np.full(6,np.nan)
    return dict(n=n,**dict(zip(api.COUNTS,table[:,:3].sum(axis=0).astype(int))),
                **dict(zip(api.PROBS,probs)),brier=score(3),brier_t=score(6))


def parameters(end,cut,trainer=trained):
    result = trainer(end,cut)[1]
    rows = []
    for (h,t),(_,_,(n,level,counts,tab)) in result.items():
        for b in range(4):
            for k in K:
                values = np.full(9,np.nan) if tab is None else tab[k][b]
                rows.append(dict(cut=str(cut.date()),h=h,ticker=t,b=b,k=k,n=n,
                                 eligible=counts.sum(),level=level,active=tab is not None,
                                 **dict(zip(api.COUNTS,counts[b])),
                                 **dict(zip(api.PROBS+api.WEIGHTS,values))))
    if len(rows)!=612:
        raise ValueError('coverage')
    return pd.DataFrame(rows)


def coefficients(all_cuts,number=568,trainer=trained):
    periods = [('2016-12-31','2015Q1','2016Q1'),('2018-12-31','2015Q1','2018Q1')]
    if all_cuts:
        periods += [('2025-12-31','2017Q2','2025Q4'),('2026-02-03','2017Q2','2026Q1')]
    unique = {}
    for end,start,stop in periods:
        for period in pd.period_range(start,stop,freq='Q'):
            cut = period.start_time
            rows = parameters(end,cut,trainer)
            pd.testing.assert_frame_equal(unique.setdefault(cut,rows),rows,check_exact=True)
    table = pd.concat([unique[d] for d in sorted(unique)],ignore_index=True)
    if all_cuts and table.iloc[:13*612].to_csv(index=False)!=(ROOT/f'early_{number}/COEF.csv').read_text():
        raise ValueError('prefix mismatch')
    return table


def early(check,number=568,source=prepare,trainer=trained):
    cal = []
    path = ROOT/f'early_{number}'
    path.mkdir(exist_ok=True,parents=True)
    scores,detail,parts = [],[],[]
    for b in ('full','T2019'):
        year = day.VAL[b]
        data = source(f'{year}-12-31')
        pairs = data[1]
        blocks = list(pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]
        for block in blocks:
            model = trainer(f'{year}-12-31',block.start_time)
            sample = pairs[pairs.date.ge(block.start_time)&pairs.tp.le(block.end_time)]
            for h,g in sample.groupby('h'):
                z = g[g.y.gt(0)]
                v,rows = adjust(z,h,model,True)
                def loss(col):
                    ratio = z.y/v[col]
                    return (ratio-np.log(ratio)-1).groupby(z.ticker).mean().mean()
                base = (z.r-np.log(z.r)-1).groupby(z.ticker).mean().mean()
                for k in K:
                    cal.append(dict(branch=b,block=str(block),h=h,k=k,**calibration(g,h,k,model)))
                    value = loss(k)
                    scores.append(dict(branch=b,block=str(block),h=h,k=k,n=len(z),zeros=len(g)-len(z),
                         base=base,model=value,delta=value-base,names=z.ticker.nunique(),
                         control=loss(0),v0=loss('v0'),diagonal=loss(f'd{k}'),unbounded=loss(f'u{k}')))
                if block==blocks[-1]:
                    detail.extend(dict(branch=b,**row) for row in rows)
                    for rule,col in [('C',0),('I','v0'),*[(f'P{k}',k) for k in K]]:
                        parts.append(dict(branch=b,h=h,rule=rule,**day.decompose(z,v[col])))
    val = pd.DataFrame(scores)
    ref = pd.read_csv(ROOT/'early_561/validation.csv',float_precision='round_trip')
    cols = ['branch','block','h','k','n','zeros','names','control','v0']
    pd.testing.assert_frame_equal(val[cols],ref[cols],check_exact=True)
    unbounded = val[['branch','block','h','k']].assign(loss=val.pop('unbounded'))
    for name,value in [('COEF',coefficients(False,number,trainer)),('validation',val),('calibration',cal),('diagnostics',detail),
                       ('unbounded',unbounded),('decomposition',parts)]:
        day.save(path/f'{name}.csv',pd.DataFrame(value).to_csv(index=False),check)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(567,check or all_cuts,568)
    preflight()
    if all_cuts:
        decision = ROOT/'early_568/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_568').mkdir(exist_ok=True)
        day.save(ROOT/'deep_568/COEF.csv',coefficients(True).to_csv(index=False),check)
    else:
        early(check)
