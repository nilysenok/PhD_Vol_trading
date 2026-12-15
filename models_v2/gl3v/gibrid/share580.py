"""K583. Factor out aggregate level before scoring risk shares."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from . import krug579_581 as base, krug564_566 as runner
from .krug579_581 import FEATURES, KEY, K, ROOT, prepare, day
from .round_batch import guard

SPEC = sys.modules[__name__]
cross_section = True
EXTRA = (*runner.EXTRA,'interaction.csv')
TAGS = {label:[f'{label}{k}' for k in K] for label in ('d','u')}


def preflight():
    base.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_share580.py'],check=True)


def fit(data,cut):
    # Keep only point-in-time query columns, without labels or maturity masks.
    return (*base.fit(data,cut),data[0][KEY+FEATURES].copy())


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def split(u,g):
    if (u.shape!=g.shape or u.ndim!=2 or u.shape[1]!=17 or
            not (np.isfinite(u)&np.isfinite(g)&(u>0)&(g>0)).all()):
        raise ValueError('full positive panel')
    a = g.sum(1,keepdims=True)/u.sum(1,keepdims=True)
    market = a*u
    share = g/a
    peer = np.empty_like(u,dtype=float)
    for i in range(17):
        take = np.arange(17)!=i
        peer[:,i] = u[:,i]*(g[:,take].sum(1)/u[:,take].sum(1))
    for arr,target in [(market,g),(share,u)]:
        np.testing.assert_allclose(arr.sum(1),target.sum(1),rtol=1.e-13,atol=0.)
    return np.stack((market,share,peer),axis=-1)


def active_index(panel,h,params):
    if panel.duplicated(KEY).any():
        raise ValueError('duplicate current request')
    ok = set()
    for (hz,t),(_,_,(_,s)) in params.items():
        if h==hz and s and all((k,'P') in s[3] for k in K):
            ok.add(t)
    ready = panel.ticker.isin(ok)&panel.B.gt(0)&panel.ranks_ready.eq(1)&panel.date.ge(runner.START)
    valid = panel[ready].groupby('date').size()
    if (valid>17).any():
        raise ValueError('unexpected universe')
    return panel.index[ready&panel.date.isin(valid[valid.eq(17)].index)]


def combine(q,h,model,extra=False):
    if q.duplicated(KEY).any() or not q.index.is_unique:
        raise ValueError('duplicate')
    a,params,x = model
    panel = x[x.date.isin(q.date.unique())].sort_values(['date','ticker']).reset_index(drop=True)
    return assemble(q,h,a,params,panel,extra,lambda g:base.adjust(g,h,(a,params))[0])


def assemble(q,h,a,params,panel,extra,predict):
    idx = active_index(panel,h,params)
    out,info = base.adjust(q,h,(a,params),extra)
    columns = [*K,*TAGS['d'],*TAGS['u']]
    out.loc[:,columns] = np.repeat(out[['v0']].to_numpy(),len(columns),axis=1)
    if len(idx):
        arms = predict(panel.loc[idx])
        parent = arms[TAGS['d']].to_numpy()
        if not (parent==parent[:,:1]).all():
            raise ValueError('different parents')
        u = parent[:,0]
        g = arms[list(K)].to_numpy().mean(1)
        p = split(u.reshape(-1,17),g.reshape(-1,17)).reshape(-1,3)
        table = pd.DataFrame(np.column_stack((p,*([g]*3),*([u]*3))),
                             index=pd.MultiIndex.from_frame(panel.loc[idx,KEY]),columns=columns)
        lookup = table.reindex(pd.MultiIndex.from_frame(q[KEY])).set_axis(q.index)
        active = lookup[5].notna()
        out.loc[active,columns] = lookup.loc[active].to_numpy()
    else:
        active = pd.Series(False,index=q.index)
    if not (np.isfinite(out.loc[q.B.notna(),columns]) & out.loc[q.B.notna(),columns].gt(0.)).all(axis=None):
        raise ValueError('incomplete')
    for row in info:
        k = row['k']
        used = out.loc[active&q.ticker.eq(row['ticker'])]
        row['available'] = len(used)
        for tag,col in [('p',k),('t',f'd{k}'),('v',f'u{k}')]:
            row['outer_'+tag] = 0
            row['max_'+tag] = float(abs(np.log(used[col]/used.v0)).max()) if len(used) else 0.
        for suffix,col in [('', 'v0'),('_v',f'u{k}'),('_t',f'd{k}')]:
            row['changed'+suffix] = int((abs(np.log(used[k]/used[col]))>1.e-12).sum())
    return out,info,active


def adjust(q,h,model,extra=False):
    return combine(q,h,model,extra)[:2]


def interaction(y,u,g,five,twenty):
    z = y/u
    def loss(f):
        # The common term -log(y)-1 cancels, including the limit at zero.
        return y/f+np.log(f)
    cross = z*(u/five-1.)*(u/twenty-1.)
    err = abs(loss(g)-loss(five)-loss(twenty)+loss(u)-cross)
    if not (err<1.e-11*(1.+abs(z))).all():
        raise ValueError('interaction')
    return cross,err


def diagnostics(build=combine,trainer=trained):
    rows = []
    for year in (2016,2018):
        end = f'{year}-12-31'
        start = pd.Timestamp(year,1,1)
        z = prepare(end)[1]
        q = z[z.date.ge(start)&z.tp.le(pd.Timestamp(end))&z.h.eq(22)&z.y.gt(0)]
        a,_,on = build(q,22,trainer(end,start))
        c,e = interaction(q.y,a.u5,a.d5,a[5],a[22])
        if not (c[~on]==0.).all():
            raise ValueError('inactive')
        rows.append(dict(year=year,n=len(q),active=int(on.sum()),
                         cross=c.groupby(q.ticker).mean().mean(),
                         identity_max=e[on].max() if on.any() else 0.))
    return pd.DataFrame(rows)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(579,check or all_cuts,580)
    preflight()
    if all_cuts:
        decision = ROOT/'early_580/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_580').mkdir(exist_ok=True)
        dst = ROOT/'deep_580/COEF.csv'
        day.save(dst,runner.coefficients(True,580,trained).to_csv(index=False),check)
    else:
        runner.early(check,580,trained,prepare,SPEC)
        dst = ROOT/'early_580/COEF.csv'
        day.save(dst.with_name('interaction.csv'),diagnostics().to_csv(index=False),check)
    if dst.read_bytes()!=dst.parent.with_name(dst.parent.name.replace('580','579')).joinpath('COEF.csv').read_bytes():
        raise ValueError('changed base')
