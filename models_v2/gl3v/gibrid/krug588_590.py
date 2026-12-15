"""К591. Transfer of P/T. The level of T never replaces part of the closed anchor."""
from functools import partial,lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import krug564_566 as runner,krug579_581 as base,signal588 as signal
from .signal588 import FEATURES,ROOT,prepare,KEY,K,OK,audit,day
from .krug513_515 import source,warmup,ENDS,boundary,run
from .krug579_581 import sign
from .round_batch import guard
from .compact588 import paths,read_registered

SPEC = sys.modules[__name__]
EXTRA = (*runner.EXTRA,'BITS.csv','support.csv','transfer.csv')
all_forecasts = True
fit = partial(runner.fit,spec=SPEC)
adjust = partial(runner.adjust,spec=SPEC)
X = dict(zip(K,signal.BITS[1:]))


def preflight():
    signal.prior.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_relative588.py'],check=True)


def profile(g,k,w,z,level):
    return base.profile(coded(g,k),k,w,z,level)


def coded(g,k):
    return g.rename(columns={'total_up':'joint_signed',X[k]:base.X[k]})


def forecast(g,s,k,label):
    return base.forecast(coded(g,k),s,k,label)


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def relative(p,t):
    ok = p.notna()&t.notna()
    if not ((p[ok]>0)&(t[ok]>0)&np.isfinite(p[ok])&np.isfinite(t[ok])).all():
        raise ValueError('bad pair')
    return (p/t).where(ok,1.)


def transfer(y,r,a,b,p,t,ticker,missing):
    def mean(value):
        return value.groupby(ticker).mean().mean()
    def loss(f):
        ratio = y/f
        return mean(ratio-np.log(ratio)-1)
    log = np.log(r)
    h = mean(log)
    def delta(anchor):
        return y/anchor*(1/r-1)
    d = dict(H=h,worst=mean(np.maximum(delta(a),delta(b))+log))
    for k,anchor in [('5',a),('22',b)]:
        d['a'+k] = loss(anchor)
        d['new'+k] = loss(anchor*r)
        d['t'+k] = loss(((3*anchor+t)/4).where(~missing,anchor))
        d['p'+k] = loss(((3*anchor+p)/4).where(~missing,anchor))
        d['moment'+k] = mean((y/anchor-1)*log)
        d['K'+k] = mean(delta(anchor))
        diff = d['new'+k]-d['a'+k]
        if abs(diff-d['K'+k]-h)>1.e-11 or diff>d['worst']+1.e-11:
            raise ArithmeticError('transfer identity')
    return d


def controls(n,check,spec=SPEC):
    dst = ROOT/f'early_{n}'
    results,support,cross = [],[],[]
    for branch in ['full','T2019']:
        yr = day.VAL[branch]
        end = f'{yr}-12-31'
        pairs = spec.prepare(end)[1]
        blocks = list(pd.period_range('2015Q1',f'{yr-1}Q4',freq='Q'))+[pd.Period(str(yr),freq='Y')]
        for block in blocks:
            model = spec.trained(end,block.start_time)
            sample = pairs[pairs.date.ge(block.start_time)&pairs.tp.le(block.end_time)&pairs.y.gt(0)]
            for h,g in sample.groupby('h'):
                q,_ = spec.adjust(g,h,model,True)
                missing = g.B.isna()
                a,b = [g[f'early{k}'].where(~missing,q[0]) for k in (5,22)]
                if not (a.gt(0)&b.gt(0)).all() or g.ticker.nunique()!=17:
                    raise ValueError('control support')
                for k in K:
                    t,p = q[f'd{k}'],q[k]
                    r = q[f'm{k}'] if n in (589,590) else relative(p,t)
                    if n in (589,590):
                        for method in ('IGD' if n==589 else ['I','G','D','X','R','W','WE']):
                            for size,anchor in ((5,a),(22,b)):
                                ratio = g.y/(anchor*q[f'{method}{k}'])
                                loss = (ratio-np.log(ratio)-1).groupby(g.ticker).mean().mean()
                                cross.append(dict(branch=branch,block=str(block),h=h,k=k,
                                                  method=method,anchor=size,loss=loss))
                    values = transfer(g.y,r,a,b,p,t,g.ticker,missing)
                    results.append(dict(branch=branch,block=str(block),h=h,k=k,**values))
                    if block==blocks[-1]:
                        for ticker,x in np.log(r).groupby(g.ticker):
                            support.append(dict(branch=branch,h=h,k=k,ticker=ticker,
                                           distinct=x.round(12).nunique(),changed_r=(x.abs()>1.e-12).sum()))
                            if n==590:
                                for key in ('active','ready','flips','clips'):
                                    support[-1][key] = int(q.loc[x.index,f'{key}{k}'].sum())
    if cross:
        day.save(dst/('CONTROLS.csv' if n==590 else 'CROSS.csv'),pd.DataFrame(cross).to_csv(index=False),check)
    cols = 'branch block h k a5 new5 t5 p5 a22 new22 t22 p22 moment5 moment22 K5 K22 H worst'.split()
    for name,value in [('transfer',pd.DataFrame(results)[cols]),('support',pd.DataFrame(support))]:
        if not np.isfinite(value.select_dtypes('number')).all(axis=None):
            raise ValueError('nonfinite transfer')
        day.save(dst/f'{name}.csv',value.to_csv(index=False),check)


def apply_ratio(p,v,n):
    u = p.w*p.f_harj+(1-p.w)*p.L
    result = {}
    if not (np.isfinite(v)&v.gt(0)).all(axis=None):
        raise ValueError('invalid ratio')
    for j,k in enumerate(K):
        r = v[k]
        f = (p.C*(p.M*u*r+p.D)).where(r.ne(1.),p.H152_P22)
        result[f'P{k}'] = p.assign(**{f'x{i+1}':v[key] for i,key in enumerate(K)},
            **{f'b{i+1}':p.C*p.M*u if i==j else 0. for i in range(3)},
            B=np.log(f/p.H152_P22),**{f'H{n}_P{k}':f})
    return result


def calculate(base_frame,period,h,n):
    spec = engine(n)
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base_frame.columns],base_frame,check_exact=True)
    end = ENDS[period]
    x = spec.prepare(end)[0]
    q = p[KEY].merge(x[KEY+spec.FEATURES],on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(q[KEY],p[KEY])
    v = pd.DataFrame(index=q.index,columns=list(K),dtype=float)
    for b,g in q.groupby(q.date.dt.to_period('Q')):
        forecasts,_ = spec.adjust(g,h,spec.trained(end,boundary(period,b)))
        for k in K:
            v.loc[g.index,k] = (forecasts[f'm{k}'] if n in (589,590) else
                                  relative(forecasts[k],forecasts[f'd{k}']))
    return apply_ratio(p,v,n)


def locked(n,filenames):
    for name in filenames:
        path = ROOT/f'early_{n}'/name
        if subprocess.check_output(['git','show','HEAD:'+str(path.relative_to(ROOT.parents[2]))])!=path.read_bytes():
            raise ValueError('early validation')


def engine(n):
    if n==588:
        return SPEC
    if n==589:
        from . import band589
        return band589
    if n==590:
        from . import surprise590
        return surprise590
    raise ValueError('number')


def execute(n,check):
    spec = engine(n)
    if n!=588:
        spec.preflight()
    locked(n,('validation.csv','diagnostics.csv','decomposition.csv','DECISION.md',*spec.EXTRA))
    note = 'перенос личного уточнения P/T' if n==588 else 'ограничение переноса на зрелой истории'
    if n==590:
        note = 'перенос остатка сверх линейного контроля памяти'
    run(n,check,[f'P{k}' for k in K],calculate,note+', после full и 2019')
    (ROOT/f'deep_{n}').mkdir(exist_ok=True)
    div = []
    for period in ENDS:
        for h in (1,5,22):
            for key,path in paths(n,period,h)[2].items():
                f = read_registered(path)
                name = f'H{n}_{key}'
                w = 1/(17*f.groupby('ticker').rv.transform('size'))
                delta = w*(f.rv*(1/f[name]-1/f.H152_P22)+np.log(f[name]/f.H152_P22))
                if not f.D.ge(0).all():
                    raise ValueError('negative dividend')
                for flag in [False,True]:
                    i = f.D.gt(0).eq(flag)
                    div.append(dict(period=period,h=h,rule=name,positive=int(flag),n=i.sum(),dq=delta[i].sum()))
    day.save(ROOT/f'deep_{n}/DIVIDEND.csv',pd.DataFrame(div).to_csv(index=False),check)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(588,check or all_cuts,588)
    preflight()
    if all_cuts:
        locked(588,['DECISION.md'])
        dst = ROOT/'deep_588/COEF.csv'
        dst.parent.mkdir(exist_ok=True)
        day.save(dst,runner.coefficients(True,588,trained).to_csv(index=False),check)
        signal.export_bits(audit.ENDS[2:],dst.parent,check)
    else:
        signal.prefixes()
        runner.early(check,588,trained,prepare,SPEC)
        controls(588,check)
        signal.export_bits(audit.ENDS[:2],ROOT/'early_588',check)
