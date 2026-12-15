"""Атрибуция различий по уже опубликованным прогнозам. Карточка DEEP_309."""
import argparse
from itertools import combinations
from functools import lru_cache

import pandas as pd
import numpy as np

from .g005_outputs import ROOT,DATA
from .round_report import save
from .krug159_161 import source,K

BASE = 'H152_P22'


def contributions(p,f):
    if not (p.rv.gt(0)&p[BASE].gt(0)&f.gt(0)&np.isfinite(f)).all():
        raise ValueError('Шкала')
    if p.ticker.nunique()!=17 or p.duplicated(['ticker','date']).any():
        raise ValueError('Панель')
    w = 1/(17*p.groupby('ticker').rv.transform('size'))
    a,b = p.rv/p[BASE],p.rv/f
    def loss(r):
        return w*(r-np.log(r)-1)
    dq = loss(b)-loss(a)
    err0,err = (p.rv-p[BASE]).abs(),(p.rv-f).abs()
    big = a.ge(4)
    cnt = big.groupby(p.tp).transform('sum')
    shock = np.select([~big,cnt.eq(1),cnt.le(5)],['rest','single','few'],'many')
    move = np.select([f.gt(p[BASE]),f.lt(p[BASE])],['up','down'],'same')
    axes = pd.DataFrame(dict(year=p.date.dt.year,month=p.date.dt.strftime('%Y-%m'),
                             ticker=p.ticker,state=p.state,shock=shock,direction=move))
    v = pd.DataFrame(dict(n=1,dq=dq,dmse=(err**2-err0**2)/len(p),dmae=(err-err0)/len(p),
                          gain=(-dq).clip(lower=0),harm=dq.clip(lower=0),
                          fixed=(big&b.lt(4)).astype(int),new=(~big&b.ge(4)).astype(int)))
    return v,axes,loss(a),err0,err


@lru_cache(None)
def stats(n):
    return pd.read_csv(ROOT/f'krug_{n}/ZNACH.csv')


def dm(n,rule,h):
    d = stats(n)
    t = d[d.pravilo.eq(rule)&d.h.eq(h)&d.period.eq('full')]
    if len(t)!=1:
        raise ValueError(rule)
    return t[['mean_d','lrv','dm']].iloc[0].to_numpy()


def forecast(n,k,period,h,p):
    rule = f'H{n}_P{k}'
    keys = ['ticker','date','tp','rv','state',BASE]
    path = DATA/f'krug_{n}/{rule}_{period}_h{h}.parquet'
    if n>=588:
        from .compact588 import read_registered
        q = read_registered(path,columns=keys+[rule])
    else:
        q = pd.read_parquet(path,columns=keys+[rule])
    pd.testing.assert_frame_equal(p[keys],q[keys],check_exact=True)
    return q[rule]


def complement(p,loss0,changes):
    gain = (-changes).clip(lower=0)
    count = gain.gt(0).sum(axis=1)
    corr = changes.groupby(p.date).sum().corr()
    return dict(any_win=count.gt(0).sum(),all_win=count.eq(changes.shape[1]).sum(),
                ceiling=loss0[count.gt(0)].sum(),oracle=gain.max(axis=1).sum(),
                **{f'c{i+1}{j+1}':corr.iloc[i,j] for i,j in combinations(range(changes.shape[1]),2)})


def analysis(n):
    groups,rows,joint = [],[],[]
    for period in ('full','T2019'):
        for h in (1,5,22):
            p = source(period,h)
            for k in K:
                f = forecast(n,k,period,h,p)
                meta = dict(rule=f.name,period=period,h=h)
                v,axes,loss0,e0,e = contributions(p,f)
                for axis in axes:
                    g = v.groupby(axes[axis]).sum().rename_axis('key').reset_index()
                    np.testing.assert_allclose(g[v.columns].sum(),v.sum(),rtol=1e-12,atol=1e-13)
                    groups.append(g.assign(axis=axis,**meta))
                extra = {}
                if period=='full':
                    for r,rule,s in [(152,BASE,'0'),(n,f.name,'')]:
                        extra.update(zip(['mean'+s,'lrv'+s,'dm'+s],dm(r,rule,h)))
                rows.append(dict(**meta,**v.sum().to_dict(),rmse0=np.sqrt((e0**2).mean()),
                                 rmse=np.sqrt((e**2).mean()),mae0=e0.mean(),mae=e.mean(),**extra))
                if n%3==2 and n!=503:
                    diffs = [contributions(p,forecast(i,k,period,h,p))[0].dq for i in (n-2,n-1)]
                    joint.append(dict(k=k,period=period,h=h,
                             **complement(p,loss0,pd.concat(diffs+[v.dq],axis=1))))
            if n==503:
                pieces = [pd.concat([contributions(p,forecast(i,k,period,h,p))[0].dq
                                     for k in K],axis=1) for i in [502,503]]
                for label,changes in zip([502,503,0],pieces+[pd.concat(pieces,axis=1)]):
                    joint.append(dict(k=label,period=period,h=h,**complement(p,loss0,changes)))
    return pd.DataFrame(rows),pd.concat(groups,ignore_index=True),pd.DataFrame(joint)


def write(n,check):
    rows,g,j = analysis(n)
    folder = ROOT/f'deep_{n}'
    if not check:
        folder.mkdir(exist_ok=True)
    log = pd.DataFrame([dict(round=n,rows=len(rows),groups=len(g),joint=len(j),openings=0)])
    for name,d in [('SUMMARY',rows),('GROUPS',g),('JOINT',j),('REGISTER',log)]:
        if len(d):
            save(folder/f'{name}.csv',d.to_csv(index=False),check)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('n',type=int)
    cli.add_argument('--check',action='store_true')
    a = cli.parse_args()
    write(a.n,a.check)
