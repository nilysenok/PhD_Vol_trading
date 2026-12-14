"""Иерархические компоненты условного ожидания по ранним состояниям."""
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from .krug348_350 import trust,sha,split,training,source,warmup,ROOT,ENDS,save,card_path,apply,run
from .state66 import source as raw

PATH = ROOT/'early_360/CHOICE.json'


def states(p,data,n):
    a = data.loc[data.date.ge('2014-01-01')&np.isfinite(data.rv)&data.rv.gt(0)
                 &np.isfinite(data.jump)&data.jump.between(0,data.rv)].copy()
    if n==361:
        counts = a.jump.ge(a.rv/2).astype(float).groupby(a.date).sum(min_count=17).dropna()
        d = counts.index
        g = np.digitize(counts,[1,2,6])
    elif n==362:
        a = a[np.isfinite(a.rsv_neg)].copy()
        a['group'] = 2*a.jump.gt(0).astype(int)+a.rsv_neg.gt(a.rv/2).astype(int)
    elif n==360:
        a['group'] = a.jump.gt(0).astype(int)+a.jump.ge(a.rv/2).astype(int)
    else:
        raise ValueError(n)
    dates = np.full(len(p),np.datetime64('NaT','ns'))
    groups = np.full(len(p),-1)
    for t,i in p.groupby('ticker').indices.items():
        if n!=361:
            s = a[a.ticker.eq(t)].sort_values('date')
            d,g = pd.DatetimeIndex(s.date),s['group'].to_numpy()
        idx = d.searchsorted(p.date.iloc[i],side='left')-1
        ok = idx>=0
        dates[i[ok]] = d.to_numpy()[idx[ok]]
        groups[i[ok]] = g[idx[ok]]
    now = p.date.to_numpy()
    if (dates>=now).any():
        raise ValueError('Хронология')
    groups[dates<now-np.timedelta64(7,'D')] = -1
    return p.assign(source_date=dates,early_group=groups)


def fit(p):
    if not p.target_jump.between(0,p.y).all():
        raise ValueError('Состав цели')
    r = np.minimum(p.y/p.B,8.)
    j = r*p.target_jump/p.y
    values = np.column_stack((r-j,(j>0).astype(float),j.where(j>0)))
    def shrink(mask,prior,k):
        a = values[mask]
        return (np.nansum(a,axis=0)+k*prior)/(np.isfinite(a).sum(axis=0)+k)
    prior = np.nansum(values,axis=0)/np.maximum(1,np.isfinite(values).sum(axis=0))
    table = {}
    groups = p.early_group.to_numpy()
    for t in sorted(p.ticker.unique()):
        own = p.ticker.eq(t).to_numpy()
        main = shrink(own,prior,22)
        table[t] = {'-1':main.tolist()}
        for g in range(4):
            center = shrink(groups==g,prior,17)
            table[t][str(g)] = shrink(own&(groups==g),center,22).tolist()
    return table


def paths(p,table):
    out = np.empty((len(p),4))
    for (t,g),i in p.groupby(['ticker','early_group']).indices.items():
        c,f,s = table[t]['-1']
        a,b,d = table[t][str(g)]
        out[i] = [c+f*s,a+f*s,a+b*s,a+b*d]
    if not (np.isfinite(out)&(out>0)).all():
        raise ValueError('Масштаб')
    return out


def early(year,h,n):
    end = f'{year}-12-31'
    panel = training(end,h)
    q = states(panel[panel.date.ge('2014-01-01')],raw(end),n)
    tr,va = split(q,year,n)
    target = raw(end)[['ticker','date','jump']].rename(columns={'date':'tp','jump':'target_jump'})
    table = fit(tr.merge(target,on=['ticker','tp'],how='left',validate='one_to_one'))
    t = paths(va,table)
    def score(i):
        z = va.y/(va.B*t[:,i])
        loss = (z-1-np.log(z)).groupby(va.ticker).mean()
        if len(loss)!=17 or not np.isfinite(loss).all():
            raise ValueError('Состав')
        return float(loss.mean())
    b,v = score(0),score(3)
    return dict(base=b,conditional=v,active=v<b,table=table,ntrain=len(tr),nval=len(va),
                last_train=str(tr.tp.max().date()),first_val=str(va.date.min().date()))


def freeze(check):
    data = {period:{str(h):{str(n):early(y,h,n) for n in range(360,363)} for h in (1,5,22)}
            for period,y in [('full',2016),('T2019',2018)]}
    for key,values in data.items():
        print(key,{h:[n for n,s in row.items() if s['active']] for h,row in values.items()})
    data['card'] = sha(card_path(360))
    PATH.parent.mkdir(exist_ok=True)
    save(PATH,json.dumps(data,indent=2,allow_nan=False)+'\n',check)


def log_steps(t):
    x = np.log(t[:,1:]/t[:,:-1])
    # При точном равенстве итогов исключаем ложный ненулевой сигнал округления.
    same = t[:,3]==t[:,0]
    x[same,2] = -(x[same,0]+x[same,1])
    return x


def calculate(base,period,h,n):
    p = source(period,h)
    pd.testing.assert_frame_equal(p[base.columns],base,check_exact=True)
    q = states(p,raw(ENDS[period]),n)
    key = 'T2019' if period=='T2019' else 'full'
    item = json.loads(PATH.read_text())[key][str(h)][str(n)]
    t = paths(q,item['table'])
    x = log_steps(t) if item['active'] else np.zeros((len(p),3))
    u = x.sum(axis=1).clip(-np.log(2),np.log(2))
    result = {}
    for name,a in trust(q,u).items():
        j = a*u
        result[name] = q.assign(B=j,trust=a,u=u,x1=x[:,0],x2=x[:,1],x3=x[:,2],b1=a,b2=a,b3=a,
                                **{f'H{n}_{name}':apply(q,j)})
    return result


def execute(n,check):
    root = ROOT.parents[2]
    buf = subprocess.check_output(['git','show','HEAD:'+str(PATH.relative_to(root))],cwd=root)
    if buf!=PATH.read_bytes() or json.loads(buf)['card']!=sha(card_path(360)):
        raise ValueError('Выбор не зафиксирован')
    run(n,check,['P5','P22','P63'],calculate,'разделение частоты и тяжести, после full и 2019')


if __name__=='__main__':
    freeze('--check' in sys.argv)
