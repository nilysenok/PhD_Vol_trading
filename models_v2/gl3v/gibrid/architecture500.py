"""Descriptive audit of previously opened outcomes. No forecast selection."""
import argparse
import re
import numpy as np
import pandas as pd
from .g005_outputs import ROOT

HS = [1,5,22]
MAIN = ['full','T2019']
TARGETS = [.292,.469,.678,.207,.293,.310]
METRICS = ['m17','rmse','mae']
KEY = ['pravilo','period','h']


def read(path):
    return pd.read_csv(path,float_precision='round_trip')


def inventory(log):
    opening = read(ROOT/'OTKRYTIYA.csv')
    d = pd.DataFrame(index=pd.RangeIndex(1,501,name='n'))
    d['attempts'] = log.groupby('krug').size()
    for period in MAIN:
        d[period] = opening.loc[opening.period.eq(period)].groupby('krug').size()
    d = d.fillna(0).astype(int)
    assert d.attempts.sum()==len(log) and d[MAIN].sum().sum()==len(opening)
    reports = {}
    for path in ROOT.glob('OTCHET_krugi_*.md'):
        m = re.fullmatch('OTCHET_krugi_([0-9]+)_([0-9]+).md',path.name)
        if m:
            for i in range(int(m[1]),int(m[2])+1):
                reports[i] = path.name
    d['report'] = [reports.get(i,f'krug_{i}/OTCHET.md') for i in d.index]
    assert all((ROOT/s).is_file() for s in d.report)
    return d.reset_index()


def panel(n,log):
    root = ROOT/f'krug_{n}'
    a = read(root/'REZ.csv')[KEY+['m17']]
    b = read(root/'RMSE_MAE.csv')[KEY+['rmse','mae']]
    v = read(root/'DM_BENCHMARKS.csv')
    dm = v.loc[(v.benchmark=='harj')&(v.period=='full'),KEY+['dm','p2','p2_holm3_harj','p2_holm9']]
    assert len(dm)==9 and len(a)==len(b)==36
    d = a.merge(b,on=KEY,validate='1:1').merge(dm,on=KEY,how='left',validate='1:1')
    assert len(d)==36 and d.pravilo.nunique()==3
    assert np.isfinite(d[METRICS]).all().all()
    assert np.isfinite(d.loc[d.period.eq('full'),dm.columns[3:]]).all().all()
    t = log.loc[log.krug.eq(n)].rename(columns={'gorizont':'h'}).drop_duplicates(KEY,keep='last')
    pair = a.merge(t,on=KEY,validate='1:1')
    assert len(pair)==36
    np.testing.assert_allclose(pair.m17_x,pair.m17_y,rtol=0,atol=1.e-14)
    d.insert(0,'n',n)
    return d


def wide(d,key):
    return d.pivot(index='pravilo',columns=['period','h'],values=key).loc[:,pd.MultiIndex.from_product([MAIN,HS])]


def groups(data):
    allv = {k:wide(data,k) for k in METRICS}
    q = allv['m17']
    base = 'H152_P22'
    bad = data[(data.h==22)&(data.period=='full_bez2022')].set_index('pravilo').m17
    flags = data.loc[data.period.eq('full')]
    stats = ((flags.dm>0)&(flags.p2<.01)).groupby(flags.pravilo).all()
    ref = q.loc[base]
    rows = []
    for i,j in [(i,i+2) for i in range(150,501,3)]+[(150,500)]:
        names = data.loc[data.n.between(i,j),'pravilo'].unique()
        v = q.loc[names]
        assert v.shape==(3*(j-i+1),6) and np.isfinite(v).all().all()
        m = v.to_numpy()<=TARGETS
        f = v['full',22]<ref['full',22]
        e = bad.loc[names]<bad.loc[base]
        r = dict(first=i,last=j,count=len(v),unique=len(v.round(12).drop_duplicates()),
                 full3=m[:,:3].all(1).sum(),t1=m[:,3].sum(),t5=m[:,4].sum(),t22=m[:,5].sum(),
                 six=m.all(1).sum(),dm3=stats.loc[names].sum(),delta22=(v-ref)['T2019',22].median(),
                 better_both=(f&e).sum(),better_only_full=(f&~e).sum(),
                 better_only_ex=(~f&e).sum(),better_neither=(~f&~e).sum())
        for key,z in allv.items():
            w = z.loc[names]<z.loc[base]
            for cut in MAIN:
                r[key+'_'+cut] = w[cut].all(axis=1).sum()
            r[key+'_six'] = w.all(axis=1).sum()
        rows.append(r)
    q = q.copy()
    q.columns = [f'{a}_{b}' for a,b in q.columns]
    q['ratio'] = (q.to_numpy()/TARGETS).max(1)
    for period in ('full_bez2022','extended'):
        extra = data[data.period==period].pivot(index='pravilo',columns='h',values='m17')
        for h in HS:
            q[f'{period}_{h}'] = extra[h]
    summary = q.agg(['min','median','max']).T.rename_axis('metric').reset_index()
    return data.assign(ratio=data.pravilo.map(q.ratio)),pd.DataFrame(rows),summary


def joint():
    rows = []
    for n in range(311,501,3):
        path = ROOT/f'deep_{n}/JOINT.csv'
        if not path.exists():
            rows.append(dict(n=n))
            continue
        d = read(path)
        v = d.loc[(d.k==22)&(d.h==22)&(d.period=='T2019'),['oracle','c12','c13','c23']]
        assert len(v)==1
        rows.append(dict(n=n,**v.iloc[0].to_dict()))
    d = pd.DataFrame(rows).set_index('n')
    d.loc[0] = d.median()
    return d.reset_index()


def main(check):
    dest = ROOT/'review_500/arch'
    dest.mkdir(exist_ok=True)
    log = read(ROOT/'POPYTKI.csv')
    inv = inventory(log)
    a,g,r = groups(pd.concat([panel(n,log) for n in range(150,501)],ignore_index=True))
    for name,p in zip(['inventory','long','groups','ranges','joint'],[inv,a,g,r,joint()]):
        f = dest/(name+'.csv')
        text = p.to_csv(index=False)
        if check or f.exists():
            assert text==f.read_text(),name
        else:
            f.write_text(text)
    print(g.tail(1).to_string(index=False),r.to_string(index=False),sep='\n')


if __name__=='__main__':
    arg = argparse.ArgumentParser()
    arg.add_argument('--check',action='store_true')
    main(arg.parse_args().check)
