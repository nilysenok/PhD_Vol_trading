from pathlib import Path
import math
import pandas as pd
import numpy as np
from scipy.stats import t
def loss(x,y):
    r=x/y
    return r-1-np.log(r)
def score(df,v):
    df=df.loc[np.isfinite(df.rv)&(df.rv>0)]
    return loss(df.rv,df[v]).groupby(df.ticker).mean().mean()
def dm(df,v,h):
    df=df.loc[np.isfinite(df.rv)&(df.rv>0)]
    delta=loss(df.rv,df.f_harj)-loss(df.rv,df[v])
    dd=(delta / (17*df.groupby('ticker').rv.transform('size'))).groupby(df.date).sum().to_numpy()
    T=len(dd)
    lag=max(h-1,int(4*(T/100)**(2/9)))
    c=dd-dd.mean()
    lr=np.correlate(c,c,mode='full')[T-1:T+lag]/T
    lrv=lr[0]+sum(2*(1-i/(lag+1))*lr[i] for i in range(1,lag+1))
    z=dd.mean()/math.sqrt(lrv/T)
    hln=z*math.sqrt((T+1-2*h+h*(h-1)/T)/T)
    return math.erfc(abs(z)/math.sqrt(2)),2*t.sf(abs(hln),T-1)
def holm(seq):
    floor=0
    for i,(k,p) in enumerate(sorted(seq.items(),key=lambda x:x[1])):
        floor=max(floor,min(1,p*(len(seq)-i)))
        yield k,floor

root=Path('data/regen/gl3v_gibrid')
tab=Path('docs/plany/gibrid/krug_25')
rez=pd.read_csv(tab/'REZ.csv').set_index(['pravilo','h','period'])
test=pd.read_csv(tab/'ZNACH.csv').set_index(['pravilo','h','period'])
contrib=pd.read_csv(tab/'VKLAD.csv').set_index(['pravilo','h','period','year','ticker']).sort_index()
end=pd.Timestamp('2026-02-27')
keys=['ticker','date','tp']
def load(n,v,p,h):
    return pd.read_parquet(root/f'krug_{n}'/f'{v}_{p}_h{h}.parquet',columns=keys+['f','rv'],filters=[('date','<=',end),('tp','<=',end)])
def harj(p,h):
    return pd.read_parquet(root/'panel_r7'/f'PANEL_R7_{p}_h{h}.parquet',columns=keys+['f_harj'],filters=[('date','<=',end),('tp','<=',end)])
def universe(n,v,p,h):
    if p=='extended':
        return pd.concat([load(n,v,'pul2026_2017_2025',h),load(n,v,'Y2026',h)],ignore_index=True)
    if p=='full_bez2022':
        x=load(n,v,'full',h)
        return x[x.date.dt.year!=2022].reset_index(drop=True)
    return load(n,v,p,h)
p_all={}
for v in ('G22','G25a','G25b','G25v'):
 for h in (1,5,22):
  for p in ('full','T2019','full_bez2022','extended'):
    b=universe(22,'G22',p,h)
    d=universe(25,v,p,h)
    pd.testing.assert_frame_equal(b[keys+['rv']],d[keys+['rv']],check_exact=True)
    if v=='G22' or h in (1,5):
        np.testing.assert_array_equal(b.f,d.f)
    panel=harj('T2019' if p=='T2019' else 'full',h)
    if p=='extended':
        panel=pd.concat([panel,harj('Y2026',h)],ignore_index=True)
    k=(v,h,p)
    d=d.merge(panel,on=keys,validate='one_to_one')
    assert len(d)==len(b) and d.f_harj.notna().all()
    s=score(d,'f')
    d['delta']=loss(d.rv,d.f)-loss(b.rv,b.f)
    d['year']=d.date.dt.year
    n=d.groupby('ticker').f.transform('size')
    g=d.assign(weighted=d.delta/(17*n)).groupby(['year','ticker'])
    g=g.agg(n=('delta','size'),weight=('weighted','sum'),total=('delta','sum'),avg=('delta','mean'))
    c=contrib.loc[k].reindex(g.index)
    np.testing.assert_allclose(g.weight,c.m17_delta,atol=5e-14)
    np.testing.assert_allclose(g.total,c['sum'],atol=5e-14)
    np.testing.assert_allclose(g.avg,c['mean'],atol=5e-14)
    np.testing.assert_array_equal(g.n,c['size'])
    np.testing.assert_allclose(g.weight.sum(),s-score(b,'f'),atol=5e-14)
    np.testing.assert_allclose([s,g.weight.sum()],rez.loc[k,['m17','delta']].to_numpy(float),atol=5e-14)
    sig=dm(d,'f',h)
    np.testing.assert_allclose(sig,test.loc[k,['p2','p2_hln']].to_numpy(float),rtol=1e-9,atol=1e-25)
    p_all[k]=sig[0]
    if h==22:
        print(v,p,f'{s:.10f}',f'{sig[0]:.10g}')
for v in ('G22','G25a','G25b','G25v'):
  pp={k:p for k,p in p_all.items() if k[0]==v}
  for period in ('full','extended'):
      for k,p in holm({k:p for k,p in pp.items() if k[2]==period}):
          np.testing.assert_allclose(p,test.loc[k,'p2_holm3'],rtol=1e-9,atol=1e-25)
  for k,p in holm({k:p for k,p in pp.items() if k[2]!='extended'}):
      np.testing.assert_allclose(p,test.loc[k,'p2_holm9'],rtol=1e-9,atol=1e-25)
print('COMPLETE: 48 QLIKE, 48 DM/HLN, Holm, all contributions by paper/year.')
