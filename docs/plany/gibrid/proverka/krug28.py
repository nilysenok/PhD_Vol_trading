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
tab=Path('docs/plany/gibrid/krug_28')
rez=pd.read_csv(tab/'REZ.csv').set_index(['pravilo','h','period'])
test=pd.read_csv(tab/'ZNACH.csv').set_index(['pravilo','h','period'])
refs=pd.read_csv(tab/'RESHENIE.csv').set_index('pravilo')
saved_events=pd.read_csv(tab/'EVENTS.csv',parse_dates=['date','tp','R','X','rek_publ'])
saved_cont=pd.read_csv(tab/'VKLAD.csv').set_index(['period','pravilo','category']).sort_index()
end=pd.Timestamp('2026-02-27')
keys=['ticker','date','tp']
names=['G28a','G28b','G28v']
variants=['G25a',*names,*[v+'_k' for v in names]]
hist='pul2026_2017_2025'
parts=['full','T2019',hist,'Y2026']
def load(n,v,p,h,fields=keys+['f','rv']):
    q=pd.read_parquet(root/f'krug_{n}'/f'{v}_{p}_h{h}.parquet',columns=fields,filters=[('date','<=',end),('tp','<=',end)])
    assert not q.duplicated(keys).any()
    return q
def harj(p,h):
    return pd.read_parquet(root/'panel_r7'/f'PANEL_R7_{p}_h{h}.parquet',columns=keys+['f_harj'],filters=[('date','<=',end),('tp','<=',end)])
records=pd.read_csv(tab.parent/'krug_19/REKOMENDACII_AB.csv')
outcomes={'утверждена':'утверждена','otkloneno':'отклонена','pereneseno':'перенесена','utverzhdeno_inache':'изменена'}
events={}
for r in records.loc[(records.stupen=='vtoroj')&(records.v_rasshirennom=='да')].itertuples():
    g=pd.Timestamp(r.gap)
    R=pd.Timestamp(r.rek_izvestna_s)
    P=pd.Timestamp(r.rek_publ)
    X=pd.Timestamp(r.ishod_izvesten_s) if r.ishod_izvesten_s!='не подтверждён' else pd.Timestamp('2200-01-01')
    assert P<=R
    events.setdefault((r.ticker,g),[]).append((R,X,P,r.rek_dps,outcomes[r.ishod],r.istochnik,r.rek_reestr))
assert sum(map(len,events.values()))==80
hit_table=[]
def sources(p):
    d=load(25,'G25a',p,22)
    x,y=[load(21,v,p,22) for v in ('G21','G21r')]
    for q in (x,y):
        pd.testing.assert_frame_equal(q[keys+['rv']],d[keys+['rv']],check_exact=True)
    diff=y.f-x.f
    assert (diff>=-1e-14).all() and np.isfinite(diff).all()
    diff=diff.clip(lower=0)
    d['T']=diff
    np.testing.assert_allclose(x.f+d['T'],y.f,rtol=0,atol=1e-14)
    tag={}
    for s in d[d['T']>0].itertuples():
        available=[rec for rec in events.get((s.ticker,s.tp),[]) if rec[0]<=s.date<rec[1]]
        assert available and all(t[2]<=s.date for t in available)
        labels=set()
        for R,X,P,amount,cat,src,reg in available:
            hit_table.append(dict(ticker=s.ticker,date=s.date,tp=s.tp,T=s.T,rek_publ=P,
                                  rek_dps=amount,R=R,X=X,category=cat,istochnik=src,rek_reestr=reg,period=p))
            labels.add(cat)
        tag[(s.ticker,s.date,s.tp)]='+'.join(sorted(labels))
    d['category']=d.set_index(keys).index.map(tag)
    return d
def make(d):
    x=d.copy()
    x['T_k']=0.
    for _,g in d.groupby('ticker'):
        ordered=g.sort_values('date')
        if len(ordered)>250:
            x.loc[ordered.index[250:],'T_k']=ordered['T'].to_numpy()[:-250]
    x['G25a']=x.f
    for term,suffix in [('T',''),('T_k','_k')]:
        F=x.f.to_numpy()
        D=x[term].to_numpy()
        x['G28a'+suffix]=F+D
        x['G28b'+suffix]=F+np.minimum(F,D)
        x['G28v'+suffix]=np.maximum(F,D)
    return x
cache={p:sources(p) for p in parts}
ee=pd.DataFrame(hit_table)[saved_events.columns]
pd.testing.assert_frame_equal(ee,saved_events,check_exact=False,atol=1e-14,rtol=1e-14)
ext=make(pd.concat([cache[hist],cache['Y2026']],ignore_index=True))
h22={'full':make(cache['full']),'T2019':make(cache['T2019']),
     hist:ext.iloc[:len(cache[hist])].reset_index(drop=True),
     'Y2026':ext.iloc[len(cache[hist]):].reset_index(drop=True)}
for p,d in h22.items():
    expected=load(28,'DR',p,22,keys+['rv','T','T_k'])
    pd.testing.assert_frame_equal(d[expected.columns],expected,check_exact=True)
    for v in variants[1:]+['G28']:
        out=load(28,v,p,22)
        pd.testing.assert_frame_equal(out[keys+['rv']],d[keys+['rv']],check_exact=True)
        np.testing.assert_array_equal(out.f,d['G28a' if v=='G28' else v])
h22['extended']=ext
h22['full_bez2022']=h22['full'][h22['full'].date.dt.year!=2022].copy()
for p,d in h22.items():
    n=d.groupby('ticker').f.transform('size')
    for v in names:
        active=d.category.notna()
        contribution=(loss(d.rv,d[v])-loss(d.rv,d.G25a))/(17*n)
        category=d.loc[active,'category']
        groups=d[active].assign(changed=d[v]!=d.G25a,delta_m17=contribution).groupby(category)
        x=groups.agg(rows=('f','count'),changed=('changed','sum'),delta_m17=('delta_m17','sum'))
        if x.empty:
            assert (p,v) not in saved_cont.index.droplevel('category')
            continue
        y=saved_cont.loc[(p,v)]
        pd.testing.assert_frame_equal(x,y,check_exact=False,atol=1e-14,rtol=1e-14)
p_all={}
metrics={}
wrap=('full','T2019','full_bez2022','extended')
for h in (1,5,22):
    if h!=22:
        series={}
        for p in parts:
            d=load(25,'G25a',p,h)
            for v in variants[1:]+['G28']:
                pd.testing.assert_frame_equal(d,load(28,v,p,h),check_exact=True)
            series[p]=d.assign(**{v:d.f for v in variants})
        series['full_bez2022']=series['full'][series['full'].date.dt.year!=2022]
        series['extended']=pd.concat([series[hist],series['Y2026']],ignore_index=True)
    else:
        series=h22
    for p in wrap:
        comparator=harj('T2019' if p=='T2019' else 'full',h)
        if p=='extended':
            comparator=pd.concat([comparator,harj('Y2026',h)],ignore_index=True)
        d=series[p].merge(comparator,on=keys,validate='one_to_one')
        assert len(d)==len(series[p]) and d.f_harj.notna().all()
        baseline=score(d,'G25a')
        for v in variants:
            k=(v,h,p)
            value=score(d,v)
            np.testing.assert_allclose([value,value-baseline],rez.loc[k,['m17','delta']].to_numpy(float),atol=5e-14,rtol=0)
            p_value=dm(d,v,h)
            np.testing.assert_allclose(p_value,test.loc[k,['p2','p2_hln']].to_numpy(float),rtol=1e-9,atol=1e-25)
            p_all[k]=p_value[0]
            metrics[k]=value-baseline
for v in variants:
  pp={k:p for k,p in p_all.items() if k[0]==v}
  for period in wrap:
      for k,p in holm({k:p for k,p in pp.items() if k[2]==period}):
          np.testing.assert_allclose(p,test.loc[k,'p2_holm3'],rtol=1e-9,atol=1e-25)
  for k,p in holm({k:p for k,p in pp.items() if k[2]!='extended'}):
      np.testing.assert_allclose(p,test.loc[k,'p2_holm9'],rtol=1e-9,atol=1e-25)
accepted=[]
for v in names:
    values=(metrics[v,22,'full'],metrics[v,22,'T2019'],metrics[v+'_k',22,'full'])
    eligible=np.max(np.abs(h22['full'][v]/h22['full'].f-1))>1e-12
    passed=eligible and values[0]<0 and values[1]<=1e-12 and values[2]>=0
    assert bool(refs.loc[v,'active'])==eligible and bool(refs.loc[v,'prinyat'])==passed
    np.testing.assert_allclose(values,refs.loc[v,['delta_full','delta_t2019','delta_control']].to_numpy(float),rtol=0,atol=5e-14)
    if passed: accepted.append(v)
winner=min(accepted,key=lambda v:metrics[v,22,'full'])
assert refs.loc[winner,'vybran']
print(f'{winner}; {len(metrics)} QLIKE and DM tests incl HLN plus Holm; {len(ee)} eligible associations')
for p in wrap:
    print(p,rez.loc[(winner,22,p),'m17'],p_all[winner,22,p])
