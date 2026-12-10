from pathlib import Path
import math
import hashlib
import json
import pandas as pd
import numpy as np
from scipy.stats import t

root=Path('data/regen/gl3v_gibrid')
tab=Path('docs/plany/gibrid/krug_29')
cutoff=pd.Timestamp('2026-02-03')
hs=(1,5,22)
rules=('unit','vr','vo','gr')
keys=['ticker','date']
tags=['f_harj','f_xgb_opora_exp','f_st_exp']
shared=keys+['tp','rv','s_rang252']
def historical(period,h,fields,bounds):
    return pd.read_parquet(root/'panel_r'/f'PANEL_R_{period}_h{h}.parquet',columns=fields,filters=bounds)
def early_rows(h,p):
    x=historical('PRED2017',h,shared+tags,[('tp','<',pd.Timestamp('2017-01-01'))])
    if p=='T2019':
        more=historical('full',h,shared+tags,[('date','>=',pd.Timestamp('2017-01-01')),('tp','<',pd.Timestamp('2018-01-01'))])
        x=pd.concat([x,more],ignore_index=True)
    mask=np.isfinite(x[tags]).all(axis=1)&(x[tags]>0).all(axis=1)&x.rv.gt(0)&np.isfinite(x.rv)
    x=x.loc[mask].copy()
    assert not x.duplicated(keys).any()
    x['P']=np.cbrt(x[tags[0]]*x[tags[1]]*x[tags[2]])
    return x
def val2018(h):
    x=historical('T2019',h,shared+['f_harj','tp_harj','rv_harj'],[('date','>=',pd.Timestamp('2018-01-01')),('tp','<',pd.Timestamp('2019-01-01'))])
    ok=np.isfinite(x.f_harj)&np.isfinite(x.rv)&x.f_harj.gt(0)&x.rv.gt(0)
    x=x.loc[ok].copy()
    assert (x.tp==x.tp_harj).all() and (x.rv==x.rv_harj).all()
    return x.assign(P=x.f_harj)

src_dir=tab.parent/'krug_26'
manifest_file=src_dir/'SOURCES.json'
registry=json.loads(manifest_file.read_text())
raw_sources={}
for name, meta in registry.items():
    path=src_dir/meta['normalized_file']
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['normalized_sha256']
    series=pd.read_csv(path,parse_dates=['date']).set_index('date').value
    assert len(series)==meta['observations'] and str(series.index[0].date())==meta['first'] and str(series.index[-1].date())==meta['last']
    assert series.index.max()<=cutoff and series.index.min()>=pd.Timestamp('2014-01-01')
    raw_sources[name]=series
common=raw_sources['usd'].index.intersection(raw_sources['eur'].index)
moves={}
rms={}
for currency in ('usd','eur'):
    s=raw_sources[currency]
    a=np.log(s.to_numpy())
    moves[currency]=pd.Series(a[5:]-a[:-5],index=s.index[5:])
    rms[currency]=pd.Series([np.sqrt(np.mean(np.diff(a[j-5:j+1])**2)) for j in range(5,len(a))],index=s.index[5:])
series={'vr':(rms['usd'].loc[common[5:]]+rms['eur'].loc[common[5:]])/2,
        'vo':(moves['usd'].loc[common[5:]]+moves['eur'].loc[common[5:]])/2,
        'gr':raw_sources['vix']}
labels={}
for name, source in series.items():
    x=source.to_numpy()
    labels[name]=np.array([-1]*252+[int(x[i]>np.quantile(x[i-252:i],.9) and (name!='vo' or x[i]>0)) for i in range(252,len(x))])
def attach(df):
    df=df.copy()
    dates=df.date.to_numpy()
    day=np.timedelta64(1,'D')
    for name in rules[1:]:
        obs=series[name].index.to_numpy()
        best=np.maximum(0,np.searchsorted(obs,dates-2*day,side='right')-1)
        available=(obs[best]<=dates-2*day)&(obs[best]>=dates-10*day)
        df[name]=np.where(available,labels[name][best],-1)
    return df

def fit(data,rule):
    if rule=='unit':
        return dict(A=0.,tail_rows=0,sum_residual=0.)
    tail=data[data[rule]==1]
    total=(tail.rv-tail.P).sum()
    return dict(A=max(0.,total/(len(tail)+170)) if len(tail)>=170 else 0.,
                tail_rows=len(tail),sum_residual=total)
def use(df,rule,parameters):
    if rule=='unit':
        return df.P
    return df.P+np.where(df[rule]==1,parameters['A'],0.)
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

def validate_phase():
    recorded=pd.read_csv(tab/'VALIDACIYA.csv').set_index(['period','h','rule'])
    artifact=json.loads((tab/'VYBOR.json').read_text())
    card=next((tab.parent/'kartochki').glob('K32*.md'))
    assert hashlib.sha256(card.read_bytes()).hexdigest()==artifact['card_sha256']
    assert hashlib.sha256(manifest_file.read_bytes()).hexdigest()==artifact['source_manifest_sha256']
    params={}
    for p in ('full','T2019'):
        sources={}
        totals=dict.fromkeys(rules,0.)
        print(p,flush=True)
        for h in hs:
            source=attach(early_rows(h,p))
            sources[h]=source
            if p=='full':
                boundary=pd.Timestamp('2016-01-01')
                train=source.loc[source.tp<boundary]
                valid=source.loc[source.tp>=boundary]
            else:
                train=source
                valid=attach(val2018(h))
            assert valid.ticker.nunique()==17
            print(h,len(train),len(valid),len(source),flush=True)
            for name in rules:
                learned=fit(train,name)
                s=score(valid.assign(est=use(valid,name,learned)),'est')
                row=recorded.loc[(p,h,name)]
                np.testing.assert_allclose(s,row.m17,atol=5e-14)
                for k, arr in [('train',train),('val',valid),('refit',source)]:
                    assert len(arr)==row[k+'_rows']
                    assert str(arr.tp.max().date())==row[k+'_last']
                for field,value in learned.items():
                    np.testing.assert_allclose(value,row[field],rtol=0.,atol=1e-14)
                assert int((valid[name]==1).sum() if name!='unit' else 0)==row.val_tail_rows
                totals[name]+=s
        winner=min(rules,key=totals.__getitem__)
        assert winner==artifact['periods'][p]['rule']
        print('choice', winner,totals,flush=True)
        for key in rules:
            np.testing.assert_allclose(totals[key],artifact['periods'][p]['sums_m17'][key],atol=5e-14)
        params[p]=(winner,{})
        for h in hs:
            learned=fit(sources[h],winner)
            r=artifact['periods'][p]['parameters'][str(h)]
            for field,value in learned.items():
                np.testing.assert_allclose(value,r[field],rtol=0.,atol=1e-14)
            params[p][1][h]=learned
    return params
def read_estimation(h,p):
    parts=('pul2026_2017_2025','Y2026') if p=='po_03_02_2026' else (p,)
    frames=[]
    for part in parts:
        name='full' if part=='pul2026_2017_2025' else part
        baked=pd.read_parquet(root/'krug_25'/f'G25a_{part}_h{h}.parquet',columns=keys+['tp','rv','f'],filters=[('date','<=',cutoff),('tp','<=',cutoff)])
        f=historical(name,h,keys+['s_rang252','f_harj'],[('date','<=',cutoff)])
        frames.append(baked.merge(f,on=keys,validate='one_to_one').rename(columns={'f':'P'}))
    return attach(pd.concat(frames,ignore_index=True).sort_values(keys,ignore_index=True))

def evaluation_phase(params):
    rez=pd.read_csv(tab/'REZ.csv').set_index(['period','h'])
    sig=pd.read_csv(tab/'ZNACH.csv').set_index(['period','h'])
    ps={}
    maxdiff=0.
    for h in hs:
        for p in ('full','T2019','po_03_02_2026'):
            d=read_estimation(h,p)
            assert not d.f_harj.isna().any()
            name, parts=params['T2019' if p=='T2019' else 'full']
            d['estimate']=use(d,name,parts[h])
            ref=pd.read_parquet(root/'krug_29'/f'G29_{p}_h{h}.parquet',filters=[('date','<=',cutoff),('tp','<=',cutoff)])
            pd.testing.assert_frame_equal(ref[keys+['tp','rv']],d[keys+['tp','rv']],check_exact=True)
            if p!='T2019' or h==22:
                np.testing.assert_array_equal(d.P,ref.f)
            rel=(d.estimate-ref.f)/d.P
            maxdiff=max(maxdiff,rel.abs().max())
            np.testing.assert_allclose(rel,0,rtol=0,atol=1e-14)
            subsets={p:d}
            if p=='full':
                subsets['full_bez2022']=d.loc[d.date.dt.year!=2022].copy()
            for k,sub in subsets.items():
                value=score(sub,'estimate')
                np.testing.assert_allclose(value,rez.loc[k,h].m17,rtol=0,atol=5e-14)
                a,b=dm(sub,'estimate',h)
                np.testing.assert_allclose([a,b],sig.loc[(k,h),['p2','p2_hln']].to_numpy(float),rtol=1e-9,atol=1e-25)
                print(k,h,value,a,flush=True)
                ps[k,h]=a
    for family,key in [('full','p2_holm3'),('all','p2_holm9')]:
        selection={k:p for k,p in ps.items() if k[0]=='full'} if family=='full' else {k:p for k,p in ps.items() if k[0]!='po_03_02_2026'}
        for k,p in holm(selection):
            np.testing.assert_allclose(p,sig.loc[k,key],atol=1e-25,rtol=1e-9)
    print('max relative forecast delta',maxdiff)
    print('24 validation scores, parameters, 12 test scores and p')
if __name__=='__main__':
    frozen=validate_phase()
    evaluation_phase(frozen)
