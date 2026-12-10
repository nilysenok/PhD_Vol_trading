from pathlib import Path
import math
import pandas as pd
import numpy as np
from scipy.stats import t
import argparse
import csv
import hashlib
import json
from decimal import Decimal
from xml.etree import ElementTree

root=Path('data/regen/gl3v_gibrid')
tab=Path('docs/plany/gibrid/krug_26')
timetable=Path('../PhD_Vol_trading_gl3v/data/iss_check/bars_10m')
keys=['ticker','date']
hs=(1,5,22)
layers=['G26_vr','G26_vo','G26_gr']
variants=['G22',*layers,*[v+'_k' for v in layers],'G26']
old='pul2026_2017_2025'
end=pd.Timestamp('2026-02-03')
extended='po_03_02_2026'
all_year='full_bez2022'
ref_rez=pd.read_csv(tab/'REZ.csv').set_index(['period','h','pravilo'])
ref_dm=pd.read_csv(tab/'ZNACH.csv').set_index(['period','h','pravilo'])
ref_accept=pd.read_csv(tab/'SLOI.csv',dtype={'active':str,'bad_full':str,'bad_test':str,'bad_control':str}).fillna('').set_index('layer')
def prog(n,v,p,h,cols=None):
    df=pd.read_parquet(root/f'krug_{n}'/f'{v}_{p}_h{h}.parquet',columns=cols,filters=[('date','<=',end),('tp','<=',end)])
    assert not df.duplicated(keys).any()
    return df
def state(p,h):
    file=root/'panel_r7'/f'PANEL_R7_{p}_h{h}.parquet'
    return pd.read_parquet(file,columns=keys+['s_rang252','s_skachok','f_harj'],filters=[('date','<=',end)])

parser=argparse.ArgumentParser(description='Independent K29 verification')
parser.add_argument('--originals-dir',type=Path,help='directory with phd_gibrid_{usd,eur,vix} originals; omit to use hash-checked normalized series')
arguments=parser.parse_args()
manifest=json.loads((tab/'SOURCES.json').read_text())
raw_sources={}
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
for name, meta in manifest.items():
    normalized_path=tab/meta['normalized_file']
    assert sha(normalized_path)==meta['normalized_sha256']
    expected=pd.read_csv(normalized_path,parse_dates=['date']).set_index('date').value
    assert len(expected)==meta['observations'] and str(expected.index[0].date())==meta['first'] and str(expected.index[-1].date())==meta['last']
    assert expected.index.max()<=end and expected.index.min()>=pd.Timestamp('2014-01-01')
    if arguments.originals_dir is None:
        raw_sources[name]=expected
        continue
    source_name=arguments.originals_dir/f"phd_gibrid_{name}.{('csv' if name=='vix' else 'xml')}"
    assert sha(source_name)==meta['source_sha256']
    normalized_path=tab/meta['normalized_file']
    assert sha(normalized_path)==meta['normalized_sha256']
    if name=='vix':
        with source_name.open() as file:
            records=list(csv.DictReader(file))
        data={pd.Timestamp(r['observation_date']): float(r['VIXCLS']) for r in records if r['VIXCLS'] not in ('.','')}
    else:
        xml=ElementTree.fromstring(source_name.read_bytes())
        assert xml.attrib=={'ID':meta['source_id'],'DateRange1':'01.01.2014','DateRange2':'03.02.2026','name':'Foreign Currency Market Dynamic'}
        data={pd.to_datetime(r.get('Date'),format='%d.%m.%Y'):float(Decimal(r.findtext('Value').replace(',','.'))/Decimal(r.findtext('Nominal'))) for r in xml}
    expected=pd.read_csv(normalized_path,parse_dates=['date']).set_index('date').value
    actual=pd.Series(data).sort_index()
    np.testing.assert_array_equal(expected.index,actual.index)
    np.testing.assert_allclose(expected,actual,atol=1e-14)
    assert len(actual)==meta['observations'] and str(actual.index[0].date())==meta['first'] and str(actual.index[-1].date())==meta['last']
    assert actual.index.max()<=end and actual.index.min()>=pd.Timestamp('2014-01-01')
    raw_sources[name]=actual
print('normalized hashes verified; original FX unit and VIX checks' if arguments.originals_dir else 'normalized hashes verified; originals were not supplied',flush=True)
common=raw_sources['usd'].index.intersection(raw_sources['eur'].index)
moves={}
rms={}
for currency in ('usd','eur'):
    s=raw_sources[currency]
    a=np.log(s.to_numpy())
    moves[currency]=pd.Series(a[5:]-a[:-5],index=s.index[5:])
    rms[currency]=pd.Series([np.sqrt(np.mean(np.diff(a[j-5:j+1])**2)) for j in range(5,len(a))],index=s.index[5:])
series={'G26_vr':(rms['usd'].loc[common[5:]]+rms['eur'].loc[common[5:]])/2,
        'G26_vo':(moves['usd'].loc[common[5:]]+moves['eur'].loc[common[5:]])/2,
        'G26_gr':raw_sources['vix']}
labels={}
for name, source in series.items():
    x=source.to_numpy()
    labels[name]=np.array([-1]*252+[int(x[i]>np.quantile(x[i-252:i],.9) and (name!='G26_vo' or x[i]>0)) for i in range(252,len(x))])
def attach(df):
    df=df.sort_values(keys).reset_index(drop=True).copy()
    dates=df.date.to_numpy()
    day=np.timedelta64(1,'D')
    for name in layers:
        obs=series[name].index.to_numpy()
        best=np.maximum(0,np.searchsorted(obs,dates-2*day,side='right')-1)
        available=(obs[best]<=dates-2*day)&(obs[best]>=dates-10*day)
        df[name]=np.where(available,labels[name][best],-1)
    return df
def calculate(raw,features,counts):
    state=attach(features)
    df=raw.merge(state[keys+['f_harj',*layers]],on=keys,validate='one_to_one').sort_values(keys,ignore_index=True)
    for v in layers:
        df[v+'_k']=df.groupby('ticker')[v].transform(lambda ts:ts.shift(250,fill_value=-1))
    dates=df.date.to_numpy()
    realized=df.tp.to_numpy()
    valid=np.isfinite(df.rv.to_numpy())&(df.rv.to_numpy()>0)
    all_maturities=np.unique(realized[~np.isnat(realized)])
    valid_maturities=np.unique(realized[~np.isnat(realized)&valid])
    if not np.array_equal(all_maturities,valid_maturities):
        print('Some distinct tp dates lacked valid rv:',len(all_maturities)-len(valid_maturities))
    turnover=np.minimum(20,df.rv.to_numpy()/df.f.to_numpy())
    df['G22']=df.f
    df['G26']=df.f
    for v in [*layers,*[v+'_k' for v in layers]]:
        label=df[v].to_numpy()
        factors=np.ones(len(df))
        supports=[]
        for dt in np.unique(dates):
            last=all_maturities[all_maturities<dt][-252:]
            if not last.size:
                continue
            hist=(realized>=last[0])&(realized<dt)&valid
            now=(dates==dt)
            for cell in np.unique(label[now]):
                if cell<0: continue
                sample=turnover[hist&(label==cell)]
                supports.append(sample.size)
                if sample.size>=170:
                    factors[now&(label==cell)]=np.clip((sample.sum()+170)/(sample.size+170),0.8,1.5)
        if v in ('G26_gr','G26_gr_k'):
            counts[v]=dict(eligible=int((label>=0).sum()),max_mature=max(supports,default=0))
        df[v]=df.f*factors
    return df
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
scores={}; active={}; p_all={}; maxmult=0.; entries=0
for h in hs:
    for per in ('full','T2019',extended):
        periods=(old,'Y2026') if per==extended else (per,)
        raws=[prog(22,'G22',p,h,keys+['tp','rv','f']) for p in periods]
        feats=[state('full' if p==old else p,h) for p in periods]
        counts={}
        d=calculate(pd.concat(raws,ignore_index=True),pd.concat(feats,ignore_index=True),counts)
        print(h,per,counts,flush=True)
        for v in variants:
            saved=prog(26,v,per,h)
            pd.testing.assert_frame_equal(d[keys+['tp','rv']].reset_index(drop=True),saved[keys+['tp','rv']],check_exact=True)
            md=(d[v].to_numpy()-saved.f.to_numpy())/d.G22.to_numpy()
            maxmult=max(maxmult,abs(md).max())
            np.testing.assert_allclose(md,0.,atol=8e-14,rtol=0.,err_msg=f'{h} {per} {v}')
            entries+=len(md)
            if per=='full':
                active[h,v]=np.max(abs(d[v]/d.G22-1))>1e-12
            subsets={per:d}
            if per=='full':
                subsets[all_year]=d[d.date.dt.year!=2022].copy()
            for k,sub in subsets.items():
                s=score(sub,v)
                np.testing.assert_allclose(s,ref_rez.loc[(k,h,v),'m17'],atol=5e-14,rtol=0)
                scores[(k,h,v)]=s
                p=dm(sub,v,h)
                np.testing.assert_allclose(p,ref_dm.loc[(k,h,v),['p2','p2_hln']].to_numpy(float),atol=1e-25,rtol=1e-9)
                p_all[(k,h,v)]=p[0]
for v in variants:
    selected={k:p for k,p in p_all.items() if k[2]==v}
    for k, p in holm({k:p for k,p in selected.items() if k[0]=='full'}):
        np.testing.assert_allclose(p,ref_dm.loc[k,'p2_holm3'],atol=1e-25,rtol=1e-9)
    for k,p in holm({k:p for k,p in selected.items() if k[0]!=extended}):
        np.testing.assert_allclose(p,ref_dm.loc[k,'p2_holm9'],atol=1e-25,rtol=1e-9)
for v in layers:
    hs_active=[h for h in hs if active[h,v]]
    f=[h for h in hs_active if scores['full',h,v]>=scores['full',h,'G22']]
    y=[h for h in hs_active if scores['T2019',h,v]>scores['T2019',h,'G22']+1e-12]
    c=[h for h in hs_active if scores['full',h,v+'_k']<scores['full',h,'G22']]
    assert (not hs_active or bool(f or y or c))== (not ref_accept.loc[v,'accepted'])
    for key,value in zip(('active','bad_full','bad_test','bad_control'),(hs_active,f,y,c)):
        assert ref_accept.loc[v,key]==' '.join(map(str,value))
    print(v,hs_active,f,y,c)
    print([round(scores[per,h,v]-scores[per,h,'G22'],9) for per in ['full','T2019'] for h in hs])
print('max coefficient difference',maxmult,'rows × variants, with overlapping slices=',entries)
print('QLIKE',len(scores),'p incl Holm',len(p_all))
