"""Independent daily DVCA-message classes and hierarchical three-slope response."""
from pathlib import Path
from functools import lru_cache
import importlib.util
import hashlib
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('checked165',Path(__file__).with_name('krugi165_167.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev=old.prev;lead=old.lead;ROOT=old.ROOT;DATA=old.DATA;inputs=old.inputs
RULES={n:('P5','P22','P63') for n in (168,169,170)}
ENDS=old.old.ENDS


def prepare(raw,end=None):
    p=raw.rename(columns={'news_id':'id','ca_reference':'ref','publication_at_msk':'published','known_from_date_conservative':'known','record_date':'record','is_ca_cancelled_by_this_notice':'cancel'}).copy()
    for col in ('published','known','record'):p[col]=pd.to_datetime(p[col],errors='raise')
    assert p.known.eq(p.published.dt.normalize()+pd.Timedelta(days=1)).all()
    if end is not None:p=p.loc[p.known.le(pd.Timestamp(end))].copy()
    assert p.cancel.isin(['True','False']).all() and p.ref.ne('').all()
    p['amount']=pd.to_numeric(p.dps.astype(str).str.replace(',','.',regex=False),errors='raise')
    p['amount']*=np.where(p.ticker.eq('VTBR')&p.published.lt('2024-07-15'),5000.,1.)
    assert (np.isfinite(p.amount)|p.amount.isna()).all()
    same=p.groupby(['isin','ref','published'])[['amount','currency','cancel','record']].nunique(dropna=False)
    assert not same.gt(1).any(axis=None),'Conflicting simultaneous versions'
    p=p.sort_values(['published','id'],kind='stable').drop_duplicates(['isin','ref','known'],keep='last').reset_index(drop=True)
    valid=p.cancel.eq('False')&p.amount.gt(0)&p.currency.eq('RUB')&p.record.notna()
    p['cash']=p.amount.where(valid,0.);kinds=np.zeros(len(p),int)
    for _,rows in p.groupby(['isin','ref'],sort=False).indices.items():
        previous=None
        for i in rows:
            record=p.record.iloc[i];cash=p.cash.iloc[i];cancel=p.cancel.iloc[i]
            if previous is not None:
                rec,csh,cncl=previous;same_record=(record==rec) or (pd.isna(record) and pd.isna(rec))
                kinds[i]=2 if same_record and cash==csh and cancel==cncl else 1
            previous=(record,cash,cancel)
    p['kind']=kinds;p['status']=np.where(p.cancel.eq('True'),0,np.where(p.cash.eq(0),1,2))
    return p


@lru_cache(None)
def feed(period):
    paths=[ROOT/'proverka/region_DVCA_2016_2021.csv']+[ROOT/f'proverka/region_DVCA_{year}_{year}.csv' for year in range(2022,2026)]
    raw=pd.concat([pd.read_csv(path,dtype=str,keep_default_na=False) for path in paths],ignore_index=True)
    year=min(2025,pd.Timestamp(ENDS[period]).year);raw=raw.loc[raw.year.astype(int).le(year)]
    return prepare(raw,ENDS[period])


def features(rows,messages,n):
    result=np.zeros((len(rows),3))
    for ticker,ix in rows.groupby('ticker').indices.items():
        dates=rows.date.to_numpy()[ix]
        for r in messages.loc[messages.ticker.eq(ticker)].itertuples():
            age=(dates-r.known.to_datetime64())/np.timedelta64(1,'D');valid=(age>=0)&(age<22)
            if n==170:
                if r.cancel=='True' or pd.isna(r.record):continue
                valid &= dates<=r.record.to_datetime64()
            category=r.status if n==169 else r.kind
            result[np.asarray(ix)[valid],category]+=2.**(-age[valid]/5)
    return np.minimum(result,1.)


def forecasts(rows,h,n,events,prices):
    prior=lead.status.forecast(rows,h,44,events,prices);p=rows.copy().reset_index(drop=True)
    p['baseline']=.25*p.f_harj+.75*p.B;p['baseline_reference']=prior.H44_W75
    period=rows.period_tag.iloc[0];source=old.old.support(period,h)
    pd.testing.assert_frame_equal(p[['ticker','date','tp','rv']],source[['ticker','date','tp','rv']],check_exact=True)
    cols=['M','D','L','state','w','C','H152_P22'];p[cols]=source[cols].to_numpy()
    x=features(p,feed(period),n);p[['x1','x2','x3']]=x;out={}
    for rule in RULES[n]:
        value=p.copy();value['B'],b=old.regression(source,x,int(rule[1:]))
        value[['b1','b2','b3']]=b;value[f'H{n}_{rule}']=p.H152_P22*np.exp(value.B);out[rule]=value
    return out


def audit(n):
    events,prices=inputs();root=ROOT/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    rez=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    dm=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    err=pd.read_csv(root/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    cover=pd.read_csv(root/'COVERAGE.csv').set_index(['h','period','pravilo'])
    papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    annual=pd.read_csv(root/'PO_GODAM.csv').set_index(['h','period','pravilo','year'])
    pvalues={};checked=0;maximum=0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            raw=prev.source(period,h).assign(period_tag=period);p_all=forecasts(raw,h,n,events,prices)
            for rule in RULES[n]:
                p=p_all[rule];name=f'H{n}_{rule}';saved=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
                for col in (name,'baseline','baseline_reference','M','D','L','state','w','C','H152_P22','x1','x2','x3','B','b1','b2','b3'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                assert cover.loc[(h,period,name),'changed']==saved[name].ne(saved.baseline_reference).sum()
                for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                    key=(h,label,name)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name),rez.loc[key,'m17'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name)-prev.a.old.qlike(g,'baseline_reference'),rez.loc[key,'delta_vs_H44_W75'],rtol=1e-10,atol=1e-14)
                    pvalues[key]=prev.a.old.pvalue(g,name,h)
                    np.testing.assert_allclose(pvalues[key],dm.loc[key,'p2'],rtol=1e-10,atol=1e-14)
                    np.testing.assert_allclose([np.sqrt(np.mean((g[name]-g.rv)**2)),np.mean(abs(g[name]-g.rv))],err.loc[key,['rmse','mae']],rtol=1e-12,atol=1e-14)
                for ticker,g in p.groupby('ticker'):np.testing.assert_allclose(prev.a.old.qlike(g,name),papers.loc[(h,period,name,ticker),'qlike'],rtol=1e-12,atol=1e-14)
                for year,g in p.groupby(p.date.dt.year):np.testing.assert_allclose(prev.a.old.qlike(g,name),annual.loc[(h,period,name,year),'m17'],rtol=1e-12,atol=1e-14)
    for rule in RULES[n]:
        name=f'H{n}_{rule}'
        for periods,col in [(['full'],'p2_holm3'),(['extended'],'p2_holm3'),(['full','T2019','full_bez2022'],'p2_holm9')]:
            keys=[(h,p,name) for p in periods for h in (1,5,22)]
            np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in keys]),[dm.loc[k,col] for k in keys],rtol=1e-10,atol=1e-14)
    lead.audit_registry(n)
    print(n,checked,'forecast/input/addition comparisons; maximum',maximum,'QLIKE/DM/Holm/metrics/coverage: PASS')


if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or [168,169,170]:audit(n)
    records=[]
    for period in ENDS:
        f=feed(period);cols=['id','isin','ref','published','known','record','cash','cancel','kind','status']
        records.append(dict(period=period,n=len(f),first=str(f.known.min()),last=str(f.known.max()),sha256_normalized=hashlib.sha256(f[cols].to_csv(index=False).encode()).hexdigest()))
    pd.DataFrame(records).to_csv(ROOT/'proverka/EVENT168_INPUT_AUDIT.csv',index=False)
