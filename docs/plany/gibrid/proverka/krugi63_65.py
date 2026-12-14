"""Independent explicit publication matching and past-calendar dividend layer."""
from pathlib import Path
import importlib.util
import hashlib
import re
import numpy as np
import pandas as pd
spec=importlib.util.spec_from_file_location('calendar_audit',Path(__file__).with_name('krugi51_53.py'))
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
prev=old.prev;lead=old.lead;ROOT=old.ROOT
RULES={63:('GROSS','NET','LOG'),64:('BUS','RHYTHM','HOLIDAY'),65:('N20','N63','N252')}
calendar=old.calendar


def inputs():
    events,prices=old.inputs();parts=[];manifest=[]
    cols=['ticker','sobr_podtv','sobr_publ_data','sobr_publ_vremya','sobr_dps','sobr_reestr','sobr_ist1','sobr_ist2']
    for folder in ('div_k16','div_k16_dop','div_k17','div_k18','div_k19','div_k19_dop'):
        for path in sorted((ROOT/'fakty'/folder).glob('PAKET_*.csv')):
            raw=pd.read_csv(path,usecols=cols,dtype=str).fillna('')
            digest=hashlib.sha256(pd.util.hash_pandas_object(raw,index=False).to_numpy().tobytes()).hexdigest()
            manifest.append(dict(source=str(path.resolve()),allowed_columns=','.join(cols),sha256_normalized=digest))
            for i,r in raw.iterrows():
                pub=pd.to_datetime(r.sobr_publ_data,errors='coerce');record=pd.to_datetime(r.sobr_reestr,errors='coerce')
                amount=pd.to_numeric(r.sobr_dps.replace(',','.'),errors='coerce')
                if pd.to_numeric(r.sobr_podtv,errors='coerce')!=1 or pd.isna(pub) or pd.isna(record) or not amount>0 or not(r.sobr_ist1 or r.sobr_ist2):continue
                if r.ticker=='TATN' and record==pd.Timestamp('2023-01-10'):continue
                time=r.sobr_publ_vremya if r.ticker!='LKOH' else ''
                if not re.fullmatch(r'\d{1,2}:\d{2}',time):time=''
                if time:
                    hour,minute=map(int,time.split(':'));assert 0<=hour<24 and 0<=minute<60
                known=pub if time and hour*60+minute<=1080 else pub+pd.Timedelta(days=1)
                adjusted=amount*(5000 if r.ticker=='VTBR' and record<pd.Timestamp('2024-07-12') else 1)
                parts.append(dict(ticker=r.ticker,record=record,amount_adjusted=adjusted,known=known,publication=pub,source=str(path.resolve()),row=i+2,url1=r.sobr_ist1,url2=r.sobr_ist2))
    assert len(manifest)==16
    facts=pd.DataFrame(parts).sort_values(['known','source','row'],kind='stable').drop_duplicates(['ticker','record','amount_adjusted'],keep='last')
    events['agm_known']=pd.NaT;links=[]
    for i,r in events.iterrows():
        matches=facts.loc[facts.ticker.eq(r.ticker)&facts.record.eq(r.record)&facts.amount_adjusted.sub(r.dps).abs().le(abs(r.dps)*.001)]
        if len(matches):
            v=matches.sort_values('known',kind='stable').iloc[-1];events.loc[i,'agm_known']=v.known
            links.append(dict(ticker=r.ticker,record=r.record,rec_dps=r.dps,publication=v.publication,known=v.known,source=v.source,row=v.row,url1=v.url1,url2=v.url2))
    assert len(events)==80 and events.status.ne('утверждена').sum()==11
    expected=pd.read_csv(ROOT/'krug_63/AGM_LINKS.csv',parse_dates=['record','publication','known']).fillna('')
    pd.testing.assert_frame_equal(pd.DataFrame(links).fillna(''),expected,check_dtype=False)
    pd.testing.assert_frame_equal(pd.DataFrame(manifest),pd.read_csv(ROOT/'krug_63/AGM_SOURCE_MANIFEST.csv'),check_dtype=False)
    assert len(facts)==84 and len(links)==60
    return events,prices


def projected(rows,h,record,mode,observed,qpre=None):
    days=rows.date.to_numpy(dtype='datetime64[D]')
    holiday=np.busdaycalendar(holidays=np.array([f'{y}-{m:02d}-{d:02d}' for y in range(rows.date.dt.year.min()-1,max(rows.date.dt.year.max(),record.year)+2) for m,d in [(1,x) for x in range(1,9)]+[(5,1),(5,9)]],dtype='datetime64[D]')) if mode=='HOLIDAY' else np.busdaycalendar()
    q=np.busday_offset(days,np.where(np.is_busday(days,busdaycal=holiday),h,h-1),roll='forward',busdaycal=holiday)
    if mode=='RHYTHM':q=old.schedule(rows.date,h,2,observed)[0].to_numpy(dtype='datetime64[D]') if qpre is None else qpre
    anchor=np.busday_offset(np.datetime64(record.date()),0,roll='backward',busdaycal=holiday)
    e=np.busday_offset(anchor,np.where(days<np.datetime64('2023-07-31'),-1,0),busdaycal=holiday)
    return q,e


def delays(dates,N,observed):
    observed=pd.DatetimeIndex(sorted(observed));cache={};out=[]
    for date in dates:
        if date not in cache:
            past=observed[observed<date];counts=np.zeros(8);counts[0]=8
            if len(past):
                anchors=pd.bdate_range(observed.min(),past.max())
                # Each anchor enters only once its next session has been observed.
                next_session=observed.searchsorted(anchors)
                completed=observed[next_session]<date
                values=np.minimum(7,(observed[next_session[completed]]-anchors[completed]).days)[-N:]
                counts+=np.bincount(values,minlength=8)
            cache[date]=counts/counts.sum()
        out.append(cache[date])
    return np.asarray(out)


def forecast(rows,h,n,events,prices,history=None):
    p=lead.status.forecast(rows,h,44,events,prices);p['baseline_reference']=p.H44_W75
    p['baseline']=.25*p.f_harj+.75*p.B
    observed=calendar(rows.period_tag.iloc[0]) if history is None else history
    masses={rule:delays(p.date,int(rule[1:]),observed) for rule in RULES[n]} if n==65 else {}
    for rule in RULES[n]:
        qpre=old.schedule(p.date,h,2,observed)[0].to_numpy(dtype='datetime64[D]') if n==64 and rule=='RHYTHM' else None
        add=np.zeros(len(p))
        for ev in events.itertuples():
            active=(p.ticker.eq(ev.ticker)&p.date.ge(ev.known)&(p.date.lt(ev.stop)|(ev.status=='утверждена'))).to_numpy()
            if not active.any():continue
            y=np.zeros(len(p));y[active]=ev.dps/p.price.to_numpy()[active];assert ((y>=0)&(y<1)).all()
            approved=p.date.ge(ev.agm_known).to_numpy() if pd.notna(ev.agm_known) else np.zeros(len(p),bool)
            gross=y*y;final=(.87*y)**2 if n==63 and rule=='NET' else np.log1p(-y)**2 if n==63 and rule=='LOG' else gross
            term=np.where(approved,final,.5*gross)
            q,e=projected(p,h,ev.record,rule if n==64 else 'BUS',observed,qpre)
            for delay in range(8 if n==65 else 1):
                hit=active&(q==e+np.timedelta64(delay,'D'))
                add[hit]+=(term*masses[rule][:,delay] if n==65 else term)[hit]
        p['add_'+rule]=add;p[f'H{n}_{rule}']=p.baseline+add
        p[f'H{n}_{rule}_k']=p.baseline+pd.Series(add).groupby(p.ticker).shift(250).fillna(0).to_numpy()
    return p


def audit(n):
    events,prices=inputs();root=ROOT/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    manifest=pd.read_csv(root/'MANIFEST.csv')
    for i,frame in enumerate([events,prices.sort_values(['ticker','date'])]):
        assert hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()==manifest.sha256.iloc[i]
    rez=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    dm=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    err=pd.read_csv(root/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    cover=pd.read_csv(root/'COVERAGE.csv').set_index(['h','period','pravilo'])
    papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    annual=pd.read_csv(root/'PO_GODAM.csv').set_index(['h','period','pravilo','year'])
    pvalues={};checked=0;maximum=0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            raw=prev.source(period,h).assign(period_tag=period);p=forecast(raw,h,n,events,prices)
            for rule in RULES[n]:
                name=f'H{n}_{rule}';saved=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
                for col in (name,name+'_k','baseline','baseline_reference','price',f'add_{rule}'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                np.testing.assert_array_equal(p.price_date,saved.price_date)
                np.testing.assert_array_equal(p.projected_date,saved.projected_date)
                assert cover.loc[(h,period,name),'events']==80
                assert cover.loc[(h,period,name),'changed']==p[f'add_{rule}'].gt(0).sum()
                for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                    key=(h,label,name)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name),rez.loc[key,'m17'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name)-prev.a.old.qlike(g,'baseline'),rez.loc[key,'delta'],rtol=1e-10,atol=1e-14)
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
    for n in list(map(int,sys.argv[1:])) or [63,64,65]:audit(n)


def controls(n):
    root=ROOT/f'krug_{n}'/'control';scores=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    dm=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo']);pvalues={}
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            for rule in RULES[n]:
                name=f'H{n}_{rule}';p=pd.read_parquet(Path('data/regen/gl3v_gibrid')/f'krug_{n}'/f'{name}_{period}_h{h}.parquet')
                shifted=p[f'add_{rule}'].groupby(p.ticker).shift(250).fillna(0)
                np.testing.assert_array_equal(p[name+'_k'],p.baseline+shifted)
                for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                    key=(h,label,name+'_k');value=prev.a.old.qlike(g,name+'_k')
                    np.testing.assert_allclose(value,scores.loc[key,'m17'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(value-prev.a.old.qlike(g,'baseline_reference'),scores.loc[key,'delta_vs_H44_W75'],rtol=1e-10,atol=1e-14)
                    pvalues[key]=prev.a.old.pvalue(g,name+'_k',h)
                    np.testing.assert_allclose(pvalues[key],dm.loc[key,'p2'],rtol=1e-10,atol=1e-14)
    for rule in RULES[n]:
        name=f'H{n}_{rule}_k'
        for periods,col in [(['full'],'p2_holm3'),(['extended'],'p2_holm3'),(['full','T2019','full_bez2022'],'p2_holm9')]:
            keys=[(h,p,name) for p in periods for h in (1,5,22)]
            np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in keys]),[dm.loc[k,col] for k in keys],rtol=1e-10,atol=1e-14)
    pop=pd.read_csv(root/f'POPYTKI_k{n}control.csv');opened=pd.read_csv(root/f'OTKRYTIYA_k{n}control.csv')
    assert len(pop)==36 and len(opened)==18
    np.testing.assert_allclose(pop.m17,scores.reset_index().m17,rtol=1e-12,atol=1e-14)
    print(n,'controls:36 metrics,18 openings,QLIKE/DM/Holm/shift250 PASS')
