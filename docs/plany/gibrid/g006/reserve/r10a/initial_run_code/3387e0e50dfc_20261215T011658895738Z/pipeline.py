"""R10A pipeline. Real data gate lives in run.py and inputs.load."""
from pathlib import Path
from datetime import datetime,timezone
import csv,hashlib,json,math,subprocess,traceback
import numpy as np
import pandas as pd
import inputs
import model as m
import metrics


def blocks(year):
    return [(str(p),p.start_time,p.end_time.normalize()) for p in pd.period_range('2015Q1',f'{year-1}Q4',freq='Q')]+[(str(year),pd.Timestamp(year,1,1),pd.Timestamp(year,12,31))]


def clean(value):
    if isinstance(value,dict):return {k:clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(v) for v in value]
    if isinstance(value,(pd.Timestamp,datetime)):return value.isoformat()
    if isinstance(value,(np.integer,)):return int(value)
    if isinstance(value,(np.floating,float)):return float(value) if math.isfinite(value) else None
    if isinstance(value,(np.bool_,)):return bool(value)
    if value is pd.NaT:return None
    return value


def key(branch,block,h,kind,rule,ticker='',month=''):
    return dict(branch=branch,block=block,h=h,kind=kind,rule=rule,ticker=ticker,month=month)


def roster():
    records=[]
    for branch in (2016,2018):
        for block,start,end in blocks(branch):
            for h in m.H:
                for rule in m.RULES:records.append(dict(**key(branch,block,h,'loss',rule),attempts=1))
                for a,b in m.CONTRASTS:records.append(dict(**key(branch,block,h,'contrast',a+'-'+b),attempts=0))
                if block==str(branch):
                    for a,b in m.CONTRASTS:
                        for name in m.TICKERS:records.append(dict(**key(branch,block,h,'ticker',a+'-'+b,name),attempts=0))
                    for a,b in (('C','B'),('C','V')):
                        for month in range(1,13):records.append(dict(**key(branch,block,h,'month',a+'-'+b,month=f'{branch}-{month:02}'),attempts=0))
    assert len(records)==1200 and sum(x['attempts'] for x in records)==432
    return pd.DataFrame(records)


def cell_mask(frame,cell):
    if not cell:return np.ones(len(frame),bool)
    mask=frame.M.eq(cell[0]).to_numpy()
    if len(cell)>1:mask &= frame.Z.eq(cell[1]).to_numpy()
    if len(cell)>2:mask &= frame.support.eq(1).to_numpy()&frame[cell[2]].eq(cell[3]).to_numpy()
    return mask


def tables_for_block(branch,block,start,end,h,histories):
    forecasts=[];params=[];support=[]
    for name in m.TICKERS:
        hist=histories[name];model,n=m.training(hist,start,h)
        q=m.query(hist,hist.dates[(hist.dates>=start)&(hist.dates<=end)],h);f=m.predict(q,model);f=m.attach_labels(hist,f,h,start,end)
        for col,val in [('branch',branch),('block',block)]:f[col]=val
        forecasts.append(f)
        train=m.training_data(hist,start,h);all_train=m.training_data(hist,start,h,False)
        for cell,values in model.items():
            prefix=dict(branch=branch,block=block,h=h,ticker=name,cell=str(cell))
            params.append(dict(**prefix,n=values['n'],idx=m.EXPERTS[values['index']],**{f's{k}':values['s'][j] for j,k in enumerate(m.EXPERTS)},**{f'q{k}':values['q'][j] for j,k in enumerate(m.EXPERTS)},queries=len(f),labeled=int(f.tp.notna().sum())))
            own=train.loc[cell_mask(train,cell)];original=all_train.loc[cell_mask(all_train,cell)]
            support.append(dict(**prefix,n_dates=own.tp.nunique(),active=values['n']>=22,n_zero=int(own.Y.eq(0).sum()),n_break=int((original.tp.eq(m.BAD)&(name=='IRAO')).sum()),first_target=own.tp.min(),last_target=own.tp.max()))
    return pd.concat(forecasts,ignore_index=True),params,support


def first_rows(end,histories):
    records=[]
    for name,hist in histories.items():
        q=m.query(hist,hist.dates,1)
        def first(mask):return q.loc[mask,'t'].iloc[0] if mask.any() else pd.NaT
        valid=hist.measured.M.eq(0);first_d=hist.dates[np.flatnonzero(valid)[0]] if valid.any() else pd.NaT
        records.append(dict(end=end,ticker=name,d=first_d,R=first(q.R.notna()),support=first(q.support.eq(1)),**{f'E{k}':first(q[f'E{k}_back'].eq(0)) for k in m.EXPERTS}))
    return records


def ledger_for_block(frame,branch,block,h):
    out=[];w,positive=metrics.weights(frame)
    for rule in m.RULES:
        values=metrics.risk(frame,rule,w)
        out.append(dict(**key(branch,block,h,'loss',rule),**values,changed=0,idx=0,attempts=1,full_openings=0,test2019_openings=0,source_loss_keys='',precision=64,sign_m17=0,sign_within=0))
    for a,b in m.CONTRASTS:
        contrast=a+'-'+b;source=json.dumps([f'{branch}/{block}/{h}/{b}',f'{branch}/{block}/{h}/{a}'])
        out.append(dict(**key(branch,block,h,'contrast',contrast),**metrics.contrast(frame,a,b,w),attempts=0,full_openings=0,test2019_openings=0,source_loss_keys=source))
        if block==str(branch):
            for name in m.TICKERS:out.append(dict(**key(branch,block,h,'ticker',contrast,name),**metrics.contrast(frame,a,b,w,frame.ticker.eq(name).to_numpy()),attempts=0,full_openings=0,test2019_openings=0,source_loss_keys=source))
            if a=='C':
                for month in range(1,13):
                    mask=frame.t.dt.month.eq(month).to_numpy()
                    out.append(dict(**key(branch,block,h,'month',contrast,month=f'{branch}-{month:02}'),**metrics.contrast(frame,a,b,w,mask),attempts=0,full_openings=0,test2019_openings=0,source_loss_keys=source))
    return out


def decide(ledger):
    decisions=[]
    for h in m.H:
        for hyp,required in [('A',['A-P0']),('B',['B-A']),('C',['C-B','C-V'])]:
            for branch in (2016,2018):
                q=ledger.loc[ledger.h.eq(h)&ledger.branch.eq(branch)&ledger.rule.isin(required)];outer=q[q.block.eq(str(branch))]
                overall=outer[outer.kind.eq('contrast')]
                lower=bool(len(overall)==len(required) and overall.sign_m17.gt(0).all());within=bool(len(overall)==len(required) and overall.sign_within.gt(0).all())
                quarters=q[q.kind.eq('contrast')&~q.block.eq(str(branch))];wins=int(quarters.groupby('block').sign_m17.apply(lambda x:len(x)==len(required) and x.gt(0).all()).sum())
                names=0
                for name in m.TICKERS:
                    own=outer[outer.kind.eq('ticker')&outer.ticker.eq(name)]
                    names+=int(len(own)==len(required) and own.sign_m17.gt(0).all() and own.changed.gt(0).all())
                accept=lower and within and names>=9 and wins>=(3 if branch==2016 else 9)
                decisions.append(dict(h=h,hyp=hyp,branch=branch,names=names,wins=wins,lower=lower,within=within,accept=accept))
    d=pd.DataFrame(decisions);hyp=d.groupby(['h','hyp']).accept.all().reset_index()
    return d,hyp


def write_csv(table,path):
    assert not path.exists();table.to_csv(path,index=False,mode='x')


def execute(small,large):
    # Complete all36 input checks before calculating a feature, score, or model.
    data={};input_rows=[];card_sha=None
    for end in inputs.ENDS:
        raw,bars,sha,card_sha=inputs.load(end,approved=True);data[end]=(raw,bars);input_rows.append(sha)
    raw16,b16=data[inputs.ENDS[0]];raw18,b18=data[inputs.ENDS[1]]
    pd.testing.assert_frame_equal(raw16,raw18.loc[raw18.date.le('2016-12-31')].reset_index(drop=True))
    for name in m.TICKERS:
        a=b16[name].sort_values('timestamp').reset_index(drop=True);b=b18[name].loc[b18[name].timestamp.lt('2017-01-01')].sort_values('timestamp').reset_index(drop=True);pd.testing.assert_frame_equal(a,b)
    write_csv(pd.concat(input_rows,ignore_index=True),small/'input_SHA.csv')
    catalog=roster();write_csv(catalog,small/'ROSTER.csv')
    all_forecast=[];param_rows=[];support_rows=[];first=[];measure_rows=[];history_rows=[];ledger_rows=[]
    with (small/'EVENTS.jsonl').open('x') as events:
        for end,(raw,bars) in data.items():
            branch=int(end[:4]);daily={name:m.daily_energy(table) for name,table in bars.items()};hist={name:m.history(name,raw,daily[name]) for name in m.TICKERS}
            first.extend(first_rows(end,hist))
            for name,history in hist.items():
                measured=history.measured.copy();measured['date']=history.dates;measured['ticker']=name;measured['end']=end;measure_rows.append(measured.reset_index(drop=True))
                for h in m.H:
                    old=m.query(history,history.dates,h);old=m.attach_labels(history,old,h,history.dates.min(),history.dates.max());old['end']=end;history_rows.append(old)
            for block,start,stop in blocks(branch):
                for h in m.H:
                    frame,params,sup=tables_for_block(branch,block,start,stop,h,hist)
                    records=ledger_for_block(frame,branch,block,h)
                    for rec in records:events.write(json.dumps(clean(rec),ensure_ascii=False)+'\n')
                    events.flush();all_forecast.append(frame);param_rows.extend(params);support_rows.extend(sup);ledger_rows.extend(records)
                print('DONE',branch,block,flush=True)
    forecast=pd.concat(all_forecast,ignore_index=True);ledger=pd.DataFrame(ledger_rows)
    keys=['branch','block','h','kind','rule','ticker','month']
    assert len(ledger)==1200 and not ledger.duplicated(keys).any() and ledger.attempts.sum()==432 and ledger.full_openings.sum()==ledger.test2019_openings.sum()==0
    pd.testing.assert_frame_equal(ledger[keys].sort_values(keys).reset_index(drop=True),catalog[keys].sort_values(keys).reset_index(drop=True))
    assert not forecast.duplicated(['branch','block','h','ticker','t']).any()
    for name,frame in [('forecast',forecast),('measured',pd.concat(measure_rows,ignore_index=True)),('history',pd.concat(history_rows,ignore_index=True))]:
        path=large/(name+'.parquet');assert not path.exists();subprocess.check_call(['git','check-ignore','--quiet',str(path.relative_to(inputs.PROJECT))],cwd=inputs.PROJECT);frame.to_parquet(path,index=False,compression='zstd')
    write_csv(pd.DataFrame(param_rows),small/'params.csv');write_csv(pd.DataFrame(support_rows),small/'support.csv');write_csv(pd.DataFrame(first),small/'first_available.csv');write_csv(ledger,small/'R10A_EARLY_LEDGER.csv')
    decision,hyp=decide(ledger);write_csv(decision,small/'decision.csv');write_csv(hyp,small/'hypothesis.csv')
    return dict(card_sha256=card_sha,forecast_rows=len(forecast),ledger_rows=len(ledger),attempts=432,full_openings=0,test2019_openings=0)
