"""Independent source-h calibration and direct log-mixture over start times."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
from scipy.special import logsumexp
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid.screen591 import source

BASE=Path(__file__).resolve().parents[1]


def direct_capital(values):
    n=len(values);lam=np.arange(9)/8
    factors=(1-lam[None,:])+np.asarray(values)[:,None]*lam[None,:]
    logs=np.full_like(factors,-np.inf);positive=factors>0;logs[positive]=np.log(factors[positive])
    suffix=np.cumsum(logs[::-1],axis=0)[::-1]
    k=np.arange(1,n+1,dtype=float)
    logweights=-np.log(k)-np.log(k+1)
    state=logsumexp(suffix+logweights[:,None],axis=0)
    aggregate=float(np.logaddexp(logsumexp(state)-np.log(9),-np.log(n+1)))
    return state,aggregate


def main():
    assert json.loads(Path(__file__).with_name('support_validation.json').read_text())['passed']
    cohorts=pd.read_csv(BASE/'early_834/cohorts.csv',keep_default_na=False)
    members=pd.read_csv(BASE/'early_834/members.csv',keep_default_na=False)
    lookup={};parents={};names={}
    for tag,yr in [('full',2016),('T2019',2018)]:
        frame=source(f'{yr}-12-31')
        lookup[tag]={(str(np.datetime64(d,'D')),str(name)):float(rv) for d,name,rv in frame[['date','ticker','rv']].itertuples(index=False,name=None)}
        for path in (BASE/'early_828').glob(f'evaluate_{tag}_*.npz'):
            block,h=path.stem[len(f'evaluate_{tag}_'):].split('_');h=int(h)
            with np.load(path) as a:
                names[tag]=a['names']
                for d,f in zip(a['s'],a['L_J']):parents[tag,str(d),h]=f.copy()
    all_stats=[];all_capital=[];all_summary=[];threshold=np.log(1800.)
    for (tag,start,h),table in cohorts.groupby(['branch','start','h'],sort=True):
        values=[];process=[]
        for row in table.sort_values('attempt').itertuples():
            record=dict(branch=tag,start=start,h=h,attempt=row.attempt,origin=row.origin,receipt=row.receipt,available_from=row.available_from,status=row.status)
            if row.status=='VALID':
                own=members[(members.branch==tag)&(members.start==start)&(members.h==h)&(members.attempt==row.attempt)].sort_values('index')
                assert len(own)==row.names
                ratios=[]
                f=parents[tag,row.origin,h]
                for person in own.itertuples():
                    assert str(names[tag][person.index])==person.ticker
                    ratios.append(lookup[tag][person.target,person.ticker]/f[person.index])
                value=float(np.mean(ratios));values.append(value)
                state,loge=direct_capital(values)
                record.update(m=value,checked=1,log_e=loge,alarm=int(loge>=threshold))
                for k,lam in enumerate(np.arange(9)/8):all_capital.append(dict(branch=tag,start=start,h=h,attempt=row.attempt,lambda_=float(lam),log_s=float(state[k])))
            else:record.update(m='',checked=0,log_e=-np.inf if row.status=='KILLED_RAW' else '',alarm=0)
            process.append(record);all_stats.append(record)
        valid=[r for r in process if r['checked']];alarms=[r for r in valid if r['alarm']]
        first=alarms[0] if alarms else None;persistence='NO_ALARM';mean='';positive=''
        if first:
            following=[r for r in process if r['attempt']>first['attempt']][:3]
            if len(following)==3 and all(r['checked'] for r in following):
                persistence='THREE_SETTLED';mean=float(np.mean([r['m'] for r in following]));positive=sum(r['m']>1 for r in following)
            else:persistence='INSUFFICIENT_OR_CENSORED'
        all_summary.append(dict(branch=tag,start=start,h=h,valid=len(valid),terminal=process[-1]['status'],max_log_e=max([0.,*[r['log_e'] for r in valid]]),first_alarm_receipt=first['receipt'] if first else '',first_alarm_available_from=first['available_from'] if first else '',persistence=persistence,next3_mean=mean,next3_positive=positive))
    results={}
    for name,rows in [('statistics',all_stats),('capital',all_capital),('alarms',all_summary)]:
        own=pd.DataFrame(rows);reference=pd.read_csv(BASE/f'early_834/{name}.csv',keep_default_na=False)
        for field in ('m','log_e','log_s','max_log_e','next3_mean','next3_positive'):
            if field in own:
                own[field]=pd.to_numeric(own[field],errors='coerce');reference[field]=pd.to_numeric(reference[field],errors='coerce')
        pd.testing.assert_frame_equal(own[reference.columns],reference,atol=1e-11,rtol=1e-11,check_dtype=False)
        results[name]=len(own)
    results.update(source_horizon_passed=True,passed=True)
    Path(__file__).with_name('statistics_validation.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
