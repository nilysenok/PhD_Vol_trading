"""Independent K837 raw-calendar queue; no calibration means or e-values."""
from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[4]))
from models_v2.gl3v.gibrid.screen591 import source

BASE=Path(__file__).resolve().parents[1]


def queue(s,allowed,names,calendars,values,tag,start,h):
    position=int(np.searchsorted(s,np.datetime64(f'{start}-01-01')))
    cohorts=[];members=[]
    while position<len(s):
        eligible=np.flatnonzero(allowed[position])
        if len(eligible)<10:position+=1;continue
        origin=s[position];missing=False;pending=False;target=[];raw=[]
        for j in eligible:
            dates=calendars[j];location=int(np.searchsorted(dates,origin))
            present=location<len(dates) and dates[location]==origin
            missing|=not present;pending|=(location+h>=len(dates))
            if present and location+h<len(dates):
                target.append(dates[location+h]);raw.append(values[j][location+h])
            else:target.append(np.datetime64('NaT'));raw.append(np.nan)
        target=np.array(target,dtype='datetime64[D]');raw=np.array(raw)
        if missing:status='KILLED_RAW';receipt=origin;reason='origin_not_recorded'
        elif pending:status='PENDING';receipt=np.datetime64('NaT');reason='target_after_prefix'
        else:
            receipt=max(target)
            if any(~np.isfinite(raw)|(raw<=0)):status='KILLED_RAW';reason='nonpositive_or_nonfinite_target'
            elif any((names[eligible]=='IRAO')&(target==np.datetime64('2015-01-20'))):status='CENSORED_AUDIT';reason='IRAO_2015-01-20_late_audit'
            else:status='VALID';reason='complete_receipt'
        next_position=int(np.searchsorted(s,receipt,side='right')) if not np.isnat(receipt) else len(s)
        key=dict(branch=tag,start=start,h=h,attempt=len(cohorts)+1,origin=str(origin))
        cohorts.append(dict(**key,names=len(eligible),receipt=str(receipt),available_from=str(s[next_position]) if next_position<len(s) else '',status=status,reason=reason,position=position))
        for j,d,r in zip(eligible,target,raw):
            members.append(dict(**key,ticker=str(names[j]),index=int(j),target=str(d),positive=int(np.isfinite(r) and r>0)))
        if status!='VALID':break
        assert next_position>position
        position=next_position
    return cohorts,members


def main():
    all_cohorts=[];all_members=[];summary=[]
    for tag,yr,starts in [('full',2016,(2015,2016)),('T2019',2018,(2015,2016,2017,2018))]:
        frame=source(f'{yr}-12-31')
        with np.load(BASE/f'early_830/prefix_{tag}.npz') as pref:
            s=pref['s'];names=pref['names'];allowed=np.zeros((len(s),17),bool)
            calendars=[];values=[]
            for j,name in enumerate(names):
                own=frame.loc[frame.ticker==name].sort_values('date')
                dates=own.date.to_numpy(dtype='datetime64[D]');rv=own.rv.to_numpy()
                calendars.append(dates);values.append(rv)
                for d,origin in enumerate(s):
                    last=int(np.searchsorted(dates,origin));past=rv[max(0,last-22):last];axis=dates[max(0,last-22):last]
                    allowed[d,j]=len(past)==22 and np.isfinite(past).all() and (past>0).all() and not(name=='IRAO' and np.any(axis==np.datetime64('2015-01-20')))
            allowed&=(allowed.sum(axis=1)>=10)[:,None]
            np.testing.assert_array_equal(allowed,pref['ok'])
        for start in starts:
            for h in (1,5,22):
                cohorts,members=queue(s,allowed,names,calendars,values,tag,start,h)
                all_cohorts.extend(cohorts);all_members.extend(members)
                summary.append(dict(branch=tag,start=start,h=h,attempts=len(cohorts),valid=sum(c['status']=='VALID' for c in cohorts),state=cohorts[-1]['status'] if cohorts else 'EMPTY',last_origin=cohorts[-1]['origin'] if cohorts else '',last_receipt=cohorts[-1]['receipt'] if cohorts else ''))
    results={}
    for name,rows in [('cohorts',all_cohorts),('members',all_members),('support',summary)]:
        own=pd.DataFrame(rows);reference=pd.read_csv(BASE/f'early_834/{name}.csv',keep_default_na=False)
        pd.testing.assert_frame_equal(own[reference.columns],reference,check_dtype=False)
        results[name]=len(own)
    results.update(passed=True,source_calendars_independent=True)
    Path(__file__).with_name('support_validation.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))


if __name__=='__main__':main()
