"""K837: fixed nonoverlapping cohort schedules, with no calibration scores."""
import numpy as np
import pandas as pd

H=(1,5,22)
STARTS={'full':(2015,2016),'T2019':(2015,2016,2017,2018)}


def schedule(data,axes,tag,start,k):
    s=data['s'];names=data['names'];h=H[k]
    pos=int(np.searchsorted(s,np.datetime64(f'{start}-01-01')))
    cohorts=[];members=[];attempt=0
    while pos<len(s):
        if data['ok'][pos].sum()<10:
            pos+=1;continue
        attempt+=1;own=np.flatnonzero(data['ok'][pos]);origin=s[pos]
        key=dict(branch=tag,start=start,h=h,attempt=attempt,origin=str(origin))
        target=data['v'][pos,own,k];y=data['y'][pos,own,k]
        absent=[];pending=[]
        for j in own:
            axis=axes[j];a=int(np.searchsorted(axis,origin))
            absent.append(a==len(axis) or axis[min(a,len(axis)-1)]!=origin)
            pending.append(a+h>=len(axis))
        if any(absent):
            status='KILLED_RAW';receipt=origin;reason='origin_not_recorded'
        elif any(pending):
            status='PENDING';receipt=np.datetime64('NaT','D');reason='target_after_prefix'
        else:
            assert not np.isnat(target).any()
            assert (target>origin).all()
            receipt=target.max()
            raw_bad=~np.isfinite(y)|(y<=0)
            audited=(names[own]=='IRAO')&(target==np.datetime64('2015-01-20'))
            if raw_bad.any():status='KILLED_RAW';reason='nonpositive_or_nonfinite_target'
            elif audited.any():status='CENSORED_AUDIT';reason='IRAO_2015-01-20_late_audit'
            else:status='VALID';reason='complete_receipt'
        after=int(np.searchsorted(s,receipt,side='right')) if not np.isnat(receipt) else len(s)
        available=str(s[after]) if after<len(s) else ''
        cohorts.append(dict(**key,names=len(own),receipt=str(receipt),available_from=available,
                            status=status,reason=reason,position=pos))
        members.extend(dict(**key,ticker=str(names[j]),index=int(j),target=str(v),
                            positive=int(np.isfinite(value) and value>0))
                       for j,v,value in zip(own,target,y))
        if status!='VALID':break
        assert after>pos
        if len(cohorts)>1:
            assert origin>np.datetime64(cohorts[-2]['receipt'])
        pos=after
    return cohorts,members
