"""Independent exact-time fixed-peer first event and recovery scan."""
import numpy as np
import pandas as pd
from c114_independent_source import EVENT
from c128_independent_prior import encoded,AUDIT


def prepare(contexts):
    out={}
    for t,ctx in sorted(contexts.items()):
        b=ctx['standard'];times=pd.DatetimeIndex(b.vremya);arrays={k:b[k].to_numpy() for k in ('bar','close','volume','R3','A14','Vbar20','Wstd','A20','Q0')}
        ok=np.isfinite(b[['R3','A14','Vbar20','Wstd']].to_numpy(float)).all(axis=1)&(arrays['A14']>0)&(arrays['Vbar20']>0)
        out[t]=dict(times=times,at={s:i for i,s in enumerate(times)},cols=arrays,ready=ok)
    return out


def native(data,t,time):
    i=data[t]['at'].get(time)
    return i if i is not None and data[t]['ready'][i] and data[t]['cols']['volume'][i]>0 else None


def generate(data,name,offset,horizon,error=None):
    records=[];events=[];first={};mode='ALL' if ':ALL-' in name else 'BROAD' if ':BROAD-' in name else 'WAIT'
    for t,z in sorted(data.items()):
        seen=set();c=z['cols']
        for i,s in enumerate(z['times']):
            day=s.normalize();minute=s.hour*60+s.minute;p=z['at'].get(s-pd.Timedelta(minutes=10))
            if day in seen or s.value%600000000000 or not 660<=minute<1020 or p is None or (s-pd.Timedelta(minutes=10)).normalize()!=day:continue
            if native(data,t,s) is None or native(data,t,s-pd.Timedelta(minutes=10)) is None:continue
            if not(c['A20'][i]>0 and c['Q0'][i]>0 and c['volume'][i]>=(2.+.5*offset)*c['Vbar20'][i]):continue
            if not(c['close'][i]<=c['Wstd'][i]-c['A14'][i] and c['close'][p]>c['Wstd'][p]-c['A14'][p]):continue
            seen.add(day);group=[]
            for other,z2 in data.items():
                if other==t:continue
                a=native(data,other,s);b=native(data,other,s-pd.Timedelta(minutes=10))
                if a is not None and b is not None and z2['cols']['close'][a]<z2['cols']['close'][b]:group.append(other)
            group.sort();broad=len(group)>len(data)/2-.5;at=s+pd.Timedelta(minutes=10);first[t,day]=at
            status='immediate' if mode=='ALL' or (mode=='BROAD' and broad) else 'narrow' if not broad else 'waiting';last=i if status in ('immediate','narrow') else -1
            if mode=='WAIT' and broad:
                status,last=wait(data,t,i,group,horizon,error)
            records.append(dict(ticker=t,bar=int(c['bar'][i]),kind='day',detail=encoded(dict(group=group,status=status,last=int(c['bar'][last]) if last>=0 else -1))))
            if status in ('immediate','recovery'):
                j=last;start=z['times'][j];signal=start+pd.Timedelta(minutes=10)
                events.append(dict(ticker=t,source_id='|'.join(('C128',t,signal.isoformat(),name,str(offset))),strategy='S6',bar=int(c['bar'][j]),
                    signal_start=start,signal_time=signal,signal_date=day,admission_ready=True,Q0=float(c['Q0'][i]),L_star=float(c['Wstd'][i]),reason='day'))
    return pd.DataFrame(events,columns=EVENT),pd.DataFrame(records,columns=AUDIT),first


def wait(data,t,i,group,horizon,error):
    z=data[t];c=z['cols'];s=z['times'][i];deadline=s.normalize()+pd.Timedelta(minutes=1060)
    for j in range(i+1,len(z['times'])):
        u=z['times'][j]
        if u.normalize()!=s.normalize() or u.hour*60+u.minute>1050:break
        if u.value%600000000000:continue
        if c['close'][j]>=c['Wstd'][j]:return 'cancel',j
        if native(data,t,u) is None:continue
        votes=0
        for other in group:
            k=native(data,other,u);old=data[other]['at'][s]
            if k is not None and data[other]['cols']['close'][k]>data[other]['cols']['close'][old]:votes+=1
        if votes>len(group)/2:return 'recovery',j
    complete=horizon>=deadline and not(error is not None and error[0]==deadline and not error[1])
    return ('expired' if complete else 'waiting'),-1
