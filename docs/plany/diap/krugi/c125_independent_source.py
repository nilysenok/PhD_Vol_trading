"""Own chronological direct-date observations and immutable exact scientific witnesses."""
import json
import pandas as pd
from c118_independent_source import EVENING,EVENT
from c125_independent_data import observation
from c125_independent_math import mechanism


def peers(prepared,t,p,d):
    out=[]
    for j,data in sorted(prepared.items()):
        if j==t or data['previous'].get(d)!=p:continue
        ip=int(data['slots'][p][-1]);id=int(data['slots'][d][0]);a=data['cols']
        if ip>=0 and id>=0 and a['volume'][ip]>0 and a['volume'][id]>0:out.append((j,bool(a['open'][id]<a['close'][ip])))
    return out


def generate(contexts,prepared,name,strategy,kind,diagnostic,offset,error):
    rows=[];events=[]
    for t,data in sorted(prepared.items()):
        a=data['cols']
        for d in data['dates']:
            at=d+pd.Timedelta(minutes=1070)
            if error is not None and (at>error[0] if error[1] else at>=error[0]):continue
            r=data['slots'][d];end=-1 if r[-1]<0 else int(a['bar'][r[-1]]);p=data['previous'][d];reason='previous';stats=None
            if p is not None and (d-p).days<=4:
                rp=data['slots'][p];extra=3+offset if kind==1 else 12+3*offset if kind==2 else 3
                required=sorted(set([0,1,2,46]+list(range(extra))))
                own=r[required];old=rp[sorted(set([0,1,2,46]+list(range(extra if kind==1 else 3))))]
                reason='slots'
                if (own>=0).all() and (old>=0).all() and (a['volume'][own]>0).all() and (a['volume'][old]>0).all():
                    before=observation(data,p,strategy);now=observation(data,d,strategy);reason='warmup'
                    if before['ready'] and now['ready']:
                        other=peers(prepared,t,p,d) if kind==3 else []
                        stats,reason=mechanism(data,p,d,strategy,kind,diagnostic,offset,other)
            accepted=reason=='accepted';text='' if stats is None else json.dumps(stats,sort_keys=True,separators=(',',':'),allow_nan=False)
            rows.append(dict(ticker=t,day=d,end_bar=end,reason=reason,stats=text,admitted=bool(accepted)))
            if accepted:
                signal=at-pd.Timedelta(minutes=10);q=float(a['Q0'][r[-1]])
                events.append(dict(ticker=t,source_id=f'C125|{strategy}|{t}|{at.isoformat()}|{name}|{offset}',strategy=strategy,
                    bar=end,signal_start=signal,signal_time=at,signal_date=d,admission_ready=True,Q0=q,L_star=now['F'],reason='ready'))
    return dict(evening=pd.DataFrame(rows,columns=EVENING),events=pd.DataFrame(events,columns=EVENT))
