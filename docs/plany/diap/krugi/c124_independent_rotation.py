"""Own fixed-cohort two-time relative recovery replacement, exact ratios."""
from fractions import Fraction
import hashlib
import pandas as pd
from c124_independent_math import growth,median,probe


def rotation(cache,generated,states,time,policy,offset,free,probes):
    day=time.normalize();L=sorted(t for t in cache.raw if t in set(generated['events'].loc[generated['events'].signal_date==day,'ticker']) and free(states[t],day))
    if not L:return None
    a=day+pd.Timedelta(minutes=660);b=day+pd.Timedelta(minutes=1010+10*offset)
    U=sorted(t for t in cache.raw if free(states[t],day) and growth(cache,t,a,b) is not None and growth(cache,t,a,time) is not None)
    H=[];P={};out=add='';reason='universe'
    if len(U)>=9:
        crosses=generated['crossings'];partial={};total={}
        for t in U:
            rows=crosses.loc[(crosses.ticker==t)&crosses.qualified]
            rows=rows.loc[rows.bar.map(lambda i:cache.contexts[t]['bars'].vremya.iloc[i].normalize()==day)]
            total[t]=sum((Fraction(float(r.weight))*r.direction for r in rows.itertuples()),Fraction())
            partial[t]=sum((Fraction(float(r.weight))*r.direction for r in rows.itertuples() if cache.contexts[t]['bars'].vremya.iloc[r.bar]+pd.Timedelta(minutes=10)<=b),Fraction())
        H=sorted(t for t in set(L)&set(U) if partial[t]>0 and growth(cache,t,a,b)>1);reason='leaders'
        if len(H)>=2:
            mb=median(growth(cache,t,a,b) for t in H);mc=median(growth(cache,t,a,time) for t in H);reason='retreat'
            if mc>=mb:
                P={t:[growth(cache,t,a,b)/mb,growth(cache,t,a,time)/mc] for t in U if t not in L and total[t]<=0 and growth(cache,t,a,b)/mb<1};reason='pool'
                if len(P)>=2:
                    good=[t for t,(rb,rc) in P.items() if rb<rc<1];reason='none'
                    if good:
                        out=min(H,key=lambda t:(-growth(cache,t,a,time),t))
                        add=min(P,key=lambda t:hashlib.sha256((day.strftime('%Y-%m-%d')+'|'+t).encode()).hexdigest()) if policy=='NEUTRAL' else min(good,key=lambda t:(-(P[t][1]-P[t][0]),t));reason='swap'
    probe(probes,'*',time,'rotation',reason,dict(L=L,U=U,H=H,P={t:[str(x) for x in v] for t,v in sorted(P.items())},out=out,add=add))
    return (out,add) if reason=='swap' else None
