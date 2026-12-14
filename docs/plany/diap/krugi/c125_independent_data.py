"""One array/date-slot preparation per cache; full STANDARD history for native levels."""
import numpy as np
import pandas as pd
from c114_independent_source import ready_levels


def prepare(contexts):
    out={}
    for t,ctx in sorted(contexts.items()):
        b=ctx['standard'];times=pd.DatetimeIndex(b.vremya);days=times.normalize()
        starts=np.r_[0,np.flatnonzero(days[1:]!=days[:-1])+1] if len(b) else np.array([],dtype=int)
        ends=np.r_[starts[1:],len(b)];dates=list(days[starts]);slots={};previous={};lower={}
        cols={k:b[k].to_numpy() for k in ('bar','open','high','low','close','volume','Wstd','A14','R3','Q0')}
        for number,(day,left,right) in enumerate(zip(dates,starts,ends)):
            index=np.arange(left,right);minute=times[index].hour*60+times[index].minute
            good=(times[index].asi8%600000000000==0)&(minute>=600)&(minute<=1060)
            row=np.full(47,-1,dtype=np.int64);row[((minute[good]-600)//10).astype(int)]=index[good];slots[day]=row
            previous[day]=dates[number-1] if number else None
            if number:
                a,z=starts[number-1],left;h=float(cols['high'][a:z].max());l=float(cols['low'][a:z].min());c=float(cols['close'][z-1]);p=((h+l)+c)/3.
                lower[day]=l-2.*(h-p)
        out[t]=dict(cols=cols,dates=dates,slots=slots,previous=previous,lower=lower,ready={s:ready_levels(ctx,s)[0] for s in ('S5','S6')})
    return out


def observation(data,day,strategy):
    row=data['slots'][day];i=int(row[-1])
    if i<0:return None
    a=data['cols'];f=float(a['R3'][i]) if strategy=='S5' else float(a['Wstd'][i]+.6*a['A14'][i])
    bottom=float(data['lower'].get(day,float('nan'))) if strategy=='S5' else float(a['Wstd'][i]-.6*a['A14'][i])
    return dict(F=f,B=bottom,W=float(a['Wstd'][i]),C=float(a['close'][i]),O=float(a['open'][row[0]]) if row[0]>=0 else None,
        bar=int(a['bar'][i]),ready=bool(data['ready'][strategy][a['bar'][i]]),row=row)
