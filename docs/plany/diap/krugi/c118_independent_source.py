"""Own two-sided STANDARD crossings and exact scheduled-day signed volume sums."""
from fractions import Fraction
import json,math
import numpy as np
import pandas as pd
from c114_independent_source import ready_levels,require,EVENT

CROSSINGS='ticker bar direction level typical weight ready volume_ok qualified'.split()
EVENING='ticker day end_bar reason stats admitted'.split()


def crossings(contexts,strategy,offset):
    m=(2. if strategy=='S5' else 3.)+.5*offset;rows=[]
    for ticker,ctx in sorted(contexts.items()):
        ready,_,_=ready_levels(ctx,strategy);previous=float('nan');up=down=False
        days=ctx['standard'].groupby('den').agg(high=('high','max'),low=('low','min'),close=('close','last'))
        lower_days={}
        for today,prior in zip(days.index[1:],days.iloc[:-1].itertuples()):
            p=((float(prior.high)+float(prior.low))+float(prior.close))/3.
            lower_days[today]=float(prior.low)-2.*(float(prior.high)-p)
        for r in ctx['standard'].itertuples():
            upper=float(r.R3 if strategy=='S5' else r.Wstd+.6*r.A14)
            lower=float(lower_days.get(r.den,float('nan')) if strategy=='S5' else r.Wstd-.6*r.A14)
            require(not math.isinf(upper) and not math.isinf(lower),'Defined level overflow')
            u=bool(r.close>=upper);d=bool(r.close<=lower)
            plus=bool(np.isfinite(previous) and (previous<=upper<r.close if strategy=='S5' else u and not up))
            minus=bool(np.isfinite(previous) and (previous>=lower>r.close if strategy=='S5' else d and not down))
            previous=float(r.close);up=u;down=d;s=r.vremya;minute=s.hour*60+s.minute
            if not (s.value%600000000000==0 and 660<=minute<(1070 if strategy=='S5' else 1020)):continue
            for direction,cross,level in ((1,plus,upper),(-1,minus,lower)):
                if not cross:continue
                p=((float(r.high)+float(r.low))+float(r.close))/3.
                require(math.isfinite(p) and p>0 and math.isfinite(level),'Invalid event price/level')
                require(not math.isinf(m*r.Vbar20),'Defined volume threshold overflow')
                volume_ok=bool(np.isfinite(r.Vbar20) and r.volume>0 and r.volume>=m*r.Vbar20)
                rows.append(dict(ticker=ticker,bar=int(r.bar),direction=direction,level=level,typical=p,
                    weight=float(r.volume),ready=bool(ready[r.bar]),volume_ok=volume_ok,qualified=bool(ready[r.bar] and volume_ok)))
    return pd.DataFrame(rows,columns=CROSSINGS)


def statistics(events,close):
    records=list(events.itertuples());z=[r.typical for r in records[1:]]+[float(close)]
    weights=[Fraction.from_float(float(r.weight)) for r in records]
    sign=lambda x,y:int(x>y)-int(x<y)
    a=sum((w*r.direction for w,r in zip(weights,records)),Fraction())
    b=sum((w*sign(close,r.level) for w,r in zip(weights,records)),Fraction())
    f=sum((w*sign(x,r.typical) for w,r,x in zip(weights,records,z)),Fraction())
    return dict(A=str(a),B=str(b),F=str(f),bars=[int(r.bar) for r in records],z=[float(x).hex() for x in z])


def evening(contexts,stream,name,offset,error=None):
    rows=[];events=[];strategy=name[5:7];field=('A','B','F')[int(name[-1])-1]
    for ticker,ctx in sorted(contexts.items()):
        raw=ctx['bars'];times=pd.DatetimeIndex(raw.vremya)
        for day in sorted(ctx['standard'].den.unique()):
            day=pd.Timestamp(day);start=day+pd.Timedelta(minutes=1060);at=start+pd.Timedelta(minutes=10)
            if error is not None and (at>error[0] if error[1] else at>=error[0]):continue
            end=int(times.searchsorted(start));end=end if end<len(raw) and times[end]==start else -1
            chosen=stream.loc[(stream.ticker==ticker)&stream.qualified&stream.bar.isin(raw.index[raw.den==day])]
            reason='missing' if end<0 else 'zero' if raw.volume.iloc[end]==0 else 'none' if chosen.empty else 'ready'
            stats=None if reason!='ready' else statistics(chosen,float(raw.close.iloc[end]))
            admitted=bool(stats is not None and Fraction(stats[field])>0)
            if stats is not None:reason='accepted' if admitted else 'rejected'
            rows.append(dict(ticker=ticker,day=day,end_bar=end,reason=reason,
                stats='' if stats is None else json.dumps(stats,sort_keys=True,separators=(',',':'),allow_nan=False),admitted=admitted))
            if admitted:
                events.append(dict(ticker=ticker,source_id=f'C118|{strategy}|{ticker}|{at.isoformat()}|{name}|{offset}',strategy=strategy,
                    bar=end,signal_start=start,signal_time=at,signal_date=day,admission_ready=True,
                    Q0=float(ctx['days'].loc[day,'Q0']),L_star=float(chosen.level.iloc[-1]),reason='ready'))
    return dict(crossings=stream.copy(),evening=pd.DataFrame(rows,columns=EVENING),events=pd.DataFrame(events,columns=EVENT))
