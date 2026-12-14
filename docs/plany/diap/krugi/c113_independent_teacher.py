"""Own BG whole-day targets and first-source prefix flags, no author teacher."""
import pandas as pd
from c110_independent_papers import whole_teacher

BG=['id','ticker','start','entry','exit','end','c','z','Y','W','A','x0','x1','x2','x3']
DAYS=['id','day','net','eksp','rf_cost','excess']


def features(context,start,strategy):
    row=context['standard'].loc[context['standard'].vremya==start].iloc[0]
    level=float(row.R3 if strategy=='S5' else row.Wstd+.6*row.A14)
    x=tuple(float(v) for v in ((row.close-level)/row.A14,row.volume/row.Vbar20,
        (row.close-row.Cprev_day)/row.A14,(row.close-row.Wstd)/row.A14))
    late=(start.hour*60+start.minute-660)>=(205 if strategy=='S5' else 180)
    c=(int(x[1]>=4),int(x[0]>=.5),int(late),int(start.weekday()==4))
    return x,c


def label(context,selected,strategy,market,source_bars):
    ticker,start,entry,exit,end=selected
    start,entry,exit,end=map(pd.Timestamp,(start,entry,exit,end))
    raw=context['bars'];times=pd.DatetimeIndex(raw.vremya)
    first,last=int(times.searchsorted(entry)),int(times.searchsorted(exit))
    value=whole_teacher(raw,market['dni'],market['stavka'],first,last)
    if value['label_end']!=end:raise ValueError('BG availability differs from support')
    x,c=features(context,start,strategy);bar=int(times.searchsorted(start))
    ident=ticker+'|'+start.isoformat();days=value['days']
    row=dict(id=ident,ticker=ticker,start=start.isoformat(),entry=entry.isoformat(),
        exit=exit.isoformat(),end=end.isoformat(),c=''.join(map(str,c)),z=int(bar in source_bars),
        Y=str(value['ticks']),W=str(int(days.win.sum())),A=str(int(days.active.sum())),
        **{f'x{i}':v for i,v in enumerate(x)})
    components=[dict(id=ident,day=d.den.isoformat(),net=float(d.net),eksp=float(d.eksp),
        rf_cost=float(d.rf_cost),excess=float(d.excess)) for d in days.itertuples()]
    fitrow=dict(ticker=ticker,start=start.to_pydatetime(),end=end.to_pydatetime(),
        c=c,z=row['z'],Y=int(row['Y']),W=int(row['W']),A=int(row['A']))
    return row,components,fitrow
