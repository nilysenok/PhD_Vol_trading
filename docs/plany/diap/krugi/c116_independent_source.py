"""Independent exact acceleration ratios and peer masks, on own110 contexts."""
from fractions import Fraction
import numpy as np
import pandas as pd
from c114_independent_source import TICKERS,EVENT,require,ready_levels

VOTES=['ticker','bar','complete','ready','floor','peers','slower','faster','n','a','b','hit','first']


def ratios(contexts,k):
    require(type(k) is int and k in (3,4,5),'Invalid k')
    output={}
    for ticker,ctx in contexts.items():
        std=ctx['standard'];lookup={r.vremya:r for r in std.itertuples()};values={}
        for row in std.itertuples():
            at=row.vremya;slots=[at-pd.Timedelta(minutes=10*d) for d in range(k+1)]
            if any(s.normalize()!=at.normalize() or s not in lookup or lookup[s].volume<=0 for s in slots):continue
            v=[Fraction.from_float(float(lookup[s].volume)) for s in slots]
            values[at]=k*v[0]/sum(v[1:],Fraction())
        output[ticker]=values
    return output


def masks(prepared,ticker,start):
    own=prepared[ticker].get(start);peers=slower=faster=0
    for j,t in enumerate(TICKERS):
        if t==ticker or start not in prepared[t]:continue
        r=prepared[t][start];peers|=1<<j
        if own is not None and r<own:slower|=1<<j
        if r>1:faster|=1<<j
    return own,peers,slower,faster


def predicate(mechanism,own,n,a,b):
    return (4*a>=3*n) if mechanism==1 else (own>1 and 2*b>n) if mechanism==2 else (own<=1 and 2*b>n)


def generate(contexts,name,k,prepared):
    strategy=name[5:7];mechanism=int(name[-1]);records=[];events=[]
    for ticker,ctx in sorted(contexts.items()):
        ready,_,_=ready_levels(ctx,strategy);used=set();prev=float('nan');prevzone=True
        for row in ctx['standard'].itertuples():
            level=float(row.R3 if strategy=='S5' else row.Wstd+.6*row.A14)
            zone=bool(row.close>=row.Wstd+.6*row.A14)
            cross=bool(np.isfinite(prev) and (prev<=level<row.close if strategy=='S5' else zone and not prevzone))
            prev=float(row.close);prevzone=zone;start=row.vremya;m=start.hour*60+start.minute
            if not(cross and start.value%600000000000==0 and 660<=m<(1070 if strategy=='S5' else 1020)):continue
            own,peers,slower,faster=masks(prepared,ticker,start);n,a,b=(bin(int(z)).count('1') for z in (peers,slower,faster))
            floor=bool(np.isfinite(row.Vbar20) and row.volume>=row.Vbar20)
            hit=bool(own is not None and ready[row.bar] and floor and n>=8 and predicate(mechanism,own,n,a,b))
            first=bool(hit and row.den not in used)
            records.append(dict(ticker=ticker,bar=int(row.bar),complete=own is not None,ready=bool(ready[row.bar]),floor=floor,
                peers=peers,slower=slower,faster=faster,n=n,a=a,b=b,hit=hit,first=first))
            if first:
                used.add(row.den);at=start+pd.Timedelta(minutes=10)
                events.append(dict(ticker=ticker,source_id=f'C116|{strategy}|{ticker}|{at.isoformat()}|{name}|{k}',strategy=strategy,
                    bar=int(row.bar),signal_start=start,signal_time=at,signal_date=row.den,admission_ready=True,
                    Q0=float(row.Q0),L_star=level,reason='ready'))
    return dict(votes=pd.DataFrame(records,columns=VOTES),events=pd.DataFrame(events,columns=EVENT))
