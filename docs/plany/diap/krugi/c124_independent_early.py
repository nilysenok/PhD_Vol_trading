"""Own literal negative-event fixation and relative rebound, before book selection."""
import math
import pandas as pd
from c124_independent_math import quote,growth,group,median,probe


def requests(cache,generated,policy,offset):
    requests=[];probes=[];strategy=cache.strategy
    for t,ctx in sorted(cache.contexts.items()):
        rows=generated['crossings'];rows=rows.loc[(rows.ticker==t)&(rows.direction==-1)&rows.qualified]
        for day,events in rows.groupby(rows.bar.map(lambda i:ctx['bars'].vremya.iloc[i].normalize())):
            if day.year<2015:continue
            fixed=None
            for e in events.itertuples():
                E=ctx['bars'].vremya.iloc[e.bar]+pd.Timedelta(minutes=10)
                if not 670<=E.hour*60+E.minute<=780+10*offset:continue
                g={} if policy=='NOPEER' else group(cache,t,E-pd.Timedelta(minutes=30),E)
                std=ctx['standard'];at=std.loc[std.bar==e.bar];w=float(at.Wstd.iloc[0]);D=float(e.level)
                reason='anchor' if quote(cache,t,E-pd.Timedelta(minutes=30)) is None else 'level' if not math.isfinite(w) or w<=D else 'peers' if policy!='NOPEER' and len(g)<8 else 'falling' if policy!='NOPEER' and 2*sum(v<1 for v in g.values())>len(g) else 'fixed'
                probe(probes,t,E,'low',reason,dict(D=D.hex(),W=w.hex() if math.isfinite(w) else None,g={j:str(v) for j,v in g.items()}))
                if reason=='fixed':fixed=(E,D,w);break
            if fixed is None:continue
            E,D,w=fixed;std=ctx['standard']
            for row in std.loc[(std.den==day)&(std.decision_time>E)&(std.decision_time<=day+pd.Timedelta(minutes=830))&(std.volume>0)].itertuples():
                T=row.decision_time;own=growth(cache,t,E,T);g={} if policy=='NOPEER' else group(cache,t,E,T)
                reason='price' if not D<row.close<w else 'peers' if policy!='NOPEER' and len(g)<8 else 'lag' if policy!='NOPEER' and own<=median(g.values()) else 'ready'
                probe(probes,t,T,'rebound',reason,dict(own=str(own),g={j:str(v) for j,v in g.items()}))
                if reason=='ready':requests.append(dict(ticker=t,time=T,W=w));break
    return requests,probes
