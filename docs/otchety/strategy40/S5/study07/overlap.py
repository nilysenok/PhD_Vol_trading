"""Attribute the common-book drawdown to observed day and night sleeves."""
from collections import defaultdict
from math import fsum
import numpy as np
import pandas as pd

from candidate.numbers import near
from r05_adapter import PAPERS,require
from s507.schema import DAY
from study.summary import draw


def sleeves(name,books,audit,port,clocks):
    joint='E_'+name
    values=[]
    for night,solo in ((False,name),(True,'E_REF')):
        def summarize(book):
            table=books[book][0]
            count=defaultdict(list)
            for (p,d,is_night),(order,t) in table.items():
                if night!=is_night:
                    continue
                count[p].append((order,t))
            return count
        full,alone=summarize(joint),summarize(solo)
        for p in PAPERS:
            def tally(entries):
                trades=[t for o,t in entries if t is not None]
                return (len(entries),sum(o.accepted for o,t in entries),len(trades),
                    sum(pd.notna(t.vyhod) for t in trades),fsum(t.rezultat for t in trades)/17,
                    fsum(t.ves*(1+int(pd.notna(t.vyhod))) for t in trades)/17)
            merged,sep=tally(full[p]),tally(alone[p])
            require(merged[:4]==sep[:4],'unexpected displacement')
            near(merged[4],sep[4])
            near(merged[5],sep[5])
            values.append([name,'NIGHT' if night else 'DAY',p,*merged,*sep])
    cols='rights submitted buys sales net turn'.split()
    identity=pd.DataFrame(values,columns=['book','kind','ticker']+cols+['solo_'+k for k in cols])
    q=port[joint]
    n=port['E_REF']
    d=port[name]
    require(d.index.equals(n.index) and n.index.equals(q.index),'common sleeve dates')
    np.testing.assert_allclose(q.net,d.net+n.net,atol=2.e-12,rtol=0.)
    for night,side in ((False,d),(True,n)):
        entries=defaultdict(list)
        for trade in audit[joint].values():
            if trade.night==night:
                for v in trade.claims:
                    entries[str(v.day.date())].append(float(v.booked)/17)
        series=pd.Series({k:fsum(v) for k,v in entries.items()},dtype=float).reindex(q.index,fill_value=0.)
        np.testing.assert_allclose(side.net,series,atol=2.e-12,rtol=0.)
    records=[]
    for region,take in [('R1',q.index<'2019'),('R2',q.index>='2019'),('R',q.index>'')]:
        both=(n.net<0)&(d.net<0)&take
        periods={'joint_loss':both,'entire':take}
        for key,s in (('joint',q),('day',d),('night',n)):
            trough=draw(s.net[take],s.sync[take])
            chosen=take&False
            if trough['peak'] is not None:
                chosen=take&(s.index>trough['peak'])&(s.index<=trough['bottom'])
            near(fsum(s.net[chosen]),trough['dd'])
            periods['dd_'+key]=chosen
        for scope,m in periods.items():
            val=[fsum(s.net[m]) for s in (q,d,n)]
            near(val[0],val[1]+val[2])
            row=dict(book=name,part=region,scope=scope,n=int(m.sum()),joint=val[0],
                     day=val[1],night=val[2],rf_gap=fsum((q.rf-n.rf-d.rf)[m]),
                     joint_days=int((both&m).sum()))
            for field in ('entry_out','financial_out'):
                def value(k):
                    v=clocks[k]
                    return fsum(v[field] if region=='R' else v.loc[v.part==region,field])
                row[field]=value(joint)-value(name)-value('E_REF') if scope=='entire' else None
            records.append(row)
    return identity,pd.DataFrame(records)
